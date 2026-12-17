"""Download one complete, early segmented volume per BGS core, validating each ZIP member."""

import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import zipfile

import numpy as np
from flow import ROOT

URL = "https://webservices.bgs.ac.uk/accessions/download/125274?fileName=segmented_images.zip"
META = "https://webservices.bgs.ac.uk/accessions/item/125274"
DEST = ROOT / "data/raw/bgs-125274"
OUT = ROOT / "_reports/p1_5"
ACK = "Imperial College London gratefully acknowledge permission to publish and funding from the Qatar Carbonates and Carbon Storage Research Centre (QCCSRC), provided jointly by Qatar Petroleum, Shell, and Qatar Science & Technology Park. Qatar Petroleum remain copyright owner."


def fetch(span):
    i, j, total = span
    path = DEST / f"{i}-{j}"
    if not path.is_file() or path.stat().st_size != j - i + 1:
        tmp = path.with_suffix(".partial")
        headers = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "140",
                "-D",
                "-",
                "-r",
                f"{i}-{j}",
                URL,
                "-o",
                str(tmp),
            ]
        ).decode()
        assert f"bytes {i}-{j}/{total}" in headers and tmp.stat().st_size == j - i + 1
        tmp.replace(path)
    return path


def load():
    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    a = json.loads(
        subprocess.check_output(["curl", "-fsSL", "--max-time", "60", META])
    )["attributes"]
    assert (
        not a["isConfidential"]
        and a["accessRestriction"]["translation"] == "unrestricted"
    )
    size = a["fileList"][0]["size"]
    # The sparse cache is never a delivered ZIP. Only the selected members and directory are populated.
    sparse = DEST / "range-cache.partial"
    with sparse.open("wb") as f:
        f.seek(size - 65536)
        f.write(fetch((size - 65536, size - 1, size)).read_bytes())
    with zipfile.ZipFile(sparse) as z:
        info = z.read("data_info.txt").decode()
        assert "2: dolomite" in info and "3: calcite" in info
        (OUT / "bgs-info.txt").write_text(info.replace("\r", "").rstrip() + "\n")
        entries = z.infolist()
        chosen = [
            (e, entries[k + 1].header_offset)
            for k, e in enumerate(entries)
            if "/scan1_" in e.filename
        ]
        assert len(chosen) == 4
    step = 4000000
    spans = [
        (i, min(i + step, end) - 1, size)
        for e, end in chosen
        for i in range(e.header_offset, end, step)
    ]
    with cf.ThreadPoolExecutor(8) as pool, sparse.open("r+b") as f:
        for span, path in zip(spans, pool.map(fetch, spans)):
            f.seek(span[0])
            f.write(path.read_bytes())
            print(span, flush=True)
    files = []
    with zipfile.ZipFile(sparse) as z:
        for e, _ in chosen:
            x, y, depth = map(int, re.findall(r"_(\d+)", e.filename))
            dst = DEST / (e.filename.replace("/", "-"))
            h = hashlib.sha256()
            hist = np.zeros(256, dtype="int64")
            with z.open(e) as stream, dst.with_suffix(".tmp").open("wb") as f:
                while buf := stream.read(2**20):
                    f.write(buf)
                    h.update(buf)
                    hist += np.bincount(np.frombuffer(buf, dtype="u1"), minlength=256)
            assert hist.sum() == x * y * depth == e.file_size
            dst.with_suffix(".tmp").replace(dst)
            files.append(
                {
                    "member": e.filename,
                    "shape_zyx": [depth, y, x],
                    "bytes": e.file_size,
                    "path": str(dst.relative_to(ROOT)),
                    "sha256": h.hexdigest(),
                    "zip_crc32": f"{e.CRC:08x}",
                    "counts": {int(i): int(hist[i]) for i in np.flatnonzero(hist)},
                }
            )
            print(files[-1], flush=True)
    record = {
        "doi": "10.5285/52b08e7f-9fba-40a1-b0b5-dda9a3c83be2",
        "title": a["title"].strip(),
        "metadata": META,
        "url": URL,
        "license": "Open Government Licence v2.0",
        "acknowledgement": ACK,
        "source_credit": "Contains data supplied by UKRI.",
        "accession_acknowledgement": a["useAcknowledgementStatement"],
        "voxel_um": 5.2,
        "label_map": {
            0: "unassigned in data_info.txt; excluded",
            1: "pore",
            2: "dolomite",
            3: "calcite",
        },
        "archive_bytes": size,
        "scope": "Four complete scan1 uint8 volumes of 40 time frames. Carbonate dissolution geometry only. No waterflood truth.",
        "files": files,
    }
    (OUT / "bgs.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    load()

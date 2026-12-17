"""Download public segmentations. A DOI page or a preview is never a volume."""

import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import tifffile

if Path("/usr/lib/x86_64-linux-gnu/libarchive.so.13").exists():
    os.environ.setdefault("LIBARCHIVE", "/usr/lib/x86_64-linux-gnu/libarchive.so.13")
import libarchive

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
BASE = "https://darus.uni-stuttgart.de/api/"
DRP = {
    "265": (
        "Y7YD-H265",
        None,
        [
            "clay",
            "quartz-feldspar",
            "cemented calcite",
            "other high attenuation minerals",
            "brine",
            "oil",
        ],
    ),
    "305": (
        "SX6N-KN96",
        1.74,
        ["clay", "quartz", "feldspar", "micas", "other high density minerals"],
    ),
    "263": ("5WAP-ZM63", None, None),
}


def curl(url, target, timeout=90):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "25",
            "--max-time",
            str(timeout),
            "--retry",
            "1",
            "-o",
            str(target),
            url,
        ],
        check=True,
        capture_output=True,
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(path, n):
    a = np.empty((n, n, n), dtype="u1")
    seen = set()
    with libarchive.file_reader(str(path)) as ar:
        for e in ar:
            if not e.isfile:
                continue
            i = int(re.search(r"_slice_(\d+)\.tif$", e.pathname)[1])
            im = tifffile.imread(io.BytesIO(b"".join(e.get_blocks())))
            if i in seen or im.shape != (n, n) or im.dtype != a.dtype:
                raise ValueError(e.pathname)
            a[i] = im
            seen.add(i)
    if seen != set(range(n)) or a.min() != 1 or a.max() != 8:
        raise ValueError("Missing slices or unexpected classes")
    np.save(DATA / f"ruhr-{3200 // n}um.npy", a)
    return dict(zip(range(1, 9), map(int, np.bincount(a.ravel())[1:])))


def ruhr():
    doi = "10.18419/DARUS-1435"
    url = BASE + "datasets/:persistentId/?persistentId=doi:" + doi
    curl(url, RAW / "darus.json")
    v = json.loads((RAW / "darus.json").read_text())["data"]["latestVersion"]
    out = {
        "doi": doi,
        "metadata": url,
        "license": v["license"]["name"],
        "version": f"{v['versionNumber']}.{v['versionMinorNumber']}",
        "label_map": dict(
            enumerate(
                [
                    "clean pore",
                    "soiled pore",
                    "quartz",
                    "sericite",
                    "albite",
                    "orthoclase",
                    "pyrite",
                    "high angle quartz grain boundaries",
                ],
                1,
            )
        ),
        "files": [],
        "scope": "both segmented volumes of the same core plus legend, no grayscale",
    }
    for f in v["files"]:
        d = f["dataFile"]
        if d["id"] not in [49154, 49155, 60027]:
            continue
        p = RAW / str(d["id"])
        link = BASE + "access/datafile/" + p.name
        expected = d["checksum"]

        def valid(q, d=d, expected=expected):
            return (
                q.exists()
                and q.stat().st_size == d["filesize"]
                and hashlib.md5(q.read_bytes()).hexdigest() == expected["value"]
            )

        if not valid(p):
            tmp = p.with_suffix(".part")
            curl(link, tmp, 600)
            if not valid(tmp):
                raise ValueError("DaRUS checksum or length mismatch")
            tmp.replace(p)
        record = {
            "filename": f["label"],
            "path": str(p.relative_to(ROOT)),
            "url": link,
            "bytes": d["filesize"],
            "sha256": sha(p),
            "publisher_checksum": expected,
            "verified": True,
        }
        if d["id"] != 60027:
            n = {49154: 400, 49155: 800}[d["id"]]
            record.update(shape_zyx=[n] * 3, voxel_um=3200 // n, counts=unpack(p, n))
        out["files"].append(record)
    assert len(out["files"]) == 3
    return out


def project(number):
    suffix, dx, classes = DRP[number]
    name = "DRP-" + number
    url = f"https://digitalporousmedia.org/api/projects/system/drp.project.published.{name}/"
    link = f"https://web.corral.tacc.utexas.edu/digitalporousmedia/archive/{name}/{name}_archive.zip"
    result = {
        "doi": "10.17612/" + suffix,
        "metadata": url,
        "url": link,
        "voxel_um": dx,
        "shape_zyx": None,
        "reported_classes": classes,
        "label_map": None,
        "sha256": None,
        "license": None,
    }
    try:
        meta = RAW / (name + ".json")
        curl(url, meta)
        m = json.loads(meta.read_text())["response"]
        assert m["doi"].upper() == result["doi"]
        result.update(
            title=m["title"], license=m["license"], description=m["description"]
        )
        p = RAW / (name + ".zip")
        if not p.exists():
            tmp = p.with_suffix(".part")
            curl(link, tmp, 1800)
            if not zipfile.is_zipfile(tmp):
                raise ValueError("Response is not a ZIP volume")
            tmp.replace(p)
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP CRC mismatch")
            result.update(
                members=len(z.namelist()),
                sha256=sha(p),
                bytes=p.stat().st_size,
                status="archive checked, voxel mapping pending",
            )
    except subprocess.CalledProcessError as exc:
        result.update(
            status="download failed",
            error=exc.stderr.decode().strip(),
            failed_url=exc.cmd[-1],
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        result.update(status="verification failed", error=str(exc))
    return result


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    if os.getenv("WITH_DRP") == "1":
        with cf.ThreadPoolExecutor(3) as pool:
            pending = [pool.submit(project, k) for k in DRP]
            manifest = [ruhr()] + [p.result() for p in pending]
        from drp_files import enrich

        for record, number in zip(manifest[1:], DRP):
            try:
                enrich(record, number)
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                record["tree_error"] = str(exc)
    else:
        # Keep archived failed probes as history, without contacting DRP.
        history = DATA / "manifest.json"
        previous = json.loads(history.read_text()) if history.exists() else []
        manifest = [ruhr()] + [r for r in previous if r["doi"].startswith("10.17612/")]
    bgs = ROOT / "_reports/p1_5/bgs.json"
    if bgs.is_file():
        record = json.loads(bgs.read_text())
        if all((ROOT / file["path"]).is_file() for file in record["files"]):
            from bgs_check import verify_data

            manifest.append(verify_data(bgs))
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    for r in manifest:
        print(
            r["doi"],
            r.get("status", "verified"),
            *([r["error"]] if r.get("error") else []),
        )

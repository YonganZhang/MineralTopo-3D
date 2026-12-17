"""Validate the four members again from disk and screen their central 256^3 blocks."""

import csv
import hashlib
import json

import numpy as np
from bgs import OUT, ROOT
from scipy import ndimage as ndi


def verify_data(path):
    record = json.loads(path.read_text())
    rows = []
    for file in record["files"]:
        raw = ROOT / file["path"]
        with raw.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == file["sha256"]
        x = np.memmap(raw, dtype="u1", mode="r", shape=tuple(file["shape_zyx"]))
        v = x[tuple(slice(n // 2 - 128, n // 2 + 128) for n in x.shape)]
        counts = np.bincount(v.ravel(), minlength=4)
        assert np.all(counts[1:4] > 0)
        cc, _ = ndi.label(v == 1)
        axes = {}
        for k, name in enumerate("zyx"):
            ids = np.intersect1d(cc.take(0, axis=k), cc.take(-1, axis=k))
            axes[name] = int((ids > 0).sum())
        rows.append(
            dict(
                member=file["member"],
                zero=int(counts[0]),
                pore=int(counts[1]),
                dolomite=int(counts[2]),
                calcite=int(counts[3]),
                **axes,
            )
        )
    with (OUT / "bgs-centers.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return record


if __name__ == "__main__":
    record = verify_data(OUT / "bgs.json")
    path = ROOT / "data/manifest.json"
    records = json.loads(path.read_text())
    path.write_text(
        json.dumps(
            [r for r in records if r["doi"] != record["doi"]] + [record],
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

"""Check archived outputs without requiring raw volumes, a compiler or pnflow."""

import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_reports/p2"


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verify():
    splits = ROOT / "data/splits.json"
    spec = json.loads(splits.read_text())["samples"]
    assert (
        hashlib.sha256(splits.read_bytes()).hexdigest()
        in (OUT / "freeze.log").read_text()
    )
    runs = rows(OUT / "runs.csv")
    assert len(runs) == 234 and len(rows(OUT / "contrasts.csv")) == 54
    assert len(rows(OUT / "checks.csv")) == 126
    curves = {
        cycle: np.genfromtxt(OUT / (name + ".csv"), delimiter=",", names=True)
        for cycle, name in [(1, "drainage"), (2, "imbibition")]
    }
    with tarfile.open(OUT / "audit.tar.gz") as archive:

        def read(key):
            return archive.extractfile(key).read()

        tables = {}
        for name, ss in spec.items():
            g = json.loads((OUT / name / "geometry.json").read_text())
            for p, h in g["network_sha256"].items():
                assert hashlib.sha256(read(name + "/" + p)).hexdigest() == h
            hist = np.load(OUT / name / "wall_counts.npz")
            points = np.load(OUT / name / "wall.npz")
            all_faces = np.bincount(
                points["throat"], weights=points["faces"], minlength=g["throats"] + 1
            )[1:]
            for tag in hist.files:
                assert np.array_equal(all_faces, hist[tag].sum(1))
            assert all_faces.sum() == g["mapped_faces"]
            assert len(ss["theta_deg"]) == hist["original"].shape[1]
        for r in runs:
            sample, mode, layout, variant = [
                r[k] for k in ("sample", "mode", "layout", "variant")
            ]
            stem = f"{sample}/{mode}_{layout}_{variant}"
            buf = read(stem + ".csv")
            tab = list(csv.DictReader(io.StringIO(buf.decode())))
            assert len(tab) == int(r["nstates"])
            assert 1 - float(tab[-1]["Sw"]) == float(r["oil_end"])
            assert all(len(bytes.fromhex(t["occupancy_sha256"])) == 32 for t in tab)
            tables[stem] = buf
            it = np.loadtxt(io.BytesIO(read(stem + "/iterations.tsv")), ndmin=2)
            assert len(it) == int(r["amg_solves"]) and it[:, 1].max() == 100
            text = read(stem + "/input.dat")
            assert text.count(b"T T;" if variant == "withkr" else b"F F;") == 2
            if variant == "main" and layout == "original":
                for c, curve in curves.items():
                    p = {
                        float(t["Pc_Pa"]): float(t["Sw"])
                        for t in tab
                        if int(t["cycle"]) == c
                    }
                    grid = curve["Pc_Pa"]
                    assert min(p) <= grid[0] <= grid[-1] <= max(p)
                    x, y = np.array(sorted(p.items())).T
                    np.testing.assert_array_equal(
                        np.interp(grid, x, y), curve[sample + "_" + mode]
                    )
        for row in rows(OUT / "checks.csv"):
            stem = "{sample}/{mode}_{layout}_".format(**row)
            ref = row["against"]
            target = (
                stem + ref
                if ref != "uniform_original"
                else row["sample"] + "/uniform_original_main"
            )
            assert tables[stem + "main"] == tables[target]
    print(
        "PASS archived networks, face totals, all 234 endpoints, 126 trajectory pairs and 36 common pressure curves"
    )


if __name__ == "__main__":
    verify()

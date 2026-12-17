"""Build and enforce the pre-solver split. Coordinates are native (z, y, x)."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_reports/p2"
WD = ROOT / ".work/p2"
SPLITS = ROOT / "data/splits.json"
BGS = ("AH", "AL", "BH", "BL")
SAMPLES = (*BGS, "Ruhr4", "Ruhr8")


def build():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    data = {r["doi"].split("/")[0]: r for r in manifest}
    bgs = data["10.5285"]
    ruhr = data["10.18419"]
    samples = {}
    folds = []
    for f in bgs["files"]:
        name = f["member"][:2]
        assert name in BGS and "/scan1_" in f["member"]
        samples[name] = {
            "doi": bgs["doi"],
            "member": f["member"],
            "path": f["path"],
            "sha256": f["sha256"],
            "shape": f["shape_zyx"],
            "roi": [[n // 2 - 128, n // 2 + 128] for n in f["shape_zyx"]],
            "solver_transpose": [0, 2, 1],
            "flow_axis": "y",
            "voxel_um": bgs["voxel_um"],
            "exclude": [0],
            "pore": [1],
            "solid": [2, 3],
            "theta_deg": [45, 120],
        }
        pool = [k for k in BGS if k != name]
        folds.append(
            {
                "test": name,
                "refit": pool,
                "inner": [
                    {"train": [t for t in pool if t != v], "validation": v}
                    for v in pool
                ],
            }
        )
    for f in ruhr["files"]:
        if "voxel_um" not in f:
            continue
        dx = f["voxel_um"]
        name = "Ruhr" + str(dx)
        p = Path(f"data/ruhr-{dx}um.npy")
        samples[name] = {
            "doi": ruhr["doi"],
            "member": f["filename"],
            "path": str(p),
            "sha256": sha(ROOT / p),
            "archive_sha256": f["sha256"],
            "shape": f["shape_zyx"],
            "roi": [[832 // dx, 2368 // dx]] * 3,
            "solver_transpose": [0, 1, 2],
            "flow_axis": "x",
            "voxel_um": dx,
            "exclude": [],
            "pore": [1, 2],
            "solid": list(range(3, 9)),
            "theta_deg": [45, 120, 45, 45, 45, 45],
        }
    assert set(samples) == set(SAMPLES)
    return {
        "version": 1,
        "coordinates": "zero-based half-open native zyx. Solver reads last index as flow direction.",
        "bgs": {
            "folds": folds,
            "scope": "Split by core before cropping. Only scan1 central ROI. Inner leave-one-out then refit. Weight each outer test core equally.",
        },
        "ruhr": {
            "test_um": [[832, 2368]] * 3,
            "excluded_from_fit_um": [[576, 2624]] * 3,
            "buffer_um": 256,
            "train_z_um": [768, 3200],
            "validation_z_um": [0, 512],
            "scope": "Both resolutions share coordinates. Whole input including context must lie outside exclusion and inside its z band. No cross-resolution fitting on test.",
        },
        "embargo": "Test labels, proportions, statistics, references, random controls and validation scores cannot enter training, tuning or selection. Test inference gets a pore mask and only the requested slice labels. No other time frames.",
        "observation": {
            "axis_native": "z",
            "positions": "floor((i+1)*N/(k+1)), i=0..k-1, local ROI indices",
            "indices": {
                k: {
                    str(count): [
                        (i + 1) * (v["roi"][0][1] - v["roi"][0][0]) // (count + 1)
                        for i in range(count)
                    ]
                    for count in [0, 1, 3, 5]
                }
                for k, v in samples.items()
            },
        },
        "samples": samples,
        "protocol": {
            "solver_seed": 1081,
            "permutations": [20261216, 20261217, 20261218],
            "rng": "PCG64 in solver C-order, all solid voxels in ROI, evaluation only",
            "assignment": "6-neighbor faces to spanning pores, nearest throat seeds within 2.501 voxels. Ignore reservoir links. Unmapped throats and pores 45 deg. Tie in dominant label: lowest code.",
            "drainage_deg": 45,
            "hysteresis_deg": 20,
            "uniform_deg": 45,
            "amg_maxiter": 100,
            "limit_Pa": 500000,
            "steps": [0.02, 0.01],
            "pressure_grid_Pa": [-500000, 500000, 1000],
            "interpolation": "Linear on common support only, repeated pressure takes last state along cycle. Evaluate cycles separately.",
            "signal": "Absolute changes vs original. Compare to maximum absolute half-step and repeat change across both inputs, separate endpoint and grid mean absolute error. Strict greater-than.",
        },
    }


def allowed_ruhr(sample, bounds, role, doc):
    if role not in ("train", "validation") or sample not in ("Ruhr4", "Ruhr8"):
        return False
    dx = doc["samples"][sample]["voxel_um"]
    r = doc["ruhr"]
    b = np.asarray(bounds)
    if b.shape != (3, 2) or not np.issubdtype(b.dtype, np.integer):
        return False
    b = b * dx
    if not ((b[:, 0] >= 0) & (b[:, 1] <= 3200) & (b[:, 1] > b[:, 0])).all():
        return False
    lo, hi = r[role + "_z_um"]
    if not lo <= b[0, 0] < b[0, 1] <= hi:
        return False
    return any(t <= a or s >= z for (s, t), (a, z) in zip(b, r["excluded_from_fit_um"]))


def check(doc):
    for f in doc["bgs"]["folds"]:
        assert set(f["refit"]) == set(BGS) - {f["test"]}
        for g in f["inner"]:
            assert (
                set(g["train"]) == set(f["refit"]) - {g["validation"]}
                and len(g["train"]) == 2
            )
    for k, v in doc["samples"].items():
        if k in BGS:
            continue
        dx = v["voxel_um"]
        assert (np.asarray(v["roi"]) * dx).tolist() == doc["ruhr"]["test_um"]
        assert not allowed_ruhr(k, v["roi"], "train", doc)
        assert not allowed_ruhr(k, [[800 // dx, 900 // dx]] * 3, "train", doc)
        assert allowed_ruhr(k, [[0, 512 // dx]] * 3, "validation", doc)
        assert allowed_ruhr(k, [[2688 // dx, 3200 // dx]] * 3, "train", doc)


def roi(spec):
    path = ROOT / spec["path"]
    assert sha(path) == spec["sha256"], path
    a = (
        np.load(path, mmap_mode="r")
        if path.suffix == ".npy"
        else np.memmap(path, dtype="u1", mode="r", shape=tuple(spec["shape"]))
    )
    assert list(a.shape) == spec["shape"]
    b = a[tuple(slice(*r) for r in spec["roi"])]
    assert np.isin(b, spec["pore"] + spec["solid"]).all()
    return np.ascontiguousarray(b.transpose(spec["solver_transpose"]))


if __name__ == "__main__":
    doc = build()
    check(doc)
    if SPLITS.exists():
        assert doc == json.loads(SPLITS.read_text()), "Locked split or source changed"
    else:
        SPLITS.write_text(json.dumps(doc, indent=2) + "\n")
    print("PASS", sha(SPLITS), SAMPLES)

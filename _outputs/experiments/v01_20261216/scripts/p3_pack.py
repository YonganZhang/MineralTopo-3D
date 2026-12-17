"""Export flow input vectors and verify P2 references. Preserve exact decoder codes."""

import csv
import hashlib
import shutil

import numpy as np
from p2_run import angles, write
from p3_data import DOC, MODELS, OUT, SAMPLES, P
from p3_geometry import OLD, sha
from p3_tables import ref


def pack(s):
    with np.load(OUT / s / "responses.npz") as f:
        keys = f["keys"]
        values = f["responses"]
    full = angles(
        np.load(OLD / s / "wall_counts.npz")["original"], DOC["samples"][s], "cos"
    )
    ref_key = hashlib.sha256(full.tobytes()).hexdigest()
    y = np.load(P / s / "flow" / (ref_key + ".npy"))
    np.testing.assert_array_equal(y[:-1], ref(s))
    v = {}
    n = 0
    for m in MODELS:
        with np.load(P / s / (m + "_angles.npz")) as file:
            for k in file.files:
                a = file[k]
                assert hashlib.sha256(a.tobytes()).hexdigest() == k
                v[k] = a
        with (OUT / s / (m + "_metrics.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        n += len(rows)
        if m != "nearest":
            shutil.copyfile(P / s / (m + "_tiles.npz"), OUT / s / (m + "_codes.npz"))
        with np.load(P / s / (m + "_tiles.npz")) as tile:
            if m != "nearest":
                for r in rows:
                    x = tile[r["condition"] + "_" + r["draw"]]
                    assert (
                        hashlib.sha256(x.tobytes()).hexdigest()
                        == r["tiles_or_volume_sha"]
                    )
    assert set(v) == set(keys)
    np.savez_compressed(
        OUT / s / "angles.npz", keys=keys, angle_deg=np.stack([v[k] for k in keys])
    )
    return {
        "core": s,
        "draws": n,
        "distinct": len(keys),
        "reference_sha256": ref_key,
        "reference_exact": True,
        "median_solver_seconds": np.median(values[:, -1]),
        "summed_task_seconds": values[:, -1].sum(),
        "angle_archive_sha256": sha(OUT / s / "angles.npz"),
        "response_archive_sha256": sha(OUT / s / "responses.npz"),
    }


if __name__ == "__main__":
    write(OUT / "solver.csv", [pack(s) for s in SAMPLES])
    print(
        "PASS six P2 reference reruns, all angle hashes and all compressed decoder inputs"
    )

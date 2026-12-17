"""Run locked endpoint experiments. Each run stores an element-level occupancy fingerprint per state."""

import csv
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from flow import ENV, digest, solve
from occupancy import trace
from p2_freeze import OUT, ROOT, SAMPLES, SPLITS, WD, sha

DOC = json.loads(SPLITS.read_text())
PRO = DOC["protocol"]
BINARY = ROOT / ".work/p15/pn-diag/bin"
ENV2 = {k: v for k, v in ENV.items() if not k.startswith("P15_")}
ENV2["P2_STATES"] = "1"
MODES = ("uniform", "cos", "dominant")
VARIANTS = ("main", "repeat", "fine", "withkr")
LAYOUTS = ("original", *map(str, PRO["permutations"]))


def angles(hist, spec, mode):
    total = hist.sum(axis=1)
    out = np.full(len(hist), 45.0)
    mapped = total > 0
    theta = np.array(spec["theta_deg"])
    if mode == "dominant":
        out[mapped] = theta[hist[mapped].argmax(1)]
    elif mode == "cos":
        cosine = hist[mapped] @ np.cos(np.deg2rad(theta)) / total[mapped]
        out[mapped] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    else:
        assert mode == "uniform"
    return out


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_one(sample, mode, layout, variant, work, n, ang):
    key = f"{mode}_{layout}_{variant}"
    d = work / key
    d.mkdir()
    step = PRO["steps"][int(variant == "fine")]
    try:
        result = solve(
            work,
            key,
            n,
            np.full(len(ang), 45.0),
            altered=ang,
            step=step,
            relative=variant == "withkr",
            binary=BINARY,
            env=ENV2,
        )
        meta = np.loadtxt(d / "states.tsv")
        emitted = trace(d)
        np.testing.assert_allclose(emitted[:, 0], meta[:, 2], rtol=0, atol=5.01e-7)
        np.testing.assert_allclose(emitted[:, 1], meta[:, 1], rtol=5.01e-7, atol=1e-8)
        assert np.array_equal(np.unique(meta[:, 0]), [1, 2])
        assert np.all(meta[:, 3] == n + len(ang)) and np.isfinite(meta).all()
        assert np.all((meta[:, 2] >= 0) & (meta[:, 2] <= 1))
        its = np.loadtxt(d / "iterations.tsv", ndmin=2)
        assert its[:, 1].max() == 100 and its[:, 1].min() > 0
        assert (len(its) > 2) == (variant == "withkr")
        buf = (d / "states.bin").read_bytes()
        state = np.frombuffer(buf, dtype=[("flags", "u1"), ("water", "<f8")]).reshape(
            len(meta), n + len(ang)
        )
        assert np.isfinite(state["water"]).all() and state["flags"].max() < 16
        fingerprints = [digest(row.tobytes()) for row in state]
        tab = [
            {"cycle": int(c), "Pc_Pa": p, "Sw": s, "occupancy_sha256": h}
            for (c, p, s, _), h in zip(meta, fingerprints)
        ]
        write(OUT / sample / (key + ".csv"), tab)
        b = (d / "bound.tsv").read_text().splitlines()[1:]
        assert b == ["in 0", "out 1"], b[:5]
        dst = WD / sample / key
        dst.mkdir(exist_ok=True)
        for file in (
            "input.dat",
            "run.log",
            "iterations.tsv",
            "bound.tsv",
            "single.tsv",
            "sim_upscaled.tsv",
            "altr.audit",
        ):
            shutil.copyfile(d / file, dst / file)
        row = {
            "sample": sample,
            "mode": mode,
            "layout": layout,
            "variant": variant,
            "step": step,
            "nstates": len(tab),
            "amg_solves": len(its),
            "amg_min": int(its[:, 1].min()),
            "amg_max": int(its[:, 1].max()),
            "permeability_m2": result["k_m2"],
            "sw_start": meta[meta[:, 0] == 1, 2][-1],
            "oil_end": 1 - meta[-1, 2],
            "tail_span": float(np.ptp(meta[-5:, 2])),
            "angles_sha256": sha(d / "altr.audit"),
            "occupancy_sha256": digest(buf),
            "pcsw_sha256": sha(d / "states.tsv"),
        }
        (dst / "result.json").write_text(json.dumps(row, indent=2) + "\n")
        print("PASS", sample, key, len(meta), row["oil_end"], flush=True)
        return row
    except Exception:
        shutil.copytree(
            d, WD / sample / ("failed_" + key), dirs_exist_ok=True, symlinks=True
        )
        print("FAIL", sample, key, flush=True)
        raise


def run(sample, workers=2):
    out = OUT / sample
    geom = json.loads((out / "geometry.json").read_text())
    spec = DOC["samples"][sample]
    counts = np.load(out / "wall_counts.npz")
    plans = []
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="x01-p2-") as tmp:
        work = Path(tmp)
        for filename, expected in geom["network_sha256"].items():
            shutil.copyfile(WD / sample / filename, work / filename)
            assert sha(work / filename) == expected
        np.savetxt(
            out / "angles.csv",
            np.column_stack(
                [
                    np.arange(1, geom["throats"] + 1),
                    *(angles(counts[k], spec, m) for m in MODES for k in LAYOUTS),
                ]
            ),
            delimiter=",",
            fmt="%.15g",
            header="id," + ",".join(m + "_" + k for m in MODES for k in LAYOUTS),
            comments="",
        )
        for mode in MODES:
            for k in LAYOUTS:
                for v in VARIANTS:
                    if mode == "uniform" and k != "original" and v != "main":
                        continue
                    plans.append(
                        (
                            sample,
                            mode,
                            k,
                            v,
                            work,
                            geom["pores"],
                            angles(counts[k], spec, mode),
                        )
                    )
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(lambda a: run_one(*a), plans))
        write(out / "runs.csv", rows)


if __name__ == "__main__":
    for s in sys.argv[1:] or SAMPLES:
        run(s, int(os.getenv("P2_THREADS", "2")))

"""Shared NumPy-only scoring for live simulations and the frozen responses."""

import csv

import numpy as np
from p2_freeze import BGS
from p2_freeze import OUT as OLD

CONDS = ["0", "1", "3", "5", "random", "high"]
MODELS = ["majority", "nearest", "mps", "wgan", "mt00", "mt01", "mt10", "mt11"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ref(s):
    runs = read(OLD / "summary.csv")
    target = next(
        float(r["oil_original"])
        for r in runs
        if r["sample"] == s and r["mode"] == "cos"
    )
    curve = [float(r[s + "_cos"]) for r in read(OLD / "imbibition.csv")]
    return np.r_[target, curve]


def aggregate(x, truth):
    # Empirical CRPS = E |X-y| - 0.5 E |X-X'| for the full ensemble, including ties.
    n = len(x)
    mae = np.abs(x - truth).mean(0)
    correction = ((2 * np.arange(n) - n + 1)[:, None] * np.sort(x, axis=0)).sum(0) / (
        n * n
    )
    crps = mae - correction
    assert crps.min() >= -1.0e-12
    crps = np.maximum(crps, 0.0)
    qlo, qhi = np.quantile(x, [0.05, 0.95], axis=0, method="linear")
    hits = (qlo <= truth) & (truth <= qhi)
    return {
        "oil_ref": truth[0],
        "oil_mean": x[:, 0].mean(),
        "oil_mae": mae[0],
        "abs_mean_oil_error": abs(x[:, 0].mean() - truth[0]),
        "oil_crps": crps[0],
        "oil_p05": qlo[0],
        "oil_p95": qhi[0],
        "oil_width90": qhi[0] - qlo[0],
        "oil_hit": int(hits[0]),
        "curve_mae": mae[1:].mean(),
        "curve_crps": crps[1:].mean(),
        "curve_width90": (qhi - qlo)[1:].mean(),
        "curve_hit_points": int(hits[1:].sum()),
        "curve_points": len(truth) - 1,
    }


def stats(s, method, tag, rows):
    record = {
        "core": s,
        "method": method,
        "condition": tag,
        "draws": len(rows),
        "unique_angles": len({r["angle_key"] for r in rows}),
        "eligible": int(rows[0]["eligible"]),
        "high": int(rows[0]["high"]),
    }
    for key in ["wall_mae", "high_mae", "macro_f1", "generate_sec", "run_sec"]:
        record[key] = np.mean([float(r[key]) for r in rows])
    for key in ["wall_mae", "high_mae", "macro_f1"]:
        record[key + "_sd"] = np.std([float(r[key]) for r in rows])
    record["peak_MiB"] = max(float(r["peak_MiB"]) for r in rows)
    return record


def pools(rows, flow):
    result = []
    for dataset, members in [("BGS", BGS), ("Ruhr4", ["Ruhr4"]), ("Ruhr8", ["Ruhr8"])]:
        for m in MODELS:
            for tag in CONDS:
                sel = [
                    r
                    for r in rows
                    if r["method"] == m
                    and r["condition"] == tag
                    and r["core"] in members
                ]
                assert len(sel) == len(members)
                row = {
                    "dataset": dataset,
                    "method": m,
                    "condition": tag,
                    "cores": len(sel),
                    "draws_per_core": sel[0]["draws"],
                }
                keys = ["wall_mae", "high_mae", "macro_f1", "generate_sec", "run_sec"]
                if flow:
                    keys += [
                        "oil_ref",
                        "oil_mean",
                        "oil_mae",
                        "abs_mean_oil_error",
                        "oil_crps",
                        "oil_width90",
                        "curve_mae",
                        "curve_crps",
                        "curve_width90",
                    ]
                for k in keys:
                    row[k] = np.mean([r[k] for r in sel])
                row["peak_MiB"] = max(r["peak_MiB"] for r in sel)
                for field in ("k3_dense_cpu_seconds", "k3_dense_wall_seconds"):
                    row[field] = np.mean([r[field] for r in sel])
                row["k3_process_peak_MiB"] = max(r["k3_process_peak_MiB"] for r in sel)
                if flow:
                    for k in ["oil_hit", "curve_hit_points", "curve_points"]:
                        row[k] = sum(r[k] for r in sel)
                result.append(row)
    return result

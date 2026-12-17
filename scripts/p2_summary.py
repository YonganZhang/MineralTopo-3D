"""Summarize only saturation and capillary pressure. No relative permeability output."""

import csv
import tarfile

import numpy as np
from p2_freeze import BGS, OUT, SAMPLES, SPLITS, WD, sha
from p2_run import LAYOUTS, MODES, PRO, write


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def state_path(k):
    s, m, l, v = k
    return OUT / s / f"{m}_{l}_{v}.csv"


def grid(cycle):
    lo, hi, step = PRO["pressure_grid_Pa"]
    return np.arange(0 if cycle == 1 else lo, hi + step, step)


def interpolate(states, cycle):
    path = [
        (float(r["Pc_Pa"]), float(r["Sw"])) for r in states if int(r["cycle"]) == cycle
    ]
    assert np.all(np.diff([pair[0] for pair in path]) * (1 if cycle == 1 else -1) >= 0)
    unique = dict(path)
    p, sw = np.array(sorted(unique.items())).T
    g = grid(cycle)
    assert p.min() <= g[0] and p.max() >= g[-1]
    return np.interp(g, p, sw)


def mae(a, b):
    return float(np.mean(abs(a - b)))


def summarize(samples):
    runs = {}
    series = {}
    audit = []
    contrasts = []
    summary = []
    for sample in samples:
        rows = load_csv(OUT / sample / "runs.csv")
        assert len(rows) == 39
        assert len({r["permeability_m2"] for r in rows}) == 1
        assert len({r["sw_start"] for r in rows if r["variant"] != "fine"}) == 1
        for r in rows:
            k = sample, r["mode"], r["layout"], r["variant"]
            assert k not in runs and r["sample"] == sample
            table = load_csv(state_path(k))
            assert int(r["nstates"]) == len(table)
            assert int(r["amg_max"]) == 100
            assert float(r["oil_end"]) == 1 - float(table[-1]["Sw"])
            runs[k] = r
            series[k] = [interpolate(table, c) for c in (1, 2)]
        for mode in MODES:
            for layout in LAYOUTS:
                k = sample, mode, layout, "main"
                other = (
                    ["repeat", "withkr"]
                    if mode != "uniform" or layout == "original"
                    else ["uniform_original"]
                )
                for what in other:
                    q = (
                        (*k[:3], what)
                        if what != "uniform_original"
                        else (sample, mode, "original", "main")
                    )
                    same = all(
                        runs[k][f] == runs[q][f]
                        for f in [
                            "angles_sha256",
                            "pcsw_sha256",
                            "occupancy_sha256",
                            "permeability_m2",
                        ]
                    )
                    assert (
                        same
                        and state_path(k).read_bytes() == state_path(q).read_bytes()
                    ), (k, q)
                    audit.append(
                        {
                            "sample": sample,
                            "mode": mode,
                            "layout": layout,
                            "against": what,
                            "points": runs[k]["nstates"],
                            "Pc_Sw_equal": True,
                            "element_states_equal": True,
                            "k_equal": True,
                        }
                    )
            orig = (sample, mode, "original", "main")
            group = []
            for layout in LAYOUTS[1:]:
                alt = (sample, mode, layout, "main")
                assert np.array_equal(series[orig][0], series[alt][0])
                delta = float(runs[alt]["oil_end"]) - float(runs[orig]["oil_end"])
                curve = mae(series[orig][1], series[alt][1])
                errors = []
                for key in (orig, alt):
                    # All uniform permutations share exactly the original input vector.
                    if mode == "uniform":
                        key = orig
                    for tag in ("fine", "repeat"):
                        test = (*key[:3], tag)
                        errors.append(
                            (
                                abs(
                                    float(runs[test]["oil_end"])
                                    - float(runs[key]["oil_end"])
                                ),
                                mae(series[test][1], series[key][1]),
                            )
                        )
                end_floor, curve_floor = np.max(errors, axis=0)
                contrast = {
                    "sample": sample,
                    "mode": mode,
                    "seed": layout,
                    "oil_original": runs[orig]["oil_end"],
                    "oil_shuffled": runs[alt]["oil_end"],
                    "delta_shuffled_minus_original": delta,
                    "abs_delta": abs(delta),
                    "endpoint_error": end_floor,
                    "endpoint_resolved": int(abs(delta) > end_floor),
                    "imbibition_mae": curve,
                    "curve_error": curve_floor,
                    "curve_resolved": int(curve > curve_floor),
                    "drainage_mae": 0.0,
                }
                contrasts.append(contrast)
                group.append(contrast)
            summary.append(
                {
                    "sample": sample,
                    "mode": mode,
                    "k_m2": runs[orig]["permeability_m2"],
                    "sw_before_imbibition": runs[orig]["sw_start"],
                    "oil_original": runs[orig]["oil_end"],
                    "oil_shuffled_mean": np.mean(
                        [float(r["oil_shuffled"]) for r in group]
                    ),
                    "mean_abs_delta": np.mean([r["abs_delta"] for r in group]),
                    "max_endpoint_error": max(r["endpoint_error"] for r in group),
                    "endpoint_resolved": sum(r["endpoint_resolved"] for r in group),
                    "mean_curve_mae": np.mean([r["imbibition_mae"] for r in group]),
                    "max_curve_error": max(r["curve_error"] for r in group),
                    "curve_resolved": sum(r["curve_resolved"] for r in group),
                }
            )
    return runs, series, audit, contrasts, summary


def main():
    runs, series, audit, contrasts, summary = summarize(SAMPLES)
    write(OUT / "summary.csv", summary)
    write(OUT / "contrasts.csv", contrasts)
    write(OUT / "checks.csv", audit)
    write(OUT / "runs.csv", list(runs.values()))
    for i, cycle in enumerate(["drainage", "imbibition"]):
        keys = [k for k in runs if k[3] == "main" and k[2] == "original"]
        write(
            OUT / f"{cycle}.csv",
            [
                dict(Pc_Pa=int(p), **{f"{k[0]}_{k[1]}": series[k][i][j] for k in keys})
                for j, p in enumerate(grid(i + 1))
            ],
        )
    stats = []
    for m in MODES:
        sel = [r for r in summary if r["sample"] in BGS and r["mode"] == m]
        assert len(sel) == 4
        stats.append(
            dict(
                mode=m,
                cores=4,
                **{
                    key: np.mean([float(r[key]) for r in sel])
                    for key in [
                        "oil_original",
                        "oil_shuffled_mean",
                        "mean_abs_delta",
                        "mean_curve_mae",
                    ]
                },
                **{
                    key: sum(r[key] for r in sel)
                    for key in ["endpoint_resolved", "curve_resolved"]
                },
            )
        )
    write(OUT / "bgs_equal_weight.csv", stats)
    with tarfile.open(OUT / "audit.tar.gz", "w:gz") as f:
        for s in SAMPLES:
            for p in sorted((WD / s).glob("net_*.dat")):
                f.add(p, arcname=f"{s}/{p.name}")
            for filename in ["net.mhd", "extract.log"]:
                f.add(WD / s / filename, arcname=f"{s}/{filename}")
        for key in runs:
            s, m, l, v = key
            path = state_path(key)
            f.add(path, arcname=f"{s}/{path.name}")
            stem = f"{m}_{l}_{v}"
            for filename in ["input.dat", "iterations.tsv", "bound.tsv"]:
                f.add(WD / s / stem / filename, arcname=f"{s}/{stem}/{filename}")
            if stem == "uniform_original_main":
                f.add(WD / s / stem / "single.tsv", arcname=f"{s}/single.tsv")
    with tarfile.open(OUT / "audit.tar.gz") as f:
        for key in runs:
            path = state_path(key)
            assert f.extractfile(f"{key[0]}/{path.name}").read() == path.read_bytes()
    print(
        "PASS split",
        sha(SPLITS),
        "runs",
        len(runs),
        "states",
        sum(int(r["nstates"]) for r in runs.values()),
    )
    for k in ["repeat", "withkr", "uniform_original"]:
        rows = [a for a in audit if a["against"] == k]
        print(
            "PASS",
            k,
            len(rows),
            "comparisons",
            sum(int(r["points"]) for r in rows),
            "points",
        )
    print(
        "PASS unrounded pressure and Sw, per-element fingerprints, grid support and archived traces"
    )


if __name__ == "__main__":
    main()

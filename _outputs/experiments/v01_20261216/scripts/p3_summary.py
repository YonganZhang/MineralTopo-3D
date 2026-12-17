"""Build equal-core summaries. Draws stay nested in the held-out core, including ties."""

import json
import sys

import numpy as np
from p2_run import write
from p3_data import CONDS, MODELS, OUT, SAMPLES, P, classes, design
from p3_tables import aggregate, pools, read, ref, stats


def main(flow=True):
    costs = {(x["core"], x["method"]): x for x in read(OUT / "cost.csv")}
    results = []
    per_class = []
    stability = []
    resources = []
    flows = []
    designs = []
    for s in SAMPLES:
        truth = ref(s)
        cache = {}
        for tag in CONDS:
            designs.append(
                {
                    "core": s,
                    "condition": tag,
                    "planes_native_z": " ".join(map(str, design(s)["planes"][tag])),
                    "mapped": design(s)["mapped"],
                    "high": design(s)["high"],
                    "min_high": design(s)["min_high"],
                }
            )
        for m in MODELS:
            rows = read(OUT / s / (m + "_metrics.csv"))
            train = (
                json.loads((OUT / s / (m + ".json")).read_text())
                if m in MODELS[3:]
                else {}
            )
            resources.append(
                {
                    "core": s,
                    "method": m,
                    "steps": train.get("steps", 0),
                    "train_sec": train.get("seconds", 0.0),
                    "train_peak_MiB": train.get("peak_rss_MiB", 0),
                    "setup_sec": rows[0]["setup_sec"],
                    "total_draws": len(rows),
                    "generate_sec": sum(float(r["generate_sec"]) for r in rows),
                    "inference_eval_peak_MiB": max(float(r["peak_MiB"]) for r in rows),
                }
            )
            for tag in CONDS:
                allrows = [r for r in rows if r["condition"] == tag]
                n = 1 if m in MODELS[:2] else 30
                assert len(allrows) == (
                    60 if n == 30 and tag == "3" and s in ("AH", "Ruhr8") else n
                )
                assert [int(r["draw"]) for r in allrows] == list(range(len(allrows)))
                assert len({r["seed"] for r in allrows}) == len(allrows)
                mainrows = allrows[:n]
                r = stats(s, m, tag, mainrows)
                for field in (
                    "dense_cpu_seconds",
                    "dense_wall_seconds",
                    "process_peak_MiB",
                ):
                    r["k3_" + field] = float(costs[s, m][field])
                for j, code in enumerate(classes(s)):
                    per_class.append(
                        {
                            "core": s,
                            "method": m,
                            "condition": tag,
                            "label": code,
                            "wall_mae": np.mean(
                                [float(row["wall_" + str(j)]) for row in mainrows]
                            ),
                            "f1": np.mean(
                                [float(row["f1_" + str(j)]) for row in mainrows]
                            ),
                        }
                    )
                if flow:
                    responses = []
                    for row in allrows:
                        key = row["angle_key"]
                        if key not in cache:
                            arr = np.load(P / s / "flow" / (key + ".npy"))
                            assert arr.shape == (1003,) and np.isfinite(arr).all()
                            cache[key] = arr
                        a = cache[key][:-1]
                        responses.append(a)
                        flows.append(
                            {
                                "core": s,
                                "method": m,
                                "condition": tag,
                                "draw": row["draw"],
                                "seed": row["seed"],
                                "angle_key": key,
                                "oil_end": a[0],
                                "oil_abs_error": abs(a[0] - truth[0]),
                                "curve_mae": np.abs(a[1:] - truth[1:]).mean(),
                            }
                        )
                    responses = np.vstack(responses)
                    r.update(aggregate(responses[:n], truth))
                results.append(r)
                if len(allrows) > n:
                    r60 = stats(s, m, tag, allrows)
                    if flow:
                        r60.update(aggregate(responses, truth))
                    for key in ["wall_mae", "high_mae", "macro_f1"] + (
                        [
                            "oil_mae",
                            "oil_crps",
                            "oil_width90",
                            "oil_hit",
                            "curve_mae",
                            "curve_crps",
                        ]
                        if flow
                        else []
                    ):
                        stability.append(
                            {
                                "core": s,
                                "method": m,
                                "condition": tag,
                                "metric": key,
                                "n30": r[key],
                                "n60": r60[key],
                                "difference": r60[key] - r[key],
                            }
                        )
        if flow:
            np.savez_compressed(
                OUT / s / "responses.npz",
                keys=np.array(list(cache)),
                responses=np.stack(list(cache.values())),
            )
    write(OUT / "design.csv", designs)
    write(OUT / "resources.csv", resources)
    write(OUT / "per_class.csv", per_class)
    write(OUT / "stability.csv", stability)
    write(OUT / "per_core.csv", results)
    grouped = pools(results, flow)
    write(OUT / "main.csv", grouped)
    effects = []
    for group in ["BGS", "Ruhr4", "Ruhr8"]:
        for tag in CONDS:
            cells = {
                r["method"]: r
                for r in grouped
                if r["dataset"] == group and r["condition"] == tag
            }
            for key in ["wall_mae", "high_mae", "macro_f1"] + (
                ["oil_mae", "curve_mae", "oil_crps"] if flow else []
            ):
                a, b, c, d = (cells["mt" + m][key] for m in ["00", "01", "10", "11"])
                effects.append(
                    {
                        "dataset": group,
                        "condition": tag,
                        "metric": key,
                        "wall_effect": ((c - a) + (d - b)) / 2,
                        "importance_effect": ((b - a) + (d - c)) / 2,
                        "interaction": d - c - b + a,
                        "full_minus_none": d - a,
                    }
                )
    write(OUT / "factorial.csv", effects)
    if flow:
        write(OUT / "flow_draws.csv", flows)
    print(
        "PASS",
        len(results),
        "core cells",
        len(grouped),
        "pooled rows",
        len(flows),
        "flow draws",
        flush=True,
    )


if __name__ == "__main__":
    main("--geometry-only" not in sys.argv)

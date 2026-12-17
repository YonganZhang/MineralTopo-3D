"""Repeatability, real-label null control, and sensitivity to saturation stepping."""

import ast
import csv
import json

import numpy as np
from flow import digest, extract, solve
from screen import OUT, RES, ROOT, WD, N, connected, write_table


def verify():
    runs = json.loads((OUT / "runs.json").read_text())
    stats = json.loads((OUT / "geometry.json").read_text())
    n, t = stats["pores"], stats["throats"]
    a = np.full(t, 45.0)
    pairs = list(csv.DictReader((OUT / "pairs.csv").open()))
    start = (3200 // RES - N) // 2
    x = np.load(ROOT / f"data/ruhr-{RES}um.npy", mmap_mode="r")[
        (slice(start, start + N),) * 3
    ].copy()
    y = x.copy()
    for row in pairs:
        for p, q in zip(
            ast.literal_eval(row["high_zyx"]), ast.literal_eval(row["low_zyx"])
        ):
            assert x[p] != x[q] and x[p] >= 3 and x[q] >= 3
            y[p], y[q] = x[q], x[p]
    np.testing.assert_array_equal(np.bincount(y.ravel()), np.bincount(x.ravel()))
    m = connected(y <= 2)
    assert digest(m.tobytes()) == stats["mask_sha"]
    check = WD / "null_reextract"
    check.mkdir(exist_ok=True)
    (~m).astype("u1").tofile(check / "net.raw")
    n2, edges = extract(check, (WD / "net.mhd").read_text())
    assert n == n2 and len(edges) == t
    for p in WD.glob("net_*.dat"):
        assert p.read_bytes() == (check / p.name).read_bytes()
    assert solve(check, "repeat", n, a) == stats["base"]
    print(
        "PASS real simultaneous label swaps, re-extraction, k, complete cycles",
        flush=True,
    )
    results = {}
    for name, r in runs.items():
        if not name.startswith("mixed"):
            continue
        angles = np.round(np.rad2deg(np.loadtxt(WD / name / "altr")[-t:]), 8)
        assert digest(angles.tobytes()) == r["angle_sha"]
        if name == "mixed_original":
            repeat = solve(WD, "repeat_mixed", n, a, altered=angles)
            assert all(repeat[k] == v for k, v in r.items() if k != "angle_sha")
            print("PASS deterministic mixed repeat", flush=True)
        result = solve(WD, "fine_" + name, n, a, altered=angles, step=0.01)
        assert result["k_m2"] == stats["base"]["k_m2"]
        results[name] = result
        print(name, result["oil_final"], result["plateau_span"], flush=True)
    rows = []
    for row in csv.DictReader((OUT / "results.csv").open()):
        if row["model"] != "mixed":
            continue
        h, l = results[row["high_run"]], results[row["low_run"]]
        assert h["drainage"] == l["drainage"]
        diff = round(h["oil_final"] - l["oil_final"], 6)
        rows.append(
            {
                "pair": row["pair"],
                "original": row["delta_oil"],
                "fine": diff,
                "change": round(diff - float(row["delta_oil"]), 6),
                "max_tail_span": max(h["plateau_span"], l["plateau_span"]),
                "max_kro": max(h["kr_o_final"], l["kr_o_final"]),
                "sw_drain": h["sw_drain"],
            }
        )
    write_table("step.csv", rows)
    (OUT / "fine.json").write_text(json.dumps(results, indent=2) + "\n")
    print("PASS 30 paired repeats at half step", flush=True)


if __name__ == "__main__":
    verify()

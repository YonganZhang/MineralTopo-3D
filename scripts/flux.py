"""Reproduce the 63 primary 8 um water-flow diagnostics on the same network and inputs."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from flow import ROOT, RUN
from occupancy import trace

OUT = ROOT / "_reports/p1_5"
BUILD = ROOT / ".work/p15"
EXE = BUILD / "pn-diag/bin/pnflow"
WD = RUN / "ruhr"


def simulation(key, cap):
    src = WD / key
    wd = BUILD / f"flux{cap}" / key
    wd.mkdir(exist_ok=True, parents=True)
    for p in WD.glob("net_*.dat"):
        if not (wd / p.name).exists():
            (wd / p.name).symlink_to(p)
    for f in ["init", "altr", "input.dat"]:
        shutil.copy(src / f, wd / f)
    for f in ["amg.tsv", "flux.tsv", "edges.tsv", "sim_upscaled.tsv"]:
        (wd / f).unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", P15_TRACE="1")
    if cap > 0:
        env["P15_MAXITER"] = str(cap)
    if key in ["weak_original", "mixed_18"] and not cap:
        env["P15_MATRIX"] = "1"
    with (wd / "run.log").open("wb") as log:
        subprocess.run(
            [EXE, "input.dat"],
            cwd=wd,
            env=env,
            timeout=180,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    np.testing.assert_array_equal(trace(wd), trace(src))
    dat = np.column_stack([np.loadtxt(wd / "amg.tsv"), np.loadtxt(wd / "flux.tsv")])
    assert np.isfinite(dat).all() and np.all(dat[:, 2] == (cap or 20))
    idx = dat[:, 6].argmax()
    sw, n, it, res, qi, qo, err = dat[idx]
    qnorm = dat[0, 5]
    threshold = np.maximum(dat[:, 4], dat[:, 5]) / qnorm
    assert np.isclose(
        float(
            re.search(r"Absolute permeability:\s*(\S+)", (wd / "run.log").read_text())[
                1
            ]
        ),
        5.82867e-15,
        rtol=1e-5,
        atol=0,
    )
    return {
        "run": key,
        "maxiter": int(it),
        "steps": len(dat),
        "worst_step": int(idx),
        "sw": sw,
        "n": int(n),
        "residual": res,
        "qin": qi,
        "qout": qo,
        "max_pct": err * 100,
        "kr_at_worst": (qi + qo) / 2 / qnorm,
        "max_abs_dq_per_Qsat": np.max(abs(dat[:, 4] - dat[:, 5])) / qnorm,
        "max_pct_above_1e_6": np.max(dat[threshold > 1e-6, 6]) * 100,
        "max_kr_if_over10": threshold[dat[:, 6] > 0.1].max(initial=0),
    }


def main():
    cap = int(sys.argv[1])
    keys = list(json.loads((ROOT / "_reports/p1/runs.json").read_text()))
    prior = {
        r["run"]: float(r["kr_enabled_water_residual_percent"])
        for r in csv.DictReader((ROOT / "_reports/p1/occupancy.csv").open())
    }
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(lambda k: simulation(k, cap), keys))
    if cap == 0:
        for r in rows:
            assert np.isclose(prior[r["run"]], r["max_pct"], rtol=0.006)
    with (OUT / f"flux-{cap or 20}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        "PASS",
        len(rows),
        "identical Pc-Sw traces, number over 10%:",
        sum(r["max_pct"] > 10 for r in rows),
    )
    print(
        {
            k: float(max(r[k] for r in rows))
            for k in [
                "max_pct",
                "max_abs_dq_per_Qsat",
                "max_pct_above_1e_6",
                "max_kr_if_over10",
            ]
        }
    )


if __name__ == "__main__":
    main()

"""Run pinned Imperial solvers, check actual assigned angles and archive full curves."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".work/pnflow/bin"
OUT = ROOT / "_reports/p1"
RUN = ROOT / ".work/runs"
for p in [OUT, RUN]:
    p.mkdir(exist_ok=True, parents=True)
ENV = dict(os.environ, OMP_NUM_THREADS="1", P1_AUDIT="1")


def digest(a):
    return hashlib.sha256(a).hexdigest()


def run(exe, arg, wd, log, *, binary=BIN, env=ENV):
    with log.open("wb") as f:
        subprocess.run(
            [binary / exe, arg],
            env=env,
            cwd=wd,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=420,
        )


def extract(wd, header):
    wd.mkdir(exist_ok=True, parents=True)
    (wd / "net.mhd").write_text(header)
    run("pnextract", "net.mhd", wd, wd / "extract.log")
    npore = int((wd / "net_node1.dat").read_text().split()[0])
    edges = np.loadtxt(wd / "net_link1.dat", skiprows=1)
    assert np.array_equal(edges[:, 0], np.arange(1, len(edges) + 1))
    return npore, edges


def solve(
    wd,
    name,
    npore,
    angles,
    sep=20,
    altered=None,
    limit=500000,
    step=0.02,
    *,
    relative=True,
    binary=BIN,
    env=ENV,
):
    # readSetCAs.h "all" reads radians including two reservoir placeholders.
    # Model 2: rec=(1+sep/pi)*ref-sep, adv=(1+sep/pi)*ref (clipped).
    d = wd / name
    d.mkdir(exist_ok=True)
    for p in wd.glob("net_*.dat"):
        if not (d / p.name).exists():
            (d / p.name).symlink_to(p)
    for phase, a in [
        ("init", angles),
        ("altr", angles if altered is None else altered),
    ]:
        assert np.all((a > 0) & (a < 180))
        np.savetxt(
            d / phase, np.deg2rad(np.r_[np.full(npore + 2, 45.0), a]), header="radians"
        )
    flags = "T T" if relative else "F F"
    (d / "input.dat").write_text(f"""NETWORK: F net;
TITLE: sim;
RAND_SEED: 1081;
cycle1: 0. {limit} {step} {flags};
cycle2: 1. -{limit} {step} {flags};
cycle1_BC: T F T T DP 1. 1.;
cycle2_BC: T F T T DP 1. 1.;
CALC_BOX: 0. 1.;
INIT_CONT_ANG: 1 30 30 -0.2 -3. rand 0.;
READ_INIT_CA: init all 2 {np.deg2rad(sep)};
READ_ALTR_CA: altr all 2 {np.deg2rad(sep)};
Water: 0.001 1 1000;
Oil: 0.001 1000 1000;
WaterOilInterface: 0.03;
""")
    for file in ["init.audit", "altr.audit", "sim_upscaled.tsv", "single.tsv"]:
        (d / file).unlink(missing_ok=True)
    run("pnflow", "input.dat", d, d / "run.log", binary=binary, env=env)
    for phase, a in [
        ("init", angles),
        ("altr", angles if altered is None else altered),
    ]:
        actual = np.loadtxt(d / (phase + ".audit"))
        adv = a * (1 + sep / 180)
        np.testing.assert_allclose(
            np.rad2deg(actual[:, 1:]),
            np.clip(np.c_[adv - sep, adv], 0, 180),
            atol=1e-10,
            rtol=0,
        )
        assert np.array_equal(actual[:, 0], np.arange(1, len(a) + 1))
    tab = (d / "sim_upscaled.tsv").read_text()
    k = float(re.search("sim_permeability:\\s*([^;]+)", tab)[1])
    curves = []
    for cycle in [1, 2]:
        section = tab.split(f"_cycle{cycle}:")[1].split("sim_")[0]
        curve = np.array(
            [
                [float(x) for x in l.split()]
                for l in section.splitlines()
                if re.match(r"^\s*\d+\.", l)
            ]
        )
        assert curve.shape[1] == (5 if relative else 3) and np.isfinite(curve).all()
        assert abs(abs(curve[-1, 1]) - limit) < 1 and np.all(
            (curve[:, 0] >= 0) & (curve[:, 0] <= 1)
        )
        curves.append(curve)
    dr, im = curves
    assert abs(dr[-1, 0] - im[0, 0]) <= 1e-6 and k > 0
    result = {
        "k_m2": k,
        "sw_drain": float(dr[-1, 0]),
        "oil_final": round(1 - float(im[-1, 0]), 6),
        "plateau_span": float(np.ptp(im[-5:, 0])),
        "kr_o_final": float(im[-1, 3]) if relative else None,
        "drainage": digest(dr.tobytes()),
        "imbibition": digest(im.tobytes()),
    }
    return result


def mini():
    wd = RUN / "mini"
    header = "DimSize = 40 40 40\nreplaceRange 0 255 0\nreset dx 1 1 1\n"
    header += "".join(
        f"Paint sphere {i} {j} {k} 11 1\n"
        for i in range(0, 41, 20)
        for j in range(0, 41, 20)
        for k in range(0, 41, 20)
    )
    n, e = extract(wd, header + "reset dx 2e-6 2e-6 2e-6\n")
    assert (n, len(e)) == (8, 20)
    # Two interior links selected by ID before any flow results.
    ids = [7, 8]
    a = np.full(len(e), 45.0)
    labels = np.full(len(e), 3)
    labels[7] = 4

    def map_ca(x, oil_angle):
        return np.where(x == 4, oil_angle, 45.0)

    b = map_ca(labels, 120.0)
    c = b.copy()
    c[ids] = c[ids[::-1]]
    cases = {
        "uniform": solve(wd, "uniform", n, map_ca(labels, 45.0)),
        "swapped": solve(wd, "swapped", n, map_ca(np.where(c == 120, 4, 3), 45.0)),
        "link8": solve(wd, "link8", n, b),
        "link9": solve(wd, "link9", n, c),
        "imb_only": solve(wd, "imb_only", n, a, altered=b),
        "no_hysteresis": solve(wd, "no_hysteresis", n, a, sep=0),
    }
    u = cases["uniform"]
    assert cases["swapped"] == u
    assert cases["link8"]["drainage"] != cases["link9"]["drainage"]
    assert cases["imb_only"]["drainage"] == u["drainage"]
    assert cases["imb_only"]["imbibition"] != u["imbibition"]
    assert all(cases["no_hysteresis"][s] != u[s] for s in ["drainage", "imbibition"])
    assert len({r["k_m2"] for r in cases.values()}) == 1
    for key, r in cases.items():
        r["observed_rec_adv_deg_8_9"] = {
            p: np.rad2deg(np.loadtxt(wd / key / (p + ".audit"))[ids, 1:])
            .round(8)
            .tolist()
            for p in ["init", "altr"]
        }
    (OUT / "mini.json").write_text(
        json.dumps(
            {"status": "PASS", "pores": n, "throats": len(e), "cases": cases}, indent=2
        )
        + "\n"
    )
    print(
        "PASS 40^3 | 8 pores 20 links | throat 8/9 | both angle files | hysteresis | uniform label swap",
        u,
        flush=True,
    )


if __name__ == "__main__":
    mini()

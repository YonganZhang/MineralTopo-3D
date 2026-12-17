"""Check that disabling relative permeability and resistivity leaves Pc-Sw unchanged."""

import json
import re
import shutil

import numpy as np
from flow import run
from screen import OUT, WD, write_table


def trace(directory):
    lines = (directory / "sim_upscaled.tsv").read_text().splitlines()
    return np.array(
        [
            list(map(float, line.split()[:2]))
            for line in lines
            if re.match(r"^\s*\d+\.", line)
        ]
    )


def main():
    rows = []
    for key in json.loads((OUT / "runs.json").read_text()):
        d = WD / ("occupancy_" + key)
        d.mkdir(exist_ok=True)
        for p in WD.glob("net_*.dat"):
            if not (d / p.name).exists():
                (d / p.name).symlink_to(p)
        for p in ["init", "altr"]:
            shutil.copy(WD / key / p, d / p)
        inp = (WD / key / "input.dat").read_text()
        assert inp.count(".02 T T;") == 2
        (d / "input.dat").write_text(inp.replace(".02 T T;", ".02 F F;"))
        run("pnflow", "input.dat", d, d / "run.log")
        before, after = trace(WD / key), trace(d)
        np.testing.assert_array_equal(before, after)
        err = max(
            float(v)
            for v in re.findall(
                r"Max water flow solver residual:\s*([\de+.-]+)",
                (WD / key / "run.log").read_text(),
            )
        )
        rows.append(
            {
                "run": key,
                "points": len(after),
                "max_abs_dSw": np.max(abs(before[:, 0] - after[:, 0])),
                "max_abs_dPc": np.max(abs(before[:, 1] - after[:, 1])),
                "oil_end": round(1 - after[-1, 0], 6),
                "kr_enabled_water_residual_percent": err,
            }
        )
    write_table("occupancy.csv", rows)
    print(
        "PASS",
        len(rows),
        "input vectors, identical full Pc-Sw traces with kr and RI disabled",
    )
    print(
        "Water flux imbalance >10% with kr enabled:",
        sum(r["kr_enabled_water_residual_percent"] > 10 for r in rows),
    )


if __name__ == "__main__":
    main()

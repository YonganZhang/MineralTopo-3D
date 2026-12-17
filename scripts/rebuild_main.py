"""Recompute main.csv from archived per-draw scores, costs and pnflow responses."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from p2_freeze import ROOT, SAMPLES
from p3_tables import CONDS, MODELS, aggregate, pools, read, ref, stats

OUT = ROOT / "_reports/p3"


def rebuild():
    costs = {(r["core"], r["method"]): r for r in read(OUT / "cost.csv")}
    cells = []
    for core in SAMPLES:
        folder = OUT / core
        truth = ref(core)
        with np.load(folder / "responses.npz") as f:
            # Last column records elapsed solver time.
            responses = dict(zip(f["keys"], f["responses"][:, :-1]))
        for method in MODELS:
            rows = read(folder / (method + "_metrics.csv"))
            n = 1 if method in MODELS[:2] else 30
            for tag in CONDS:
                selected = [r for r in rows if r["condition"] == tag][:n]
                if [int(r["draw"]) for r in selected] != list(range(n)):
                    raise ValueError(
                        (core, method, tag, "incomplete or unordered draws")
                    )
                cell = stats(core, method, tag, selected)
                for field in (
                    "dense_cpu_seconds",
                    "dense_wall_seconds",
                    "process_peak_MiB",
                ):
                    cell["k3_" + field] = float(costs[core, method][field])
                x = np.stack([responses[r["angle_key"]] for r in selected])
                cell.update(aggregate(x, truth))
                cells.append(cell)
    return pools(cells, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a new CSV after comparison")
    args = parser.parse_args()
    rows = rebuild()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    reference = OUT / "main.csv"
    expected = read(reference)
    if len(rows) != 144 or len(expected) != 144:
        raise ValueError("Expected 144 rows")
    for result, target in zip(rows, expected):
        if list(result) != list(target):
            raise ValueError("Unexpected column layout")
        for key, value in result.items():
            if isinstance(value, str):
                if value != target[key]:
                    raise ValueError((key, value, target[key]))
            else:
                np.testing.assert_allclose(
                    value,
                    float(target[key]),
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=False,
                    err_msg=key,
                )
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(data)
    print(
        "PASS 144 aggregate rows from 6552 primary draws. Byte identical:",
        data == reference.read_bytes(),
    )


if __name__ == "__main__":
    main()

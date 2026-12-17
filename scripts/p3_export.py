"""Materialize a particular P3 draw from observed planes, binary pore geometry and the saved decoder codes."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from p2_run import DOC, angles
from p3_data import CONDS, MODELS, OUT, SAMPLES, B, classes, design, native
from scipy import ndimage as ndi


def export(s, m, tag, r, path):
    d = OUT / s
    with (d / (m + "_metrics.csv")).open() as f:
        row = next(
            (
                t
                for t in csv.DictReader(f)
                if t["condition"] == tag and int(t["draw"]) == r
            ),
            None,
        )
    if row is None:
        raise ValueError("Draw not part of the frozen design")
    x = native(s)
    codes = classes(s)
    first = codes[0]
    n = len(x)
    planes = design(s)["planes"][tag]
    pore = x < first
    seen = np.where(pore, x, 0)
    seen[planes] = x[planes]
    wall = ndi.binary_dilation(pore) & ~pore
    if m == "nearest" and planes:
        dense = []
        for a in seen[planes]:
            ids = ndi.distance_transform_edt(
                a < first, return_indices=True, return_distances=False
            )
            dense.append(a[tuple(ids)])
        y = np.stack(dense)[np.abs(np.arange(n)[:, None] - planes).argmin(1)]
    else:
        key = "majority" if m == "nearest" else m
        tiles = np.load(d / (key + "_codes.npz"))[tag + "_" + str(r)]
        if m != "nearest":
            assert (
                hashlib.sha256(tiles.tobytes()).hexdigest()
                == row["tiles_or_volume_sha"]
            )
        y = np.empty_like(seen)
        for z in range(n):
            a = (
                tiles.reshape(n // B, n // B, n // B, 2)[z // B]
                .repeat(B, 0)
                .repeat(B, 1)
            )
            y[z] = first + np.where(wall[z], a[:, :, 1], a[:, :, 0])
    y[pore] = seen[pore]
    y[planes] = seen[planes]
    if m == "nearest":
        assert hashlib.sha256(y.tobytes()).hexdigest() == row["tiles_or_volume_sha"]
    assert np.array_equal(y < first, pore) and np.array_equal(y[planes], x[planes])
    g = np.load(d / "geometry.npz")
    labels = y[tuple(g["zyx"].T)]
    counts = np.stack(
        [
            np.bincount(
                g["throat"], weights=g["faces"] * (labels == k), minlength=len(g["b"])
            )
            for k in codes
        ],
        1,
    )
    a = angles(counts, DOC["samples"][s], "cos")
    assert hashlib.sha256(a.tobytes()).hexdigest() == row["angle_key"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, y)
    print("PASS shape, pore, slices and angle key", s, m, tag, r, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument("method", choices=MODELS)
    parser.add_argument("condition", choices=CONDS)
    parser.add_argument("draw", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.sample, args.method, args.condition, args.draw, args.output)

"""Geometry-only conditions and sufficient statistics for an 8-voxel two-region decoder."""

import json
import sys

import numpy as np
from p2_freeze import BGS, roi
from p2_inputs import labelled_block
from p3_geometry import DOC, OUT, SAMPLES, P
from p3_tables import CONDS, MODELS  # noqa: F401 - shared public protocol for P3 scripts
from scipy import ndimage as ndi

B = 8
STEPS = 1200


def design(s):
    return json.loads((OUT / s / "design.json").read_text())


def code(s):
    return s.split("_")[0]


def classes(s):
    return DOC["samples"][code(s)]["solid"]


def donors(s):
    return (
        [k for k in BGS if k != s] if s in BGS else [f"{s}_train{i}" for i in range(3)]
    )


def native(s):
    if "_train" in s:
        return labelled_block(
            code(s), role="train", outer="Ruhr", bounds=design(s)["train_bounds"]
        )
    spec = DOC["samples"][s]
    return roi(spec).transpose(np.argsort(spec["solver_transpose"]))


def order(w, n):
    z, y, x = (w.astype(np.int64) // B).T
    m = n // B
    return (z * m + y) * m + x


def features(pore, visible, labels, planes):
    """Only binary geometry and observed labels enter the conditioning tensor."""
    n = len(pore)
    m = n // B
    guide = np.zeros((m, m, m, len(labels)), np.float32)
    distance = np.ones(m, "f")
    if planes:
        for i in range(m):
            z = (i + 0.5) * B - 0.5
            idx = int(np.argmin(abs(np.asarray(planes) - z)))
            a = visible[idx]
            h = np.stack([(a == k).reshape(m, B, m, B).sum((1, 3)) for k in labels], -1)
            guide[i] = h / np.maximum(h.sum(-1, keepdims=True), 1)
            distance[i] = abs(z - planes[idx]) / n
    density = pore.reshape(m, B, m, B, m, B).mean((1, 3, 5), dtype="f")
    return np.concatenate(
        [
            density[..., None],
            np.broadcast_to(distance[:, None, None, None], (m, m, m, 1)),
            guide,
        ],
        -1,
    )


def prepare(s):
    x = native(s)
    labels = classes(s)
    n = len(x)
    m = n // B
    c = len(labels)
    pore = x < labels[0]
    wall = ndi.binary_dilation(pore) & ~pore
    hist = np.zeros((m**3, 2, c), "i4")
    for block in range(m):
        sl = slice(block * B, (block + 1) * B)
        a = x[sl]
        for j, k in enumerate(labels):
            tot = (a == k).reshape(B, m, B, m, B).sum((0, 2, 4)).ravel()
            h = ((a == k) & wall[sl]).reshape(B, m, B, m, B).sum((0, 2, 4)).ravel()
            hist[block * m * m : (block + 1) * m * m, :, j] = np.stack((tot - h, h), -1)
    geom = np.load(OUT / s / "geometry.npz")
    w = geom["zyx"]
    assert wall[tuple(w.T)].all()
    block = order(w, n)
    t = geom["throat"]
    f = geom["faces"]
    y = x[tuple(w.T)] - labels[0]
    groups = (block.astype("i8") * len(geom["b"]) + t) * c + y
    unique, inv = np.unique(groups, return_inverse=True)
    pair_block = unique // c // len(geom["b"])
    pair_t = unique // c % len(geom["b"])
    pair_y = unique % c
    count = np.bincount(inv, weights=f)
    important = np.zeros((m**3, c), "f")
    np.add.at(important, (pair_block, pair_y), count * geom["high"][pair_t])
    out = P / s
    out.mkdir(exist_ok=True)
    np.savez(
        out / "supervision.npz",
        hist=hist,
        block=pair_block,
        t=pair_t,
        y=pair_y,
        count=count.astype("f"),
        imp=important,
    )
    for tag, planes in design(s)["planes"].items():
        visible = x[planes].copy()
        visible[visible < labels[0]] = 0
        cond = features(pore, visible, labels, planes)
        np.save(out / f"input_{tag}.npy", cond)
    print("PASS", s, len(x), hist.sum(), len(unique), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or list(SAMPLES) + [
        x for k in SAMPLES[-2:] for x in donors(k)
    ]:
        prepare(s)

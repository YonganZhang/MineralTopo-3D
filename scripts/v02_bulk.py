"""Unobserved solid confusion matrices from native labels and frozen decoder codes."""

import hashlib
import sys

import numpy as np
from p3_data import MODELS, B, classes, design, native
from p3_generate import decode, interpolate
from p3_tables import read
from scipy import ndimage as ndi
from v02_common import CORES, OUT, folder


def evaluate(s):
    x = native(s)
    labels = classes(s)
    first, c, n = labels[0], len(labels), len(x)
    planes = design(s)["planes"]["3"]
    assert planes == [n // 4, n // 2, 3 * n // 4]
    pore = x < first
    unobserved = ~pore
    unobserved[planes] = False
    wall = ndi.binary_dilation(pore) & ~pore
    # Recount classes from the raw crop, excluding pore voxels and all observed planes.
    m = n // B
    hist = np.empty((m**3, 2, c), dtype="i8")
    for j, label in enumerate(labels):
        valid = (x == label) & unobserved
        for region in (0, 1):
            hist[:, region, j] = (
                (valid & (wall == region))
                .reshape(m, B, m, B, m, B)
                .sum((1, 3, 5))
                .ravel()
            )
    assert hist.sum() == unobserved.sum()
    truth = x[unobserved] - first
    assert np.array_equal(hist.sum((0, 1)), np.bincount(truth, minlength=c))
    matrices = {}
    for method in MODELS:
        root = folder(s, 0)
        rows = [
            r for r in read(root / (method + "_metrics.csv")) if r["condition"] == "3"
        ][:30]
        assert len(rows) == (1 if method in MODELS[:2] else 30)
        codes = {} if method == "nearest" else np.load(root / (method + "_codes.npz"))
        for draw, r in enumerate(rows):
            if method == "nearest":
                assert all((x[z] >= first).any() for z in planes)
                dense = interpolate(pore, x[planes], planes, first, 0)
                dense[pore] = x[pore]
                dense[planes] = x[planes]
                raw = dense
            else:
                raw = codes["3_" + str(draw)]
                assert raw.shape == (m**3, 2) and raw.max() < c
                conf = np.stack([hist[raw == j].sum(0) for j in range(c)], axis=1)
                if not draw:
                    dense = decode(x, pore, wall, planes, raw, first)
            assert hashlib.sha256(raw.tobytes()).hexdigest() == r["tiles_or_volume_sha"]
            if not draw:
                exact = np.bincount(
                    c * truth + dense[unobserved] - first, minlength=c * c
                ).reshape(c, c)
                if method == "nearest":
                    conf = exact
                np.testing.assert_array_equal(conf, exact)
            assert conf.sum() == len(truth)
            f1 = 2 * np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1))
            np.testing.assert_array_equal(
                f1, [float(r["f1_" + str(j)]) for j in range(c)]
            )
            matrices[f"{method}_{draw}"] = conf
        if method != "nearest":
            codes.close()
    dest = OUT / s
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "unobserved_confusion.npz", **matrices)
    a = matrices["majority_0"]
    print(
        "PASS",
        s,
        len(matrices),
        len(truth),
        np.trace(a) / a.sum(),
        a.sum(0),
        flush=True,
    )


if __name__ == "__main__":
    for sample in sys.argv[1:] or CORES:
        evaluate(sample)

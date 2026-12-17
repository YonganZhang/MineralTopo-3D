"""Comparable dense-volume cost including visible conditions, excluding scoring and disk I/O."""

import hashlib
import json
import resource
import sys
import time

import numpy as np
import torch
from p3_data import MODELS, OUT, SAMPLES, P, classes, design, features, native
from p3_generate import decode, generator, interpolate, predict, training, write
from scipy import ndimage as ndi


def measure(s, m):
    train = training(s)
    c = len(classes(s))
    first = classes(s)[0]
    net = None
    if m in MODELS[3:]:
        net = generator(c)
        net.load_state_dict(torch.load(OUT / s / (m + ".pt"), weights_only=True))
        net.eval()
    x = native(s)
    pore = x < first
    wall = ndi.binary_dilation(pore) & ~pore
    ids = design(s)["planes"]["3"]
    visible = x[ids].copy()
    visible[visible < first] = 0
    template = np.where(pore, x, 0)
    template[ids] = x[ids]
    elapsed = []
    for r in [0, 1, 2]:
        t = time.process_time()
        start = time.perf_counter()
        if m == "nearest":
            y = interpolate(pore, visible, ids, first, train[0])
            y[pore] = template[pore]
            y[ids] = template[ids]
        else:
            cond = features(pore, visible, classes(s), ids)
            tiles = predict(
                m, cond, c, 681300 + (r if m != "majority" else 0), train, net
            )
            y = decode(template, pore, wall, ids, tiles, first)
        elapsed.append([time.process_time() - t, time.perf_counter() - start])
        assert np.array_equal(y[pore], template[pore]) and np.array_equal(
            y[ids], visible + template[ids] * (visible == 0)
        )
        if r == 0:
            sig = hashlib.sha256(y.tobytes()).hexdigest()
            if m != "nearest":
                expected = np.load(P / s / (m + "_tiles.npz"))["3_0"]
                np.testing.assert_array_equal(tiles, expected)
                np.testing.assert_array_equal(cond, np.load(P / s / "input_3.npy"))
        del y
    ct, wt = np.median(elapsed, axis=0)
    stats = {
        "core": s,
        "method": m,
        "condition": "3",
        "dense_cpu_seconds": ct,
        "dense_wall_seconds": wt,
        "process_peak_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "dense_sha256": sig,
    }
    (P / s / (m + ".cost")).write_text(json.dumps(stats))
    print("PASS", s, m, ct, wt, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(*sys.argv[1:])
    else:
        write(
            OUT / "cost.csv",
            [
                json.loads((P / s / (m + ".cost")).read_text())
                for s in SAMPLES
                for m in MODELS
            ],
        )

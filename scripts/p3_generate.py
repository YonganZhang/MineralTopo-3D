"""Generate, hard-condition and score a compressed voxel-exact two-region reconstruction."""

import ctypes
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
import torch
from p2_run import DOC, angles, write
from p3_data import (
    CONDS,
    MODELS,
    OUT,
    STEPS,
    B,
    P,
    classes,
    design,
    donors,
    native,
    order,
)
from p3_train import generator
from scipy import ndimage as ndi
from scipy import sparse


def training(s):
    hist = []
    lib = []
    density = []
    for k in donors(s):
        h = np.load(P / k / "supervision.npz")["hist"]
        hist.append(h.sum((0, 1)))
        z = np.load(P / k / "input_0.npy")
        m = len(z)
        tile = h.argmax(-1).reshape(m, m, m, 2)
        tile[h.reshape(m, m, m, 2, -1).sum(-1) == 0] = 0
        lib.append(
            np.concatenate(
                [
                    tile[1:, 1:, 1:],
                    tile[1:, 1:, :-1],
                    tile[1:, :-1, 1:],
                    tile[:-1, 1:, 1:],
                ],
                -1,
            ).reshape(-1, 8)
        )
        density.append(z[1:, 1:, 1:, 0].ravel())
    return (
        int(np.sum(hist, axis=0).argmax()),
        np.vstack(lib).astype("i4"),
        np.concatenate(density).astype("f"),
    )


def predict(method, x, c, seed, train, model):
    n = len(x)
    pred = np.empty((n**3, 2), "u1")
    if method == "majority":
        pred.fill(train[0])
    elif method == "mps":
        _, lib, rho = train
        fn = ctypes.CDLL(str(P / "mps.so")).simulate
        fn.restype = None
        fn(
            seed,
            n,
            c,
            len(lib),
            *[ctypes.c_void_p(v.ctypes.data) for v in (lib, rho, x, pred)],
        )
    else:
        gen = torch.Generator().manual_seed(seed)
        inp = torch.from_numpy(x).permute(3, 0, 1, 2)[None]
        noise = torch.randn(1, 2, n, n, n, generator=gen)
        with torch.inference_mode():
            logits = model(torch.cat((inp, noise), 1)).movedim(1, -1).reshape(-1, 2, c)
            pred = (
                (logits - torch.empty(logits.shape).exponential_(generator=gen).log())
                .argmax(-1)
                .numpy()
                .astype("u1")
            )
    return pred


def decode(x, pore, wall, planes, tiles, first):
    """Exact expansion. x is accessed only at observed planes and pore voxels."""
    n = len(x)
    m = n // B
    result = np.empty_like(x)
    for z in range(n):
        y = tiles.reshape(m, m, m, 2)[z // B].repeat(B, 0).repeat(B, 1)
        result[z] = np.where(wall[z], y[..., 1], y[..., 0]) + first
    result[pore] = x[pore]
    result[planes] = x[planes]
    return result


def interpolate(pore, visible, planes, first, majority):
    if not planes:
        pred = np.full(pore.shape, majority + first, "u1")
    else:
        # Nearest plane with nearest solid in-plane infill at pore locations.
        dense = []
        for a in visible:
            if not (a >= first).any():
                dense.append(np.full_like(a, majority + first))
                continue
            indices = ndi.distance_transform_edt(
                a < first, return_distances=False, return_indices=True
            )
            dense.append(a[tuple(indices)])
        index = np.abs(np.arange(len(pore))[:, None] - planes).argmin(1)
        pred = np.array(dense)[index]
    pred[pore] = 0
    return pred


def counts(s, x, wall, planes, geom):
    c = len(classes(s))
    n = len(x)
    m = n // B
    hist = np.load(P / s / "supervision.npz")["hist"].copy()
    for z in planes:
        sl = hist[(z // B) * m * m : (z // B + 1) * m * m]
        for i, label in enumerate(classes(s)):
            for r in (0, 1):
                sl[:, r, i] -= (
                    ((x[z] == label) & (wall[z] == r))
                    .reshape(m, B, m, B)
                    .sum((1, 3))
                    .reshape(-1)
                    .astype("i4")
                )
    assert hist.min() >= 0
    w = geom["zyx"]
    t = geom["throat"]
    f = geom["faces"]
    block = order(w, n)
    truth = x[tuple(w.T)].astype("i4") - classes(s)[0]
    obs = np.isin(w[:, 0], planes)
    shape = (len(geom["b"]), c)

    def tally(y, selected):
        return np.bincount(
            t[selected] * c + y[selected], weights=f[selected], minlength=shape[0] * c
        ).reshape(shape)

    target = tally(truth, ~obs)
    locked = tally(truth, obs)
    A = sparse.csr_matrix(
        (f[~obs].astype(float), (t[~obs], block[~obs])), shape=(shape[0], m**3)
    )
    return hist, A, target, locked, tally, obs


def score(pred, target, high, conf):
    total = target.sum(1)
    ok = total > 0
    assert np.array_equal(total, pred.sum(1)) and (ok & high).any()
    err = abs(pred[ok] - target[ok]) / total[ok, None]
    diag = np.diag(conf)
    f1 = 2 * diag / np.maximum(1, conf.sum(0) + conf.sum(1))
    return dict(
        wall_mae=err.mean(),
        high_mae=err[high[ok]].mean(),
        macro_f1=f1.mean(),
        **{f"wall_{j}": v for j, v in enumerate(err.mean(0))},
        **{f"f1_{j}": v for j, v in enumerate(f1)},
    )


def run(s, method):
    out = OUT / s
    dest = out / (method + "_metrics.csv")
    if (
        dest.exists()
        and (P / s / (method + "_angles.npz")).exists()
        and (P / s / (method + "_tiles.npz")).exists()
        and not int(os.environ.get("P3_REFRESH", "0"))
    ):
        return
    start = time.perf_counter()
    train = training(s)
    c = len(classes(s))
    first = classes(s)[0]
    model = None
    if method in MODELS[3:]:
        stats = json.loads((out / (method + ".json")).read_text())
        assert stats["steps"] == STEPS and stats["training_only"] == donors(s)
        model = generator(c)
        model.load_state_dict(torch.load(out / (method + ".pt"), weights_only=True))
        model.eval()
    setup = time.perf_counter() - start
    x = native(s)
    pore = x < first
    wall = ndi.binary_dilation(pore) & ~pore
    geom = dict(np.load(out / "geometry.npz"))
    rows = []
    archive = {}
    realizations = {}
    for tag in CONDS:
        planes = design(s)["planes"][tag]
        cond = np.load(P / s / f"input_{tag}.npy")
        hist, A, target, locked, tally, obs = counts(s, x, wall, planes, geom)
        high = geom["high"]
        valid = target.sum(1) > 0
        nrep = (
            1
            if method in MODELS[:2]
            else (60 if tag == "3" and s in ("AH", "Ruhr8") else 30)
        )
        for r in range(nrep):
            seed = 681300 + r
            tm = time.perf_counter()
            if method == "nearest":
                dense = interpolate(pore, x[planes], planes, first, train[0])
                dense[pore] = x[pore]
                dense[planes] = x[planes]
                elapsed = time.perf_counter() - tm
                pred = tally(dense[tuple(geom["zyx"].T)].astype(int) - first, ~obs)
                use = ~pore
                use[planes] = False
                conf = np.bincount(
                    (x[use] - first) * c + dense[use] - first, minlength=c * c
                ).reshape(c, c)
                ident = hashlib.sha256(dense.tobytes()).hexdigest()
            else:
                tiles = predict(method, cond, c, seed, train, model)
                elapsed = time.perf_counter() - tm
                assert tiles.max() < c
                pred = A @ np.eye(c)[tiles[:, 1]]
                conf = np.bincount(
                    (tiles.reshape(-1, 1) + c * np.arange(c)).ravel(),
                    weights=hist.ravel(),
                    minlength=c * c,
                ).reshape(c, c)
                ident = hashlib.sha256(tiles.tobytes()).hexdigest()
                realizations[f"{tag}_{r}"] = tiles
                # Check compressed counts against direct voxel expansion for the first realization.
                if r == 0:
                    dense = decode(x, pore, wall, planes, tiles, first)
                    p = tally(dense[tuple(geom["zyx"].T)].astype(int) - first, ~obs)
                    np.testing.assert_array_equal(p, pred)
                    use = ~pore
                    use[planes] = False
                    exact = np.bincount(
                        (x[use] - first) * c + dense[use] - first, minlength=c * c
                    ).reshape(c, c)
                    np.testing.assert_array_equal(exact, conf)
            if r == 0:
                assert np.array_equal(dense[planes], x[planes]) and np.array_equal(
                    dense[pore], x[pore]
                )
                assert np.array_equal(dense < first, pore)
            metrics = score(pred, target, high, conf)
            a = angles(pred + locked, DOC["samples"][s], "cos")
            key = hashlib.sha256(a.tobytes()).hexdigest()
            archive[key] = a
            rows.append(
                dict(
                    sample=s,
                    method=method,
                    condition=tag,
                    draw=r,
                    seed=seed,
                    tiles_or_volume_sha=ident,
                    angle_key=key,
                    setup_sec=setup,
                    generate_sec=elapsed,
                    run_sec=time.perf_counter() - tm,
                    peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    eligible=int(valid.sum()),
                    high=int((valid & high).sum()),
                    **metrics,
                )
            )
        print("PASS", s, method, tag, nrep, len(archive), flush=True)
    np.savez_compressed(P / s / (method + "_tiles.npz"), **realizations)
    np.savez_compressed(P / s / (method + "_angles.npz"), **archive)
    temp = dest.with_suffix(".part")
    write(temp, rows)
    temp.replace(dest)


if __name__ == "__main__":
    run(*sys.argv[1:])

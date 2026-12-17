"""Generate paired three-plane draws. Use the original 100-iteration pnflow runner."""

import hashlib
import json
import os
import sys

import numpy as np
import p3_flow
import torch
from p2_run import DOC, angles, write
from p3_data import P, classes, design, donors, features, native
from p3_generate import counts, decode, predict
from p3_tables import read, ref
from p3_train import generator
from scipy import ndimage as ndi
from v02_common import CACHE, CORES, METHODS, OUT, SEEDS, folder


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def generate(s):
    x = native(s)
    c = len(classes(s))
    first = classes(s)[0]
    planes = design(s)["planes"]["3"]
    assert planes == DOC["observation"]["indices"][s]["3"]
    pore = x < first
    wall = ndi.binary_dilation(pore) & ~pore
    geom = dict(np.load(folder(s, 0) / "geometry.npz"))
    cond = features(pore, x[planes], classes(s), planes)
    np.testing.assert_array_equal(cond, np.load(P / s / "input_3.npy"))
    _, A, _, locked, tally, obs = counts(s, x, wall, planes, geom)
    vectors, codes, rows = {}, {}, []
    out = OUT / s
    work = CACHE / s
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        for m in METHODS:
            d = folder(s, i)
            stats = json.loads((d / (m + ".json")).read_text())
            assert stats["training_only"] == donors(s) and stats["steps"] == 1200
            if i:
                assert (stats["init_seed"], stats["sampling_seed"]) == SEEDS[i]
            else:
                archive = [
                    r for r in read(d / (m + "_metrics.csv")) if r["condition"] == "3"
                ][:30]
            model = generator(c)
            model.load_state_dict(torch.load(d / (m + ".pt"), weights_only=True))
            model.eval()
            for r in range(30):
                seed = 681300 + r
                tile = predict(m, cond, c, seed, None, model)
                pred = A @ np.eye(c)[tile[:, 1]]
                a = angles(pred + locked, DOC["samples"][s], "cos")
                key = digest(a)
                if not i:
                    assert (
                        digest(tile) == archive[r]["tiles_or_volume_sha"]
                        and key == archive[r]["angle_key"]
                    )
                    continue
                if r == 0:
                    y = decode(x, pore, wall, planes, tile, first)
                    assert np.array_equal(y[planes], x[planes]) and np.array_equal(
                        y[pore], x[pore]
                    )
                    assert np.array_equal(y < first, pore)
                    np.testing.assert_array_equal(
                        tally(y[tuple(geom["zyx"].T)].astype(int) - first, ~obs), pred
                    )
                vectors[key] = a
                codes[f"{i}_{m}_{r}"] = tile
                rows.append(
                    {
                        "core": s,
                        "seed_group": i,
                        "method": m,
                        "condition": 3,
                        "draw": r,
                        "seed": seed,
                        "tile_sha256": digest(tile),
                        "angle_key": key,
                    }
                )
    assert len(rows) == 240
    np.savez_compressed(out / "codes.npz", **codes)
    np.savez_compressed(work / "paired_angles.npz", **vectors)
    write(out / "paired_metrics.csv", rows)
    print(
        "PASS",
        s,
        "120 original draws identical, 240 new draws",
        len(vectors),
        "distinct",
        flush=True,
    )


def solve(s):
    # Group all eight generators under a single work key to deduplicate exact angle inputs.
    p3_flow.P, p3_flow.OUT, p3_flow.MODELS = CACHE, OUT, ["paired"]
    work = CACHE / s
    out = OUT / s
    with np.load(work / "paired_angles.npz") as f:
        vectors = {k: f[k] for k in f.files}
    with np.load(folder(s, 0) / "responses.npz") as f:
        prior = dict(zip(f["keys"], f["responses"]))
    overlap = set(prior) & set(vectors)
    flow = work / "flow"
    flow.mkdir(exist_ok=True)
    for key in overlap:
        np.save(flow / (key + ".npy"), prior[key])
    p3_flow.run(s, int(os.getenv("P3_SOLVERS", "8")))
    responses = np.stack([np.load(flow / (k + ".npy")) for k in vectors])
    assert np.isfinite(responses).all() and responses.shape == (len(vectors), 1003)
    np.savez_compressed(
        out / "responses.npz",
        keys=np.array(list(vectors)),
        angle_deg=np.stack(list(vectors.values())),
        responses=responses[:, :-1],
        from_v01=np.array([k in overlap for k in vectors]),
    )
    print(
        "PASS",
        s,
        "new inputs",
        len(vectors) - len(overlap),
        "overlap",
        len(overlap),
        "reference",
        ref(s)[0],
        flush=True,
    )


if __name__ == "__main__":
    for sample in sys.argv[2:] or CORES:
        assert sample in CORES
        {"generate": generate, "solve": solve}[sys.argv[1]](sample)

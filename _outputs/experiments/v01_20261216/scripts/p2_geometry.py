"""Build fixed test networks and evaluate the original and volume-preserving controls."""

import gzip
import json
import sys

import numpy as np
from flow import digest, extract
from p2_freeze import OUT, SAMPLES, SPLITS, WD, roi
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from screen import connected


def network(name):
    doc = json.loads(SPLITS.read_text())
    spec = doc["samples"][name]
    x = roi(spec)
    d = WD / name
    out = OUT / name
    for path in (d, out):
        path.mkdir(exist_ok=True, parents=True)
    pore = np.isin(x, spec["pore"])
    mask = connected(pore)
    assert mask.any()
    if len(spec["pore"]) == 2:
        assert not connected(x == 1).any()
    (~mask).astype("u1").tofile(d / "net.raw")
    size = len(mask)
    dx = spec["voxel_um"] * 1e-6
    n, edges = extract(
        d,
        f"""ObjectType = Image
NDims = 3
DimSize = {size} {size} {size}
ElementSpacing = {dx} {dx} {dx}
ElementType = MET_UCHAR
ElementDataFile = net.raw
write_throats true
write_cnm true
""",
    )
    nt = len(edges)
    with gzip.open(d / "net_throats.raw.gz") as f:
        raw = np.frombuffer(f.read(), "<i4").reshape(x.shape)
    points = np.argwhere(raw > 0)
    tid = raw[tuple(points.T)] - 1
    points -= 1
    assert points.min() >= 0 and mask[tuple(points.T)].all() and tid.max() < nt
    # Map solid voxel to one throat and count only faces contacting the spanning mask.
    faces = ndi.convolve(
        mask.astype("u1"),
        ndi.generate_binary_structure(3, 1).astype("u1"),
        mode="constant",
    )
    wall = np.argwhere((faces > 0) & ~pore)
    dist, idx = cKDTree(points).query(wall, distance_upper_bound=2.501)
    valid = np.isfinite(dist)
    t = tid[idx[valid]]
    internal = edges[:, 1:3].min(axis=1) > 0
    use = internal[t]
    w = wall[valid][use]
    t = t[use]
    weights = faces[tuple(w.T)]
    assert weights.min() > 0 and weights.max() <= 6
    np.savez_compressed(
        out / "wall.npz", zyx=w.astype("u2"), throat=t + 1, faces=weights
    )
    solid = np.flatnonzero(~pore)
    labels = x.ravel()[solid]
    counts = np.bincount(labels)
    assert np.array_equal(np.flatnonzero(counts), spec["solid"])
    data = {}
    for seed in [None, *doc["protocol"]["permutations"]]:
        if seed is None:
            volume = x
        else:
            volume = x.copy()
            volume.ravel()[solid] = np.random.Generator(
                np.random.PCG64(seed)
            ).permutation(labels)
            assert np.array_equal(np.bincount(volume.ravel()), np.bincount(x.ravel()))
            assert np.array_equal(volume[pore], x[pore])
        y = volume[tuple(w.T)]
        hist = np.stack(
            [
                np.bincount(t, weights=weights * (y == label), minlength=nt)
                for label in spec["solid"]
            ],
            axis=1,
        ).astype("i4")
        key = "original" if seed is None else str(seed)
        assert hist.sum() == weights.sum()
        data[key] = hist
    np.savez_compressed(out / "wall_counts.npz", **data)
    totals = data["original"].sum(1)
    assert all(np.array_equal(h.sum(1), totals) for h in data.values())
    info = {
        "sample": name,
        "pores": n,
        "throats": nt,
        "internal": int(internal.sum()),
        "mapped": int((totals > 0).sum()),
        "all_pore_voxels": int(pore.sum()),
        "spanning_voxels": int(mask.sum()),
        "wall_faces": int(faces[~pore].sum()),
        "mapped_faces": int(weights.sum()),
        "label_counts": {str(k): int(counts[k]) for k in spec["solid"]},
        "mask_sha256": digest(mask.tobytes()),
        "network_sha256": {
            p.name: digest(p.read_bytes()) for p in sorted(d.glob("net_*.dat"))
        },
    }
    assert len(info["network_sha256"]) == 4
    (out / "geometry.json").write_text(json.dumps(info, indent=2) + "\n")
    print("PASS", name, n, nt, info["mapped"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or SAMPLES:
        network(name)

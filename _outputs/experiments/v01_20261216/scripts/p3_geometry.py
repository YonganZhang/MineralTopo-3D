"""Mask-only throat ranking, training ROIs and slice selection for the locked P3 benchmark."""

import gzip
import json
import sys

import numpy as np
from flow import ENV, extract, solve
from p2_freeze import ROOT, SAMPLES, SPLITS, sha
from p2_inputs import DOC, labelled_block
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree
from screen import connected

P = ROOT / ".work/p3"
OUT = ROOT / "_reports/p3"
OUT.mkdir(exist_ok=True, parents=True)
P.mkdir(exist_ok=True, parents=True)
OLD = ROOT / "_reports/p2"
BIN = ROOT / ".work/p15/pn-diag/bin"
LOCK = "053ffbd5a378def3f5e0e56a0aeb5ad2baddfdf9db6570a309e1f4f637af7d91"
assert sha(SPLITS) == LOCK


def rank(path):
    tab = np.loadtxt(path)
    i, j = tab[:, 1:3].astype(int).T
    g = tab[:, 3] / 0.03
    assert g.min() > 0
    n = max(i.max(), j.max()) + 1
    A = sparse.csr_matrix((g, (i, j)), shape=(n, n))
    A = A + A.T
    L = sparse.csgraph.laplacian(A).tocsc()
    _, labels = sparse.csgraph.connected_components(A)
    assert labels[0] == labels[1]
    # Inactive pores are unconstrained. Isolate them by pinning their pressure to zero.
    L = L + sparse.diags((labels != labels[0]).astype(float), format="csc")
    lu = splu(L[2:, 2:])
    p = np.r_[1.0, 0.0, lu.solve(-L[2:, 0].toarray().ravel())]
    loss = g * (p[i] - p[j]) ** 2
    G = loss.sum()
    b = np.zeros_like(loss)
    # Rank-one downdate of the Dirichlet energy. Omit roundoff-only zero-current links.
    live = np.flatnonzero(loss / G > 1.0e-20)
    for a in range(0, len(live), 48):
        ids = live[a : a + 48]
        u = np.zeros((n, len(ids)))
        u[i[ids], np.arange(len(ids))] = 1.0
        u[j[ids], np.arange(len(ids))] = -1.0
        resistance = (u[2:] * lu.solve(u[2:])).sum(0)
        den = 1 - g[ids] * resistance
        assert den.min() > 0, den.min()
        b[ids] = loss[ids] / G / den
    b[b < 1e-12] = 0
    assert b.max() < 1.00001
    # Verify extreme and typical removals by refactoring the deleted network.
    for k in np.unique(np.r_[b.argmax(), live[:: max(1, len(live) // 5)]]):
        v = g.copy()
        v[k] = 0
        mat = sparse.csr_matrix((v, (i, j)), shape=A.shape)
        mat = mat + mat.T
        mat.eliminate_zeros()
        _, cc = sparse.csgraph.connected_components(mat)
        free = np.flatnonzero((cc == cc[0]) & (np.arange(n) > 1))
        m = sparse.csgraph.laplacian(mat).tocsr()
        q = np.zeros(n)
        q[0] = 1
        q[free] = spsolve(m[free][:, free], -m[free, 0].toarray().ravel())
        assert abs(b[k] - (1 - v @ ((q[i] - q[j]) ** 2) / G)) < 1e-7
    return np.minimum(b, 1.0)


def save(name, w, t, f, b, n, outer=None):
    d = OUT / name
    d.mkdir(exist_ok=True)
    mapped = np.unique(t)
    high = np.zeros(len(b), bool)
    high[
        mapped[np.lexsort((mapped, -b[mapped]))[: int(np.ceil(0.1 * len(mapped)))]]
    ] = True
    assert b[high].min() > 0
    np.savez_compressed(
        d / "geometry.npz",
        zyx=w.astype("u2"),
        throat=t.astype("i4"),
        faces=f.astype("u1"),
        b=b,
        high=high,
    )
    density = np.bincount(w[:, 0], weights=f * high[t], minlength=n)
    top = []
    for z in np.argsort(-density, kind="stable"):
        if all(abs(z - other) >= n // 8 for other in top):
            top.append(int(z))
        if len(top) == 3:
            break
    assert len(top) == 3
    rng = np.random.default_rng(67304)
    rand = sorted(map(int, rng.choice(n, 3, replace=False)))
    planes = {str(k): [(i + 1) * n // (k + 1) for i in range(k)] for k in (0, 1, 3, 5)}
    planes.update(random=rand, high=sorted(top))
    obj = {
        "sample": name,
        "train_bounds": outer,
        "planes": planes,
        "high": int(high.sum()),
        "mapped": len(mapped),
        "min_high": float(b[high].min()),
        "max_b": float(b.max()),
        "geometry_sha": sha(d / "geometry.npz"),
    }
    (d / "design.json").write_text(json.dumps(obj, indent=2) + "\n")
    print("PASS", name, obj["high"], obj["planes"]["high"], flush=True)


def test(name):
    spec = DOC["samples"][name]
    w = np.load(OLD / name / "wall.npz")
    zyx = w["zyx"][:, np.argsort(spec["solver_transpose"])]
    b = rank(ROOT / ".work/p2" / name / "uniform_original_main/single.tsv")
    save(
        name, zyx, w["throat"] - 1, w["faces"], b, spec["roi"][0][1] - spec["roi"][0][0]
    )


def training(name):
    dx = DOC["samples"][name]["voxel_um"]
    n = 512 // dx
    total = 3200 // dx
    starts = np.arange(0, total - n + 1, n).tolist()
    zs = range(total - n, 768 // dx - 1, -n)
    candidates = [(z, y, x) for z in zs for y in starts for x in starts]
    np.random.default_rng(725).shuffle(candidates)
    count = 0
    for loc in candidates:
        bounds = [[int(a), int(a) + n] for a in loc]
        try:
            x = labelled_block(name, role="train", outer="Ruhr", bounds=bounds)
        except ValueError:
            continue
        pore = x <= 2
        mask = connected(pore)
        if mask.sum() < (10000 if dx == 4 else n**3 * 0.004):
            continue
        label = f"{name}_train{count}"
        wd = P / label
        wd.mkdir(exist_ok=True)
        (~mask).astype("u1").tofile(wd / "net.raw")
        header = (ROOT / ".work/p2" / name / "net.mhd").read_text()
        header = (
            "\n".join(
                f"DimSize = {n} {n} {n}" if line.startswith("DimSize") else line
                for line in header.splitlines()
            )
            + "\n"
        )
        pores, edges = extract(wd, header)
        if len(edges) < 30:
            continue
        solve(
            wd,
            "base",
            pores,
            np.full(len(edges), 45.0),
            relative=False,
            binary=BIN,
            env=dict(ENV, P2_STATES="1"),
        )
        b = rank(wd / "base/single.tsv")
        with gzip.open(wd / "net_throats.raw.gz") as raw:
            v = np.frombuffer(raw.read(), "<i4").reshape(x.shape)
        seed = np.argwhere(v > 0)
        ids = v[tuple(seed.T)] - 1
        seed -= 1
        assert mask[tuple(seed.T)].all()
        f = ndi.convolve(
            mask.astype("u1"),
            ndi.generate_binary_structure(3, 1).astype("u1"),
            mode="constant",
        )
        wall = np.argwhere((f > 0) & ~pore)
        dist, idx = cKDTree(seed).query(wall, distance_upper_bound=2.501)
        valid = np.isfinite(dist)
        t = ids[idx[valid]]
        keep = edges[t, 1:3].min(1) > 0
        w = wall[valid][keep]
        previous = OUT / label / "design.json"
        if previous.exists():
            assert json.loads(previous.read_text())["train_bounds"] == bounds, (
                "Donor changed"
            )
        save(label, w, t[keep], f[tuple(w.T)], b, n, bounds)
        count += 1
        if count == 3:
            break
    assert count == 3, (name, count)


if __name__ == "__main__":
    for s in sys.argv[1:] or SAMPLES:
        if s.endswith("_train"):
            training(s[:-6])
        else:
            test(s)

"""Paired wall-patch screen. All selection uses geometry, mineral labels and single-phase flow only."""

import csv
import gzip
import json
import os
import shutil
from collections import defaultdict

import numpy as np
from flow import OUT, ROOT, RUN, digest, extract, solve
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

RES = int(os.getenv("RUHR_UM", "8"))
assert RES in (4, 8)
N = 1536 // RES
DX = RES * 1e-6
COMMON = os.getenv("RUHR_COMMON") == "1"
assert not COMMON or RES == 8
if COMMON or RES == 4:
    OUT = ROOT / "_reports/p1_5" / ("ruhr8-common" if COMMON else "ruhr4")
    OUT.mkdir(exist_ok=True, parents=True)
WD = RUN / ("ruhr8-common" if COMMON else ("ruhr4" if RES == 4 else "ruhr"))
WD.mkdir(exist_ok=True)


def write_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def connected(mask):
    comp, _ = ndi.label(mask)
    ids = np.intersect1d(comp[:, :, 0], comp[:, :, -1])
    return np.isin(comp, ids[ids != 0])


def geometry():
    a = np.load(ROOT / f"data/ruhr-{RES}um.npy", mmap_mode="r")
    s = (len(a) - N) // 2
    x = a[s : s + N, s : s + N, s : s + N].copy()
    m = connected(x <= 2)
    assert m.any() and not connected(x == 1).any()
    (~m).astype("u1").tofile(WD / "net.raw")
    header = f"""ObjectType = Image
NDims = 3
DimSize = {N} {N} {N}
ElementSpacing = {DX} {DX} {DX}
ElementType = MET_UCHAR
ElementDataFile = net.raw
write_throats true
write_cnm true
"""
    n, edges = extract(WD, header)
    return x, m, n, edges


def sensitivity(n, edges):
    # pnflow reservoirs are nodes 0,1. Remove one edge and re-solve on
    # the inlet-connected component only, so isolated islands are harmless.
    tab = np.loadtxt(WD / "base/single.tsv")
    np.testing.assert_array_equal(tab[:, 0], edges[:, 0])
    np.testing.assert_array_equal(
        np.sort(tab[:, 1:3], axis=1), np.sort(edges[:, 1:3] + 1, axis=1)
    )
    # pnflow scales viscosity by 1/sigma, undo this for SI conductance.
    i, j = tab[:, 1:3].astype(int).T
    g = tab[:, 3] / 0.03
    assert np.all(g > 0)

    def total(skip):
        v = g.copy()
        if skip >= 0:
            v[skip] = 0.0
        A = sparse.csr_matrix((v, (i, j)), shape=(n + 2, n + 2))
        A = A + A.T
        A.eliminate_zeros()
        _, lbl = sparse.csgraph.connected_components(A, directed=False)
        if lbl[1] != lbl[0]:
            return 0.0
        L = sparse.csgraph.laplacian(A).tocsr()
        free = np.flatnonzero((lbl == lbl[0]) & (np.arange(n + 2) > 1))
        p = np.zeros(n + 2)
        p[0] = 1.0
        p[free] = spsolve(L[free][:, free], -L[free, 0].toarray().ravel())
        return np.dot(v, (p[i] - p[j]) ** 2)

    G = total(-1)
    Gminus = np.array([total(t) for t in range(len(i))])
    b = 1 - Gminus / G
    assert b.min() > -1e-10 and b.max() <= 1 and np.isfinite(b).all()
    b[np.abs(b) < 1e-12] = 0.0
    write_table(
        "conductance.csv",
        [
            {
                "id": t + 1,
                "node1": i[t],
                "node2": j[t],
                "g": g[t],
                "G": G,
                "G_minus": Gminus[t],
                "b": b[t],
                "radius_um": edges[t, 3] * 1e6,
                "shape": edges[t, 4],
                "length_um": edges[t, 5] * 1e6,
            }
            for t in range(len(i))
        ],
    )
    return b, G


def patches(x, mask, edges):
    # VThroats writes toxels at (i+1,j+1,k+1) into a padded volume,
    # exported at [0,N). Drop the missing positive edge planes.
    with gzip.open(WD / "net_throats.raw.gz") as f:
        raw = np.frombuffer(f.read(), "<i4").reshape(x.shape)
    seeds = np.argwhere(raw > 0)
    ids = raw[tuple(seeds.T)] - 1
    seeds -= 1
    assert seeds.min() >= 0 and mask[tuple(seeds.T)].all()
    faces = ndi.convolve(
        (x <= 2).astype("u1"),
        ndi.generate_binary_structure(3, 1).astype("u1"),
        mode="constant",
    )
    wall = np.argwhere((x > 2) & (faces > 0) & ndi.binary_dilation(mask))
    tree = cKDTree(seeds)
    dist, idx = tree.query(wall, distance_upper_bound=2.501)
    groups = defaultdict(list)
    for pt, k in zip(wall[np.isfinite(dist)], idx[np.isfinite(dist)]):
        if pt.min() > 0 and pt.max() < N - 1:
            groups[int(ids[k])].append(tuple(map(int, pt)))
    candidates = defaultdict(dict)
    dominant = np.zeros(len(edges), int)
    zyx = {}
    for t, pts in groups.items():
        if edges[t, 1:3].min() <= 0:
            continue
        zyx[t] = np.mean(seeds[ids == t], axis=0)
        hist = np.bincount([x[p] for p in pts], weights=[faces[p] for p in pts])
        dominant[t] = np.argmax(hist)
        pts = set(pts)
        # Grow contiguous patches by deterministic breadth-first search.
        for start in sorted(pts):
            mineral = int(x[start])
            if mineral not in [3, 4]:
                continue
            todo = [start]
            for p in todo:
                for axis in range(3):
                    for step in [-1, 1]:
                        q = list(p)
                        q[axis] += step
                        q = tuple(q)
                        if q in pts and x[q] == mineral and q not in todo:
                            todo.append(q)
                if len(todo) >= 6:
                    break
            for size in range(2, min(6, len(todo)) + 1):
                patch = todo[:size]
                area = sum(int(faces[p]) for p in patch)
                candidates[t].setdefault((mineral, size, area), patch)
    return candidates, dominant, zyx, faces


def match(edges, b, candidates, zyx):
    # Strict same 2 um diameter bin, <=10% mismatch; locality, length and
    # shape calipers. Exclude dead ends from both arms.
    d = edges[:, 3] * 2e6
    eligible = np.array(
        sorted(
            t
            for t in candidates
            if b[t] > 1e-10 and ((RES == 8 and not COMMON) or d[t] >= 8.0)
        )
    )
    options = []
    for hi in eligible:
        stratum = eligible[d[eligible] // 2 == d[hi] // 2]
        lower, upper = np.quantile(b[stratum], [0.25, 0.75])
        if b[hi] < upper:
            continue
        pool = stratum[(b[stratum] <= lower) & (b[stratum] < b[hi] / 10)]
        for lo in pool:
            ratio = max(d[hi], d[lo]) / min(d[hi], d[lo])
            axial = abs(zyx[hi][2] - zyx[lo][2]) / N
            dl = abs(np.log(edges[hi, 5] / edges[lo, 5]))
            ds = abs(edges[hi, 4] - edges[lo, 4])
            if ratio > 1.1 or axial > 0.25 or dl > np.log(2) or ds > 0.025:
                continue
            choices = []
            for key, p in candidates[hi].items():
                mineral, size, area = key
                q = candidates[lo].get((7 - mineral, size, area))
                if (
                    q
                    and (RES == 8 or area >= 8)
                    and (not COMMON or 128 <= area * RES**2 <= 304)
                ):
                    choices.append((size, area, mineral, p, q))
            if choices:
                cost = (ratio - 1) * 10 + axial * 4 + dl + ds * 40
                options.append((cost, -b[hi], int(hi), int(lo), max(choices)))
    pairs = []
    used = set()
    for cost, _, h, l, (size, area, mineral, p, q) in sorted(options):
        if {h, l} & used:
            continue
        used.update([h, l])
        pairs.append(
            {
                "pair": len(pairs) + 1,
                "high": h + 1,
                "low": l + 1,
                "b_high": b[h],
                "b_low": b[l],
                "d_high_um": d[h],
                "d_low_um": d[l],
                "d_bin_um": int(d[h] // 2) * 2,
                "voxels": size,
                "faces": area,
                "area_um2": area * RES**2,
                "original_high": mineral,
                "high_zyx": p,
                "low_zyx": q,
                "x_high": zyx[h][2],
                "x_low": zyx[l][2],
                "match_cost": cost,
            }
        )
        if len(pairs) == 30:
            break
    print(
        "active",
        len(eligible),
        "options",
        len(options),
        "pairs",
        len(pairs),
        flush=True,
    )
    if len(pairs) < 30:
        raise ValueError("insufficient matches")
    write_table("pairs.csv", pairs)
    return pairs, {"active": len(eligible), "options": len(options)}


def prepare():
    x, mask, n, e = geometry()
    base = solve(WD, "base", n, np.full(len(e), 45.0))
    b, G = sensitivity(n, e)
    k = G * 0.001 / (N * DX)
    print("Darcy", k, base["k_m2"], flush=True)
    np.testing.assert_allclose(k, base["k_m2"], rtol=1e-5)
    candidates, wall, zyx, faces = patches(x, mask, e)
    pairs, coverage = match(e, b, candidates, zyx)
    stats = {
        "pores": n,
        "throats": len(e),
        "percolating_voxels": int(mask.sum()),
        "total_pores": int((x <= 2).sum()),
        "k": k,
        "base": base,
        "coverage": coverage,
        "mapped": int((wall > 0).sum()),
        "mask_sha": digest(mask.tobytes()),
    }
    (OUT / "geometry.json").write_text(json.dumps(stats, indent=2) + "\n")
    return x, n, wall, faces, pairs, base


def screen():
    x, n, wall, faces, pairs, base = prepare()

    # Each selected throat is governed by its local contact patch, the others
    # by the dominant exposed mineral. Freeze ALL patches before simulations.
    def mapped(volume):
        field = wall.copy()
        for row in pairs:
            for side in ("high", "low"):
                pts = row[side + "_zyx"]
                labels = {int(volume[pt]) for pt in pts}
                assert (
                    len(labels) == 1
                    and sum(int(faces[pt]) for pt in pts) == row["faces"]
                )
                field[row[side] - 1] = labels.pop()
        return field

    orig = mapped(x)
    a = np.full(len(wall), 45.0)
    runs = {}

    def simulate(field, angle, key):
        angles = np.where(field == 4, angle, 45.0)
        h = digest(angles.tobytes())
        if h not in runs:
            r = solve(WD, key, n, a, altered=angles)
            assert base["k_m2"] == r["k_m2"] and base["drainage"] == r["drainage"]
            runs[h] = (key, r)
        return runs[h]

    same = simulate(orig, 45.0, "uniform")[1]
    assert same == base
    rows = []
    for pair in pairs:
        h, l = pair["high"] - 1, pair["low"] - 1
        y = x.copy()
        for p, q in zip(pair["high_zyx"], pair["low_zyx"]):
            y[p], y[q] = x[q], x[p]
        assert np.array_equal(y <= 2, x <= 2)
        changed = mapped(y)
        assert np.array_equal(np.flatnonzero(orig != changed), sorted([h, l]))
        assert np.array_equal(np.sort(orig), np.sort(changed))
        assert {orig[h], orig[l]} == {3, 4}
        high, low = (orig, changed) if orig[h] == 4 else (changed, orig)
        for model, angle in [("uniform", 45.0), ("mixed", 120.0), ("weak", 60.0)]:
            result = []
            for field in (high, low):
                name = model + ("_original" if field is orig else f"_{pair['pair']:02}")
                result.append(simulate(field, angle, name))
            (hi, A), (lo, B) = result
            plateau = (
                max(A["plateau_span"], B["plateau_span"]) <= 1e-5
                and max(A["kr_o_final"], B["kr_o_final"]) <= 1e-6
            )
            diff = round(A["oil_final"] - B["oil_final"], 6)
            rows.append(
                {
                    "pair": pair["pair"],
                    "model": model,
                    "high_run": hi,
                    "low_run": lo,
                    "oil_high": A["oil_final"],
                    "oil_low": B["oil_final"],
                    "delta_oil": diff,
                    "delta_Sor": diff if plateau else None,
                    "max_tail_span": max(A["plateau_span"], B["plateau_span"]),
                    "max_end_kro": max(A["kr_o_final"], B["kr_o_final"]),
                    "k_m2": A["k_m2"],
                    "sw_drain": A["sw_drain"],
                }
            )
        assert rows[-3]["delta_oil"] == 0
        print(pair["pair"], rows[-2]["delta_Sor"], rows[-1]["delta_Sor"], flush=True)
        write_table("results.csv", rows)
    (OUT / "runs.json").write_text(
        json.dumps(
            {key: dict(**r, angle_sha=h) for h, (key, r) in runs.items()}, indent=2
        )
        + "\n"
    )
    shutil.copy(WD / "base/bound.tsv", OUT / "bound-after.tsv")
    print(
        "PASS", len(rows), "contrasts", len(runs), "distinct input vectors", flush=True
    )


if __name__ == "__main__":
    screen()

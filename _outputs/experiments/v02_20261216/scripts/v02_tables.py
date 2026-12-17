"""Offline scoring and independent verification using only NumPy plus v01 and v02."""

import argparse
import csv
import hashlib
import io
import json

import numpy as np
from v02_common import BASE, CORES, FROZEN, METHODS, OUT, SEEDS, SPLITS, folder, sha

P2 = BASE / "_reports/p2"
P3 = BASE / "_reports/p3"
BGS = ("AH", "AL", "BH", "BL")
MODELS = ("majority", "nearest", "mps", "wgan", *METHODS)
TAGS = ("0", "1", "3", "5", "random", "high")
DOC = json.loads(SPLITS.read_text())
EPS = 1e-12


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def table(name, rows, check):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = OUT / name
    if check:
        assert p.read_bytes() == stream.getvalue().encode(), name
    else:
        assert not FROZEN
        p.write_text(stream.getvalue())
    print("PASS", name, len(rows))


def reference(s):
    endpoint = next(
        float(r["oil_original"])
        for r in read(P2 / "summary.csv")
        if r["sample"] == s and r["mode"] == "cos"
    )
    grid = read(P2 / "imbibition.csv")
    pc = np.array([int(r["Pc_Pa"]) for r in grid])
    y = np.array([float(r[s + "_cos"]) for r in grid])
    assert np.all(np.diff(y) <= 0) and y[0] > y[-1] and abs(1 - y[0] - endpoint) < EPS
    fraction = (y - y[-1]) / (y[0] - y[-1])
    mask = (fraction >= 0.05) & (fraction <= 0.95)
    assert len(y) == 1001 and mask.any()
    return np.r_[endpoint, y], mask, pc[mask]


def load_v01(s):
    with np.load(folder(s, 0) / "responses.npz") as a:
        return dict(zip(a["keys"], a["responses"][:, :-1]))


def select(s, m, tag):
    n = 1 if m in MODELS[:2] else 30
    rows = [
        r for r in read(folder(s, 0) / (m + "_metrics.csv")) if r["condition"] == tag
    ][:n]
    assert [int(r["seed"]) for r in rows] == list(range(681300, 681300 + n))
    return rows


def meanrow(rows, fields):
    return {k: np.mean([r[k] for r in rows]) for k in fields}


def measures(x, truth, mask):
    delta = abs(x - truth)
    return {
        "oil_mae": delta[:, 0].mean(),
        "curve_mae": delta[:, 1:].mean(),
        "transition_mae": delta[:, 1:][:, mask].mean(),
    }


def transition():
    cells = {
        (r["core"], r["method"], r["condition"]): r for r in read(P3 / "per_core.csv")
    }
    rows = []
    for s in CORES:
        truth, mask, pc = reference(s)
        cache = load_v01(s)
        group = []
        for m in MODELS:
            for tag in TAGS:
                x = np.stack([cache[r["angle_key"]] for r in select(s, m, tag)])
                scores = measures(x, truth, mask)
                for k in ("oil_mae", "curve_mae"):
                    assert abs(scores[k] - float(cells[s, m, tag][k])) < EPS
                group.append(
                    dict(
                        core=s,
                        cores=1,
                        method=m,
                        condition=tag,
                        draws_per_core=len(x),
                        transition_points=len(pc),
                        pc_min_pa=pc.min(),
                        pc_max_pa=pc.max(),
                        **scores,
                    )
                )
        for k in ("curve_mae", "transition_mae"):
            corr = np.corrcoef([r["oil_mae"] for r in group], [r[k] for r in group])[
                0, 1
            ]
            for r in group:
                r["r_oil_vs_" + k + "_48_cells"] = corr
        rows.extend(group)
    for m in MODELS:
        for tag in TAGS:
            group = [
                r
                for r in rows
                if r["core"] in BGS and r["method"] == m and r["condition"] == tag
            ]
            assert len(group) == 4
            rows.append(
                dict(
                    core="BGS",
                    cores=4,
                    method=m,
                    condition=tag,
                    draws_per_core=group[0]["draws_per_core"],
                    transition_points="",
                    pc_min_pa="",
                    pc_max_pa="",
                    **meanrow(group, ["oil_mae", "curve_mae", "transition_mae"]),
                    r_oil_vs_curve_mae_48_cells="",
                    r_oil_vs_transition_mae_48_cells="",
                )
            )
    return rows


def bulk():
    sources = {
        r["doi"]: r for r in json.loads((BASE / "data/manifest.json").read_text())
    }
    rows = []
    for s in CORES:
        spec = DOC["samples"][s]
        names = sources[spec["doi"]]["label_map"]
        labels = spec["solid"]
        totals = None
        with np.load(OUT / s / "unobserved_confusion.npz") as f:
            assert len(f.files) == 182
            for m in MODELS:
                draws = select(s, m, "3")
                mats = np.stack([f[f"{m}_{i}"] for i in range(len(draws))])
                assert (mats >= 0).all()
                if totals is None:
                    totals = mats[0].sum(1)
                assert (mats.sum(2) == totals).all() and totals.min() > 0
                diag = mats.diagonal(axis1=1, axis2=2)
                acc = diag.sum(1) / totals.sum()
                f1 = 2 * diag / (totals + mats.sum(1))
                np.testing.assert_allclose(
                    f1,
                    [[float(r[f"f1_{j}"]) for j in range(len(labels))] for r in draws],
                    atol=EPS,
                    rtol=0,
                )
                for j, label in enumerate(labels):
                    rows.append(
                        {
                            "core": s,
                            "cores": 1,
                            "method": m,
                            "condition": 3,
                            "draws_per_core": len(draws),
                            "label": label,
                            "mineral": names[str(label)],
                            "unobserved_solid_voxels": totals.sum(),
                            "label_support": totals[j],
                            "overall_solid_accuracy": acc.mean(),
                            "macro_f1": f1.mean(),
                            "mineral_f1": f1[:, j].mean(),
                        }
                    )
    for m in MODELS:
        for label in (2, 3):
            group = [
                r
                for r in rows
                if r["core"] in BGS and r["method"] == m and r["label"] == label
            ]
            assert len(group) == 4
            rows.append(
                dict(
                    core="BGS",
                    cores=4,
                    method=m,
                    condition=3,
                    draws_per_core=group[0]["draws_per_core"],
                    label=label,
                    mineral=group[0]["mineral"],
                    unobserved_solid_voxels=sum(
                        r["unobserved_solid_voxels"] for r in group
                    ),
                    label_support=sum(r["label_support"] for r in group),
                    **meanrow(
                        group, ["overall_solid_accuracy", "macro_f1", "mineral_f1"]
                    ),
                )
            )
    return rows


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def paired():
    cells, totals, weights = [], [], []
    for s in CORES:
        d = OUT / s
        truth, mask, _ = reference(s)
        prior = load_v01(s)
        with np.load(d / "responses.npz") as f:
            keys = f["keys"].tolist()
            cache = dict(zip(keys, f["responses"]))
            assert len(keys) == len(cache) == len(f["angle_deg"])
            assert [digest(a) for a in f["angle_deg"]] == keys
            assert f["responses"].shape == (len(keys), 1002)
            assert ((f["responses"] >= 0) & (f["responses"] <= 1)).all()
            np.testing.assert_array_equal(f["from_v01"], [k in prior for k in keys])
            for key in set(prior) & set(cache):
                np.testing.assert_array_equal(cache[key], prior[key])
        pairs = read(d / "paired_metrics.csv")
        assert len(pairs) == 240 and set(cache) == {r["angle_key"] for r in pairs}
        with np.load(d / "codes.npz") as codes:
            assert len(codes.files) == 240
            for r in pairs:
                code = codes[f"{r['seed_group']}_{r['method']}_{r['draw']}"]
                assert digest(code) == r["tile_sha256"]
                assert r["core"] == s and r["condition"] == "3"
        hits = len(set(prior) & set(cache))
        totals.append(
            {
                "core": s,
                "new_draws": 240,
                "unique_inputs": len(cache),
                "reused_v01": hits,
                "new_inputs": len(cache) - hits,
            }
        )
        for i, (init, sampling) in enumerate(SEEDS):
            matching = set()
            for m in METHODS:
                if i:
                    rows = [
                        r
                        for r in pairs
                        if int(r["seed_group"]) == i and r["method"] == m
                    ]
                    p = folder(s, i) / (m + ".pt")
                    meta = json.loads(p.with_suffix(".json").read_text())
                    old = json.loads((folder(s, 0) / (m + ".json")).read_text())
                    assert meta["test"] == s and meta["method"] == m
                    assert (
                        meta["training_only"] == old["training_only"]
                        and s not in meta["training_only"]
                    )
                    assert (
                        meta["steps"] == meta["trace"][-1][0] == 1200
                        and np.isfinite(meta["trace"]).all()
                    )
                    assert (meta["init_seed"], meta["sampling_seed"]) == (
                        init,
                        sampling,
                    )
                    matching.add((meta["init_sha256"], meta["schedule_sha256"]))
                    weights.append(
                        {
                            "core": s,
                            "seed_group": i,
                            "init_seed": init,
                            "sampling_seed": sampling,
                            "method": m,
                            "steps": 1200,
                            "path": str(p.relative_to(OUT.parent.parent)),
                            "bytes": p.stat().st_size,
                            "sha256": sha(p),
                            "init_sha256": meta["init_sha256"],
                            "schedule_sha256": meta["schedule_sha256"],
                        }
                    )
                else:
                    rows = select(s, m, "3")
                assert [int(r["draw"]) for r in rows] == list(range(30))
                assert [int(r["seed"]) for r in rows] == list(range(681300, 681330))
                x = np.stack([(cache if i else prior)[r["angle_key"]] for r in rows])
                cells.append(
                    dict(
                        core=s,
                        cores=1,
                        seed_group=i,
                        init_seed=init,
                        sampling_seed=sampling,
                        method=m,
                        condition=3,
                        draws_per_core=30,
                        unique_angles=len({r["angle_key"] for r in rows}),
                        **measures(x, truth, mask),
                    )
                )
            if i:
                assert len(matching) == 1
    assert len(weights) == len({r["path"] for r in weights}) == 48 and len(cells) == 72
    for i, (init, sampling) in enumerate(SEEDS):
        for m in METHODS:
            group = [
                r
                for r in cells
                if r["core"] in BGS and r["seed_group"] == i and r["method"] == m
            ]
            assert len(group) == 4
            cells.append(
                dict(
                    core="BGS",
                    cores=4,
                    seed_group=i,
                    init_seed=init,
                    sampling_seed=sampling,
                    method=m,
                    condition=3,
                    draws_per_core=30,
                    unique_angles="",
                    **meanrow(group, ["oil_mae", "curve_mae", "transition_mae"]),
                )
            )
    return cells, totals, weights


def stability(cells):
    bykey = {(r["core"], r["seed_group"], r["method"]): r for r in cells}
    rows = []
    for s in (*CORES, "BGS"):
        for metric in ("oil_mae", "curve_mae", "transition_mae"):
            a, b, c, d = [
                np.array([bykey[s, i, m][metric] for i in range(3)]) for m in METHODS
            ]
            for name, delta in [
                ("mt11-mt00", d - a),
                ("mt11-mt10", d - c),
                ("mt11-mt01", d - b),
                ("interaction", d - c - b + a),
            ]:
                signs = np.where(abs(delta) <= EPS, 0, np.sign(delta)).astype(int)
                nneg = int((signs < 0).sum())
                npos = int((signs > 0).sum())
                stable = (
                    "all_negative"
                    if nneg == 3
                    else "all_positive"
                    if npos == 3
                    else "all_tied"
                    if nneg + npos == 0
                    else "mixed_or_tied"
                )
                for i, (init, sampling) in enumerate(SEEDS):
                    rows.append(
                        {
                            "core": s,
                            "cores": 4 if s == "BGS" else 1,
                            "condition": 3,
                            "seed_group": i,
                            "init_seed": init,
                            "sampling_seed": sampling,
                            "metric": metric,
                            "contrast": name,
                            "mt00": a[i],
                            "mt01": b[i],
                            "mt10": c[i],
                            "mt11": d[i],
                            "difference": delta[i],
                            "sign": signs[i],
                            "mean_difference": delta.mean(),
                            "n_negative": nneg,
                            "n_positive": npos,
                            "n_tied": 3 - nneg - npos,
                            "direction": stable,
                        }
                    )
    return rows


def main(check):
    previous = transition()
    cells, totals, weights = paired()
    for r in cells:
        if not r["seed_group"]:
            v = next(
                z
                for z in previous
                if z["core"] == r["core"]
                and z["method"] == r["method"]
                and z["condition"] == "3"
            )
            assert all(
                abs(r[k] - v[k]) < EPS
                for k in ["oil_mae", "curve_mae", "transition_mae"]
            )
    table("transition_mae.csv", previous, check)
    table("bulk_accuracy.csv", bulk(), check)
    table("seed_cells.csv", cells, check)
    table("seed_stability.csv", stability(cells), check)
    table("solver_inputs.csv", totals, check)
    table("weights_sha256.csv", weights, check)
    print(
        "PASS new draws",
        sum(r["new_draws"] for r in totals),
        "new solver inputs",
        sum(r["new_inputs"] for r in totals),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the tables in a working checkout"
    )
    main(not parser.parse_args().write)

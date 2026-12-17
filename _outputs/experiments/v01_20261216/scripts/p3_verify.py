"""Offline integrity checks for the published tables, weights, designs and simulation responses."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_reports/p3"
P2 = ROOT / "_reports/p2"


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def equal(a, b):
    np.testing.assert_allclose(float(a), float(b), atol=1e-12, rtol=1e-11)


def verify(flow=True):
    path = ROOT / "data/splits.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() in (P2 / "freeze.log").read_text()
    )
    lock = json.loads(path.read_text())
    bgs = {row["test"] for row in lock["bgs"]["folds"]}
    classes = read(OUT / "per_class.csv")
    cells = read(OUT / "per_core.csv")
    main = read(OUT / "main.csv")
    assert len(cells) == 288 and len(main) == 144 and len(classes) == 960
    assert len(read(OUT / "resources.csv")) == 48
    if (OUT / "cost.csv").exists():
        assert len(read(OUT / "cost.csv")) == 48
    count = 0
    unique = 0
    for s, spec in lock["samples"].items():
        d = OUT / s
        meta = json.loads((d / "design.json").read_text())
        assert (
            meta["geometry_sha"]
            == hashlib.sha256((d / "geometry.npz").read_bytes()).hexdigest()
        )
        g = np.load(d / "geometry.npz")
        assert np.all(np.isfinite(g["b"])) and g["b"].min() >= 0 and g["b"].max() <= 1
        n = spec["roi"][0][1] - spec["roi"][0][0]
        assert meta["high"] == int(np.ceil(meta["mapped"] / 10))
        assert meta["high"] == int(g["high"].sum())
        for tag, ids in lock["observation"]["indices"][s].items():
            assert ids == meta["planes"][tag]
        assert min(np.diff(meta["planes"]["high"])) >= n // 8
        if s not in bgs:
            q = (
                ROOT
                / "_reports"
                / ("p1" if s == "Ruhr8" else "p1_5/ruhr4")
                / "conductance.csv"
            )
            direct = np.array([float(r["b"]) for r in read(q)])
            delta = abs(direct - g["b"]).max()
            assert delta < 1e-7
            print("PASS full deletion check", s, len(direct), delta)
        for method in ["wgan", "mt00", "mt01", "mt10", "mt11"]:
            rec = json.loads((d / (method + ".json")).read_text())
            assert (
                rec["test"] == s
                and rec["steps"] == 1200
                and rec["trace"][-1][0] == 1200
            )
            assert (d / (method + ".pt")).stat().st_size > 10000
            assert np.isfinite(rec["trace"]).all()
            peers = set(rec["training_only"])
            if s in bgs:
                assert peers == bgs - {s}
            else:
                assert len(peers) == 3
                for peer in peers:
                    bounds = json.loads((OUT / peer / "design.json").read_text())[
                        "train_bounds"
                    ]
                    physical = np.array(bounds) * spec["voxel_um"]
                    assert physical[0, 0] >= 768 and (physical <= 3200).all()
                    assert np.any((physical[:, 1] <= 576) | (physical[:, 0] >= 2624))
        if flow:
            raw = np.load(d / "responses.npz")
            resp = dict(zip(raw["keys"], raw["responses"]))
            angles = np.load(d / "angles.npz")
            assert np.array_equal(angles["keys"], raw["keys"])
            assert [
                hashlib.sha256(a.tobytes()).hexdigest() for a in angles["angle_deg"]
            ] == raw["keys"].tolist()
            assert raw["responses"].shape[1] == 1003
            assert (
                (raw["responses"][:, :1002] >= 0) & (raw["responses"][:, :1002] <= 1)
            ).all()
            assert len(resp) == len(raw["keys"])
            ref = next(
                float(r["oil_original"])
                for r in read(P2 / "summary.csv")
                if r["sample"] == s and r["mode"] == "cos"
            )
            ref_curve = np.array(
                [float(r[s + "_cos"]) for r in read(P2 / "imbibition.csv")]
            )
            assert np.isfinite(raw["responses"]).all()
        keys = set()
        for f in sorted(d.glob("*_metrics.csv")):
            rows = read(f)
            count += len(rows)
            keys.update(r["angle_key"] for r in rows)
            m = rows[0]["method"]
            if m != "nearest":
                with np.load(d / (m + "_codes.npz")) as codes:
                    assert len(codes.files) == len(rows)
                    for r in rows:
                        a = codes[r["condition"] + "_" + r["draw"]]
                        assert (
                            hashlib.sha256(a.tobytes()).hexdigest()
                            == r["tiles_or_volume_sha"]
                        )
                        assert a.shape == ((n // 8) ** 3, 2) and a.max() < len(
                            spec["solid"]
                        )
            for group in [r for r in cells if r["core"] == s and r["method"] == m]:
                tag = group["condition"]
                a = [r for r in rows if r["condition"] == tag]
                nmain = 1 if m in ("majority", "nearest") else 30
                assert len(a) == (
                    60 if nmain == 30 and tag == "3" and s in ("AH", "Ruhr8") else nmain
                )
                assert [int(r["seed"]) for r in a] == list(
                    range(681300, 681300 + len(a))
                )
                batch = a[:nmain]
                for key in ["wall_mae", "high_mae", "macro_f1"]:
                    vals = np.array([float(r[key]) for r in batch])
                    assert np.all((vals >= 0) & (vals <= 1))
                    equal(vals.mean(), group[key])
                cats = [
                    r
                    for r in classes
                    if r["core"] == s and r["condition"] == tag and r["method"] == m
                ]
                assert sorted(int(r["label"]) for r in cats) == spec["solid"]
                equal(np.mean([float(r["wall_mae"]) for r in cats]), group["wall_mae"])
                equal(np.mean([float(r["f1"]) for r in cats]), group["macro_f1"])
                if flow:
                    x = np.array([resp[r["angle_key"]] for r in batch])
                    oils = x[:, 0]
                    equal(np.abs(oils - ref).mean(), group["oil_mae"])
                    equal(np.abs(x[:, 1:1002] - ref_curve).mean(), group["curve_mae"])
                    equal(
                        np.abs(oils - ref).mean()
                        - 0.5 * abs(oils[:, None] - oils[None, :]).mean(),
                        group["oil_crps"],
                    )
                    curves = x[:, 1:1002]
                    qlo, qhi = np.percentile(curves, [5, 95], axis=0)
                    equal((qhi - qlo).mean(), group["curve_width90"])
                    assert ((qlo <= ref_curve) & (ref_curve <= qhi)).sum() == int(
                        group["curve_hit_points"]
                    )
                    # Direct pairwise check, independent of the order-statistic shortcut.
                    equal(
                        abs(curves - ref_curve).mean()
                        - 0.5 * abs(curves[:, None, :] - curves[None, :, :]).mean(),
                        group["curve_crps"],
                    )
                    lo, hi = np.percentile(oils, [5, 95])
                    equal(hi - lo, group["oil_width90"])
                    assert int(lo <= ref <= hi) == int(group["oil_hit"])
        if flow:
            assert set(resp) == keys
        unique += len(keys)
        print("PASS", s, "distinct flow inputs", len(keys))
    for group in main:
        rs = [
            r
            for r in cells
            if r["condition"] == group["condition"]
            and r["method"] == group["method"]
            and (
                r["core"] in bgs
                if group["dataset"] == "BGS"
                else r["core"] == group["dataset"]
            )
        ]
        assert len(rs) == int(group["cores"])
        for key in ["wall_mae", "high_mae", "macro_f1"] + (
            ["oil_mae", "oil_crps", "curve_mae", "curve_crps"] if flow else []
        ):
            equal(np.mean([float(r[key]) for r in rs]), group[key])
        if flow:
            assert sum(int(r["oil_hit"]) for r in rs) == int(group["oil_hit"])
    assert count == 6912
    if flow:
        assert len(read(OUT / "flow_draws.csv")) == count
    print(
        "PASS",
        count,
        "draws,",
        unique,
        "distinct inputs, 30 checkpoints, 288 cells and 144 aggregate rows. Flow verified:",
        flow,
    )


if __name__ == "__main__":
    verify("--geometry-only" not in sys.argv)

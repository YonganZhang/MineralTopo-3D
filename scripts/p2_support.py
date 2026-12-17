"""Cross-check direct mineral contacts on native arrays and quantify the training-only majority floor."""

import json

import numpy as np
from p2_freeze import BGS, OUT, SAMPLES, roi
from p2_run import DOC, write


def direct(x, pore, solid):
    result = np.zeros(len(solid), dtype=np.int64)
    for axis in range(3):
        a = np.moveaxis(x, axis, 0)
        for side, opp in ((a[:-1], a[1:]), (a[1:], a[:-1])):
            labels = opp[np.isin(side, pore)]
            counts = np.bincount(labels, minlength=max(solid) + 1)
            result += counts[solid]
    return result


def main():
    stats = []
    floors = []
    for s in SAMPLES:
        spec = DOC["samples"][s]
        native = roi(spec).transpose(np.argsort(spec["solver_transpose"]))
        solid = spec["solid"]
        contacts = direct(native, spec["pore"], solid)
        wall = np.load(OUT / s / "wall.npz")
        counts = np.load(OUT / s / "wall_counts.npz")["original"]
        zyx = wall["zyx"][:, np.argsort(spec["solver_transpose"])]
        classes = native[tuple(zyx.T)]
        t = wall["throat"] - 1
        for j, code in enumerate(solid):
            mapped = np.bincount(
                t, weights=(classes == code) * wall["faces"], minlength=len(counts)
            )
            np.testing.assert_array_equal(mapped, counts[:, j])
            stats.append(
                {
                    "sample": s,
                    "label": code,
                    "all_pore_faces": contacts[j],
                    "fraction_all": contacts[j] / contacts.sum(),
                    "mapped_faces": counts[:, j].sum(),
                    "mapped_throats": int((counts[:, j] > 0).sum()),
                    "mapped_total": len(counts[counts.sum(1) > 0]),
                }
            )
        if s not in BGS:
            continue
        peers = [
            json.loads((OUT / key / "geometry.json").read_text())["label_counts"]
            for key in BGS
            if key != s
        ]
        majority = max(solid, key=lambda c: sum(r[str(c)] for r in peers))
        for k, planes in DOC["observation"]["indices"][s].items():
            unobserved = ~np.isin(zyx[:, 0], planes)
            h = np.column_stack(
                [
                    np.bincount(
                        t,
                        weights=wall["faces"] * (classes == c) * unobserved,
                        minlength=len(counts),
                    )
                    for c in solid
                ]
            )
            h = h[h.sum(1) > 0]
            fractions = h / h.sum(1, keepdims=True)
            err = np.abs(fractions - (np.array(solid) == majority)).mean(1)
            floors.append(
                {
                    "sample": s,
                    "k": k,
                    "training_majority": majority,
                    "eligible_throats": len(h),
                    "nonzero_error_throats": int((err > 0).sum()),
                    "wall_fraction_mae": err.mean(),
                }
            )
        print("PASS", s, contacts.tolist(), counts.sum(0).tolist(), flush=True)
    write(OUT / "direct_contacts.csv", stats)
    write(OUT / "majority_floor.csv", floors)


if __name__ == "__main__":
    main()

"""Report changes in exposed composition under the solid-volume null, evaluation only."""

import json

import numpy as np
from p2_run import DOC, LAYOUTS, OUT, write


def main():
    rows = []
    for sample, spec in DOC["samples"].items():
        g = json.loads((OUT / sample / "geometry.json").read_text())
        counts = g["label_counts"]
        hist = np.load(OUT / sample / "wall_counts.npz")
        for col, code in enumerate(spec["solid"]):
            portions = {
                layout: hist[layout][:, col].sum() / g["mapped_faces"]
                for layout in LAYOUTS
            }
            rows.append(
                {
                    "sample": sample,
                    "label": code,
                    "solid_fraction": counts[str(code)] / sum(counts.values()),
                    "mapped_throat_fraction": g["mapped"] / g["internal"],
                    "mapped_wall_fraction": g["mapped_faces"] / g["wall_faces"],
                    "original_wall_fraction": portions["original"],
                    "mean_permuted_wall_fraction": float(
                        np.mean([portions[k] for k in LAYOUTS[1:]])
                    ),
                }
            )
    write(OUT / "exposure.csv", rows)


if __name__ == "__main__":
    main()

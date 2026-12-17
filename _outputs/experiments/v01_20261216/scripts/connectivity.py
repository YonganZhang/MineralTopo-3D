"""Six-neighbour spanning clusters along x for paired, concentric physical boxes."""

import csv

import numpy as np
from flow import OUT, ROOT
from scipy import ndimage as ndi


def check():
    records = []
    for dx in [8, 4]:
        a = np.load(ROOT / f"data/ruhr-{dx}um.npy", mmap_mode="r")
        for width in [1536, 3200] if dx == 8 else [1536]:
            n = width // dx
            s = (len(a) - n) // 2
            v = a[s : s + n, s : s + n, s : s + n]
            for label in [1, 2]:
                cc, ncc = ndi.label(v <= label)
                indices = np.intersect1d(cc[:, :, 0], cc[:, :, -1])
                spanning = indices[indices > 0]
                size = np.isin(cc, spanning).sum()
                records.append(
                    {
                        "voxel_um": dx,
                        "side_voxels": n,
                        "side_um": width,
                        "start": s,
                        "max_pore_label": label,
                        "n_components": ncc,
                        "n_spanning": len(spanning),
                        "spanning_voxels": size,
                    }
                )
                print(records[-1], flush=True)
    with (OUT / "connectivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    check()

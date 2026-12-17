"""Smoke test only. No inferred physical wetting or endpoint."""

import json
import re
import subprocess
from pathlib import Path

import numpy as np
from flow import ROOT

wd = ROOT / ".work/p15"
out = ROOT / "_reports/p1_5"
source = Path((wd / "lbdir").read_text().strip())
exe = source / "build/tests/lbpm_color_simulator"
bubble = wd / "bubble"
bubble.mkdir(parents=True, exist_ok=True)
with (bubble / "bubble.log").open("wb") as log:
    subprocess.run(
        [exe.parent / "TestColorBubble", source / "example/Bubble/input.db"],
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=bubble,
        timeout=180,
        check=True,
    )


def read(name):
    return np.fromfile(
        bubble / f"{name}.00000.raw", dtype="u1" if name == "Bubble" else "f8"
    ).reshape((82,) * 3)[1:-1, 1:-1, 1:-1]


stats = {}
for k in ["A", "B", "Phase", "Pressure", "Velocity_X", "Velocity_Y", "Velocity_Z"]:
    a = read(k)
    assert np.isfinite(a).all()
    stats[k] = [float(a.min()), float(a.max()), float(a.sum())]
print(stats, flush=True)
stats["initial_counts"] = np.bincount(read("Bubble").flatten()).tolist()
for name, index in [("A", 1), ("B", 2)]:
    assert (
        abs(stats[name][2] - stats["initial_counts"][index])
        / stats["initial_counts"][index]
        < 1e-8
    )
d = wd / "color"
d.mkdir(exist_ok=True)
x = np.load(ROOT / "data/ruhr-4um.npy", mmap_mode="r")[368:432, 368:432, 368:432]
# Periodic single-rank halo. Synthetic initial biphasic slab, signed solids.
ids = np.where(
    x <= 2, np.where(np.indices(x.shape)[0] < 32, 1, 2), -x.astype("i1")
).astype("i1")
np.pad(ids, 1, mode="wrap").tofile(d / "ID.00000")
template = (source / "example/Bubble/input.db").read_text()
db = (
    template.replace("L = 1, 1, 1", "voxel_length = 4.0")
    .replace("80, 80, 80", "64, 64, 64")
    .replace("timestepMax = 200", "timestepMax = 40")
    .replace("ComponentLabels = 0, 1, 2", "ComponentLabels = -3, -4, -5, -6, -7, -8")
    .replace(
        "ComponentAffinity = -1.0, 1.0, -1.0",
        "ComponentAffinity = 0.3, -0.3, 0.0, 0.0, 0.0, 0.0",
    )
)
(d / "input.db").write_text(db)
with (d / "color.log").open("wb") as log:
    subprocess.run(
        [exe, "input.db"],
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=d,
        timeout=180,
        check=True,
    )
s = (d / "color.log").read_text()
assert "voxel length = 4.000000" in s
assert "label=-3" in s and "label=-4" in s and "Lattice update rate" in s
assert not re.search(r"\b(nan|inf)\b", s, re.IGNORECASE)
stats["ruhr_ids"] = {str(int(k)): int((ids == k).sum()) for k in np.unique(ids)}
stats["cpu_color"] = "PASS: production binary ran with six signed solid labels"
(out / "lbpm.json").write_text(json.dumps(stats, indent=2) + "\n")
for p in [d / "input.db", d / "color.log", bubble / "bubble.log"]:
    (out / p.name).write_text(
        "\n".join(l.rstrip() for l in p.read_text().splitlines()).strip() + "\n"
    )

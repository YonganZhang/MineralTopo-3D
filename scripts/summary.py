"""Retain unrounded pair summaries and compress the raw solver evidence."""

import csv
import json
import re
import tarfile

import numpy as np
from flow import RUN
from screen import COMMON, OUT, RES, WD


def table(filename):
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))


def describe(values):
    x = np.array(values, float)
    assert len(x) == 30 and np.isfinite(x).all()
    return {
        "mean": x.mean(),
        "median": np.median(x),
        "minimum": x.min(),
        "maximum": x.max(),
        "positive": int((x > 0).sum()),
        "negative": int((x < 0).sum()),
        "zero": int((x == 0).sum()),
    }


def main():
    pairs = table("pairs.csv")
    assert len({r[s] for r in pairs for s in ["high", "low"]}) == 60
    results = table("results.csv")
    assert len(results) == 90
    summary = {
        s: describe([r["delta_Sor"] for r in results if r["model"] == s])
        for s in ("uniform", "weak", "mixed")
    }
    step = table("step.csv")
    assert all(
        float(r["max_tail_span"]) <= 1e-5 and float(r["max_kro"]) <= 1e-6 for r in step
    )
    summary["fine"] = describe([r["fine"] for r in step])
    summary["max_abs_step_change"] = max(abs(float(r["change"])) for r in step)
    summary["max_d_ratio"] = max(
        max(a, b) / min(a, b)
        for a, b in [(float(p["d_high_um"]), float(p["d_low_um"])) for p in pairs]
    )
    summary["face_range"] = [
        min(int(p["faces"]) for p in pairs),
        max(int(p["faces"]) for p in pairs),
    ]
    summary["voxel_range"] = [
        min(int(p["voxels"]) for p in pairs),
        max(int(p["voxels"]) for p in pairs),
    ]
    sets = json.loads((OUT / "runs.json").read_text())
    files = [WD / name for name in sets] + [
        WD / ("fine_" + k) for k in json.loads((OUT / "fine.json").read_text())
    ]
    for phase in ["water", "oil"]:
        values = [
            float(q)
            for d in files
            for q in re.findall(
                "Max " + phase + r" flow solver residual:\s*([\de+.-]+)",
                (d / "run.log").read_text(),
            )
        ]
        assert len(values) == 2 * len(files)
        summary[phase + "_max_residual_percent"] = max(values)
    with tarfile.open(OUT / "cycles.tar.gz", "w:gz") as tar:
        files.extend(
            [
                RUN / "mini" / k
                for k in (
                    json.loads((OUT / "mini.json").read_text())["cases"]
                    if RES == 8 and not COMMON
                    else []
                )
            ]
        )
        files.extend([WD / "repeat_mixed", WD / "null_reextract/repeat", WD / "base"])
        for d in files:
            for f in [
                "run.log",
                "sim_upscaled.tsv",
                "input.dat",
                "init",
                "altr",
                "init.audit",
                "altr.audit",
                "bound.tsv",
            ]:
                tar.add(d / f, arcname=str((d / f).relative_to(RUN)))
        for d in [WD, RUN / "mini"] if RES == 8 and not COMMON else [WD]:
            for f in [*d.glob("net_*.dat"), d / "net.mhd", d / "extract.log"]:
                tar.add(f, arcname=str(f.relative_to(RUN)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

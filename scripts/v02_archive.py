"""Seal the committed v02 increment without modifying v01 or any existing release."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

from v02_common import BASE, ROOT, sha

VERSION = "v02_20261216"
DATA = Path("_reports/p3_v02")
FILES = [
    str(DATA),
    "scripts/replay-v02.sh",
    *(
        f"scripts/v02_{s}.py"
        for s in ("common", "bulk", "train", "flow", "tables", "archive")
    ),
]


def main():
    dest = BASE.parent / VERSION
    root_list = BASE.parent / (VERSION + ".sha256")
    if (
        dest.exists()
        or dest.is_symlink()
        or root_list.exists()
        or root_list.is_symlink()
    ):
        raise FileExistsError("Refusing to overwrite the sealed increment")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS.txt"], cwd=BASE, check=True
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            "0c9e48f",
            commit,
            "--",
            str(BASE.relative_to(ROOT)),
        ],
        cwd=ROOT,
        check=True,
    )
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / VERSION
        stage.mkdir()
        tar = Path(td) / "source.tar"
        subprocess.run(
            ["git", "archive", "-o", str(tar), commit, "--", *FILES],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(["tar", "-xf", str(tar)], cwd=stage, check=True)
        with (stage / DATA / "weights_sha256.csv").open() as f:
            weights = list(csv.DictReader(f))
        assert len(weights) == 48 and {r["path"] for r in weights} == {
            str(p.relative_to(stage)) for p in stage.rglob("*.pt")
        }
        (stage / "WEIGHTS.sha256").write_text(
            "".join(f"{r['sha256']}  {r['path']}\n" for r in weights)
        )
        files = []
        for p in sorted(stage.rglob("*")):
            assert not p.is_symlink()
            if not p.is_file():
                continue
            entry = {
                "path": str(p.relative_to(stage)),
                "bytes": p.stat().st_size,
                "sha256": sha(p),
            }
            if p.suffix == ".csv":
                with p.open() as f:
                    entry["rows"] = sum(1 for _ in csv.DictReader(f))
            files.append(entry)
        manifest = {
            "version": VERSION,
            "source_commit": commit,
            "base_snapshot": BASE.name,
            "base_sha256sums_sha256": sha(BASE / "SHA256SUMS.txt"),
            "base_archive_commit": "0c9e48fe0d3f6279dfdd5806077e0be27ac56548",
            "checkpoint_count": len(weights),
            "files": files,
        }
        m = stage / "MANIFEST.json"
        m.write_text(json.dumps(manifest, indent=2) + "\n")
        sums = [(r["sha256"], r["path"]) for r in files] + [(sha(m), m.name)]
        listing = stage / "SHA256SUMS.txt"
        listing.write_text("".join(f"{h}  {p}\n" for h, p in sums))
        for name in ("WEIGHTS.sha256", "SHA256SUMS.txt"):
            subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=stage, check=True)
        external = Path(td) / "root.sha256"
        external.write_text(
            "".join(
                f"{h}  {dest.relative_to(ROOT) / p}\n"
                for h, p in [*sums, (sha(listing), listing.name)]
            )
        )
        for p in stage.rglob("*"):
            p.chmod(0o555 if p.is_dir() else 0o444)
        stage.rename(dest)
        dest.chmod(0o555)
        external.rename(root_list)
        root_list.chmod(0o444)
    subprocess.run(["sha256sum", "--quiet", "-c", str(root_list)], cwd=ROOT, check=True)
    print("PASS", dest, len(sums), "checks", sha(dest / "SHA256SUMS.txt"))


if __name__ == "__main__":
    main()

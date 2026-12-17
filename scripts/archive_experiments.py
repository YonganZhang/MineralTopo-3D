"""Export the accepted X01 experiments from a committed tree, once per version."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = "0b31636d499eb645a55e8b8111e2690f015532ac"
DATA = ["data/manifest.json", "data/splits.json"]
PHASES = {"p1": "P1", "p1_5": "P1.5", "p2": "P2", "p3": "P3"}
REPORTS = ["_reports/" + name for name in PHASES]
EXPORT = [
    "README.md",
    "LICENSE",
    ".gitignore",
    "scripts",
    "tests",
    "pytest.ini",
    *DATA,
    *REPORTS,
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checksums(folder, name, entries):
    with (folder / name).open("x") as f:
        for r in entries:
            f.write(f"{r['sha256']}  {r['path']}\n")


def catalogue(folder, version, commit):
    files = []
    ledgers = []
    weights = []
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError(p)
        if not p.is_file():
            continue
        rel = p.relative_to(folder)
        record = {"path": str(rel), "bytes": p.stat().st_size, "sha256": digest(p)}
        files.append(record)
        if p.suffix == ".csv":
            with p.open(newline="") as stream:
                reader = csv.reader(stream)
                next(reader)
                count = sum(1 for _ in reader)
            ledgers.append(dict(phase=PHASES[rel.parts[1]], rows=count, **record))
        if p.suffix == ".pt":
            weights.append(dict(core=p.parent.name, method=p.stem, **record))
    expected = {
        (c, m)
        for c in json.loads((folder / DATA[1]).read_text())["samples"]
        for m in ("wgan", "mt00", "mt01", "mt10", "mt11")
    }
    if len(weights) != 30 or {(w["core"], w["method"]) for w in weights} != expected:
        raise ValueError("Incomplete checkpoint grid")
    if len(ledgers) != 102:
        raise ValueError("Expected 102 accepted experiment CSV files")
    index(folder / "LEDGERS.csv", ledgers)
    index(folder / "WEIGHTS_SHA256.csv", weights)
    checksums(folder, "WEIGHTS.sha256", weights)
    for name in ("LEDGERS.csv", "WEIGHTS_SHA256.csv", "WEIGHTS.sha256"):
        p = folder / name
        files.append({"path": name, "bytes": p.stat().st_size, "sha256": digest(p)})
    manifest = {
        "version": version,
        "source_commit": commit,
        "experiment_commit": ACCEPTED,
        "datasets": DATA,
        "ledgers": "LEDGERS.csv",
        "checkpoints": "WEIGHTS_SHA256.csv",
        "ledger_count": len(ledgers),
        "checkpoint_count": len(weights),
        "phase_csv_counts": {
            v: sum(r["phase"] == v for r in ledgers) for v in PHASES.values()
        },
        "checksum_scope": "SHA256SUMS.txt covers all files except itself.",
        "files": files,
    }
    path = folder / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    checksums(
        folder, "SHA256SUMS.txt", [*files, {"path": path.name, "sha256": digest(path)}]
    )


def freeze(version):
    if not re.fullmatch(r"v[0-9]{2}_[0-9]{8}", version):
        raise ValueError("Use vNN_YYYYMMDD")
    dest = ROOT / "_outputs/experiments" / version
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            ACCEPTED,
            commit,
            "--",
            *DATA,
            *REPORTS,
        ],
        cwd=ROOT,
        check=True,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".staging-") as td:
        stage = Path(td) / "snapshot"
        stage.mkdir()
        tar = Path(td) / "payload.tar"
        subprocess.run(
            ["git", "archive", "-o", str(tar), commit, "--", *EXPORT],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(["tar", "-xf", str(tar)], cwd=stage, check=True)
        catalogue(stage, version, commit)
        for name in ("WEIGHTS.sha256", "SHA256SUMS.txt"):
            subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=stage, check=True)
        for p in stage.rglob("*"):
            p.chmod(0o555 if p.is_dir() else 0o444)
        # A cross-parent rename updates the directory's '..' entry.
        stage.rename(dest)
        dest.chmod(0o555)
    print("PASS", dest, digest(dest / "SHA256SUMS.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    freeze(parser.parse_args().version)

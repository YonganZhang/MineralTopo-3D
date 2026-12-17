"""Locked protocol and independent storage for the two additional paired seeds."""

import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT.name == "v02_20261216"

BASE = (ROOT.parent if FROZEN else ROOT / "_outputs/experiments") / "v01_20261216"
OUT = ROOT / "_reports/p3_v02"
CACHE = ROOT / ".work/p3_v02"
SEEDS = [(1181, 91827), (1182, 91828), (1183, 91829)]
METHODS = ("mt00", "mt01", "mt10", "mt11")
CORES = ("AL", "AH", "Ruhr4", "Ruhr8", "BH", "BL")
SPLITS = BASE / "data/splits.json"
assert set(CORES) == set(json.loads(SPLITS.read_text())["samples"])
if not FROZEN:
    assert sha(ROOT / "data/splits.json") == sha(SPLITS)
assert (
    sha(BASE / "SHA256SUMS.txt")
    == "86c55223a68781a6767054ee8f4dbf1ee08d49b575ae1eb77b4d4dc2f537c368"
)


def folder(s, i):
    return OUT / f"seed{i}" / s if i else BASE / "_reports/p3" / s

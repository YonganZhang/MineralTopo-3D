"""Run the P2 production executable with fixed PC protocol, keyed by exact angle-vector hash."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from p2_run import DOC, angles
from p3_data import MODELS
from p3_geometry import BIN, OLD, OUT, ROOT, P, sha


def curve(meta):
    im = meta[meta[:, 0] == 2]
    assert (
        im[0, 1] >= 500000 and im[-1, 1] <= -500000 and np.all(np.diff(im[:, 1]) <= 0)
    )
    assert np.isfinite(meta).all() and np.all((meta[:, 2] >= 0) & (meta[:, 2] <= 1))
    p, sw = np.array(sorted(dict(im[:, 1:3]).items())).T
    return np.r_[1 - im[-1, 2], np.interp(np.arange(-500000, 500001, 1000), p, sw)]


def run(s, workers):
    base = ROOT / ".work/p2" / s
    out = P / s / "flow"
    out.mkdir(exist_ok=True)
    geom = json.loads((OLD / s / "geometry.json").read_text())
    ref = angles(
        np.load(OLD / s / "wall_counts.npz")["original"], DOC["samples"][s], "cos"
    )
    rootkey = hashlib.sha256(ref.tobytes()).hexdigest()
    inp = (base / "cos_original_main/input.dat").read_bytes()
    assert inp.count(b"F F;") == 2 and b".02 F F;" in inp
    n = geom["pores"] + 2
    prefix = b"# radians\n" + (b"7.853981633974482790e-01\n" * n)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("P15_", "P1_"))}
    env.update(OMP_NUM_THREADS="1", P2_STATES="1")
    with tempfile.TemporaryDirectory(
        prefix="x01-p3-", dir=os.getenv("TMPDIR", str(P))
    ) as work:
        temp = Path(work)
        for filename, h in geom["network_sha256"].items():
            shutil.copyfile(base / filename, temp / filename)
            assert sha(temp / filename) == h
        exe = temp / "pnflow"
        shutil.copy2(BIN / "pnflow", exe)
        init = prefix + b"7.853981633974482790e-01\n" * len(ref)

        def one(item):
            key, a = item
            path = out / (key + ".npy")
            if path.exists():
                return
            tick = time.perf_counter()
            assert hashlib.sha256(a.tobytes()).hexdigest() == key
            d = temp / key
            d.mkdir()
            for filename in geom["network_sha256"]:
                (d / filename).symlink_to(temp / filename)
            (d / "init").write_bytes(init)
            (d / "altr").write_bytes(
                prefix + ("%.18e\n" * len(a) % tuple(np.deg2rad(a))).encode()
            )
            (d / "input.dat").write_bytes(inp)
            (d / "states.bin").symlink_to("/dev/null")
            with (d / "log").open("wb") as log:
                proc = subprocess.run(
                    [exe, "input.dat"],
                    cwd=d,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=240,
                    check=False,
                )
            if proc.returncode:
                shutil.copyfile(d / "log", out / (key + ".failed"))
                raise RuntimeError((s, key, proc.returncode))
            meta = np.loadtxt(d / "states.tsv")
            assert np.loadtxt(d / "iterations.tsv", ndmin=2)[:, 1].tolist() == [
                100.0,
                100.0,
            ]
            assert np.all(meta[:, 3] == geom["pores"] + geom["throats"])
            assert np.array_equal(meta[meta[:, 0] == 1, :3], drain), key
            result = curve(meta)
            if key == rootkey:
                np.testing.assert_array_equal(result, expected)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f, np.r_[result, time.perf_counter() - tick])
            tmp.replace(path)
            shutil.rmtree(d)

        with (OLD / s / "cos_original_main.csv").open() as f:
            raw = np.array(
                [
                    [float(t[k]) for k in ("cycle", "Pc_Pa", "Sw")]
                    for t in csv.DictReader(f)
                ]
            )
        drain = raw[raw[:, 0] == 1]
        expected = curve(raw)
        one((rootkey, ref))
        print("PASS reference", s, expected[0], flush=True)
        todo = {}
        for method in MODELS:
            path = P / s / (method + "_angles.npz")
            wait = time.time() + 1800
            while not (OUT / s / (method + "_metrics.csv")).exists():
                assert time.time() < wait, (s, method)
                time.sleep(3)
            with np.load(path) as vectors:
                for k in vectors.files:
                    if k not in todo:
                        todo[k] = vectors[k]
        remaining = [
            (k, a) for k, a in todo.items() if not (out / (k + ".npy")).exists()
        ]
        print("START", s, len(todo), "unique", len(remaining), "uncached", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for i, _ in enumerate(pool.map(one, remaining)):
                if (i + 1) % 50 == 0:
                    print(
                        s,
                        i + 1,
                        "of",
                        len(remaining),
                        time.strftime("%H:%M:%S"),
                        flush=True,
                    )
        print("PASS", s, len(todo), "unique angle vectors", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["AL", "AH", "Ruhr4", "Ruhr8", "BH", "BL"]:
        run(s, int(os.getenv("P3_SOLVERS", "8")))

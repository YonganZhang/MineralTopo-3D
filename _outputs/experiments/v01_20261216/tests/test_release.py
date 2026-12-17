"""Regression checks that run without the training or network-extraction stack."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from archive_experiments import ROOT, digest
from p2_prepare import prepare


def test_primary_volume_dispatch(tmp_path, monkeypatch):
    samples = json.loads((ROOT / "data/splits.json").read_text())["samples"]
    (tmp_path / "data").mkdir()
    (tmp_path / "data/manifest.json").write_bytes(
        (ROOT / "data/manifest.json").read_bytes()
    )
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "download_data",
        SimpleNamespace(RAW=tmp_path / "data/raw", ruhr=lambda: calls.append("Ruhr")),
    )
    monkeypatch.setitem(
        sys.modules, "bgs", SimpleNamespace(load=lambda: calls.append("BGS"))
    )
    prepare(tmp_path, samples)
    assert calls == ["Ruhr", "BGS"]
    for spec in samples.values():
        path = tmp_path / spec["path"]
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    calls.clear()
    prepare(tmp_path, samples)
    assert not calls
    (tmp_path / samples["AH"]["path"]).unlink()
    prepare(tmp_path, samples)
    assert calls == ["BGS"]


def test_checkpoint_grid_and_split():
    assert (
        digest(ROOT / "data/splits.json")
        == "053ffbd5a378def3f5e0e56a0aeb5ad2baddfdf9db6570a309e1f4f637af7d91"
    )
    expected = {
        (c, m)
        for c in ("AH", "AL", "BH", "BL", "Ruhr4", "Ruhr8")
        for m in ("mt00", "mt01", "mt10", "mt11", "wgan")
    }
    files = list((ROOT / "_reports/p3").glob("*/*.pt"))
    assert len(files) == 30
    assert {(p.parent.name, p.stem) for p in files} == expected


@pytest.mark.parametrize("script", ["p2_verify.py", "p3_verify.py", "rebuild_main.py"])
def test_offline_replay(script):
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script)], check=True)

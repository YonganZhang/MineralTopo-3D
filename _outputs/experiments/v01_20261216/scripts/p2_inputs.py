"""Fold-aware input boundary. Evaluation references must never become model inputs."""

import json

import numpy as np
from p2_freeze import BGS, ROOT, SAMPLES, SPLITS, allowed_ruhr, roi, sha

DOC = json.loads(SPLITS.read_text())


def labelled_block(sample, *, role, outer, inner=None, bounds=None):
    """Return native zyx labels only within the permitted fit/validation region."""
    if sample in BGS:
        f = next((r for r in DOC["bgs"]["folds"] if r["test"] == outer), None)
        if f is None or sample not in f["refit"] or bounds is not None:
            raise ValueError("Outer test core, invalid fold or unsupported bounds")
        if inner is None:
            if role != "refit":
                raise ValueError("Specify an inner validation core before tuning")
        else:
            if inner not in f["refit"] or role != (
                "validation" if sample == inner else "train"
            ):
                raise ValueError("Invalid inner split or role")
        spec = DOC["samples"][sample]
        return roi(spec).transpose(np.argsort(spec["solver_transpose"])).copy()
    if (
        outer != "Ruhr"
        or inner is not None
        or not allowed_ruhr(sample, bounds, role, DOC)
    ):
        raise ValueError(
            "Patch intersects a reserved region or has invalid coordinates"
        )
    spec = DOC["samples"][sample]
    x = np.load(ROOT / spec["path"], mmap_mode="r")
    return x[tuple(slice(*b) for b in bounds)].copy()


def condition(native, sample, k):
    """One binary phase mask plus visible solid labels. Zero means unobserved."""
    spec = DOC["samples"][sample]
    ids = DOC["observation"]["indices"][sample][str(k)]
    pore = np.isin(native, spec["pore"])
    visible = np.zeros_like(native)
    visible[ids] = native[ids]
    visible[pore] = 0
    return pore, visible


def inference_input(sample, k):
    spec = DOC["samples"][sample]
    native = roi(spec).transpose(np.argsort(spec["solver_transpose"]))
    return condition(native, sample, k)


def deny(**kw):
    try:
        labelled_block(**kw)
    except ValueError:
        return
    raise AssertionError("Forbidden access accepted")


def test():
    for core in BGS:
        deny(sample=core, role="refit", outer=core)
        for v in set(BGS) - {core}:
            deny(sample=core, role="train", outer=core, inner=v)
            deny(sample=v, role="train", outer=core, inner=v)
    for sample in SAMPLES:
        spec = DOC["samples"][sample]
        if sample not in BGS:
            deny(sample=sample, role="train", outer="Ruhr", bounds=spec["roi"])
            deny(sample=sample, role="train", outer="Ruhr", bounds=[[0, 32]] * 3)
            assert (
                labelled_block(
                    sample, role="validation", outer="Ruhr", bounds=[[0, 32]] * 3
                ).shape
                == (32,) * 3
            )
        native = roi(spec).transpose(np.argsort(spec["solver_transpose"]))
        # Changing every hidden solid class must have no effect on either input tensor.
        lookup = np.arange(256, dtype="u1")
        lookup[spec["solid"]] = np.roll(spec["solid"], 1)
        for k in (0, 1, 3, 5):
            ids = DOC["observation"]["indices"][sample][str(k)]
            pore, seen = condition(native, sample, k)
            changed = lookup[native]
            changed[ids] = native[ids]
            checkp, checkv = condition(changed, sample, k)
            assert np.array_equal(checkp, pore) and np.array_equal(checkv, seen)
            assert np.flatnonzero(seen.any(axis=(1, 2))).tolist() == ids
            assert not np.any(seen[pore])
        print("PASS", sample, "hidden-label invariance for 0/1/3/5 slices", flush=True)
    print("PASS outer/inner role and spatial embargo", sha(SPLITS))


if __name__ == "__main__":
    test()

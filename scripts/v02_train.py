"""Train four ablations in lockstep on identical windows and noise per seed."""

import copy
import hashlib
import json
import sys

import numpy as np
import torch
from p3_train import STEPS, classes, donors, generator, inputs
from torch import nn
from v02_common import CORES, METHODS, SEEDS, folder


def train(s, i):
    assert s in CORES and STEPS == 1200
    init, sampling = SEEDS[i]
    torch.manual_seed(init)
    rng = np.random.default_rng(sampling)
    c = len(classes(s))
    first = generator(c)
    models = {m: copy.deepcopy(first) for m in METHODS}
    opts = {
        m: torch.optim.Adam(g.parameters(), lr=0.003, betas=(0.5, 0.95))
        for m, g in models.items()
    }
    sets = [inputs(k) for k in donors(s)]
    traces = {m: [] for m in METHODS}
    initial_sha = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in first.parameters())
    ).hexdigest()
    schedule = hashlib.sha256()
    for step in range(STEPS):
        donor = int(rng.integers(3))
        data = sets[donor]
        m = data["n"]
        center = np.array(np.unravel_index(rng.choice(data["block"]), [m] * 3))
        low = np.clip(center - rng.integers(1, 7, 3), 0, m - 8)
        sl = tuple(slice(int(i), int(i) + 8) for i in low)
        ids = np.arange(m**3).reshape((m,) * 3)[sl].ravel()
        back = np.full(m**3, -1)
        back[ids] = np.arange(512)
        keep = back[data["block"]] >= 0
        cell = torch.from_numpy(back[data["block"][keep]])
        _, tid = np.unique(data["t"][keep], return_inverse=True)
        tid = torch.from_numpy(tid)
        w = torch.from_numpy(data["count"][keep])
        labels = torch.from_numpy(data["y"][keep].astype("i8"))
        z = torch.from_numpy(data["features"][step % 4][sl].copy()).permute(3, 0, 1, 2)[
            None
        ]
        noise = torch.from_numpy(rng.normal(size=(1, 2, 8, 8, 8)).astype("f"))
        schedule.update(np.array([donor, *low, step % 4], dtype="<i4").tobytes())
        schedule.update(noise.numpy().tobytes())
        for method, gen in models.items():
            opt = opts[method]
            logits = gen(torch.cat((z, noise), 1)).movedim(1, -1).reshape(512, 2, c)
            logp = logits.log_softmax(-1)
            prob = logp.exp()
            h = torch.tensor(data["hist"][ids], dtype=torch.float32)
            basic = -(h * logp).sum() / h.sum().clamp_min(1)
            weighted = -(torch.from_numpy(data["imp"][ids]) * logp[:, 1]).sum() / max(
                1.0, float(data["imp"][ids].sum())
            )
            diff = (prob[cell, 1] - nn.functional.one_hot(labels, c)) * w[:, None]
            err = torch.zeros(int(tid.max()) + 1, c).index_add_(0, tid, diff)
            area = torch.zeros(len(err)).index_add_(0, tid, w)
            wall = (err / area[:, None]).abs().mean()
            loss = basic
            if method[2] == "1":
                loss = loss + 0.6 * wall
            if method[3] == "1":
                loss = loss + 0.25 * weighted
            opt.zero_grad()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)
            if step % 20 == 0 or step + 1 == STEPS:
                traces[method].append(
                    [
                        step + 1,
                        *[float(v.detach()) for v in (loss, basic, wall, weighted)],
                        0.0,
                    ]
                )
    dest = folder(s, i)
    if i:
        dest.mkdir(exist_ok=True, parents=True)
    for m, model in models.items():
        p = dest / (m + ".pt")
        if not i:
            original = torch.load(p, weights_only=True)
            assert all(
                torch.equal(original[k], v) for k, v in model.state_dict().items()
            )
            assert json.loads(p.with_suffix(".json").read_text())["trace"] == traces[m]
            continue
        torch.save(model.state_dict(), p)
        record = {
            "test": s,
            "method": m,
            "training_only": donors(s),
            "steps": STEPS,
            "init_seed": init,
            "sampling_seed": sampling,
            "init_sha256": initial_sha,
            "schedule_sha256": schedule.hexdigest(),
            "log_columns": ["step", "loss", "ce", "wall", "high", "adversarial"],
            "trace": traces[m],
        }
        p.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print("PASS", s, i, init, sampling, schedule.hexdigest(), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        sample, seed = arg.split(":")
        train(sample, int(seed))

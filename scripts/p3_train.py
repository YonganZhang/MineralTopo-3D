"""Paired, fixed-budget conditional 3D generator training on permitted donor cores only."""

import json
import os
import resource
import sys
import time

import numpy as np
import torch
from p3_data import OUT, STEPS, P, classes, donors
from torch import nn

torch.set_num_threads(1)


def generator(c):
    return nn.Sequential(
        nn.Conv3d(c + 4, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv3d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv3d(16, 2 * c, 1),
    )


def inputs(s):
    x = np.load(P / s / "supervision.npz")
    h = {k: x[k] for k in x.files}
    h["features"] = [np.load(P / s / f"input_{k}.npy") for k in (0, 1, 3, 5)]
    h["n"] = len(h["features"][0])
    return h


def train(s, method):
    dst = OUT / s / (method + ".pt")
    if (
        not int(os.getenv("P3_RETRAIN", "0"))
        and dst.exists()
        and dst.with_suffix(".json").exists()
        and json.loads(dst.with_suffix(".json").read_text())["steps"] == STEPS
    ):
        return
    start = time.perf_counter()
    torch.manual_seed(1181)
    rng = np.random.default_rng(91827)
    c = len(classes(s))
    gen = generator(c)
    critic = nn.Sequential(
        nn.Conv3d(3 * c + 2, 12, 3, padding=1),
        nn.LeakyReLU(0.2),
        nn.Conv3d(12, 12, 3, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Flatten(),
        nn.Linear(12 * 4**3, 1),
    )
    opt = torch.optim.Adam(gen.parameters(), lr=0.003, betas=(0.5, 0.95))
    od = torch.optim.Adam(critic.parameters(), lr=0.001, betas=(0.5, 0.95))
    sets = [inputs(k) for k in donors(s)]
    begin = 0
    log = []
    cp = P / s / (method + f".{STEPS}.resume")
    if cp.is_file() and not int(os.getenv("P3_RETRAIN", "0")):
        st = torch.load(cp, weights_only=False)
        for obj, state in zip([gen, critic, opt, od], st["models"]):
            obj.load_state_dict(state)
        begin = st["step"]
        log = st["log"]
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch"])
    for step in range(begin, STEPS):
        data = sets[int(rng.integers(3))]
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
        gan = 0.0
        if method == "wgan":
            fake = prob.reshape(1, 8, 8, 8, 2 * c).movedim(-1, 1)
            truth = h / h.sum(-1, keepdim=True).clamp_min(1)
            real = truth.reshape(1, 8, 8, 8, 2 * c).movedim(-1, 1)
            mask = (
                (h.sum(-1, keepdim=True) > 0)
                .expand_as(h)
                .reshape(1, 8, 8, 8, 2 * c)
                .movedim(-1, 1)
            )
            fake = fake * mask

            def judge(y, z=z):
                return critic(torch.cat((z, y), 1)).mean()

            mix = torch.lerp(real, fake.detach(), torch.rand(())).requires_grad_()
            grad = torch.autograd.grad(judge(mix), mix, create_graph=True)[0]
            gp = (grad.norm() - 1).square()
            dloss = judge(fake.detach()) - judge(real) + 10 * gp
            od.zero_grad()
            dloss.backward()
            od.step()
            gan = -judge(fake)
            loss = loss + 0.015 * gan
        else:
            if method[2] == "1":
                loss = loss + 0.6 * wall
            if method[3] == "1":
                loss = loss + 0.25 * weighted
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        if step % 20 == 0 or step + 1 == STEPS:
            log.append(
                [
                    step + 1,
                    *[float(a.detach()) for a in (loss, basic, wall, weighted)],
                    float(gan.detach()) if method == "wgan" else 0.0,
                ]
            )
        if (step + 1) % 80 == 0:
            tmp = cp.with_suffix(".part")
            torch.save(
                {
                    "step": step + 1,
                    "models": [o.state_dict() for o in (gen, critic, opt, od)],
                    "rng": rng.bit_generator.state,
                    "torch": torch.get_rng_state(),
                    "log": log,
                },
                tmp,
            )
            tmp.replace(cp)
    torch.save(gen.state_dict(), dst)
    stats = {
        "test": s,
        "method": method,
        "training_only": donors(s),
        "steps": STEPS,
        "seconds": time.perf_counter() - start,
        "peak_rss_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "log_columns": ["step", "loss", "ce", "wall", "high", "adversarial"],
        "trace": log,
    }
    dst.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print("PASS", s, method, round(stats["seconds"], 2), log[-1], flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        sample, method = key.split(":")
        train(sample, method)

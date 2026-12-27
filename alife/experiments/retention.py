"""How independent are storage, persistence and the ability to reverse a memory?"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from alife.core import Layout, RandomStream
from alife.experiments.adaptation import SEEDS, restore
from alife.experiments.evaluate_adaptation import describe, test_data
from alife.habitats.sampling import Trial
from alife.learning.sampling import rollout
from alife.neural.sites import SiteBrain, budget

DELAYS = (0, 4, 16, 64)
RECONTACTS = (0, 1, 2, 4, 8)
TEST_SEED = 207071


@dataclass(frozen=True)
class Store:
    count: int
    scale: float = 8.0
    recency: float = 0.65
    match: float | None = None
    rate: float = 1.0


STORES = {
    "recent5": Store(5),
    "recent80": Store(80),
    "flat5": Store(5, 8, 0),
    "flat80": Store(80, 8, 0),
    "sharp5": Store(5, 32, 0),
    "sharp80": Store(80, 32, 0),
    "merge5": Store(5, 32, 0, 0.90),
    "merge16": Store(16, 32, 0, 0.90),
    "merge80": Store(80, 32, 0, 0.90),
    "slow16": Store(16, 32, 0, 0.90, 0.25),
}


def transplant(brain, store, *, weighted=False):
    """Change the recall mechanism without changing any trainable parameter."""
    if not brain.spec.modular:
        raise ValueError("Need a modular controller")
    spec = replace(
        brain.spec,
        episodes=store.count,
        recall_scale=store.scale,
        recall_recency=store.recency,
        merge_threshold=store.match,
        merge_rate=store.rate,
        weighted=weighted,
    )
    with torch.random.fork_rng(devices=[]):
        new = SiteBrain(spec, greedy=brain.greedy, intervention=brain.intervention)
    param = next(brain.parameters())
    new.to(device=param.device, dtype=param.dtype)
    params = brain.state_dict()
    params["episodes.penalty"] = new.episodes.penalty
    new.load_state_dict(params)
    return new.train(brain.training)


@dataclass(frozen=True)
class Exposure:
    frames: Tensor
    outcomes: Tensor
    test: Tensor

    @property
    def layout(self):
        return Layout(self.frames.shape[1], 2, self.frames.device, self.frames.dtype)


def exposure(worlds, features, noise, other, device, *, seed=TEST_SEED):
    """Paired histories. Only one outcome differs during the retention test.

    other=None repeats one cue, first with its original effect then the reverse.
    For other=64 every distractor is unique. Smaller sets sample with replacement.
    """
    if other is not None and other not in (3, 12, 64):
        raise ValueError("Use three, twelve or 64 distracting materials")
    stream = RandomStream(seed, "cpu", "exposure")
    count = 16 if other is None else 65
    shape = (worlds, 1)

    def physical(name, *dims):
        return 2 * stream.fork(name).uniform(*dims) - 1

    target = physical("target", *shape, features)
    frames = physical("sites", count, *shape, 3, features)
    test = physical("test", *shape, 3, features)
    test[..., 0, :] = target
    frames[..., 0, :] = target
    outcomes = torch.eye(2).expand(count, worlds, 2, 2).clone()
    if other is None:
        outcomes[8:] = outcomes[8:].flip(-1)
    else:
        bank = physical("other", worlds, other, features)
        positive = stream.fork("effects").uniform(worlds, other) > 0.5
        effects = torch.stack((positive, ~positive), -1).float()
        if other == 64:
            order = torch.arange(64)[:, None].expand(-1, worlds)
        else:
            order = (stream.fork("draw").uniform(64, worlds) * other).long()
        row = torch.arange(worlds)
        frames[1:, :, 0, 0] = bank[row, order]
        outcomes[1:] = effects[row, order].unsqueeze(-2)
    frames += noise * stream.fork("noise").normal(*frames.shape)
    test += noise * stream.fork("test-noise").normal(*test.shape)
    return Exposure(
        frames.to(device).expand(-1, -1, 2, -1, -1),
        outcomes.to(device),
        test.to(device).expand(-1, 2, -1, -1),
    )


@torch.no_grad()
def probe(brain, data, *, reverse=False, intervention="intact"):
    """Each test forks the current state. It never writes back into the history."""
    layout = data.layout
    state = brain.initial(layout, {})
    forced = layout.zeros(dtype=torch.long)
    feedback = layout.zeros(2)
    out = {}
    when = RECONTACTS if reverse else DELAYS

    def touch(x, memory, y):
        return brain.step(
            {"sites": x, "feedback": y},
            memory,
            {},
            intervention=intervention,
            forced=forced,
        )

    for i, frame in enumerate(data.frames):
        state = touch(frame, state, feedback).memory
        feedback = data.outcomes[i]
        lag = i - 7 if reverse else i
        if lag in when:
            pair = touch(data.test, state, feedback)
            choose = pair.signals["logits"].softmax(-1)[..., 0]
            recall = pair.signals["recall"][..., 0, 0]
            out[f"choice/{lag}"] = choose[:, 0] - choose[:, 1]
            out[f"recall/{lag}"] = recall[:, 0] - recall[:, 1]
    return out


def cases():
    fixed = Trial(steps=96, change="fixed")
    reverse = replace(fixed, change="reverse", jitter=0, probability=1)
    return {
        "standard": Trial(),
        "fixed6": fixed,
        "reverse6": reverse,
        "fixed24": replace(fixed, materials=24),
        "reverse24": replace(reverse, materials=24),
        "noise": replace(fixed, noise=0.40),
        "scrambled": replace(fixed, scrambled=True),
    }


def schedules(worlds, device):
    free = {
        name: test_data(cfg, worlds, device, TEST_SEED) for name, cfg in cases().items()
    }
    pairs = {}
    for noise, label in ((0.0, "exact"), (0.09, "noisy")):
        for n in (3, 12, 64, None):
            key = "reverse" if n is None else f"other{n}"
            pairs[f"{label}/{key}"] = exposure(worlds, 6, noise, n, device)
    return free, pairs


@torch.no_grad()
def measure(brain, free, pairs):
    scores = {}
    curves = {}
    for name, data in pairs.items():
        values = probe(brain, data, reverse=name.endswith("reverse"))
        scores.update({f"{name}/{k}": v for k, v in values.items()})
    for name, (schedule, draws) in free.items():
        life = rollout(brain, schedule, draws)
        net = life.rewards.squeeze(-1)
        scores[f"net/{name}"] = net.mean(0)
        curves[name] = net.mean(1).tolist()
        if name.startswith("reverse"):
            for key, window in (
                ("before", net[32:48]),
                ("after", net[48:56]),
                ("late", net[-16:]),
            ):
                scores[f"{key}/{name}"] = window.mean(0)
    return scores, curves


def contrasts(scores, baseline):
    keys = list(scores)
    values = torch.stack([scores[k] for k in keys]).cpu().double()
    differences = values - torch.stack([baseline[k] for k in keys]).cpu().double()
    n = values.shape[1]
    if n < 2:
        raise ValueError("A paired uncertainty estimate needs at least two worlds")
    fields = ("mean", "se", "change", "paired_se")
    arrays = [
        v.tolist()
        for v in (
            values.mean(1),
            values.std(1) / n**0.5,
            differences.mean(1),
            differences.std(1) / n**0.5,
        )
    ]
    return {
        k: dict(zip(fields, row, strict=True))
        for k, row in zip(keys, zip(*arrays, strict=True), strict=True)
    }


def aggregate(records):
    out = {}
    for name in dict.fromkeys(x["store"] for x in records):
        fits = [x["measures"] for x in records if x["store"] == name]
        out[name] = {
            key: {
                label: describe([row[key][label] for row in fits])
                for label in ("mean", "change")
            }
            for key in fits[0]
        }
    return out


def study(root, device, worlds, *, seeds=SEEDS, stores=STORES):
    free, pairs = schedules(worlds, device)
    records = []
    for seed in seeds:
        trained, _ = restore(root / f"hybrid-{seed}.json.gz", device)
        baseline = None
        for name in dict.fromkeys(["recent5", *stores]):
            brain = transplant(trained, STORES[name])
            scores, curves = measure(brain, free, pairs)
            if baseline is None:
                baseline = scores
            metrics = contrasts(scores, baseline)
            records.append(
                {
                    "seed": seed,
                    "store": name,
                    "budget": budget(brain.spec),
                    "measures": metrics,
                    "curves": curves,
                }
            )
            print(
                seed,
                name,
                *[
                    round(metrics[k]["mean"], 4)
                    for k in (
                        "noisy/other3/choice/64",
                        "noisy/other64/choice/64",
                        "noisy/reverse/choice/1",
                        "net/fixed24",
                        "net/reverse24",
                    )
                ],
                flush=True,
            )
    return {
        "test_seed": TEST_SEED,
        "worlds": worlds,
        "torch": str(torch.__version__),
        "device": str(device),
        "cases": {k: asdict(v) for k, v in cases().items()},
        "stores": {r["store"]: asdict(STORES[r["store"]]) for r in records},
        "summary": aggregate(records),
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/adaptation/policies"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--stores", choices=tuple(STORES), nargs="+", default=tuple(STORES))
    p.add_argument("--out", type=Path, default=Path("runs/retention.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    data = study(
        args.root, args.device, args.worlds, seeds=args.seeds, stores=args.stores
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")

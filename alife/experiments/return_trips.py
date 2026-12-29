"""Learn repeated walks from meals alone, with or without changes in the ground."""

from __future__ import annotations

import argparse
import base64
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments import detours as d
from alife.experiments.archive import load, save
from alife.neural import feedback
from alife.neural.turning import parameters

ROOT = Path("results/return-trips")
PILOTS = (360101, 360102, 360103)
SEEDS = tuple(range(361001, 361025))
HISTORY = ("steady", "changing")
MOTOR = parameters()
SLOW = 3
MIX = 4 * SLOW
TOTAL = MOTOR + feedback.parameters(SLOW) + MIX
SELECT_SEED = 362001


def remember(weights, private, ate):
    """The only experience signal is whether the body reached a meal."""
    return feedback.update(
        private, 2 * ate.to(private.dtype) - 1, weights[..., MOTOR:-MIX]
    )


def effective(weights, private):
    """Inject four slow signals into the fast steering biases. No weight writes."""
    bias = feedback.readout(private, weights[..., -MIX:])
    brain = weights[..., :MOTOR].expand(*bias.shape[:-1], MOTOR).clone()
    brain[..., 10:44:11] += bias
    return brain


def pair(n, seed, *, quantized=False):
    """A long top first, then a long bottom, in otherwise identical clearings."""
    if not quantized:
        return d.join(d.sample(n, seed, "lower"), d.sample(n, seed, "upper"))
    batch = d.sample(n, seed)
    batch["wood"].mul_(16384).round_().div_(16384)
    base = d.join(batch, batch)
    # The paired near faces stay identical even in single precision.
    for group in range(2):
        w = base["wood"][group * n : (group + 1) * n, group + 1]
        w[:, 0] -= 3.5
        w[:, 2] += 3.5
    return base


def schedule(n, seed, trips, chance):
    """Same sequence of changes for a matched pair, opposite short sides."""
    flips = RandomStream(seed, "cpu", "switch").uniform(trips, n) < chance
    flips[0] = False
    return (flips.long().cumsum(0) % 2).bool().repeat(1, 2)


def layout(base, exchange):
    flipped = base["wood"].roll(len(base["wood"]) // 2, 0)
    return {**base, "wood": torch.where(exchange[:, None, None], flipped, base["wood"])}


def series(
    base, weights, flips, steps, advance=d.tick, *, false_meal=None, erase=False
):
    """Replenish the reserve and reset all fast state between trials."""
    memory = weights.new_zeros(len(base["start"]), len(weights), SLOW)
    times = []
    for j in range(len(flips)):
        world = layout(base, flips[j])
        arrival = d.outcomes(world, effective(weights, memory), steps, advance)
        times.append(arrival)
        if not erase:
            outcome = arrival > 0
            if j + 1 == false_meal:
                outcome = torch.ones_like(outcome)
            memory = remember(weights, memory, outcome)
    return torch.stack(times)


@dataclass(frozen=True)
class Design:
    rounds: int = 840
    warm: int = 300
    groups: int = 32
    size: int = 16
    n: int = 16
    validation: int = 64
    steps: int = 120
    trips: int = 6
    probability: float = 0.18
    speed: float = 0.15
    scale: float = 1.25

    def __post_init__(self):
        sizes = (
            self.rounds,
            self.groups,
            self.size,
            self.n,
            self.validation,
            self.steps,
            self.trips,
        )
        if (
            any(type(x) is not int or x < 1 for x in sizes)
            or self.size > 255
            or self.steps > 255
            or self.size < 2
            or type(self.warm) is not int
            or not 0 <= self.warm <= self.rounds
            or not 0 <= self.speed <= 1
            or not 0 <= self.probability <= 1
            or not math.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError("Invalid search or trial settings")

    @property
    def count(self):
        return self.groups * self.size


DEFAULT = Design()


def training(cfg, seed, j, kind):
    test = seed * 10000 + j
    chance = cfg.probability if kind == "changing" and j >= cfg.warm else 0
    return pair(cfg.n, test, quantized=True), schedule(cfg.n, test, cfg.trips, chance)


class Trials:
    """Run a whole sequence inside one CUDA graph, or use ordinary CPU steps."""

    def __init__(self, cfg=DEFAULT, device="cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        if self.device.type == "cpu":
            return
        if self.device.type != "cuda":
            raise ValueError("Use CPU or CUDA")
        base, flips = training(cfg, 0, 0, "steady")
        self.base = {k: v.to(self.device) for k, v in base.items()}
        self.flips = flips.to(self.device)
        self.weights = torch.zeros(cfg.count, TOTAL, device=self.device)
        advance = torch.compile(d.tick, dynamic=False, fullgraph=True)
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    series(self.base, self.weights, self.flips[:1], 3, advance)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.arrivals = series(
                    self.base, self.weights, self.flips, cfg.steps, advance
                )

    def __call__(self, base, flips, weights):
        if self.device.type == "cpu":
            return series(base, weights, flips, self.cfg.steps)
        for k, v in base.items():
            self.base[k].copy_(v)
        self.flips.copy_(flips)
        self.weights.copy_(weights)
        self.graph.replay()
        return self.arrivals.cpu()


def variants(cfg, root, parents=None):
    """The first row in every group is the incumbent from round two on."""
    count = cfg.count
    if parents is None:
        return cfg.scale * root.normal(count, TOTAL)
    amplitude = 0.04 * 40 ** root.fork("amp").uniform(count, 1)
    noise = root.normal(count, TOTAL)
    prob = 0.035 * 30 ** root.fork("prob").uniform(count, 1)
    active = root.fork("active").uniform(count, TOTAL) < prob
    candidates = parents.repeat((cfg.size, 1)) + amplitude * noise * active
    candidates[: cfg.groups] = parents
    return candidates


def score(cfg, times):
    return (
        (times > 0).to(times.dtype) * (1 - cfg.speed * (times - 1) / cfg.steps)
    ).mean((0, 1))


def choose(cfg, kind, parents):
    """Leave the training batches behind and evaluate every surviving lineage."""
    chance = cfg.probability if kind == "changing" else 0
    base = pair(cfg.validation, SELECT_SEED)
    flips = schedule(cfg.validation, SELECT_SEED, cfg.trips, chance)
    arrival = series(base, parents.double(), flips, cfg.steps)
    fitness = score(cfg, arrival.double())
    k = int(fitness.argmax())
    return {
        "choice": k,
        "weights": parents[k].tolist(),
        "scores": fitness.tolist(),
        "meals": (arrival > 0).sum((0, 1)).tolist(),
    }


def path(root, seed, kind):
    return root / "controllers" / f"{kind}-{seed}.json.gz"


def metadata(seed, kind, cfg):
    if kind not in HISTORY:
        raise ValueError("Unknown training condition")
    return {
        "version": 1,
        "seed": seed,
        "training": kind,
        "settings": asdict(cfg),
        "anatomy": asdict(d.DEFAULT),
        "selection_seed": SELECT_SEED,
    }


def validate(stored, seed, kind, cfg=DEFAULT):
    if any(stored.get(k) != v for k, v in metadata(seed, kind, cfg).items()):
        raise ValueError("The search configuration differs")
    record = base64.b64decode(stored["winners"], validate=True)
    if len(record) != cfg.rounds * cfg.groups or max(record) >= cfg.size:
        raise ValueError("Missing or invalid winner")
    if len(stored["weights"]) != TOTAL or not all(
        map(math.isfinite, stored["weights"])
    ):
        raise ValueError("Invalid steering circuit")
    if (
        len(stored["arrival_digest"]) != 64
        or len(bytes.fromhex(stored["arrival_digest"])) != 32
    ):
        raise ValueError("Invalid arrival digest")
    return record


def optimize(seed, kind, *, cfg=DEFAULT, trials=None, stored=None):
    meta = metadata(seed, kind, cfg)
    if trials is not None and trials.cfg != cfg:
        raise ValueError("Different training settings")
    winners = bytearray()
    digest = hashlib.sha256()
    if stored is not None:
        record = validate(stored, seed, kind, cfg)
    elif trials is None:
        trials = Trials(cfg)
    parents = None
    root = RandomStream(seed, "cpu", "weights")
    group = torch.arange(cfg.groups)
    for j in range(cfg.rounds):
        w = variants(cfg, root.fork(str(j)), parents)
        if stored is not None:
            k = j * cfg.groups
            winner = torch.tensor(list(record[k : k + cfg.groups]), dtype=torch.long)
        else:
            base, flips = training(cfg, seed, j, kind)
            t = trials(base, flips, w)
            winner = score(cfg, t).view(cfg.size, cfg.groups).argmax(0)
            digest.update(t.byte().contiguous().numpy().tobytes())
        winners.extend(winner.tolist())
        parents = w[winner * cfg.groups + group]
    report = {
        **meta,
        "winners": base64.b64encode(winners).decode("ascii"),
        "arrival_digest": stored["arrival_digest"]
        if stored is not None
        else digest.hexdigest(),
        **choose(cfg, kind, parents),
    }
    if stored is not None and report != stored:
        raise ValueError(
            "Archived circuit or validation disagrees with the selected variants"
        )
    return report


def fit(root, seed, kind, *, cfg=DEFAULT, trials=None, mode="run"):
    if mode not in ("run", "repeat", "audit"):
        raise ValueError("Unknown mode")
    file = path(root, seed, kind)
    old = load(file) if mode != "run" else None
    report = optimize(
        seed, kind, cfg=cfg, trials=trials, stored=old if mode == "audit" else None
    )
    if mode == "run":
        save(file, report)
    elif old != report:
        raise ValueError("Training or evaluation diverged")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/return-trips"))
    parser.add_argument("--seed", nargs="+", type=int, default=PILOTS + SEEDS)
    parser.add_argument("--kind", nargs="+", choices=HISTORY, default=list(HISTORY))
    parser.add_argument("--mode", choices=("run", "repeat", "audit"), default="run")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        runner = None if args.mode == "audit" else Trials(device=args.device)
        for seed in args.seed:
            for kind in args.kind:
                record = fit(args.out, seed, kind, trials=runner, mode=args.mode)
                print(
                    args.mode,
                    seed,
                    kind,
                    record["choice"],
                    round(max(record["scores"]), 4),
                    flush=True,
                )

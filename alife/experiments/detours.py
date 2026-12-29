"""Search for steering circuits using only meals found within an energy budget."""

from __future__ import annotations

import argparse
import hashlib
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments.archive import load, save
from alife.habitats.detour import DEFAULT, land, stride, survey
from alife.learning.evolution import Distribution
from alife.neural.turning import motor, parameters

FIELDS = ("open", "wall", "pocket", "deep", "corner", "upper", "lower", "neither")
PILOT = (350101, 350102)
SEEDS = tuple(range(351001, 351025))
MIX = {"mixed": ("open", "wall", "pocket"), "open": ("open",) * 3}
ROOT = Path("results/detours")


def sample(n, seed, kind="pocket"):
    """Independent fields. Match the start, meal and wall across conditions."""
    if kind not in FIELDS:
        raise ValueError("Unknown arrangement of wood")
    rng = RandomStream(seed, "cpu", "detour")

    def u(tag, lo, hi):
        return lo + (hi - lo) * rng.fork(tag).uniform(n)

    z = torch.zeros(n)
    phi = u("heading", -math.pi, math.pi)
    target_x = u("distance", 2.5, 3.9)
    target_y = u("offset", -0.64, 0.64)
    bx = u("front", 1.03, 1.58)
    half = u("width", 0.91, 1.44)
    by = u("middle", -0.21, 0.21)
    edge = u("thickness", 0.092, 0.158)
    tip = u("reach", -0.87, -0.35)
    if kind == "deep":
        tip -= 1.15
    elif kind == "corner":
        tip += 0.92
    horizontal = (bx - tip + edge) * 0.5
    front = torch.stack((bx, by, edge, half + edge), -1)
    upper = torch.stack((bx + edge - horizontal, by - half, horizontal, edge), -1)
    lower = torch.stack((bx + edge - horizontal, by + half, horizontal, edge), -1)
    # Fixed shape for a batch. An unused rectangle lies outside the budget.
    absent = torch.stack((z + 1000, z, edge, edge), -1)
    wood = torch.stack(
        (
            front if kind != "open" else absent,
            upper if kind not in ("open", "wall") else absent,
            lower if kind not in ("open", "wall", "corner") else absent,
        ),
        1,
    )
    batch = {
        "start": torch.stack((z, z, phi), -1),
        "wood": wood,
        "air": torch.stack((target_x, target_y, z + 1), -1)[:, None],
        "meals": torch.stack((target_x, target_y), -1)[:, None],
    }
    if kind in ("upper", "lower", "neither"):
        # The name denotes the side still within reach. Extend only the
        # far end. In double precision the near face stays bit-identical.
        batch = {k: v.double() for k, v in batch.items()}
        for i, closed in ((1, "lower"), (2, "upper")):
            if kind in (closed, "neither"):
                batch["wood"][:, i, 0] -= 3.5
                batch["wood"][:, i, 2] += 3.5
    return batch


def join(*batches):
    return {k: torch.cat([batch[k] for batch in batches]) for k in batches[0]}


def tick(
    x,
    y,
    phi,
    bump,
    h,
    blocks,
    sources,
    meals,
    weights,
    *,
    anatomy=DEFAULT,
    mode="intact",
    recurrent=True,
):
    """Use exactly the same receptors, policy, legs and collision as the Engine."""
    obs = survey(x, y, phi, bump, blocks, sources, anatomy, mode)
    yaw, state = motor(obs, h, weights, recurrent=recurrent)
    new, dx, dy = stride(phi, yaw, anatomy)
    a, b, hit, found = land(x, y, dx, dy, blocks, meals, anatomy)
    return a, b, new, hit, state, found


def initial(batch, weights):
    # A row per circuit, optionally with different private modulation per field.
    n, count = len(batch["start"]), weights.shape[-2]
    x, y, phi = batch["start"][:, None].expand(-1, count, -1).unbind(-1)
    bump = torch.zeros_like(x)
    h = weights.new_zeros(n, count, 4)
    return (x, y, phi, bump, h)


def constants(batch, weights):
    return (
        batch["wood"][:, None],
        batch["air"][:, None],
        batch["meals"][:, None],
        weights,
    )


def outcomes(batch, weights, steps, advance=tick):
    # Later motion cannot affect a first arrival. All fields are independent.
    state = initial(batch, weights)
    args = constants(batch, weights)
    found = []
    for _ in range(steps):
        *state, hit = advance(*state, *args)
        found.append(hit)
    first, index = torch.stack(found).byte().max(0)
    return first.float() * (index + 1)


@dataclass(frozen=True)
class Search:
    count: int = 256
    cases: int = 16
    steps: int = 120
    rounds: int = 100
    elite: int = 24
    rate: float = 0.48
    floor: float = 0.09
    scale: float = 1.25

    def __post_init__(self):
        sizes = (self.count, self.cases, self.steps, self.rounds, self.elite)
        if (
            any(type(x) is not int or x < 1 for x in sizes)
            or not 2 <= self.elite < self.count
            or self.steps > 255
            or not (0 < self.rate <= 1 and self.scale > 0 and self.floor > 0)
        ):
            raise ValueError("Invalid search dimensions or update rule")


def training(cfg, seed, t, mixture):
    case = cfg.cases
    return join(
        *(sample(case, seed * 10000 + 4 * t + i, k) for i, k in enumerate(mixture))
    )


def score(times, steps):
    return (times > 0).float() * (1 - 0.5 * (times - 1) / steps)


def init_search(cfg, seed):
    return Distribution.start(parameters(), cfg.scale), RandomStream(
        seed, "cpu", "weights"
    )


DEFAULT_SEARCH = Search()


class Trials:
    """Roll out each candidate on each field, with optional CUDA graph capture."""

    def __init__(self, cfg=DEFAULT_SEARCH, device="cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        if self.device.type == "cpu":
            return
        if self.device.type != "cuda":
            raise ValueError("Use CPU or CUDA")
        # Fixed shapes and a named CPU random stream keep layout sampling and
        # selection separate from evaluation on the graphics processor.
        cfg = self.cfg
        self.batch = {
            k: v.to(self.device) for k, v in training(cfg, 0, 0, MIX["mixed"]).items()
        }
        self.weights = torch.zeros(cfg.count, parameters(), device=self.device)
        advance = torch.compile(tick, dynamic=False, fullgraph=True)
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    outcomes(self.batch, self.weights, 3, advance)
            torch.cuda.current_stream().wait_stream(stream)
            self.tape = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.tape):
                self.arrivals = outcomes(self.batch, self.weights, cfg.steps, advance)

    def __call__(self, batch, weights):
        if self.device.type == "cpu":
            return outcomes(batch, weights, self.cfg.steps)
        for k, v in batch.items():
            self.batch[k].copy_(v)
        self.weights.copy_(weights)
        self.tape.replay()
        return self.arrivals.cpu()


def path(root, seed, kind):
    return root / "controllers" / f"{kind}-{seed}.json.gz"


def header(cfg, seed, kind):
    return {
        "version": 1,
        "seed": seed,
        "fields": list(MIX[kind]),
        "search": asdict(cfg),
        "anatomy": asdict(DEFAULT),
    }


def optimize(seed, kind, *, cfg=DEFAULT_SEARCH, trials=None, stored=None, centers=None):
    """Rebuild even the selected weights from archived population scores."""
    if trials is None and stored is None:
        trials = Trials(cfg)
    if trials is not None and trials.cfg != cfg:
        raise ValueError("Mismatched trial settings")
    info = header(cfg, seed, kind)
    if stored is not None and (
        any(stored[k] != value for k, value in info.items())
        or len(stored["progress"]) != cfg.rounds
    ):
        raise ValueError("Archive has the wrong source, field mix or horizon")
    dist, rng = init_search(cfg, seed)
    log = []
    if centers is not None:
        centers.append(dist.center.tolist())
    for t in range(cfg.rounds):
        weights = dist.sample(cfg.count, rng.fork(str(t)))
        weights[0] = dist.center
        if stored is None:
            times = trials(training(cfg, seed, t, MIX[kind]), weights)
            fitness = score(times, cfg.steps).mean(0)
            # Keep the score of every candidate and a check on every arrival.
            raw = bytes(times.byte().flatten().tolist())
            row = {
                "scores": struct.pack(f"<{cfg.count}f", *fitness.tolist()).hex(),
                "times_sha256": hashlib.sha256(raw).hexdigest(),
                "center_meals": (times[:, 0] > 0).view(3, cfg.cases).sum(1).tolist(),
            }
        else:
            row = stored["progress"][t]
            fitness = torch.tensor(
                struct.unpack(f"<{cfg.count}f", bytes.fromhex(row["scores"])),
                dtype=torch.float32,
            )
            if (
                not ((fitness >= 0) & (fitness <= 1)).all()
                or len(row["center_meals"]) != 3
                or any(not 0 <= n <= cfg.cases for n in row["center_meals"])
            ):
                raise ValueError("Bad fitness or number of meals")
        log.append(row)
        dist = dist.select(weights, fitness, cfg.elite, rate=cfg.rate, floor=cfg.floor)
        if centers is not None:
            centers.append(dist.center.tolist())
    data = {**info, "progress": log, "weights": dist.center.tolist()}
    if stored is not None and data != stored:
        raise ValueError(
            "Stored weights differ from selection using the archived scores"
        )
    return data


def fit(root, seed, kind, *, mode="run", trials=None, cfg=DEFAULT_SEARCH):
    if mode not in ("run", "repeat", "audit") or kind not in MIX:
        raise ValueError("Unknown training condition")
    file = path(root, seed, kind)
    old = None if mode == "run" else load(file)
    data = optimize(
        seed, kind, cfg=cfg, trials=trials, stored=old if mode == "audit" else None
    )
    if mode == "run":
        save(file, data)
    elif old != data:
        raise ValueError("The training history failed to repeat")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/detours"))
    parser.add_argument("--seed", nargs="+", type=int, default=PILOT + SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--kind", nargs="+", choices=MIX, default=list(MIX))
    parser.add_argument("--mode", choices=("run", "repeat", "audit"), default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trials = None if args.mode == "audit" else Trials(device=args.device)
    for seed in args.seed:
        for kind in args.kind:
            data = fit(args.out, seed, kind, mode=args.mode, trials=trials)
            print(
                args.mode, seed, kind, data["progress"][-1]["center_meals"], flush=True
            )


if __name__ == "__main__":
    main()

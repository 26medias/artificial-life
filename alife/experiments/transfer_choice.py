"""Train a reusable choice network solely in stationary filter feeders."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.habitats.inlets import Flow, Inlets, rooted
from alife.learning.optimization import fit_batches
from alife.learning.populations import PopulationTrainer
from alife.learning.windows import Windows
from alife.neural.choices import Choice, ChoiceNetwork

SEEDS = tuple(range(178101, 178109))
MODES = ("pool", "direct")
ROOT = Path("runs/transfer-choice/policies")
FLOW = Flow()


@dataclass(frozen=True)
class Fit:
    worlds: int = 256
    steps: int = 48
    batches: int = 320
    lr: float = 0.009
    max_norm: float = 1.0
    center: float = 1.2
    discount: float = 0.93
    trace: float = 0.85
    entropy: float = 0.01


DEFAULT = Fit()


def create(seed, mode):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return ChoiceNetwork(Choice(read=mode))


def settings(rule, seed, fit):
    return {
        "seed": seed,
        "fit": asdict(fit),
        "flow": asdict(FLOW),
        "choice": asdict(rule.spec),
        "parameters": sum(p.numel() for p in rule.parameters()),
    }


def train(seed, mode, *, fit=DEFAULT, device="cpu", graph=False):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("CUDA hardware required for graph capture")
    net = create(seed, mode)
    sim = rooted(net, FLOW).to(device)
    t = monotonic()
    windows = Windows(sim, fit.worlds, fit.steps, seed)

    def objective(lives):
        food = lives.events["received"]
        loss, info = lives.loss(
            food - fit.center,
            gamma=fit.discount,
            trace=fit.trace,
            entropy_weight=fit.entropy,
        )
        return loss, {**info, "intake": food.mean()}

    trainer = PopulationTrainer(
        sim, Inlets.name, fit, objective, events=("received",), graph=graph
    )

    def report(row):
        print(
            seed,
            mode,
            row["batch"],
            "intake",
            round(row["intake"], 5),
            "entropy",
            round(row["entropy"], 5),
            "seconds",
            round(monotonic() - t, 1),
            flush=True,
        )

    curve = fit_batches(trainer, windows, callback=report)
    return {
        "settings": settings(net, seed, fit),
        "torch": str(torch.__version__),
        "device": str(device),
        "graph": graph,
        "curve": curve,
        "network": {k: v.tolist() for k, v in net.state_dict().items()},
    }


def restore(data, seed, mode, fit=DEFAULT):
    net = create(seed, mode)
    curve = data["curve"]
    expected = [*range(20, fit.batches, 20), fit.batches]
    if (
        data["settings"] != settings(net, seed, fit)
        or [v["batch"] for v in curve] != expected
    ):
        raise ValueError("Changed settings or missing updates")
    for row in curve:
        if (
            set(row) != {"batch", "intake", "policy", "critic", "entropy", "gradient"}
            or not torch.isfinite(torch.tensor(list(row.values()))).all()
        ):
            raise ValueError("Invalid training statistics")
    target = net.state_dict()
    weights = data["network"]
    if target.keys() != weights.keys():
        raise ValueError("Need all parameters and kinetic buffers")
    state = {}
    for k, v in target.items():
        tensor = torch.tensor(weights[k], dtype=v.dtype)
        if (
            not tensor.isfinite().all()
            or tensor.shape != v.shape
            or ("kinetics." in k and not torch.equal(tensor, v))
        ):
            raise ValueError("Invalid weights or altered kinetic constants")
        state[k] = tensor
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


def read(root, seed, mode, *, fit=DEFAULT):
    return restore(load(root / f"{mode}-{seed}.json.gz"), seed, mode, fit)


def study(
    out=ROOT,
    *,
    seeds=SEEDS,
    modes=MODES,
    fit=DEFAULT,
    device="cpu",
    graph=False,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or not modes
        or len(set(modes)) != len(modes)
        or set(modes) - set(MODES)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Use distinct fit seeds and network types, and one mode")
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            if audit or reproduce or (resume and path.exists()):
                data = load(path)
                restore(data, seed, mode, fit)
                if not reproduce:
                    continue
            result = train(seed, mode, fit=fit, device=device, graph=graph)
            restore(result, seed, mode, fit)
            if reproduce:
                if (
                    data["curve"] != result["curve"]
                    or data["network"] != result["network"]
                ):
                    raise ValueError("Training changed")
            else:
                save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

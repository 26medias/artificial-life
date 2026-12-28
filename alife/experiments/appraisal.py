"""Compare directly interpretable, decoded and fully latent regulation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments.archive import load, save
from alife.habitats.current import Current
from alife.learning.appraisal import AppraisalTrainer, batch
from alife.neural.appraisal import MODES, Appraisal, AppraisalSpec

SEEDS = (108007, 108011, 108029, 108047, 108061, 108079, 108089, 108107)


@dataclass(frozen=True)
class Fit:
    batches: int = 1000
    worlds: int = 384
    lr: float = 0.004
    max_norm: float = 1.0
    entropy: float = 0.015
    reconstruct: float = 0.03
    predict: float = 1.0
    gamma: float = 0.95
    trace: float = 0.8

    def __post_init__(self):
        if (
            min(self.batches, self.worlds, self.lr, self.max_norm) <= 0
            or min(self.entropy, self.reconstruct, self.predict) < 0
            or not 0 <= self.gamma <= 1
            or not 0 <= self.trace <= 1
        ):
            raise ValueError("Invalid optimization settings")


def train(mode, seed, cfg, fit, device, *, graph=False, report=50, verbose=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Appraisal(AppraisalSpec(channels=cfg.channels), mode).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    trainer = AppraisalTrainer(model, fit, graph=graph)
    start = monotonic()
    curve, block = [], []
    for i in range(fit.batches):
        flow, draws = batch(cfg, layout, seed, i)
        stats = trainer.update(flow, draws, i)
        block.append(torch.stack(list(stats.values())).detach())
        if (i + 1) % report == 0 or i + 1 == fit.batches:
            data = torch.stack(block).mean(0).cpu()
            if not data.isfinite().all():
                raise FloatingPointError("Nonfinite optimization trajectory")
            point = {
                "batch": i + 1,
                "count": len(block),
                **dict(zip(stats, data.tolist(), strict=True)),
            }
            curve.append(point)
            block.clear()
            if verbose:
                print(
                    mode,
                    seed,
                    i + 1,
                    *[
                        round(point[k], 4)
                        for k in ("net", "intake", "harm", "error", "gradient")
                    ],
                    "s",
                    round(monotonic() - start, 2),
                    flush=True,
                )
    return model.cpu().eval(), {
        "mode": mode,
        "seed": seed,
        "current": asdict(cfg),
        "fit": asdict(fit),
        "torch": str(torch.__version__),
        "device": str(device),
        "graph": graph,
        "curve": curve,
    }


def export(path, model, info):
    if model.address_encoder is not None:
        raise ValueError("This archive format records the shared encoder only")
    save(
        path,
        {
            "format": "appraisal-1",
            "spec": asdict(model.spec),
            "info": info,
            "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
        },
    )


def read(path, device="cpu", *, greedy=False):
    packet = load(path)
    if packet["format"] != "appraisal-1":
        raise ValueError("Expected an appraisal controller")
    info = packet["info"]
    with torch.random.fork_rng(devices=[]):
        model = Appraisal(AppraisalSpec(**packet["spec"]), info["mode"], greedy=greedy)
    values = {k: torch.tensor(v) for k, v in packet["parameters"].items()}
    if any(not v.isfinite().all() for v in values.values()):
        raise ValueError("Nonfinite policy values")
    model.load_state_dict(values)
    return model.eval().to(device), info


def study(
    cfg, fit, device, out, *, modes=MODES, seeds=SEEDS, graph=False, resume=False
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Graph training requires CUDA")
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            if resume and path.exists():
                _, r = read(path)
                if (
                    r["seed"],
                    r["mode"],
                    r["fit"],
                    r["current"],
                    r["graph"],
                    r["device"],
                ) != (seed, mode, asdict(fit), asdict(cfg), graph, str(device)):
                    raise ValueError("Unexpected training archive")
                continue
            model, info = train(mode, seed, cfg, fit, device, graph=graph, verbose=True)
            export(path, model, info)
            other, _ = read(path)
            torch.testing.assert_close(
                model.state_dict(), other.state_dict(), atol=0, rtol=0
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/appraisal"))
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--predict", type=float, default=Fit.predict)
    p.add_argument("--steps", type=int, default=Current.steps)
    p.add_argument("--sites", type=int, default=Current.sites)
    args = p.parse_args()
    torch.set_num_threads(2)
    cfg = Current(steps=args.steps, sites=args.sites)
    fit = Fit(batches=args.batches, worlds=args.worlds, predict=args.predict)
    study(
        cfg,
        fit,
        args.device,
        args.out,
        modes=args.modes,
        seeds=args.seeds,
        graph=args.graph,
        resume=args.resume,
    )

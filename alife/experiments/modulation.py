"""Fit an additional retention pathway while keeping the original brain frozen."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments.adaptation import SEEDS, Fit, Trainer, batch, restore
from alife.experiments.retention import STORES, transplant
from alife.habitats.sampling import Trial
from alife.neural.modulation import ModulatedSite

KINDS = ("direct", "leaky")
CONFIG = Fit(batches=500, lr=0.006, anchor=0.0)
TRIAL = Trial(steps=48, materials=16, jitter=15)
POLICIES = Path("results/adaptation/policies")


def build(root, seed, kind, device="cpu"):
    source, info = restore(root / f"hybrid-{seed}.json.gz", "cpu")
    if info["seed"] != seed or info["method"] != "hybrid":
        raise ValueError("Wrong starting policy")
    base = transplant(source, STORES["merge80"], weighted=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 215003)
        return ModulatedSite(base, kind).to(device)


def budget(model):
    state = model.initial(Layout(1, 1, next(model.parameters()).device), {})
    return {
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "private_bytes": sum(v.element_size() * v.numel() for v in state.values()),
    }


def fit(model, seed, config, trial, *, graph=False, every=50):
    device = next(model.parameters()).device
    layout = Layout(config.worlds, 1, device)
    trainer = Trainer(model, config, graph=graph)
    summary = {
        "seed": seed,
        "world_seed": seed + 215003,
        "kind": model.modulator.kind,
        "config": asdict(config),
        "trial": asdict(trial),
        "budget": budget(model),
        "torch": str(torch.__version__),
        "device": str(device),
        "graph": graph,
        "curve": [],
    }
    start = time.monotonic()
    block = []
    for i in range(config.batches):
        sample, draws = batch(layout, trial, summary["world_seed"], i)
        metrics = trainer.update(sample, draws, i)
        block.append(torch.stack(list(metrics.values())).detach())
        if (i + 1) % every == 0 or i + 1 == config.batches:
            means = torch.stack(block).mean(0).cpu()
            if not means.isfinite().all():
                raise FloatingPointError("Invalid learning curve")
            result = {"batch": i + 1, **dict(zip(metrics, means.tolist(), strict=True))}
            summary["curve"].append(result)
            print(
                seed,
                summary["kind"],
                i + 1,
                round(result["net"], 4),
                round(result["gradient"], 5),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            block.clear()
    return summary


def export(path, model, summary):
    data = {
        "format": 1,
        "summary": summary,
        "parameters": {k: v.tolist() for k, v in model.modulator.state_dict().items()},
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )


def read(path, root=POLICIES, device="cpu"):
    data = json.loads(gzip.decompress(path.read_bytes()))
    info = data["summary"]
    if data["format"] != 1:
        raise ValueError("Unsupported modulator format")
    model = build(root, info["seed"], info["kind"], device)
    model.modulator.load_state_dict(
        {k: torch.tensor(v) for k, v in data["parameters"].items()}
    )
    return model.eval(), info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=POLICIES)
    p.add_argument("--out", type=Path, default=Path("runs/modulation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--kinds", nargs="+", choices=(*KINDS, "fitted"), default=KINDS)
    p.add_argument("--batches", type=int, default=CONFIG.batches)
    p.add_argument("--worlds", type=int, default=CONFIG.worlds)
    args = p.parse_args()
    torch.set_num_threads(2)
    config = Fit(**{**asdict(CONFIG), "batches": args.batches, "worlds": args.worlds})
    for seed in args.seeds:
        for kind in args.kinds:
            brain = build(args.root, seed, kind, args.device)
            info = fit(
                brain,
                seed,
                config,
                TRIAL,
                graph=args.graph and args.device.startswith("cuda"),
            )
            export(args.out / f"{kind}-{seed}.json.gz", brain, info)

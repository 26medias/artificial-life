"""Learn a private graph of sensory transitions before the first need arises."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import routes as a
from alife.analysis.estimates import paired_blocks
from alife.experiments.archive import load, save
from alife.habitats.routes import SPACES
from alife.learning import routes as l
from alife.neural.routes import POLICIES

OUT = Path("runs/routes")
SEEDS = tuple(range(207101, 207113))
BOOT = 207201
PRIMARY = "plane.distinct.plan-immediate.success"
ARMS = tuple(f"{s}.{t}" for s in SPACES for t in a.APPEARANCE)


def settings(seed, design=a.DESIGN, spec=a.SPEC, fit=l.FIT):
    return {
        "seed": seed,
        "design": asdict(design),
        "spec": asdict(spec),
        "fit": asdict(fit),
        "spaces": {
            k: {"shape": list(v.shape), "ports": v.ports, "seed": seed + 10000 * i}
            for i, (k, v) in enumerate(SPACES.items())
        },
        "appearance": a.APPEARANCE,
        "policies": list(POLICIES),
        "columns": list(a.COLUMNS),
    }


def fit_encoder(seed, fit):
    mixture, model, report = l.train(seed, fit)
    return {
        "mixing": mixture.tolist(),
        "report": report,
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def restore(data, fit=l.FIT):
    matrix = torch.tensor(data["mixing"])
    if matrix.shape != (fit.channels, fit.inputs) or not torch.allclose(
        matrix.T @ matrix, torch.eye(fit.inputs), atol=1e-5
    ):
        raise ValueError("Expected orthonormal mixing columns")
    weights = {
        k: torch.tensor(v, dtype=torch.float32) for k, v in data["weights"].items()
    }
    with torch.random.fork_rng(devices=[]):
        model = l.create(fit)
    if weights.keys() != model.state_dict().keys() or any(
        weights[k].shape != v.shape or not weights[k].isfinite().all()
        for k, v in model.state_dict().items()
    ):
        raise ValueError("Changed encoder structure")
    model.load_state_dict(weights)
    return matrix, model.eval().requires_grad_(False)


def read(root, seed):
    if seed not in SEEDS:
        raise ValueError("Unknown sensory fit")
    archive = load(root / f"{seed}.json.gz")
    if archive["settings"] != settings(seed):
        raise ValueError("Unexpected sensory or route settings")
    return restore(archive["encoder"])


def matched(first, second, space, design):
    """Keep the same movement history, contacts and private random draws."""
    if any(
        first.get(k) != second.get(k) for k in ("start", "targets", "wiring", "paths")
    ):
        raise ValueError("Different physical worlds between textures")

    def history(row):
        shape = torch.Size(
            (design.explore, design.worlds, len(a.COLUMNS) + space.actions)
        )
        return a.decode(row["explore"], shape)[..., :6]

    if not history(first).equal(history(second)):
        raise ValueError("Sensory aliases changed pre-need exploration")


def trial(
    seed,
    out,
    *,
    design=a.DESIGN,
    spec=a.SPEC,
    fit=l.FIT,
    device="cpu",
    audit=False,
    reproduce=False,
    resume=False,
):
    if seed not in SEEDS or sum((resume, audit, reproduce)) > 1:
        raise ValueError("Use a registered seed and one operation")
    cfg = settings(seed, design, spec, fit)
    path = out / f"{seed}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg or set(saved["records"]) != set(ARMS):
            raise ValueError("Changed worlds, controls or fitting schedule")
        encoded = saved["encoder"]
    if not reuse or reproduce:
        fitted = fit_encoder(seed, fit)
        if reproduce and fitted != encoded:
            raise ValueError("Sensory fit changed")
        encoded = fitted
    mixture, model = restore(encoded, fit)
    record, metrics = {}, {}
    for k in ("held_out", "noisy", "zero"):
        value = torch.tensor([encoded["report"][k]], dtype=torch.double)
        if not value.isfinite().all() or value.item() < 0:
            raise ValueError("Invalid reconstruction error")
        metrics["reconstruction." + k] = value
    for arm in ARMS:
        body, appearance = arm.split(".")
        space = SPACES[body]
        if reuse:
            data = saved["records"][arm]
        if not reuse or reproduce:
            raw = a.sample(
                model,
                mixture,
                space,
                appearance,
                cfg["spaces"][body]["seed"],
                design=design,
                spec=spec,
                noise=fit.noise,
                device=device,
            )
            if reproduce and raw != data:
                raise ValueError("Exploration or choices after a new need changed")
            data = raw
        row = a.inspect(data, space, design, spec)
        record[arm] = data
        for k, v in row.items():
            metrics[f"{arm}.{k}"] = v
    for body, space in SPACES.items():
        matched(record[body + ".distinct"], record[body + ".repeated"], space, design)
        for key in (
            "plan.success",
            "plan-immediate.success",
            "plan-rewired.success",
            "wrong",
        ):
            metrics[body + ".distinct-repeated." + key] = (
                metrics[body + ".distinct." + key] - metrics[body + ".repeated." + key]
            )
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "encoder": encoded,
                "records": record,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    return metrics


def study(out=OUT, *, seeds=SEEDS, repeats=32768, **kwargs):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Use distinct encoder fits")
    rows = {}
    for seed in seeds:
        start = monotonic()
        rows[seed] = trial(seed, out, **kwargs)
        names = (
            "reconstruction.held_out",
            PRIMARY,
            "plane.repeated.plan-immediate.success",
            "volume.distinct.plan-immediate.success",
            "network.distinct.plan-immediate.success",
        )
        print(
            seed,
            *(f"{k}={rows[seed][k][-1]:.6f}" for k in names),
            "seconds",
            round(monotonic() - start, 2),
            flush=True,
        )
    if set(seeds) == set(SEEDS):
        path = out / "summary.json"
        summary = paired_blocks(rows, SEEDS, development=0, seed=BOOT, repeats=repeats)
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Route aggregation changed")
        else:
            save(path, summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    group = parser.add_mutually_exclusive_group()
    for option in ("resume", "audit", "reproduce"):
        group.add_argument("--" + option, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))

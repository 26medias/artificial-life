"""Test how an organism revises its memories when the world changes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout, RandomStream
from alife.experiments import evidence
from alife.experiments.archive import load, save
from alife.neural.revision import Revision

SOURCES = Path("results/evidence/policies")
LAWS = ("material", "motion")
CHANGES = ("stable", "reverse", "switch")
SEEDS = tuple(i + 2000 for i in evidence.SEEDS)
MODES = ("leaky", "tied", "direct")


@dataclass(frozen=True)
class Fit:
    batches: int = 800
    worlds: int = 128
    steps: int = 24
    rate: float = 0.009
    late: float = 0.003
    decay: int = 500
    clip: float = 1.0

    def __post_init__(self):
        if (
            min(self.batches, self.worlds, self.decay) < 1
            or self.steps < 4
            or not 0 < self.late <= self.rate < 1
            or not 0 < self.clip < float("inf")
        ):
            raise ValueError("Invalid contact training schedule")


@dataclass(frozen=True)
class Contacts:
    cues: torch.Tensor
    touch: torch.Tensor
    outcomes: torch.Tensor


def experience(seed, index, worlds, *, steps=24, law=None, change=None, when=None):
    """Draw the two possible effects for identical physical stimuli.

    Return only receptor data. A change at index k means k contacts have
    already occurred under the old assignment. The next outcome uses the new one.
    """
    if (
        worlds < 1
        or steps < 4
        or (law is not None and law not in LAWS)
        or (change is not None and change not in CHANGES)
        or (when is not None and not 0 < when < steps)
    ):
        raise ValueError("Invalid schedule or encounter rule")
    stream = RandomStream(seed, "cpu", "revision", str(index))
    x, y, materials = evidence.sequence(
        seed, index, replace(evidence.TASK, motion_probability=0.0), worlds, steps
    )
    other_x, other_y, motion = evidence.sequence(
        seed, index, replace(evidence.TASK, motion_probability=1.0), worlds, steps
    )
    if not torch.equal(x, other_x) or not torch.equal(y, other_y):
        raise ValueError("Outcome rules changed the measurements")
    if law is None:
        uses_motion = stream.fork("start").uniform(worlds, 1, 1) < 0.5
    else:
        uses_motion = torch.full((worlds, 1, 1), law == "motion", dtype=torch.bool)
    earlier = torch.where(uses_motion, motion, materials)
    other = torch.where(uses_motion, materials, motion)
    if change is None:
        case = (stream.fork("change").uniform(worlds, 1, 1) * 3).long()
    else:
        case = torch.full((worlds, 1, 1), CHANGES.index(change))
    later = torch.where(
        case == 0, earlier, torch.where(case == 1, earlier.flip(-1), other)
    )
    if when is None:
        low = steps // 4
        when = (
            low
            + (stream.fork("time").uniform(worlds, 1, 1) * (steps - 2 * low + 1)).long()
        )
    effects = torch.where(torch.arange(steps)[None, :, None] < when, earlier, later)
    return Contacts(x, y, effects)


def rollout(model, stream, *, override=None, details=False):
    """Read before each contact and learn from the outcome only afterwards."""
    cues, touches, z = stream.cues, stream.touch, stream.outcomes
    worlds, steps, _ = cues.shape
    layout = Layout(worlds, 1, cues.device, cues.dtype)
    active = layout.founders()
    if (
        override is not None
        and not callable(override)
        and override.shape != (worlds, steps, 2)
    ):
        raise ValueError("Supply a retention path for every life and event")
    state = model.initial(layout)
    probabilities, history = [], []
    for i in range(steps):
        predict, _ = model(cues[:, None, i : i + 1], state)
        probabilities.append((predict[:, 0, 0] * z[:, i]).sum(-1))
        change = None
        if callable(override):
            change = partial(override, i)
        elif override is not None:
            change = override[:, i : i + 1]
        state, trace = model.step(
            state,
            touches[:, i : i + 1],
            z[:, i : i + 1],
            active,
            override=change,
        )
        if details:
            history.append({**trace, "weights": state["scores"].softmax(-1)})
    output = {"assigned": torch.stack(probabilities, 1)}
    if details:
        output.update({k: torch.cat([h[k] for h in history], 1) for k in history[0]})
    return output


def create(base, seed, kind, *, tied=False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Revision(base, kind=kind, tied=tied)


def build(seed, mode, sources=SOURCES):
    if mode not in MODES:
        raise ValueError("Unknown retention model")
    base = evidence.read(sources, "adaptive", seed - 2000)
    return create(
        base, seed, "direct" if mode == "direct" else "leaky", tied=mode == "tied"
    )


def settings(model, seed, mode, fit):
    return {
        "seed": seed,
        "mode": mode,
        "kind": model.kind,
        "tied": model.tied,
        "projection": seed - 2000,
        "fit": asdict(fit),
        "task": asdict(evidence.TASK),
        "memory": asdict(model.spec),
        "trainable": sum(v.numel() for v in model.parameters() if v.requires_grad),
        "frames": model.regulator.frames,
    }


def train(seed, mode, *, sources=SOURCES, fit=Fit()):
    model = build(seed, mode, sources)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=fit.rate
    )
    curve = []
    for i in range(fit.batches):
        if i == fit.decay:
            for group in optimizer.param_groups:
                group["lr"] = fit.late
        contacts = experience(seed, i, fit.worlds, steps=fit.steps)
        forecasts = rollout(model, contacts)
        loss = -forecasts["assigned"][:, 1:].log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), fit.clip, error_if_nonfinite=True
        )
        optimizer.step()
        curve.append(loss.detach().item())
    return {
        **settings(model, seed, mode, fit),
        "losses": curve,
        "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, seed, mode, *, sources=SOURCES, fit=Fit()):
    model = build(seed, mode, sources)
    loss = torch.as_tensor(data["losses"])
    if (
        any(data.get(k) != v for k, v in settings(model, seed, mode, fit).items())
        or loss.shape != (fit.batches,)
        or not loss.isfinite().all()
        or loss.min() < 0
    ):
        raise ValueError("Different memory design or invalid loss history")
    trained = {k for k, v in model.named_parameters() if v.requires_grad}
    parameters = {k: torch.as_tensor(v) for k, v in data["parameters"].items()}
    if not all(v.isfinite().all() for v in parameters.values()):
        raise ValueError("Nonfinite regulator weights")
    if any(
        k not in parameters or not torch.equal(parameters[k], v)
        for k, v in model.state_dict().items()
        if k not in trained
    ):
        raise ValueError("Frozen sensory or kinetic parameters changed")
    model.load_state_dict(parameters, strict=True)
    return model.eval()


def read(root, seed, mode, *, sources=SOURCES, fit=Fit()):
    return validate(
        load(root / f"{mode}-{seed}.json.gz"), seed, mode, sources=sources, fit=fit
    )


def study(
    out,
    *,
    seeds=SEEDS,
    modes=MODES,
    sources=SOURCES,
    fit=Fit(),
    resume=False,
    audit=False,
):
    for seed in seeds:
        for mode in modes:
            clock = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            existing = audit or (resume and path.exists())
            data = (
                load(path) if existing else train(seed, mode, sources=sources, fit=fit)
            )
            validate(data, seed, mode, sources=sources, fit=fit)
            if not existing:
                save(path, data)
            tail = data["losses"][-25:]
            print(
                seed,
                mode,
                round(sum(tail) / len(tail), 5),
                "seconds",
                round(monotonic() - clock, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/revision"))
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

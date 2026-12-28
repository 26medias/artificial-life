"""Which part of a moving body's experience makes its sensory weights useful?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments import evaluate_nocturnal as ev
from alife.experiments import nocturnal as n
from alife.experiments import rewiring as r
from alife.experiments import twilight as tw
from alife.experiments.archive import load, save
from alife.habitats.encounters import palette
from alife.learning.encounters import batch
from alife.learning.vapor import TrailCourse

SEED = 170031
BOOT = 170151
ARMS = (
    "own",
    "signatures",
    "history",
    "donor",
    "new_draws",
    "rotate",
    "rest",
    "blind",
    "zero",
)
# 'signatures' shares just the four signatures with the original body.
# 'history' shares the history of motion, releases and events.


class NoFeedback(TrailCourse):
    def observe(self, fields, body, tick):
        obs = super().observe(fields, body, tick)
        return {**obs, "feedback": torch.zeros_like(obs["feedback"])}


@dataclass(frozen=True)
class Lesson:
    weights: torch.Tensor
    positions: torch.Tensor
    contacts: torch.Tensor
    moves: torch.Tensor

    def counts(self):
        totals = torch.cat(
            (self.contacts.sum(0), (self.moves != 0).sum(0)[..., None]), dim=-1
        )
        return totals[:, 0].long().tolist()


def replay(model, course, data, moves):
    """Sample the full local arrays along a fixed sequence of displacements.

    No recorded labels, material indices, targets or actions enter link.observe.
    Positions and contact events below are observer checks only.
    """
    state = course.begin(model, data)
    fields, body, memory = state.fields, state.body, state.memory
    weights = memory["association"]
    positions, contacts = [], []
    for t, action in enumerate(moves):
        obs = course.observe(fields, body, t)
        memory, views = model.summaries(obs, memory)
        weights = model.link.observe(weights, views["odor"], views["light"])
        fields, body, events = course.advance(fields, body, {"motor": action}, t)
        positions.append(body["position"])
        contacts.append(events["touch"])
    return Lesson(weights, torch.stack(positions), torch.stack(contacts), moves)


def check_history(first, second):
    for name in ("contacts", "positions", "moves"):
        if not torch.equal(getattr(first, name), getattr(second, name)):
            raise ValueError(f"Changing signatures altered daylight {name}")


def acquisition(source, seed, worlds, *, task=n.TASK):
    trial = tw.conditions(task)["ordinary"]
    model = tw.controller(source, trial)
    test = trial.test
    cpu = Layout(worlds, 1, torch.device("cpu"))
    device = model.motors.device
    order = r.wiring(cpu, trial.test.chemistry.compounds, seed, 0, 0).to(device)

    def route(cls=TrailCourse):
        course = cls(task, device, exposure=test.exposure, chemistry=test.chemistry)
        course.eye.wire(order[:, None])
        return course

    course = route()
    initial, draws = batch(task, cpu, seed, 0)
    data = initial.to(device)
    draws = draws.to(device)
    start = course.begin(model, data)
    day, fork = course.segment(model, start, test.prefix, draws)
    own = replay(model, course, data, day.actions)
    if not torch.equal(own.weights, day.memory["association"]) or not torch.equal(
        own.contacts, day.contacts
    ):
        raise ValueError("Sensory replay changed a learned map or the contacts")
    rng = RandomStream(seed, "cpu", "encounter", "0", "surfaces")
    colors = palette(task, cpu, rng)

    def replacement(shift):
        new, _ = batch(task, cpu, seed, 0, spectra=colors.roll(shift, 0))
        other = replay(model, course, new.to(device), day.actions)
        check_history(own, other)
        return other.weights

    def donate(weights):
        # Move the preceding life to the current row and correct its input order.
        return r.transplant(weights.roll(1, 0), order.roll(1, 0), order)

    # If the donor in row i-1 uses the next palette it sees the signatures
    # of recipient i. The recipient itself can also use the preceding palette.
    maps = {
        "own": own.weights,
        "history": replacement(1),
        "signatures": donate(replacement(-1)),
        "donor": donate(own.weights),
    }
    own_totals = own.counts()
    donor_totals = own_totals[-1:] + own_totals[:-1]
    teaching = {
        "own": own_totals,
        "history": own_totals,
        "signatures": donor_totals,
        "donor": donor_totals,
    }

    new = RandomStream(seed, "cpu", "other movements").uniform(*draws.shape).to(device)
    alternative, _ = course.segment(model, start, test.prefix, new)
    silent, _ = route(NoFeedback).segment(model, start, test.prefix, draws)
    for label, actions in (
        ("new_draws", alternative.actions),
        ("rotate", day.actions.roll(test.prefix // 2, 0)),
        ("rest", torch.zeros_like(day.actions)),
        ("blind", silent.actions),
    ):
        lesson = replay(model, course, data, actions)
        if label in ("new_draws", "blind"):
            branch = alternative if label == "new_draws" else silent
            if not torch.equal(lesson.weights, branch.memory["association"]):
                raise ValueError("Feedback affected the map outside the sensory stream")
        maps[label] = lesson.weights
        teaching[label] = lesson.counts()
    maps["zero"] = torch.zeros_like(own.weights)
    return model, test, course, day, fork, draws, maps, teaching


@torch.inference_mode()
def measure(source, seed, worlds, *, task=n.TASK):
    if worlds < 2:
        raise ValueError("Require at least one possible donor per life")
    model, test, course, day, state, draws, maps, teaching = acquisition(
        source, seed, worlds, task=task
    )
    actions = {}
    for arm in ARMS:
        start = replace(state, memory={**state.memory, "association": maps[arm]})
        night, end = course.segment(model, start, task.steps, draws)
        if not torch.equal(end.memory["association"], maps[arm]):
            raise ValueError("The sensory link changed after the switch")
        actions[arm] = ev.record(day.followed_by(night), test)
    return {"teaching": teaching, "actions": actions}


def score(raw, worlds, *, task=n.TASK):
    test = tw.conditions(task)["ordinary"].test
    if set(raw["actions"]) != set(ARMS) or set(raw["teaching"]) != set(ARMS) - {"zero"}:
        raise ValueError("Missing movement or map conditions")
    table = {}
    original = raw["actions"]["own"]
    for k in ARMS:
        trial = raw["actions"][k]
        ledger = ev.counts(trial, worlds, test)
        if k == "own":
            prefix = ledger[:, :4]
        elif trial["prefix"] != original["prefix"] or not torch.equal(
            ledger[:, :4], prefix
        ):
            raise ValueError("A transplant changed earlier experience")
        gain, harm, effort = ledger[:, 4:].sum(1).double().mean(0).unbind()
        net = gain - harm - task.cost * effort
        table["night." + k] = [float(gain), float(harm), float(effort), float(net)]
    for k in ARMS[:-1]:
        v = torch.tensor(raw["teaching"][k])
        if (
            v.shape != (worlds, 3)
            or v.dtype != torch.long
            or v.min() < 0
            or v[:, 2].max() > test.prefix
            or v[:, :2].sum(1).max() > task.surfaces + 3
        ):
            raise ValueError("Invalid daylight counts")
        if k == "own":
            base = v
            if not torch.equal(base, prefix.sum(1)):
                raise ValueError("Invalid original actions")
        if k in ("donor", "signatures", "history") and not torch.equal(
            v, base if k == "history" else base.roll(1, 0)
        ):
            raise ValueError("Daylight counts changed with the material signatures")
        if k == "rotate" and not torch.equal(v[:, 2], base[:, 2]):
            raise ValueError("Shifted actions changed the movement budget")
        if k == "rest" and v[:, 2].any():
            raise ValueError("Resting body moved")
        table["day." + k] = v.double().mean(0).tolist()
    return table


def summarize(rows, repeats=32768):
    values = {
        k: torch.tensor([row[k] for row in rows], dtype=torch.float64) for k in rows[0]
    }
    night = {k: values["night." + k] for k in ARMS}
    contrasts = {"own_minus_" + k: night["own"] - night[k] for k in ARMS[1:]}
    for k in ("signatures", "history"):
        contrasts[k + "_minus_donor"] = night[k] - night["donor"]
    contrasts["interaction"] = (
        contrasts["own_minus_signatures"] - contrasts["history_minus_donor"]
    )
    return {
        "means": {k: v.mean(0).tolist() for k, v in values.items()},
        "contrasts": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    *,
    root=tw.ROOT,
    sources=n.SOURCES,
    seeds=n.SEEDS,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
    worlds=2048,
    seed=SEED,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(n.SEEDS)
        or worlds < 2
    ):
        raise ValueError("Use distinct trained motors and multiple lives")
    rows = []
    for motor in seeds:
        start = monotonic()
        name = f"motor-{motor}.json.gz"
        source = n.read(
            root,
            motor,
            sources=sources,
            device=device if not audit or reproduce else "cpu",
        )
        key = seed + n.SEEDS.index(motor)
        trial = tw.conditions()["ordinary"]
        settings = {
            "motor": motor,
            "actor": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            "worlds": worlds,
            "seed": key,
            "task": asdict(n.TASK),
            "chemistry": asdict(trial.test.chemistry),
            "frames": trial.frames,
            "rate": trial.rate,
        }
        path = out / name
        existing = audit or reproduce or (resume and path.exists())
        if existing:
            result = load(path)
            if result["settings"] != settings:
                raise ValueError("Motor, body or world changed")
            if reproduce:
                if str(device) != result["device"]:
                    raise ValueError("Exact replay needs the recorded device")
                if measure(source, key, worlds) != result["observations"]:
                    raise ValueError(f"Replay mismatch for motor {motor}")
        else:
            result = {
                "settings": settings,
                "device": str(device),
                "torch": str(torch.__version__),
                "observations": measure(source, key, worlds),
            }
        current = score(result["observations"], worlds)
        rows.append(current)
        if not existing:
            save(path, result)
        print(
            motor,
            *[round(current["night." + k][-1], 4) for k in ARMS],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if tuple(seeds) == n.SEEDS and worlds == 2048 and seed == SEED:
        data = {
            "motors": list(seeds),
            "measures": list(ev.METRICS),
            "fits": rows,
            "main": summarize(rows[1:]),
        }
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != data:
                raise ValueError("Mismatched day or night estimates")
        else:
            save(path, data)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tw.ROOT)
    p.add_argument("--sources", type=Path, default=n.SOURCES)
    p.add_argument("--out", type=Path, default=Path("runs/donors"))
    p.add_argument("--seeds", type=int, nargs="+", choices=n.SEEDS, default=n.SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))

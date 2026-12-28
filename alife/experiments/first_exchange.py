"""The consequences of one naturally selected transfer and one private reading."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.events import FirstEvents
from alife.core import Controller, RandomStream
from alife.experiments.archive import load, save
from alife.experiments.evaluate_exchange import (
    QUANTITIES,
    array,
    close,
    ledger,
    measure,
)
from alife.experiments.exchange_learning import (
    DEFAULT_RATES,
    DISTANCES,
    GROUP,
    Ecology,
    build,
    probe,
)
from alife.spatial.exchange import contacts

BRANCHES = {
    "natural": (True, True),
    "blocked": (False, False),
    "hidden": (True, False),
    "reported": (False, True),
}
BOOT = 129043
LABELS = ("take", "loss")


@dataclass(frozen=True)
class Study:
    worlds: int = 512
    batches: int = 8
    slots: int = 6
    search: int = 128
    window: int = 128
    first_seed: int = 129001

    def __post_init__(self):
        if (
            min(self.worlds, self.batches, self.search, self.window) < 1
            or self.slots < 2
            or self.window % 2
        ):
            raise ValueError(
                "Use positive settings, at least two bodies and even windows"
            )
        env = Ecology()
        ticks = self.search + 8 * self.window
        if (
            ticks >= env.lifetime
            or ticks * (self.slots * env.flux + env.basal + env.work + env.cost)
            >= env.initial
            or ticks * (self.slots * env.flux * env.efficiency + env.aperture)
            >= env.limit - env.initial
        ):
            raise ValueError("This analysis assumes no transfer limits or deaths")

    def times(self):
        return (1, self.window // 2, 2 * self.window, 4 * self.window, 8 * self.window)

    def seeds(self, index):
        if not 0 <= index < self.batches:
            raise ValueError("Invalid batch index")
        seed = self.first_seed + 2 * index
        return seed, seed + 1


def identify(field, pop, record):
    """Identify an isolated unilateral withdrawal with slot zero involved."""
    b = pop.body
    mask = contacts(
        field.box, b["position"], record.intents["velocity"], b["radius"], pop.alive
    )
    solo = mask.sum(-1).eq(1)
    partners = mask[:, 0] & solo & solo[:, :1]
    pump = record.actions["pump"]
    paid = record.events["extracted"].gt(0)
    took = paid[:, 0] & (partners & pump.eq(0)).any(-1)
    lost = pump[:, 0].eq(0) & (partners & paid).any(-1)
    return took | lost, took, partners


@torch.inference_mode()
def discover(sim, cfg, index):
    seed, continuation = cfg.seeds(index)
    state = sim.start(cfg.worlds, seed=seed)
    recorder = FirstEvents()
    for _ in range(cfg.search):
        step = sim(state)
        record = step.records[GROUP]
        flag, took, partner = identify(sim.habitat.cfg, state.groups[GROUP], record)
        recorder.observe(
            state,
            step.state,
            flag,
            took=took,
            partner=partner,
            intents=record.intents,
            actions=record.actions,
            events=record.events,
        )
        state = step.state
    pairs = recorder.finish(seed=continuation)
    return pairs


@torch.inference_mode()
def block(sim, pair):
    """Resolve unchanged paths without one pump's output. Retain its cost."""
    m = pair.measurements
    took = m["took"]
    partner = m["partner"]
    focal = torch.zeros_like(partner)
    focal[:, 0] = True
    user = torch.where(took[:, None], focal, partner)
    payer = torch.where(took[:, None], partner, focal)
    intent = m["intents"]
    if not (user.sum(-1).eq(1) & payer.sum(-1).eq(1)).all():
        raise ValueError("Expected an isolated pair")
    if not (
        m["actions"]["pump"][user].eq(1).all()
        and m["actions"]["pump"][payer].eq(0).all()
    ):
        raise ValueError("Not a unilateral withdrawal")

    def settle(commands):
        # The funded habitat has neither random settlement nor births.
        return sim.habitat(
            pair.before,
            {GROUP: commands},
            RandomStream(pair.before.seed, pair.before.device),
        )

    original = settle(intent)
    baseline = pair.after.groups[GROUP]
    for a, b in [
        (original.fields, pair.after.fields),
        (original.groups[GROUP].body, baseline.body),
        (original.groups[GROUP].events, m["events"]),
    ]:
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    changed = settle({**intent, "extract": torch.where(user, 0.0, intent["extract"])})
    stopped = changed.groups[GROUP]
    if not stopped.survives.all() or stopped.births is not None:
        raise ValueError("Unexpected demographic change in a funded world")
    torch.testing.assert_close(changed.fields, original.fields, atol=0, rtol=0)
    for key in ("food", "spent", "contacts", "cost", "offered"):
        torch.testing.assert_close(
            stopped.events[key], m["events"][key], atol=0, rtol=0
        )
    for key in ("position", "velocity", "intake", "fatigue"):
        torch.testing.assert_close(
            stopped.body[key], baseline.body[key], atol=0, rtol=0
        )
    volume = Ecology().flux
    expected = volume * (Ecology().efficiency * user.float() - payer.float())
    delta = baseline.body["energy"] - stopped.body["energy"]
    torch.testing.assert_close(delta, expected, atol=0.00013, rtol=0)
    torch.testing.assert_close(
        delta[~(payer | user)], torch.zeros_like(delta[~(payer | user)]), atol=0, rtol=0
    )
    return replace(pair.after, groups={GROUP: replace(baseline, body=stopped.body)})


class Reading(Controller):
    """Read one specified reserve, then store the true reserve for future steps."""

    def __init__(self, brain):
        super().__init__()
        self.brain = brain
        self.once = None

    def forward(self, obs, memory, genes, rng):
        if self.once is None:
            return self.brain(obs, memory, genes, rng)
        actual = obs["energy"]
        seen = actual.clone()
        seen[:, 0] = self.once
        decision = self.brain({**obs, "energy": seen}, memory, genes, rng)
        return replace(decision, memory={**decision.memory, "previous": actual})


def first_feedback(sim, initial, report):
    """Intervene on one reserve reading, with true baselines thereafter."""
    group = sim.groups[GROUP]
    agent = Reading(group.controller)
    agent.once = report.groups[GROUP].body["energy"][:, 0]
    group.controller = agent
    try:
        return sim(initial)
    finally:
        group.controller = agent.brain


def continue_learning(cfg, sim, initial, report):
    timings = cfg.times()
    snapshots = []
    data = []
    first = first_feedback(sim, initial, report)
    state = first.state
    memory = state.groups[GROUP].memory
    torch.testing.assert_close(
        memory["previous"], initial.groups[GROUP].body["energy"], rtol=0, atol=0
    )
    first_update = {k: v[:, 0].clone() for k, v in memory.items() if k != "previous"}
    for t in range(1, timings[-1] + 1):
        step = first if t == 1 else sim(state)
        state = step.state
        data.append(measure(step.records[GROUP], Ecology().efficiency)[:, 0])
        if t in timings:
            actor = state.groups[GROUP].memory["actor"][:, :1]
            snapshots.append(probe("intact", actor)[:, 0])
    observed = (
        torch.stack(data).unflatten(0, (8, cfg.window)).mean(1, dtype=torch.float64)
    )
    if not state.groups[GROUP].alive.all():
        raise ValueError("Unexpected death after first contact")
    return first_update, {
        "probe": torch.stack(snapshots, 1).tolist(),
        "history": observed.transpose(0, 1).tolist(),
    }


@torch.inference_mode()
def collect(cfg, index, device):
    sim = build(slots=cfg.slots).to(device)
    pairs = discover(sim, cfg, index)
    if not len(pairs.ticks):
        return {
            "worlds": [],
            "ticks": [],
            "took": [],
            "partner": [],
            "delta": [],
            "choices": [],
            "branches": {},
        }
    success = pairs.after
    stopped = block(sim, pairs)
    branches = {}
    updates = {}
    for name, (physical, report) in BRANCHES.items():
        updates[name], branches[name] = continue_learning(
            cfg, sim, success if physical else stopped, success if report else stopped
        )
    for i, j in (("natural", "reported"), ("hidden", "blocked")):
        torch.testing.assert_close(updates[i], updates[j], atol=0, rtol=0)
    start = pairs.before.groups[GROUP].body["energy"][:, 0]
    changes = torch.stack(
        [
            state.groups[GROUP].body["energy"][:, 0] - start
            for state in (success, stopped)
        ],
        -1,
    )
    return {
        "worlds": pairs.worlds.tolist(),
        "ticks": pairs.ticks.tolist(),
        "took": pairs.measurements["took"].tolist(),
        "partner": pairs.measurements["partner"].long().argmax(-1).tolist(),
        "delta": changes.tolist(),
        "choices": pairs.measurements["actions"]["pump"].tolist(),
        "branches": branches,
    }


def verify(cfg, data):
    worlds = data["worlds"]
    n = len(worlds)
    if not n:
        if any(data.values()):
            raise ValueError("Unexpected observations for an empty cohort")
        return None
    if (
        sorted(set(worlds)) != worlds
        or worlds[0] < 0
        or worlds[-1] >= cfg.worlds
        or any(type(i) is not int for i in worlds)
    ):
        raise ValueError("Duplicate or invalid event worlds")
    ticks = torch.tensor(data["ticks"])
    took = torch.tensor(data["took"])
    who = torch.tensor(data["partner"])
    if (
        ticks.shape != (n,)
        or ticks.dtype != torch.long
        or (ticks < 0).any()
        or (ticks >= cfg.search).any()
        or took.shape != (n,)
        or took.dtype != torch.bool
        or who.shape != (n,)
        or who.dtype != torch.long
        or who.min() < 1
        or who.max() >= cfg.slots
    ):
        raise ValueError("Invalid event time, direction or counterpart")
    pump = array(data["choices"], (n, cfg.slots))
    if (
        not (pump.eq(pump.round()) & pump.abs().le(1)).all()
        or not (
            pump[:, 0].eq(took) & pump.gather(1, who[:, None]).squeeze(-1).eq(~took)
        ).all()
    ):
        raise ValueError("Event classification disagrees with the physical commands")
    env = Ecology()
    delta = array(data["delta"], (n, 2))
    expected = (
        torch.where(took, delta.new_tensor(env.efficiency), delta.new_tensor(-1.0))
        * env.flux
    )
    close(delta[:, 0] - delta[:, 1], expected, eps=0.00013)
    branches = data["branches"]
    if set(branches) != set(BRANCHES):
        raise ValueError("Missing physical or reported condition")
    report = {"took": took, "ticks": ticks}
    for name, measurement in branches.items():
        values = array(measurement["probe"], (n, len(cfg.times()), len(DISTANCES), 3))
        a, b, d = values.unbind(-1)
        if (
            (a < 0).any()
            or (b < 0).any()
            or (a + b > 1.000001).any()
            or d.abs().max() > 1.000001
        ):
            raise ValueError("Out-of-range probe")
        ledger(measurement["history"], (n, 8), env, world=False)
        report[name + "_scene"] = values
        report[name + "_life"] = array(measurement["history"], (n, 8, len(QUANTITIES)))
    for a, b in (("natural", "reported"), ("hidden", "blocked")):
        close(report[a + "_scene"][:, 0], report[b + "_scene"][:, 0], eps=0)
    return report


def trials(root, device, *, cfg=Study(), resume=False, audit=False):
    start = monotonic()
    records = []
    for i in range(cfg.batches):
        seeds = cfg.seeds(i)
        path = root / f"events-{seeds[0]}.json.gz"
        meta = {
            "study": asdict(cfg),
            "seeds": list(seeds),
            "measures": list(QUANTITIES),
            "times": list(cfg.times()),
            "distances": list(DISTANCES),
            "rates": asdict(DEFAULT_RATES),
            "habitat": asdict(Ecology()),
        }
        cached = audit or (resume and path.exists())
        packet = (
            load(path)
            if cached
            else {
                "settings": meta,
                "device": str(device),
                "torch": str(torch.__version__),
                "pairs": collect(cfg, i, device),
            }
        )
        if packet["settings"] != meta:
            raise ValueError("Incompatible source world settings")
        report = verify(cfg, packet["pairs"])
        if not cached:
            save(path, packet)
        if report is not None:
            records.append(report)
        print(
            "Batch",
            i + 1,
            "of",
            cfg.batches,
            "qualified",
            len(packet["pairs"]["worlds"]),
            "took",
            sum(packet["pairs"]["took"]),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if not records:
        raise ValueError("No qualifying events")
    return {k: torch.cat([r[k] for r in records], 0) for k in records[0]}


COMPARISONS = {
    "total": ("natural", "blocked"),
    "reading_flow": ("natural", "hidden"),
    "reading_blocked": ("reported", "blocked"),
    "physical_reported": ("natural", "reported"),
    "physical_absent": ("hidden", "blocked"),
}


def summarize(records, cfg):
    result = {
        "enrolled": cfg.worlds * cfg.batches,
        "excluded": cfg.worlds * cfg.batches - len(records["took"]),
        "times": list(cfg.times()),
        "window": cfg.window,
        "groups": {},
    }
    for label in LABELS:
        use = records["took"] if label == "take" else ~records["took"]
        if not use.any():
            result["groups"][label] = {"units": 0}
            continue
        branches = {}
        metrics = {}
        for name in BRANCHES:
            scenes = records[name + "_scene"][use]
            life = records[name + "_life"][use]
            branches[name] = {
                "scene": scenes.mean(0).tolist(),
                "life": {
                    k: v.mean(0).tolist()
                    for k, v in zip(QUANTITIES, life.unbind(-1), strict=True)
                },
            }
            metrics[name] = {
                "take": scenes[:, :, 0, 0],
                "reach": scenes[:, :, 1, 0],
                "give": scenes[:, :, 0, 1],
                "approach": scenes[:, :, 1, 2],
                **{
                    "life_" + k: life[..., QUANTITIES.index(k)]
                    for k in ("take", "take_hit", "contact", "net")
                },
            }
        contrasts = {}
        for key, (a, b) in COMPARISONS.items():
            for k, x in metrics[a].items():
                y = x - metrics[b][k]
                contrasts[f"{key}-{k}"] = y
                if key == "total":
                    contrasts[f"absolute-{k}"] = y.abs()
        estimates = paired_curves(contrasts, seed=BOOT)
        result["groups"][label] = {
            **estimates,
            "mean_tick": float(records["ticks"][use].double().mean()),
            "branches": branches,
        }
    return result


def study(root, device, *, cfg=Study(), resume=False, audit=False):
    records = trials(root, device, cfg=cfg, resume=resume, audit=audit)
    summary = summarize(records, cfg)
    path = root / "summary.json"
    if audit:
        if load(path) != summary:
            raise ValueError("First-event estimates differ from the paired records")
    else:
        save(path, summary)
    print("Excluded", summary["excluded"], "of", summary["enrolled"])
    for label, r in summary["groups"].items():
        if r["units"]:
            print(
                label,
                r["units"],
                "effect on withdrawal probability",
                *[round(x, 5) for x in r["estimates"]["total-take"]["mean"]],
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/first-exchange"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.out, args.device, resume=args.resume, audit=args.audit)

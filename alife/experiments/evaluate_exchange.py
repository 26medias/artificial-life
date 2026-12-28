"""Audit learning, distance responses and the causal value of pump timing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import Controller, State
from alife.experiments.archive import load, save
from alife.experiments.exchange_learning import (
    CASES,
    DEFAULT_RATES,
    DISTANCES,
    GROUP,
    Ecology,
    JointLearner,
    build,
    implant,
    probe,
)

BOOT = 123257
BRANCHES = ("intact", "identity", "shift", "closed", "all_closed")
QUANTITIES = (
    "food",
    "spent",
    "extracted",
    "offered",
    "injury",
    "earned",
    "contacts",
    "contact",
    "moving",
    "take",
    "give",
    "take_hit",
    "give_hit",
    "net",
    "waste",
)


@dataclass(frozen=True)
class Trial:
    worlds: int = 256
    slots: int = 6
    window: int = 128
    fresh: int = 256
    seed: int = 123211
    test_seed: int = 123239
    habitat: Ecology = Ecology()

    @property
    def steps(self):
        return 8 * self.window

    def __post_init__(self):
        e = self.habitat
        length = max(self.steps, self.fresh)
        if (
            self.worlds < 1
            or self.slots < 2
            or self.window < 1
            or self.fresh < 4
            or self.fresh % 4
        ):
            raise ValueError("Use multiple bodies and a whole number of delay windows")
        if self.seed == self.test_seed or length >= e.lifetime:
            raise ValueError("Use new test worlds and bodies that cannot age out")
        if (self.slots * e.flux + e.basal + e.work + e.cost) * length >= e.initial or (
            self.slots * e.flux * e.efficiency + e.aperture
        ) * length >= e.limit - e.initial:
            raise ValueError("Transfers could exhaust or fill the reserve")


class Replay(Controller):
    """Replace a pump command externally, after a real frozen decision."""

    def __init__(self, brain):
        super().__init__()
        self.brain = brain
        self.forced = None

    def initial(self, layout, genes):
        return self.brain.initial(layout, genes)

    def forward(self, obs, memory, genes, rng):
        choice = self.brain(obs, memory, genes, rng)
        if self.forced is None:
            return choice
        return replace(choice, actions={**choice.actions, "pump": self.forced})


def measure(record, efficiency):
    e = record.events
    take = record.actions["pump"] > 0
    give = record.actions["pump"] < 0
    hit = e["contacts"] > 0
    moving = record.actions["motor"] != 0
    net = e["food"] + e["earned"] - e["spent"] - e["paid"]
    return torch.stack(
        [e[k] for k in QUANTITIES[:7]]
        + [
            hit,
            moving,
            take,
            give,
            take & hit,
            give & hit,
            net,
            (1 - efficiency) * e["received"],
        ],
        -1,
    )


@dataclass
class History:
    data: torch.Tensor
    pump: torch.Tensor
    motor: torch.Tensor
    position: torch.Tensor
    state: State
    drift: float

    def population(self):
        return self.data.double().mean((0, 2))

    def focal(self):
        return self.data[:, :, 0].double().mean(0)


def rollout(sim, initial, steps, cfg, *, tape=None):
    state = initial
    store = []
    group = sim.groups[GROUP]
    if tape is not None and tape.shape != (steps, cfg.worlds, cfg.slots):
        raise ValueError("Need a command at every body and time")
    for t in range(steps):
        if tape is not None:
            group.controller.forced = tape[t]
        step = sim(state)
        record = step.records[GROUP]
        state = step.state
        store.append(
            (
                measure(record, cfg.habitat.efficiency),
                record.actions["pump"],
                record.actions["motor"],
                state.groups[GROUP].body["position"],
            )
        )
    data, pump, motor, positions = (
        torch.stack(part) for part in zip(*store, strict=True)
    )
    end = state.groups[GROUP]
    energy = end.body["energy"]
    if (
        not end.alive.all()
        or energy.max() >= cfg.habitat.limit
        or not torch.isfinite(data).all()
    ):
        raise ValueError(
            "A measured life ended, filled its reserve or became nonfinite"
        )
    expected = energy.double() - initial.groups[GROUP].body["energy"].double()
    net = data[..., QUANTITIES.index("net")].double().sum(0)
    drift = float((expected - net).abs().max())
    if drift / steps > torch.finfo(energy.dtype).eps * cfg.habitat.limit * 3:
        raise ValueError("Reserve changed without a matching event")
    return History(data, pump, motor, positions, state, drift / steps)


def interventions(pump):
    delay = pump.clone()
    delay[:, :, 0] = delay[:, :, 0].roll(len(pump) // 4, 0)
    disabled = pump.clone()
    disabled[:, :, 0] = 0
    return {
        "identity": pump,
        "shift": delay,
        "closed": disabled,
        "all_closed": torch.zeros_like(pump),
    }


def check_replay(original, test, tape, *, identity):
    def same(a, b):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    same(test.pump, tape)
    same(test.motor, original.motor)
    same(test.position, original.position)
    same(test.state.fields, original.state.fields)
    for k in ("contacts", "food"):
        i = QUANTITIES.index(k)
        same(test.data[..., i], original.data[..., i])
    if identity:
        same(test.data, original.data)
        same(test.state.tensors(), original.state.tensors())


def fresh(cfg, case, actor):
    # Restore the membrane after sealed experience. Preserve every sensory block.
    tested = "intact" if case == "sealed" else case
    sim = build(tested, slots=cfg.slots, cfg=cfg.habitat, learn=False).to(actor.device)
    group = sim.groups[GROUP]
    group.controller = Replay(group.controller)
    start = implant(sim.start(cfg.worlds, seed=cfg.test_seed), actor)

    def record(h):
        return {
            "world": h.population().tolist(),
            "focal": h.focal().tolist(),
            "drift": h.drift,
        }

    live = rollout(sim, start, cfg.fresh, cfg)
    results = {"intact": record(live)}
    for branch, tape in interventions(live.pump).items():
        test = rollout(sim, start, cfg.fresh, cfg, tape=tape)
        check_replay(live, test, tape, identity=branch == "identity")
        results[branch] = record(test)
    return results


@torch.inference_mode()
def collect(cfg, case, device):
    sim = build(case, cfg=cfg.habitat, slots=cfg.slots).to(device)
    state = sim.start(cfg.worlds, seed=cfg.seed)
    lives = rollout(sim, state, cfg.steps, cfg)
    # Incorporate the last measured outcome, without counting a new movement.
    weights = sim(lives.state).state.groups[GROUP].memory
    actor = weights["actor"]
    window = lives.data.unflatten(0, (8, cfg.window)).double().mean((1, 3))
    return {
        "training": window.tolist(),
        "drift": lives.drift,
        "weights": {k: weights[k].tolist() for k in ("actor", "critic")},
        "scenes": probe(case, actor, cfg.habitat).tolist(),
        "test": fresh(cfg, case, actor),
    }


def array(data, shape):
    x = torch.tensor(data, dtype=torch.float64)
    if x.shape != shape or not x.isfinite().all():
        raise ValueError("Invalid or incomplete observations")
    return x


def close(a, b, *, eps=3e-8):
    if not torch.allclose(a, b, rtol=0, atol=eps):
        raise ValueError("Inconsistent energy, replay or choice measurements")


def ledger(raw, shape, env, *, world, sealed=False):
    x = array(raw, (*shape, len(QUANTITIES)))
    values = dict(zip(QUANTITIES, x.unbind(-1), strict=True))
    r = values
    for k in QUANTITIES:
        if k != "net" and (r[k] < 0).any():
            raise ValueError("Negative expenditure, flow or frequency")
    cost = r["take"] + r["give"]
    if (cost > 1 + 1e-8).any() or (r["moving"] > 1).any() or (r["contact"] > 1).any():
        raise ValueError("Impossible choice or contact rate")
    if (
        (r["take_hit"] > r["take"])
        | (r["give_hit"] > r["give"])
        | (r["contact"] > r["contacts"])
        | (r["take_hit"] + r["give_hit"] > r["contact"] + 1e-9)
    ).any():
        raise ValueError("An interaction occurred without a physical opportunity")
    flux = 0.0 if sealed else env.flux
    close(r["spent"], env.basal + env.work * r["moving"] + env.cost * cost)
    close(r["extracted"], flux * r["take_hit"])
    close(r["offered"], flux * r["give_hit"])
    close(r["net"], r["food"] + r["earned"] - r["spent"] - r["injury"] - r["offered"])
    close(r["earned"], env.efficiency * (r["waste"] + r["earned"]))
    if world:
        close(r["injury"], r["extracted"])
        close(r["earned"] + r["waste"], r["extracted"] + r["offered"])
        close(r["net"], r["food"] - r["spent"] - r["waste"])
    return values


def means(fields):
    return {k: float(v.mean()) for k, v in fields.items()}


def verify(cfg, case, raw):
    env = cfg.habitat

    def drift(v):
        if not 0 <= v <= torch.finfo(torch.float32).eps * env.limit * 3:
            raise ValueError("Excessive numerical drift")
        return v

    training = ledger(
        raw["training"], (8, cfg.worlds), env, world=True, sealed=case == "sealed"
    )
    size = (cfg.worlds, cfg.slots)
    brain = JointLearner(case)
    for k, n in (("actor", brain.policy.width), ("critic", brain.policy.values)):
        weights = array(raw["weights"][k], (*size, n))
        if weights.norm(dim=-1).max() > DEFAULT_RATES.max_norm + 1e-5 or (
            case == "uniform" and weights.any()
        ):
            raise ValueError("Unlearned or impossible private weights")
    scenes = array(raw["scenes"], (*size, len(DISTANCES), 3))
    saved = torch.tensor(raw["weights"]["actor"], dtype=torch.float32)
    close(scenes, probe(case, saved, env).double(), eps=3e-6)
    take, give, drive = scenes.unbind(-1)
    if (
        take.min() < 0
        or give.min() < 0
        or (take + give).max() > 1.000001
        or drive.abs().max() > 1.000001
    ):
        raise ValueError("Invalid staged action")
    if case == "uniform":
        close(take, torch.full_like(take, 1 / 3))
        close(give, torch.full_like(give, 1 / 3))
        close(drive, torch.zeros_like(drive))
    if case == "no_image":
        close(scenes, scenes[:, :, :1].expand_as(scenes), eps=2e-6)

    test = raw["test"]
    if set(test) != set(BRANCHES) or test["intact"] != test["identity"]:
        raise ValueError("Missing intervention or incomplete identity replay")
    outcomes = {}
    for k in BRANCHES:
        outcomes[k] = {
            who: ledger(test[k][who], (cfg.worlds,), env, world=who == "world")
            for who in ("focal", "world")
        }
        drift(test[k]["drift"])
        for who in ("focal", "world"):
            for key in ("food", "moving", "contact", "contacts"):
                close(outcomes[k][who][key], outcomes["intact"][who][key], eps=0)
    live = outcomes["intact"]
    for who in ("focal", "world"):
        for key in ("take", "give", "spent"):
            close(live[who][key], outcomes["shift"][who][key])
    for key in ("give", "take"):
        if (
            outcomes["closed"]["focal"][key].any()
            or outcomes["all_closed"]["world"][key].any()
        ):
            raise ValueError("An inactive pump ran")

    def net(branch, who="focal"):
        return outcomes[branch][who]["net"]

    targets = {
        "selectivity": (take[..., 0] - take[..., -1]).mean(1),
        "offer_selectivity": (give[..., 0] - give[..., -1]).mean(1),
        "reachable_motion": drive[..., 1].mean(1),
        "timing": net("intact") - net("shift"),
        "personal": net("intact") - net("closed"),
        "cost": net("all_closed", "world") - net("intact", "world"),
        "group_timing": net("intact", "world") - net("shift", "world"),
        "food_change": training["food"][-1] - training["food"][0],
        "net_change": training["net"][-1] - training["net"][0],
    }
    for who, key in (("world", "cost"), ("focal", "personal")):
        y = live[who]
        effort = env.cost * (y["take"] + y["give"])
        estimate = (
            y["waste"] + effort
            if who == "world"
            else env.efficiency * y["extracted"] - y["offered"] - effort
        )
        close(targets[key], estimate)
    profile = {
        "training": {k: v.mean(1).tolist() for k, v in training.items()},
        "max_drift": max(drift(raw["drift"]), *(test[k]["drift"] for k in BRANCHES)),
        "scene": {
            name: x.mean((0, 1)).tolist()
            for name, x in zip(
                ("take", "give", "approach"), (take, give, drive), strict=True
            )
        },
        "fresh": {
            k: {who: means(r) for who, r in data.items()}
            for k, data in outcomes.items()
        },
    }
    return profile, targets


def summarize(records):
    profiles = {}
    contrasts = {}
    values = {}
    for case, (profile, row) in records.items():
        profiles[case] = profile
        values[case] = row
        contrasts.update({case + "-" + key: score for key, score in row.items()})
    for case in records:
        if case != "intact":
            for key in (
                "selectivity",
                "timing",
                "personal",
                "cost",
                "reachable_motion",
            ):
                contrasts[f"vs-{case}-{key}"] = (
                    values["intact"][key] - values[case][key]
                )
    return {
        "profiles": profiles,
        "effects": {k: paired_estimate(v, seed=BOOT) for k, v in contrasts.items()},
    }


def study(out, device, *, cfg=Trial(), resume=False, audit=False):
    start = monotonic()
    results = {}
    for case in CASES:
        path = out / f"{case}.json.gz"
        settings = {
            "condition": case,
            "config": asdict(cfg),
            "quantities": list(QUANTITIES),
            "distances": list(DISTANCES),
            "rates": asdict(DEFAULT_RATES),
        }
        cached = audit or (resume and path.exists())
        packet = (
            load(path)
            if cached
            else {
                "settings": settings,
                "device": str(device),
                "torch": str(torch.__version__),
                "values": collect(cfg, case, device),
            }
        )
        if packet["settings"] != settings:
            raise ValueError("Different sensory condition, learner or environment")
        profile, row = verify(cfg, case, packet["values"])
        if not cached:
            save(path, packet)
        results[case] = (profile, row)
        print(
            case,
            *(
                round(float(row[k].mean()), 6)
                for k in ("selectivity", "timing", "personal", "cost")
            ),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    summary = summarize(results)
    path = out / "summary.json"
    if audit:
        if summary != load(path):
            raise ValueError("Summary differs from the published transfers")
    else:
        save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/exchange"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.out, args.device, resume=args.resume, audit=args.audit)

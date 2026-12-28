"""Test replication, matching of private skills and stability with new neighbors."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.evaluate_exchange import (
    QUANTITIES,
    Trial,
    array,
    close,
    ledger,
    rollout,
)
from alife.experiments.exchange_learning import (
    DEFAULT_RATES,
    DISTANCES,
    GROUP,
    JointLearner,
    build,
    probe,
)

SOURCES = (125017, 125029, 125039)
CONTEXTS = (125053, 125063)
BOOT = 125083
READOUTS = ("actor", "critic")
MODES = ("carry", "erase")


@dataclass(frozen=True)
class Study:
    worlds: int = 256
    slots: int = 6
    window: int = 128
    sources: tuple[int, ...] = SOURCES
    contexts: tuple[int, ...] = CONTEXTS

    def __post_init__(self):
        if (
            len(self.sources) != 3
            or len(self.contexts) != 2
            or len(set(self.sources + self.contexts)) != 5
        ):
            raise ValueError(
                "Need one source, two partner populations and two fresh contexts"
            )
        self.trial()

    def trial(self):
        return Trial(
            worlds=self.worlds,
            slots=self.slots,
            window=self.window,
            fresh=4 * self.window,
            seed=self.sources[0],
            test_seed=self.contexts[0],
        )

    def settings(self):
        return {
            "worlds": self.worlds,
            "slots": self.slots,
            "window": self.window,
            "training": 8 * self.window,
            "frozen": 2 * self.window,
            "continued": 4 * self.window,
            "habitat": asdict(self.trial().habitat),
            "sources": list(self.sources),
            "contexts": list(self.contexts),
            "quantities": list(QUANTITIES),
            "distances": list(DISTANCES),
            "rates": asdict(DEFAULT_RATES),
        }


@torch.inference_mode()
def acquire(cfg, seed, device):
    test = cfg.trial()
    sim = build(slots=test.slots, cfg=test.habitat).to(device)
    start = sim.start(test.worlds, seed=seed)
    h = rollout(sim, start, test.steps, test)
    memory = sim(h.state).state.groups[GROUP].memory
    return {
        "weights": {k: memory[k].tolist() for k in READOUTS},
        "scenes": probe("intact", memory["actor"]).tolist(),
        "world": h.population().tolist(),
        "drift": h.drift,
    }


def check_training(cfg, raw):
    layout = (cfg.worlds, cfg.slots)
    sizes = JointLearner().policy
    weights = {}
    for k, width in zip(READOUTS, (sizes.width, sizes.values), strict=True):
        x = array(raw["weights"][k], (*layout, width)).float()
        if x.norm(dim=-1).max() > DEFAULT_RATES.max_norm + 1e-5:
            raise ValueError("Invalid private coefficients")
        weights[k] = x
    staged = array(raw["scenes"], (*layout, len(DISTANCES), 3))
    close(staged, probe("intact", weights["actor"]).double(), eps=3e-6)
    ledger(raw["world"], (cfg.worlds,), cfg.trial().habitat, world=True)
    if not 0 <= raw["drift"] < 0.0004:
        raise ValueError("Unexpected accounting drift during learning")
    return weights, staged


def learners(root, cfg, device, *, resume=False, audit=False):
    cohorts = []
    for seed in cfg.sources:
        path = root / f"source-{seed}.json.gz"
        spec = {"study": cfg.settings(), "seed": seed}
        cached = audit or (resume and path.exists())
        packet = (
            load(path)
            if cached
            else {
                "settings": spec,
                "device": str(device),
                "torch": str(torch.__version__),
                "results": acquire(cfg, seed, device),
            }
        )
        if packet["settings"] != spec:
            raise ValueError("Incompatible training settings")
        cohorts.append(check_training(cfg, packet["results"]))
        if not cached:
            save(path, packet)
        print("Verified training cohort", seed, flush=True)
    return cohorts


def populate(cfg, state, source, partners, *, erase=False, pump=None):
    """Reset the physical context. Slot zero is always the focal individual.

    Row (world * slots + i) receives donor i from that source world.
    All rows for that source world receive the same five strangers.
    A pump transplant changes only the final pump block of the focal actor.
    """
    if erase and pump is not None:
        raise ValueError("Cannot assign a pump after erasure")
    if pump is not None and not 0 <= pump < cfg.slots:
        raise ValueError("Outside this donor group")
    pop = state.groups[GROUP]
    if pop.uid.shape != (cfg.worlds * cfg.slots, cfg.slots) or state.tick != 0:
        raise ValueError("Make one new population for each donor")
    memory = dict(pop.memory)
    for key in READOUTS:
        donors = source[key].to(state.device)
        strangers = partners[key].to(state.device)
        if donors.shape != strangers.shape or donors.shape[:2] != (
            cfg.worlds,
            cfg.slots,
        ):
            raise ValueError("Need a complete set of focal and partner readouts")
        if erase:
            donors = torch.zeros_like(donors)
        elif pump is not None and key == "actor":
            donors = donors.clone()
            block = JointLearner().policy.parts(donors)["pump"]
            block[:] = block[:, pump : pump + 1].clone()
        focal = donors.flatten(0, 1).unsqueeze(1)
        rest = strangers[:, 1:].repeat_interleave(cfg.slots, dim=0)
        memory[key] = torch.cat((focal, rest), 1)
    return replace(state, groups={GROUP: replace(pop, memory=memory)})


def same_opportunities(a, b):
    def exact(x, y):
        torch.testing.assert_close(x, y, atol=0, rtol=0)

    exact(a.motor, b.motor)
    exact(a.position, b.position)
    exact(a.pump[:, :, 1:], b.pump[:, :, 1:])
    exact(a.state.fields, b.state.fields)
    for k in ("contacts", "food"):
        i = QUANTITIES.index(k)
        exact(a.data[..., i], b.data[..., i])
    i = QUANTITIES.index("injury")
    exact(a.data[:, :, 0, i], b.data[:, :, 0, i])


@torch.inference_mode()
def factorial(cfg, seed, source, partners, device):
    trial = cfg.trial()
    sim = build(slots=cfg.slots, cfg=trial.habitat, learn=False).to(device)
    start = sim.start(cfg.worlds * cfg.slots, seed=seed)

    def run(j):
        state = populate(cfg, start, source, partners, pump=j)
        return rollout(sim, state, 2 * cfg.window, trial)

    identity = run(None)
    drift = identity.drift
    focal, world = [], []
    for j in range(cfg.slots):
        candidate = run(j)
        same_opportunities(identity, candidate)
        # On the diagonal all weights, including those of the focal, are original.
        rows = slice(j, None, cfg.slots)
        for key in ("pump", "data"):
            torch.testing.assert_close(
                getattr(identity, key)[:, rows],
                getattr(candidate, key)[:, rows],
                rtol=0,
                atol=0,
            )
        drift = max(drift, candidate.drift)
        focal.append(candidate.focal().unflatten(0, (cfg.worlds, cfg.slots)))
        world.append(candidate.population().unflatten(0, (cfg.worlds, cfg.slots)))
        del candidate
    return {
        "focal": torch.stack(focal, 2).tolist(),
        "world": torch.stack(world, 2).tolist(),
        "drift": drift,
    }


@torch.inference_mode()
def continued(cfg, seed, source, partners, device, mode):
    if mode not in MODES:
        raise ValueError("Unknown transfer")
    trial = cfg.trial()
    sim = build(slots=cfg.slots, cfg=trial.habitat).to(device)
    start = sim.start(cfg.worlds * cfg.slots, seed=seed)
    state = populate(cfg, start, source, partners, erase=mode == "erase")
    history = rollout(sim, state, 4 * cfg.window, trial)
    blocks = history.data.unflatten(0, (4, cfg.window))

    def measurements(x):
        return x.unflatten(1, (cfg.worlds, cfg.slots)).tolist()

    return {
        "focal": measurements(blocks[:, :, :, 0].mean(1, dtype=torch.float64)),
        "world": measurements(blocks.mean((1, 3), dtype=torch.float64)),
        "drift": history.drift,
    }


def check_context(cfg, mode, data):
    matrix = mode == "factorial"
    if not matrix and mode not in MODES:
        raise ValueError("Unknown context treatment")
    shape = (cfg.worlds, cfg.slots, cfg.slots) if matrix else (4, cfg.worlds, cfg.slots)
    result = {
        key: ledger(data[key], shape, cfg.trial().habitat, world=key == "world")
        for key in ("focal", "world")
    }
    if not 0 <= data["drift"] < 0.0004:
        raise ValueError("Invalid reserve history")
    if matrix:
        for who in result:
            for name in ("moving", "food", "contact", "contacts"):
                x = result[who][name]
                close(x, x[..., :1].expand_as(x), eps=0)
        injury = result["focal"]["injury"]
        close(injury, injury[..., :1].expand_as(injury), eps=0)
        env = cfg.trial().habitat
        # Holding partners and paths fixed isolates the focal pump's net effect.
        x = result["focal"]
        effort = env.cost * (x["take"] + x["give"])
        private = x["net"] - env.efficiency * x["extracted"] + x["offered"] + effort
        group = (
            result["world"]["net"]
            + (effort + (1 - env.efficiency) * (x["extracted"] + x["offered"]))
            / cfg.slots
        )
        for quantity in (private, group):
            close(quantity, quantity[..., :1].expand_as(quantity))
    return result


def measure_contexts(root, cfg, cohorts, device, *, resume=False, audit=False):
    source = cohorts[0][0]
    reports = []
    start = monotonic()
    for i, seed in enumerate(cfg.contexts):
        partners = cohorts[i + 1][0]
        records = {}
        for mode in ("factorial", *MODES):
            path = root / f"context-{seed}-{mode}.json.gz"
            spec = {
                "study": cfg.settings(),
                "seed": seed,
                "partners": cfg.sources[i + 1],
                "mode": mode,
            }
            cached = audit or (resume and path.exists())
            if cached:
                packet = load(path)
            else:
                args = cfg, seed, source, partners, device
                raw = (
                    factorial(*args) if mode == "factorial" else continued(*args, mode)
                )
                packet = {
                    "settings": spec,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "results": raw,
                }
            if packet["settings"] != spec:
                raise ValueError("Mismatched partners or test worlds")
            records[mode] = check_context(cfg, mode, packet["results"])
            if not cached:
                save(path, packet)
            print(
                "Verified",
                seed,
                mode,
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        reports.append(records)
    return reports


def agreement(x, y):
    """Give equal weight to independent source worlds before taking a ratio."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("Pair the same individuals and contexts")
    a = x - x.mean(-1, keepdim=True)
    b = y - y.mean(-1, keepdim=True)
    covariance = (a * b).mean(-1)
    scale = (a.square().mean() * b.square().mean()).sqrt()
    return covariance, float(covariance.mean() / scale) if scale > 0 else None


def matching(matrix):
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2] or matrix.shape[1] < 2:
        raise ValueError("All motor and pump pairings are required")
    diagonal = matrix.diagonal(dim1=1, dim2=2)
    matched = diagonal.mean(-1)
    count = matrix.shape[-1]
    # Compare within each motor first so an invariant outcome has exactly
    # zero benefit, even if the common value cannot be represented exactly.
    gap = (diagonal.unsqueeze(-1) - matrix).sum((1, 2)) / (count * (count - 1))
    crossed = matched - gap
    return matched, crossed


def replicate(scene):
    at_contact = scene[:, :, 0, 0]
    withdrawal = scene[:, :, 1, 0]
    approach = scene[:, :, 1, 2]
    within, corr = agreement(withdrawal, approach)
    _, pooled = agreement(withdrawal.reshape(1, -1), approach.reshape(1, -1))
    return {
        "quartiles": torch.quantile(
            at_contact, scene.new_tensor([0.25, 0.5, 0.75])
        ).tolist(),
        "pooled_r": pooled,
        "within_r": corr,
        "covariance": paired_estimate(within, seed=BOOT),
        "mean_scene": scene.mean((0, 1)).tolist(),
    }


def summarize(cohorts, contexts):
    if len(contexts) != 2 or len(cohorts) != 3:
        raise ValueError("Both independent contexts are required")
    replication = replicate(cohorts[0][1])
    paired = {}
    for who in ("focal", "world"):
        paired[who] = {}
        for key in QUANTITIES:
            a, b = (x["factorial"][who][key] for x in contexts)
            own, other = matching((a + b) / 2)
            paired[who][key] = {
                "own": float(own.mean()),
                "crossed": float(other.mean()),
                "effect": paired_estimate(own - other, seed=BOOT),
            }
    carry = {}
    for key in ("take", "give", "contact", "take_hit", "net", "food", "injury"):
        cross = []
        for index in range(4):
            rows = {}
            covariances = {}
            for mode in MODES:
                a, b = (x[mode]["focal"][key][index] for x in contexts)
                covariance, r = agreement(a, b)
                rows[mode] = {
                    "mean": float((a + b).mean() / 2),
                    "r": r,
                    "covariance": paired_estimate(covariance, seed=BOOT),
                }
                covariances[mode] = covariance
            rows["effect"] = paired_estimate(
                covariances["carry"] - covariances["erase"], seed=BOOT
            )
            cross.append(rows)
        carry[key] = cross
    return {"replication": replication, "pairings": paired, "continued": carry}


def study(root, device, *, cfg=Study(), resume=False, audit=False):
    groups = learners(root, cfg, device, resume=resume, audit=audit)
    tests = measure_contexts(root, cfg, groups, device, resume=resume, audit=audit)
    summary = summarize(groups, tests)
    path = root / "summary.json"
    if audit:
        if load(path) != summary:
            raise ValueError("Reported effects differ from the measured pairings")
    else:
        save(path, summary)
    print(
        "Within-world covariance, matching benefit and lasting covariance difference:"
    )
    for estimate in (
        summary["replication"]["covariance"],
        summary["pairings"]["focal"]["net"]["effect"],
        summary["continued"]["take"][-1]["effect"],
    ):
        print(
            round(estimate["mean"], 7), *[round(x, 7) for x in estimate["percentiles"]]
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/individuality"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.out, args.device, resume=args.resume, audit=args.audit)

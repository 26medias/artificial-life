"""Test whether sensing reserves changes risky meals and time alive."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.crossover import effects
from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream, select
from alife.experiments import hunger as h
from alife.experiments.archive import load, save
from alife.habitats.current import contact
from alife.learning.reserves import batch, rollout
from alife.neural.sites import categorical

ROOT = Path("results/hunger/policies")
OUT = Path("runs/evaluate-hunger")
SEEDS, MODES = h.SEEDS, h.MODES
BOOT = 187401
CURRENTS = {
    "ordinary": h.DEFAULT,
    "single": replace(h.DEFAULT, sites=1),
    "four": replace(h.DEFAULT, sites=4),
    "fresh": replace(h.DEFAULT, persist=0.0),
}
TESTS = (*CURRENTS, "fixed", "no_recall", "neither", "donor")
BASELINES = ("first", "random")
LEDGER = (
    "alive",
    "ate",
    "injuries",
    "starved",
    "died_injured",
    "energy",
    "health",
    "energy_loss",
    "health_loss",
)
READINGS = {"hungry": (2, 8), "frail": (8, 2), "both": (2, 2), "neither": (8, 8)}
VIEWS = ("harmless", "harmful")
SIGNATURES = ("familiar", "new")
PROBES = (*READINGS, "first_channel", "second_channel")
MEASURES = ("intake", "pool0", "pool1")


@dataclass(frozen=True)
class Design:
    batches: int = 8
    worlds: int = 512
    probe: int = 1024
    seed: int = 187201
    pairs: int = 187301

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in vars(self).values())
            or self.worlds < 2
            or self.probe % self.batches
        ):
            raise ValueError("Use independent donors and complete batches")


DEFAULT = Design()


def record(life, choices, live, stores, touch, meal):
    """Reconstruct the individual balances before reducing over a batch."""
    starts = life.reserves
    active = torch.cat((torch.ones_like(live[:1]), live[:-1]))
    before = torch.cat((starts[None], stores[:-1]))
    read = select(active, contact(life.flow.consequences, choices))
    ate, hurt = read.sum(-1), read[..., 1]
    cfg = meal.stores
    raw_energy = before[..., 0] + meal.food * ate - cfg.maintenance
    raw_health = before[..., 1] + cfg.repair - meal.damage * hurt
    energy = raw_energy.clamp(0, cfg.capacity)
    health = raw_health.clamp(0, cfg.strength)
    want = torch.stack((energy, health), -1)
    starved = active & (energy == 0)
    killed = active & (health == 0)
    if (
        not torch.equal(select(active, stores), select(active, want))
        or not torch.equal(read, touch)
        or not torch.equal(active & ~starved & ~killed, live)
        or (starved & killed).any()
        or select(~active, choices).any()
    ):
        raise ValueError("A contact, reserve or death violates the body dynamics")
    # The reserve sum covers the survivors only. Include every terminal
    # balance and any over/underflow in the residual, with the original sign.
    columns = torch.stack(
        (
            live,
            ate,
            hurt,
            starved,
            killed,
            select(live, energy),
            select(live, health),
            select(active, raw_energy - select(live, energy)),
            select(active, raw_health - select(live, health)),
        ),
        -1,
    )
    return {
        "start": starts.long().sum((0, 1)).tolist(),
        "counts": columns.long().sum((1, 2)).tolist(),
    }


def response(life, draws, brain, mode, case, meal, *, donor=None):
    internal = mode != "unfelt" and case not in ("fixed", "neither")
    x = rollout(
        brain,
        meal,
        life,
        draws,
        internal=internal,
        block_recall=case in ("no_recall", "neither"),
        readings=donor if internal and case == "donor" else None,
    )
    sampled = categorical(x["probability"], draws)
    if not torch.equal(select(x["active"], sampled), x["choice"]):
        raise ValueError("Motor choice does not match supplied draw")
    row = record(life, x["choice"], x["alive"], x["after"], x["feedback"], meal)
    active = x["active"]
    row["squared"] = (
        select(active, (x["levels"] - (1 - x["sensed"])).square())
        .double()
        .sum((0, 1, 2))
        .tolist()
    )
    return row, x["sensed"]


def reference(life, draws, policy, meal):
    if policy not in BASELINES:
        raise ValueError("Unknown reference policy")
    count = life.flow.surfaces.shape[-2]
    plan = (
        (draws * (count + 1)).long()
        if policy == "random"
        else torch.ones_like(draws, dtype=torch.long)
    )
    active = life.flow.layout.founders()
    stores = life.reserves
    results = []
    for t, x in enumerate(plan):
        choice = select(active, x)
        stores, active, feedback = meal.settle(
            stores, active, life.flow.consequences[t], choice
        )
        results.append((choice, active, stores, feedback))
    return record(
        life, *(torch.stack(items) for items in zip(*results, strict=True)), meal
    )


def audit(ledger, cfg, design, meal, *, baseline=False):
    if len(ledger) != design.batches:
        raise ValueError("Missing batches")
    starts = torch.tensor([row["start"] for row in ledger], dtype=torch.double)
    counts = torch.tensor([row["counts"] for row in ledger], dtype=torch.double)
    if (
        starts.shape != (design.batches, 2)
        or counts.shape != (design.batches, cfg.steps, len(LEDGER))
        or not starts.isfinite().all()
        or not counts.isfinite().all()
        or not torch.equal(starts, starts.round())
        or not torch.equal(counts, counts.round())
    ):
        raise ValueError("Use integer counts at every time")
    law = meal.stores
    n = design.worlds
    alive, taken, injured, hunger, wounds, energy, health, out_e, out_h = counts.unbind(
        -1
    )
    active = torch.cat((torch.full_like(alive[:, :1], n), alive[:, :-1]), 1)
    old_e = torch.cat((starts[:, :1], energy[:, :-1]), 1)
    old_h = torch.cat((starts[:, 1:], health[:, :-1]), 1)
    if (
        counts[..., :7].min() < 0
        or (old_e < active).any()
        or (old_h < active).any()
        or (old_e > active * law.capacity).any()
        or (old_h > active * law.strength).any()
        or (energy < alive).any()
        or (health < alive).any()
        or (energy > alive * law.capacity).any()
        or (health > alive * law.strength).any()
        or (taken > active).any()
        or (injured > taken).any()
        or (wounds > injured).any()
        or (hunger > active - taken).any()
        or not torch.equal(hunger + wounds + alive, active)
        or not torch.equal(
            energy + out_e, old_e + taken * meal.food - active * law.maintenance
        )
        or not torch.equal(
            health + out_h, old_h + active * law.repair - injured * meal.damage
        )
        or counts[active == 0].any()
    ):
        raise ValueError("Inconsistent reserves, injuries or survival")
    total = n * design.batches
    values = {
        "lifetime": alive.sum() / total,
        "survivors": alive[:, -1].sum() / total,
        "meals": taken.sum() / total,
        "injuries": injured.sum() / total,
        "starved": hunger.sum() / total,
        "died_injured": wounds.sum() / total,
        "survival": alive.sum(0) / total,
    }
    if not baseline:
        squared = torch.tensor([row["squared"] for row in ledger], dtype=torch.double)
        if (
            squared.shape != (design.batches, 2)
            or not squared.isfinite().all()
            or squared.min() < 0
            or (squared > active.sum(1, keepdim=True) + 1e-6).any()
        ):
            raise ValueError("Invalid concentration errors")
        values["deficit_error"] = squared.sum(0) / active.sum()
    return {k: v.reshape(-1) for k, v in values.items()}


def test_state(model, past, obs, draw, n, *, unfelt):
    """Read the same recorded memory at four body readings and exchange both channels."""
    checked, inputs = {}, {}
    for key, pair in READINGS.items():
        stores = draw.new_tensor(pair).expand(*draw.shape, 2)
        levels = h.MEAL.stores.sense(stores)
        inputs[key] = data = {
            **obs,
            "internal": torch.full_like(levels, 0.5) if unfelt else levels,
        }
        trial = model.step(data, past, draw=draw)
        checked[key] = trial.signals

    hi = checked["hungry"]["levels"]
    lo = checked["frail"]["levels"]
    for recipient, donor in (("frail", "hungry"), ("hungry", "frail")):
        with_both = model.step(
            inputs[recipient], past, draw=draw, levels=checked[donor]["levels"]
        )
        if not torch.equal(
            with_both.signals["probability"], checked[donor]["probability"]
        ):
            raise ValueError(
                "A private reading reached the action outside the two pools"
            )
    for i, key in enumerate(PROBES[-2:]):
        mixed = lo.clone()
        mixed[..., i] = hi[..., i]
        checked[key] = model.step(
            inputs["frail"], past, draw=draw, levels=mixed
        ).signals
    values = torch.stack(
        [
            torch.cat((checked[k]["probability"][..., 1:], checked[k]["levels"]), -1)
            for k in PROBES
        ]
    )
    if unfelt and not torch.equal(values, values[:1].expand_as(values)):
        raise ValueError("Unfelt policy saw current energy or health")
    return (
        values.double()
        .reshape(len(PROBES), n, -1, len(MEASURES))
        .mean(2)
        .cpu()
        .tolist()
    )


@torch.inference_mode()
def paired(model, mode, design, device):
    """A measured contact and two waits precede every test of a new reading."""
    rng = RandomStream(design.pairs, device, "pairs")
    cfg = h.DEFAULT
    layout = Layout(design.probe, 1, torch.device(device))
    shape = (*layout.shape, 1, cfg.channels)
    surface = 2 * rng.fork("marks").uniform(2, *shape) - 1
    noise = cfg.noise * rng.fork("noise").normal(4, *shape)
    draws = rng.fork("actions").uniform(*layout.shape)
    unfelt = mode == "unfelt"
    results = {}
    for sign, label in enumerate(VIEWS):
        memory = model.initial(layout, {})
        stores = layout.full(9, 2)
        feedback = layout.zeros(2)
        outcome = layout.zeros(1, 2)
        outcome[..., sign] = 1
        for t in range(3):
            choice = layout.full(int(t == 0), dtype=torch.long)
            observed = h.MEAL.stores.sense(stores)
            data = {
                "sites": surface[0] + noise[t],
                "feedback": feedback,
                "internal": torch.full_like(observed, 0.5) if unfelt else observed,
            }
            memory = model.step(data, memory, forced=choice).memory
            stores, alive, feedback = h.MEAL.settle(
                stores, layout.founders(), outcome, choice
            )
            if not alive.all():
                raise ValueError("Probe history was lethal")
        if not memory["occupied"].sum(-1).eq(1).all() or feedback.any():
            raise ValueError("Unexpected contact in the matching period")
        for j, name in enumerate(SIGNATURES):
            obs = {"sites": surface[j] + noise[3], "feedback": feedback}
            results[f"{label}.{name}"] = test_state(
                model, memory, obs, draws, design.batches, unfelt=unfelt
            )
    return results


def check_pairs(data, mode, design):
    if set(data) != {f"{a}.{b}" for a in VIEWS for b in SIGNATURES}:
        raise ValueError("Need fresh and familiar material after both contact types")
    cells = {}
    for k, row in data.items():
        x = torch.tensor(row, dtype=torch.double)
        if (
            x.shape != (len(PROBES), design.batches, len(MEASURES))
            or not x.isfinite().all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("Invalid acceptance or concentration")
        if mode == "unfelt" and not torch.equal(x, x[:1].expand_as(x)):
            raise ValueError("Unfelt policy changed across readings")
        a, b, low, high, mixed0, mixed1 = x.mean(1)
        if (
            not torch.equal(x[4, :, 1], x[0, :, 1])
            or not torch.equal(x[4, :, 2], x[1, :, 2])
            or not torch.equal(x[5, :, 2], x[0, :, 2])
            or not torch.equal(x[5, :, 1], x[1, :, 1])
        ):
            raise ValueError("Inconsistent donor levels")
        components = effects(a, mixed0, mixed1, b)
        changes = {
            "conflict": a - b,
            "hunger": ((a - high) + (low - b)) / 2,
            "injury": ((b - high) + (low - a)) / 2,
            "pool0": components.presentation,
            "pool1": components.replay,
        }
        if not torch.allclose(changes["pool0"] + changes["pool1"], changes["conflict"]):
            raise ValueError("Channel comparisons failed to add up")
        for key, val in {
            **dict(zip(PROBES, x.mean(1), strict=True)),
            **changes,
        }.items():
            cells[f"{k}.{key}"] = val
    for name in SIGNATURES:
        for treatment in READINGS:
            rest = f"{name}.{treatment}"
            cells[f"avoid.{rest}"] = (
                cells["harmless." + rest] - cells["harmful." + rest]
            )
    return cells


@torch.inference_mode()
def evaluate(model, mode, *, design=DEFAULT, device="cpu"):
    logs = {k: [] for k in TESTS}
    layout = Layout(design.worlds, 1, torch.device(device))
    for i in range(design.batches):
        for condition, cfg in CURRENTS.items():
            life, draws = batch(cfg, h.MEAL, layout, design.seed, i)
            main, report = response(life, draws, model, mode, condition, h.MEAL)
            logs[condition].append(main)
            if condition != "ordinary":
                continue
            donor = report.roll(-1, 1)
            for arm in TESTS[len(CURRENTS) :]:
                value, _ = response(life, draws, model, mode, arm, h.MEAL, donor=donor)
                logs[arm].append(value)
    return {"lives": logs, "pairs": paired(model, mode, design, device)}


@torch.inference_mode()
def controls(design=DEFAULT, device="cpu"):
    layout = Layout(design.worlds, 1, torch.device(device))
    results = {}
    for condition, cfg in CURRENTS.items():
        samples = {k: [] for k in BASELINES}
        for i in range(design.batches):
            life, draws = batch(cfg, h.MEAL, layout, design.seed, i)
            for k in BASELINES:
                samples[k].append(reference(life, draws, k, h.MEAL))
        results[condition] = samples
    return results


def inspect(data, mode, design=DEFAULT):
    logs = data["lives"]
    if set(logs) != set(TESTS) or mode not in MODES:
        raise ValueError("Incomplete current or unknown controller")
    if mode == "unfelt" and (
        logs["ordinary"] != logs["fixed"]
        or logs["fixed"] != logs["donor"]
        or logs["no_recall"] != logs["neither"]
    ):
        raise ValueError("Absent sense affected survival")
    reference = [b["start"] for b in logs["ordinary"]]
    cells = check_pairs(data["pairs"], mode, design)
    for arm, counts in logs.items():
        if [b["start"] for b in counts] != reference:
            raise ValueError("Changed starting reserves")
        result = audit(counts, CURRENTS.get(arm, h.DEFAULT), design, h.MEAL)
        cells.update({arm + "." + k: v for k, v in result.items()})
    for arm in ("fixed", "no_recall", "neither", "donor"):
        for key in ("lifetime", "survivors"):
            cells[f"ordinary-{arm}.{key}"] = (
                cells["ordinary." + key] - cells[f"{arm}.{key}"]
            )
    return cells


def inspect_reference(data, design=DEFAULT):
    if set(data) != set(CURRENTS) or any(
        set(v) != set(BASELINES) for v in data.values()
    ):
        raise ValueError("Missing reference actions")
    metrics = {}
    for name, cfg in CURRENTS.items():
        for rule in BASELINES:
            scores = audit(data[name][rule], cfg, design, h.MEAL, baseline=True)
            metrics.update(
                {f"{rule}.{name}.{k}": v.tolist() for k, v in scores.items()}
            )
    return metrics


def summarize(rows, baseline, *, repeats=32768):
    if set(rows) != {(s, m) for s in SEEDS for m in MODES}:
        raise ValueError("Need all four models from each start")
    cells = {}
    for key in rows[SEEDS[0], MODES[0]]:
        values = {
            mode: torch.stack([rows[s, mode][key] for s in SEEDS]) for mode in MODES
        }
        for b in MODES[1:]:
            values["latent-" + b] = values["latent"] - values[b]
        for label, value in values.items():
            cells[f"{label}.{key}"] = value
    estimates = {}
    # Each block uses the same matched random draws while bounding bootstrap memory.
    keys = list(cells)
    for i in range(0, len(keys), 48):
        block = {k: cells[k] for k in keys[i : i + 48]}
        summary = paired_curves(block, seed=BOOT, repeats=repeats)
        estimates.update(summary.pop("estimates"))
    return {
        "reference": baseline,
        "seeds": list(SEEDS),
        "probes": list(MEASURES),
        "fits": {k: x.tolist() for k, x in cells.items()},
        **summary,
        "estimates": estimates,
    }


def study(
    out=OUT,
    *,
    root=ROOT,
    design=DEFAULT,
    device="cpu",
    seeds=SEEDS,
    modes=MODES,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
    fit=h.FIT,
):
    if (
        not seeds
        or not modes
        or set(seeds) - set(SEEDS)
        or set(modes) - set(MODES)
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use distinct controllers and one archive operation")
    common = {
        "design": asdict(design),
        "meal": asdict(h.MEAL),
        "counts": list(LEDGER),
        "currents": {k: asdict(v) for k, v in CURRENTS.items()},
    }

    def archive(path, config, run, check):
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            saved = load(path)
            if config != saved["settings"]:
                raise ValueError("Changed test conditions or source weights")
            data = saved["results"]
        if not reuse or reproduce:
            simulated = run()
            if reproduce and simulated != data:
                raise ValueError("Different life history or response")
            data = simulated
        scores = check(data)
        if not reuse:
            save(
                path,
                {
                    "settings": config,
                    "results": data,
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
            )
        return scores

    reference = archive(
        out / "reference.json.gz",
        common,
        lambda: controls(design, device),
        lambda data: inspect_reference(data, design),
    )
    rows = {}
    for seed in seeds:
        for mode in modes:
            start = monotonic()
            name = f"{mode}-{seed}.json.gz"
            model = h.read(root, mode, seed, fit=fit)
            config = {
                **common,
                "fit": asdict(fit),
                "mode": mode,
                "seed": seed,
                "source": hashlib.sha256((root / name).read_bytes()).hexdigest(),
                "readings": {k: list(x) for k, x in READINGS.items()},
                "probes": list(PROBES),
                "measures": list(MEASURES),
            }

            def run(model=model, mode=mode):
                return evaluate(model.to(device), mode, design=design, device=device)

            scores = archive(
                out / name,
                config,
                run,
                lambda data, mode=mode: inspect(data, mode, design),
            )
            rows[seed, mode] = scores
            print(
                "verified",
                seed,
                mode,
                *[
                    k + "=" + str(round(float(scores[k][0]), 6))
                    for k in (
                        "ordinary.lifetime",
                        "ordinary.survivors",
                        "ordinary-fixed.lifetime",
                        "ordinary-no_recall.lifetime",
                        "harmful.familiar.conflict",
                    )
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if set(seeds) == set(SEEDS) and set(modes) == set(MODES):
        summary = summarize(rows, reference, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if summary != load(path):
                raise ValueError("Estimates changed")
        else:
            save(path, summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

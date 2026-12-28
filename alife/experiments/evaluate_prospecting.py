"""Replay newborn decisions before and after an invisible rise in yield."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import prospecting as p
from alife.experiments.archive import load, save
from alife.neural.repertoire import Hold, RepertoireGenome

OUT = Path("runs/evaluate-prospecting")
COHORTS = (*p.ARMS, "founders")
LAWS = ("poor", "midpoint", "rich", "rise", "fixed", "fall")
REPEATS = 16
BOOT = 180201
G = p.GROUP


def measure(before, step):
    record = step.records[G]
    alt = before.fields["alternative"]
    best = before.fields["concentration"].amax(-2)
    other = best.gather(-1, alt[..., None]).squeeze(-1)
    regular = best.gather(-1, 1 - alt[..., None]).squeeze(-1)
    probability = record.signals["probability"].gather(-1, alt[..., None]).squeeze(-1)
    return torch.stack(
        (
            record.events["received"],
            record.events["alternative"],
            probability,
            regular,
            other,
            record.events["rich"],
        ),
        -1,
    )


def rich_copy(at32):
    full = torch.full_like(at32.fields["opening"], p.TICKS)
    return replace(at32, fields={**at32.fields, "opening": full // 2, "closing": full})


def forced_trial(engine, forced, state, draws):
    """Intervene only on the first choice following 32 ordinary meals."""
    other = state.fields["alternative"]
    forced.groups[G].controller.selector.option = other
    used = forced(state, stream=draws.at(32))
    after = engine(used.state, stream=draws.at(33))
    again = after.records[G].signals["probability"].gather(-1, other[..., None])
    return torch.cat((used.records[G].events["alternative"][..., None], again), -1)


def compare(worlds, imposed, yields):
    """Keep one record per population and verify equality through first use."""
    if set(worlds) != set(LAWS) or set(imposed) != {"poor", "midpoint"}:
        raise ValueError("Need all timing schedules and both imposed samples")
    a, b = worlds["poor"], worlds["midpoint"]
    if a.shape != b.shape or a.ndim != 4 or a.shape[0] != p.TICKS or a.shape[-1] != 6:
        raise ValueError("Expected sixty-four decisions and six measurements")
    if not torch.equal(a[:32], b[:32]) or not torch.equal(
        a[:, ..., 3:5], b[:, ..., 3:5]
    ):
        raise ValueError("First half or physical flows changed across copies")
    tail, changed = a[32:], b[32:]
    seen = tail[..., 1].bool().long().cumsum(0)
    before = (seen - tail[..., 1].long()) == 0
    if (
        not torch.equal(tail[..., 1:3][before], changed[..., 1:3][before])
        or not torch.equal(tail[..., 0][seen == 0], changed[..., 0][seen == 0])
        or a[..., 5].any()
        or not changed[..., 5].all()
        or not all((x[..., 0] == 1).all() for x in imposed.values())
    ):
        raise ValueError("A hidden change altered a decision before the first sample")
    # The flow never depends on action. Poor-world choices yield the exact
    # counterfactual with rich meals delivered but poor meals reported.
    regular = yields.base + yields.regular * a[..., 3]
    rich = yields.base + yields.rich * a[..., 4]
    counterfactual = torch.where(tail[..., 1].bool(), rich[32:], regular[32:])
    prior = a[24:32, ..., 1].sum(0)
    attempted = seen > 0
    stable = prior == 0
    values = {
        "trial12": attempted[11],
        "stable": stable,
        "stable_trial": stable & attempted[11],
        "preferred": prior < 4,
        "late": b[-8:, ..., 1].mean(0),
        "cost": (regular[32:].double() - tail[..., 0].double()).sum(0),
        "replay_food": a[:32, ..., 0].double().sum(0) + counterfactual.double().sum(0),
        "feedback": (changed[..., 0].double() - counterfactual.double()).sum(0),
        "forced_poor": imposed["poor"][..., 1],
        "forced_rich": imposed["midpoint"][..., 1],
        **{law + "_food": data[..., 0].double().sum(0) for law, data in worlds.items()},
    }
    curves = {
        "trial": attempted,
        "use_poor": a[..., 1],
        "use_midpoint": b[..., 1],
    }
    return {
        **{k: x.double().mean(1, keepdim=True) for k, x in values.items()},
        **{k: x.double().mean(2).T for k, x in curves.items()},
    }


@torch.inference_mode()
def evaluate(trial, forced, synapses, repeats=REPEATS, *, observe=None):
    bank = {"band": trial.founders["band"]}
    genes = RepertoireGenome.combine(
        bank, {k: x.to(trial.device) for k, x in synapses.items()}
    )
    rows = []
    for index in range(repeats):
        state, draws = trial.start(genes, index, "poor")
        at32, history = trial.segment(state, draws, 32)
        outcomes, imposed = {}, {}
        for arm, point in (("poor", at32), ("midpoint", rich_copy(at32))):
            _, after = trial.segment(point, draws, 32)
            outcomes[arm] = torch.cat((history, after))
            imposed[arm] = forced_trial(trial.engine, forced, point, draws)
        for arm in LAWS[2:]:
            other, _ = trial.start(genes, index, arm)
            _, outcomes[arm] = trial.segment(other, draws, p.TICKS)
        rows.append(compare(outcomes, imposed, trial.design.yields))
        if observe is not None:
            observe(outcomes)
    return {k: torch.stack([r[k] for r in rows]).mean(0).tolist() for k in rows[0]}


def setup(design, seed, device, capture):
    trial = p.Lifetime(design, seed + 1000, device, capture=capture, measure=measure)
    forced = p.build(design).to(device)
    brain = forced.groups[G].controller
    brain.selector = Hold(brain.selector, trial.birth.fields["alternative"])
    return trial, forced


def inspect(values, design, repeats):
    columns = (
        "trial12",
        "stable",
        "stable_trial",
        "preferred",
        "late",
        "cost",
        "replay_food",
        "feedback",
        "forced_poor",
        "forced_rich",
        *(arm + "_food" for arm in LAWS),
        "trial",
        "use_poor",
        "use_midpoint",
    )
    if set(values) != set(columns):
        raise ValueError("Expected every outcome")
    obs = {k: torch.tensor(values[k], dtype=torch.float64) for k in columns}
    for k, x in obs.items():
        steps = {"trial": 32, "use_poor": 64, "use_midpoint": 64}.get(k, 1)
        if x.shape != (design.worlds, steps) or not x.isfinite().all():
            raise ValueError("Invalid measurements")
        if k.endswith("_food"):
            if (
                x.min() < 0
                or x.max() > p.TICKS * (design.yields.rich + design.yields.base) + 1e-4
            ):
                raise ValueError("Invalid food total")
        elif k not in ("cost", "feedback") and (x.min() < 0 or x.max() > 1):
            raise ValueError("Invalid probability")
    if (
        not torch.equal(obs["trial"][:, 11:12], obs["trial12"])
        or (obs["trial"].diff(dim=-1) < 0).any()
        or not torch.equal(obs["trial"][:, 0], obs["use_poor"][:, 32])
        or not torch.equal(obs["use_poor"][:, :33], obs["use_midpoint"][:, :33])
        or (obs["stable_trial"] > torch.minimum(obs["trial12"], obs["stable"])).any()
        or (obs["preferred"] < obs["stable"]).any()
        or not torch.allclose(
            obs["late"],
            obs["use_midpoint"][:, -8:].mean(1, keepdim=True),
            atol=1e-10,
            rtol=0,
        )
        or not torch.allclose(
            obs["midpoint_food"],
            obs["replay_food"] + obs["feedback"],
            atol=1e-10,
            rtol=0,
        )
        or obs["cost"].abs().max() > 32 * design.yields.regular
    ):
        raise ValueError("Contradictory branches")
    for key in (
        "trial",
        "use_poor",
        "use_midpoint",
        "stable",
        "stable_trial",
        "preferred",
    ):
        count = obs[key] * (repeats * design.population)
        if (count - count.round()).abs().max() > 1e-7:
            raise ValueError("Nonintegral number of trials")
    return {**obs, "response": obs["forced_rich"] - obs["forced_poor"]}


def summarize(rows, *, design=p.DEFAULT, repeats=REPEATS, bootstrap=32768):
    if set(rows) != set(p.SEEDS) or any(set(r) != set(COHORTS) for r in rows.values()):
        raise ValueError("Need all seed blocks and cohorts")
    cells, blocks = {}, {}
    for arm in COHORTS:
        checked = [inspect(rows[s][arm], design, repeats) for s in p.SEEDS]
        for k in checked[0]:
            batch = torch.stack([c[k] for c in checked])
            label = f"{arm}.{k}"
            cells[label] = batch.flatten(0, 1)
            blocks[label] = batch.mean(1).tolist()
    for arm in COHORTS[1:]:
        for name in checked[0]:
            cells["rise-" + arm + "." + name] = (
                cells["rise." + name] - cells[arm + "." + name]
            )
    return {
        "seeds": list(p.SEEDS),
        "blocks": blocks,
        "repeats": repeats,
        **paired_curves(cells, seed=BOOT, repeats=bootstrap),
    }


def study(
    out=OUT,
    *,
    root=p.ROOT,
    seeds=p.SEEDS,
    arms=COHORTS,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
    design=p.DEFAULT,
    repeats=REPEATS,
    bootstrap=32768,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(p.SEEDS)
        or not arms
        or len(set(arms)) != len(arms)
        or set(arms) - set(COHORTS)
        or sum((resume, audit, reproduce)) > 1
        or repeats < 1
    ):
        raise ValueError("Use distinct seeds, cohorts and one operating mode")
    rows = {}
    for seed in seeds:
        rows[seed] = {}
        runner = None
        for arm in arms:
            start = monotonic()
            source = root / f"{arm}-{seed}.json.gz"
            if arm == "founders":
                genes = p.original(
                    root, seed, design, "cpu", reuse=True, reproduce=False
                )
            else:
                genes = p.validate(load(source)["cohort"], arm, seed, design)
            settings = {
                "design": asdict(design),
                "seed": seed,
                "arm": arm,
                "test": seed + 1000,
                "source": hashlib.sha256(source.read_bytes()).hexdigest(),
                "repeats": repeats,
            }
            path = out / source.name
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                if saved["settings"] != settings:
                    raise ValueError("Source cohort or settings changed")
                measures = saved["measurements"]
            if not reuse or reproduce:
                if runner is None:
                    runner = setup(design, seed, device, capture)
                new = evaluate(*runner, genes, repeats)
                if reproduce and new != measures:
                    raise ValueError("Measured trials changed")
                measures = new
            summary = inspect(measures, design, repeats)
            rows[seed][arm] = measures
            if not reuse:
                save(
                    path,
                    {
                        "settings": settings,
                        "measurements": measures,
                        "device": str(device),
                        "torch": str(torch.__version__),
                        "capture": capture,
                    },
                )
            print(
                seed,
                arm,
                *[
                    f"{k}={summary[k].mean().item():.5f}"
                    for k in (
                        "trial12",
                        "late",
                        "rise_food",
                        "cost",
                        "feedback",
                        "response",
                    )
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if set(seeds) == set(p.SEEDS) and set(arms) == set(COHORTS):
        result = summarize(rows, design=design, repeats=repeats, bootstrap=bootstrap)
        path = out / "summary.json"
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Estimates changed")
        else:
            save(path, result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=p.ROOT)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=p.SEEDS, default=p.SEEDS
    )
    parser.add_argument("--arms", nargs="+", choices=COHORTS, default=COHORTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

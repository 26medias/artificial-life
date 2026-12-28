"""Manipulate transmission, emissions and partners in frozen scent policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments.archive import save
from alife.experiments.signaling import SEEDS, conditions, read
from alife.learning.signaling import ClearingCourse, Schedule, batch

WORLD_SEED = 842117
ROLES = ("exposed", "neighbor")
PRIMARY = ("coupled", "isolated", "opposite", "mute_neighbor", "mute_exposed")
SCALE = 1_000_000
STAGES = (3, 4, 5, 6, 8, 12)
DISTANCES = (1, 2, 3, 4, 5, 6)


def paired(cfg, worlds, device, seed=WORLD_SEED):
    """Present both assignments in each world, positive signature first."""
    plan, draws = batch(cfg, Layout(worlds, 2, torch.device("cpu")), seed, 0)
    signs = plan.effect.abs()
    return Schedule(
        torch.cat([plan.first] * 2),
        torch.cat([plan.offers] * 2),
        torch.cat([signs, -signs]),
    ).to(device), torch.cat([draws] * 2, 1).to(device)


def by_role(x, first):
    """Reorder a [2*worlds, slot, ...] measurement by physical experience."""
    mask = first[:, 0].ne(0).reshape((len(first),) + (1,) * (x.ndim - 1))
    aligned = torch.where(mask, x, x.flip(1))
    return aligned.reshape(2, -1, *x.shape[1:])


def choices(run, plan):
    p = run.signals["port_probability"][-1]
    good = (plan.offers * plan.effect.unsqueeze(-1)) > 0
    success = (p * good).sum(-1)
    return by_role(success, plan.first)


def releases(run, plan):
    code = run.events["release"]
    trits = code[..., 0] + 2 * code[..., 1]
    return by_role(trits.permute(1, 2, 0), plan.first).long()


def ledger(run, plan):
    """Use integers for portability. The maximum rounding error is 5e-7."""
    expected = (choices(run, plan).double() * SCALE).round().long()
    realized = by_role(run.events["touch"][-1, ..., 0], plan.first).long()
    emission = releases(run, plan)
    weights = 3 ** torch.arange(emission.shape[-1], device=expected.device)
    code = (emission * weights).sum(-1)
    return torch.stack((expected, realized, code), -1).cpu()


def unpack(x, steps):
    if (
        x.ndim != 4
        or x.shape[0] != 2
        or x.shape[2:] != (2, 3)
        or x.shape[1] < 2
        or x.is_floating_point()
    ):
        raise ValueError("Expected two assignment branches for every world and role")
    p, y, c = x.unbind(-1)
    if x.min() < 0 or p.max() > SCALE or y.max() > 1 or c.max() >= 3**steps:
        raise ValueError("Invalid probability, outcome or emission code")
    t = c.unsqueeze(-1) // (3 ** torch.arange(steps))
    return p.double() / SCALE, y.double(), t % 3


def estimate(x):
    """Mean over both assignments within a paired world, then across worlds."""
    means = x.double().mean(0)
    return {"mean": means.mean().item(), "se": (means.std() / len(means) ** 0.5).item()}


def measures(raw, cfg):
    x = {name: unpack(value, cfg.steps) for name, value in raw.items()}
    if set(x) != set(PRIMARY):
        raise ValueError("Missing primary intervention")
    for key in ("isolated", "mute_exposed"):
        p, y, _ = x[key]
        if (
            not torch.all((p[..., 1].sum(0) - 1).abs() <= 1.01 / SCALE)
            or not y[..., 1].sum(0).eq(1).all()
        ):
            raise ValueError("Neighbor has information with no transmission")
    if x["mute_neighbor"][2][..., 1, :].any() or x["mute_exposed"][2][..., 0, :].any():
        raise ValueError("The disabled emitter released a trace")
    p1, y1, _ = x["coupled"]
    p2, y2, _ = x["opposite"]
    if (
        not (y1[..., 1] + y2.flip(0)[..., 1]).eq(1).all()
        or not ((p1[..., 1] + p2.flip(0)[..., 1] - 1).abs() <= 1.01 / SCALE).all()
    ):
        raise ValueError("Receiver choices should match opposite donors")
    summary = {}
    for label, (p, y, c) in x.items():
        releases = c.ne(0).sum(-1).double()
        net = 2 * y - 1 - cfg.cost * releases
        summary[label] = {
            r: {
                metric: estimate(data[..., i])
                for metric, data in (
                    ("expected", p),
                    ("actual", y),
                    ("releases", releases),
                    ("net", net),
                )
            }
            for i, r in enumerate(ROLES)
        }
        summary[label]["pair_net"] = estimate(net.sum(-1))
    p, y, c = x["coupled"]
    summary["effects"] = {}
    for name, (alt, _, _) in x.items():
        if name == "coupled":
            continue
        summary["effects"][name] = estimate(p[..., 1] - alt[..., 1])
    summary["strong"] = (
        summary["coupled"]["neighbor"]["expected"]["mean"] >= 0.90
        and summary["effects"]["opposite"]["mean"] >= 0.75
    )
    summary["emission"] = {
        role: {
            sign: torch.stack(
                [(c[j, :, i] == k).double().mean(0) for k in range(3)], -1
            ).tolist()
            for j, sign in enumerate(("positive", "negative"))
        }
        for i, role in enumerate(ROLES)
    }
    return summary


def first_meal(run, plan):
    """All-in account should agree with one compulsory and one chosen intake."""
    gain = run.events["touch"][-1, ..., 0]
    cost = run.events["cost"].sum(0)
    return run.body["balance"] - (plan.effect * plan.first + 2 * gain - 1 - cost)


def actuate(model, course, plan, draws):
    """Release schedules are replaced on external paths only."""

    def run(**args):
        return course.run(model, plan, draws, isolated=False, **args)

    coupled = run()
    own = coupled.events["release"]
    repeat = run(donors=own)
    for key in ("decisions", "events", "signals", "state", "body"):
        torch.testing.assert_close(
            getattr(coupled, key), getattr(repeat, key), rtol=0, atol=0
        )
    torch.testing.assert_close(
        first_meal(coupled, plan), torch.zeros_like(plan.first), atol=2e-6, rtol=0
    )
    return {
        "coupled": ledger(coupled, plan),
        "isolated": ledger(course.run(model, plan, draws, isolated=True), plan),
        "opposite": ledger(run(donors=own.roll(plan.layout.worlds // 2, 1)), plan),
        "mute_neighbor": ledger(run(emit=plan.first != 0), plan),
        "mute_exposed": ledger(run(emit=plan.first == 0), plan),
    }


def responses(model, course, plan, draws):
    """Probability of choosing the positive signature after a controlled pulse.

    The artificial external donor is independent of all receiver behavior.
    """
    probes = {}
    for tracer in (0, 1, 2):
        donors = torch.zeros_like(draws)
        if tracer:
            donors[1, ..., tracer - 1] = (plan.first != 0).to(draws.dtype)
        trace = course.run(model, plan, draws, isolated=False, donors=donors)
        chance = choices(trace, plan)[:, :, 1]
        torch.testing.assert_close(chance.sum(0), torch.ones_like(chance[0]))
        probes[str(tracer)] = chance[0].double().mean().item()
    return probes


def summarize_choices(trial, plan):
    p = choices(trial, plan).cpu()
    return {r: estimate(p[..., i]) for i, r in enumerate(ROLES)}


def generalize(model, cfg, worlds, device):
    measures = {}
    for label, values in (("decision", STAGES), ("distance", DISTANCES)):
        series = {}
        for v in values:
            test = replace(cfg, **{label: v, "isolated": False})
            plan, draws = paired(test, worlds, device)
            trial = ClearingCourse(test, device).run(model, plan, draws)
            result = summarize_choices(trial, plan)
            if (
                test.decision <= test.distance
                and abs(result["neighbor"]["mean"] - 0.5) > 1e-6
            ):
                raise RuntimeError(
                    "Information transferred before a causal signal could arrive"
                )
            series[str(v)] = result
        measures[label] = series
    return measures


@torch.no_grad()
def evaluate(models, name, cfg, worlds, device, out):
    habitat = replace(cfg, isolated=False)
    course = ClearingCourse(habitat, device)
    plan, draws = paired(habitat, worlds, device)
    records = []
    for seed, brain in models.items():
        raw = actuate(brain, course, plan, draws)
        main = measures(raw, habitat)
        record = {
            "condition": name,
            "seed": seed,
            "primary": main,
            "pulse": responses(brain, course, plan, draws),
            "transfer": generalize(brain, habitat, worlds, device),
            "ablation": {
                k: summarize_choices(course.run(brain, plan, draws, **{k: True}), plan)
                for k in ("block_working", "block_regulation")
            },
        }
        if name.startswith("shared-"):
            paired_scores = {}
            for other, partner in models.items():
                trial = course.run(brain, plan, draws, partner=partner)
                scores = summarize_choices(trial, plan)
                paired_scores[str(other)] = {
                    key: v["mean"] for key, v in scores.items()
                }
                if seed == other:
                    torch.testing.assert_close(raw["coupled"], ledger(trial, plan))
            record["partners"] = paired_scores
        save(out / f"{name}-{seed}.json.gz", {k: v.tolist() for k, v in raw.items()})
        print(
            name,
            seed,
            *[round(main[k]["neighbor"]["expected"]["mean"], 4) for k in PRIMARY],
            flush=True,
        )
        records.append(record)
    return records


def study(root, out, device, worlds=4096, *, seeds=SEEDS, cases=None):
    if worlds < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least two worlds and distinct fit seeds")
    rows = []
    fit = None
    cfgs = conditions()
    for name in cases or tuple(cfgs):
        cfg, share = cfgs[name]
        models = {}
        for seed in seeds:
            models[seed], info = read(root / f"{name}-{seed}.json.gz", device)
            if (info["condition"], info["seed"], info["habitat"], info["share"]) != (
                name,
                seed,
                asdict(cfg),
                share,
            ):
                raise ValueError("Wrong tracer policy")
            if fit is not None and info["fit"] != fit:
                raise ValueError("Mismatched training budgets")
            fit = info["fit"]
        rows.extend(evaluate(models, name, cfg, worlds, device, out))
    data = {
        "worlds": worlds,
        "seed": WORLD_SEED,
        "scale": SCALE,
        "torch": str(torch.__version__),
        "device": str(device),
        "fit": fit,
        "records": rows,
    }
    save(out / "summary.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/signaling"))
    p.add_argument("--out", type=Path, default=Path("runs/signaling-eval"))
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--conditions", choices=conditions(), nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        args.worlds,
        seeds=args.seeds,
        cases=args.conditions,
    )

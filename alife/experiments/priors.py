"""Can a consequence change responses to other, previously unseen material?"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.approach import History, Probe, Return, summarize
from alife.experiments.evaluate_adaptation import describe
from alife.experiments.evaluate_navigation import free, save
from alife.experiments.navigation import SEEDS, read
from alife.habitats.encounters import Passage, direction
from alife.learning.encounters import Course, batch
from alife.spatial import normalize

LAWS = ("balanced", "independent", "clustered")
ORDERS = tuple(
    "".join("+" if k in pair else "-" for k in range(4))
    for pair in itertools.combinations(range(4), 2)
)
SEED = 701821
METRICS = ("contact", "radial", "transverse", "away", "rest", "time")


class Evidence:
    """Two branches with the same order of effects and different cue reuse.

    In the first, the beneficial cue repeats and two harmful cues are distinct.
    In the second, the harmful cue repeats and two beneficial cues are distinct.
    """

    def __init__(self, probe, *, seed=SEED):
        self.probe = probe
        n = probe.worlds
        rng = RandomStream(seed, "cpu", "evidence")

        def paired(x):
            return torch.cat([x, x]).to(probe.bearing.device)

        self.bank = paired(
            normalize(rng.fork("spectrum").normal(n, 3, probe.cfg.channels))
        )
        self.offsets = paired(
            0.75 * direction(2 * torch.pi * rng.fork("angle").uniform(n, 4))
        )
        self.noise = paired(
            probe.cfg.optical_noise * rng.fork("noise").normal(n, 4, probe.cfg.channels)
        )

    def encounter(self, history, order, i):
        if order not in ORDERS or not 0 <= i < 4:
            raise ValueError("Expected a balanced order of four events")
        positive = order[i] == "+"
        repeated = order[i] in order[:i]
        a, b = (0, 2 if repeated else 0) if positive else (2 if repeated else 1, 1)
        n = self.probe.worlds
        spectrum = torch.cat([self.bank[:n, a : a + 1], self.bank[n:, b : b + 1]])
        shift = self.offsets[:, i : i + 1]
        velocity = -0.1 * normalize(shift)
        fields = {
            **history.fields,
            "surfaces.position": self.probe.cfg.box.move(
                history.body["position"], shift
            )[0],
            "surfaces.velocity": velocity,
            "surfaces.material": spectrum + self.noise[:, i : i + 1],
            "surfaces.active": torch.ones_like(history.fields["surfaces.active"]),
            "contact_spectrum": spectrum,
            "positive": torch.full_like(history.fields["positive"], positive),
        }
        return History(history.tick, fields, history.body, history.memory)

    @torch.no_grad()
    def condition(self, model, order, *, intervention="intact"):
        p = self.probe
        layout = p.data.layout
        f, b = p.course.initial(p.data)
        history = History(0, f, b, model.initial(layout, {}))
        rest = layout.zeros(dtype=torch.long)
        feedback = []
        for t in range(4 * p.conditioning + 8):
            if t < 4 * p.conditioning and t % p.conditioning == 0:
                history = self.encounter(history, order, t // p.conditioning)
            obs = p.course.eye.observe(history.fields, history.body)
            response = model.step(
                obs, history.memory, {}, forced=rest, intervention=intervention
            )
            fields, body, _ = p.course.advance(
                history.fields, history.body, response.actions, t
            )
            history = History(t + 1, fields, body, response.memory)
            feedback.append(body["feedback"])
        trace = torch.stack(feedback)
        if not torch.equal(trace[:, : p.worlds], trace[:, p.worlds :]):
            raise ValueError("Bodily outcomes differ between histories")
        if not trace.sum((0, 2)).eq(2).all():
            raise ValueError("Missing contacts")
        return history


def contrast(values, positive, negative):
    report = summarize({k: values[k] for k in METRICS})
    for row in report.values():
        row[positive] = row.pop("after_gain")
        row[negative] = row.pop("after_harm")
    return report


def run_probes(probe, model, arm, *, ledger=None):
    memory = probe.histories(model, (8,), intervention=arm)[8]
    familiar = probe.run(model, memory, intervention=arm)
    novel = probe.run(model, memory, Return(novel=True), intervention=arm)
    paired = Evidence(probe)
    repeated = {}
    for order in ORDERS:
        history = paired.condition(model, order, intervention=arm)
        repeated[order] = probe.run(
            model, history, Return(novel=True), intervention=arm
        )
    if ledger is not None:
        tests = {"familiar": familiar, "novel": novel, **repeated}
        # Keep the paired primary behavior for every order and intervention.
        ledger["contact"] = {
            key: x["contact"].to(torch.uint8).tolist() for key, x in tests.items()
        }
        if arm == "intact":
            ledger["radial"] = {key: x["radial"].tolist() for key, x in tests.items()}
    matched = {
        k: torch.stack([r[k] for r in repeated.values()]).mean(0) for k in METRICS
    }

    def counts(values):
        return contrast(values, "benefit_repeated", "harm_repeated")

    return {
        "familiar": contrast(familiar, "after_gain", "after_harm"),
        "novel": contrast(novel, "after_gain", "after_harm"),
        "different_counts": counts(matched),
        "orders": {order: counts(r) for order, r in repeated.items()},
    }


def summary(records):
    aggregate = {}
    for prior in dict.fromkeys(r["prior"] for r in records):
        rows = [r for r in records if r["prior"] == prior]
        metrics = {
            "free": {k: describe([r["free"][k]["net"] for r in rows]) for k in LAWS}
        }
        for arm in rows[0]["probes"]:
            metrics[arm] = {}
            for case in ("familiar", "novel", "different_counts"):
                block = [r["probes"][arm][case] for r in rows]
                metrics[arm][case] = {
                    m: {
                        k: describe([s[m][k] for s in block])
                        for k in block[0][m]
                        if k != "paired_se"
                    }
                    for m in METRICS
                }
        aggregate[prior] = metrics
    return aggregate


@torch.no_grad()
def study(roots, device, worlds, *, seeds=SEEDS, controls=False, ledgers=None):
    if worlds < 2:
        raise ValueError("At least two worlds required")
    probe = Probe(worlds, device, seed=SEED)
    cfgs = {k: Passage(prior=k) for k in LAWS}
    tests = {}
    for name, cfg in cfgs.items():
        data, draw = batch(cfg, Layout(worlds, 1, torch.device("cpu")), SEED + 1, 0)
        tests[name] = Course(cfg, device), data.to(device), draw.to(device)
    records = []
    arms = (
        ("intact", "no_working", "no_recall", "no_plasticity", "no_regulation")
        if controls
        else ("intact",)
    )
    for seed in seeds:
        for name, folder in roots.items():
            brain, info = read(folder / f"hybrid-{seed}.json.gz", device)
            if (
                info["seed"] != seed
                or info["method"] != "hybrid"
                or Passage(**info["world"]) != cfgs[name]
            ):
                raise ValueError("Unexpected policy for this experiment")
            row = {
                "seed": seed,
                "prior": name,
                "training": info["fit"],
                "free": {},
                "probes": {},
            }
            raw = {"free": {}, "probes": {}}
            for case, params in tests.items():
                data, counts = free(brain, *params)
                raw["free"][case] = counts.tolist()
                row["free"][case] = data
            for arm in arms:
                raw["probes"][arm] = {}
                row["probes"][arm] = run_probes(
                    probe, brain, arm, ledger=raw["probes"][arm] if ledgers else None
                )
            if ledgers is not None:
                save(ledgers / f"{name}-{seed}.json.gz", raw)
            records.append(row)
            print(
                seed,
                name,
                *[
                    round(row["probes"]["intact"][k]["contact"]["difference"], 4)
                    for k in ("familiar", "novel", "different_counts")
                ],
                flush=True,
            )
        if len({tuple(sorted(r["training"].items())) for r in records}) != 1:
            raise ValueError("Mismatched training budgets")
    return {
        "worlds": worlds,
        "seed": SEED,
        "orders": ORDERS,
        "environments": {k: asdict(v) for k, v in cfgs.items()},
        "device": device,
        "torch": str(torch.__version__),
        "records": records,
        "summary": summary(records),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/navigation"))
    p.add_argument("--root", type=Path, default=Path("runs/priors"))
    p.add_argument("--out", type=Path, default=Path("runs/priors.json"))
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--laws", choices=LAWS, nargs="+", default=LAWS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    roots = {
        key: args.base if key == "balanced" else args.root / key for key in args.laws
    }
    result = study(
        roots,
        args.device,
        args.worlds,
        seeds=args.seeds,
        controls=args.controls,
        ledgers=args.out.parent / (args.out.stem + "-ledgers"),
    )
    save(args.out, result)

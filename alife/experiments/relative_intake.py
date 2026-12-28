"""Change a private receptor's gain without changing the physical food supply."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.analysis.estimates import paired_curves
from alife.experiments import mobile_trials as m
from alife.experiments.archive import load, save
from alife.neural.calibration import RelativeFeedback

p, ep = m.p, m.ep
OUT = Path("runs/relative-intake")
BOOT = 185301
SEEDS = p.SEEDS
TEST = {"filter": 185101, "mobile": 185201}
RULES = ("raw", "early", "recent")
GAINS = {
    "": (1.0, 1.0),
    "_down": (1.0, 0.25),
    "_up": (1.0, 4.0),
    "_quarter": (0.25, 0.25),
    "_four": (4.0, 4.0),
}
ARMS = tuple(r + k for r in RULES for k, g in GAINS.items() if r == "raw" or g[0] == 1)
PREFIXES = (1, 9, 33)


class Gain(nn.Module):
    """Keep the experiment's meal counter and intervention outside the rule."""

    def __init__(self, rule, gains):
        super().__init__()
        self.rule = rule
        self.gene_shapes = rule.gene_shapes
        self.before, self.after = gains

    def initial(self, layout, options):
        return {
            **self.rule.initial(layout, options),
            "completed": layout.zeros(dtype=torch.long),
        }

    def forward(self, memory, payoff, draw, genes):
        private = dict(memory)
        number = private.pop("completed") + private["experienced"].long()
        reading = torch.where(number > 32, payoff * self.after, payoff * self.before)
        option, state, signals = self.rule(private, reading, draw, genes)
        return option, {**state, "completed": number}, {**signals, "reading": reading}


@dataclass(frozen=True)
class Calibrated(p.Design):
    arm: str = "raw"

    def parts(self):
        rule, genome = super().parts()
        name = self.arm.split("_")[0]
        suffix = self.arm.removeprefix(name)
        if name not in RULES or suffix not in GAINS:
            raise ValueError("Unknown sensing condition")
        if name != "raw":
            rule = RelativeFeedback(rule, window=8, freeze=name == "early")
        return Gain(rule, GAINS[suffix]), genome


class Histories:
    """Check individual paths up to each intervention, before averaging anything."""

    def __init__(self, body):
        self.body = body
        self.digests = {str(n): hashlib.sha256() for n in PREFIXES}
        self.first_half = []

    def __call__(self, outcomes):
        if self.body == "filter":
            self.first_half.append(
                torch.stack(
                    [outcomes[k][:32, ..., 0].double().sum(0).mean(1) for k in ep.LAWS],
                    -1,
                ).cpu()
            )
        for name in sorted(outcomes):
            record = outcomes[name][:33].cpu().contiguous()
            try:
                raw = record.numpy()
            except RuntimeError:
                # The base installation needs only torch.
                raw = None
            for n in PREFIXES:
                chunk = (
                    raw[:n]
                    if raw is not None
                    else bytes(record[:n].view(torch.uint8).flatten().tolist())
                )
                self.digests[str(n)].update(chunk)

    def record(self, outcomes):
        data = {
            "prefixes": {k: v.hexdigest() for k, v in self.digests.items()},
            "outcomes": outcomes,
        }
        if self.body == "filter":
            data["past"] = torch.stack(self.first_half).mean(0).tolist()
        return data


def simulate(
    body,
    arm,
    seed,
    weights,
    motors,
    *,
    device="cpu",
    capture=0,
    evo=p.DEFAULT,
    design=m.DEFAULT,
    lives=ep.REPEATS,
):
    observer = Histories(body)
    config = Calibrated(**vars(evo), arm=arm)
    if body == "filter":
        trial, forced = ep.setup(config, seed - 1000, device, capture)
        synapses = {
            k: g.squeeze(1).unflatten(0, (evo.worlds, evo.population))
            for k, g in weights.items()
        }
        data = ep.evaluate(trial, forced, synapses, lives, observe=observer)
    elif body == "mobile" and design.half == 32:
        data = m.evaluate(
            "rise",
            seed,
            motors.to(device),
            weights,
            design,
            config,
            capture=capture,
            observe=observer,
        )
    else:
        raise ValueError("Use a filter or moving body with 64 decisions")
    return observer.record(data)


def inspect(data, body, *, evo=p.DEFAULT, design=m.DEFAULT, lives=ep.REPEATS):
    hashes = data["prefixes"]
    if set(hashes) != {str(n) for n in PREFIXES} or any(
        len(d) != 64 or len(bytes.fromhex(d)) != 32 for d in hashes.values()
    ):
        raise ValueError("Missing individual path checks")
    if body == "mobile":
        metrics, _ = m.inspect(data["outcomes"], "rise", design, evo)
        return {k: v.mean(1, keepdim=True) for k, v in metrics.items()}
    if body != "filter":
        raise ValueError("Unknown body")
    scores = ep.inspect(data["outcomes"], evo, lives)
    result = {k: v for k, v in scores.items() if v.shape[1] == 1}
    past = torch.tensor(data["past"], dtype=torch.double)
    if (
        past.shape != (evo.worlds, len(ep.LAWS))
        or not past.isfinite().all()
        or not torch.equal(past[:, 0], past[:, 1])
    ):
        raise ValueError("Missing or mismatched initial food")
    for i, name in enumerate(ep.LAWS):
        first = past[:, i : i + 1]
        future = scores[name + "_food"] - first
        for stage, value in (("past", first), ("future", future)):
            if (
                value.min() < 0
                or value.max() > 32 * (evo.yields.base + evo.yields.rich) + 1e-5
            ):
                raise ValueError("Impossible intake")
            result[name + "." + stage] = value
    return result


def verify(histories):
    def same(arms, n):
        if len({histories[k][str(n)] for k in arms if k in histories}) > 1:
            raise ValueError(f"Effect before a different reading at choice {n}")

    same(ARMS, 1)
    same([a for a in ARMS if a.startswith(("early", "recent"))], 9)
    for rule in RULES:
        same([rule, rule + "_down", rule + "_up"], 33)


def summarize(rows, *, repeats=32768):
    """Keep each evolution population intact through shared gain changes."""
    if set(rows) != set(SEEDS) or any(set(r) != set(ARMS) for r in rows.values()):
        raise ValueError("Need all populations and gain conditions")
    all_cells = {}
    for key in rows[SEEDS[0]]["raw"]:
        v = {a: torch.stack([rows[s][a][key] for s in SEEDS], 0) for a in ARMS}
        for rule in RULES:
            v[rule + "_shift"] = (v[rule + "_down"] + v[rule + "_up"]) / 2
        v["raw_extremes"] = (v["raw_quarter"] + v["raw_four"]) / 2
        for a, b in (("recent", "early"), ("recent", "raw"), ("early", "raw")):
            gap = f"{a}-{b}"
            v[gap] = v[a] - v[b]
            v[gap + "_shift"] = v[a + "_shift"] - v[b + "_shift"]
            v[gap + "_change"] = v[gap + "_shift"] - v[gap]
            if b == "raw":
                v[gap + "_extremes"] = v[a] - v[b + "_extremes"]
        for name, x in v.items():
            all_cells[name + "." + key] = x
    return {
        "seeds": list(SEEDS),
        "blocks": {k: x.mean(1).flatten().tolist() for k, x in all_cells.items()},
        **paired_curves(
            {k: x.flatten(0, 1) for k, x in all_cells.items()},
            seed=BOOT,
            repeats=repeats,
        ),
    }


def study(
    body,
    out=OUT,
    *,
    root=m.ROOT,
    source=m.b.SOURCE,
    seeds=SEEDS,
    arms=ARMS,
    design=m.DEFAULT,
    evo=p.DEFAULT,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
    lives=ep.REPEATS,
):
    if (
        body not in TEST
        or not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or not arms
        or len(set(arms)) != len(arms)
        or set(arms) - set(ARMS)
        or sum((resume, audit, reproduce)) > 1
        or type(lives) is not int
        or lives < 1
    ):
        raise ValueError("Choose a body, distinct seed blocks and one operating mode")
    settings = {"body": body, "evolution": asdict(evo), "window": 8, "change": 32}
    motors = None
    if body == "mobile":
        design.batches(evo)
        motors = torch.stack([m.b.bank(s, source) for s in m.b.a.SEEDS])
        settings.update(
            design=asdict(design),
            motors=motors.tolist(),
            tracks={k: asdict(v) for k, v in m.b.a.TRACKS.items()},
            ground=asdict(m.b.a.GROUND),
            cover=asdict(m.b.a.COVER),
            curves=list(m.NAMES),
            banks=list(m.OUTCOMES),
        )
    else:
        settings.update(lives=lives, schedules=list(ep.LAWS))

    path = out / body
    rows = {}
    options = {"evo": evo, "design": design, "lives": lives}
    primary = ("start" if body == "mobile" else "midpoint") + ".future"
    for seed in seeds:
        test = TEST[body] + SEEDS.index(seed)
        genes, checksum = m.cohort(root, seed, "rise", evo)
        rows[seed] = {}
        checks = {}
        for arm in arms:
            tick = monotonic()
            gains = GAINS[arm.removeprefix(arm.split("_")[0])]
            config = dict(
                settings,
                test=test,
                seed=seed,
                source=checksum,
                arm=arm,
                gains=list(gains),
            )
            filename = path / f"{arm}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and filename.exists())
            if reuse:
                saved = load(filename)
                if saved["settings"] != config:
                    raise ValueError("Changed cohort, conditions or sensing law")
                data = saved["data"]
            if not reuse or reproduce:
                result = simulate(
                    body,
                    arm,
                    test,
                    genes,
                    motors,
                    device=device,
                    capture=capture,
                    **options,
                )
                if reproduce and result != data:
                    raise ValueError("Calibrated outcomes or histories changed")
                data = result
            rows[seed][arm] = inspect(data, body, **options)
            checks[arm] = data["prefixes"]
            verify(checks)
            if not reuse:
                save(
                    filename,
                    {
                        "settings": config,
                        "data": data,
                        "capture": capture,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
            print(
                body,
                seed,
                arm,
                primary,
                round(float(rows[seed][arm][primary].mean()), 6),
                "seconds",
                round(monotonic() - tick, 1),
                flush=True,
            )
    if set(arms) == set(ARMS) and set(seeds) == set(SEEDS):
        summary = summarize(rows, repeats=repeats)
        filename = path / "summary.json"
        if audit or reproduce:
            if load(filename) != summary:
                raise ValueError("Paired estimates changed")
        else:
            save(filename, summary)
        print(body, summary["estimates"][f"recent-early_shift.{primary}"], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", choices=TEST, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=m.ROOT)
    parser.add_argument("--source", type=Path, default=m.b.SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

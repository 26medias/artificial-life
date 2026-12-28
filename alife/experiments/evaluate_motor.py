"""Perturb a hidden motor, branch a life and test its private actor in a fresh body."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import motor_learning as motor
from alife.experiments.archive import load, save
from alife.experiments.motor_learning import GROUP

BLOCKS = 16
BOOTSTRAP = 115079
TREATMENTS = {
    "retained": (True, 1.0, True),
    "slow": (True, 0.996, True),
    "fading": (True, 0.99, True),
    "short": (True, 0.98, True),
    "brief": (True, 0.96, True),
    "untied": (False, 1.0, True),
    "untied_fading": (False, 0.99, True),
    "uniform": (True, 1.0, False),
}
RESETS = ("actor", "critic", "both")
TRANSFERS = ("matched", "reversed", "empty")
METRICS = (
    "intake",
    "spent",
    "effort",
    "error",
    "highest",
    "norm",
    "reserve",
    "alignment",
)
SPEEDS = (0.13, 0.075)


@dataclass(frozen=True)
class Design:
    worlds: int = 1024
    window: int = 80
    test: int = 192
    seed: int = 115039
    transfer_seed: int = 115061

    def __post_init__(self):
        if (
            self.worlds < 1
            or self.worlds % BLOCKS
            or not 1 <= self.window <= 80
            or not 1 <= self.test <= 192
            or self.seed == self.transfer_seed
        ):
            raise ValueError("Check window sizes, worlds and independent seeds")


def engine(name, cfg=None, *, freeze=False):
    if cfg is None:
        cfg = motor.Habitat()
    tied, retention, learn = TREATMENTS[name]
    rates = replace(motor.DEFAULT_RATES, retention=retention)
    return motor.build(cfg, rates, tied=tied, learn=learn and not freeze)


def alignment(learner, theta, mount):
    """Expected movement toward a high receptor, averaged over all eight bearings."""
    ring = 0.1 * torch.eye(8, device=theta.device, dtype=theta.dtype)
    probe = torch.cat([ring.new_zeros(8, 1), ring], -1)[None, :, :, None]
    basis, _ = learner.features(probe)
    logits = torch.einsum("wd,tad->wta", theta[:, 0], basis[0])
    direction = torch.arange(8, device=theta.device)
    offset = direction - direction[:, None]
    dot = torch.cos((torch.pi / 4) * (offset[None] + mount[..., None]))
    return (logits.softmax(-1)[..., 1:] * dot).sum(-1).mean(-1)


def reverse(state, erase=None):
    """The brain receives no event or state flag at the change."""
    new = motor.transplant(
        state, mount=(state.groups[GROUP].body["mount"] + 4) % 8, reset=erase == "both"
    )
    if erase not in (None, *RESETS):
        raise ValueError("Unknown memory deletion")
    if erase in ("actor", "critic"):
        m = new.groups[GROUP].memory
        for k in (erase, erase + "_trace"):
            m[k] = torch.zeros_like(m[k])
        if erase == "critic":
            m["prediction"] = torch.zeros_like(m["prediction"])
    return new


def windows(sim, state, design):
    ledger = []
    learner = sim.groups[GROUP].controller
    for _ in range(4):
        rows = []
        for _ in range(design.window):
            step = sim(state)
            rec = step.records[GROUP]
            state = step.state
            pop = state.groups[GROUP]
            rows.append(
                torch.stack(
                    [
                        rec.events["food"],
                        rec.events["spent"],
                        rec.intents["effort"],
                        rec.signals["error"].abs(),
                        rec.signals["probability"].amax(-1),
                        pop.memory["actor"].norm(dim=-1),
                    ],
                    -1,
                )[:, 0]
            )
        v = torch.stack(rows).double().mean(0)
        x = {k: v[:, i].tolist() for i, k in enumerate(METRICS[:6])}
        x["reserve"] = pop.body["energy"][:, 0].tolist()
        x["alignment"] = alignment(
            learner, pop.memory["actor"], pop.body["mount"]
        ).tolist()
        ledger.append(x)
    return state, ledger


class OpeningReserveOnly(motor.OpenField):
    """Reproduce the original starvation failure only in the first transfer test."""

    @staticmethod
    def settle_cost(remaining, spent, cost):
        return remaining, spent


def transfer(name, design, actor, mount, speed, *, legacy=False):
    cfg = motor.Habitat(speed=speed, initial=1.65, limit=9.0)
    sim = engine(name, cfg, freeze=True)
    if legacy:
        sim.habitat = OpeningReserveOnly(cfg.field(), {GROUP: 1})
    start = sim.start(design.worlds, seed=design.transfer_seed)
    results = {}
    for treatment in TRANSFERS:
        state = motor.transplant(
            start,
            actor=actor if treatment != "empty" else None,
            mount=(mount + 4) % 8 if treatment == "reversed" else mount,
        )
        steps = torch.zeros_like(mount)
        totals = torch.zeros(design.worlds, 4, dtype=torch.float64)
        for _ in range(design.test):
            frame = sim(state)
            record = frame.records[GROUP]
            steps += state.groups[GROUP].alive
            state = frame.state
            totals += torch.stack(
                [record.events[k] for k in ("food", "spent", "overflow", "lost")], -1
            )[:, 0]
        pop = state.groups[GROUP]
        results[treatment] = {
            "time": steps[:, 0].tolist(),
            "survived": pop.alive[:, 0].tolist(),
            "reserve": pop.body["energy"][:, 0].tolist(),
            **{
                k: totals[:, i].tolist()
                for i, k in enumerate(("food", "spent", "overflow", "lost"))
            },
        }
    return results


@torch.inference_mode()
def evaluate(name, design):
    sim = engine(name)
    start = sim.start(design.worlds, seed=design.seed)
    mid, first = windows(sim, start, design)
    pop = mid.groups[GROUP]
    theta, mount = pop.memory["actor"], pop.body["mount"]
    branches = {"stable": mid, "reversed": reverse(mid)}
    if name == "retained":
        branches.update({k: reverse(mid, k) for k in RESETS})
    return {
        "name": name,
        "design": asdict(design),
        "treatment": list(TREATMENTS[name]),
        "habitat": asdict(motor.Habitat()),
        "rates": asdict(sim.groups[GROUP].controller.policy.rates),
        "torch": str(torch.__version__),
        "mount": mount[:, 0].tolist(),
        "actor": theta[:, 0].tolist(),
        "windows": {
            "initial": first,
            **{k: windows(sim, s, design)[1] for k, s in branches.items()},
        },
        "transfer": {
            str(v): transfer(name, design, theta, mount, v, legacy=True) for v in SPEEDS
        },
    }


def columns(record, keys, n):
    if set(record) != set(keys):
        raise ValueError("Incomplete motor assay")
    result = {k: torch.tensor(v, dtype=torch.float64) for k, v in record.items()}
    if any(v.shape != (n,) or not v.isfinite().all() for v in result.values()):
        raise ValueError("Invalid life measurements")
    return result


def learning_metrics(rows, design, initial):
    if len(rows) != 4:
        raise ValueError("Incomplete learning history")
    cfg = motor.Habitat()
    previous = initial
    results = []
    for values in rows:
        x = columns(values, METRICS, design.worlds)
        net = x["intake"] - x["spent"]
        energy = previous + design.window * net
        if (
            any(t.min() < -1e-7 for k, t in x.items() if k != "alignment")
            or x["intake"].max() > cfg.aperture + 1e-6
            or x["effort"].max() > 1.000001
            or x["highest"].min() < 1 / 9 - 1e-6
            or x["highest"].max() > 1.000001
            or x["alignment"].abs().max() > 1.000001
            or x["norm"].max() > 8.00001
            or x["reserve"].min() <= 0
            or x["reserve"].max() >= cfg.limit
            or not torch.allclose(
                x["spent"], cfg.basal + cfg.work * x["effort"], atol=1e-7, rtol=0
            )
            or not torch.allclose(x["reserve"], energy, atol=0.00045, rtol=0)
        ):
            raise ValueError(
                "Learning interval violates energy, motion or probability bounds"
            )
        results.append({**x, "net": net, "positive": net.gt(0).double()})
        previous = x["reserve"]
    return results


def transfer_metrics(rows, design, *, legacy=False):
    x = columns(
        rows,
        ("food", "spent", "overflow", "lost", "reserve", "survived", "time"),
        design.worlds,
    )
    t = x["time"]
    live = x["survived"]
    budget = 1.65 + x["food"] - x["lost"]
    if (
        any(v.min() < 0 for v in x.values())
        or t.lt(1).any()
        or t.gt(design.test).any()
        or t.ne(t.round()).any()
        or live.ne(live.round()).any()
        or not torch.equal(live.eq(1), x["reserve"].gt(0))
        or (design.test * live > t).any()
        or x["reserve"].max() > 9
        or (x["food"] > t * 0.065 + 1e-6).any()
        or (x["spent"] > t * 0.029 + 1e-6).any()
        or (not legacy and (x["spent"] < (t - 1 + live) * 0.025 - 1e-6).any())
        or not torch.allclose(x["lost"], x["spent"] + x["overflow"], atol=1e-6, rtol=0)
        or not torch.allclose(budget, x["reserve"], atol=0.00012, rtol=0)
    ):
        raise ValueError("Impossible food balance or survival in a transferred actor")
    return x


def analyze(item, name, design):
    rates = replace(motor.DEFAULT_RATES, retention=TREATMENTS[name][1])
    series = item["windows"]
    tests = item["transfer"]
    if (
        item["name"] != name
        or item["design"] != asdict(design)
        or item["habitat"] != asdict(motor.Habitat())
        or item["rates"] != asdict(rates)
        or item["treatment"] != list(TREATMENTS[name])
        or set(series)
        != (
            {"initial", "stable", "reversed"}
            | (set(RESETS) if name == "retained" else set())
        )
        or set(tests) != {str(s) for s in SPEEDS}
        or any(set(row) != set(TRANSFERS) for row in tests.values())
    ):
        raise ValueError("Mismatched motor comparison")
    m = torch.tensor(item["mount"])
    a = torch.tensor(item["actor"])
    width = 9 if TREATMENTS[name][0] else 65
    if (
        m.shape != (design.worlds,)
        or m.dtype != torch.long
        or m.min() < 0
        or m.max() > 7
        or a.shape != (design.worlds, width)
        or not a.isfinite().all()
        or a.norm(dim=-1).max() > 8.00001
        or (name == "uniform" and a.any())
    ):
        raise ValueError("Invalid mapping or private weights")
    runs = {
        "initial": learning_metrics(series["initial"], design, motor.Habitat().initial)
    }
    start = runs["initial"][-1]
    calc = alignment(engine(name).groups[GROUP].controller, a[:, None], m[:, None])
    if not torch.allclose(calc.double(), start["alignment"], rtol=0, atol=2e-6):
        raise ValueError("Saved weights cannot reproduce the alignment probe")
    runs.update(
        {
            k: learning_metrics(v, design, start["reserve"])
            for k, v in series.items()
            if k != "initial"
        }
    )
    transfers = {
        speed: {k: transfer_metrics(v, design, legacy=True) for k, v in row.items()}
        for speed, row in tests.items()
    }
    if name == "uniform":
        for x, y in zip(
            runs["initial"] + runs["stable"],
            runs["initial"] + runs["reversed"],
            strict=True,
        ):
            if x["norm"].any() or x["alignment"].abs().max() > 1e-6 or y["norm"].any():
                raise ValueError("Baseline acquired a directional preference")
        for row in tests.values():
            if row["matched"] != row["empty"]:
                raise ValueError(
                    "Zero-weight policy did not reproduce the uniform control"
                )

    def average(data):
        return {k: float(v.mean()) for k, v in data.items()}

    reduced = {
        "windows": {k: [average(w) for w in rows] for k, rows in runs.items()},
        "transfer": {
            speed: {k: average(x) for k, x in row.items()}
            for speed, row in transfers.items()
        },
    }
    return runs, transfers, reduced


@torch.inference_mode()
def repeat_transfer(item, name, design):
    if item["name"] != name or item["design"] != asdict(design):
        raise ValueError("Unexpected actor archive")
    mount = torch.tensor(item["mount"])[:, None]
    theta = torch.tensor(item["actor"])[:, None]
    return {
        "name": name,
        "design": asdict(design),
        "mount": item["mount"],
        "actor": item["actor"],
        "settled": {
            str(speed): transfer(name, design, theta, mount, speed) for speed in SPEEDS
        },
    }


def corrected(packet, item, design):
    if any(packet[k] != item[k] for k in ("name", "design", "mount", "actor")):
        raise ValueError("Different individual or design in the accounting correction")
    data = packet["settled"]
    if set(data) != {str(s) for s in SPEEDS} or any(
        set(row) != set(TRANSFERS) for row in data.values()
    ):
        raise ValueError("Missing repeat transfer")
    return {
        speed: {k: transfer_metrics(r, design) for k, r in row.items()}
        for speed, row in data.items()
    }


def summarize(out, design):
    cases = {}
    tests = {}
    records = {}
    mounts = None
    corrected_tests = {}
    empty = None
    for name in TREATMENTS:
        item = load(out / f"{name}.json.gz")
        cases[name], tests[name], records[name] = analyze(item, name, design)
        packet = load(out / "settled" / f"{name}.json.gz")
        settled = corrected(packet, item, design)
        corrected_tests[name] = settled
        records[name]["settled"] = {
            s: {
                k: {key: float(v.mean()) for key, v in row.items()}
                for k, row in series.items()
            }
            for s, series in settled.items()
        }
        reference = [
            {speed: row["empty"] for speed, row in data.items()}
            for data in (item["transfer"], packet["settled"])
        ]
        if name == "uniform" and any(
            row["matched"] != row["empty"] for row in packet["settled"].values()
        ):
            raise ValueError("Zero weights should reproduce the corrected control")
        if mounts is None:
            mounts = item["mount"]
            empty = reference
        if item["mount"] != mounts or reference != empty:
            raise ValueError(
                "Initial angles or control worlds differ between conditions"
            )

    def last(name, branch):
        return cases[name][branch][-1]["net"]

    def duration(treatment, speed="0.13"):
        return tests["retained"][speed][treatment]["time"]

    stable = last("fading", "stable") - last("retained", "stable")
    change = last("fading", "reversed") - last("retained", "reversed")
    contrasts = {
        "stable": stable,
        "reversed": change,
        "interaction": change - stable,
        "transfer": duration("matched") - duration("reversed"),
        "vs_empty": duration("matched") - duration("empty"),
        "slower_transfer": duration("matched", "0.075") - duration("reversed", "0.075"),
        "untied": last("untied_fading", "reversed") - last("untied", "reversed"),
        **{k: last("retained", k) - last("retained", "reversed") for k in RESETS},
    }
    for speed, rows in corrected_tests["retained"].items():
        for key in ("reversed", "empty"):
            contrasts[f"settled_{speed}_vs_{key}"] = (
                rows["matched"]["time"] - rows[key]["time"]
            )
    effects = {
        k: paired_estimate(v.reshape(BLOCKS, -1).mean(1), seed=BOOTSTRAP)
        for k, v in contrasts.items()
    }
    return {"design": asdict(design), "means": records, "effects": effects}


def study(out, design=Design(), *, resume=False, audit=False):
    if audit:
        report = load(out / "summary.json")
        design = Design(**report["design"])
    clock = monotonic()
    for name in TREATMENTS:
        path = out / f"{name}.json.gz"
        if not audit and not (resume and path.exists()):
            item = evaluate(name, design)
            analyze(item, name, design)
            save(path, item)
            print(name, "s", round(monotonic() - clock, 1), flush=True)
        repeat_path = out / "settled" / path.name
        if not audit and not (resume and repeat_path.exists()):
            item = load(path)
            result = repeat_transfer(item, name, design)
            corrected(result, item, design)
            save(repeat_path, result)
            print(name, "settled", "s", round(monotonic() - clock, 1), flush=True)
    data = summarize(out, design)
    if audit:
        if data != report:
            raise ValueError("Summary disagrees with the individual learning histories")
    else:
        save(out / "summary.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/motor"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    data = study(args.out, resume=args.resume, audit=args.audit)
    for k, effect in data["effects"].items():
        print(k, format(effect["mean"], ".6f"), effect["percentiles"])
    print("Verified", len(data["means"]), "private learning conditions.")

"""Transfer inherited choice circuits from local filtering to continuous locomotion."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import FounderGenome
from alife.experiments import evaluate_bouts as e
from alife.experiments import evaluate_prospecting as ep
from alife.experiments import evaluate_transfer_choice as transfer
from alife.experiments.archive import load, save
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable

p = ep.p
b = e.b
SEEDS = p.SEEDS
ROOT = Path("results/prospecting/cohorts")
OUT = Path("runs/mobile-trials")
BOOT = 182201
STAGES = {
    "start": ("smooth", "rough"),
    "smooth": ("smooth", "smooth"),
    "stop": ("rough", "smooth"),
    "rough": ("rough", "rough"),
}
SCALES = {"rise_half": 0.5, "fixed_half": 0.5, "rise_double": 2.0, "fixed_double": 2.0}
CONTROLS = ("chance", "values", "rough", "smooth")
ARMS = (*ep.COHORTS, *SCALES, "constant", *CONTROLS)
NAMES = ("probability", "used", "food", "distance")


@dataclass(frozen=True)
class Design:
    batch: int = 1024
    half: int = 32
    window: int = 8
    check: int = 12
    duration: int = 32
    unit: float = 0.03

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.batch, self.half, self.window, self.check, self.duration)
            )
            or self.batch % len(b.a.SEEDS)
            or max(self.window, self.check) > self.half
            or not 0 < self.unit < float("inf")
        ):
            raise ValueError("Use complete banks, intervals, tests and positive scale")

    def batches(self, evo):
        total = evo.worlds * evo.population
        if total % self.batch or evo.population % len(b.a.SEEDS):
            raise ValueError("Balance all banks across complete populations")
        return total // self.batch

    def course(self, arm):
        scale = SCALES.get(arm, 1.0)
        return e.Course(
            worlds=self.batch,
            pre=self.half,
            post=self.half,
            window=self.window,
            settings=b.Settings(duration=self.duration, unit=self.unit / scale),
        )


DEFAULT = Design()


def source_name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown choice rule")
    if arm in CONTROLS:
        return None
    return "rise" if arm == "constant" else arm.split("_")[0]


def cohort(root, seed, arm, evo=p.DEFAULT):
    source = source_name(arm)
    if source is None:
        return None, None
    path = root / f"{source}-{seed}.json.gz"
    if source == "founders":
        synapses = p.original(root, seed, evo, "cpu", reuse=True, reproduce=False)
    else:
        synapses = p.validate(load(path)["cohort"], source, seed, evo)
    return (
        {k: v.flatten(0, 1).unsqueeze(1) for k, v in synapses.items()},
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def make_bank(motors, arm, design):
    if motors.shape[:2] != (len(b.a.SEEDS), 2):
        raise ValueError("Use every paired motor bank")
    if arm in e.TYPES:
        ix = e.TYPES.index(arm)
        motors = motors[:, ix : ix + 1].expand_as(motors)
    return motors.repeat(design.batch // len(motors), 1, 1)


def engines(bank, genes, arm, design, evo):
    course = design.course(arm)
    genome = None
    if source_name(arm) is not None:
        selector, law = evo.parts()
        genome = FounderGenome(law, genes)
        if arm == "constant":
            selector = transfer.UniformMeal(selector)
    else:
        selector = transfer.selector({}, arm, 2, course)
    return {
        name: b.build(
            bank, track, cfg=course.settings, selector=selector, selector_genome=genome
        )
        for name, track in b.a.TRACKS.items()
    }


class Branches:
    """Hold engines fixed while loading a new batch of synapses at each start."""

    def __init__(self, arm, motors, genes, design=DEFAULT, evo=p.DEFAULT, *, capture=0):
        self.design = design
        self.arm = arm
        self.course = design.course(arm)
        self.device = motors.device
        self.batches = design.batches(evo)
        self.genes = genes
        if (genes is None) != (source_name(arm) is None) or (
            genes is not None
            and any(
                x.shape[:2] != (design.batch * self.batches, 1) for x in genes.values()
            )
        ):
            raise ValueError(
                "Supply exactly one circuit per subject for inherited rules"
            )
        bank = make_bank(motors, arm, design)
        self.engines = engines(bank, self.rows(0), arm, design, evo)
        self.ops = {
            k: Segment(sim, e.measure, capture=capture)
            for k, sim in self.engines.items()
        }
        engine = self.engines["rough"]
        self.requests = signature(engine, engine.start(design.batch))

    def rows(self, i):
        if self.genes is None:
            return None
        size = self.design.batch
        return {
            k: v.narrow(0, i * size, size).to(self.device)
            for k, v in self.genes.items()
        }

    def start(self, i, key):
        engine = self.engines["rough"]
        state = engine.start(self.design.batch, seed=key)
        if self.genes is not None:
            group = state.groups[b.GROUP]
            # The inherited circuit always starts with blank activity for every genome.
            genes = {
                **group.genes,
                **{"selector." + k: v for k, v in self.rows(i).items()},
            }
            state = replace(state, groups={b.GROUP: replace(group, genes=genes)})
        return state

    def run(self, i, seed):
        if not 0 <= i < self.batches:
            raise ValueError("Batch outside this cohort")
        key = (seed << 32) + 1 + i
        steps = self.design.duration * self.design.half
        state = self.start(i, key)
        draws = DrawTable(2 * steps, state.device, key, self.requests)
        result = {}
        for initial in e.TYPES:
            middle, past = self.ops[initial](state, draws, steps)
            for stage, (first, second) in STAGES.items():
                if first != initial:
                    continue
                _, future = self.ops[second](middle, draws, steps)
                samples = torch.cat([past, future])
                learns = self.arm not in ("chance", *e.TYPES)
                if samples[0, :, 4].any() or (not learns and samples[..., 4].any()):
                    raise ValueError("Feedback without an eligible choice")
                raw = e.reduce_steps(
                    samples,
                    draws.series[e.DRAW],
                    self.course,
                    learn=learns,
                    fixed=self.arm if self.arm in e.TYPES else None,
                )
                result[stage] = torch.stack(
                    (
                        raw[..., 0],
                        raw[..., 1],
                        raw[..., 2] * self.design.duration,
                        raw[..., 3],
                    ),
                    -1,
                )
        verify(result, self.arm, self.design)
        return result


def verify(result, arm, design):
    h = design.half
    for switched, steady in (("start", "smooth"), ("stop", "rough")):
        a, before = result[switched], result[steady]
        if (
            not torch.equal(a[:h], before[:h])
            or not torch.equal(a[h, :, :2], before[h, :, :2])
            or (arm not in e.TYPES and not a[0, :, 0].eq(0.5).all())
            or not torch.equal(a[0, :, :2], result["start"][0, :, :2])
        ):
            raise ValueError(
                "Changed prefix or new information before the first movement"
            )


OUTCOMES = (
    "past",
    "future",
    "prior_use",
    "late_use",
    "try_rough",
    "try_smooth",
    "distance",
)


def record(values, design, evo):
    """Retain time courses by population and endpoints by population and motor."""
    n = len(b.a.SEEDS)
    rows = values.double().cpu().unflatten(1, (evo.worlds, evo.population // n, n))
    h, w, c = design.half, design.window, design.check
    _, used, food, distance = rows.unbind(-1)
    metrics = torch.stack(
        (
            food[:h].sum(0),
            food[h:].sum(0),
            used[h - w : h].mean(0),
            used[-w:].mean(0),
            used[h : h + c].amax(0),
            1 - used[h : h + c].amin(0),
            distance.sum(0),
        ),
        -1,
    )
    return {"curve": rows.mean((2, 3)).tolist(), "banks": metrics.mean(1).tolist()}


@torch.inference_mode()
def evaluate(
    arm,
    seed,
    motors,
    genes,
    design=DEFAULT,
    evo=p.DEFAULT,
    *,
    capture=0,
    verbose=False,
    observe=None,
):
    runner = Branches(arm, motors, genes, design, evo, capture=capture)
    rows = []
    for i in range(runner.batches):
        results = runner.run(i, seed)
        rows.append({name: x.cpu() for name, x in results.items()})
        if observe is not None:
            observe(rows[-1])
        if verbose:
            print("batch", i + 1, "of", runner.batches, seed, arm, flush=True)
    return {
        name: record(torch.cat([v[name] for v in rows], 1), design, evo)
        for name in STAGES
    }


def inspect(data, arm, design, evo):
    n = len(b.a.SEEDS)
    if set(data) != set(STAGES) or arm not in ARMS:
        raise ValueError("Incomplete transfer conditions")
    curves, cells = {}, {}
    h, w = design.half, design.window
    for name, row in data.items():
        curve = torch.tensor(row["curve"], dtype=torch.float64)
        banks = torch.tensor(row["banks"], dtype=torch.float64)
        if (
            curve.shape != (2 * h, evo.worlds, len(NAMES))
            or not curve.isfinite().all()
            or banks.shape != (evo.worlds, n, len(OUTCOMES))
            or not banks.isfinite().all()
            or curve.min() < 0
            or banks.min() < 0
            or curve[..., :2].max() > 1
            or curve[..., 2].max() > b.a.COVER.rate * design.duration + 1e-5
            or banks[..., 2:6].max() > 1
            or banks[..., :2].max() > b.a.COVER.rate * design.duration * h + 1e-4
        ):
            raise ValueError("Invalid trajectory or motor totals")
        curves[name] = curve
        prob, used, food, distance = curve.unbind(-1)
        expected = torch.stack(
            (
                food[:h].sum(0),
                food[h:].sum(0),
                used[h - w : h].mean(0),
                used[-w:].mean(0),
                distance.sum(0),
            ),
            -1,
        )
        if not torch.allclose(
            banks.mean(1)[:, [0, 1, 2, 3, 6]], expected, rtol=0, atol=1e-9
        ):
            raise ValueError("Option and food summaries disagree")
        possible = [
            used * evo.population,
            banks[..., 4:6] * (evo.population // n),
            banks[..., 2:4] * (w * evo.population // n),
        ]
        if any((v - v.round()).abs().max() > 1e-7 for v in possible):
            raise ValueError("Nonintegral number of trials")
        if (
            (banks[..., 4:6].sum(-1) < 1 - 1e-10).any()
            or (banks[..., 4].mean(1) < used[h] - 1e-10).any()
            or (banks[..., 5].mean(1) < 1 - used[h] - 1e-10).any()
            or (arm == "chance" and not prob.eq(0.5).all())
            or (arm in e.TYPES and not curve[..., :2].eq(float(arm == "rough")).all())
        ):
            raise ValueError("Inconsistent trials or control behavior")
        for k, x in zip(OUTCOMES, banks.unbind(-1), strict=True):
            cells[f"{name}.{k}"] = x
        cells[name + ".total"] = banks[..., 0] + banks[..., 1]
    verify(curves, arm, design)
    for changed, stable in (("start", "smooth"), ("stop", "rough")):
        for k in ("past", "prior_use"):
            if not torch.equal(cells[changed + "." + k], cells[stable + "." + k]):
                raise ValueError("Altered motor-specific history before change")
        cells[f"{changed}.gain"] = (
            cells[changed + ".future"] - cells[stable + ".future"]
        )
    first = torch.stack([curves[k][0] for k in STAGES])
    return cells, first


def combine(data, design, evo):
    if set(data) != set(ARMS):
        raise ValueError("Need all transferred and comparison rules")
    combined = {}
    reference = None
    for arm in ARMS:
        cells, first = inspect(data[arm], arm, design, evo)
        if arm not in e.TYPES:
            if reference is not None and not torch.equal(first, reference):
                raise ValueError("A controller changed a matched initial bout")
            reference = first
        for k, x in cells.items():
            combined[f"{arm}.{k}"] = x
    return combined


def summarize(rows, *, repeats=32768):
    if set(rows) != set(SEEDS):
        raise ValueError("Use all blocks of selection histories")
    whole = {k: torch.stack([rows[s][k] for s in SEEDS]) for k in rows[SEEDS[0]]}
    summaries = {k: x.mean(-1).flatten()[:, None] for k, x in whole.items()}
    for k in STAGES:
        for what in ("future", "total"):
            a = "rough." + k + "." + what
            b_key = "smooth." + k + "." + what
            # Hindsight chooses one motor per pair and scenario across all starts.
            picked = (whole[a] - whole[b_key]).mean((0, 1)) >= 0
            best = torch.where(picked, whole[a], whole[b_key])
            key = f"best.{k}.{what}"
            whole[key] = best
            summaries[key] = best.mean(-1).flatten()[:, None]
    for control in (*ARMS[1:], "best"):
        for stage in STAGES:
            for k in (*OUTCOMES, "gain", "total"):
                suffix = f".{stage}.{k}"
                if control + suffix in summaries:
                    summaries["rise-" + control + suffix] = (
                        summaries["rise" + suffix] - summaries[control + suffix]
                    )
    for scale in ("half", "double"):
        for k in (
            "start.future",
            "start.gain",
            "start.try_rough",
            "smooth.future",
            "stop.future",
        ):
            summaries[f"scaled_{scale}.{k}"] = (
                summaries["rise_" + scale + "." + k]
                - summaries["fixed_" + scale + "." + k]
            )
    return {
        "seeds": list(SEEDS),
        "motors": list(b.a.SEEDS),
        "by_seed": {k: x.mean((1, 2)).tolist() for k, x in whole.items()},
        "by_motor": {k: x.mean((0, 1)).tolist() for k, x in whole.items()},
        "intervals": paired_curves(summaries, seed=BOOT, repeats=repeats),
    }


def study(
    out=OUT,
    *,
    root=ROOT,
    source=b.SOURCE,
    seeds=SEEDS,
    arms=ARMS,
    design=DEFAULT,
    evo=p.DEFAULT,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or not arms
        or len(set(arms)) != len(arms)
        or set(arms) - set(ARMS)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Choose distinct blocks, rules and a single operating mode")
    design.batches(evo)
    motors = torch.stack([b.bank(s, source) for s in b.a.SEEDS])
    rows = {}
    for seed in seeds:
        test = 182101 + SEEDS.index(seed)
        outcomes = {}
        for arm in arms:
            t = monotonic()
            genes, checksum = cohort(root, seed, arm, evo)
            settings = {
                "design": asdict(design),
                "evolution": asdict(evo),
                "seed": seed,
                "test": test,
                "arm": arm,
                "source": checksum,
                "motors": motors.tolist(),
                "tracks": {k: asdict(v) for k, v in b.a.TRACKS.items()},
                "ground": asdict(b.a.GROUND),
                "cover": asdict(b.a.COVER),
                "curves": list(NAMES),
                "banks": list(OUTCOMES),
            }
            path = out / f"{arm}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                if saved["settings"] != settings:
                    raise ValueError("Conditions or weights changed")
                data = saved["outcomes"]
            if not reuse or reproduce:
                result = evaluate(
                    arm,
                    test,
                    motors.to(device),
                    genes,
                    design,
                    evo,
                    capture=capture,
                    verbose=True,
                )
                if reproduce and result != data:
                    raise ValueError("Mobile outcomes changed")
                data = result
            summary, _ = inspect(data, arm, design, evo)
            outcomes[arm] = data
            if not reuse:
                save(
                    path,
                    {
                        "settings": settings,
                        "outcomes": data,
                        "capture": capture,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
            print(
                "verified",
                seed,
                arm,
                *[
                    f"{k}={summary[k].mean().item():.5f}"
                    for k in (
                        "start.future",
                        "start.try_rough",
                        "smooth.future",
                        "stop.future",
                        "rough.future",
                    )
                ],
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
        if set(arms) == set(ARMS):
            rows[seed] = combine(outcomes, design, evo)
    if set(rows) == set(SEEDS):
        result = summarize(rows, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Cross-body contrasts changed")
        else:
            save(path, result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=b.SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

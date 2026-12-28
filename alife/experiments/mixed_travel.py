"""Compete for food and local births under pursuit with different inherited eyes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Engine, Organism
from alife.experiments import evaluate_pressures as e
from alife.experiments import succession as s
from alife.experiments.archive import load, save
from alife.habitats.foraging import Foraging, Risks
from alife.habitats.succession import AgingGrazer, BreedingSurface, ThresholdEye

p = e.p
DESIGN = s.Design(worlds=128, seed=179101, schedule=(96, 192, 384, 768))
OUT = Path("runs/mixed-travel")
BOOT = 179201
STAGES = ("lethal", "harmless")
EXTRA = ("captured", "starved", "close", "aligned")
NEAR = 0.35
AGREEMENT = 0.90


@dataclass(frozen=True)
class Match:
    n: int
    masked: bool = False
    swap: bool = False

    def count(self, life):
        return life.founders - self.n if self.swap else self.n


def matches(life=s.LIFE):
    if life.founders < 4 or life.founders % 2:
        raise ValueError("Use an even number of founders, at least four")
    half = life.founders // 2
    return {
        "adapted": Match(half),
        "swap_adapted": Match(half, swap=True),
        "masked": Match(half, masked=True),
        "swap_masked": Match(half, masked=True, swap=True),
        "rare": Match(1),
        "common": Match(1, swap=True),
        "all_ordinary": Match(life.founders),
        "all_adapted": Match(0),
    }


def build(
    weights,
    hunter,
    match,
    stage,
    *,
    device="cpu",
    life=s.LIFE,
    arena=p.ARENA,
    ground=p.g.GROUND,
    cover=p.g.LAYER,
):
    ordinary = weights["both"]
    opponent = ordinary if match.masked else weights["occluded"]
    return pair(
        (ordinary, True),
        (opponent, False),
        hunter,
        match.n,
        stage,
        swap=match.swap,
        device=device,
        life=life,
        arena=arena,
        ground=ground,
        cover=cover,
    )


def pair(
    marked,
    others,
    hunter,
    n,
    stage,
    *,
    swap=False,
    device="cpu",
    life=s.LIFE,
    arena=p.ARENA,
    ground=p.g.GROUND,
    cover=p.g.LAYER,
):
    """Assign two (steering, sensitivity) pairs independently of the census mark."""
    dimensions = p.g.policy(arena).dimensions
    if any(
        w.shape != (dimensions,) or not w.isfinite().all() or type(eye) is not bool
        for w, eye in (marked, others)
    ):
        raise ValueError("Expected complete steering networks and optical settings")
    genes = s.Lineages(marked, others, n, life, swap=swap)
    return population(
        genes,
        hunter,
        stage,
        device=device,
        life=life,
        arena=arena,
        ground=ground,
        cover=cover,
    )


def population(
    genes,
    hunter,
    stage,
    *,
    device="cpu",
    life=s.LIFE,
    arena=p.ARENA,
    ground=p.g.GROUND,
    cover=p.g.LAYER,
):
    """Expose the same physical life cycle to different inheritance mechanisms."""
    if stage not in STAGES:
        raise ValueError("Unknown contact consequence")
    cfg = replace(arena, count=life.capacity)
    motor = p.g.policy(cfg)
    predator = p.AngularPolicy(cfg.rays)
    if hunter.shape != (predator.dimensions,) or not hunter.isfinite().all():
        raise ValueError("Expected a complete hunter steering network")
    groups = {
        e.GROUP: Organism(
            life.capacity,
            ThresholdEye(cfg, ground),
            motor,
            AgingGrazer(cfg, ground, life),
            genes,
        ),
        "hunter": Organism(
            1,
            p.Panorama(cfg.box, p.circle(cfg.rays), cfg.detection),
            predator,
            p.HeadingBody(p.hunter_body(cfg), material=0.86),
            p.CohortGenome(hunter[None]),
        ),
    }
    world = Foraging(cfg, ground, cover, Risks(capture=stage == "lethal"))
    return Engine(BreedingSurface(world, life), groups).to(device)


def neighbors(cohort, box):
    """Nearest living peer before action, with no response at infinite distance."""
    b = cohort.body
    alive = cohort.alive
    points = b["position"]
    delta = box.displacement(points[:, :, None, :] - points[:, None, :, :])
    distance = delta.square().sum(-1)
    other = ~torch.eye(points.shape[1], device=points.device, dtype=torch.bool)
    nearest, index = distance.masked_fill(~(alive[:, None, :] & other), torch.inf).min(
        -1
    )
    close = alive & (nearest < NEAR**2)
    heading = b["heading"]
    aligned = close & ((heading - heading.gather(1, index)).cos() > AGREEMENT)
    return close, aligned


@torch.inference_mode()
def measure(engine, design, seed):
    life = engine.habitat.life
    capture = engine.habitat.habitat.risks.capture
    device = next(engine.buffers()).device
    totals = torch.zeros(design.worlds, 2, len(EXTRA), dtype=torch.long, device=device)
    invalid = torch.zeros((), dtype=torch.bool, device=device)
    history = []
    labels = []

    def observe(tick, state, step):
        before = state.groups[e.GROUP]
        if tick == 1:
            labels.append(before.genes["label"][:, : life.founders])
        record = step.records[e.GROUP]
        f = record.events
        deaths = torch.stack((f["captured"], f["starved"], f["expired"]), -1)
        invalid.logical_or_((deaths.sum(-1) != record.died.long()).any())
        invalid.logical_or_((f["captured"] != (f["caught"] & capture)).any())
        invalid.logical_or_(
            (f["caught"].sum(1) != step.state.fields["attempt"].long()).any()
        )
        close, aligned = neighbors(before, engine.habitat.cfg.box)
        totals.add_(
            s.by_label([f["captured"], f["starved"], close, aligned], s.groups(before))
        )
        if tick in design.schedule:
            history.append(totals.clone())

    census = s.census(engine, design, seed, observe=observe)
    if invalid:
        raise ValueError("Each death must have one cause and agree with hunter contact")
    return {
        "lineages": census,
        "founders": labels[0].tolist(),
        "events": torch.stack(history).tolist(),
    }


def inspect(data, design, life, stage, match, *, ground=p.g.GROUND):
    if set(data) != {"founders", "lineages", "events"} or stage not in STAGES:
        raise ValueError("Unknown assignment or measurements")
    census = data["lineages"]
    scores = s.inspect(census, design, life, ground, limited=False)
    labels = torch.tensor(data["founders"])
    events = torch.tensor(data["events"], dtype=torch.float64)
    n = match.count(life)
    if (
        labels.shape != (design.worlds, life.founders)
        or labels.dtype != torch.bool
        or not labels.sum(1).eq(n).all()
        or not torch.tensor(census["initial"]["count"])[:, 0].eq(n).all()
        or events.shape != (len(design.schedule), design.worlds, 2, len(EXTRA))
        or not events.isfinite().all()
        or (events < 0).any()
        or (events != events.round()).any()
        or (events.diff(dim=0) < 0).any()
    ):
        raise ValueError("Changed founder assignment or invalid event counts")
    h = {k: torch.tensor(v, dtype=torch.float64) for k, v in census["history"].items()}
    captured, starved, close, aligned = events.unbind(-1)
    ticks = h["body_ticks"]
    if (
        not torch.equal(captured + starved + h["expired"], h["deaths"])
        or (stage == "harmless" and captured.any())
        or (close > ticks).any()
        or (aligned > close).any()
        or (ticks.sum(-1) <= 0).any()
        or (ticks < torch.tensor([n, life.founders - n])).any()
        or (n == 0 and ticks[..., 0].any())
        or (n == life.founders and ticks[..., 1].any())
    ):
        raise ValueError("Inconsistent causes, time lived or neighboring bodies")
    share = ticks[..., 0] / ticks.sum(-1)
    scores["share"] = share.mean(1).tolist()
    scores["change"] = (share - n / life.founders).mean(1).tolist()
    for j, group in enumerate(("tag", "other")):
        for i, name in enumerate(EXTRA):
            values = events[..., j, i]
            scores[group + "_" + name] = values.mean(1).tolist()
            if (n, life.founders - n)[j]:
                scores[group + "_" + name + "_rate"] = (
                    values.sum(1) / ticks[..., j].sum(1)
                ).tolist()
    return scores


def summarize_fit(rows, design=DESIGN, life=s.LIFE, ground=p.g.GROUND):
    assignments = matches(life)
    if set(rows) != set(STAGES):
        raise ValueError("Test both capture consequences")
    result = {}
    for stage in STAGES:
        trials = rows[stage]
        if set(trials) != set(assignments):
            raise ValueError("Incomplete competition conditions")
        measurements = {}
        for name, match in assignments.items():
            row = trials[name]
            measurements[name] = inspect(row, design, life, stage, match, ground=ground)
            if row["founders"] != rows[STAGES[0]][name]["founders"]:
                raise ValueError("Changed founding labels across environments")
        equal = torch.tensor(trials["adapted"]["founders"])
        rare = torch.tensor(trials["rare"]["founders"])
        if (
            not torch.equal(equal, torch.tensor(trials["masked"]["founders"]))
            or not torch.equal(~equal, torch.tensor(trials["swap_adapted"]["founders"]))
            or not torch.equal(~equal, torch.tensor(trials["swap_masked"]["founders"]))
            or not torch.equal(~rare, torch.tensor(trials["common"]["founders"]))
            or (rare & ~equal).any()
        ):
            raise ValueError("Expected matched and complementary founder assignments")
        for arm, totals in measurements.items():
            if arm.startswith("swap_"):
                continue
            for k, v in totals.items():
                if arm in ("adapted", "masked"):
                    other = measurements["swap_" + arm][k]
                    v = [(a + b) * 0.5 for a, b in zip(v, other, strict=True)]
                result[f"{stage}.{arm}.{k}"] = v
    return result


def summarize(fits, design=DESIGN, *, repeats=32768):
    if set(fits) != set(p.SEEDS):
        raise ValueError("Need all searches")
    data = {
        k: torch.tensor([fits[seed][k] for seed in p.SEEDS[1:]], dtype=torch.float64)
        for k in fits[p.SEEDS[0]]
    }
    estimates = {}
    for arm in ("adapted", "masked", "rare", "common"):
        for stage in STAGES:
            key = f"{stage}.{arm}.change"
            estimates[key] = data[key]
            for metric in (
                "aligned_rate",
                "close_rate",
                "captured_rate",
                "starved_rate",
                "births",
                "body_ticks",
            ):
                prefix = f"{stage}.{arm}."
                estimates[prefix + metric + ".difference"] = (
                    data[prefix + "tag_" + metric] - data[prefix + "other_" + metric]
                )
        estimates[arm + ".capture_effect"] = (
            data["lethal." + arm + ".share"] - data["harmless." + arm + ".share"]
        )
    for stage in STAGES:
        estimates[stage + ".mask_contrast"] = (
            data[stage + ".masked.share"] - data[stage + ".adapted.share"]
        )
        for metric in ("duration", "body_ticks", "births", "active"):
            estimates[stage + ".alone." + metric] = (
                data[stage + ".all_ordinary." + metric]
                - data[stage + ".all_adapted." + metric]
            )
    data.update(estimates)
    return {
        "seeds": list(p.SEEDS),
        "followup": list(p.SEEDS[1:]),
        "later": list(p.SEEDS[-3:]),
        "ticks": list(design.schedule),
        "fits": {str(s): fits[s] for s in p.SEEDS},
        "means": {k: v.mean(0).tolist() for k, v in data.items()},
        "last_three": {k: v[-3:].mean(0).tolist() for k, v in data.items()},
        "intervals": paired_curves(estimates, seed=BOOT, repeats=repeats),
    }


def study(
    out=OUT,
    *,
    root=e.FITS,
    source=p.SOURCE,
    seeds=p.SEEDS,
    device="cpu",
    resume=False,
    reproduce=False,
    audit=False,
    design=DESIGN,
    life=s.LIFE,
    ground=p.g.GROUND,
    repeats=32768,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(p.SEEDS)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Choose distinct fitted controllers and a single mode")
    fits = {}
    for seed in seeds:
        weights, targets, hashes = e.controllers(seed, root, source)
        index = design.seed + p.SEEDS.index(seed)
        hunter = targets["short"]
        rows = {}
        for stage in STAGES:
            rows[stage] = {}
            for name, trial in matches(life).items():
                start = monotonic()
                meta = {
                    "policy": seed,
                    "seed": index,
                    "stage": stage,
                    "assignment": name,
                    "founders": asdict(trial),
                    "life": asdict(life),
                    "schedule": list(design.schedule),
                    "worlds": design.worlds,
                    "arena": asdict(replace(p.ARENA, count=life.capacity)),
                    "ground": asdict(ground),
                    "cover": asdict(p.g.LAYER),
                    "hunter": hunter.tolist(),
                    "networks": {key: hashes[key] for key in ("both", "occluded")},
                    "events": list(EXTRA),
                    "near": NEAR,
                    "agreement": AGREEMENT,
                }
                path = out / f"{stage}-{name}-{seed}.json.gz"
                reuse = audit or reproduce or (resume and path.exists())
                if reuse:
                    saved = load(path)
                    if saved["settings"] != meta:
                        raise ValueError("Changed controller or conditions")
                    data = saved["results"]
                if not reuse or reproduce:
                    sim = build(
                        weights,
                        hunter,
                        trial,
                        stage,
                        device=device,
                        life=life,
                        ground=ground,
                    )
                    measured = measure(sim, design, index)
                    if reproduce and data != measured:
                        raise ValueError("Competitive trajectories changed")
                    data = measured
                stats = inspect(data, design, life, stage, trial, ground=ground)
                rows[stage][name] = data
                if not reuse:
                    save(
                        path,
                        {
                            "settings": meta,
                            "results": data,
                            "torch": str(torch.__version__),
                            "device": str(device),
                        },
                    )
                print(
                    seed,
                    stage,
                    name,
                    *(
                        f"{key}={stats[key][-1]:.5f}"
                        for key in (
                            "share",
                            "active",
                            "duration",
                            "births",
                            "body_ticks",
                        )
                    ),
                    "seconds",
                    round(monotonic() - start, 1),
                    flush=True,
                )
        fits[seed] = summarize_fit(rows, design, life, ground)
        print(
            "matched",
            seed,
            *(
                f"{arm}={fits[seed]['lethal.' + arm + '.share'][-1]:.5f}"
                for arm in ("adapted", "masked", "rare", "common")
            ),
            flush=True,
        )
    if tuple(seeds) == p.SEEDS:
        report = summarize(fits, design, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Changed competition estimates")
        else:
            save(path, report)
        return report
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=e.FITS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=p.SOURCE)
    parser.add_argument("--seeds", nargs="+", type=int, default=p.SEEDS)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    for name in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

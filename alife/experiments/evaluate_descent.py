"""Compare descendants with ancestral and unrelated networks at fixed density."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream, gather
from alife.experiments import descent as d
from alife.experiments import evaluate_pressures as e
from alife.experiments.archive import load, save

OUT = Path("runs/turnover/garden")
CASES = ("descendants", "random", "ancestral", "start", "switch")
MOTION = (
    "joint",
    "joint_connected",
    "aligned",
    "close",
    "moving",
    "connected",
    "polarization",
    "nearest_distance",
    "translation",
    "longest",
    "any_joint",
)
SURVIVAL = ("ticks", "survivors", "captured", "starved", "received")
METRICS = (*MOTION, *SURVIVAL)


@dataclass(frozen=True)
class Tests:
    replicas: int = 4
    order: int = 183301
    seed: int = 183401
    steps: int = 192
    start: int = 96
    window: int = 16

    def config(self, design, seed):
        if self.replicas < 1:
            raise ValueError("Use at least one common trial per population")
        return replace(
            e.BASE,
            worlds=self.replicas * design.worlds,
            seed=self.seed + d.SEEDS.index(seed),
            steps=self.steps,
            start=self.start,
            window=self.window,
        )


TESTS = Tests()


def samples(arm, founders, data, order, *, design=d.DESIGN, life=d.t.s.LIFE):
    """Take one balanced sample per census. Empty worlds never supply a sample."""
    if life.founders != e.p.ARENA.count or founders.shape != (
        design.worlds,
        life.founders,
        *d.t.SYNAPSES.shape,
    ):
        raise ValueError("Use the original number of small bodies in the common test")
    family, values = d.cohort(data, design, life)
    alive = family.ge(0)
    size = alive.sum(1)
    priority = RandomStream(order, "cpu", "survivors").uniform(
        *family.shape, dtype=torch.float64
    )
    shuffled = priority.masked_fill(~alive, 2).argsort(dim=1)
    rank = torch.arange(life.founders)[None, :] % size.clamp_min(1)[:, None]
    index = shuffled.gather(1, rank)
    labels = family.gather(1, index)
    represented = labels.clamp_min(0)
    random = d.t.Steering().founders(
        Layout(design.worlds, life.founders, torch.device("cpu")),
        RandomStream(order, "cpu", "reference"),
    )["steering"]
    current = gather(values, index)
    ancestral = gather(founders, represented)
    active = size > 0
    if not labels.ge(0).eq(active[:, None]).all():
        raise ValueError("Bad survivor sample")
    if arm == "standing" and not torch.equal(current[active], ancestral[active]):
        raise ValueError("A clonal family lost its ancestral weights")
    # Keep the same number of physical starts in all treatments so that
    # missing populations do not shift the random stream of later worlds.
    # Rows for unused starts are removed from the measured trajectories.
    networks = {
        "descendants": current,
        "random": gather(random, represented),
        "ancestral": ancestral,
        "start": founders,
        "switch": current,
    }
    return active, index.masked_fill(~active[:, None], -1), networks


def select_rows(data, rows):
    if isinstance(data, dict):
        return {k: select_rows(v, rows) for k, v in data.items()}
    return [data[i] for i in rows]


@torch.inference_mode()
def assay(values, active, hunter, sighted, cfg, ground, device):
    if not active.any():
        return None
    replicas, rest = divmod(cfg.worlds, len(active))
    if replicas < 1 or rest:
        raise ValueError("Use the same number of common trials per population")
    w = values.repeat_interleave(replicas, 0).to(device)
    opts = {"ground": ground, "eye": "intact" if sighted else "occluded"}
    arena = replace(e.p.ARENA, projection_steps=cfg.corrections)
    group = e.p.g.build(w, arena=replace(arena, threat=False, lethal=False), **opts)
    chase = e.p.build(w, hunter[None].to(device), arena=arena, **opts)
    keep = active.repeat_interleave(replicas).nonzero().flatten().tolist()
    return select_rows(
        {"motion": e.movement(group, cfg), "survival": e.survival(chase, cfg)}, keep
    )


def trial_means(record, cfg, populations, *, ground=d.GROUND):
    """Reduce repeated movement and survival trials within each source world."""
    if not isinstance(record, dict) or set(record) != {"motion", "survival"}:
        raise ValueError("Missing trial for a surviving group")
    if populations < 1 or cfg.worlds % populations:
        raise ValueError("Need equal numbers of trials from each population")
    travel, _ = e.inspect_movement(record["motion"], cfg)
    survival, _ = e.inspect_survival(record["survival"], cfg, ground=ground)
    raw = {**travel, **survival}
    return {k: raw[k].reshape(populations, -1).mean(1) for k in METRICS}


def inspect(rows, active, arm, cfg, ground=d.GROUND):
    if (
        set(rows) != set(CASES)
        or active.dtype != torch.bool
        or active.ndim != 1
        or not len(active)
        or cfg.worlds % len(active)
    ):
        raise ValueError("Use every case and a binary occupancy mask")
    n = int(active.sum())
    fraction = n / len(active)
    records = {}
    if arm == "standing" and rows["descendants"] != rows["ancestral"]:
        raise ValueError("Clonal descendants must reproduce the ancestral trial")
    for name, record in rows.items():
        if not n:
            if record is not None:
                raise ValueError("No measurements are possible after total extinction")
            vals = dict.fromkeys(METRICS, 0.0)
        else:
            matched = replace(cfg, worlds=n * (cfg.worlds // len(active)))
            means = trial_means(record, matched, n, ground=ground)
            vals = {k: v.mean().item() for k, v in means.items()}
        for metric, v in vals.items():
            records[name + "." + metric] = v
    for name in CASES[1:]:
        for metric in METRICS:
            records["vs_" + name + "." + metric] = (
                records["descendants." + metric] - records[name + "." + metric]
            )
    return {
        "occupied": n,
        "living": records if n else None,
        "all": {k: v * fraction for k, v in records.items()},
    }


def summarize(fits, *, repeats=32768):
    if set(fits) != set(d.SEEDS) or any(set(v) != set(d.ARMS) for v in fits.values()):
        raise ValueError("Include each hunter and descent condition")
    keys = fits[d.SEEDS[0]]["mutable"]["all"]
    outcomes = {}
    for mode in ("all", "living"):
        for arm in d.ARMS:
            cells = [fits[s][arm][mode] for s in d.SEEDS[1:]]
            if any(row is None for row in cells):
                continue
            for key in keys:
                outcomes[f"{mode}.{arm}.{key}"] = torch.tensor(
                    [[x[key]] for x in cells], dtype=torch.float64
                )
        for arm in tuple(d.ARMS)[1:]:
            for case in ("descendants", "vs_random", "vs_ancestral", "vs_switch"):
                for metric in ("joint", "joint_connected", "ticks"):
                    name = f"{case}.{metric}"
                    a = f"{mode}.mutable.{name}"
                    b = f"{mode}.{arm}.{name}"
                    if a in outcomes and b in outcomes:
                        outcomes[f"{mode}.mutable-{arm}.{name}"] = (
                            outcomes[a] - outcomes[b]
                        )
    return {
        "seeds": list(d.SEEDS),
        "cases": list(CASES),
        "fits": {str(k): fits[k] for k in d.SEEDS},
        "intervals": paired_curves(outcomes, seed=d.BOOT, repeats=repeats),
    }


def trial(
    seed,
    arm,
    out,
    *,
    root=d.OUT,
    source=e.p.SOURCE,
    design=d.DESIGN,
    life=d.t.s.LIFE,
    ground=d.GROUND,
    block=d.t.BLOCK,
    tests=TESTS,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Choose one study mode")
    founders, record, _ = d.trial(
        seed,
        arm,
        root,
        source=source,
        design=design,
        life=life,
        ground=ground,
        block=block,
        audit=True,
    )
    order = tests.order + d.SEEDS.index(seed)
    active, index, networks = samples(
        arm, founders, record, order, design=design, life=life
    )
    cfg = tests.config(design, seed)
    hunter = e.p.opponent(seed, source)
    sighted = d.ARMS[arm].sighted
    base = root / f"{arm}-{seed}.json.gz"
    meta = {
        "descent": hashlib.sha256(base.read_bytes()).hexdigest(),
        "order": order,
        "slots": index.tolist(),
        "physical": asdict(cfg),
        "tests": asdict(tests),
        "ground": asdict(ground),
        "hunter": hunter.tolist(),
        "sighted": sighted,
        "cases": list(CASES),
        "arm": arm,
    }
    path = out / base.name
    read = audit or reproduce or (resume and path.exists())
    if read:
        saved = load(path)
        if saved["settings"] != meta:
            raise ValueError(
                "Different source population, sample order or test conditions"
            )
        rows = saved["results"]
    if not read or reproduce:
        current = {}
        for name in CASES:
            start = monotonic()
            optical = not sighted if name == "switch" else sighted
            current[name] = assay(
                networks[name], active, hunter, optical, cfg, ground, device
            )
            if reproduce and rows[name] != current[name]:
                raise ValueError("Replayed descendant measurements changed")
            print(seed, arm, name, "seconds", round(monotonic() - start, 1), flush=True)
        rows = current
    result = inspect(rows, active, arm, cfg, ground)
    if not read:
        save(
            path,
            {
                "settings": meta,
                "results": rows,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return result


def study(out=OUT, *, seeds=d.SEEDS, arms=tuple(d.ARMS), repeats=32768, **kwargs):
    if any(
        not keys or len(set(keys)) != len(keys) or set(keys) - set(valid)
        for keys, valid in ((seeds, d.SEEDS), (arms, d.ARMS))
    ):
        raise ValueError("Use unique supported hunters and inheritance settings")
    fits = {}
    for seed in seeds:
        fits[seed] = {}
        for arm in arms:
            row = trial(seed, arm, out, **kwargs)
            fits[seed][arm] = row
            print(
                "verified",
                seed,
                arm,
                row["occupied"],
                *[
                    f"{k}={row['all'][k]:.5f}"
                    for k in (
                        "descendants.joint",
                        "vs_random.joint",
                        "vs_ancestral.joint",
                        "vs_random.ticks",
                    )
                ],
                flush=True,
            )
    if set(seeds) == set(d.SEEDS) and set(arms) == set(d.ARMS):
        result = summarize(fits, repeats=repeats)
        path = out / "summary.json"
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != result:
                raise ValueError("Descendant estimates changed")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=d.OUT)
    parser.add_argument("--source", type=Path, default=e.p.SOURCE)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS
    )
    parser.add_argument("--arms", nargs="+", choices=d.ARMS, default=tuple(d.ARMS))
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    for action in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + action, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

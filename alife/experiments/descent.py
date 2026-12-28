"""Follow local births without ranking controllers or resetting depleted worlds."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import turnover as t
from alife.experiments.archive import load, save

OUT = Path("runs/turnover/descent")
GROUP = t.GROUP
SEEDS = t.p.SEEDS
BOOT = 183201
GROUND = replace(t.p.g.GROUND, cost=0.018)
DESIGN = t.s.Design(128, 183101, (256, 512, 1024, 2048, 4096, 8192))


@dataclass(frozen=True)
class Condition:
    inheritance: str = "mutable"
    sighted: bool = True
    stage: str = "lethal"


ARMS = {
    "mutable": Condition(),
    "standing": Condition(inheritance="standing"),
    "redraw": Condition(inheritance="redraw"),
    "masked": Condition(sighted=False),
    "harmless": Condition(stage="harmless"),
}
COUNTS = (
    "births",
    "deaths",
    "eligible",
    "captured",
    "starved",
    "expired",
    "decisions",
    "duration",
    "full",
    "close",
    "aligned",
)
FLOWS = ("received", "lost", "discarded", "renewed", "nominal")
CURRENT = ("size", "families", "largest", "generation", "energy", "stock", "access")


def treatment(hunter, arm, *, life=t.s.LIFE, ground=GROUND, device="cpu"):
    setting = ARMS[arm]
    genes = t.Steering(setting.inheritance, sighted=setting.sighted)
    return t.m.population(
        genes, hunter, setting.stage, life=life, ground=ground, device=device
    )


def measure(sim):
    habitat = sim.habitat
    capture = habitat.habitat.risks.capture
    capacity = habitat.life.capacity

    def sample(before, step):
        pop = before.groups[GROUP]
        new = step.state.groups[GROUP]
        record = step.records[GROUP]
        event = record.events
        births, deaths, invalid = t.events(before, step).unbind(-1)
        causes = torch.stack([event[k] for k in ("captured", "starved", "expired")], -1)
        # Verify the family actually came from the identified parent, including
        # when a newborn occupies a slot just vacated by another family.
        by_id = (new.parent[:, :, None] == pop.uid[:, None, :]) & record.reproduced[
            :, None, :
        ]
        family = new.genes["family"][:, :, None] == pop.genes["family"][:, None, :]
        bad = (
            invalid.bool()
            | (causes.sum(-1) != record.died.long()).any(1)
            | (event["caught"].sum(1) != step.state.fields["attempt"].long())
            | (event["captured"] != (event["caught"] & capture)).any(1)
            | (record.newborn & ~(by_id & family).any(2)).any(1)
            | ((new.genes["sighted"] != new.body["sighted"]) & new.alive).any(1)
        )
        close, aligned = t.m.neighbors(pop, habitat.cfg.box)
        counts = torch.stack(
            [
                births,
                deaths,
                event["eligible"].sum(1),
                *causes.sum(1).unbind(-1),
                pop.size,
                new.size.gt(0),
                new.size.eq(capacity),
                close.sum(1),
                aligned.sum(1),
            ],
            -1,
        )
        stock = before.fields["surface"][..., 0]
        # Near full stock, a positive increment can round away on every
        # subsequent tick. Account for what was stored and keep both series.
        added = habitat.cover.replenish(stock).double() - stock.double()
        flows = torch.stack(
            [
                *[event[k].double().sum(1) for k in ("received", "loss", "discarded")],
                added.sum((1, 2)),
                ((1 - stock) * habitat.cover.refill).double().sum((1, 2)),
            ],
            -1,
        )
        return torch.cat([counts, flows, bad[:, None]], -1)

    return sample


def sizes(family, life):
    counts = torch.zeros(
        family.shape[0], life.founders, device=family.device, dtype=torch.long
    )
    counts.scatter_add_(1, family.clamp_min(0), family.ge(0).long())
    return counts.gt(0).sum(1), counts.amax(1)


def snapshot(state, life):
    pop = state.groups[GROUP]
    family = pop.genes["family"].masked_fill(~pop.alive, -1)
    surface = state.fields["surface"].double()
    return torch.stack(
        [
            pop.size,
            *sizes(family, life),
            pop.generation.amax(1),
            pop.body["energy"].double().sum(1),
            surface[..., 0].sum((1, 2)),
            surface[..., 1].mean((1, 2)),
        ],
        -1,
    )


@torch.inference_mode()
def run(sim, start, design, *, capture=0, block=t.BLOCK):
    life = sim.habitat.life
    seen = []
    for state, counts in t.rollout(
        sim, start, design.schedule, measure(sim), capture=capture, block=block
    ):
        seen.append(torch.cat([counts, snapshot(state, life)], -1))
    keys = (*COUNTS, *FLOWS, "invalid", *CURRENT)
    totals = dict(zip(keys, torch.stack(seen).cpu().unbind(-1), strict=True))
    if totals.pop("invalid").any():
        raise ValueError("Unaccounted death, reproduction or phenotype")
    pop = state.groups[GROUP]
    if not pop.next_id.eq(life.founders + totals["births"][-1].to(state.device)).all():
        raise ValueError("The number of identities must agree with births")
    return {
        "history": {
            k: (v if k in (*FLOWS, *CURRENT[4:]) else v.long()).tolist()
            for k, v in totals.items()
        },
        "family": pop.genes["family"].masked_fill(~pop.alive, -1).tolist(),
        "steering": pop.genes["steering"][pop.alive].tolist(),
    }


def cohort(data, design=DESIGN, life=t.s.LIFE):
    family = torch.tensor(data["family"])
    if (
        family.shape != (design.worlds, life.capacity)
        or family.dtype != torch.long
        or (family < -1).any()
        or (family >= life.founders).any()
    ):
        raise ValueError("Invalid final family assignments")
    w = torch.tensor(data["steering"], dtype=torch.float32)
    if len(data["steering"]) == 0:
        w = w.reshape(0, *t.SYNAPSES.shape)
    active = family >= 0
    if (
        w.shape != (int(active.sum()), *t.SYNAPSES.shape)
        or not w.isfinite().all()
        or (w.abs() > t.SYNAPSES.high).any()
    ):
        raise ValueError("Need a bounded network for each living individual")
    values = w.new_zeros((*family.shape, *t.SYNAPSES.shape))
    values[active] = w
    return family, values


def inspect(data, founders, arm, *, design=DESIGN, life=t.s.LIFE, ground=GROUND):
    h = {k: torch.tensor(v, dtype=torch.float64) for k, v in data["history"].items()}
    if (
        set(h) != set(COUNTS + FLOWS + CURRENT)
        or any(
            v.shape != (len(design.schedule), design.worlds)
            or not v.isfinite().all()
            or (v < -1e-7).any()
            for v in h.values()
        )
        or any(not h[k].eq(h[k].round()).all() for k in COUNTS + CURRENT[:4])
        or any((h[k].diff(dim=0) < -1e-6).any() for k in COUNTS + FLOWS)
    ):
        raise ValueError("Invalid census or decreasing cumulative counts")
    n = h["size"]
    clock = torch.tensor(design.schedule)[:, None]
    alive = n > 0
    if (
        not n.eq(life.founders + h["births"] - h["deaths"]).all()
        or not h["deaths"].eq(h["captured"] + h["starved"] + h["expired"]).all()
        or (arm == "harmless" and h["captured"].any())
        or (n > life.capacity).any()
        or (h["families"] > life.founders).any()
        or (h["families"].diff(dim=0) > 0).any()
        or (h["largest"] * h["families"] < n).any()
        or (h["largest"] > n).any()
        or (h["families"] > n).any()
        or (h["largest"] + h["families"] > n + 1).any()
        or (h["generation"] > h["births"]).any()
        or h["generation"][~alive].any()
        or (h["decisions"] > clock * life.capacity).any()
        or (h["decisions"] < life.founders).any()
        or (h["deaths"] + h["eligible"] > h["decisions"]).any()
        or (h["births"] > h["eligible"]).any()
        or (h["duration"] > clock).any()
        or (h["full"] > h["duration"]).any()
        or not h["duration"].eq(clock).eq(alive).all()
        or (h["aligned"] > h["close"]).any()
        or (h["close"] > h["decisions"]).any()
        or any(h[k].diff(dim=0)[~alive[:-1]].any() for k in (*COUNTS, *FLOWS[:3]))
    ):
        raise ValueError("Inconsistent family, death or lifetime totals")
    energy = (
        life.founders * ground.reserve + h["received"] - h["lost"] - h["energy"]
    ).abs()
    mass = (ground.cells**2 + h["renewed"] - h["received"] - h["stock"]).abs()
    rounding = (h["nominal"] - h["renewed"]).abs()
    # A single float32 addition into [0,1] rounds by at most 2^-25.
    bound = clock.double() * ground.cells**2 * 2**-25
    if (
        (h["energy"] > n * ground.capacity + 1e-5).any()
        or (h["received"] > h["decisions"] * t.p.g.LAYER.rate + 1e-5).any()
        or (h["discarded"] > h["lost"] + 1e-5).any()
        or (h["stock"] > ground.cells**2 + 1e-3).any()
        or (h["access"] > 1.00001).any()
        or (energy > 0.02).any()
        or (mass > 0.02).any()
        or (rounding > bound + 1e-9).any()
    ):
        raise ValueError(f"Energy or stock balance failed {energy.max()} {mass.max()}")
    family, weights = cohort(data, design, life)
    present = family >= 0
    families, largest = sizes(family, life)
    if (
        not present.sum(1).eq(n[-1]).all()
        or not families.eq(h["families"][-1]).all()
        or not largest.eq(h["largest"][-1]).all()
        or founders.shape != (design.worlds, life.founders, *t.SYNAPSES.shape)
        or not founders.isfinite().all()
        or (founders.abs() > t.SYNAPSES.high).any()
    ):
        raise ValueError("Inconsistent founders or final families")
    index = family.clamp_min(0)[..., None].expand_as(weights)
    changed = (weights != founders.gather(1, index)) & present[..., None]
    if arm == "standing" and changed.any():
        raise ValueError("Standing variation cannot add new steering parameters")
    metrics = {k: v.mean(1).tolist() for k, v in h.items()}
    for k in ("aligned", "close", "captured", "starved", "expired", "received"):
        metrics[k + "_rate"] = (h[k].sum(1) / h["decisions"].sum(1)).tolist()
    return {
        **metrics,
        "active": alive.double().mean(1).tolist(),
        "full_now": n.eq(life.capacity).double().mean(1).tolist(),
        "single_family": h["families"].eq(1).double().mean(1).tolist(),
        "stock_error": mass.amax(1).tolist(),
        "refill_rounding": rounding.amax(1).tolist(),
        "energy_error": energy.amax(1).tolist(),
        "different_weights": float(changed.sum()) / int(present.sum())
        if present.any()
        else None,
    }


def summarize(records, design=DESIGN, *, repeats=32768):
    if set(records) != set(SEEDS) or any(set(v) != set(ARMS) for v in records.values()):
        raise ValueError("Use each matched hunter and all inheritance conditions")
    curves = {
        f"{arm}.{metric}": torch.tensor(
            [records[k][arm][metric] for k in SEEDS[1:]], dtype=torch.float64
        )
        for arm in ARMS
        for metric, v in records[SEEDS[0]][arm].items()
        if isinstance(v, list)
    }
    contrasts = {}
    for arm in ARMS:
        for metric in (
            "active",
            "duration",
            "decisions",
            "births",
            "families",
            "aligned_rate",
            "close_rate",
        ):
            name = f"{arm}.{metric}"
            contrasts[name] = curves[name]
            if arm != "mutable":
                contrasts["mutable-" + name] = (
                    curves["mutable." + metric] - curves[name]
                )
    return {
        "seeds": list(SEEDS),
        "ticks": list(design.schedule),
        "fits": {str(k): records[k] for k in SEEDS},
        "means": {k: v.mean(0).tolist() for k, v in curves.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def conditions(seed, arm, source, design, life, ground, block):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError("Unrecognized population")
    hunter = t.p.opponent(seed, source)
    cfg = replace(design, seed=design.seed + SEEDS.index(seed))
    meta = {
        **t.settings(hunter, cfg, life, ground, block),
        "hunter_seed": seed,
        "arm": arm,
        "condition": asdict(ARMS[arm]),
        "agreement": t.m.AGREEMENT,
        "near": t.m.NEAR,
    }
    return hunter, cfg, meta


def archive_founders(path, cfg, life, *, start=None):
    if start is not None:
        pop = start.groups[GROUP]
        record = {
            "seed": cfg.seed,
            "steering": pop.genes["steering"][:, : life.founders].tolist(),
        }
        if path.exists():
            if load(path) != record:
                raise ValueError("Original synapses must match across treatments")
        else:
            save(path, record)
    record = load(path)
    if record["seed"] != cfg.seed:
        raise ValueError("Unexpected starting seed")
    return torch.tensor(record["steering"], dtype=torch.float32)


def trial(
    seed,
    arm,
    root=OUT,
    *,
    source=t.p.SOURCE,
    design=DESIGN,
    life=t.s.LIFE,
    ground=GROUND,
    block=t.BLOCK,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Choose one study mode")
    hunter, cfg, settings = conditions(seed, arm, source, design, life, ground, block)
    path = root / f"{arm}-{seed}.json.gz"
    original = root / f"founders-{seed}.json.gz"
    read = audit or reproduce or (resume and path.exists())
    if read and not original.exists():
        raise ValueError("Missing original steering weights")
    if not read or reproduce:
        sim = treatment(hunter, arm, life=life, ground=ground, device=device)
        start = sim.start(cfg.worlds, seed=cfg.seed)
    else:
        start = None
    founders = archive_founders(original, cfg, life, start=start)
    settings["source"] = hashlib.sha256(original.read_bytes()).hexdigest()
    if read:
        saved = load(path)
        if saved["settings"] != settings:
            raise ValueError("Mismatch in environment, inheritance or founders")
        data = saved["results"]
    if start is not None:
        current = run(sim, start, cfg, capture=capture, block=block)
        if reproduce and current != data:
            raise ValueError("Reproduction history differed")
        data = current
    metrics = inspect(data, founders, arm, design=cfg, life=life, ground=ground)
    if not read:
        save(
            path,
            {
                "settings": settings,
                "results": data,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return founders, data, metrics


def study(
    out=OUT, *, seeds=SEEDS, arms=tuple(ARMS), design=DESIGN, repeats=32768, **kwargs
):
    if any(
        not keys or len(set(keys)) != len(keys) or set(keys) - set(valid)
        for keys, valid in ((seeds, SEEDS), (arms, ARMS))
    ):
        raise ValueError("Use unique supported hunters and inheritance settings")
    records = {}
    for seed in seeds:
        records[seed] = {}
        for arm in arms:
            start = monotonic()
            _, _, row = trial(seed, arm, out, design=design, **kwargs)
            records[seed][arm] = row
            print(
                seed,
                arm,
                *[
                    f"{k}={row[k][-1]:.5f}"
                    for k in ("active", "births", "generation", "aligned_rate", "size")
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if set(seeds) == set(SEEDS) and set(arms) == set(ARMS):
        result = summarize(records, design, repeats=repeats)
        path = out / "summary.json"
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != result:
                raise ValueError("Descent summary changed")
        else:
            save(path, result)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=t.p.SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=tuple(ARMS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    for action in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + action, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

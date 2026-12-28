"""Does past work by others change the survival value of seeing their motion?"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import evaluate_pressures as e
from alife.experiments.archive import load, save
from alife.habitats.openings import Openings, Risks

OUT = Path("runs/openings")
ROOT = Path("results/pressures/policies")
DESIGN = replace(e.BASE, seed=184101)
BOOT = 184201
WINDOW = 8
SEEDS = e.p.SEEDS
GROUP = e.GROUP
STAGES = ("lethal", "harmless")
ACCESS = ("shared", "restricted")
CASES = {
    "ordinary": e.CASES["both"],
    "scrambled": e.CASES["scrambled"],
    "masked": e.CASES["masked"],
    "fixed": e.CASES["blank"],
    "fixed_scrambled": replace(e.CASES["scrambled"], contact=False),
    "adapted": e.CASES["occluded"],
}
TESTS = tuple(product(STAGES, ACCESS, CASES))
PARTS = ("solo", "together", "earlier", "public", "arriving")


def build(
    weights,
    hunter,
    stage,
    access,
    case,
    *,
    device="cpu",
    design=DESIGN,
    window=WINDOW,
    ordinary=False,
):
    if (stage, access, case) not in TESTS or (ordinary and access != "shared"):
        raise ValueError("Unknown feeding or vision condition")
    view = CASES[case]
    risks = Risks(capture=stage == "lethal")
    arena = replace(e.p.ARENA, projection_steps=design.corrections)
    sim = e.p.build(
        weights[view.policy][None].to(device),
        hunter[None].to(device),
        arena=arena,
        risks=risks,
        eye=view.eye,
        contact=view.contact,
    )
    if not ordinary:
        sim.habitat = Openings(
            arena,
            e.p.g.GROUND,
            e.p.g.LAYER,
            risks,
            restricted=access == "restricted",
            window=window,
        )
    return sim


@torch.inference_mode()
def track(sim, cfg):
    surface = sim.habitat
    state = sim.start(cfg.worlds, seed=cfg.seed)
    alive = torch.zeros_like(state.groups[GROUP].uid)
    cause = torch.zeros_like(alive)
    invalid = torch.zeros((), device=state.device, dtype=torch.bool)
    totals = torch.zeros(
        cfg.worlds, len(PARTS) + 3, dtype=torch.float64, device=state.device
    )
    for _ in range(cfg.steps):
        stock = state.fields["surface"][..., 0]
        refill = ((1 - stock) * surface.cover.refill).double().sum((1, 2))
        step = sim(state)
        record = step.records[GROUP]
        event = record.events
        parts = torch.stack([event[k] for k in (*PARTS, "received", "loss")], -1)
        invalid |= (parts < -1e-7).any()
        invalid |= ((parts[..., :3].sum(-1) - event["public"]).abs() > 1e-7).any()
        if not surface.restricted:
            invalid |= (event["received"] != event["public"]).any()
        invalid |= (
            event["captured"] != (event["caught"] & surface.risks.capture)
        ).any()
        invalid |= (event["caught"].sum(1) != step.state.fields["attempt"].long()).any()
        invalid |= (
            event["starved"].long() + event["captured"] != record.died.long()
        ).any()
        state = step.state
        totals[:, :-1] += parts.double().sum(1)
        totals[:, -1] += refill
        alive += state.groups[GROUP].alive
        cause += event["captured"].long() + 2 * event["starved"].long()
    if invalid:
        raise ValueError("Inconsistent access, receipt or death")
    return {
        "alive": alive.tolist(),
        "cause": cause.tolist(),
        "energy": state.groups[GROUP].body["energy"].double().sum(1).tolist(),
        "stock": state.fields["surface"][..., 0].double().sum((1, 2)).tolist(),
        **{
            k: v.tolist()
            for k, v in zip(
                (*PARTS, "received", "loss", "refill"), totals.unbind(1), strict=True
            )
        },
    }


def inspect(raw, cfg, stage, access):
    if (
        stage not in STAGES
        or access not in ACCESS
        or set(raw)
        != {*PARTS, "alive", "cause", "energy", "stock", "received", "loss", "refill"}
    ):
        raise ValueError("Unknown measurement or treatment")
    stats, errors = e.inspect_survival(raw, cfg)
    parts = {k: torch.tensor(raw[k], dtype=torch.float64) for k in PARTS}
    if any(
        v.shape != (cfg.worlds,) or not v.isfinite().all() or (v < -1e-6).any()
        for v in parts.values()
    ):
        raise ValueError("Invalid intake components")
    alive = torch.tensor(raw["alive"])
    decisions = (alive + (torch.tensor(raw["cause"]) != 0)).sum(1)
    public = parts["public"]
    received = torch.tensor(raw["received"], dtype=torch.float64)
    if (
        (stage == "harmless" and stats["captured"].any())
        or not torch.allclose(
            parts["solo"] + parts["together"] + parts["earlier"],
            public,
            rtol=0,
            atol=2e-5,
        )
        or not parts["arriving"].eq(parts["arriving"].round()).all()
        or (parts["arriving"] > decisions - e.p.ARENA.count).any()
        or (public > decisions * e.p.g.LAYER.rate + 1e-4).any()
        or (access == "shared" and not torch.equal(received, public))
        or (received > public + 2e-5).any()
        or (received < public - parts["earlier"] - 2e-5).any()
    ):
        raise ValueError("Inconsistent arrivals, components or stock allotment")
    counts = decisions.sum()
    return {
        **{k: float(v.mean()) for k, v in stats.items()},
        "energy_error": errors[0],
        "stock_error": errors[1],
        "decisions": float(decisions.double().mean()),
        "intake_rate": float(received.sum() / counts),
        **{k + "_rate": float(v.sum() / counts) for k, v in parts.items()},
        **{
            k + "_share": float(parts[k].sum() / public.sum().clamp_min(1e-12))
            for k in PARTS[:3]
        },
    }


def contrast(cells):
    if set(cells) != set(TESTS):
        raise ValueError("All combinations are required")
    metrics = tuple(next(iter(cells.values())))
    vals = {".".join((*key, k)): row[k] for key, row in cells.items() for k in metrics}
    for stage in STAGES:
        for kind, focal, other in (
            ("motion", "ordinary", "scrambled"),
            ("vision", "ordinary", "masked"),
            ("selection", "ordinary", "adapted"),
            ("fixed_motion", "fixed", "fixed_scrambled"),
        ):
            for metric in metrics:
                changes = []
                for access in ACCESS:
                    a = cells[stage, access, focal][metric]
                    b = cells[stage, access, other][metric]
                    vals[f"{stage}.{access}.{kind}.{metric}"] = a - b
                    changes.append(a - b)
                vals[f"{stage}.interaction.{kind}.{metric}"] = changes[0] - changes[1]
    return vals


def summarize(fits, *, repeats=32768):
    if set(fits) != set(SEEDS):
        raise ValueError("All hunter blocks required")
    values = {
        k: torch.tensor([[fits[s][k]] for s in SEEDS[1:]], dtype=torch.float64)
        for k in fits[SEEDS[0]]
    }
    estimates = {k: v for k, v in values.items() if not k.endswith("_error")}
    return {
        "seeds": list(SEEDS),
        "fits": {str(k): fits[k] for k in SEEDS},
        "means": {k: float(v.mean()) for k, v in values.items()},
        "intervals": paired_curves(estimates, seed=BOOT, repeats=repeats),
    }


def compare_standard(data, reference):
    for k, v in reference.items():
        if k in ("alive", "cause"):
            if data[k] != v:
                raise ValueError("Accounting changed survival in the shared condition")
        elif not torch.allclose(
            torch.tensor(data[k], dtype=torch.float64),
            torch.tensor(v, dtype=torch.float64),
            atol=1e-9,
            rtol=0,
        ):
            raise ValueError("Accounting changed the surface or food")


def study(
    out=OUT,
    *,
    root=ROOT,
    source=e.p.SOURCE,
    device="cpu",
    seeds=SEEDS,
    resume=False,
    reproduce=False,
    audit=False,
    design=DESIGN,
    window=WINDOW,
    repeats=32768,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or sum((resume, reproduce, audit)) > 1
    ):
        raise ValueError("Choose unique hunt blocks and one replay mode")
    results = {}
    for seed in seeds:
        weights, targets, checks = e.controllers(seed, root, source)
        cfg = e.config(design, seed)
        hunter = targets["short"]
        block = {}
        for stage, access, case in TESTS:
            key = stage, access, case
            name = "-".join(key)
            start = monotonic()
            meta = {
                "policy": seed,
                "worlds": cfg.worlds,
                "steps": cfg.steps,
                "seed": cfg.seed,
                "arena": asdict(replace(e.p.ARENA, projection_steps=cfg.corrections)),
                "ground": asdict(e.p.g.GROUND),
                "cover": asdict(e.p.g.LAYER),
                "window": window,
                "contact": stage,
                "access": access,
                "case": case,
                "view": asdict(CASES[case]),
                "hunter": hunter.tolist(),
                "source": checks[CASES[case].policy],
            }
            path = out / f"{name}-{seed}.json.gz"
            read = audit or reproduce or (resume and path.exists())
            if read:
                record = load(path)
                if record["settings"] != meta:
                    raise ValueError("Different conditions or fitted weights")
                raw = record["results"]
            if not read or reproduce:
                sim = build(
                    weights, hunter, *key, device=device, design=cfg, window=window
                )
                data = track(sim, cfg)
                if access == "shared" and stage == "lethal":
                    basic = build(
                        weights, hunter, *key, device=device, design=cfg, ordinary=True
                    )
                    compare_standard(data, e.survival(basic, cfg))
                if reproduce and raw != data:
                    raise ValueError("Changed access or survival history")
                raw = data
            row = inspect(raw, cfg, stage, access)
            if not read:
                save(
                    path,
                    {
                        "settings": meta,
                        "results": raw,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
            block[key] = row
            print(
                seed,
                name,
                *[
                    f"{k}={row[k]:.5f}"
                    for k in (
                        "ticks",
                        "earlier_share",
                        "together_share",
                        "arriving_rate",
                    )
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        results[seed] = contrast(block)
        print(
            "matched",
            seed,
            results[seed]["lethal.interaction.motion.ticks"],
            flush=True,
        )
    if set(seeds) == set(SEEDS):
        path = out / "summary.json"
        estimate = summarize(results, repeats=repeats)
        if audit or reproduce:
            if load(path) != estimate:
                raise ValueError("Changed estimates")
        else:
            save(path, estimate)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=e.p.SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    for key in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + key, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))

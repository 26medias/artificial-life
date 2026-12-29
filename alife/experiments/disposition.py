"""Selection on inherited optical connections with empty private records at birth."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import disposition as audit_history
from alife.analysis.estimates import paired_blocks
from alife.analysis.nursery import Census
from alife.experiments import nursery as n
from alife.experiments.archive import load, save
from alife.habitats import nursery as h
from alife.neural.disposition import Disposition, genome

OUT = Path("runs/disposition/populations")
DESIGN = replace(n.PILOT, worlds=96)
SEEDS = n.r.SEEDS
REGIMES = ("stable", "random")
BOOT = 257201
SCENE = replace(h.SCENE, surfaces=144, life=replace(h.SCENE.life, birth_at=18))


def condition(regime, design=DESIGN):
    if regime not in REGIMES or design.capacity > 63:
        raise ValueError("Select a supported history with space for the event codes")
    cfg = replace(SCENE, predictable=regime == "stable")
    return Census(cfg, h.LAW, design.founders, design.capacity)


def settings(policy, regime, design, policies, root, *, seed_offset=0):
    if policy not in SEEDS:
        raise ValueError("Unknown policy")
    census = condition(regime, design)
    trait = genome().traits["connections"]
    return {
        **n.settings(
            policy, policy + 60500 + seed_offset, census.scene, design, policies, root
        ),
        "regime": regime,
        "links": {**asdict(trait), "shape": list(trait.shape)},
        "expressed": "connections",
        "silent": "marker",
    }


def population(brain, census):
    return h.build(
        Disposition(brain),
        genome(),
        cfg=census.scene,
        law=census.law,
        founders=census.founders,
        capacity=census.capacity,
    ).to(next(brain.parameters()).device)


def draw(brain, seed, census, design, *, capture=0):
    return audit_history.follow(
        population(brain, census), seed, design, census, capture=capture
    )


def read(path, expected, design=DESIGN):
    record = load(path)
    if record["settings"] != expected:
        raise ValueError(
            "Changed inherited links, policy, habitat or population settings"
        )
    data = record["data"]
    census = condition(expected["regime"], design)
    return data, audit_history.inspect(data, census, design)


def trial(
    policy,
    regime,
    *,
    out=OUT,
    policies=n.POLICIES,
    root=n.r.ROOT,
    design=DESIGN,
    seed_offset=0,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Select one archive operation")
    started = monotonic()
    cfg = settings(policy, regime, design, policies, root, seed_offset=seed_offset)
    census = condition(regime, design)
    path = out / f"{regime}-{policy}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        data, history = read(path, cfg, design)
    if not reuse or reproduce:
        brain = n.r.read(policies, "buffered", policy, root=root).to(device)
        new, history = draw(brain, cfg["seed"], census, design, capture=capture)
        if reproduce and new != data:
            raise ValueError("A recorded event, mutation, catalog or census changed")
        data = new
    if not reuse:
        save(
            path,
            {
                "data": data,
                "settings": cfg,
                "torch": str(torch.__version__),
                "device": str(device),
                "capture": capture,
            },
        )
    last = history.census
    print(
        policy,
        regime,
        "occupied",
        int(last["size"][-1].gt(0).sum()),
        "births",
        int(last["births"][-1].sum()),
        "seconds",
        round(monotonic() - started, 1),
        flush=True,
    )
    return history.summary(design.ticks), data["catalog"]


def contrasts(group):
    if set(group) != set(REGIMES):
        raise ValueError("Require both assignment histories")
    rows = {
        f"{name}.{k}": v.tolist() for name, row in group.items() for k, v in row.items()
    }
    for k in group["stable"]:
        rows["stable-random." + k] = (group["stable"][k] - group["random"][k]).tolist()
    return rows


def study(*, out=OUT, seeds=SEEDS, regimes=REGIMES, design=DESIGN, **options):
    for chosen, valid in ((seeds, SEEDS), (regimes, REGIMES)):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(valid):
            raise ValueError("Use distinct policies and histories")
    rows = {}
    for policy in seeds:
        group = {}
        source = None
        for regime in regimes:
            group[regime], catalog = trial(
                policy, regime, out=out, design=design, **options
            )
            if source is not None and source != catalog:
                raise ValueError("Assignment changed the world or founder catalog")
            source = catalog
        if set(regimes) == set(REGIMES):
            rows[policy] = contrasts(group)
    if set(rows) == set(SEEDS):
        summary = {
            "ticks": list(design.ticks),
            **paired_blocks(rows, SEEDS, development=1, seed=BOOT),
        }
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if summary != load(path):
                raise ValueError("Changed population estimates")
        else:
            save(path, summary)
        return summary
    return rows


def parser(description):
    cli = n.parser(description)
    cli.set_defaults(out=OUT)
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    cli.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES)
    return cli


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(**vars(parser(__doc__).parse_args()))

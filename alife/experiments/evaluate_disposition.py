"""Test a first response and a learned response in copies born with family weights."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import newborn as assay
from alife.analysis.estimates import paired_blocks
from alife.experiments import disposition as d
from alife.experiments.archive import load, save

OUT = Path("runs/disposition/evaluation")
POPULATIONS = Path("results/disposition/populations")
MAIN = "connections-marker.new.frail.gap"
BATCH = 2048


def trial(
    policy,
    regime,
    *,
    out=OUT,
    populations=POPULATIONS,
    policies=d.n.POLICIES,
    root=d.n.r.ROOT,
    design=d.DESIGN,
    seed_offset=0,
    repeats=assay.REPEATS,
    batch_size=BATCH,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Select a single archive mode")
    started = monotonic()
    source = populations / f"{regime}-{policy}.json.gz"
    path = out / source.name
    if source.resolve() == path.resolve():
        raise ValueError("Save newborn tests separately from the population records")
    cfg = d.settings(policy, regime, design, policies, root, seed_offset=seed_offset)
    raw, history = d.read(source, cfg, design)
    scene = assay.probe.arena(d.n.r.SCENE)
    seed = policy + 70500 + seed_offset
    settings = {
        "population": cfg,
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": seed,
        "scene": asdict(scene),
        "links": list(assay.LINKS),
        "past": list(assay.PAST),
        "needs": [[k, *assay.probe.NEEDS[k]] for k in assay.NEEDS],
        "repeats": repeats,
        "batch_size": batch_size,
    }
    args = history, scene, d.h.LAW, seed
    read = audit or reproduce or (resume and path.exists())
    if read:
        data = load(path)
        if data["settings"] != settings:
            raise ValueError("Changed population source or approach test")
        original = data["choices"]
    if not read or reproduce:
        brain = d.n.r.read(policies, "buffered", policy, root=root).to(device)
        new = assay.sample(brain, *args, repeats=repeats, batch_size=batch_size)
        if reproduce and new != original:
            raise ValueError("A newborn response differed before or at first contact")
        original = new
    hit = assay.decisions(original, *args, repeats=repeats)
    metrics = assay.measures(hit, history)
    if not read:
        save(
            path,
            {
                "settings": settings,
                "choices": original,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    print(
        policy,
        regime,
        "donors",
        int(metrics["donors"][0]),
        "gap",
        round(metrics[MAIN][0], 6),
        "seconds",
        round(monotonic() - started, 1),
        flush=True,
    )
    return metrics, raw["catalog"]


def contrasts(group):
    if set(group) != set(d.REGIMES) or group["stable"].keys() != group["random"].keys():
        raise ValueError("Use paired controls for each readout")
    out = {
        f"{name}.{key}": row
        for name, data in group.items()
        for key, row in data.items()
    }
    for key, stable in group["stable"].items():
        random = group["random"][key]
        out["stable-random." + key] = (
            None if stable is None or random is None else [stable[0] - random[0]]
        )
    return out


def study(*, out=OUT, seeds=d.SEEDS, **options):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(d.SEEDS):
        raise ValueError("Use distinct fits")
    fits = {}
    for policy in seeds:
        rows = {}
        source = None
        for treatment in d.REGIMES:
            rows[treatment], catalog = trial(policy, treatment, out=out, **options)
            if source is not None and source != catalog:
                raise ValueError("Different sources across the two histories")
            source = catalog
        fits[policy] = contrasts(rows)
    if set(seeds) == set(d.SEEDS):
        summary = paired_blocks(fits, d.SEEDS, development=1, seed=d.BOOT)
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Newborn estimates changed")
        else:
            save(path, summary)
        return summary
    return fits


if __name__ == "__main__":
    torch.set_num_threads(2)
    cli = d.n.parser(__doc__)
    cli.set_defaults(out=OUT)
    cli.add_argument("--populations", type=Path, default=POPULATIONS)
    cli.add_argument("--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS)
    args = vars(cli.parse_args())
    if args.pop("capture"):
        cli.error("Use capture for populations only")
    study(**args)

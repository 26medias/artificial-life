"""When should an organism use a longer sensory history?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import forecast_choice as a
from alife.analysis.estimates import paired_blocks
from alife.experiments import routes as r
from alife.experiments.archive import load, save
from alife.habitats.routes import SPACES

ROOT, OUT = Path("results/routes"), Path("runs/forecast-choice")
BOOT, OFFSET = 407201, 200000
SEEDS = r.SEEDS
PRIMARY = "all.selected-best32"


def settings(seed, root, design):
    return {
        "seed": seed,
        "source": hashlib.sha256((root / f"{seed}.json.gz").read_bytes()).hexdigest(),
        "design": asdict(design),
        "spec": asdict(a.r.SPEC),
        "threshold": a.THRESHOLD,
        "textures": a.TEXTURES,
        "sizes": [32, 96],
        "readouts": list(a.READOUTS),
        "bodies": {
            k: v["seed"] + OFFSET for k, v in r.settings(seed)["spaces"].items()
        },
    }


def generate(model, mixture, design, cfg, device):
    records = {}
    for name, space in SPACES.items():
        scenes = {}
        common = None
        for appearance in a.TEXTURES:
            shared, row = a.sample(
                model,
                mixture,
                space,
                appearance,
                cfg["bodies"][name],
                design=design,
                device=device,
            )
            if common is not None and common != shared:
                raise ValueError(
                    "Changed layout, intakes or exploration across textures"
                )
            common = shared
            scenes[appearance] = row
        records[name] = {"common": common, "scenes": scenes}
    return records


def verify(data, design):
    if set(data) != set(SPACES):
        raise ValueError("Missing body")
    results = {}
    for name, space in SPACES.items():
        layout = a.unpack(data[name]["common"], space, design)
        scenes = data[name]["scenes"]
        if set(scenes) != set(a.TEXTURES):
            raise ValueError("Missing texture condition")
        for appearance in a.TEXTURES:
            results[name + "." + appearance] = a.inspect(
                scenes[appearance], layout, design
            )
    return a.contrasts(results)


def trial(
    seed,
    out,
    *,
    root=ROOT,
    design=a.r.DESIGN,
    device="cpu",
    audit=False,
    reproduce=False,
    resume=False,
):
    if seed not in SEEDS or sum((audit, reproduce, resume)) > 1:
        raise ValueError("Use a registered fit and one operation")
    cfg = settings(seed, root, design)
    path = out / f"{seed}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg:
            raise ValueError("Changed sensory model or comparison")
        records = saved["records"]
    if not reuse or reproduce:
        mixture, model = r.read(root, seed)
        candidate = generate(model, mixture, design, cfg, device)
        if reproduce and candidate != records:
            raise ValueError("Predictions, readouts or movements changed")
        records = candidate
    metrics = verify(records, design)
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "records": records,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    return metrics


def study(out=OUT, *, seeds=SEEDS, repeats=32768, **options):
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(SEEDS):
        raise ValueError("Use distinct encoders from the route study")
    fits = {}
    for seed in seeds:
        start = monotonic()
        fits[seed] = trial(seed, out, **options)
        print(
            seed,
            *(
                f"{k}={fits[seed][k][-1]:.5f}"
                for k in (
                    "all.selected",
                    PRIMARY,
                    "all.selected-best96",
                    "all.selected-independent",
                )
            ),
            "seconds",
            round(monotonic() - start, 2),
            flush=True,
        )
    if set(fits) == set(SEEDS):
        path = out / "summary.json"
        metrics = paired_blocks(fits, SEEDS, development=0, seed=BOOT, repeats=repeats)
        if options.get("audit") or options.get("reproduce"):
            if load(path) != metrics:
                raise ValueError("Aggregate selection results changed")
        else:
            save(path, metrics)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for name in ("audit", "reproduce", "resume"):
        group.add_argument("--" + name, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))

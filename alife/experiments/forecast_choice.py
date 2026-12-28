"""When should an organism use a longer sensory history?"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from alife.analysis import forecast_choice as a
from alife.experiments import routes as r
from alife.experiments.route_trials import RouteTrials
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


EXPERIMENT = RouteTrials(
    OUT,
    a.r.DESIGN,
    BOOT,
    ("all.selected", PRIMARY, "all.selected-best96", "all.selected-independent"),
    settings,
    generate,
    verify,
)
trial = EXPERIMENT.trial
study = EXPERIMENT.study


if __name__ == "__main__":
    torch.set_num_threads(1)
    study(**vars(EXPERIMENT.parser(__doc__).parse_args()))

"""Separate seeing other bodies from competing for their food."""

from dataclasses import asdict
from pathlib import Path

import torch

from alife.analysis import visible_rivals as v
from alife.experiments.risk import MODES
from alife.experiments.visual_trials import Design, VisualTrials

OUT = Path("runs/visible-rivals")
TEST = Design(worlds=256, batches=1, offset=4000)
BOOT = 206201
MAIN = "buffered.shared.visible-transparent.decisions"


def settings(scene):
    return {
        "founders": v.SIZE,
        "field": asdict(v.conditions(scene)),
        "columns": list(v.COLUMNS),
        "arms": list(v.ARMS),
    }


def contrasts(group):
    if set(group) != set(MODES):
        raise ValueError("Use all three controller types")
    return {f"{mode}.{k}": [x] for mode, row in group.items() for k, x in row.items()}


EXPERIMENT = VisualTrials(
    OUT,
    TEST,
    BOOT,
    (
        "shared.visible.intact.decisions",
        "shared.visible-transparent.decisions",
        "shared-private.transparent.decisions",
        "interaction.decisions",
    ),
    v.sample,
    v.inspect,
    contrasts,
    settings,
)
trial = EXPERIMENT.trial
study = EXPERIMENT.study


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(**vars(EXPERIMENT.parser(__doc__).parse_args()))

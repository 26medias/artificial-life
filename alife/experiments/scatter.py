"""Evaluate a visual controller on dispersed food and an unfamiliar motor."""

from dataclasses import asdict
from pathlib import Path

import torch

from alife.analysis import scatter as s
from alife.experiments.risk import MODES
from alife.experiments.visual_trials import Design, VisualTrials

OUT = Path("runs/scatter")
TEST = Design(offset=3000)
BOOT = 200201
MAIN = "buffered.still.intact-no_vision.lifetime"


def settings(scene):
    return {key: asdict(cfg) for key, cfg in s.conditions(scene).items()}


def contrasts(group):
    if set(group) != set(MODES):
        raise ValueError("Use all three controller types")
    result = {
        mode + "." + k: [v] for mode, row in group.items() for k, v in row.items()
    }
    for k in (
        "intact.lifetime",
        "intact.survived",
        "intact-no_vision.lifetime",
        "intact-no_need.lifetime",
        "intact-no_recall.lifetime",
        "specific.lifetime",
    ):
        for mode, row in group.items():
            for field in ("still", "inertial"):
                delta = row[field + "." + k] - row["drift." + k]
                result[f"{mode}.{field}-drift.{k}"] = [delta]
        for field in s.FIELDS:
            metric = field + "." + k
            for other in ("instant", "unfelt"):
                delta = group["buffered"][metric] - group[other][metric]
                result[f"buffered-{other}.{metric}"] = [delta]
    return result


EXPERIMENT = VisualTrials(
    OUT,
    TEST,
    BOOT,
    (
        "still.intact.lifetime",
        "still.intact-no_vision.lifetime",
        "still.specific.lifetime",
        "drift.intact.lifetime",
        "inertial.intact.lifetime",
    ),
    s.sample,
    s.inspect,
    contrasts,
    settings,
)
trial = EXPERIMENT.trial
study = EXPERIMENT.study


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(**vars(EXPERIMENT.parser(__doc__).parse_args()))

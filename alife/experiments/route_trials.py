"""Run matched trials with a sensory model trained in the route study."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from alife.experiments import routes
from alife.experiments.paired_trials import PairedTrials

ROOT = Path("results/routes")
SEEDS = routes.SEEDS


@dataclass(frozen=True)
class RouteTrials(PairedTrials):
    seeds: tuple[int, ...] = SEEDS
    read: Callable = routes.read
    root: Path = ROOT

    def inputs(self, root, seed):
        mixture, model = self.read(root, seed)
        return model, mixture

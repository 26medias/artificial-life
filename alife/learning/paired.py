"""Joint policy optimization across two independent physical environments."""

from __future__ import annotations

from dataclasses import dataclass

from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.populations import collect
from alife.learning.windows import Windows


@dataclass
class Pair:
    first: object
    second: object

    def copy_(self, other):
        self.first.copy_(other.first)
        self.second.copy_(other.second)


class PairedWindows:
    def __init__(self, first: Windows, second: Windows):
        self.first = first
        self.second = second

    def __call__(self, index):
        a, x = self.first(index)
        b, y = self.second(index)
        return Pair(a, b), Pair(x, y)


@dataclass
class Cohort:
    windows: Windows
    group: str


class JointTrainer(TrajectoryOptimizer):
    """Each habitat supplies half the loss, independent of population size."""

    def __init__(
        self,
        component,
        config,
        first: Cohort,
        second: Cohort,
        objective,
        *,
        signals=(),
        events=(),
        graph=False,
    ):
        super().__init__(component, config, graph=graph)
        self.cohorts = (first, second)
        self.objective = objective
        self.signals = signals
        self.events = events
        self.batch = PairedWindows(first.windows, second.windows)

    def backward(self, schedule, draws):
        losses = []
        stats = {}
        for name, cohort in zip(("first", "second"), self.cohorts, strict=True):
            windows = cohort.windows
            lives = collect(
                windows.engine,
                getattr(schedule, name).state,
                cohort.group,
                windows.steps,
                draws=getattr(draws, name),
                signals=self.signals,
                events=self.events,
            )
            loss, metrics = self.objective(lives)
            losses.append(loss)
            stats.update({name + "." + k: v.detach() for k, v in metrics.items()})
        total = 0.5 * (losses[0] + losses[1])
        total.backward()
        return stats

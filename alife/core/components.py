"""The four interfaces an experiment implements or composes."""

from __future__ import annotations

from torch import nn

from .state import Decision, Initial, Resolution, State
from .tensors import Channels, Layout, RandomStream


class Sensor(nn.Module):
    """A trusted adapter from a physical scene to observable, local channels."""

    def forward(self, state: State, group: str, rng: RandomStream) -> Channels:
        raise NotImplementedError


class SensorArray(Sensor):
    """Combine receptors with independent random streams and named outputs."""

    def __init__(self, **receptors: Sensor):
        super().__init__()
        self.receptors = nn.ModuleDict(receptors)

    def forward(self, state, group, rng):
        return {
            f"{name}.{field}": tensor
            for name, receptor in self.receptors.items()
            for field, tensor in receptor(state, group, rng.fork(name)).items()
        }


class Controller(nn.Module):
    """Shared parameters with explicit per-individual working state.

    Controllers receive no environment object, identities, population
    statistics, reward labels or simulator clock from the engine.
    """

    def initial(self, layout: Layout, genes: Channels) -> Channels:
        return {}

    def forward(
        self,
        observations: Channels,
        memory: Channels,
        genes: Channels,
        rng: RandomStream,
    ) -> Decision:
        raise NotImplementedError


class Body(nn.Module):
    """Map inherited traits to a physical body and actions to physical intents."""

    def develop(
        self, layout: Layout, placement: Channels, genes: Channels, rng: RandomStream
    ) -> Channels:
        return placement

    def forward(
        self, body: Channels, actions: Channels, genes: Channels, rng: RandomStream
    ) -> Channels:
        return actions


class Habitat(nn.Module):
    """Implement physics, interactions, demography requests and external fields."""

    def start(self, layouts: dict[str, Layout], rng: RandomStream) -> Initial:
        raise NotImplementedError

    def forward(
        self, state: State, intents: dict[str, Channels], rng: RandomStream
    ) -> Resolution:
        raise NotImplementedError

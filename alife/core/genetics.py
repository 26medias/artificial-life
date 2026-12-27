"""Independent, bounded quantitative traits with a custom inheritance interface."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from .tensors import Channels, Layout, RandomStream


@dataclass(frozen=True)
class Trait:
    mean: float
    spread: float = 0.0
    mutation: float = 0.0
    low: float = -float("inf")
    high: float = float("inf")
    shape: tuple[int, ...] = ()
    probability: float = 1.0

    def __post_init__(self):
        if not self.low <= self.mean <= self.high:
            raise ValueError("The trait center must lie inside its bounds")
        if self.spread < 0 or self.mutation < 0 or not 0 <= self.probability <= 1:
            raise ValueError("Invalid spread, mutation or probability")
        if any(d < 1 for d in self.shape):
            raise ValueError("Trait dimensions must be positive")


class Genome(nn.Module):
    """Asexual inheritance by default. Override founders or inherit as needed."""

    def __init__(self, **traits: Trait):
        super().__init__()
        self.traits = traits

    def founders(self, layout: Layout, rng: RandomStream) -> Channels:
        genes = {}
        for key, trait in self.traits.items():
            center = layout.full(trait.mean, *trait.shape)
            if trait.spread:
                center = center + trait.spread * rng.fork(key).normal(
                    *center.shape, dtype=center.dtype
                )
            genes[key] = center.clamp(trait.low, trait.high)
        return genes

    def inherit(self, parents: Channels, rng: RandomStream) -> Channels:
        children = {}
        for key, trait in self.traits.items():
            parent = parents[key]
            if trait.mutation == 0 or trait.probability == 0:
                children[key] = parent
                continue
            stream = rng.fork(key)
            delta = trait.mutation * stream.normal(*parent.shape, dtype=parent.dtype)
            if trait.probability < 1:
                delta = delta * (stream.uniform(*parent.shape) < trait.probability)
            children[key] = (parent + delta).clamp(trait.low, trait.high)
        return children

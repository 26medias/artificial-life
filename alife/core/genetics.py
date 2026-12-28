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


class FounderGenome(Genome):
    """Initialize from a measured cohort and keep the original mutation law.

    Supply one tensor per inherited trait, with [world, slot, ...] dimensions.
    One world can be replicated for paired interventions. Private memories,
    physiological values, ages and identifiers are initialized by the runtime.
    """

    def __init__(self, genome: Genome, genes: Channels):
        super().__init__(**genome.traits)
        if not genes or (self.traits and genes.keys() != self.traits.keys()):
            raise ValueError("Supply all inherited traits")
        self.base = genome
        self._keys = tuple(sorted(genes))
        # Buffer numbering must follow the same order when saving and restoring.
        for i, key in enumerate(self._keys):
            value = genes[key]
            if (
                value.ndim < 2
                or value.shape[:2] != genes[self._keys[0]].shape[:2]
                or not value.isfinite().all()
            ):
                raise ValueError("Expected finite [world, slot, ...] arrays")
            if key in self.traits:
                trait = self.traits[key]
                if (
                    value.shape[2:] != trait.shape
                    or (value < trait.low).any()
                    or (value > trait.high).any()
                ):
                    raise ValueError(f"Invalid founder values for {key}")
            self.register_buffer(f"trait_{i}", value.detach().clone())

    def founders(self, layout, rng):
        result = {}
        for i, key in enumerate(self._keys):
            value = getattr(self, f"trait_{i}")
            if (
                value.shape[0] not in (1, layout.worlds)
                or value.shape[1] != layout.slots
                or value.device != layout.device
                or value.is_floating_point()
                and value.dtype != layout.dtype
            ):
                raise ValueError("Founder cohort incompatible with the target layout")
            result[key] = value.expand(layout.worlds, *value.shape[1:]).clone()
        return result

    def inherit(self, parents, rng):
        return self.base.inherit(parents, rng)

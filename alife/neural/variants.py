"""Express a shared controller or one of two alternatives within one population."""

from __future__ import annotations

import torch

from alife.core import Controller, Decision, select


class InheritedPair(Controller):
    """A boolean trait chooses which controller a slot expresses for life.

    The two brains must use the same memory, action and signal layouts and
    operate independently per individual. Forward passes use the same local
    noise stream. Only the expressed brain's outputs persist. No slot moves
    between populations and neither brain receives the selector. With just
    one brain the same trait is a neutral label.
    """

    def __init__(
        self, first: Controller, second: Controller | None = None, *, trait="variant"
    ):
        super().__init__()
        if not isinstance(trait, str) or not trait:
            raise ValueError("The selector needs a trait name")
        self.first = first
        self.second = second
        self.trait = trait

    def split(self, genes):
        choices = genes.get(self.trait)
        if choices is None or choices.dtype != torch.bool or choices.ndim != 2:
            raise ValueError("Use a boolean selector per world and slot")
        return choices, {k: v for k, v in genes.items() if k != self.trait}

    @staticmethod
    def combine(choices, left, right):
        if left.keys() != right.keys():
            raise ValueError("Controller channels differ")
        result = {}
        for name, x in left.items():
            y = right[name]
            if (
                x.shape[:2] != choices.shape
                or x.shape != y.shape
                or x.dtype != y.dtype
                or x.device != choices.device
                or y.device != x.device
            ):
                raise ValueError(f"Incompatible channels for {name}")
            result[name] = select(choices, x, y)
        return result

    def initial(self, layout, genes):
        choices, other = self.split(genes)
        if choices.shape != layout.shape or choices.device != layout.device:
            raise ValueError("Inconsistent inherited trait layout")
        a = self.first.initial(layout, other)
        if self.second is None:
            return a
        return self.combine(choices, a, self.second.initial(layout, other))

    def forward(self, observations, memory, genes, rng):
        choices, other = self.split(genes)
        a = self.first(observations, memory, other, rng.fork("action"))
        if self.second is None:
            return a
        b = self.second(observations, memory, other, rng.fork("action"))
        return Decision(
            self.combine(choices, a.actions, b.actions),
            self.combine(choices, a.memory, b.memory),
            self.combine(choices, a.signals, b.signals),
        )

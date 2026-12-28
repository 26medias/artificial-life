"""Supply an outcome forecast to a modular actor at each visible bearing."""

from __future__ import annotations

import torch

from alife.core import select
from alife.neural.evidence import PredictiveMemory
from alife.neural.navigation import Navigation, Navigator


class Anticipator(Navigator):
    """Replace only episodic recall with a frozen sensory comparison module.

    The memory's scores and entries are still individual and change on real
    contacts. The actor, critic, private plastic map and regulator keep their
    ordinary inputs and learning rules.
    """

    def __init__(
        self, spec: Navigation, predictor: PredictiveMemory, *, fixed=False, **kwargs
    ):
        if (
            not spec.modular
            or predictor.spec.channels != spec.channels
            or predictor.spec.outcomes != 2
            or predictor.spec.count != spec.stores
        ):
            raise ValueError(
                "Match predictor inputs, outcome channels and memory slots"
            )
        super().__init__(spec, **kwargs)
        self.memory = predictor.requires_grad_(False)
        self.fixed = fixed
        self.invert = False

    def associate(
        self,
        memory,
        genes,
        effect,
        touched,
        *,
        signature,
        queries,
        contact,
        image,
        visible,
    ):
        if "memory_capacity" in genes:
            raise ValueError("This memory has a fixed number of records")
        traits = {k: genes[k] for k in getattr(self.memory, "inherited_inputs", ())}
        records = self.memory.write(memory, contact, effect, touched, **traits)
        forecast, strength = self.memory(image, records, fixed=self.fixed)
        if self.invert:
            forecast = forecast.flip(-1)
        features = torch.cat([forecast * strength, strength], -1)
        return records, select(visible, features)

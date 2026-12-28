"""Learn private preferences over useful ways to recognize a situation."""

from __future__ import annotations

import torch

from alife.neural.reinforcement import TraceRates
from alife.neural.repertoire import (
    ReinforcedChoice,
    choose_for_duration,
    initial_choices,
)
from alife.neural.routes import RouteBank

RATES = TraceRates()


class ReinforcedRoutes(RouteBank):
    """Learn which readout to use from the lower reserve during a bout.

    Only the feedback channel is scaled by the intervention. There is no
    direct path from this scale to command scores or option probabilities.
    Every memory observes the same action and the same subsequent intake.
    """

    def __init__(self, members, *, duration=6, rates=RATES, learn=True, scale=1.0):
        super().__init__(members)
        if type(duration) is not int or duration < 1:
            raise ValueError("A bout needs a positive number of movements")
        self.duration = duration
        self.selector = ReinforcedChoice(len(self.members), rates, learn)
        factor = torch.as_tensor(scale, dtype=torch.float32)
        if not factor.isfinite().all() or factor.ndim not in (0, 2):
            raise ValueError("Use a finite scalar or one multiplier per body")
        self.register_buffer("factor", factor.detach().clone())

    def initial(self, layout, genes):
        if self.factor.ndim and self.factor.shape != layout.shape:
            raise ValueError("One feedback scale per body")
        choice = initial_choices(self.selector, layout, len(self.members))
        state = {}
        self.put(state, "choice", choice)
        return self.initial_members(layout, genes, state)

    def forward(self, observations, memory, genes, rng):
        private = self.get(memory, "choice")
        reading = observations["internal"].amin(-1) * self.factor
        choice, signals = choose_for_duration(
            self.selector, private, reading, rng, duration=self.duration
        )
        code, parts = self.propose(observations, memory)
        state = {}
        self.put(state, "choice", choice)
        return self.enact(parts, code, state, choice["index"], rng, signals)

"""Learn when to depart from a discrete motor proposal using private signals."""

from __future__ import annotations

import torch
from torch import nn

from alife.core import Decision
from alife.neural.regulation import Regulator, reservoirs
from alife.neural.routes import MapSpec, RouteController

DEFAULT = MapSpec()


def mix_commands(scores, rate, chance, draws):
    """Mix uniform and tied-maximum distributions with common motor draws.

    A random draw can still select a maximum. The policy gradient must use
    the full probability of the movement including both ways to choose it.
    """
    if (
        scores.ndim < 1
        or not scores.shape[-1]
        or not scores.is_floating_point()
        or rate.shape != scores.shape[:-1]
        or not rate.is_floating_point()
        or chance.shape != rate.shape
        or draws.shape != scores.shape
    ):
        raise ValueError("Use one exploration rate and draw per set of motor scores")
    best = scores == scores.amax(-1, keepdim=True)
    uniform = chance < rate
    options = best | uniform.unsqueeze(-1)
    choice = draws.masked_fill(~options, -1).argmax(-1)
    selected = choice.unsqueeze(-1)
    optimal = best.to(rate.dtype) / best.sum(-1, keepdim=True)
    probability = torch.lerp(
        optimal, torch.full_like(optimal, 1 / scores.shape[-1]), rate.unsqueeze(-1)
    )
    logs = probability.clamp_min(torch.finfo(rate.dtype).tiny).log()
    return choice, {
        "probability": probability,
        "log_prob": logs.gather(-1, selected).squeeze(-1),
        "entropy": -(probability * logs).sum(-1),
        "uniform": uniform,
        "departure": ~best.gather(-1, selected).squeeze(-1),
    }


class ExplorationRate(nn.Module):
    """Actor and critic independent of the number of available commands."""

    def __init__(self, features, *, hidden=24, pools=4, frames=3):
        super().__init__()
        self.gland = Regulator(
            features, hidden, reservoirs(pools), frames=frames, period=1
        )
        self.actor = nn.Linear(pools, 1)
        self.critic = nn.Sequential(
            nn.Linear(features + pools, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def initial(self, layout):
        return self.gland.initial(layout)

    def forward(self, frame, state):
        updated = self.gland(frame, state)
        levels = updated["pool"]
        rate = self.actor(levels).squeeze(-1).sigmoid()
        value = self.critic(torch.cat((frame, levels), -1)).squeeze(-1)
        return updated, rate, value


class ExploringRoutes(RouteController):
    """A regulator can interrupt the planner while retaining normal learning."""

    def __init__(
        self,
        encoder,
        actions,
        regulation,
        spec=DEFAULT,
        *,
        fixed=None,
        mask_stores=False,
    ):
        super().__init__(encoder, actions, spec)
        if regulation.gland.features != spec.width + 2 * spec.outcomes + 2:
            raise ValueError("Regulator must match the sensory and internal channels")
        self.regulation = regulation
        self.mask_stores = mask_stores
        if fixed is not None:
            fixed = torch.as_tensor(fixed, dtype=torch.float32).detach().clone()
            if fixed.ndim not in (0, 2) or not ((fixed >= 0) & (fixed <= 1)).all():
                raise ValueError("Use valid fixed probabilities per body")
        self.register_buffer("fixed", fixed, persistent=False)

    def initial(self, layout, genes):
        if (
            self.fixed is not None
            and self.fixed.ndim
            and self.fixed.shape != layout.shape
        ):
            raise ValueError("Use one fixed exploration rate per body")
        return {**super().initial(layout, genes), **self.regulation.initial(layout)}

    def forward(self, observations, memory, genes, rng):
        code = self.encoder.encode(observations["texture"])
        # Always plan under the body's actual needs. Intervene only at
        # the direct interoceptive input to the regulator.
        state, _, scores = self.evaluate(observations, memory, code)
        links = state["destinations"]
        here = state["cursor"][..., None, None].expand(
            *scores.shape[:-1], 1, self.map.actions
        )
        known = (
            links.gather(-2, here)
            .squeeze(-2)
            .ge(0)
            .to(code.dtype)
            .mean(-1, keepdim=True)
        )
        stores = observations["internal"]
        if self.mask_stores:
            stores = torch.full_like(stores, 0.5)
        frame = torch.cat(
            (
                code,
                stores,
                observations["intake"],
                scores.amax(-1, keepdim=True),
                known,
            ),
            -1,
        )
        changes, rate, value = self.regulation(frame, memory)
        if self.fixed is not None:
            rate = self.fixed.expand_as(rate)
        draws = rng.uniform(*scores.shape, dtype=scores.dtype)
        chance = rng.fork("explore").uniform(*rate.shape, dtype=rate.dtype)
        motor, signals = mix_commands(scores, rate, chance, draws)
        updated = self.commit(memory, state, code, motor)
        return Decision(
            {"motor": motor},
            {**updated, **changes},
            {
                **signals,
                "rate": rate,
                "value": value,
                "scores": scores,
                "levels": changes["pool"],
                "frame": frame,
            },
        )

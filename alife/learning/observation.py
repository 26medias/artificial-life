"""Roll out two independent controllers across a shared sequence of stores."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import Layout, RandomStream
from alife.habitats.sampling import benefit
from alife.habitats.shared_patch import (
    RESIDENT,
    VISITOR,
    arrange,
    observe,
    ports,
    take,
)
from alife.learning.returns import actor_critic
from alife.neural.sites import categorical


@dataclass
class Trial:
    fields: dict[str, Tensor]

    @property
    def layout(self):
        stock = self.fields["stock"]
        return Layout(*stock.shape[:2], stock.device, stock.dtype)

    def copy_(self, other):
        for key, value in self.fields.items():
            value.copy_(other.fields[key])


def batch(cfg, layout, seed, index):
    rng = RandomStream(seed, layout.device, "shared", str(index))
    trial = Trial(arrange(cfg, layout, rng.fork("habitat")))
    draws = rng.fork("choices").uniform(cfg.steps, layout.worlds, 2, dtype=layout.dtype)
    return trial, draws


@dataclass
class Exposure:
    memory: dict[str, Tensor]
    first: Tensor
    choices: Tensor
    history: list[dict[str, Tensor]]


def decision(
    brain, cfg, fields, tick, group, feedback, state, draw, *, visibility="full"
):
    obs = observe(cfg, fields, tick, group, feedback, visibility=visibility)
    return brain.step(obs, state, {}, draw=draw)


def record(choice):
    s = choice.signals
    return {
        "action": choice.actions["site"],
        **{
            k: s[k]
            for k in ("log_prob", "value", "entropy", "forecast", "field_error")
            if k in s
        },
    }


def expose(
    cfg,
    trial,
    draws,
    resident,
    visitor,
    *,
    visibility="full",
    reverse=False,
    random=False,
):
    """Run both actors up to the visitor's first intake, preserving private state."""
    layout = trial.layout
    r = resident.initial(layout, {})
    v = visitor.initial(layout, {})
    zero = layout.zeros(2)
    feedback = zero
    fields = trial.fields
    first, choices, history = [], [], []
    for t in range(cfg.opening):
        requested = decision(
            visitor,
            cfg,
            fields,
            t,
            VISITOR,
            zero,
            v,
            draws[t, :, 1:],
            visibility=visibility,
        )
        v = requested.memory
        history.append(record(requested))
        # The resident never optimizes a joint objective. Once its access
        # closes, its subsequent decisions cannot affect any store.
        with torch.no_grad():
            action = None
            if t < cfg.access:
                if random:
                    probs = torch.full_like(fields["stock"], 1 / cfg.sites)
                    action = categorical(probs, draws[t, :, :1])
                else:
                    choice = decision(
                        resident, cfg, fields, t, RESIDENT, feedback, r, draws[t, :, :1]
                    )
                    r = choice.memory
                    action = choice.actions["site"]
                choices.append(action)
            stock, feedback = take(cfg, fields, t, action, reverse=reverse)
            fields = {**fields, "stock": stock}
            if t < cfg.access:
                first.append(benefit(feedback))
    return Exposure(v, torch.stack(first), torch.stack(choices), history)


def meals(cfg, trial, draws, visitor, memory, *, history=(), before=None):
    """All stock is replenished. There is no resident input to this segment."""
    layout = trial.layout
    fields = trial.fields
    feedback = layout.zeros(2)
    sequence = list(history)
    outcomes = []
    probabilities = []
    orders = []
    for t in range(cfg.opening, cfg.steps):
        if before is not None:
            memory, feedback = before(t - cfg.opening, memory, feedback)
        x = decision(
            visitor, cfg, fields, t, VISITOR, feedback, memory, draws[t, :, 1:]
        )
        memory = x.memory
        sequence.append(record(x))
        choice = x.actions["site"]
        stock, feedback = take(cfg, fields, t, choice)
        fields = {**fields, "stock": stock}
        outcomes.append(feedback)
        # Material identity and hidden values are strictly observer-side.
        order = ports(fields, t, VISITOR)
        orders.append(order.gather(-1, choice.unsqueeze(-1)).squeeze(-1))
        probs = x.signals["logits"].detach().softmax(-1)
        probabilities.append((probs * fields["rich"].gather(-1, order)).sum(-1))
    return {
        **{k: torch.stack([step[k] for step in sequence]) for k in sequence[0]},
        "feedback": torch.stack(outcomes),
        "beneficial": torch.stack(probabilities),
        "material": torch.stack(orders),
    }


def objective(cfg, trial, draws, resident, visitor, fit):
    watching = expose(cfg, trial, draws, resident, visitor)
    log = meals(cfg, trial, draws, visitor, watching.memory, history=watching.history)
    reward = benefit(log["feedback"])
    early = torch.zeros_like(log["value"][: cfg.opening])
    loss, stats = actor_critic(
        log["log_prob"],
        log["value"],
        torch.cat([early, reward]),
        log["entropy"],
        gamma=fit.discount,
        trace=fit.trace,
        entropy_weight=fit.entropy,
    )
    forecast = (log["forecast"][cfg.opening :] - log["feedback"]).square().mean()
    loss = loss + fit.prediction * forecast
    if "field_error" in log:
        error = log["field_error"].mean()
        loss = loss + fit.reconstruction * error
        stats["reconstruction"] = error.detach()
    stats.update(
        forecast=forecast.detach(),
        first=log["beneficial"][0].mean(),
        later=log["beneficial"][-1].mean(),
        net=reward.mean(),
        resident=watching.first[-1].mean(),
    )
    return loss, stats

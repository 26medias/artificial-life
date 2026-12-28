"""Learn to balance hunger and injury using post-action survival alone."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import RandomStream, select
from alife.habitats.current import Flow, traced_stream
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic


@dataclass(frozen=True)
class Life:
    flow: Flow
    reserves: torch.Tensor

    def copy_(self, other):
        self.flow.copy_(other.flow)
        self.reserves.copy_(other.reserves)


def batch(cfg, meal, layout, seed, index):
    life, draws, _ = traced_batch(cfg, meal, layout, seed, index)
    return life, draws


def traced_batch(cfg, meal, layout, seed, index):
    """Preserve source lanes for analysis without adding them to Life."""
    rng = RandomStream(seed, layout.device, "reserves", str(index))
    flow, lanes = traced_stream(cfg, layout, rng.fork("stream"))
    levels = meal.stores.start(layout, rng.fork("reserves"))
    draws = rng.fork("choice").uniform(cfg.steps, *layout.shape, dtype=layout.dtype)
    return Life(flow, levels), draws, lanes


def rollout(
    brain,
    meal,
    life,
    draws,
    *,
    internal=True,
    block_recall=False,
    readings=None,
    levels=None,
    forced=None,
):
    """Record the whole trajectory. An inactive slot cannot resume or earn a return."""
    layout = life.flow.layout
    state = brain.initial(layout, {})
    feedback = layout.zeros(2)
    active = layout.founders()
    stores = life.reserves
    log = []
    for t in range(len(life.flow.surfaces)):
        sensed = meal.stores.sense(stores)
        report = sensed if internal else torch.full_like(sensed, 0.5)
        if readings is not None:
            report = readings[t]
        observation = {
            "feedback": feedback,
            "sites": life.flow.surfaces[t],
            "internal": report,
        }
        d = brain.step(
            observation,
            state,
            draw=None if draws is None else draws[t],
            block_recall=block_recall,
            levels=None if levels is None else levels[t],
            forced=None if forced is None else forced[t],
        )
        state = d.memory
        action = select(active, d.actions["intake"])
        after, alive, feedback = meal.settle(
            stores, active, life.flow.consequences[t], action
        )
        log.append(
            {
                "active": active,
                "alive": alive,
                "before": stores,
                "after": after,
                "sensed": sensed,
                "report": report,
                "feedback": feedback,
                "choice": action,
                **{
                    k: d.signals[k]
                    for k in (
                        "logp",
                        "entropy",
                        "value",
                        "reconstruction",
                        "levels",
                        "drive",
                        "probability",
                        "recall",
                    )
                },
            }
        )
        active, stores = alive, after
    return {k: torch.stack([row[k] for row in log]) for k in log[0]}


def objective(record, fit, *, grounded=False):
    active = record["active"]
    alive = record["alive"]
    loss, stats = actor_critic(
        record["logp"],
        record["value"],
        alive.to(record["value"].dtype),
        record["entropy"],
        active=active,
        continues=alive,
        gamma=fit.gamma,
        trace=fit.trace,
        entropy_weight=fit.entropy,
    )

    def average(x):
        return select(active, x).sum() / active.sum().clamp_min(1)

    reconstruction = average(record["reconstruction"])
    error = average((record["levels"] - (1 - record["sensed"])).square().mean(-1))
    loss = loss + fit.reconstruct * reconstruction
    if grounded:
        loss = loss + fit.predict * error
    stats.update(
        {
            "lifetime": alive.float().sum(0).mean(),
            "survivors": alive[-1].float().mean(),
            "sampled": average(record["choice"].ne(0).float()),
            "injured": average(record["feedback"][..., 1]),
            "error": error.detach(),
            "reconstruction": reconstruction.detach(),
        }
    )
    return loss, stats


class Trainer(TrajectoryOptimizer):
    def __init__(self, brain, fit, meal, *, mode, graph=False):
        super().__init__(brain, fit, graph=graph)
        self.meal, self.mode = meal, mode

    def backward(self, schedule, draws):
        record = rollout(
            self.brain, self.meal, schedule, draws, internal=self.mode != "unfelt"
        )
        loss, stats = objective(record, self.config, grounded=self.mode == "grounded")
        loss.backward()
        return stats

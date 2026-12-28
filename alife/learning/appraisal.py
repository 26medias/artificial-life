"""Actor-critic learning under voluntary exposure and selective feedback."""

from __future__ import annotations

import torch

from alife.core import RandomStream
from alife.habitats.current import contact, stream
from alife.habitats.sampling import benefit
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic


def batch(cfg, layout, seed, index):
    rng = RandomStream(seed, layout.device, "current", str(index))
    flow = stream(cfg, layout, rng.fork("stream"))
    draws = rng.fork("act").uniform(cfg.steps, *layout.shape, dtype=layout.dtype)
    return flow, draws


def rollout(model, flow, draws, *, forced=None, levels=None, block_recall=False):
    layout = flow.layout
    memory = model.initial(layout, {})
    feedback = layout.zeros(2)
    journal = []
    for t in range(len(flow.surfaces)):
        observation = {"feedback": feedback, "sites": flow.surfaces[t]}
        decision = model.step(
            observation,
            memory,
            draw=None if draws is None else draws[t],
            forced=None if forced is None else forced[t],
            levels=None if levels is None else levels[t],
            block_recall=block_recall,
        )
        choice = decision.actions["intake"]
        feedback = contact(flow.consequences[t], choice)
        memory = decision.memory
        journal.append({**decision.signals, "choice": choice, "feedback": feedback})
    return {k: torch.stack([row[k] for row in journal]) for k in journal[0]}


def prediction_loss(forecast, feedback):
    """Squared prediction error on actual encounters. Refusal carries no target."""
    weight = feedback.sum(-1)
    error = (forecast - feedback).square().mean(-1)
    return (weight * error).sum() / weight.sum().clamp_min(1)


def objective(model, journal, cfg):
    feedback = journal["feedback"]
    net = benefit(feedback)
    loss, stats = actor_critic(
        journal["logp"],
        journal["value"],
        net,
        journal["entropy"],
        gamma=cfg.gamma,
        trace=cfg.trace,
        entropy_weight=cfg.entropy,
    )
    error = prediction_loss(journal["forecast"], feedback)
    reconstruction = journal["reconstruction"].mean()
    if model.mode in ("grounded", "decoded"):
        loss = loss + cfg.predict * error
    loss = loss + cfg.reconstruct * reconstruction
    stats.update(
        {
            "net": net.mean(),
            "intake": feedback.sum(-1).mean(),
            "harm": feedback[..., 1].mean(),
            "error": error.detach(),
            "reconstruction": reconstruction.detach(),
        }
    )
    return loss, stats


class AppraisalTrainer(TrajectoryOptimizer):
    def backward(self, schedule, draws):
        record = rollout(self.brain, schedule, draws)
        loss, stats = objective(self.brain, record, self.config)
        loss.backward()
        return stats

"""Private motor calibration and path integration relative to sensed events."""

from __future__ import annotations

import torch
from torch import nn

from alife.core import Controller, Decision
from alife.neural.regulation import Regulator, reservoirs


class MotionMemory(nn.Module):
    """Learn the motion of each command. Integrate displacement since each pulse.

    Components refer to stable sensory axes. There is no distinguished
    origin, world size or information about where a pulse came from.
    """

    def __init__(self, actions, dimensions, channels):
        super().__init__()
        if not all(type(n) is int and n >= 1 for n in (actions, dimensions, channels)):
            raise ValueError("Use positive counts of actions, axes and pulses")
        self.actions = actions
        self.dimensions = dimensions
        self.channels = channels

    def initial(self, layout):
        return {
            "command": layout.full(-1, dtype=torch.long),
            "samples": layout.zeros(self.actions, dtype=torch.long),
            "calibration": layout.zeros(self.actions, self.dimensions),
            "recorded": layout.zeros(self.channels, dtype=torch.bool),
            "displacement": layout.zeros(self.channels, self.dimensions),
        }

    def forward(self, state, movement, pulses):
        """Close the previous decision before opening any new records."""
        shape = state["command"].shape
        if (
            movement.shape != (*shape, self.dimensions)
            or pulses.shape != (*shape, self.channels)
            or state["calibration"].shape != (*shape, self.actions, self.dimensions)
        ):
            raise ValueError("Expected a movement and pulse vector per individual")
        used = state["command"].unsqueeze(-1) == torch.arange(
            self.actions, device=movement.device
        )
        samples = state["samples"] + used
        mean = state["calibration"]
        residual = movement.unsqueeze(-2) - mean
        rate = used.to(mean.dtype) / samples.clamp_min(1)
        mean = mean + rate.unsqueeze(-1) * residual
        pulse = pulses > 0
        old = state["recorded"]
        # A receipt is registered at the endpoint. Movement that caused it
        # belongs to previous records, never to the one just opened.
        displacement = torch.where(
            (old & ~pulse).unsqueeze(-1),
            state["displacement"] + movement.unsqueeze(-2),
            0.0,
        )
        return {
            "samples": samples,
            "calibration": mean,
            "recorded": old | pulse,
            "displacement": displacement,
        }, used


def bounded(vector):
    return vector * torch.rsqrt(1 + vector.square().sum(-1, keepdim=True))


def comparisons(memory, previous, movement, *, direction=1.0):
    """Invariant command features in any dimension, in the body's motor order."""
    motors = memory["calibration"]
    delta = bounded(memory["displacement"])
    travel = (motors * bounded(movement).unsqueeze(-2)).sum(-1)
    # Only these projections know the direction of an accumulated record.
    projection = (motors.unsqueeze(-2) * delta.unsqueeze(-3)).sum(-1)
    features = torch.stack(
        (
            (memory["samples"] > 0).to(motors.dtype),
            previous.to(motors.dtype),
            motors.norm(dim=-1),
            travel,
        ),
        -1,
    )
    return delta.norm(dim=-1), torch.cat((features, projection * direction), dim=-1)


class MotorScorer(nn.Module):
    """One recurrent regulator and one shared score function over possible actions."""

    def __init__(self, width, channels, *, hidden=48, pools=4, frames=3):
        super().__init__()
        if not all(type(n) is int and n > 0 for n in (width, channels, hidden)):
            raise ValueError("Use positive network dimensions")
        self.width = width
        self.channels = channels
        frame = width + 4 * channels
        self.gland = Regulator(
            frame, hidden, reservoirs(pools), frames=frames, period=1
        )
        self.actor = nn.Sequential(
            nn.Linear(frame + pools + 4 + channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(frame + pools, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, frame, options, memory, *, block_pool=False):
        state = self.gland(frame, memory)
        pool = state["pool"]
        common = torch.cat((frame, torch.zeros_like(pool) if block_pool else pool), -1)
        expanded = common.unsqueeze(-2).expand(*options.shape[:-1], -1)
        scores = self.actor(torch.cat((expanded, options), -1)).squeeze(-1)
        value = self.critic(common).squeeze(-1)
        return scores, value, state


def sample_scores(scores, draws):
    """One matched draw per command. Uniform scores recover the largest draw."""
    if scores.shape != draws.shape or not scores.is_floating_point():
        raise ValueError("Use one floating-point score and draw per command")
    logp = torch.log_softmax(scores, -1)
    perturb = -(-draws.clamp_min(torch.finfo(draws.dtype).tiny).log()).log()
    action = (scores.detach() + perturb).argmax(-1)
    return action, {
        "probability": logp.exp(),
        "log_prob": logp.gather(-1, action.unsqueeze(-1)).squeeze(-1),
        "entropy": -(logp.exp() * logp).sum(-1),
    }


CONDITIONS = (
    "intact",
    "erase",
    "reverse",
    "uniform",
    "no_pool",
    "no_texture",
    "no_stores",
    "no_motion",
)


class MotionController(Controller):
    """Decide from local sensation, private experience and measured movement."""

    def __init__(self, encoder, network, actions, dimensions, *, condition="intact"):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError("Unknown motion intervention")
        self.encoder = encoder
        self.network = network
        self.traces = MotionMemory(actions, dimensions, network.channels)
        self.condition = condition

    def initial(self, layout, genes):
        return {**self.traces.initial(layout), **self.network.gland.initial(layout)}

    def forward(self, observations, memory, genes, rng):
        pulse = observations["intake"]
        movement = observations["motion"]
        if self.condition == "no_motion":
            movement = torch.zeros_like(movement)
        state, previous = self.traces(memory, movement, pulse)
        direction = {"erase": 0.0, "reverse": -1.0}.get(self.condition, 1.0)
        distance, options = comparisons(state, previous, movement, direction=direction)
        code = self.encoder.encode(observations["texture"])
        if self.condition == "no_texture":
            code = torch.zeros_like(code)
        stores = observations["internal"]
        if self.condition == "no_stores":
            stores = torch.full_like(stores, 0.5)
        frame = torch.cat(
            (code, stores, pulse, state["recorded"].to(code.dtype), distance), -1
        )
        scores, value, regulation = self.network(
            frame, options, memory, block_pool=self.condition == "no_pool"
        )
        if self.condition == "uniform":
            scores = torch.zeros_like(scores)
        draws = rng.uniform(*scores.shape, dtype=scores.dtype)
        command, stats = sample_scores(scores, draws)
        return Decision(
            {"motor": command},
            {**state, **regulation, "command": command},
            {
                **stats,
                "value": value,
                "scores": scores,
                "frame": frame,
                "comparisons": options,
                "levels": regulation["pool"],
            },
        )

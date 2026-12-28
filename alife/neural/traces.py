"""A shared motor and emission controller with private, recurrent sensory state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Controller, Decision
from alife.neural.encoding import PointCodec
from alife.neural.heredity import CircuitSpec, InheritedCell
from alife.neural.regulation import Regulator, reservoirs
from alife.neural.sites import categorical


def surface_readings(obs):
    """The same eight physical readings in learned and inherited controllers."""
    sites = obs["sites"]
    return torch.cat(
        (
            obs["center"].unsqueeze(-1),
            sites.mean(-1, keepdim=True),
            sites.abs().mean(-1, keepdim=True),
            obs["scent"],
            obs["feedback"],
            obs["last_touch"].unsqueeze(-1),
        ),
        -1,
    )


@dataclass(frozen=True)
class TraceSpec:
    latent: int = 6
    working: int = 24
    pools: int = 2

    def __post_init__(self):
        if min(self.latent, self.working) < 1 or self.pools < 2:
            raise ValueError("Invalid trace control structure")


class TraceBrain(Controller):
    """A shared preference over two equivalent ports and a separate secretion motor.

    The skin samples all surface and chemical channels. A scalar motor preference
    can favor either material. The controller never receives actor labels, time,
    another body's measurements, or the energy used for optimization.
    """

    def __init__(self, spec: TraceSpec, *, greedy=False):
        super().__init__()
        self.spec = spec
        self.greedy = greedy
        self.sense = PointCodec(8, spec.latent, 16)
        self.regulation = Regulator(spec.latent, 12, reservoirs(spec.pools), period=1)
        self.cell = nn.GRUCell(spec.latent + spec.pools, spec.working)
        d = spec.working + spec.pools
        self.preference = nn.Linear(d, 1)
        self.emit = nn.Linear(d, 3)
        self.value = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 1))

    def initial(self, layout, genes):
        return {
            "working": layout.zeros(self.spec.working),
            **self.regulation.initial(layout),
        }

    def step(
        self, obs, memory, draws=None, *, block_regulation=False, block_working=False
    ):
        sites = obs["sites"]
        x = surface_readings(obs)
        z = self.sense.encode(x)
        state = self.regulation(z, memory)
        if block_regulation:
            state["pool"] = torch.zeros_like(state["pool"])
            state["drive"] = torch.zeros_like(state["drive"])
        h = memory["working"]
        if block_working:
            h = torch.zeros_like(h)
        updated = self.cell(
            torch.cat((z, state["pool"]), -1).flatten(0, 1), h.flatten(0, 1)
        ).reshape_as(h)
        state["working"] = updated
        context = torch.cat([updated, state["pool"]], -1)
        motor = self.preference(context) * sites
        emission = self.emit(context)
        signals = {
            "reconstruction": (self.sense.decode(z) - x).square().mean(-1),
            "concentrations": state["pool"],
            "value": self.value(context).squeeze(-1),
        }
        actions = {}
        for i, (name, logits) in enumerate((("port", motor), ("emit", emission))):
            logp = logits.log_softmax(-1)
            p = logp.exp()
            choice = (
                logits.argmax(-1) if draws is None else categorical(p, draws[..., i])
            )
            actions[name] = choice
            signals[name + "_probability"] = p
            signals[name + "_logp"] = logp.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
            signals[name + "_entropy"] = -(p * logp).sum(-1)
        return Decision(actions, state, signals)

    def forward(self, observations, memory, genes, rng):
        sites = observations["sites"]
        draws = (
            None if self.greedy else rng.uniform(*sites.shape[:2], 2, dtype=sites.dtype)
        )
        return self.step(observations, memory, draws)


class HeritableTraceBrain(Controller):
    """Use inherited motor and recurrent synapses, with deterministic actions."""

    def __init__(self, hidden=8, retention=0.7):
        super().__init__()
        self.spec = CircuitSpec(8, hidden, 3, retention)
        self.cell = InheritedCell(self.spec)

    def initial(self, layout, genes):
        return self.cell.initial(layout)

    def forward(self, observations, memory, genes, rng):
        out, state = self.cell(surface_readings(observations), memory, genes)
        ports = out[..., :1] * observations["sites"]
        releases = torch.cat([torch.zeros_like(out[..., :1]), out[..., 1:]], -1)
        return Decision(
            {"port": ports.argmax(-1), "emit": releases.argmax(-1)},
            state,
            {"drive": out, "activity": state["activity"]},
        )

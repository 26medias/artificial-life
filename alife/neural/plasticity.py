"""Regulate distinct private learning rates from the same sensory history."""

from __future__ import annotations

import math

import torch
from torch import nn

from alife.neural.encoding import AttentionPool, PointCodec
from alife.neural.regulation import Kinetics, Regulator, reservoirs
from alife.neural.sites import categorical


class SynapticGain(nn.Module):
    """A shared network drives bounded individual changes in plasticity.

    The only outputs to the learner are nonnegative multipliers. They cannot
    choose a direction, alter the reinforcement signal or write a trace.
    Tied mode averages the unconstrained outputs before bounding them.
    """

    def __init__(
        self,
        channels,
        context,
        outputs,
        *,
        latent=5,
        hidden=16,
        signals=4,
        frames=3,
        limit=3.0,
        direct=False,
        tied=False,
        budgeted=False,
    ):
        super().__init__()
        if (
            min(channels, context, outputs, latent, hidden, frames) < 1
            or signals < 2
            or not math.isfinite(limit)
            or limit <= 1
        ):
            raise ValueError(
                "Positive widths, at least two internal signals and a gain limit above one required"
            )
        self.channels = channels
        self.context = context
        self.outputs = outputs
        self.limit = limit
        self.tied = tied
        self.budgeted = budgeted
        if budgeted and (tied or outputs < 2):
            raise ValueError("A budgeted gain needs multiple independent outputs")
        self.codec = PointCodec(channels, latent, hidden)
        self.attend = AttentionPool(latent, context, latent)
        system = (
            Kinetics(torch.zeros(signals), torch.ones(signals))
            if direct
            else reservoirs(signals)
        )
        self.regulator = Regulator(
            latent + context, hidden, system, frames=frames, period=1
        )
        self.readout = nn.Linear(signals, outputs)
        # Start at unit gain or equal shares of a common budget.
        nn.init.zeros_(self.readout.weight)
        nn.init.constant_(self.readout.bias, -math.log(limit - 1))

    def initial(self, layout):
        return self.regulator.initial(layout)

    def sample(self, gain, draws):
        """All-or-none changes with the proposed gain in expectation.

        In budgeted mode a single categorical draw selects the block.
        Otherwise each block receives an independent draw. Returns the
        applied gains, joint log probability and conditional entropy.
        """
        shape = gain.shape[:-1] if self.budgeted else gain.shape
        if draws.shape != shape or gain.shape[-1] != self.outputs:
            raise ValueError("Draw shape does not match the gain distribution")
        p = gain / self.limit
        if self.budgeted:
            selected = categorical(p, draws).unsqueeze(-1)
            applied = torch.zeros_like(gain).scatter_(-1, selected, self.limit)
            log = p.clamp_min(1e-12).log()
            return applied, log.gather(-1, selected).squeeze(-1), -(p * log).sum(-1)
        event = draws < p
        applied = event.to(gain.dtype) * self.limit
        log_yes = p.clamp_min(1e-12).log()
        log_no = (1 - p).clamp_min(1e-12).log()
        log_prob = torch.where(event, log_yes, log_no).sum(-1)
        entropy = -(p * log_yes + (1 - p) * log_no).sum(-1)
        return applied, log_prob, entropy

    def encode(self, local, context, *, uniform=False):
        """Pool the current sites before applying any persistent dynamics."""
        if (
            local.ndim < 3
            or local.shape[-2] < 1
            or local.shape[-1] != self.channels
            or context.shape != (*local.shape[:-2], self.context)
        ):
            raise ValueError("Supply local sites and a private context for every body")
        z = self.codec.encode(local)
        pooled, weight = self.attend(z, context)
        if uniform:
            weight = torch.full_like(weight, 1 / weight.shape[-1])
            pooled = self.attend.value(z).mean(-2)
        return torch.cat((pooled, context), -1), z, weight

    def propose(self, pool):
        raw = self.readout(pool)
        if self.tied:
            raw = raw.mean(-1, keepdim=True).expand_as(raw)
        return self.limit * (raw.softmax(-1) if self.budgeted else raw.sigmoid())

    def forward(self, local, context, state, *, reconstruct=False, uniform=False):
        """Local readings have axes [world, slot, site, channel]."""
        if local.ndim != 4 or state["phase"].shape != local.shape[:2]:
            raise ValueError("Supply one sensory field per body")
        frame, z, weight = self.encode(local, context, uniform=uniform)
        new = self.regulator(frame, state)
        gain = self.propose(new["pool"])
        signals = {
            "proposed": gain,
            "attention": weight,
            "embedding": frame,
            "pool": new["pool"],
            "drive": new["drive"],
        }
        if reconstruct:
            signals["reconstruction"] = (
                (self.codec.decode(z) - local.detach()).square().mean(-2)
            )
        return gain, new, signals

"""Sensory regulation of private synaptic retention."""

from __future__ import annotations

import torch
from torch import nn

from alife.neural.encoding import PointCodec
from alife.neural.modulation import Modulator


class RetentionGate(nn.Module):
    """Encode an organism-local frame and regulate the decay of learned weights.

    A single readout from the internal pools can change the amount retained
    at the current decision. It has no output for action direction, reward,
    predictions or the sign of a weight update. An experimental override
    intervenes on this readout only. Internal dynamics continue as usual.
    """

    def __init__(self, width, latent, hidden, kind, *, maximum_decay=0.25):
        super().__init__()
        if min(width, latent, hidden) < 1 or not 0 < maximum_decay <= 1:
            raise ValueError("Use positive sizes and bounded decay")
        self.width = width
        self.maximum_decay = maximum_decay
        self.codec = PointCodec(width, latent, hidden)
        self.modulation = Modulator(latent, kind, hidden)

    def initial(self, layout):
        return self.modulation.initial(layout)

    def forward(
        self, frame, state, *, override=None, override_mask=None, reconstruct=False
    ):
        if frame.shape[-1] != self.width or frame.shape[:-1] != state["phase"].shape:
            raise ValueError("Expected one local sensory frame per organism")
        encoded = self.codec.encode(frame)
        signal, new = self.modulation(encoded, state)
        keep = 1 - self.maximum_decay * (1 - signal)
        emission = {
            "embedding": encoded,
            "drive": new["drive"],
            "pool": new["pool"],
            "proposed": keep,
        }
        if override is not None:
            if override.shape != keep.shape:
                raise ValueError("Need one retention level per organism")
            value = override.clamp(0, 1)
            if override_mask is None:
                keep = value
            else:
                if (
                    override_mask.shape != keep.shape
                    or override_mask.dtype != torch.bool
                ):
                    raise ValueError("Supply a boolean intervention mask per organism")
                keep = torch.where(override_mask, value, keep)
        elif override_mask is not None:
            raise ValueError("A mask requires a replacement value")
        if reconstruct:
            residual = self.codec.decode(encoded) - frame.detach()
            emission["reconstruction"] = torch.mean(residual.square(), dim=-1)
        return keep, new, {**emission, "retention": keep}

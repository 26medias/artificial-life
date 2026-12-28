"""Attach a frozen temporal eye to an organism with private memory and physiology."""

from __future__ import annotations

import torch

from alife.core import Decision
from alife.neural.looming import TemporalRing
from alife.neural.navigation import Navigation, Navigator


class RetinalNavigator(Navigator):
    """Receive successive spectral panoramas and measurements of one's own body.

    Retinal predictions refer to future touch without a new motor decision.
    All innate and learned significance of a contact remains outside the eye.
    """

    def __init__(
        self, spec: Navigation, encoder: TemporalRing, *, snapshot=False, **kwargs
    ):
        eye = encoder.spec
        if spec.channels != eye.channels or spec.latent != eye.latent + eye.horizon:
            raise ValueError(
                "Match the image channels and the width of the encoded forecast"
            )
        super().__init__(spec, **kwargs)
        self.codec = encoder.requires_grad_(False)
        self.snapshot = snapshot
        self.read_forecast = True

    def initial(self, layout, genes):
        frames = self.codec.spec.frames
        return {
            **super().initial(layout, genes),
            "panoramas": layout.zeros(frames - 1, self.spec.rays, self.spec.channels),
        }

    def visual(self, obs, intervention):
        image = obs["spectrum"]
        present = image.square().sum(-1) > 0
        clip = obs["clip"]
        latent = self.codec.encode(clip)
        forecast = self.codec.contact(latent)
        if not self.read_forecast:
            forecast = torch.zeros_like(forecast)
        # The actor gets the local embedding and the evidence for each skin
        # interval at that bearing. Neither input assigns a value to touch.
        z = torch.cat(((latent / 2).tanh(), (forecast / 6).tanh()), -1)
        error = (self.codec.decode(latent) - clip).square().mean((-3, -2, -1))
        return present, z, self.key(image), error

    def frames(self, image, memory, intervention):
        old = memory["panoramas"]
        if intervention == "reset":
            old = torch.zeros_like(old)
        if intervention in ("no_vision", "no_spectrum"):
            image = torch.zeros_like(image)
            old = torch.zeros_like(old)
        history = torch.cat((old, image.unsqueeze(-3)), -3)
        if self.snapshot or intervention == "no_motion":
            clip = image.unsqueeze(-3).expand_as(history)
        else:
            clip = history
        return image, clip, history[..., 1:, :, :].contiguous()

    def step(
        self, obs, memory, genes, *, draw=None, intervention="intact", forced=None
    ):
        image, clip, recent = self.frames(obs["spectrum"], memory, intervention)
        data = {**obs, "spectrum": image, "clip": clip}
        out = super().step(
            data, memory, genes, draw=draw, intervention=intervention, forced=forced
        )
        return Decision(out.actions, {**out.memory, "panoramas": recent}, out.signals)

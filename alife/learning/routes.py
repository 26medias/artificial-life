"""Learn a code from local mixtures without seeing movement or nutrients."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.functional import mse_loss

from alife.neural.encoding import PointCodec


@dataclass(frozen=True)
class Fit:
    channels: int = 12
    inputs: int = 5
    width: int = 5
    hidden: int = 32
    noise: float = 0.035
    lr: float = 0.01
    batches: int = 384
    batch: int = 256
    check: int = 4096


FIT = Fit()


def create(spec=FIT):
    return PointCodec(spec.channels, spec.width, spec.hidden)


def train(seed, spec=FIT):
    """Use independent samples from a fixed mixture law, all on CPU."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = create(spec)
        mixture = torch.linalg.qr(
            torch.randn(spec.channels, spec.inputs)
        ).Q.contiguous()
        optim = torch.optim.Adam(model.parameters(), lr=spec.lr)

        def batch(n):
            clean = (2 * torch.rand(n, spec.inputs) - 1) @ mixture.T
            return clean + spec.noise * torch.randn_like(clean), clean

        losses = []
        for _ in range(spec.batches):
            noisy, clean = batch(spec.batch)
            loss = mse_loss(model(noisy), clean)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(loss.item())
        noisy, clean = batch(spec.check)
        with torch.no_grad():
            predicted = model.decode(model.encode(noisy))
            report = {
                "held_out": mse_loss(predicted, clean).item(),
                "noisy": mse_loss(noisy, clean).item(),
                "zero": clean.square().mean().item(),
                "losses": losses,
            }
    return mixture, model.eval().requires_grad_(False), report

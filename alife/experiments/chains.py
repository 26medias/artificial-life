"""Pass a learned choice through fresh individuals with no personal outcome."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Layout, RandomStream
from alife.experiments.observation import METHODS, SEEDS
from alife.habitats.shared_patch import (
    RESIDENT,
    VISITOR,
    Patch,
    arrange,
    observe,
    ports,
    take,
)

TYPES = (*METHODS, "mixed")
CONDITIONS = ("intact", "hidden", "broken")


@dataclass(frozen=True)
class Design:
    pairs: int = 2048
    length: int = 16
    cut: int = 5
    seed: int = 145019

    def __post_init__(self):
        if self.pairs < 1 or not 1 <= self.cut <= self.length:
            raise ValueError(
                "Use positive pairs and an interrupted transfer within the chain"
            )

    def patch(self):
        # Each observation phase consists of eight intakes and a final
        # view of the stores. The next phase starts at fully renewed stock.
        return Patch(meals=1)


DEFAULT = Design()


def schedule(method, index, length):
    """An individual uses a single frozen controller for both stages of its life."""
    if method not in TYPES or index < 0 or index >= len(SEEDS):
        raise ValueError("Unknown chain type or fit")
    if method == "mixed":
        return [
            (METHODS[j % len(METHODS)], SEEDS[(index + j) % len(SEEDS)])
            for j in range(length)
        ]
    return [(method, SEEDS[index])] * length


class Pairs:
    """One trajectory and its opposite founder share all exogenous draws."""

    def __init__(self, cfg, index, device):
        self.cfg = cfg
        self.patch = cfg.patch()
        self.stream = RandomStream(cfg.seed + index, device, "chains")
        self.layout = Layout(cfg.pairs, 1, torch.device(device))
        w, n, b = cfg.pairs, self.patch.sites, self.patch.bands
        self.signature = 2 * self.stream.fork("material").uniform(w, n, b) - 1
        good = self.stream.fork("assignment").uniform(w, 1, n).argsort(-1) < n // 2
        self.benefit = torch.cat([good, ~good], 0)

    def encounter(self, j):
        """New intake order, image noise and sampling draws at each transfer."""
        rng = self.stream.fork(str(j))
        f = arrange(
            self.patch, self.layout, rng.fork("materials"), signature=self.signature
        )
        # No hidden outcomes anywhere in the habitat after the founder.
        fields = {k: torch.cat([x, x], 0) for k, x in f.items() if k != "rich"}
        if j == 0:
            fields["rich"] = self.benefit
        u = rng.fork("draws").uniform(self.patch.access + 1, self.cfg.pairs, 2)
        return fields, torch.cat([u, u], 1)


def visit(
    patch,
    fields,
    draws,
    actor,
    memory,
    watcher,
    *,
    founder=False,
    mask_own=False,
    mask_view=False,
):
    """One block. Only the watcher's own private state continues to the next."""
    stock = fields["stock"]
    layout = Layout(*stock.shape[:2], stock.device, stock.dtype)
    zero = layout.zeros(2)
    taste = zero
    private = None if watcher is None else watcher.initial(layout, {})
    picks = []
    for t in range(patch.access + 1):
        if watcher is not None:
            seen = observe(
                patch,
                fields,
                t,
                VISITOR,
                zero,
                visibility="blank" if mask_view else "full",
            )
            private = watcher.step(seen, private, {}, draw=draws[t, :, 1:]).memory
        if t == patch.access:
            break
        obs = observe(
            patch,
            fields,
            t,
            RESIDENT,
            taste,
            amount=not founder,
            visibility="blank" if mask_own else "full",
        )
        decision = actor.step(obs, memory, {}, draw=draws[t, :, :1])
        memory = decision.memory
        if t == 0:
            probability = decision.signals["logits"].softmax(-1)
            order = ports(fields, 0, RESIDENT)
            # Return probability by material for measurement only.
            distribution = torch.zeros_like(probability).scatter(-1, order, probability)
        choice = decision.actions["site"]
        picks.append(ports(fields, t, RESIDENT).gather(-1, choice.unsqueeze(-1)))
        reduced, taste = take(patch, fields, t, choice, neutral=not founder)
        fields = {**fields, "stock": reduced}
    return private, torch.cat(picks, -1), distribution


@torch.inference_mode()
def sequence(pairs, founder, individuals, condition):
    """Return [individual, paired world, founder side, meal] sampled materials."""
    cfg = pairs.cfg
    if len(individuals) != cfg.length or condition not in CONDITIONS:
        raise ValueError(
            "Supply one controller at every transfer and a known condition"
        )
    actor = founder
    layout = Layout(2 * cfg.pairs, 1, pairs.layout.device)
    memory = founder.initial(layout, {})
    trials = []
    probabilities = []
    for j in range(cfg.length + 1):
        fields, draws = pairs.encounter(j)
        watcher = individuals[j] if j < cfg.length else None
        memory, picked, p = visit(
            pairs.patch,
            fields,
            draws,
            actor,
            memory,
            watcher,
            founder=(j == 0),
            mask_own=condition == "hidden" and j > 0,
            mask_view=condition == "broken" and j + 1 == cfg.cut,
        )
        actor = watcher
        trials.append(picked[:, 0].reshape(2, cfg.pairs, -1).transpose(0, 1))
        success = (p * pairs.benefit).sum(-1)
        probabilities.append(success.reshape(2, cfg.pairs).T)
    return torch.stack(trials).cpu(), torch.stack(probabilities).cpu()


def encode(tape):
    """Pack eight four-way choices into one integer, earliest choice in low bits."""
    if (
        tape.dtype != torch.long
        or tape.shape[-1] != 8
        or tape.min() < 0
        or tape.max() > 3
    ):
        raise ValueError("Expected eight integer choices among four materials")
    shift = 2 * torch.arange(8)
    return (tape << shift).sum(-1)


def decode(values):
    v = torch.as_tensor(values)
    if v.dtype != torch.long or v.min() < 0 or v.max() >= 2**16:
        raise ValueError("Incorrect packed intake sequence")
    return (v[..., None] >> (2 * torch.arange(8))) & 3


def archive(cfg, picks, p):
    if (
        p.shape != (cfg.length + 1, cfg.pairs, 2)
        or p.min() < 0
        or p.max() > 1.000001
        or not p.isfinite().all()
    ):
        raise ValueError("Invalid probability measurement")
    score = p.double().mean(-1)
    identical = ~picks.diff(dim=2).squeeze(2).any(-1)
    if not torch.allclose(score[0], torch.full_like(score[0], 0.5), atol=2e-7, rtol=0):
        raise ValueError("Different decision distribution before experience")
    if ((score[1:] - 0.5).abs()[identical[:-1]] > 2e-7).any():
        raise ValueError("A past difference crossed a pair with identical depletion")
    return {
        "meals": encode(picks).tolist(),
        "first": score.mean(-1).tolist(),
        "final": score[-1].tolist(),
    }

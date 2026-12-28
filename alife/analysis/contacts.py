"""Reconstruct private contact-clock memory from an individual's measurements."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Layout, select


@dataclass(frozen=True)
class History:
    """Contact slots in order, with -1 for padding after a block runs out.

    Axes are world, individual, block, event and optionally channel. Time is
    the tick on which the organism sensed the effect, including a final
    effect from the previous block if it arrives in the current one.
    """

    tick: torch.Tensor
    readings: torch.Tensor
    feedback: torch.Tensor

    @property
    def layout(self):
        x = self.readings
        return Layout(*x.shape[:2], x.device, x.dtype)

    def replay(self, module, *, initial=None, **traits):
        """Yield memory at each boundary for a component that advances on touch."""
        state = module.initial(self.layout) if initial is None else initial
        blocks, n = self.tick.shape[-2:]
        for i in range(blocks):
            for j in range(n):
                state = module.write(
                    state,
                    self.readings[:, :, i, j].contiguous(),
                    self.feedback[:, :, i, j].contiguous(),
                    (self.tick[:, :, i, j] >= 0).contiguous(),
                    **traits,
                )
            yield state


def pack(readings, feedback, block, *, offset=0):
    """Group tick-major batches into fixed windows, keeping only feedback.

    This is valid for modules whose private state is held without a reading.
    Modules with continuous decay need the elapsed time between events.
    """
    if (
        block < 1
        or offset < 0
        or feedback.ndim != 4
        or readings.ndim != 4
        or readings.shape[:3] != feedback.shape[:3]
        or readings.shape[0] % block
        or min(*readings.shape, feedback.shape[-1]) < 1
        or readings.device != feedback.device
    ):
        raise ValueError("Match whole tick blocks with one measurement per slot")
    n = readings.shape[0]

    def arrange(x):
        return x.transpose(0, 1).transpose(1, 2).unflatten(2, (n // block, block))

    valid = arrange(feedback).sum(-1) > 0
    count = valid.sum(-1).amax().item()
    clock = torch.arange(n, device=feedback.device).view(n // block, block)
    # Using the tick as the sorting key preserves contact order. Padding has
    # a larger key than every event, even when a block has no contacts.
    selected = torch.where(valid, clock, n).sort(-1).values[..., :count]
    mask = selected < n
    index = selected.remainder(block)

    def take(x):
        y = arrange(x)
        result = y.gather(3, index.unsqueeze(-1).expand(*index.shape, y.shape[-1]))
        return select(mask, result)

    return History(
        torch.where(mask, selected + offset, -1), take(readings), take(feedback)
    )


class Capture:
    """Record only the selected local ports. No reference to simulator state."""

    def __init__(self, signal="last_touch", outcome="feedback"):
        self.signal = signal
        self.outcome = outcome
        self.start = None
        self.readings = []
        self.effects = []

    def __call__(self, tick, observation):
        if self.start is None:
            self.start = tick
        if self.start + len(self.readings) != tick:
            raise ValueError("Missing or repeated observation")
        self.readings.append(observation[self.signal].detach().clone())
        self.effects.append(observation[self.outcome].detach().clone())

    def history(self, block):
        if self.start is None:
            raise ValueError("No recorded time steps")
        return pack(
            torch.stack(self.readings),
            torch.stack(self.effects),
            block,
            offset=self.start,
        )

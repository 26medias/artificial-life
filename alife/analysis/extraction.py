"""Replay access and depletion on fixed, complete contact histories."""

from __future__ import annotations

import torch
from torch import Tensor

from alife.spatial.cover import Cover


@torch.inference_mode()
def replay(
    cover: Cover, cells: int, path: Tensor, *, private=False, dtype=torch.float64
):
    """Return per-tick receipts at the same contacts, without rerunning policies.

    Path shape is [time, world, individual] with one valid cell per tick.
    Stock remains shared. When private is true each column has its own access
    history. All occupants make simultaneous demands on the available stock.
    """
    if (
        cells < 1
        or path.ndim != 3
        or not path.numel()
        or path.dtype != torch.long
        or path.min() < 0
        or path.max() >= cells
        or not dtype.is_floating_point
    ):
        raise ValueError("Expected one valid cell at each tick for every occupant")
    _, worlds, n = path.shape
    supply = torch.ones((worlds, cells), device=path.device, dtype=dtype)
    access = supply.new_full(
        (worlds, n, cells) if private else (worlds, cells), cover.initial
    )
    unit = supply.new_ones((worlds, n))
    receipts = []
    for row in path:
        if private:
            # Each row gets one opening per body. Separate columns avoid any
            # dependence on the ordering of floating additions to the same cell.
            at = row.unsqueeze(-1)
            access.mul_(1 - cover.closure)
            opening = (access.gather(2, at) + cover.wear).clamp_max_(1.0)
            access.scatter_(2, at, opening)
            request = opening * cover.rate
            total = torch.zeros_like(access).scatter_(2, at, request).sum(1)
            restored = supply + (1 - supply) * cover.refill
            settled = torch.minimum(total, restored)
            fraction = settled / total.clamp_min(torch.finfo(dtype).tiny)
            receipts.append(request.squeeze(-1) * fraction.gather(1, row))
            supply = restored - settled
        else:
            contacts = torch.zeros_like(supply).scatter_add_(1, row, unit)
            current = torch.stack([supply, access], -1)
            after, amount = cover.settle(current, contacts, contacts)
            supply, access = after.unbind(-1)
            receipts.append(amount.gather(1, row))
    return torch.stack(receipts)


def pack(path: Tensor, cells: int):
    """Hex-encode 16-bit cell differences in world and individual order."""
    if (
        path.ndim != 3
        or not path.numel()
        or path.dtype != torch.long
        or path.min() < 0
        or path.max() >= cells
        or not 0 < cells <= 65536
    ):
        raise ValueError("Use a nonempty history of 16-bit cell indices")
    series = path.movedim(0, -1).cpu()
    # Store the low and high bytes of deltas separately. This keeps equality
    # and wraparound exact, even across seams and after contact corrections.
    delta = series.diff(dim=-1, prepend=torch.zeros_like(series[..., :1])).remainder(
        65536
    )
    octets = (
        torch.cat([delta & 255, delta >> 8], -1).reshape(-1, 2 * len(path)).tolist()
    )
    return [bytes(row).hex() for row in octets]


def unpack(values, steps, worlds, members, cells):
    if (
        min(steps, worlds, members, cells) < 1
        or cells > 65536
        or len(values) != worlds * members
        or any(not isinstance(v, str) or len(v) != steps * 4 for v in values)
    ):
        raise ValueError("Wrong contact history dimensions")
    octets = torch.tensor([list(bytes.fromhex(v)) for v in values], dtype=torch.long)
    if octets.shape != (worlds * members, steps * 2):
        raise ValueError("Expected exactly two bytes per contact")
    low, high = octets.chunk(2, -1)
    series = (low + 256 * high).cumsum(-1).remainder(65536)
    if series.max() >= cells:
        raise ValueError("Contact outside the grid")
    return series.view(worlds, members, steps).movedim(-1, 0).contiguous()

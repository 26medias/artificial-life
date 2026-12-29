"""Reconstruct asexual family histories even when a death frees a birth slot."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from alife.analysis.measurements import decode, encode, encode_floats, floats
from alife.core import Population, Record


def events(before: Population, after: Population, row: Record, reason=None):
    """One number per slot and step. Zero means no entry or exit.

    The remainder on division by capacity + 1 is the previous slot of
    the new occupant's parent plus one, or zero. The quotient is the cause
    of death of the old occupant, or zero. A negative event indicates an
    inconsistent in-memory transition. Check events before encoding.
    """
    if reason is None:
        reason = row.died.long()
    if reason.shape != before.uid.shape or reason.dtype != torch.long:
        raise ValueError("Supply integer cause codes for the previous occupants")
    links = (
        row.newborn[..., None]
        & row.reproduced[:, None]
        & (after.parent[..., None] == before.uid[:, None])
    )
    parent = links.long().argmax(-1)
    survivors = before.alive & ~row.died
    bad = (
        (links.sum(-1) != row.newborn)
        | (links.sum(1) != row.reproduced)
        | (reason < 0)
        | (reason.gt(0) != row.died)
        | (row.died & ~before.alive)
        | (row.reproduced & ~before.alive)
        | (row.newborn & survivors)
        | (after.alive != (survivors | row.newborn))
        | (survivors & (before.uid != after.uid))
        | (row.uid != before.uid)
    )
    code = reason * (before.uid.shape[1] + 1) + row.newborn * (parent + 1)
    return code.masked_fill(bad, -1)


@dataclass(frozen=True)
class Pedigree:
    """Row zero is a real individual. Empty slots and absent parents use -1.

    Rows are ordered by birth time, world and destination slot. Each life
    occupies [birth, death) in state snapshots. A death of -1 is censored
    at the end. The last decision of a life can end with its death.
    """

    shape: torch.Size
    world: torch.Tensor
    slot: torch.Tensor
    uid: torch.Tensor
    birth: torch.Tensor
    death: torch.Tensor
    cause: torch.Tensor
    parent: torch.Tensor
    founder: torch.Tensor
    generation: torch.Tensor

    @classmethod
    def reconstruct(cls, start: torch.Tensor, codes: torch.Tensor):
        """Check entries and exits and recover every link without following a policy."""
        if (
            codes.ndim != 3
            or not all(codes.shape)
            or start.shape != codes.shape[1:]
            or codes.device.type != "cpu"
            or start.device.type != "cpu"
            or start.dtype != torch.bool
            or codes.dtype != torch.long
            or (codes < 0).any()
        ):
            raise ValueError(
                "Use a founding mask and integer [time, world, slot] events on CPU"
            )
        _, worlds, capacity = codes.shape
        source = codes.remainder(capacity + 1) - 1
        exits = codes // (capacity + 1)
        entries = torch.cat((start[None], source.ge(0)), 0)
        active = start.long() + (entries[1:].long() - exits.gt(0).long()).cumsum(0)
        occupied = torch.cat((start[None], active.eq(1)), 0)
        if (
            (active < 0).any()
            or (active > 1).any()
            or (exits.gt(0) & ~occupied[:-1]).any()
        ):
            raise ValueError("Impossible vacancy, death or overwritten survivor")
        birth, world, slot = entries.nonzero(as_tuple=True)
        n = len(birth)
        index = torch.arange(n)
        births = int(start.sum())
        t, w = birth[births:] - 1, world[births:]
        src = source[t, w, slot[births:]]
        bids = (t * worlds + w) * capacity + src
        if not occupied[t, w, src].all() or len(bids.unique()) != len(bids):
            raise ValueError(
                "A parent was absent or produced multiple children in a step"
            )
        # At a given position the most recently born row has the largest index.
        table = torch.full(entries.shape, -1, dtype=torch.long)
        table[birth, world, slot] = index
        table = table.cummax(0).values
        parent = torch.full((n,), -1, dtype=torch.long)
        parent[births:] = table[t, w, src]
        t, w, s = exits.nonzero(as_tuple=True)
        former = table[t, w, s]
        death, cause = torch.full_like(parent, -1), torch.zeros_like(parent)
        death[former] = t + 1
        cause[former] = exits[t, w, s]
        # Double the path length at each iteration. Founders point to themselves.
        founder = torch.where(parent < 0, index, parent)
        generation = parent.ge(0).long()
        while not torch.equal(founder[founder], founder):
            generation += generation[founder]
            founder = founder[founder]
        order = world.argsort(stable=True)
        offset = world.bincount(minlength=worlds).cumsum(0).roll(1)
        offset[0] = 0
        uid = torch.empty_like(index)
        uid[order] = index - offset[world[order]]
        return cls(
            codes.shape,
            world,
            slot,
            uid,
            birth,
            death,
            cause,
            parent,
            founder,
            generation,
        )

    def living(self, tick):
        """Rows present at the end of the requested step, including newborns."""
        if type(tick) is not int or not 0 <= tick <= self.shape[0]:
            raise ValueError("Requested step is outside the history")
        alive = (self.birth <= tick) & ((self.death < 0) | (self.death > tick))
        rows = torch.full(self.shape[1:], -1, dtype=torch.long)
        rows[self.world[alive], self.slot[alive]] = alive.nonzero().flatten()
        return rows

    def ancestry(self, world, uid):
        """Follow one identity from founder to descendant within a world."""
        row = ((self.world == world) & (self.uid == uid)).nonzero().flatten()
        if len(row) != 1:
            raise ValueError("Unknown individual")
        current = int(row[0])
        path = []
        while current >= 0:
            path.append(current)
            current = int(self.parent[current])
        return path[::-1]

    def changes(self, genes):
        """Store founder weights and actual replacements at changed coordinates."""
        if (
            genes.ndim != 2
            or genes.shape[0] != len(self.birth)
            or genes.dtype != torch.float32
            or genes.device.type != "cpu"
            or not genes.shape[1]
            or not genes.isfinite().all()
        ):
            raise ValueError("Supply finite float32 weights in birth order")
        first = int((self.parent < 0).sum())
        child = genes[first:]
        changed = child != genes[self.parent[first:]]
        # One bit per coordinate. A clipped draw can leave a weight unchanged.
        blocks = F.pad(changed, (0, -genes.shape[1] % 8)).reshape(
            len(child), (genes.shape[1] + 7) // 8, 8
        )
        packed = (blocks.long() << torch.arange(8)).sum(-1)
        return {
            "founders": encode_floats(genes[:first]),
            "mask": encode(packed),
            "values": encode_floats(child[changed]),
        }

    def inherit(self, data, width):
        """Recover every genotype from the founders, parent links and replacements."""
        if (
            set(data) != {"founders", "mask", "values"}
            or type(width) is not int
            or width <= 0
        ):
            raise ValueError("Malformed inheritance archive")
        first = int((self.parent < 0).sum())
        n = len(self.parent)
        packed_shape = torch.Size((n - first, (width + 7) // 8))
        if n == first and data["mask"] == "":
            packed = torch.zeros(packed_shape, dtype=torch.long)
        else:
            packed = decode(data["mask"], packed_shape)
        mask = ((packed[..., None] >> torch.arange(8)) & 1).bool().flatten(1)
        if mask[:, width:].any():
            raise ValueError("Unused coordinates must be zero")
        mask = mask[:, :width]

        def read(name, shape):
            shape = torch.Size(shape)
            if not shape.numel() and data[name] == "":
                return torch.empty(shape)
            return floats(data[name], shape).float()

        genes = torch.zeros(n, width)
        genes[:first] = read("founders", (first, width))
        genes[first:][mask] = read("values", (int(mask.sum()),))
        order = self.generation.argsort(stable=True)
        offset = first
        for count in self.generation.bincount().tolist()[1:]:
            rows = order[offset : offset + count]
            changed = mask[rows - first]
            inherited = genes[self.parent[rows]]
            genes[rows] = torch.where(changed, genes[rows], inherited)
            offset += count
        if not torch.equal(genes[first:] != genes[self.parent[first:]], mask):
            raise ValueError("Unchanged weight marked as a replacement")
        return genes

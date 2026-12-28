"""Remove passive work from a second, unobserved copy of a surface."""

from __future__ import annotations

import torch

from alife.analysis.movement import longest_streak
from alife.habitats.abrasion import settle


@torch.inference_mode()
def replay(sim, seed, worlds, steps):
    """Feed the controller from the live surface throughout both settlements.

    The paired surface gets the same consumer, path, work and demand. It
    never sends signals to the organism. Retain one row of totals per world.
    """
    state = sim.start(worlds, seed=seed)
    env = sim.habitat
    a = env.cfg
    other = state.fields["surface"]
    seen = torch.zeros_like(other[..., 0], dtype=torch.bool).flatten(1)
    gains, alternate, refills, gaps, marks, travel, touches = [], [], [], [], [], [], []
    invalid = torch.zeros((), dtype=torch.bool, device=state.device)
    for _ in range(steps):
        current = state.fields["surface"]
        refills.append(
            torch.stack(
                [
                    ((1 - x[..., 0]) * env.cover.refill).double().sum((1, 2))
                    for x in (current, other)
                ],
                1,
            )
        )
        result = sim(state)
        state = result.state
        body = state.groups[env.name].body
        gaps.append(
            a.box.displacement(
                body["position"] - state.fields["surfaces.position"]
            ).norm(dim=-1)
        )
        events = result.records[env.name].events
        cells = events["cells"][:, 0, :]
        work = events["work"][:, 0, :]
        subject, disk = cells.split(1, dim=1)
        invalid |= (subject == disk).any()
        marks.append(seen.gather(1, subject))
        seen.scatter_(1, disk, seen.gather(1, disk) | work[:, 1:].gt(0))
        alone = work.clone()
        alone[:, 1] = 0
        other, would_receive = settle(env.cover, other, cells, alone)
        gains.append(events["received"])
        alternate.append(would_receive)
        travel.append(torch.cat([events["distance"], events["displaced"]], 1))
        touches.append(events["impulse"] > 0)

    if invalid:
        raise ValueError("Object and consumer centers occupied the same cell")

    def total(xs):
        return torch.stack(xs).double().sum(0).squeeze(-1)

    impulse = torch.stack(touches).squeeze(-1)
    path, movement = total(travel).unbind(1)
    refill, alternate_refill = total(refills).unbind(1)
    return {
        "intake": total(gains),
        "alone": total(alternate),
        "stock": state.fields["surface"][..., 0].double().sum((1, 2)),
        "alone_stock": other[..., 0].double().sum((1, 2)),
        "refill": refill,
        "alone_refill": alternate_refill,
        "distance": path,
        "displaced": movement,
        "impulses": impulse.sum(0),
        "longest": longest_streak(impulse),
        "visits": torch.stack(marks).long().sum(0).squeeze(1),
        "separation": torch.stack(gaps).amin(0).squeeze(1),
    }

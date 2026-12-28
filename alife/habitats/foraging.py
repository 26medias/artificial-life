"""Foraging under pursuit with independent physical controls for each risk."""

from __future__ import annotations

from dataclasses import dataclass, replace

from alife.core import Initial, Resolution
from alife.habitats.grazing import Ground, harvest
from alife.habitats.predation import Predation
from alife.habitats.pursuit import Arena
from alife.spatial.cover import Cover


@dataclass(frozen=True)
class Risks:
    capture: bool = True
    starvation: bool = True


class Foraging(Predation):
    """Steer first, then settle physical contacts with the hunter and ground.

    Every body present at the start of the tick presses on the surface at
    its new position. The hunter can touch one of them on the same tick.
    Capture takes priority in the accounting when a body also runs out of
    reserve. Disabling mortality leaves both contact mechanisms active.
    """

    def __init__(
        self,
        arena: Arena,
        ground: Ground,
        cover: Cover,
        risks=Risks(),
        *,
        replicas=None,
    ):
        super().__init__(arena, replicas=replicas)
        self.ground = ground
        self.grid = ground.grid(arena)
        self.cover = cover
        self.risks = risks

    def start(self, layouts, rng):
        scene = super().start(layouts, rng)
        layout = layouts[self.name]
        surface = self.cover.start(
            self.grid, layout.worlds, device=layout.device, dtype=layout.dtype
        )
        return Initial({**scene.fields, "surface": surface}, scene.groups)

    def feed(self, state, body, active, eligible):
        surface, fed = harvest(
            self.ground,
            self.cover,
            self.grid,
            state.fields["surface"],
            body,
            active,
            eligible,
            lethal=self.cfg.lethal and self.risks.starvation,
        )
        return {"surface": surface}, fed

    def advance(self, state, intents, motor, pursuit):
        movement = super().advance(state, intents, motor, pursuit)
        outcome = movement.groups[self.name]
        active = state.groups[self.name].alive
        eligible = outcome.survives if self.risks.capture else active
        fields, fed = self.feed(state, outcome.body, active, eligible)
        events = {
            **outcome.events,
            **fed.events,
            "captured": active & ~eligible,
            "starved": eligible & ~fed.survives,
        }
        return Resolution(
            {**movement.fields, **fields},
            {**movement.groups, self.name: replace(fed, events=events)},
        )

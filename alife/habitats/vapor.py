"""Synchronous movement through a field of persistent, mixed chemical trails."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import Engine, Organism, Sensor
from alife.habitats.encounters import Encounters, Motor, Passage
from alife.habitats.retina import SpectralEye
from alife.habitats.trails import Trails, material_emission
from alife.spatial import circle
from alife.spatial.transport import Plume

CHEMISTRY = Trails()


@dataclass(frozen=True)
class Exposure:
    """Select available hardware for a controlled change in sensing."""

    first: str = "light"
    switch: int | None = None

    def __post_init__(self):
        if self.first not in ("light", "odor", "both") or (
            self.switch is not None
            and (type(self.switch) is not int or self.switch < 1)
        ):
            raise ValueError("Use light, odor or both with an optional later switch")

    def at(self, tick):
        if self.switch is None or tick < self.switch:
            return self.first
        return "light" if self.first == "odor" else "odor"

    @property
    def uses_odor(self):
        return self.first != "light" or self.switch is not None


class Deposits:
    """Release at the start of each motion, including a surface's last tick."""

    def __init__(self, cfg: Passage, chemistry: Trails):
        if cfg.channels >= chemistry.compounds:
            raise ValueError(
                "The emission map requires more compounds than texture bands"
            )
        self.cfg = cfg
        self.chemistry = chemistry

    def empty(self, fields, *, extra=0):
        p = fields["surfaces.position"]
        if type(extra) is not int or extra < 0:
            raise ValueError("Use a nonnegative number of additional emission sites")
        shape = (len(p), self.chemistry.releases, p.shape[1] + extra)
        return {
            **fields,
            "pulse.position": p.new_zeros(*shape, 2),
            "pulse.amount": p.new_zeros(*shape, self.chemistry.compounds),
        }

    def update(self, fields, advanced, *, extra=None):
        c = self.chemistry
        quantity = material_emission(
            fields["contact_spectrum"], c.compounds, c.contrast
        )
        quantity = quantity * fields["surfaces.active"].unsqueeze(-1)
        position = fields["surfaces.position"]
        if extra is not None:
            sites, emissions = extra
            position = torch.cat((position, sites), 1)
            quantity = torch.cat((quantity, emissions), 1)
        output = {**advanced}
        for name, new in (
            ("pulse.position", position),
            ("pulse.amount", quantity),
        ):
            # The source slot can have been removed or replaced in advanced.
            if new.shape != fields[name][:, 0].shape:
                raise ValueError(
                    "Emission site count changed within the release history"
                )
            output[name] = torch.cat((new[:, None], fields[name][:, :-1]), 1)
        return output


class TrailsHabitat(Encounters):
    def __init__(self, cfg, chemistry=CHEMISTRY):
        super().__init__(cfg)
        self.deposits = Deposits(cfg, chemistry)

    def start(self, layouts, rng):
        initial = super().start(layouts, rng)
        return replace(initial, fields=self.deposits.empty(initial.fields))

    def forward(self, state, intents, rng):
        advanced = super().forward(state, intents, rng)
        return replace(
            advanced, fields=self.deposits.update(state.fields, advanced.fields)
        )


def sample_odor(fields, body, plume, directions, sensitivity, order=None):
    """Sample the mixed field with a private ring of chemical receptors."""
    sites = (
        body["position"].unsqueeze(-2) + body["radius"][..., None, None] * directions
    )
    concentration = plume.sample(
        fields["pulse.position"], fields["pulse.amount"], sites.flatten(1, 2)
    )
    x = torch.log1p(sensitivity * concentration).unflatten(1, sites.shape[1:3])
    if order is not None:
        if order.shape != (*x.shape[:-2], x.shape[-1]):
            raise ValueError("Receptor order does not match the body")
        x = x.gather(-1, order.unsqueeze(-2).expand_as(x))
    return x


class Alternating(Sensor):
    """One or both external sensory arrays with private contact feedback.

    No tactile identity reaches the controller. It must attribute the most
    recent feedback using its own earlier sensory history.
    """

    def __init__(self, cfg, exposure=Exposure(), chemistry=CHEMISTRY):
        super().__init__()
        self.exposure = exposure
        self.eye = SpectralEye(cfg)
        self.plume = Plume(cfg.box, chemistry.diffusivity, chemistry.loss)
        self.sensitivity = chemistry.sensitivity
        self.register_buffer("directions", circle(chemistry.sites))
        self.register_buffer("odor_order", None, persistent=False)

    def wire(self, order):
        """Permute chemical channels at every site of each receptor array."""
        if order is not None:
            if order.ndim != 3 or order.dtype != torch.long:
                raise ValueError(
                    "Supply indices for each world, body and chemical channel"
                )
            expected = torch.arange(order.shape[-1], device=order.device)
            if not torch.equal(order.sort(-1).values, expected.expand_as(order)):
                raise ValueError("Each body must have a permutation of the channels")
        self.odor_order = order
        return self

    def observe(self, fields, body, tick):
        mode = self.exposure.at(tick)
        readings = {}
        if mode in ("light", "both"):
            readings["light"] = self.eye.observe(fields, body)["spectrum"]
        if mode in ("odor", "both"):
            readings["odor"] = sample_odor(
                fields,
                body,
                self.plume,
                self.directions,
                self.sensitivity,
                self.odor_order if self.odor_order is not None else body.get("wiring"),
            )
        return {**readings, **{k: body[k] for k in ("feedback", "velocity", "fatigue")}}

    def forward(self, state, group, rng):
        return self.observe(state.fields, state.groups[group].body, state.tick)


def build(
    cfg,
    controller,
    *,
    exposure=Exposure(),
    chemistry=CHEMISTRY,
    order=None,
    debug=False,
):
    world = TrailsHabitat(cfg, chemistry)
    organism = Organism(
        1, Alternating(cfg, exposure, chemistry).wire(order), controller, Motor(cfg)
    )
    return Engine(world, {world.group: organism}, debug=debug)

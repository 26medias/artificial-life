"""An open resource field with contact-mediated exchanges between mobile bodies.

The field knows no species roles. A body may withdraw local stock, move, emit
traces or pump energy across contact. Bodies choose their motor commands
simultaneously. They have permeable boundaries and can pass through each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import Births, Body, Founders, Habitat, Initial, Outcome, Resolution
from alife.habitats.encounters import motion_channels
from alife.habitats.resource import Budget
from alife.spatial import Box, Grid, circle
from alife.spatial.exchange import contacts, settle
from alife.spatial.sensors import Panorama


@dataclass(frozen=True)
class Basin:
    side: float = 6.0
    cells: int = 24
    channels: int = 6
    chemicals: int = 2
    capacity: float = 0.16
    growth: float = 0.055
    dispersion: float = 0.28
    diffusion: float = 0.14
    decay: float = 0.08
    efficiency: float = 0.9
    max_speed: float = 0.18
    max_radius: float = 0.18
    budget: Budget = Budget(
        founder_energy=2.0,
        capacity=4.0,
        mature=36,
        lifespan=360,
        birth_at=3.2,
        transfer=1.5,
    )

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for k, v in vars(self).items() if k != "budget")
            or min(
                self.side,
                self.cells,
                self.chemicals,
                self.channels,
                self.max_radius,
                self.max_speed,
            )
            <= 0
            or min(self.dispersion, self.capacity, self.diffusion, self.decay) < 0
            or self.diffusion * 4 + self.decay > 1
            or not 0 <= self.growth <= 1
            or not 0 <= self.efficiency <= 1
            or 2 * (self.max_speed + self.max_radius) >= self.side / 2
        ):
            raise ValueError("Invalid resources, diffusion or geometry for one step")

    @property
    def box(self):
        return Box((self.side,) * 2, True)

    @property
    def grid(self):
        return Grid(self.box, (self.cells,) * 2)


@dataclass(frozen=True)
class Physique:
    radius: float = 0.085
    speed: float = 0.065
    inertia: float = 0.0
    fatigue: float = 0.0
    basal: float = 0.006
    work: float = 0.004
    aperture: float = 0.045
    extract: float = 0.0
    offer: float = 0.0
    refractory: int = 0
    pump_cost: float = 0.0
    release: float = 0.0
    emission_cost: float = 0.0

    def __post_init__(self):
        if (
            not all(math.isfinite(v) and v >= 0 for v in vars(self).values())
            or self.radius == 0
            or self.inertia >= 1
            or self.fatigue > 1
            or int(self.refractory) != self.refractory
        ):
            raise ValueError("Invalid body or metabolic rate")


class Membrane(Body):
    """Propulsion, aperture, bidirectional pump and chemical release.

    A motor can command a continuous vector or one of eight unit headings
    plus rest. Positive pumping pulls, negative pumping offers. Absent
    actuator commands default to rest. Traits can override the optical
    material and passive trace. Nothing here inspects the surroundings.
    """

    def __init__(self, cfg: Basin, form: Physique, *, material=None, trace=None):
        super().__init__()
        self.cfg, self.form = cfg, form
        if form.speed > cfg.max_speed or form.radius > cfg.max_radius:
            raise ValueError("Body exceeds the enclosure's motion bounds")
        skin = (
            torch.zeros(cfg.channels)
            if material is None
            else torch.as_tensor(material, dtype=torch.float32)
        )
        passive = (
            torch.zeros(cfg.chemicals)
            if trace is None
            else torch.as_tensor(trace, dtype=torch.float32)
        )
        if (
            skin.shape != (cfg.channels,)
            or passive.shape != (cfg.chemicals,)
            or passive.min() < 0
        ):
            raise ValueError("Bad surface or trace dimensions")
        self.register_buffer("skin", skin.detach().clone())
        self.register_buffer("passive", passive.detach().clone())
        self.register_buffer("directions", torch.cat([torch.zeros(1, 2), circle(8)]))

    def develop(self, layout, placement, genes, rng):
        material = genes.get("material", self.skin.expand(*layout.shape, -1))
        trace = genes.get("trace", self.passive.expand(*layout.shape, -1))
        if material.shape != (*layout.shape, self.cfg.channels) or trace.shape != (
            *layout.shape,
            self.cfg.chemicals,
        ):
            raise ValueError("Incompatible body trait")
        return {
            **placement,
            "velocity": layout.zeros(2),
            "radius": layout.full(self.form.radius),
            "material": material,
            "trace": trace.clamp_min(0),
            "fatigue": layout.zeros(),
            "intake": layout.zeros(),
            "feedback": layout.zeros(2),
            "impact": layout.zeros(2),
            "last_touch": layout.zeros(self.cfg.channels),
            "recovery": layout.zeros(dtype=torch.long),
        }

    def forward(self, body, actions, genes, rng):
        form = self.form
        scalar = body["energy"]
        zero = torch.zeros_like(scalar)
        if "motor" in actions:
            if "thrust" in actions:
                raise ValueError("Supply one motor representation")
            drive = self.directions[actions["motor"]]
        else:
            drive = actions.get("thrust", torch.zeros_like(body["velocity"]))
        if drive.shape != body["velocity"].shape:
            raise ValueError("Expected a planar drive per body")
        norm = drive.norm(dim=-1, keepdim=True)
        drive = drive / norm.clamp_min(1)
        effort = norm.squeeze(-1).clamp_max(1)
        maximum = form.speed * (1 - form.fatigue * body["fatigue"])
        velocity = (
            form.inertia * body["velocity"]
            + (1 - form.inertia) * drive * maximum[..., None]
        )
        pump = actions.get("pump", zero).clamp(-1, 1) * body["recovery"].eq(0)
        intake = actions.get("open", zero).clamp(0, 1)
        release = actions.get("emit", torch.zeros_like(body["trace"])).clamp(0, 1)
        if (
            pump.shape != scalar.shape
            or intake.shape != scalar.shape
            or release.shape != body["trace"].shape
        ):
            raise ValueError("Actuator shape differs from body")
        trace = body["trace"] + release * form.release
        requested = pump.abs()
        return {
            "velocity": velocity,
            "effort": effort,
            "offer": form.offer * (-pump).clamp_min(0),
            "extract": form.extract * pump.clamp_min(0),
            "demand": form.aperture * intake,
            "release": trace,
            "cost": form.basal
            + form.work * effort
            + form.pump_cost * requested
            + form.emission_cost * trace.sum(-1),
            "refractory": torch.full_like(body["recovery"], int(form.refractory)),
        }


@dataclass(frozen=True)
class Senses:
    rays: int = 32
    reach: float = 1.35
    tips: int = 8
    span: float = 0.19
    measure_speed: bool = False
    speed_zero: float = 0.0
    speed_scale: float = 0.1

    def __post_init__(self):
        if (
            min(self.rays, self.reach, self.tips, self.speed_scale) <= 0
            or self.span < 0
        ):
            raise ValueError("Invalid receptor arrangement")


class Surroundings(Panorama):
    """The whole optical ring, local concentrations, tactile and internal readings."""

    def __init__(self, cfg: Basin, senses=Senses()):
        if senses.reach + cfg.max_radius >= cfg.side / 2:
            raise ValueError("Limit the optical range to a single periodic image")
        super().__init__(cfg.box, circle(senses.rays), senses.reach)
        self.grid = cfg.grid
        self.senses = senses
        self.register_buffer(
            "offsets", torch.cat([torch.zeros(1, 2), circle(senses.tips) * senses.span])
        )

    def forward(self, state, group, rng):
        x = super().forward(state, group, rng)
        b = state.groups[group].body
        points = b["position"].unsqueeze(-2) + self.offsets
        visible, tactile = x["material"], b["last_touch"]
        if self.senses.measure_speed:
            visible = motion_channels(
                self.senses,
                visible,
                x["motion"],
                b["velocity"].unsqueeze(-2),
                x["present"],
            )
            tactile = motion_channels(
                self.senses,
                tactile,
                b["impact"],
                b["velocity"],
                b["feedback"].sum(-1) > 0,
            )
        return {
            "spectrum": visible,
            "proximity": x["proximity"],
            "motion": x["motion"],
            "present": x["present"],
            "touch": x["touch"],
            "local": self.grid.sample(state.fields["stock"], points),
            "odor": self.grid.sample(state.fields["odor"], points),
            "last_touch": tactile,
            **{
                k: b[k]
                for k in (
                    "feedback",
                    "fatigue",
                    "energy",
                    "intake",
                    "velocity",
                    "recovery",
                )
            },
        }


class OpenField(Habitat):
    """Renew stock, settle flows and resolve survival and births.

    Optional pair measurements are events from settlement. Their final axis
    concatenates pre-decision slots in sorted group order, including vacancies.
    This diagnostic is absent from observations, body state and heritable data.
    """

    def __init__(self, cfg: Basin, founders, *, record_pairs=False):
        super().__init__()
        self.cfg = cfg
        self.founders = dict(founders)
        self.record_pairs = record_pairs
        self.grid = cfg.grid

    @staticmethod
    def partner_slices(state):
        """Map the last event axis back to the old population slots."""
        result = {}
        start = 0
        for name in sorted(state.groups):
            end = start + state.groups[name].uid.shape[1]
            result[name] = slice(start, end)
            start = end
        return result

    def start(self, layouts, rng):
        if self.founders.keys() != layouts.keys():
            raise ValueError("Supply a founder count per population")
        cfg = self.cfg
        layout = next(iter(layouts.values()))
        sizes = (layout.worlds, *self.grid.shape)
        noise = rng.fork("resources").uniform(*sizes, 1, dtype=layout.dtype)
        for _ in range(3):
            noise = self.grid.diffuse(noise, 0.18)
        limit = cfg.capacity * torch.sigmoid((noise - 0.5) * 24)
        fields = {
            "stock": limit.clone(),
            "ceiling": limit,
            "odor": limit.new_zeros(*sizes, cfg.chemicals),
        }
        groups = {
            name: Founders(
                v.founders(self.founders[name]),
                {
                    "position": rng.fork("position")
                    .fork(name)
                    .uniform(*v.shape, 2, dtype=v.dtype)
                    * cfg.side,
                    "energy": v.full(cfg.budget.founder_energy),
                },
            )
            for name, v in layouts.items()
        }
        return Initial(fields, groups)

    def replenish(self, fields):
        return fields["stock"] + self.cfg.growth * (
            fields["ceiling"] - fields["stock"]
        ).clamp_min(0.0)

    @staticmethod
    def settle_cost(remaining, spent, cost):
        """Pay any outstanding metabolic bill before testing viability.

        Outgoing transfers use only opening funds after costs. A body with
        insufficient reserves must also spend its incoming energy to cover
        the shortfall. Otherwise even an arbitrarily small uptake prevents death.
        """
        due = (cost - spent).clamp_min(0)
        extra = torch.minimum(remaining, due)
        return remaining - extra, spent + extra

    def forward(self, state, intents, rng):
        keys = sorted(state.groups)
        cfg = self.cfg
        budget = cfg.budget

        def body(key):
            return torch.cat([state.groups[k].body[key] for k in keys], 1)

        def act(key):
            return torch.cat([intents[k][key] for k in keys], 1)

        alive = torch.cat([state.groups[k].alive for k in keys], 1)
        pos = body("position")
        next_pos, velocity = cfg.box.move(pos, act("velocity"))
        active = contacts(cfg.box, pos, velocity, body("radius"), alive)
        stock, amount = self.grid.share(
            self.replenish(state.fields), next_pos, act("demand").unsqueeze(-1)
        )
        food = amount.squeeze(-1)
        balance = body("energy")
        spent = torch.minimum(act("cost"), balance)
        available = balance - spent
        flow = settle(active, available, act("offer"), act("extract"))
        received = flow.received()
        earned = received * cfg.efficiency
        paid = flow.paid()
        injury = flow.extracted.sum(-1)
        remaining = (available - paid).clamp_min(0.0) + food + earned
        remaining, spent = self.settle_cost(remaining, spent, act("cost"))
        energy = remaining.clamp_max(budget.capacity)
        executed = (flow.offered.sum(-1) + flow.extracted.sum(-2)) > 0
        recovery = torch.where(
            executed, act("refractory"), (body("recovery") - 1).clamp_min(0)
        )
        # A voluntary donation spends energy, but is not sensed as an injury.
        feedback = torch.stack([earned, injury], -1)
        moving = received + paid > 0
        mixture = flow.tactile(velocity)
        updates = {
            "position": next_pos,
            "velocity": velocity,
            "energy": energy,
            "fatigue": body("fatigue") * 0.9 + act("effort") * 0.1,
            "intake": food,
            "recovery": recovery,
            "feedback": feedback,
            "last_touch": flow.tactile(body("material")),
            "impact": (mixture - velocity) * moving.unsqueeze(-1),
        }
        events = {
            "food": food,
            "spent": spent,
            "cost": act("cost"),
            "offered": flow.offered.sum(-1),
            "extracted": flow.extracted.sum(-2),
            "received": received,
            "paid": paid,
            "injury": injury,
            "earned": earned,
            "contacts": active.sum(-1),
            "overflow": remaining - energy,
        }
        if self.record_pairs:
            transfers = flow.offered + flow.extracted
            events.update(
                contacts_by_slot=active,
                paid_by_slot=transfers,
                received_by_slot=transfers.transpose(-1, -2),
            )
        odor = self.grid.deposit(state.fields["odor"], next_pos, act("release"))
        odor = self.grid.diffuse(odor, cfg.diffusion, cfg.decay)
        fields = {**state.fields, "stock": stock, "odor": odor}
        outcomes = {}
        for key, idx in self.partner_slices(state).items():
            pop = state.groups[key]
            local = {**pop.body, **{k: v[:, idx] for k, v in updates.items()}}
            history = {k: v[:, idx] for k, v in events.items()}
            e = local["energy"]
            lifespan = pop.body.get("lifespan", budget.lifespan)
            survives = pop.alive & (pop.age + 1 < lifespan) & e.gt(0)
            history["lost"] = (
                history["spent"]
                + (1 - cfg.efficiency) * history["received"]
                + history["overflow"]
                + e * (~survives)
            )
            births = None
            if budget.reproduce:
                bid = survives & (pop.age + 1 >= budget.mature) & (e >= budget.birth_at)
                center = local["position"]
                shift = (
                    rng.fork("disperse").fork(key).normal(*center.shape, dtype=e.dtype)
                    * cfg.dispersion
                )
                births = Births(
                    bid,
                    {
                        "position": cfg.box.move(center, shift)[0],
                        "energy": torch.full_like(e, budget.transfer),
                    },
                    {"energy": e - budget.transfer},
                )
            outcomes[key] = Outcome(local, survives, births, history)
        return Resolution(fields, outcomes)

"""Shared diffusing traces and individual contact with two physical materials."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import (
    Body,
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.spatial import Box, Grid
from alife.spatial.transport import impulse_response

GROUP = "roots"


@dataclass(frozen=True)
class Patch:
    side: int = 13
    distance: int = 3
    decision: int = 6
    rate: float = 0.19
    decay: float = 0.10
    gain: float = 50.0
    cost: float = 0.008
    isolated: bool = False

    def __post_init__(self):
        if (
            self.side < 5
            or not 1 <= self.distance <= self.side - 2
            or self.decision < 2
        ):
            raise ValueError("Insufficient space or time")
        if (
            min(self.rate, self.decay, self.cost) < 0
            or 4 * self.rate + self.decay > 1
            or self.gain <= 0
        ):
            raise ValueError("Invalid tracer dynamics")

    @property
    def steps(self):
        return self.decision + 1

    @property
    def grid(self):
        return Grid(Box((self.side, self.side)), (self.side, self.side))

    def centers(self, device="cpu", dtype=torch.float32):
        left = (self.side - self.distance - 1) // 2 + 0.5
        y = self.side // 2 + 0.5
        return torch.tensor(
            [[[left, y], [left + self.distance, y]]], device=device, dtype=dtype
        )

    def kernel(self, device="cpu", dtype=torch.float32):
        c = self.centers(device, dtype)
        return impulse_response(
            self.grid, c, c, self.decision, rate=self.rate, decay=self.decay
        )


def arrange(cfg, layout, rng):
    if layout.slots != 2:
        raise ValueError("Expose exactly two bodies per trial")
    w = layout.worlds
    mask = rng.fork("first").uniform(w, 1) < 0.5
    role = torch.cat([mask, ~mask], 1)

    def surface(k, n=1):
        return (rng.fork(k).uniform(w, n) < 0.5).to(layout.dtype) * 2 - 1

    intake = surface("intake", 2)
    return {
        "first": role * surface("contact"),
        "offers": torch.stack([intake, -intake], -1),
        "effect": surface("effect"),
    }


def act(body, actions, genes):
    emission = actions["emit"]
    trace = torch.stack((emission == 1, emission == 2), -1).to(body["feedback"].dtype)
    if "emit" in genes:
        trace = trace * genes["emit"].unsqueeze(-1)
    return {"port": actions["port"], "trace": trace}


def consume(cfg, body, exposure, effect, intent):
    consequence = exposure * effect
    feedback = torch.stack((consequence > 0, consequence < 0), -1).to(exposure.dtype)
    release = intent["trace"]
    expenditure = cfg.cost * release.sum(-1)
    net = consequence - expenditure
    result = {
        **body,
        "feedback": feedback,
        "last_touch": exposure,
        "balance": body["balance"] + net,
    }
    return result, {
        "net": net,
        "cost": expenditure,
        "touch": feedback,
        "release": release,
    }


def measurements(cfg, body, ports, scent, center):
    return {
        "sites": ports,
        "center": center,
        "scent": (cfg.gain * scent).asinh(),
        "feedback": body["feedback"],
        "last_touch": body["last_touch"],
    }


class Root(Body):
    def develop(self, layout, placement, genes, rng):
        return {
            "position": placement["position"],
            "feedback": layout.zeros(2),
            "last_touch": layout.zeros(),
            "balance": layout.zeros(),
        }

    def forward(self, body, actions, genes, rng):
        return act(body, actions, genes)


def field(grid, position, offers, tips):
    """Two opposite intake sites per individual, no material at an empty site."""
    w = position.shape[0]
    base = position.new_zeros(w, *grid.shape, 1)
    points = position.unsqueeze(-2) + tips
    return grid.deposit(base, points, offers.unsqueeze(-1), linear=False)


def trace_field(cfg, field, position, release, identity):
    w, n = position.shape[:2]
    amounts = (release.unsqueeze(-2) * identity[..., None]).reshape(w, n, n * 2)
    updated = cfg.grid.deposit(field, position, amounts)
    return cfg.grid.diffuse(updated, cfg.rate, cfg.decay)


class LocalSites(Sensor):
    def __init__(self, cfg, *, sense_own=True, return_path=True):
        super().__init__()
        self.cfg = cfg
        self.sense_own = sense_own
        self.return_path = return_path
        self.register_buffer("tips", torch.tensor([[0.0, -1.0], [0.0, 1.0]]))
        self.register_buffer("identity", torch.eye(2))

    def forward(self, state, group, rng):
        body = state.groups[group].body
        positions = body["position"]
        grid = self.cfg.grid
        material = state.fields["substrate"]
        center = grid.sample(material, positions, linear=False).squeeze(-1)
        ports = grid.sample(
            material, positions.unsqueeze(-2) + self.tips, linear=False
        ).squeeze(-1)
        traces = grid.sample(state.fields["chemical"], positions).unflatten(-1, (2, 2))
        if self.cfg.isolated:
            traces = traces * self.identity[..., None]
        if not self.return_path:
            # No deposition by the partner can reach the initially exposed body.
            incoming = state.fields["first"].eq(0)[..., None, None]
            traces = traces * (incoming | self.identity.bool()[..., None])
        if not self.sense_own:
            traces = traces * (1 - self.identity[..., None])
        return measurements(self.cfg, body, ports, traces.sum(-2), center)


class Clearing(Habitat):
    """An environmental pulse at one center precedes a joint intake opportunity."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("tips", torch.tensor([[0.0, -1.0], [0.0, 1.0]]))
        self.register_buffer("identity", torch.eye(2))
        self.register_buffer("centers", cfg.centers())

    def start(self, layouts, rng):
        layout = layouts[GROUP]
        w = layout.worlds
        p = self.centers.expand(w, -1, -1)
        setup = arrange(self.cfg, layout, rng)
        grid = self.cfg.grid
        substrate = grid.deposit(
            p.new_zeros(w, *grid.shape, 1),
            p,
            setup["first"].unsqueeze(-1),
            linear=False,
        )
        fields = {
            **setup,
            "substrate": substrate,
            "chemical": p.new_zeros(w, *grid.shape, 4),
        }
        return Initial(fields, {GROUP: Founders(layout.founders(), {"position": p})})

    def forward(self, state, intents, rng):
        cfg = self.cfg
        if state.tick >= cfg.steps:
            raise ValueError("The exposure has ended")
        p = state.groups[GROUP]
        intent = intents[GROUP]
        f = state.fields
        position = p.body["position"]
        # A surface at the center makes passive contact. The intake actuator
        # reaches only the selected port. The schedule never fills both at once.
        point = position + self.tips[intent["port"]]
        sample = cfg.grid.sample(f["substrate"], point, linear=False).squeeze(-1)
        contact = cfg.grid.sample(f["substrate"], position, linear=False).squeeze(-1)
        body, events = consume(cfg, p.body, sample + contact, f["effect"], intent)
        chemical = trace_field(
            cfg, f["chemical"], position, intent["trace"], self.identity
        )
        substrate = (
            field(cfg.grid, position, f["offers"], self.tips)
            if state.tick + 1 == cfg.decision
            else torch.zeros_like(f["substrate"])
        )
        return Resolution(
            {**f, "substrate": substrate, "chemical": chemical},
            {GROUP: Outcome(body, p.alive, events=events)},
        )


def build(cfg, brain, *, genome=None, debug=False, sense_own=True, return_path=True):
    pair = Organism(
        2,
        LocalSites(cfg, sense_own=sense_own, return_path=return_path),
        brain,
        Root(),
        genome,
    )
    return Engine(Clearing(cfg), {GROUP: pair}, debug=debug)

"""Test experience with particular surface markings in a population."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import Controller, Decision, Engine, Organism, RandomStream
from alife.experiments.credit import Mounted
from alife.experiments.exchange_learning import Ecology, JointLearner
from alife.habitats.basin import Membrane, OpenField, Physique, Senses, Surroundings
from alife.spatial import circle, normalize
from alife.spatial.exchange import contacts

FOCAL = "navigator"
OTHERS = "residents"
SLOTS = 8
KINDS = ("fixed", "learning")
SWAPS = {"intact": 0, "opposite": 1, "matched": 2}
MODES = ("full", "erase", "scarce")
FROZEN = ("keys", "effects", "occupied", "weights")
KEYS = (
    "net",
    "benefit",
    "loss",
    "spent",
    "contact",
    "positive",
    "negative",
    "move",
    "alive",
)
RESIDENTS = Ecology()


@dataclass(frozen=True)
class Study:
    worlds: int = 256
    seed: int = 135013
    exposure: int = 192
    window: int = 64
    scarce: float = 0.165
    basal: float = 0.00030
    work: float = 0.00022
    recovery: int = 5
    drift: float = 0.085

    @property
    def steps(self):
        return 4 * self.window

    def __post_init__(self):
        ticks = self.exposure + self.steps
        c = RESIDENTS
        if (
            min(self.worlds, self.window, self.exposure, self.scarce, self.drift) < 1e-8
            or min(self.basal, self.work, self.recovery) < 0
            or self.drift > c.field().max_speed
            or ticks >= c.lifetime
            or ticks
            * (
                c.flux * (SLOTS + 1)
                + max(c.basal + c.cost + c.work, self.basal + self.work)
            )
            >= c.initial
            or ticks * (c.aperture + SLOTS * c.flux) >= c.limit - c.initial
        ):
            raise ValueError(
                "Study requires funded lives with a finite observation window"
            )


class ContactScale(Surroundings):
    """Same optics and tactile signals, feedback in units of a full transfer."""

    def __init__(self, field, senses, flux):
        super().__init__(field, senses)
        self.register_buffer("scale", torch.tensor([field.efficiency * flux, flux]))

    def forward(self, state, group, rng):
        obs = super().forward(state, group, rng)
        return {**obs, "feedback": obs["feedback"] / self.scale}


class Drift(Controller):
    """Programmed unchanging heading and an always-open valve."""

    def forward(self, obs, memory, genes, rng):
        return Decision(
            {
                "thrust": normalize(obs["velocity"]),
                "pump": torch.ones_like(obs["energy"]),
            }
        )


class Valve(Membrane):
    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        sign = torch.arange(layout.slots, device=layout.device).remainder(2) * 2 - 1
        return {
            **b,
            "polarity": sign.expand(layout.shape).to(layout.dtype),
            "velocity": self.form.speed
            * normalize(rng.fork("bearing").normal(*layout.shape, 2)),
        }

    def forward(self, body, actions, genes, rng):
        return super().forward(
            body, {**actions, "pump": actions["pump"] * body["polarity"]}, genes, rng
        )


def build(cfg, brain, kind, *, debug=False):
    if kind not in KINDS or not brain.spec.modular or brain.spec.channels != 6:
        raise ValueError("Use a known cohort and a compatible modular navigator")
    c = RESIDENTS
    field = replace(c.field(), channels=6)
    eye = ContactScale(field, Senses(rays=brain.spec.rays), c.flux)
    body = Membrane(field, Physique(basal=cfg.basal, work=cfg.work, aperture=0.0))
    subject = Organism(1, eye, brain, body)
    skin = torch.zeros(field.channels)
    form = replace(c.body(), refractory=cfg.recovery)
    if kind == "fixed":
        apparatus = Valve(
            field, replace(form, speed=cfg.drift), material=skin, trace=[c.trail]
        )
        policy = Drift()
    else:
        apparatus = Mounted(field, form, material=skin, trace=[c.trail])
        policy = JointLearner()
    residents = Organism(SLOTS, Surroundings(field, c.senses()), policy, apparatus)
    habitat = OpenField(field, {FOCAL: 1, OTHERS: SLOTS})
    habitat.grid = replace(habitat.grid, ordered_deposits=True)
    return Engine(habitat, {FOCAL: subject, OTHERS: residents}, debug=debug)


def start(sim, cfg):
    state = sim.start(cfg.worlds, seed=cfg.seed)
    stream = RandomStream(cfg.seed, state.device, "markings")
    for key, pop in state.groups.items():
        pop.body["material"] = normalize(stream.fork(key).normal(*pop.uid.shape, 6))
    return state


def branch(state, change, mode, cfg):
    """Alter outward appearance, private records or initial funds as specified."""
    if mode not in MODES or change not in SWAPS:
        raise ValueError("Unknown branch")
    others = state.groups[OTHERS]
    subject = state.groups[FOCAL]
    order = torch.arange(SLOTS, device=state.device) ^ SWAPS[change]
    new = others.body["material"].index_select(1, order)
    marked = replace(others, body={**others.body, "material": new})
    if mode == "erase":
        blank = {k: torch.zeros_like(subject.memory[k]) for k in FROZEN}
        subject = replace(subject, memory={**subject.memory, **blank})
    elif mode == "scarce":
        energy = torch.full_like(subject.body["energy"], cfg.scarce)
        subject = replace(subject, body={**subject.body, "energy": energy})
    return replace(state, groups={FOCAL: subject, OTHERS: marked})


def measure(step):
    r = step.records[FOCAL]
    e = r.events
    gain = e["earned"]
    loss = e["paid"]
    return torch.stack(
        [
            gain - loss - e["spent"],
            gain,
            loss,
            e["spent"],
            e["contacts"] > 0,
            gain > 0,
            loss > 0,
            r.actions["motor"] != 0,
            step.state.groups[FOCAL].alive,
        ],
        -1,
    )[:, 0]


def single(sim, state, step):
    """Observer-side reconstruction of the sole other surface, if any."""
    order = (FOCAL, OTHERS)

    def joined(key):
        return torch.cat([state.groups[k].body[key] for k in order], 1)

    hit = contacts(
        sim.habitat.cfg.box,
        joined("position"),
        torch.cat([step.records[k].intents["velocity"] for k in order], 1),
        joined("radius"),
        torch.cat([state.groups[k].alive for k in order], 1),
    )[:, 0, 1:]
    e = step.records[FOCAL].events
    direction = torch.sign(e["earned"] - e["paid"]).long()
    hit = hit & hit.sum(-1, keepdim=True).eq(1)
    return hit.long() * direction


@torch.inference_mode()
def expose(sim, cfg):
    state = start(sim, cfg)
    last = torch.zeros(cfg.worlds, SLOTS, dtype=torch.long, device=state.device)
    counts = torch.zeros_like(last)
    time = torch.full_like(last, -1)
    for t in range(cfg.exposure):
        step = sim(state)
        sign = single(sim, state, step)
        last = torch.where(sign != 0, sign, last)
        counts = counts + sign.abs()
        time = torch.where(sign != 0, t, time)
        state = step.state
    if not all(p.alive.all() for p in state.groups.values()):
        raise ValueError("Unexpected death before branching")
    return state, {"last": last, "counts": counts, "tick": time}


@torch.inference_mode()
def probe(sim, state, cfg):
    """Present each marking by itself. No contact or position label enters a choice."""
    focal = state.groups[FOCAL]
    body = focal.body
    marks = state.groups[OTHERS].body["material"]
    center = torch.full_like(body["position"], RESIDENTS.side / 2)
    subject = replace(
        focal, body={**body, "position": center, "velocity": torch.zeros_like(center)}
    )
    peer = {**subject.body, "radius": torch.full_like(body["radius"], RESIDENTS.radius)}
    spec = sim.groups[FOCAL]
    dirs = circle(8, device=state.device)
    results = []
    stream = RandomStream(0, state.device)
    for bearing in dirs:
        contact = {
            **peer,
            "position": center + 0.70 * bearing,
            "velocity": torch.zeros_like(center) - cfg.drift * bearing,
        }
        options = []
        for index in range(SLOTS):
            one = replace(
                focal, body={**contact, "material": marks[:, index : index + 1]}
            )
            scene = replace(state, groups={FOCAL: subject, OTHERS: one})
            obs = spec.sensor(scene, FOCAL, stream)
            choice = spec.controller.step(obs, subject.memory, subject.genes)
            prob = choice.signals["logits"][:, 0].softmax(-1)
            options.append(((prob[:, 1:] @ dirs) * bearing).sum(-1))
        results.append(torch.stack(options, -1))
    return torch.stack(results).mean(0)


@torch.inference_mode()
def follow(sim, state, cfg):
    measurements = []
    opening = state.groups[FOCAL].body["energy"][:, 0]
    for _ in range(cfg.steps):
        step = sim(state)
        measurements.append(measure(step))
        state = step.state
    if not state.groups[OTHERS].alive.all():
        raise ValueError("Unexpected resident death")
    x = torch.stack(measurements, dim=1).unflatten(1, (4, cfg.window))
    final = state.groups[FOCAL]
    if opening.max() <= 1.0:
        torch.testing.assert_close(
            opening + x[..., 0].sum((1, 2)),
            final.body["energy"][:, 0],
            atol=3e-4,
            rtol=1e-5,
        )
    return {
        "windows": x.mean(2, dtype=torch.float64).tolist(),
        "final": final.alive[:, 0].tolist(),
    }


@torch.inference_mode()
def collect(sim, cfg):
    state, data = expose(sim, cfg)
    approach = probe(sim, state, cfg)
    results = {}
    for mode in MODES:
        for change in SWAPS:
            source = branch(state, change, mode, cfg)
            results[mode + "_" + change] = follow(sim, source, cfg)
    return {
        **{k: v.tolist() for k, v in data.items()},
        "probe": approach.tolist(),
        "branches": results,
    }

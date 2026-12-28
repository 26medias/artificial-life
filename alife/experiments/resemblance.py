"""Select an observable trait through physical contact with a private learner."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Genome, Layout, RandomStream, Trait, select
from alife.core.generations import offspring
from alife.habitats.encounters import Passage, plan
from alife.learning.encounters import Course, Stimuli
from alife.spatial import normalize

KINDS = ("stable", "changing", "reset", "harmful", "neutral")
TRAITS = ("visible", "hidden")
CHANNELS = 6
METRICS = ("gain", "injury", "contact", "approach")


@dataclass(frozen=True)
class Design:
    populations: int = 32
    members: int = 32
    generations: int = 128
    mutation: float = 0.045
    floor: float = 0.1
    seed: int = 137003
    period: int = 14

    @property
    def worlds(self):
        return self.members * self.populations

    def passage(self):
        return Passage(steps=3 * self.period, period=self.period, surfaces=1)

    def __post_init__(self):
        if (
            min(self.members, self.populations) < 2
            or min(self.generations, self.period) < 1
            or not 0 < self.mutation < 1
            or not 0 < self.floor < 1
        ):
            raise ValueError("Invalid mutation, reproductive weight or population size")


class Appearance(Genome):
    """Joint inheritance and independent mutation of two directions."""

    def __init__(self, sigma):
        super().__init__(
            **{
                k: Trait(0, spread=1.0, mutation=sigma, shape=(CHANNELS,))
                for k in TRAITS
            }
        )

    def founders(self, layout, rng):
        return {k: normalize(v) for k, v in super().founders(layout, rng).items()}

    def inherit(self, parents, rng):
        return {k: normalize(v) for k, v in super().inherit(parents, rng).items()}


def foundation(cfg, index):
    """Keep genetic draws on CPU so an auditor can replay each parent selection."""
    rng = RandomStream(cfg.seed, "cpu", "appearance", str(index))
    layout = Layout(cfg.populations, cfg.members, rng.device)
    genome = Appearance(cfg.mutation)
    initial = genome.founders(layout, rng.fork("founders"))
    background = normalize(rng.fork("reference").normal(cfg.populations, 1, CHANNELS))
    return genome, initial, background, rng


def reference(fixed, rng, kind):
    if kind not in KINDS:
        raise ValueError("Unknown selection condition")
    return (
        normalize(rng.fork("turnover").normal(*fixed.shape))
        if kind == "changing"
        else fixed
    )


def breed(genome, genes, cfg, rng, hit):
    weights = (
        torch.ones_like(genes["visible"][..., 0])
        if hit is None
        else cfg.floor + hit.float()
    )
    return offspring(genes, genome, weights, rng=rng.fork("selection"))


def cosine(genes, ref):
    return {k: (v * ref).sum(-1).clamp(-1, 1) for k, v in genes.items()}


def schedule(cfg, rng, template, skin, *, reset=False, harmful=False):
    """Keep contact opportunities and optical noise paired across markings."""
    if (
        cfg.releases != 3
        or cfg.surfaces != 1
        or cfg.channels != CHANNELS
        or cfg.reverse
    ):
        raise ValueError("Use three successive single-surface encounters")
    if skin.ndim != 2 or skin.shape[-1] != CHANNELS or template.shape != skin.shape:
        raise ValueError("Supply one six-channel mark and reference per encounter")
    layout = Layout(len(skin), 1, rng.device)
    data = plan(cfg, layout, rng.fork("release"))
    true = torch.stack([template, template, skin], 1).to(rng.device)
    noise = rng.fork("optics").normal(*true.shape)
    good = torch.zeros(len(skin), 3, dtype=torch.bool, device=rng.device)
    good[:, :2] = not harmful
    data.update(
        {
            "plan.material": true + cfg.optical_noise * noise,
            "plan.touch": true,
            "plan.good": good,
            "plan.clear": layout.full(reset, dtype=torch.bool),
        }
    )
    draws = rng.fork("motion").uniform(cfg.steps, *layout.shape)
    return Stimuli(data), draws


def forget(clear, body, memory):
    """Intervene immediately before the final release is first sensed."""
    fresh = {k: select(clear, torch.zeros_like(x), x) for k, x in memory.items()}
    erase = {
        k: select(clear, torch.zeros_like(body[k]), body[k])
        for k in ("feedback", "last_touch")
    }
    return {**body, **erase}, fresh


def encounter(brain, course, data, draws):
    """A fixed-length rollout using the habitat's actual sensors and settlement."""
    cfg = course.cfg
    fields, body = course.initial(data)
    memory = brain.initial(data.layout, {})
    first = 2 * cfg.period
    initial = data.layout.zeros(2)
    hit = data.layout.zeros()
    for t in range(cfg.steps):
        if t == first:
            body, memory = forget(data.fields["plan.clear"], body, memory)
        obs = course.eye.observe(fields, body)
        step = brain.step(obs, memory, {}, draw=draws[t])
        memory = step.memory
        if t == first:
            bearing = normalize(
                cfg.box.displacement(fields["surfaces.position"] - body["position"])
            )
            command = step.signals["logits"].softmax(-1) @ course.body.directions
            approach = (bearing * command).sum(-1)
        fields, body, events = course.advance(fields, body, step.actions, t)
        if t < first:
            initial = initial + events["touch"]
        else:
            hit = hit + events["touch"][..., 1]
    return torch.cat((initial, hit[..., None], approach[..., None]), -1)[:, 0]


class Assay:
    """Cache an optional CUDA graph for this particular body and controller."""

    def __init__(self, brain, cfg, device, *, graph=False):
        self.brain = brain
        self.course = Course(cfg, device)
        self.device = torch.device(device)
        if graph and self.device.type != "cuda":
            raise ValueError("Use CUDA to capture trajectories")
        self.capture = graph
        self.graph = None
        self.calls = 0

    @torch.inference_mode()
    def run(self, data, draws):
        self.calls += 1
        if not self.capture or self.calls <= 3:
            return encounter(self.brain, self.course, data, draws)
        if self.graph is None:
            self.fixed = Stimuli({k: v.clone() for k, v in data.fields.items()})
            self.draws = draws.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = encounter(self.brain, self.course, self.fixed, self.draws)
        else:
            if self.draws.shape != draws.shape:
                raise ValueError("CUDA replay requires a fixed layout")
            self.fixed.copy_(data)
            self.draws.copy_(draws)
        self.graph.replay()
        return self.output.clone()

    def measure(self, seed, path, template, visible, *, reset=False, harmful=False):
        rng = RandomStream(seed, self.device, *path)
        data, draws = schedule(
            self.course.cfg,
            rng,
            template.flatten(0, 1),
            visible.flatten(0, 1),
            reset=reset,
            harmful=harmful,
        )
        return self.run(data, draws).cpu().reshape(*visible.shape[:2], len(METRICS))

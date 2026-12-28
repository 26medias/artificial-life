"""CUDA graph for the autonomous steps of a two-sided optical encounter.

Only the two motor disturbances are stochastic during this particular step.
Generate them with the engine's ordinary named streams before each replay.
All state, including dead slots and private tensors, advances inside the graph.
"""

from __future__ import annotations

import torch

from alife.core import Engine, Habitat, RandomStream
from alife.habitats.foraging import Foraging
from alife.habitats.grazing import Grazer, SurfaceArray
from alife.habitats.predation import Predation
from alife.habitats.pursuit import AngularEye, HeadingBody
from alife.neural.steering import AngularPolicy
from alife.spatial.sensors import Panorama


class Driven(Habitat):
    def __init__(self, source, layout):
        super().__init__()
        self.source = source
        self.register_buffer("motor", layout.zeros())
        self.register_buffer("pursuit", layout.zeros()[:, :1].contiguous())

    def start(self, layouts, rng):
        return self.source.start(layouts, rng)

    def forward(self, state, intents, rng):
        return self.source.advance(state, intents, self.motor, self.pursuit)


def copy_state(dst, src):
    """Use stable storage for a graph. The clock is external to this step."""

    def update(a, b):
        if a.keys() != b.keys():
            raise ValueError("Encounter layout changed")
        for k, x in a.items():
            y = b[k]
            if isinstance(x, dict):
                update(x, y)
            elif isinstance(x, torch.Tensor):
                x.copy_(y)

    update(dst.tensors(), src.tensors())


class Capture:
    """Reuse one captured Engine step across all generations of a search."""

    def __init__(self, sim, worlds):
        cohort, hunter = sim.groups["cohort"], sim.groups["hunter"]
        feeding = type(sim.habitat) is Foraging
        eye = (
            cohort.sensor.eye if type(cohort.sensor) is SurfaceArray else cohort.sensor
        )
        if (
            type(sim.habitat) not in (Predation, Foraging)
            or type(cohort.sensor) is not (SurfaceArray if feeding else AngularEye)
            or type(eye) is not AngularEye
            or eye.mode == "scrambled"
            or type(hunter.sensor) is not Panorama
            or type(hunter.body) is not HeadingBody
            or type(cohort.body) is not (Grazer if feeding else HeadingBody)
            or any(type(g.controller) is not AngularPolicy for g in (cohort, hunter))
        ):
            raise ValueError("Capture only supports the deterministic optical policies")
        self.layout = sim.layouts(worlds)["cohort"]
        if self.layout.device.type != "cuda":
            raise ValueError("CUDA graph requires CUDA tensors")
        self.source = sim.habitat
        self.world = Driven(self.source, self.layout)
        self.sim = Engine(self.world, dict(sim.groups)).to(self.layout.device)
        self.state = self.sim.start(worlds).clone()
        self.total = self.layout.zeros(dtype=torch.long)
        self.graph = None

    def _tick(self):
        after = self.sim(self.state).state
        self.total.add_(after.groups["cohort"].alive)
        copy_state(self.state, after)

    def _record(self):
        stream = torch.cuda.Stream(device=self.layout.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._tick()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._tick()

    @torch.inference_mode()
    def __call__(self, seed, steps):
        if steps < 1:
            raise ValueError("Positive trajectory length required")
        if self.graph is None:
            self._record()
        self.total.zero_()
        copy_state(self.state, self.sim.start(self.layout.worlds, seed=seed))
        for tick in range(steps):
            noise = RandomStream(seed, self.layout.device, "step", str(tick), "habitat")
            motor, pursuit = self.source.disturbances(self.layout, noise)
            self.world.motor.copy_(motor)
            self.world.pursuit.copy_(pursuit)
            self.graph.replay()
        return self.total.sum(1).float() / steps / self.layout.slots

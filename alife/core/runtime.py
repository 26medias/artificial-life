"""Headless synchronous stepping with explicit survival and inheritance."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from .components import Body, Controller, Habitat, Sensor
from .genetics import Genome
from .state import Decision, Outcome, Population, Record, State, Step
from .tensors import (
    Channels,
    Layout,
    RandomStream,
    check_channels,
    gather,
    masked,
    select,
)


class Organism(nn.Module):
    """One interchangeable body, sensorium, controller and inherited specification."""

    def __init__(
        self,
        capacity: int,
        sensor: Sensor,
        controller: Controller,
        body: Body | None = None,
        genome: Genome | None = None,
    ):
        super().__init__()
        if capacity < 1:
            raise ValueError("Each population needs positive capacity")
        self.capacity = capacity
        self.sensor = sensor
        self.controller = controller
        self.body = body if body is not None else Body()
        self.genome = genome if genome is not None else Genome()


def check_mask(name: str, mask: Tensor, layout: Layout) -> None:
    if (
        mask.dtype != torch.bool
        or mask.shape != layout.shape
        or mask.device != layout.device
    ):
        raise ValueError(
            f"{name} must be a boolean mask of shape {layout.shape} on {layout.device}"
        )


def check_fields(
    fields: Channels, worlds: int, device: torch.device, finite: bool
) -> None:
    for key, value in fields.items():
        if value.ndim < 1 or value.shape[0] != worlds or value.device != device:
            raise ValueError(f"Field {key} requires one row per world on {device}")
        if finite and not torch.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite world field {key}")


def allocate(
    survive: Tensor, bids: Tensor, rng: RandomStream
) -> tuple[Tensor, Tensor, Tensor]:
    """Return accepted parents, occupied newborn slots and a slot-to-parent map.

    Match a random permutation of eligible parent slots to free destinations
    within each world. No CPU compaction or per-individual Python loops.
    """
    priority = rng.uniform(*survive.shape)
    sources = priority.masked_fill(~bids, 2).argsort(dim=1)
    destinations = survive.to(torch.long).argsort(dim=1, stable=True)
    won = bids.gather(1, sources) & ~survive.gather(1, destinations)
    accepted = torch.zeros_like(bids).scatter_(1, sources, won)
    newborn = torch.zeros_like(bids).scatter_(1, destinations, won)
    parent = torch.zeros_like(sources).scatter_(1, destinations, sources)
    return accepted, newborn, parent


def combine(
    survive: Tensor, newborn: Tensor, continuing: Channels, fresh: Channels
) -> Channels:
    return {
        key: select(survive, value, select(newborn, fresh[key]))
        for key, value in continuing.items()
    }


def _advance(
    pop: Population,
    layout: Layout,
    spec: Organism,
    memory: Channels,
    outcome: Outcome,
    rng: RandomStream,
    finite: bool,
) -> tuple[Population, Tensor, Tensor, Tensor]:
    alive = pop.alive
    check_mask("survives", outcome.survives, layout)
    check_channels("body", outcome.body, layout, reference=pop.body, finite=finite)
    check_channels("events", outcome.events, layout, finite=finite)
    survive = alive & outcome.survives
    died = alive & ~survive
    births = outcome.births
    if births is None:
        empty = torch.zeros_like(alive)
        result = Population(
            select(survive, pop.uid, -1),
            select(survive, pop.parent, -1),
            select(survive, pop.generation),
            select(survive, pop.age + 1),
            masked(pop.genes, survive),
            masked(outcome.body, survive),
            masked(memory, survive),
            pop.next_id,
        )
        return result, died, empty, empty

    check_mask("birth request", births.request, layout)
    check_channels("placement", births.placement, layout, finite=finite)
    if not births.debited.keys() <= outcome.body.keys():
        raise ValueError("A reproduction debit may only replace existing body fields")
    check_channels(
        "debited",
        births.debited,
        layout,
        reference={k: outcome.body[k] for k in births.debited},
        finite=finite,
    )
    won, fresh, index = allocate(survive, births.request & alive, rng.fork("bids"))
    paid = {
        k: select(won, births.debited[k], v) if k in births.debited else v
        for k, v in outcome.body.items()
    }

    # Parent-only input to inheritance. No path for a recycled slot's memory.
    ancestry = {k: gather(t, index) for k, t in pop.genes.items()}
    genes = spec.genome.inherit(ancestry, rng.fork("genes"))
    placement = {k: gather(t, index) for k, t in births.placement.items()}
    body = spec.body.develop(layout, placement, genes, rng.fork("body"))
    private = spec.controller.initial(layout, genes)
    check_channels("offspring genes", genes, layout, reference=pop.genes, finite=finite)
    check_channels("offspring body", body, layout, reference=pop.body, finite=finite)
    check_channels(
        "offspring memory", private, layout, reference=pop.memory, finite=finite
    )

    number = fresh.long().cumsum(1)
    child_id = pop.next_id[:, None] + number - 1
    uid = select(fresh, child_id, select(survive, pop.uid, -1))
    parent = select(fresh, gather(pop.uid, index), select(survive, pop.parent, -1))
    generation = select(
        fresh, gather(pop.generation, index) + 1, select(survive, pop.generation)
    )
    result = Population(
        uid,
        parent,
        generation,
        select(survive, pop.age + 1),
        combine(survive, fresh, pop.genes, genes),
        combine(survive, fresh, paid, body),
        combine(survive, fresh, memory, private),
        pop.next_id + number[:, -1],
    )
    return result, died, won, fresh


class Engine(nn.Module):
    """One immutable step: observe all, propose all, resolve once, settle births.

    State tensors have a leading world axis. Every per-organism tensor has
    an additional slot axis. Operations are functional. Use torch.no_grad()
    for inference, or retain a differentiable trajectory where appropriate.
    """

    def __init__(self, habitat: Habitat, groups: dict[str, Organism], *, debug=False):
        super().__init__()
        if not groups:
            raise ValueError("At least one population is required")
        self.habitat = habitat
        self.groups = nn.ModuleDict(groups)
        self.debug = debug
        self.register_buffer("_reference", torch.empty(0), persistent=False)

    def layouts(self, worlds: int) -> dict[str, Layout]:
        return {
            key: Layout(
                worlds, spec.capacity, self._reference.device, self._reference.dtype
            )
            for key, spec in self.groups.items()
        }

    def start(self, worlds: int = 1, *, seed: int = 0) -> State:
        layouts = self.layouts(worlds)
        rng = RandomStream(seed, self._reference.device, "initial")
        setup = self.habitat.start(layouts, rng.fork("habitat"))
        if setup.groups.keys() != layouts.keys():
            raise ValueError(
                "Initial placements must include exactly the declared populations"
            )
        check_fields(setup.fields, worlds, self._reference.device, self.debug)
        groups = {}
        for key, spec in self.groups.items():
            layout, start = layouts[key], setup.groups[key]
            local = rng.fork("populations").fork(key)
            active = start.active
            check_mask("active", active, layout)
            check_channels(
                "initial placements", start.placement, layout, finite=self.debug
            )
            genes = spec.genome.founders(layout, local.fork("genes"))
            body = spec.body.develop(layout, start.placement, genes, local.fork("body"))
            memory = spec.controller.initial(layout, genes)
            for label, items in (("genes", genes), ("body", body), ("memory", memory)):
                check_channels(label, items, layout, finite=self.debug)
            number = active.long().cumsum(1)
            groups[key] = Population(
                select(active, number - 1, -1),
                layout.full(-1, dtype=torch.long),
                layout.zeros(dtype=torch.long),
                layout.zeros(dtype=torch.long),
                masked(genes, active),
                masked(body, active),
                masked(memory, active),
                number[:, -1],
            )
        return State(seed, 0, setup.fields, groups)

    def step(self, state: State) -> Step:
        return self(state)

    def forward(self, state: State, *, stream: RandomStream | None = None) -> Step:
        """Advance with the state's usual keyed draws or an explicit round of draws.

        Fixed-length training rollouts can prepare a stream before GPU capture.
        Ordinary stepping and checkpoint replay use only the seed and tick.
        """
        if (
            state.groups.keys() != self.groups.keys()
            or state.device != self._reference.device
        ):
            raise ValueError("Mismatch between engine and state populations or device")
        layouts = self.layouts(state.worlds)
        rng = (
            RandomStream(state.seed, state.device, "step", str(state.tick))
            if stream is None
            else stream
        )
        if rng.device != state.device:
            raise ValueError("The random stream and state must share a device")
        observations, decisions, intents = {}, {}, {}
        for key, spec in self.groups.items():
            pop, layout = state.groups[key], layouts[key]
            check_mask("active", pop.alive, layout)
            local = rng.fork("populations").fork(key)
            sensed = spec.sensor(state, key, local.fork("sensor"))
            check_channels("observations", sensed, layout, finite=self.debug)
            observations[key] = masked(sensed, pop.alive)
            decision: Decision = spec.controller(
                observations[key], pop.memory, pop.genes, local.fork("controller")
            )
            check_channels("actions", decision.actions, layout, finite=self.debug)
            check_channels("signals", decision.signals, layout, finite=self.debug)
            check_channels(
                "memory",
                decision.memory,
                layout,
                reference=pop.memory,
                finite=self.debug,
            )
            actions = masked(decision.actions, pop.alive)
            decisions[key] = replace(decision, actions=actions)
            proposed = spec.body(pop.body, actions, pop.genes, local.fork("actuation"))
            check_channels("intents", proposed, layout, finite=self.debug)
            intents[key] = masked(proposed, pop.alive)

        resolved = self.habitat(state, intents, rng.fork("habitat"))
        if resolved.groups.keys() != state.groups.keys():
            raise ValueError("The habitat must resolve every population once")
        check_fields(resolved.fields, state.worlds, state.device, self.debug)
        groups, records = {}, {}
        for key, spec in self.groups.items():
            pop, choice, result = (
                state.groups[key],
                decisions[key],
                resolved.groups[key],
            )
            groups[key], died, won, fresh = _advance(
                pop,
                layouts[key],
                spec,
                choice.memory,
                result,
                rng.fork("settle").fork(key),
                self.debug,
            )
            records[key] = Record(
                pop.uid,
                observations[key],
                choice.actions,
                masked(choice.signals, pop.alive),
                intents[key],
                masked(result.events, pop.alive),
                died,
                won,
                fresh,
            )
        return Step(State(state.seed, state.tick + 1, resolved.fields, groups), records)

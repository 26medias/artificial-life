"""Run a controller on receptor frames supplied by a separate simulator."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .components import Controller
from .genetics import Genome
from .tensors import (
    Channels,
    Layout,
    RandomStream,
    check_channels,
    gather,
    masked,
    select,
)


@dataclass(frozen=True)
class BrainState:
    """A tick boundary. IDs belong to the host and never enter the controller."""

    seed: int
    tick: int
    uid: Tensor
    genes: Channels
    memory: Channels


@dataclass(frozen=True)
class BrainStep:
    """Actions, signals and slot numbers are in the same order as the input rows."""

    state: BrainState
    actions: Channels
    signals: Channels
    slots: Tensor


def _find(keys, order, requested):
    # Only real IDs can match. Multiple empty slots have the same sentinel.
    i = torch.searchsorted(keys, requested.contiguous()).clamp_max(keys.shape[1] - 1)
    found = (requested >= 0) & (gather(keys, i) == requested)
    return torch.where(found, gather(order, i), -1)


def _route(previous, uid, parent):
    """Keep incumbent slots and assign arrivals in ID order to the remaining ones."""
    keys, order = previous.sort(1)
    before = _find(keys, order, uid)
    source = _find(keys, order, parent)
    continuing = before >= 0
    sorted_ids, by_id = uid.sort(1)
    repeated = (sorted_ids[:, 1:] >= 0) & (sorted_ids[:, 1:] == sorted_ids[:, :-1])
    invalid = (uid < -1) | (parent < -1)
    invalid |= (parent >= 0) & ((source < 0) | continuing | (uid < 0))
    invalid_roster, arrivals, children = torch.stack(
        (
            invalid.any() | repeated.any(),
            ((uid >= 0) & ~continuing).any(),
            (parent >= 0).any(),
        )
    ).tolist()
    if invalid_roster:
        raise ValueError(
            "Use unique nonnegative IDs or -1. Only new lives may name a parent "
            "from the previous frame in their own world."
        )

    # Process arrivals, padding and incumbents in that order. The last group
    # already has a slot. Separate permutations avoid reserving an ID range.
    priority = torch.where(continuing, 2, (uid < 0).long())
    rows = gather(by_id, gather(priority, by_id).argsort(dim=1, stable=True))
    taken = torch.zeros_like(previous).scatter_add(
        1, before.clamp_min(0), continuing.long()
    )
    free = taken.argsort(dim=1, stable=True)
    slots = torch.where(continuing, before, gather(free, rows.argsort(1)))
    rows = slots.argsort(1)
    return (
        slots,
        rows,
        gather(continuing, rows),
        gather(source, rows),
        arrivals,
        children,
    )


def _pad(x, capacity):
    missing = capacity - x.shape[1]
    if missing == 0:
        return x
    return torch.cat((x, x.new_full((x.shape[0], missing), -1)), 1)


class BrainBatch(nn.Module):
    """Bridge an external simulation to a shared controller with private lives.

    Each call supplies the *complete* living roster per world. Order and row
    count may change. Absence ends a life. To keep an inactive individual,
    include its ID and supply the readings it would have during that time.
    The external simulator owns all sensing, physics, births and deaths.
    """

    def __init__(
        self,
        controller: Controller,
        capacity: int,
        *,
        genome: Genome | None = None,
        group: str = "bodies",
        debug: bool = False,
    ):
        super().__init__()
        if (
            type(capacity) is not int
            or capacity < 1
            or not isinstance(group, str)
            or not group
        ):
            raise ValueError("Use a positive capacity and a population name")
        self.controller = controller
        self.genome = Genome() if genome is None else genome
        self.capacity = capacity
        self.group = group
        self.debug = debug
        self.register_buffer("_reference", torch.empty(0), persistent=False)

    def _layout(self, worlds):
        return Layout(
            worlds, self.capacity, self._reference.device, self._reference.dtype
        )

    def start(self, worlds=1, *, seed=0):
        layout = self._layout(worlds)
        return BrainState(seed, 0, layout.full(-1, dtype=torch.long), {}, {})

    def _populate(self, state, layout, local, alive, resident, sources, children):
        """Generate newborn genes and memory before reading their first frame."""
        initial = RandomStream(
            state.seed, layout.device, "initial", "populations", self.group
        )
        founders = self.genome.founders(
            layout, (initial if state.tick == 0 else local).fork("genes")
        )
        known = state.tick > 0
        check_channels(
            "founders",
            founders,
            layout,
            reference=state.genes if known else None,
            finite=self.debug,
        )
        genes = founders
        if children and founders:
            inherited = self.genome.inherit(
                {k: gather(v, sources.clamp_min(0)) for k, v in state.genes.items()},
                local.fork("inherit"),
            )
            check_channels(
                "offspring", inherited, layout, reference=founders, finite=self.debug
            )
            genes = {
                k: select(sources >= 0, inherited[k], v) for k, v in founders.items()
            }
        if known:
            genes = {k: select(resident, state.genes[k], v) for k, v in genes.items()}
        fresh = self.controller.initial(layout, genes)
        genes = masked(genes, alive)
        check_channels(
            "initial memory",
            fresh,
            layout,
            reference=state.memory if known else None,
            finite=self.debug,
        )
        memory = {
            k: select(alive, select(resident, state.memory[k], v) if known else v)
            for k, v in fresh.items()
        }
        return genes, memory

    def forward(
        self,
        state: BrainState,
        uid: Tensor,
        observations: Channels,
        *,
        parent: Tensor | None = None,
    ) -> BrainStep:
        """Return a new state and one response per row. Use -1 for empty rows.

        Host IDs must be unique among living individuals in each world. An
        optional parent is an ID from the preceding tick, even if that parent
        has died. Omit it or use -1 for founders and continuing individuals.
        """
        layout = self._layout(state.uid.shape[0])
        if (
            state.uid.shape != layout.shape
            or state.uid.device != layout.device
            or state.uid.dtype != torch.long
            or uid.ndim != 2
            or uid.shape[0] != layout.worlds
            or not 1 <= uid.shape[1] <= self.capacity
            or uid.device != layout.device
            or uid.dtype != torch.long
        ):
            raise ValueError(
                "Expected long IDs [world, row] within the allocated capacity"
            )
        if parent is None:
            parent = torch.full_like(uid, -1)
        if (
            parent.shape != uid.shape
            or parent.device != uid.device
            or parent.dtype != uid.dtype
        ):
            raise ValueError("Parent IDs must match the ID layout")
        incoming = Layout(*uid.shape, uid.device, layout.dtype)
        check_channels("observations", observations, incoming)
        ids = _pad(uid, self.capacity)
        slots, rows, resident, sources, arrivals, children = _route(
            state.uid, ids, _pad(parent, self.capacity)
        )
        occupants = gather(ids, rows)
        alive = occupants >= 0
        rng = RandomStream(state.seed, uid.device, "step", str(state.tick))
        local = rng.fork("populations").fork(self.group)
        if arrivals or state.tick == 0:
            genes, memory = self._populate(
                state, layout, local, alive, resident, sources, children
            )
        else:
            genes = masked(state.genes, alive)
            memory = masked(state.memory, alive)

        inputs = {
            k: select(alive, gather(v, rows.clamp_max(incoming.slots - 1)))
            for k, v in observations.items()
        }
        if self.debug:
            check_channels("active inputs", inputs, layout, finite=True)
        decision = self.controller(inputs, memory, genes, local.fork("controller"))
        check_channels(
            "memory", decision.memory, layout, reference=memory, finite=self.debug
        )
        next_state = BrainState(
            state.seed, state.tick + 1, occupants, genes, masked(decision.memory, alive)
        )
        active_slots = slots[:, : incoming.slots]

        def respond(name, values):
            check_channels(name, values, layout, finite=self.debug)
            return {
                k: select(uid >= 0, gather(v, active_slots)) for k, v in values.items()
            }

        return BrainStep(
            next_state,
            respond("actions", decision.actions),
            respond("signals", decision.signals),
            select(uid >= 0, active_slots, -1),
        )

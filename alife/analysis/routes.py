"""Explore once, branch by internal need and recover paths without a policy."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.analysis.risk import decode, encode
from alife.habitats import routes as world
from alife.neural.routes import POLICIES, MapSpec, RouteController

GROUP = world.GROUP
APPEARANCE = {"distinct": None, "repeated": 4}
COLUMNS = (
    "command",
    "arrival",
    "intake0",
    "intake1",
    "store0",
    "store1",
    "record",
    "new",
)


@dataclass(frozen=True)
class Design:
    worlds: int = 256
    explore: int = 192
    steps: int = 6

    def __post_init__(self):
        if any(
            type(k) is not int or k < 1 for k in (self.worlds, self.explore, self.steps)
        ):
            raise ValueError(
                "Use a positive world count and both exploration and testing"
            )


DESIGN = Design()
SPEC = MapSpec()


def need(state, index):
    """A physical perturbation, retaining the preceding contact and motor."""
    pop = state.groups[GROUP]
    stores = pop.body["stores"].clone()
    stores[..., index] = 0
    altered = replace(pop, body={**pop.body, "stores": stores})
    return replace(state, groups={GROUP: altered})


def walk(sim, state, length):
    trace = []
    for _ in range(length):
        old = state.groups[GROUP].memory
        step = sim(state)
        state = step.state
        new = state.groups[GROUP]
        row = step.records[GROUP]
        values = (
            row.actions["motor"],
            row.events["arrival"],
            *row.events["absorbed"].unbind(-1),
            *new.body["stores"].unbind(-1),
            row.signals["record"],
            old["next_free"] != new.memory["next_free"],
        )
        trace.append(
            torch.cat((torch.stack(values, -1), row.signals["immediate"]), -1).squeeze(
                1
            )
        )
    return state, encode(torch.stack(trace).cpu())


@torch.inference_mode()
def sample(
    encoder,
    mixture,
    space,
    appearance,
    seed,
    *,
    design=DESIGN,
    spec=SPEC,
    noise=0.035,
    device="cpu",
    context=None,
):
    if spec.capacity < 2 or max(spec.capacity, space.size) > 256:
        raise ValueError("Record between two and 256 slots and up to 256 sites")

    def sim(policy):
        brain = RouteController(
            encoder, space.actions, spec, policy=policy, context=context
        )
        return world.build(
            space, mixture, brain, noise=noise, textures=APPEARANCE[appearance]
        ).to(device)

    engine = sim("random")
    first = engine.start(design.worlds, seed=seed)
    rows = layout_record(first, space)
    state, rows["explore"] = walk(engine, first, design.explore)
    for policy in POLICIES:
        test = sim(policy)
        rows[policy] = [walk(test, need(state, k), design.steps)[1] for k in (0, 1)]
    return rows


def layout_record(first, space):
    """Initial conditions for checking movement outside the controller."""
    body = first.groups[GROUP].body
    position = body["site"] if space.ports else space.grid.cell_index(body["position"])
    rows = {
        "start": encode(position.cpu()),
        "wiring": encode(body["wiring"].cpu()),
        "targets": encode(first.fields["supply"].argmax(1).cpu()),
    }
    if space.ports:
        rows["paths"] = encode(first.fields["paths"].cpu())
    return rows


def board(data, space, worlds):
    """Derive a site-by-command table for the observer only."""
    n, a = space.size, space.actions
    start = decode(data["start"], torch.Size((worlds,)))
    targets = decode(data["targets"], torch.Size((worlds, 2)))
    wiring = decode(data["wiring"], torch.Size((worlds, a)))
    if (
        (start >= n).any()
        or (targets >= n).any()
        or (targets[:, 0] == targets[:, 1]).any()
        or not wiring.sort(1).values.eq(torch.arange(a)).all()
    ):
        raise ValueError("Invalid starting site, nutrients or motor assignment")
    sites = torch.arange(n)
    if space.ports:
        paths = decode(data["paths"], torch.Size((worlds, n, a)))
        if (
            not paths[:, :, 0].eq((sites + 1) % n).all()
            or not paths.sort(1).values.eq(sites[:, None]).all()
        ):
            raise ValueError("Expected one cycle and independent port permutations")
    else:
        ids = sites.reshape(space.shape)
        paths = torch.stack(
            [
                ids.roll(-sign, d).flatten()
                for sign in (1, -1)
                for d in range(len(space.shape))
            ],
            -1,
        ).expand(worlds, -1, -1)
    adjacency = paths.gather(-1, wiring[:, None].expand(-1, n, -1))
    return start, targets, adjacency


def distances(graph, target):
    """Shortest directed distance to one target in each observed world."""
    w, n, a = graph.shape
    d = torch.full((w, n), n, dtype=torch.long)
    d.scatter_(1, target[:, None], 0)
    links = graph.flatten(1)
    for _ in range(n - 1):
        best = d.gather(1, links).reshape(w, n, a).amin(-1)
        d = torch.minimum(d, 1 + best)
    if (d >= n).any():
        raise ValueError("An unreachable resource")
    return d


def recover(encoded, start, targets, graph, steps, need_index=None):
    """Resolve physical motor wiring, each site entered and the two stores."""
    w, _, a = graph.shape
    data = decode(encoded, torch.Size((steps, w, len(COLUMNS) + a)))
    if (data[..., 7] > 1).any():
        raise ValueError("Unknown memory event")
    verify_movement(data[..., :6], start, targets, graph, need_index)
    return data


def verify_movement(data, start, targets, graph, need_index=None):
    """Verify commands, sites, intake and reserves with no cognitive signals."""
    w, n, a = graph.shape
    if (
        data.ndim != 3
        or data.shape[1:] != (w, 6)
        or data.shape[0] < 1
        or (data < 0).any()
    ):
        raise ValueError("Expected a six-channel movement record")
    action, arrived = data[..., 0], data[..., 1]
    if (action >= a).any() or (arrived >= n).any():
        raise ValueError("Unknown command or arrival")
    prior = torch.cat((start[None], arrived[:-1]))
    expected = graph[torch.arange(w), prior, action]
    intake = (arrived[..., None] == targets).long()
    full = torch.ones(w, 2, dtype=torch.long)
    if need_index is not None:
        full[:, need_index] = 0
    stored = (full + intake.cumsum(0)).clamp_max(1)
    if not (
        arrived.equal(expected)
        and data[..., 2:4].equal(intake)
        and data[..., 4:6].equal(stored)
    ):
        raise ValueError("Movement, contact or reserve history is inconsistent")


class Ledger:
    """Independent observer of key reuse, recorded edges and motor choices.

    Records are indexed by the memory address in the trace. True site
    indices are retained only to score the matches after the fact.
    """

    def __init__(self, start, actions, spec):
        w = len(start)
        self.batch = torch.arange(w)
        self.spec = spec
        self.site = start
        self.origin = torch.full((w, spec.capacity), -1)
        self.remaining = torch.zeros(w, dtype=torch.long)
        self.link = torch.full((w, spec.capacity, actions), -1)
        self.food = torch.zeros(w, spec.capacity, actions, 2, dtype=torch.long)
        self.prev = None
        self.recognized = 0
        self.mistaken = 0

    def branch(self):
        fresh = Ledger(self.site, self.link.shape[-1], self.spec)
        fresh.prev = self.prev
        for name in ("origin", "remaining", "link", "food"):
            setattr(fresh, name, getattr(self, name).clone())
        return fresh

    def observe(self, row):
        b, cap = self.batch, self.spec.capacity
        key = row[:, 6]
        new = row[:, 7].bool()
        if (key >= cap).any() or not key[new].equal(self.remaining[new] % cap):
            raise ValueError("Unknown key or wrong replacement order")
        remembered = self.origin[b, key]
        if ((remembered < 0) & ~new).any():
            raise ValueError("Recalled an unoccupied entry")
        self.recognized += int((~new).sum())
        self.mistaken += int((~new & (remembered != self.site)).sum())
        self.origin[b[new], key[new]] = self.site[new]
        # Incoming and outgoing records of the replaced entry expire together.
        if ((self.remaining >= cap) & new).any():
            self.link[b[new], key[new]] = -1
            self.link.masked_fill_(
                new[:, None, None] & (self.link == key[:, None, None]), -1
            )
            self.food[self.link < 0] = 0
        self.remaining += new
        if self.prev is not None:
            source, action, amount = self.prev
            valid = ~(new & (source == key))
            ix = (b[valid], source[valid], action[valid])
            self.link[ix] = key[valid]
            self.food[ix] = amount[valid]
        self.prev = (key, row[:, 0], row[:, 2:4])
        self.site = row[:, 1]

    def check(self, row, stores, policy):
        """Count steps to a remembered payoff, without the discounted planner."""
        b, key = self.batch, row[:, 6]
        match = (self.food * (1 - stores[:, None, None, :])).sum(-1) > 0
        if not row[:, 8:].equal(match[b, key].long()):
            raise ValueError("One-step prediction disagrees with observed experience")
        if policy == "random":
            return
        horizon = self.spec.depth if policy != "immediate" else 1
        # Integer path length and a strictly positive discount below one
        # give the same ordering for single-unit outcomes.
        target = self.link.clamp_min(0)
        if policy == "rewired":
            target = (target + 1) % self.remaining.clamp_max(self.spec.capacity)[
                :, None, None
            ]
        lengths = torch.where(match, 1, horizon + 1)
        for _ in range(horizon - 1):
            shortest = lengths.amin(-1)
            next_distance = shortest[b[:, None, None], target]
            lengths = torch.minimum(
                lengths, 1 + next_distance.masked_fill(self.link < 0, horizon + 1)
            )
        costs = lengths[b, key]
        if not costs[b, row[:, 0]].equal(costs.amin(-1)):
            raise ValueError("The chosen action missed a better recorded route")


def inspect(data, space, design=DESIGN, spec=SPEC, *, details=False):
    if not 0 < spec.discount < 1:
        raise ValueError("This shortest-path check needs a strict discount")
    w = design.worlds
    start, targets, graph = board(data, space, w)
    explore = recover(data["explore"], start, targets, graph, design.explore)
    if explore[..., 8:].any():
        raise ValueError("Full stores must have zero immediate value")
    ledger = Ledger(start, space.actions, spec)
    split = 0
    for row in explore:
        if details:
            known_site = (ledger.origin == ledger.site[:, None]).any(-1)
            split += int((known_site & row[:, 7].bool()).sum())
        ledger.observe(row)
    at = ledger.site
    b = ledger.batch
    distance = torch.stack([distances(graph, t) for t in targets.unbind(1)])
    eligible = distance[:, b, at] >= 2
    reports = {
        "eligible": eligible.double().mean().view(1),
        "occupied": ledger.origin.ge(0).sum(1).double().mean().view(1),
        "recognized": torch.tensor(
            [ledger.recognized / (w * design.explore)], dtype=torch.double
        ),
        "wrong": torch.tensor(
            [ledger.mistaken / (w * design.explore)], dtype=torch.double
        ),
    }
    if details:
        total = w * design.explore
        for name, count in {
            "correct": ledger.recognized - ledger.mistaken,
            "novel": total - ledger.recognized,
            "split": split,
        }.items():
            reports[name] = torch.tensor([count / total], dtype=torch.double)
    ref = {}
    for policy in POLICIES:
        if len(data[policy]) != 2:
            raise ValueError("Expected matched tests of both nutrients")
        traces = []
        for nutrient, encoded in enumerate(data[policy]):
            trace = recover(encoded, at, targets, graph, design.steps, nutrient)
            book = ledger.branch()
            stores = torch.ones(w, 2, dtype=torch.long)
            stores[:, nutrient] = 0
            for i, row in enumerate(trace):
                book.observe(row)
                if details and i == 0:
                    known = (book.link[b, row[:, 6]] >= 0).double().mean().view(1)
                    if not reports.setdefault("support", known).equal(known):
                        raise ValueError("Different first-step action coverage")
                book.check(row, stores, policy)
                stores = row[:, 4:6]
            # A need and a readout can change the chosen action but
            # cannot change the first sensory match. Within one need
            # immediate predictions must also match between all readouts.
            first = trace[0, :, 6:]
            if not ref.setdefault(nutrient, first).equal(first):
                raise ValueError("Unmatched initial predictions")
            traces.append(trace)
        left, right = traces
        if not left[0, :, 6:8].equal(right[0, :, 6:8]):
            raise ValueError("Need changed the initial sensory match")
        if policy == "random" and not left[..., 0].equal(right[..., 0]):
            raise ValueError("A random command used an internal reading")
        success = torch.stack((left[..., 4], right[..., 5])).double()
        arrivals = torch.stack((left[0, :, 1], right[0, :, 1]))
        closer = distance[torch.arange(2)[:, None], b, arrivals] < distance[:, b, at]
        reports[policy + ".success"] = success.mean((0, 2))
        reports[policy + ".changed"] = (
            left[0, :, 0].ne(right[0, :, 0]).double().mean().view(1)
        )
        reports[policy + ".shortest"] = (
            closer[eligible].double().mean().view(1) if eligible.any() else None
        )
    for policy in POLICIES[1:]:
        for field in ("success", "shortest", "changed"):
            a = reports["plan." + field]
            z = reports[policy + "." + field]
            reports["plan-" + policy + "." + field] = None if a is None else a - z
    return reports

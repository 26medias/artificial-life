"""Swap bodily stores on a self-chosen trip and branch eight movements forward."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from alife.analysis import odometry as o
from alife.analysis import sustenance as s
from alife.analysis import tiles
from alife.analysis import wayfinding as w
from alife.analysis.measurements import decode, encode
from alife.habitats import tiles as h
from alife.habitats.wayfinding import GROUP, SCALE
from alife.learning.branches import PairedSegment, stack_worlds, take_worlds
from alife.neural.odometry import MotionController

CONDITIONS = ("intact", "hide", "omit", "erase")
STORES = ("own", "swap")
ARMS = tuple((c, k) for c in CONDITIONS for k in STORES) + (("duplicate", "own"),)
LEVELS = s.LEVELS


@dataclass(frozen=True)
class Design:
    worlds: int = 256
    end: int = 384
    block: int = 8

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1 for x in (self.worlds, self.end, self.block)
            )
            or self.end % self.block
            or self.block > self.end
        ):
            raise ValueError("Use positive counts and complete decision windows")


DESIGN = Design()


class Readout(nn.Module):
    """Perform the two motor omissions after all records have updated."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.channels = policy.channels

    @property
    def gland(self):
        return self.policy.gland

    def forward(self, frame, options, memory, *, block_pool):
        _, omit, erase = memory["intervention"].unbind(-1)
        # [calibrated, prior command, length, recent movement, record 1, record 2].
        normal = torch.zeros_like(omit)
        remove = torch.stack((normal, omit, normal, omit, erase, erase), -1)
        options = options.masked_fill(remove.unsqueeze(-2), 0)
        private = {k: v for k, v in memory.items() if k != "intervention"}
        return self.policy(frame, options, private, block_pool=block_pool)


class Probe(MotionController):
    """An external adapter. No test flags or body coordinates enter the policy."""

    def __init__(self, encoder, policy, terrain):
        super().__init__(encoder, Readout(policy), terrain.actions, len(terrain.shape))

    def initial(self, layout, genes):
        return {
            **super().initial(layout, genes),
            "intervention": layout.zeros(3, dtype=torch.bool),
        }

    def forward(self, observations, memory, genes, rng):
        hide, omit, erase = memory["intervention"].unbind(-1)
        shown = {
            **observations,
            "internal": torch.where(hide.unsqueeze(-1), 0.5, observations["internal"]),
        }
        out = super().forward(shown, memory, genes, rng)
        flags = torch.stack((hide, torch.zeros_like(omit), erase), -1)
        return replace(out, memory={**out.memory, "intervention": flags})


def branch(state):
    """Apply each physical exchange once, before the first new reading."""
    flags = (
        torch.tensor(
            [[k == "swap", c == "hide", c == "omit", c == "erase"] for c, k in ARMS],
            dtype=torch.bool,
            device=state.device,
        )
        .repeat_interleave(state.worlds, 0)
        .unsqueeze(1)
    )
    combined = stack_worlds([state] * len(ARMS))
    pop = combined.groups[GROUP]
    levels = pop.body["stores"]
    stores = torch.where(flags[..., :1], levels.flip(-1), levels)
    new = replace(
        pop,
        body={**pop.body, "stores": stores},
        memory={**pop.memory, "intervention": flags[..., 1:]},
    )
    return replace(combined, groups={**combined.groups, GROUP: new})


@torch.inference_mode()
def sample(
    encoder, mixture, policy, terrain, seed, *, design=DESIGN, device="cpu", capture=0
):
    actor = Probe(encoder, policy, terrain)
    engine = h.build(
        terrain, mixture, actor, motion_noise=o.NOISE, fixed_at_birth=True
    ).to(device)
    n = design.worlds
    original = engine.start(n, seed=seed)
    layout = w.geometry(original)
    layout["keep"] = original.fields["keep"].tolist()
    control = PairedSegment(
        engine, o.measure, worlds=n, block=design.block, capture=capture
    )
    traces = []
    for end in range(design.block, design.end + 1, design.block):
        final, trace = control(branch(original), end)
        traces.append(trace.cpu())
        # Only these rows can be parents of the next experimental fork.
        original = take_worlds(final, 0, n)
    data = torch.cat(traces).unflatten(1, (len(ARMS), n))
    d = len(terrain.shape)
    drift = w.quantum(data[..., 6 + d :])
    if not drift.equal(drift[:, :1].expand_as(drift)):
        raise ValueError("Different execution disturbances across copies")
    layout["disturbance"] = w.pack_disturbance(drift[:, 0])
    return {
        "layout": layout,
        "motor": encode(data[..., 0]),
        "effects": s.digest(data[..., 1:6]),
        "positions": w.position_digest(w.quantum(data[..., 6 : 6 + d])),
    }


@dataclass(frozen=True)
class Paths:
    """Arrays carry [fork, time, arm, world, ...] during each short test."""

    motor: torch.Tensor
    meals: torch.Tensor
    reserves: torch.Tensor
    prefix: torch.Tensor
    visited: torch.Tensor
    outside: torch.Tensor
    quiet: torch.Tensor
    aligned: torch.Tensor

    @property
    def eligible(self):
        return (
            self.visited
            & self.outside
            & self.quiet
            & (self.prefix[..., 0] != self.prefix[..., 1])
        )


def integrate(initial, meals):
    """Integrate physical stores after a possible one-time exchange."""
    if initial.shape != meals[:, 0].shape or initial.shape[-1] != 2 or initial.ndim < 3:
        raise ValueError("Use both stores at every fork")
    levels = initial
    out = []
    for pulse in meals.unbind(1):
        levels = torch.where(pulse, LEVELS, (levels - 1).clamp_min(0))
        out.append(levels)
    return torch.stack(out, 1)


def reconstruct(raw, terrain, design=DESIGN):
    """Recover contacts and pre-fork opportunities without using any learned model."""
    layout = raw["layout"]
    bounds, birth, sites, vectors, drift = w.board(layout, terrain, design)
    keep = (birth[:, None] - sites + bounds // 2) // bounds
    if keep.tolist() != layout["keep"]:
        raise ValueError("A fixed source moved")
    sites = sites + keep * bounds
    n, t, k = design.worlds, design.end, design.block
    motor = decode(raw["motor"], torch.Size((t, len(ARMS), n)))
    if (motor >= terrain.actions).any():
        raise ValueError("Unrecognized movement")
    if not motor[:, 0].equal(motor[:, -1]):
        raise ValueError("A duplicate trajectory changed")
    if not motor[:, 2].equal(motor[:, 3]):
        raise ValueError("Hidden stores affected the commands")
    disp = vectors[torch.arange(n), motor] + drift[:, None]
    home = disp[:, 0]
    starts = (birth + home.cumsum(0) - home)[::k]
    previous = torch.cat((torch.zeros_like(home[:1]), home[k - 1 : -1 : k]))
    axis = sites[:, 0] - sites[:, 1]
    # Float64 products avoid squaring a fixed-point dot product in int64.
    v, d = previous.double(), axis.double()
    aligned = 2 * (v * d).sum(-1).square() >= v.square().sum(-1) * d.square().sum(-1)

    moves = disp.unflatten(0, (-1, k))
    after = starts[:, None, None] + moves.cumsum(1)
    if w.position_digest(after % bounds) != raw["positions"]:
        raise ValueError("Different path from the simulation")
    delta = (after - moves).unsqueeze(-2) - sites
    meals = tiles.crossed(delta, moves, terrain.radius)
    outside = (
        (starts.unsqueeze(-2) - sites).square().sum(-1) > (terrain.radius * SCALE) ** 2
    ).all(-1)

    # Count backwards from each fork to the latest receipt in the *continuous*
    # unaltered history. The first fork starts full and has no prior receipt.
    base = meals[:, :, 0].flatten(0, 1)
    numbers = torch.arange(1, t + 1)[:, None, None]
    latest = (base * numbers).cummax(0).values
    last = torch.cat((torch.zeros_like(latest[:1]), latest[k - 1 : -1 : k]))
    visited = (last > 0).all(-1)
    quiet = ~torch.cat((torch.zeros_like(base[:1]), base[k - 1 : -1 : k])).any(-1)
    prefix = (LEVELS + last - torch.arange(0, t, k)[:, None, None]).clamp_min(0)
    swapped = torch.tensor([k == "swap" for _, k in ARMS])[None, :, None, None]
    initial = torch.where(swapped, prefix[:, None].flip(-1), prefix[:, None])
    levels = integrate(initial, meals)
    effects = torch.cat((meals.sum(-1, keepdim=True), meals, levels), -1)
    if s.digest(effects) != raw["effects"]:
        raise ValueError("Changed intake or stores")
    continuous = (LEVELS + latest - numbers).clamp_min(0)
    if not continuous.equal(levels[:, :, 0].flatten(0, 1)):
        raise ValueError("A counterfactual leaked into the continuing history")
    return Paths(
        motor.unflatten(0, (-1, k)),
        meals,
        levels,
        prefix,
        visited,
        outside,
        quiet,
        aligned,
    )


def first_site(meals):
    """+1 for channel zero first, -1 for one, zero on a joint hit or miss."""
    width = meals.shape[1]
    rank = torch.arange(width).view(1, width, 1, 1, 1)
    first = torch.where(meals, rank, width).amin(1)
    return (first[..., 1] - first[..., 0]).sign()


def summarize(paths):
    """One independent row per fit. Each repeated fork has the same weight."""
    ok = paths.eligible
    counts = ok.long().sum(0)
    n = counts > 0
    rates = {}

    def put(name, x, mask=None):
        samples = x.double() if mask is None else x[mask].double()
        rates[name] = None if not samples.numel() else samples.mean().view(1)

    put("opportunities", ok.sum())
    put("lives", n.sum())
    put("eligible", ok)
    put("ever", n)
    put("visited", paths.visited)
    put("aligned", paths.aligned, ok)
    put("background", paths.reserves[:, :, 0].amin(-1) / float(LEVELS))

    # Positive when channel zero is the one in shorter supply before the exchange.
    target = (paths.prefix[..., 1] - paths.prefix[..., 0]).sign()
    hits = first_site(paths.meals)
    contacts = paths.meals.any(1).any(-1)
    first = paths.motor[:, 0]
    exchange = integrate(paths.prefix.flip(-1), paths.meals[:, :, 0])
    forced = exchange.amin(-1).double().mean(1) / LEVELS
    results = {}
    for condition in CONDITIONS:
        original, swap = (ARMS.index((condition, k)) for k in STORES)
        own = hits[:, original] * target
        other = -hits[:, swap] * target
        score = (own + other).double() / 2
        if condition == "hide" and score.any():
            raise ValueError("Hidden readings affected arrivals")
        equal = target == 0
        same = paths.motor[:, :, original] == paths.motor[:, :, swap]
        if not same.all(1)[equal].all():
            raise ValueError("Swapping identical reserves changed an action")
        delta = first[:, original] != first[:, swap]
        lower = paths.reserves[:, :, swap].amin(-1).double().mean(1) / LEVELS
        comparison = {
            "score": score,
            "own": own,
            "swap": other,
            "both": (own == 1) & (other == 1),
            "opposite": (own == -1) & (other == -1),
            "own_first": own == 1,
            "swap_first": other == 1,
            "own_wrong": own == -1,
            "swap_wrong": other == -1,
            "own_miss": ~contacts[:, original],
            "swap_miss": ~contacts[:, swap],
            "first_change": delta,
            "changed": ~same.all(1),
            "lower": lower,
        }
        if condition == "intact":
            comparison.update({"forced": forced, "benefit": lower - forced})
        else:
            for key in ("score", "both", "first_change", "lower"):
                put(
                    f"intact-{condition}.{key}",
                    results["intact"][key].double() - comparison[key].double(),
                    ok,
                )
        results[condition] = comparison
        for key, val in comparison.items():
            put(f"{condition}.{key}", val, ok)
        put(f"{condition}.all", score * ok)
        put(f"{condition}.by_life", (score * ok).sum(0) / counts.clamp_min(1), n)
        for label, subset in (("aligned", paths.aligned), ("across", ~paths.aligned)):
            for key in ("score", "both", "first_change"):
                put(f"{condition}.{label}.{key}", comparison[key], ok & subset)
    return rates

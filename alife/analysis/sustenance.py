"""Continuous metabolism and private reinforcement of a memory choice."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import torch

from alife.analysis import forecast_choice as f
from alife.analysis import routes as r
from alife.habitats import routes as h
from alife.learning.branches import PairedSegment, stack_worlds, take_worlds
from alife.neural.sustenance import ReinforcedRoutes

ACTIVE = ("learn", "uniform", "reverse")
FROZEN = ("keep", "erase")
FIXED = (*f.NAMES, *("large_" + k for k in f.NAMES), "random")
ARMS = (*ACTIVE, *FIXED, *FROZEN)
GROUP = h.GROUP
LEVELS = 16


@dataclass(frozen=True)
class Design:
    worlds: int = 96
    period: int = 96
    duration: int = 6
    block: int = 32

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (self.worlds, self.period, self.duration, self.block)
            )
            or self.period % self.duration
            or self.period % self.block
        ):
            raise ValueError(
                "Use positive counts and align census, decision and draw blocks"
            )

    @property
    def end(self):
        return 8 * self.period

    @property
    def branch(self):
        return 6 * self.period


DESIGN = Design()


def measure(before, step):
    record = step.records[GROUP]
    body = step.state.groups[GROUP].body
    command = record.actions["motor"]
    signals = record.signals
    columns = [
        command,
        record.events["arrival"],
        *record.events["absorbed"].unbind(-1),
        *(LEVELS * body["stores"]).unbind(-1),
    ]
    if "expert" in signals:
        columns.extend([signals["expert"], signals["payoff"]])
    return torch.stack(columns, -1).squeeze(1)


def agent(model, space, design, *, scale=1.0, learn=True):
    members = [f.member(model, space.actions, i) for i in range(len(f.NAMES))]
    return ReinforcedRoutes(members, duration=design.duration, scale=scale, learn=learn)


def erase(state):
    """Intervene on the actor only. Leave prior sensation and maps undisturbed."""
    old = state.groups[GROUP]
    memory = {
        **old.memory,
        "choice.actor": torch.zeros_like(old.memory["choice.actor"]),
    }
    return replace(state, groups={GROUP: replace(old, memory=memory)})


def digest(values):
    """A compact check on every physical consequence of every motor choice."""
    return hashlib.sha256(r.encode(values).encode("ascii")).hexdigest()


def pack(trace, design):
    data = trace.cpu()
    record = {"motor": r.encode(data[..., 0].T), "effects": digest(data[..., 1:6])}
    if data.shape[-1] == 8:
        chosen = data[..., 6]
        if (
            not chosen[:: design.duration]
            .repeat_interleave(design.duration, 0)
            .equal(chosen)
        ):
            raise ValueError("Readout switched inside a bout")
        value = data[..., 7] * (LEVELS * design.duration)
        if not torch.allclose(value, value.round(), rtol=0, atol=2e-5):
            raise ValueError("Feedback is inconsistent with the levels")
        mid = torch.arange(len(data)) % design.duration != 0
        if value[mid].any():
            raise ValueError("Unexpected preference update between choices")
        record["choice"] = r.encode(chosen[:: design.duration].T)
        record["feedback"] = value[:: design.duration].round().long().tolist()
    return record


def fixed(model, space, name):
    if name == "random":
        return f.member(model, space.actions, 0, policy="random")
    large = name.startswith("large_")
    index = f.NAMES.index(name.removeprefix("large_"))
    return f.member(model, space.actions, index, capacity=96 if large else 32)


@torch.inference_mode()
def sample(model, mixture, space, seed, *, design=DESIGN, device="cpu", capture=0):
    worlds = design.worlds
    n = len(f.TEXTURES) * worlds
    setup, records = {}, {key: {} for key in f.TEXTURES}

    def engine(brain, textures=None):
        return h.build(
            space, mixture, brain, textures=textures, maintenance=1 / LEVELS
        ).to(device)

    def start(brain):
        branches = []
        for textures in f.TEXTURES.values():
            first = engine(brain, textures).start(worlds, seed=seed)
            layout = r.layout_record(first, space)
            if setup and setup != layout:
                raise ValueError("Different worlds or motor wiring at start")
            setup.update(layout)
            branches.append(first)
        return stack_worlds(branches)

    def runner(brain):
        return PairedSegment(
            engine(brain), measure, worlds=worlds, block=design.block, capture=capture
        )

    def store(name, data):
        if data.shape[1] != n:
            raise ValueError("Missing texture branch")
        for key, part in zip(f.TEXTURES, data.split(worlds, dim=1), strict=True):
            records[key][name] = pack(part, design)

    # Only the private feedback is intervened on. No controller reads the
    # position of a body in this stack or the current texture treatment.
    scale = torch.tensor([1.0, 0.0, -1.0]).repeat_interleave(n).view(-1, 1)
    initial = start(agent(model, space, design))
    learn = runner(agent(model, space, design, scale=scale))
    branch, early = learn(stack_worlds([initial] * len(ACTIVE)), design.branch)
    _, late = learn(branch, design.end)
    for key, part in zip(ACTIVE, torch.cat((early, late)).split(n, dim=1), strict=True):
        store(key, part)
    del learn

    source = take_worlds(branch, 0, n)
    group = source.groups[GROUP]
    actor = group.memory["choice.actor"]
    if group.memory["choice.phase"].any():
        raise ValueError("Preference fork must be at a choice boundary")
    state = stack_worlds([source, erase(source)])
    frozen = runner(agent(model, space, design, learn=False))
    end, late = frozen(state, design.end)
    if not torch.equal(
        end.groups[GROUP].memory["choice.actor"],
        state.groups[GROUP].memory["choice.actor"],
    ):
        raise ValueError("Frozen preferences changed")
    for key, part in zip(FROZEN, late.split(n, dim=1), strict=True):
        store(key, part)
    fork = {
        "actor": actor.cpu().tolist(),
        "stores": r.encode((LEVELS * group.body["stores"]).cpu()),
    }
    position = (
        group.body["site"]
        if space.ports
        else space.grid.cell_index(group.body["position"])
    )
    fork["site"] = r.encode(position.cpu())
    del frozen
    for key in FIXED:
        brain = fixed(model, space, key)
        _, trace = runner(brain)(start(brain), design.end)
        store(key, trace)
    return {"layout": setup, "fork": fork, "records": records}


def recover(raw, sites, graph, targets, levels, steps, design):
    """Replay integer maintenance and replenishment independently of the body."""
    w = sites.numel()
    commands = r.decode(raw["motor"], torch.Size((w, steps))).T
    if (commands >= graph.shape[-1]).any():
        raise ValueError("Motor out of range")
    batch = torch.arange(w)
    arrivals = []
    for action in commands:
        sites = graph[batch, sites, action]
        arrivals.append(sites)
    position = torch.stack(arrivals)
    intake = (position[..., None] == targets).long()
    # Backdate a last meal to represent partial stores at the fork.
    times = torch.arange(1, steps + 1)[:, None, None]
    meals = torch.where(intake.bool(), times, levels - LEVELS)
    latest = meals.cummax(0).values
    stores = (LEVELS - (times - latest)).clamp_min(0)
    effects = torch.cat((position[..., None], intake, stores), -1)
    if digest(effects) != raw["effects"]:
        raise ValueError("Movement, intake or reserve replay disagrees")
    return commands, effects


def choice_record(raw, arm, design, prior, lower):
    """Check the feedback from the preceding bout at each choice."""
    d = design.duration
    decisions = len(lower) // d
    actual = r.decode(raw["choice"], torch.Size((design.worlds, decisions))).T
    if (actual >= len(f.NAMES)).any():
        raise ValueError("Unknown readout")
    measured = lower.reshape(decisions, d, design.worlds).sum(1)
    expected = torch.zeros_like(measured)
    if arm in FROZEN:
        # One pending reading. Both branches ignore this last teaching signal.
        expected[0] = prior[-d:].sum(0)
    else:
        gain = {"learn": 1, "uniform": 0, "reverse": -1}[arm]
        expected[1:] = measured[:-1] * gain
    if not torch.tensor(raw["feedback"]).equal(expected):
        raise ValueError("Private feedback disagrees with the lower reserve")
    return actual.repeat_interleave(d, 0)


def acquisition(intake, interval, *, exclusive=True):
    """Cumulative encounters at each census, including every starting individual."""
    if (
        intake.ndim != 3
        or intake.shape[-1] != 2
        or not intake.shape[1]
        or type(interval) is not int
        or interval < 1
        or not len(intake)
        or len(intake) % interval
        or (intake < 0).any()
        or (intake > 1).any()
        or not intake.equal(intake.bool())
        or exclusive
        and (intake.sum(-1) > 1).any()
    ):
        raise ValueError("Invalid pair of encounter indicators")
    counts = intake.long().cumsum(0)[interval - 1 :: interval]
    kinds = counts.gt(0).sum(-1)
    return {
        k: v.double().mean(1)
        for k, v in {
            "both": kinds == 2,
            "neither": kinds == 0,
            "one": kinds == 1,
            "repeat_one": (kinds == 1) & (counts.sum(-1) > 1),
        }.items()
    }


def metrics(effects, design, used):
    intake, stores = effects[..., 1:3], effects[..., 3:5]
    lower = stores.amin(-1)
    stats = {
        "reserve": lower.double() / LEVELS,
        "supplied": lower > 0,
        "first": intake[..., 0],
        "second": intake[..., 1],
    }
    if used is not None:
        stats.update({name: used == i for i, name in enumerate(f.NAMES)})
    result = {}
    for k, x in stats.items():
        curve = x.double().reshape(len(x) // design.period, -1).mean(-1)
        result[k] = curve
        if len(curve) == 8:
            result["late_" + k] = curve[-4:].mean().view(1)
    return result


def inspect(archive, space, design=DESIGN):
    if set(archive["records"]) != set(f.TEXTURES):
        raise ValueError("Incomplete texture comparison")
    start, targets, graph = r.board(archive["layout"], space, design.worlds)
    full = torch.full((design.worlds, 2), LEVELS, dtype=torch.long)
    fork = archive["fork"]
    n = len(f.TEXTURES) * design.worlds
    positions = r.decode(fork["site"], torch.Size((n,)))
    levels = r.decode(fork["stores"], torch.Size((n, 2)))
    actor = torch.tensor(fork["actor"])
    if (
        actor.shape != (n, 1, 3)
        or not actor.isfinite().all()
        or (actor.norm(dim=-1) > 8.00001).any()
    ):
        raise ValueError("Invalid preference snapshot")
    results = {}
    for i, appearance in enumerate(f.TEXTURES):
        arms = archive["records"][appearance]
        if set(arms) != set(ARMS):
            raise ValueError("Missing preference or capacity control")
        sl = slice(i * design.worlds, (i + 1) * design.worlds)
        data = {}
        for arm in ARMS:
            frozen = arm in FROZEN
            raw = arms[arm]
            commands, effects = recover(
                raw,
                positions[sl] if frozen else start,
                graph,
                targets,
                levels[sl] if frozen else full,
                design.end - design.branch if frozen else design.end,
                design,
            )
            used = None
            if arm in ACTIVE or frozen:
                lower = effects[..., 3:5].amin(-1)
                if arm == "learn":
                    point = effects[design.branch - 1]
                    if not positions[sl].equal(point[:, 0]) or not levels[sl].equal(
                        point[:, 3:5]
                    ):
                        raise ValueError("Late copies did not start from this life")
                    prior = lower[: design.branch]
                used = choice_record(raw, arm, design, prior, lower)
                initial = torch.stack(
                    [commands[: design.duration], used[: design.duration]]
                )
                if arm == "learn":
                    reference = initial
                if arm in ACTIVE and not reference.equal(initial):
                    raise ValueError("Choices differed before a first bout of feedback")
            data.update(
                {arm + "." + k: v for k, v in metrics(effects, design, used).items()}
            )
        for j, key in enumerate(f.NAMES):
            data["fork." + key] = actor[sl, 0].double().softmax(-1)[:, j].mean().view(1)
        results[appearance] = data
    return results


def contrasts(rows):
    bodies = tuple(h.SPACES)
    groups = dict(rows)
    groups["all"] = f.average(list(rows.values()))
    for body in bodies:
        groups[body] = f.average(
            [rows[body + "." + appearance] for appearance in f.TEXTURES]
        )
    for appearance in f.TEXTURES:
        groups[appearance] = f.average([rows[b + "." + appearance] for b in bodies])
    results = {}
    for key, row in groups.items():
        out = dict(row)
        for k in ("reserve", "supplied", "first", "second"):
            out[f"keep-erase.{k}"] = row["keep." + k] - row["erase." + k]
            for arm in ("uniform", "reverse", *FIXED):
                for field in (k, "late_" + k):
                    out[f"learn-{arm}.{field}"] = (
                        row["learn." + field] - row[arm + "." + field]
                    )
        for cap, prefix in ((32, ""), (96, "large_")):
            best = torch.stack(
                [row[prefix + name + ".late_reserve"] for name in f.NAMES]
            ).amax(0)
            out[f"best{cap}.late_reserve"] = best
            out[f"learn-best{cap}.late_reserve"] = row["learn.late_reserve"] - best
        results.update({key + "." + k: v for k, v in out.items()})
    return results

"""Paired trials of a private selector with archived sensory prediction outcomes."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis import routes as r
from alife.habitats import routes as habitat
from alife.neural.context import Lags, SensoryContext
from alife.neural.forecast_choice import PredictiveRoutes
from alife.neural.routes import RouteController

NAMES = ("current", "reading", "arrival")
LAGS = (None, Lags((1,), ()), Lags())
READOUTS = ("selected", *NAMES, *("large_" + k for k in NAMES))
TEXTURES = {"distinct": None, "intermediate": 12, "repeated": 4}
THRESHOLD = 0.96
GROUP = habitat.GROUP


def member(model, actions, index, *, capacity=32, policy="plan"):
    lag = LAGS[index]
    context = SensoryContext(r.SPEC.width, actions, lag) if lag else None
    width = context.width if context else r.SPEC.width
    spec = replace(r.SPEC, width=width, capacity=capacity)
    return RouteController(model, actions, spec, context=context, policy=policy)


def combination(model, actions, *, policy="plan"):
    return PredictiveRoutes(
        [member(model, actions, i, policy=policy) for i in range(len(NAMES))], THRESHOLD
    )


def isolate(state, i):
    """Keep the same body, moment, physical world and one private memory."""
    old = state.groups[GROUP]
    memory = PredictiveRoutes.get(old.memory, i)
    return replace(state, groups={GROUP: replace(old, memory=memory)})


def walk(sim, state, length, *, joint=False):
    """Record physical consequences separately from any selection signals."""
    history, assessments, choices = [], [], []
    for _ in range(length):
        step = sim(state)
        state = step.state
        subject = state.groups[GROUP]
        row = step.records[GROUP]
        history.append(
            torch.stack(
                (
                    row.actions["motor"],
                    row.events["arrival"],
                    *row.events["absorbed"].unbind(-1),
                    *subject.body["stores"].unbind(-1),
                ),
                -1,
            ).squeeze(1)
        )
        if joint:
            assessments.append(row.signals["assessment"].squeeze(1))
            choices.append(row.signals["expert"].squeeze(1))
    seen = torch.stack(history).long()
    if joint:
        return state, seen, torch.stack(assessments), torch.stack(choices)
    return state, seen


def pack_assessments(values):
    if values.ndim != 3 or values.shape[-1] != 3 or (values.abs() > 1).any():
        raise ValueError("Expected three sensory forecast judgments")
    digits = values + 1
    return r.encode(digits[..., 0] + 3 * digits[..., 1] + 9 * digits[..., 2])


def unpack_assessments(raw, design):
    values = r.decode(raw, torch.Size((design.explore, design.worlds)))
    if (values >= 27).any():
        raise ValueError("Invalid forecast digits")
    return torch.stack([(values // p) % 3 - 1 for p in (1, 3, 9)], -1)


@torch.inference_mode()
def sample(model, mixture, space, appearance, seed, *, design=r.DESIGN, device="cpu"):
    def engine(controller):
        return habitat.build(
            space, mixture, controller, textures=TEXTURES[appearance]
        ).to(device)

    # With full reserves every score is zero. Omit unused lookahead.
    collect = engine(combination(model, space.actions, policy="random"))
    first = collect.start(design.worlds, seed=seed)
    common = r.layout_record(first, space)
    base, past, feedback, _ = walk(collect, first, design.explore, joint=True)
    if feedback[0].any():
        raise ValueError("No forecast can precede the first observation")
    common["past"] = r.encode(past.cpu())

    # Fork before the first command under a change of need. This final
    # observation scores the motor command at the end of exploration.
    deployed = engine(combination(model, space.actions))
    outcomes = {}
    tests = []
    for need in (0, 1):
        _, trace, delta, choice = walk(
            deployed, r.need(base, need), design.steps, joint=True
        )
        if need == 0:
            last = delta[0]
            selected = choice[0]
        elif not (torch.equal(last, delta[0]) and torch.equal(selected, choice[0])):
            raise ValueError(
                "Changing the missing nutrient altered the prediction evidence"
            )
        active = torch.cat(
            [torch.ones_like(trace[:1, :, 0]), 1 - trace[:-1, :, 4 + need]]
        ).bool()
        if (active & (choice != selected)).any():
            raise ValueError("A decision changed before the body could refill")
        tests.append(trace)
    outcomes["selected"] = r.encode(torch.stack(tests).cpu())
    judgments = torch.cat([feedback[1:], last.unsqueeze(0)], 0)

    for i, name in enumerate(NAMES):
        agent = engine(member(model, space.actions, i))
        only = isolate(base, i)
        controls = [walk(agent, r.need(only, k), design.steps)[1] for k in (0, 1)]
        outcomes[name] = r.encode(torch.stack(controls).cpu())

        # A separate 96-slot memory also has to learn from the very first
        # reading. It never shares a command or observation from the test.
        larger = engine(member(model, space.actions, i, capacity=96, policy="random"))
        initial = larger.start(design.worlds, seed=seed)
        state, observed = walk(larger, initial, design.explore)
        if not torch.equal(observed, past):
            raise ValueError("Larger memory changed exploration")
        read = engine(member(model, space.actions, i, capacity=96))
        controls = [walk(read, r.need(state, k), design.steps)[1] for k in (0, 1)]
        outcomes["large_" + name] = r.encode(torch.stack(controls).cpu())
    return common, {
        "forecasts": pack_assessments(judgments.cpu()),
        "selected": r.encode(selected.cpu()),
        "outcomes": outcomes,
    }


def unpack(common, space, design):
    start, targets, graph = r.board(common, space, design.worlds)
    past = r.decode(common["past"], torch.Size((design.explore, design.worlds, 6)))
    r.verify_movement(past, start, targets, graph)
    return past[-1, :, 1], targets, graph


def inspect(row, layout, design=r.DESIGN):
    """Score actual intake before considering any alternate choice of module."""
    if set(row["outcomes"]) != set(READOUTS):
        raise ValueError("Missing forced readout or capacity control")
    start, targets, graph = layout
    worlds = design.worlds
    trace = {}
    for name, raw in row["outcomes"].items():
        data = r.decode(raw, torch.Size((2, design.steps, worlds, 6)))
        for need, history in enumerate(data):
            r.verify_movement(history, start, targets, graph, need)
        trace[name] = data
    feedback = unpack_assessments(row["forecasts"], design)
    if feedback[0].any():
        raise ValueError("No link was available for the first command")
    selected = r.decode(row["selected"], torch.Size((worlds,)))
    winners = {
        "selected": feedback.sum(0).argmax(-1),
        "early16": feedback[:16].sum(0).argmax(-1),
        "early64": feedback[:64].sum(0).argmax(-1),
        "hits": (feedback > 0).sum(0).argmax(-1),
    }
    if not selected.equal(winners["selected"]):
        raise ValueError("Selected memory disagrees with historical forecasts")
    for i, name in enumerate(NAMES):
        mask = selected == i
        if not trace[name][:, :, mask].equal(trace["selected"][:, :, mask]):
            raise ValueError("Selected readout and forced branch disagree")

    def outcomes(data):
        return 0.5 * (data[0, :, :, 4] + data[1, :, :, 5]).double()

    report = {name: outcomes(data).mean(-1) for name, data in trace.items()}
    controls = torch.stack([outcomes(trace[k]) for k in NAMES], -1)
    for key, choice in winners.items():
        indices = choice.expand(design.steps, worlds)
        by_choice = controls.gather(-1, indices[..., None]).squeeze(-1)
        report[key] = by_choice.mean(-1)
        for i, name in enumerate(NAMES):
            report[f"{key}.use.{name}"] = (choice == i).double().mean().view(1)
    for i, name in enumerate(NAMES):
        values = feedback[:, :, i]
        for tag, mask in (
            ("hits", values > 0),
            ("misses", values < 0),
            ("coverage", values != 0),
        ):
            report[f"{name}.{tag}"] = mask.double().mean().view(1)
    return report


def average(rows):
    return {k: torch.stack([r[k] for r in rows]).mean(0) for k in rows[0]}


def contrasts(results):
    """Hold out the coupling between a body's experience and its own scores."""
    groups = {}
    bodies = tuple(habitat.SPACES)
    for kind in bodies:
        series = [results[kind + "." + appearance] for appearance in TEXTURES]
        # The expected rate of an independent assignment preserves the
        # winning frequencies within each body, pooled over materials.
        pooled = average(series)
        for appearance, row in zip(TEXTURES, series, strict=True):
            independent = sum(pooled["selected.use." + k] * row[k] for k in NAMES)
            # Exploratory control after inspecting the pooled comparison.
            # Preserve the mix of readouts even within a texture condition.
            within = sum(row["selected.use." + k] * row[k] for k in NAMES)
            groups[kind + "." + appearance] = {
                **row,
                "independent": independent,
                "within": within,
            }
    groups["all"] = average(list(groups.values()))
    for body in bodies:
        groups[body] = average(
            [groups[body + "." + appearance] for appearance in TEXTURES]
        )
    for appearance in TEXTURES:
        groups[appearance] = average([groups[b + "." + appearance] for b in bodies])
    merged = {}
    for name, row in groups.items():
        for size, prefix in ((32, ""), (96, "large_")):
            row[f"best{size}"] = torch.stack([row[prefix + k] for k in NAMES]).amax(0)
        for key in (
            *READOUTS[1:],
            "best32",
            "best96",
            "hits",
            "early16",
            "early64",
            "independent",
            "within",
        ):
            row["selected-" + key] = row["selected"] - row[key]
        merged.update({name + "." + k: v for k, v in row.items()})
    return merged

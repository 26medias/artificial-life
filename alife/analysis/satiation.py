"""Separate a past need in the last few frames from one in circulating signals."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis import returning
from alife.analysis.factorial import transplant
from alife.learning.risk import Stimuli

DELAYS = (0, 1, 3, 7, 11)
WAIT = 16
COMMON = (13, 18)
EARLY = ((5, 28), (24, 2))


def scene(cfg):
    return returning.arena(cfg, wait=WAIT)


def schedule(course, layout, seed, index):
    """Paired halves for past hunger and low tissue, each with both materials."""
    data, draws = returning.scheduled(
        course.cfg, course.law, layout, seed, index, injured=True, novel=False
    )
    examples = layout.worlds
    fields = {k: torch.cat([v] * 4) for k, v in data.fields.items()}
    fields["plan.good"][examples : 2 * examples] = True
    fields["plan.good"][3 * examples :] = True
    return Stimuli(fields), torch.cat([draws] * 4, 1)


def prepare(course, brain, data, delay):
    if delay not in DELAYS or course.cfg.period != WAIT or data.layout.worlds % 4:
        raise ValueError("Expected matched histories and a defined restoration delay")
    state = course.begin(brain, data)
    layout = data.layout
    wait = layout.zeros(dtype=torch.long)
    onset = WAIT - delay - 4
    pulse = (
        layout.zeros(2)
        .new_tensor(EARLY)
        .repeat_interleave(layout.worlds // 2, 0)
        .unsqueeze(1)
    )
    checks = []
    for tick in range(WAIT):
        if tick == 1:
            state = returning.with_stores(state, (24, 28))
        if tick == onset:
            state = replace(state, body={**state.body, "reserves": pulse})
        if tick == onset + 4:
            state = returning.with_stores(state, (COMMON[0] + delay, COMMON[1] - delay))
        state, _, event = course.step(brain, state, forced=wait)
        checks.append(
            state.alive & event["food"].eq(course.law.food if tick == 0 else 0)
        )
    if delay == 0:
        state = returning.with_stores(state, COMMON)
    if (
        not torch.stack(checks).all()
        or not torch.eq(state.body["reserves"], pulse.new_tensor(COMMON)).all()
    ):
        raise ValueError("Nonidentical current reserves, missing contact or death")
    verify_pairs(state, delay, unfelt=brain.mode == "unfelt")
    return state


def verify_pairs(state, delay, *, unfelt):
    ignore = set() if unfelt else {"pool", "drive"}
    if not unfelt and delay < 3:
        ignore.add("history")
    for group in (state.body, state.fields, state.memory):
        for k, value in group.items():
            if group is state.memory and k in ignore:
                continue
            if not torch.equal(*value.chunk(2)):
                raise ValueError(f"Paired histories still differ in {k}")
    if state.memory["panoramas"].any():
        raise ValueError("Expected no trace in the optical window")


def exchange(state, arm):
    choices = {"pool": "-++", "frames": "+-+", "both": "--+"}
    groups = {
        "concentrations": ("pool",),
        "frames": ("history",),
        "rest": tuple(k for k in state.memory if k not in ("pool", "history")),
    }
    return replace(state, memory=transplant(state.memory, groups, choices[arm]))


def follow(course, brain, state, draws):
    actions, receipts, reserves = [], [], []
    for i, draw in enumerate(draws):
        state, decision, events = course.step(brain, state, draw=draw)
        if i == 0:
            probability = decision.signals["logits"].softmax(-1)
        actions.append(decision.actions["motor"])
        receipts.append(events["food"])
        reserves.append(events["after"])
    if not state.alive.all():
        raise ValueError("A restored body must survive this single-disc return")
    return {
        "action": torch.stack(actions, 1),
        "food": torch.stack(receipts, 1),
        "stores": torch.stack(reserves, 1),
        "probability": probability,
    }


def same_probabilities(a, b):
    # Moving a row within a batch can change the last bits of a float32 reduction.
    return a.shape == b.shape and torch.allclose(
        a, b, atol=2 * torch.finfo(torch.float32).eps, rtol=0
    )


def verify_exchange(original, switched):
    for key, item in original.items():
        compare = same_probabilities if key == "probability" else torch.equal
        if not compare(item.roll(len(item) // 2, 0), switched[key]):
            raise ValueError(f"Counterpart trajectory not recovered for {key}")

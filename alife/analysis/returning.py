"""Branch a visual history on earlier material, injury and current reserves."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from alife.core import RandomStream
from alife.habitats import risk
from alife.learning.risk import Stimuli

NEEDS = {"hungry": (8, 28), "frail": (24, 6)}
RECALL = ("intact", "no_recall", "no_motor_recall", "no_gland_recall", "no_need")


def arena(scene, *, wait=8):
    if type(wait) is not int or wait < 8:
        raise ValueError("Leave room for a second eight-step approach")
    return replace(scene, steps=wait + 8, surfaces=1, period=wait, offset=0.08)


def scheduled(scene, law, layout, seed, index, *, injured, novel):
    """One forced meeting, then a visually matched, direct approach."""
    if scene.surfaces != 1 or scene.period < 8 or scene.steps != scene.period + 8:
        raise ValueError("Use the two-encounter arena")
    rng = RandomStream(seed, layout.device, "return", str(index))
    data = risk.plan(scene, law, layout, rng)
    first, second = risk.e.palette(scene, layout, rng.fork("test"))[:, :2].unbind(1)
    tactile = torch.stack((first if novel else second, second), 1)
    noise = data["plan.material"] - data["plan.touch"]
    data["plan.touch"] = tactile
    data["plan.material"] = tactile + noise
    start = data["plan.offset"]
    data["plan.offset"] = torch.cat(
        (0.25 * F.normalize(start[:, :1], dim=-1), start[:, 1:]), 1
    )
    data["plan.good"] = torch.stack(
        (
            layout.full(not injured, dtype=torch.bool).squeeze(1),
            layout.full(not (injured or novel), dtype=torch.bool).squeeze(1),
        ),
        1,
    )
    data["plan.reserves"] = torch.stack(
        (layout.full(law.stores.capacity), layout.full(law.stores.strength)), -1
    )
    draws = rng.fork("choices").uniform(8, *layout.shape, dtype=layout.dtype)
    return Stimuli(data), draws


def with_stores(state, amounts):
    current = state.body["reserves"]
    new = current.new_tensor(amounts).expand_as(current)
    return replace(state, body={**state.body, "reserves": new})


def condition(course, brain, layout, seed, index, *, injured=True, novel=False):
    if course.cfg.period != 8:
        raise ValueError("This preparation uses an eight-step wait")
    law = course.law
    data, draws = scheduled(
        course.cfg, law, layout, seed, index, injured=injured, novel=novel
    )
    state = course.begin(brain, data)
    rest = layout.zeros(dtype=torch.long)
    state, _, event = course.step(brain, state, forced=rest)
    if not (
        (event["food"] == law.food).all()
        and (event["damage"] == law.damage * int(injured)).all()
        and state.alive.all()
    ):
        raise ValueError("Expected one survivable contact on the first movement")
    state = with_stores(state, (law.stores.capacity, law.stores.strength))
    state, trace = course.segment(brain, state, 7, forced=rest.expand(7, *layout.shape))
    if (
        trace["food"].any()
        or not state.alive.all()
        or state.memory["panoramas"].any()
        or not state.memory["occupied"].sum(-1).eq(1).all()
    ):
        raise ValueError("Expected seven empty frames and one retained contact")
    return state, draws


def return_trial(course, brain, state, draws, need, intervention="intact"):
    if need not in NEEDS or state.tick != 8:
        raise ValueError("Start at the return with one of the defined reserve settings")
    branch = with_stores(state, NEEDS[need])
    end, record = course.segment(
        brain, branch, 8, draws=draws, intervention=intervention, diagnostics=True
    )
    return branch, end, record


def interaction(contact):
    """Extra sensitivity to need after injury compared with a harmless meal."""

    def difference(key):
        return contact[key + ".hungry"] - contact[key + ".frail"]

    return difference("injury") - difference("harmless")

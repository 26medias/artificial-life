"""Account for every lost step in a current using only a body's action history."""

from __future__ import annotations

import torch

from alife.analysis.survival import hindsight

NEEDS = ("neither", "frail", "hungry", "both")
MENUS = ("harmful_only", "safe_available")
TRIED = ("untried_present", "all_tried")
ACTIONS = ("wait", "safe", "harmful")
SCORES = ("steps", "survived", "lost", "avoidable", "lost_on_death")


def state_id(rule, stores, active):
    """Row-major index of positive integer stores, with -1 for a dead body."""
    e, h = stores.long().unbind(-1)
    if (
        not torch.equal(stores, stores.floor())
        or (
            active & ((e < 1) | (e > rule.capacity) | (h < 1) | (h > rule.strength))
        ).any()
    ):
        raise ValueError("Expected integer amounts in the living body's range")
    return ((e - 1) * rule.strength + h - 1).masked_fill(~active, -1)


def transitions(meal, device):
    """Build a table over metabolism and the effects of a single sample."""
    rule = meal.stores
    e, h = torch.meshgrid(
        torch.arange(1, rule.capacity + 1, device=device),
        torch.arange(1, rule.strength + 1, device=device),
        indexing="ij",
    )
    current = torch.stack((e, h), -1).float().reshape(-1, 1, 2).expand(-1, 3, -1)
    choices = torch.arange(3, device=device).expand(*current.shape[:-1])
    active = torch.ones_like(choices, dtype=torch.bool)
    effects = torch.eye(2, device=device).expand(*choices.shape, 2, 2)
    after, live, _ = meal.settle(current, active, effects, choices)
    return state_id(rule, after, live)


def sampled_before(born, lanes, commands):
    """For each port, did this body sample the same physical surface earlier?"""
    if (
        born.shape != lanes.shape
        or born.shape[:-1] != commands.shape
        or not born.numel()
        or lanes.dtype != torch.long
        or born.dtype != torch.long
        or commands.dtype != torch.long
    ):
        raise ValueError("Supply aligned birth times, lane permutations and commands")
    n = born.shape[-1]
    ports = torch.arange(n, device=born.device)
    if (
        (lanes.sort(-1).values != ports).any()
        or born.min() < 0
        or commands.min() < 0
        or commands.max() > n
    ):
        raise ValueError("Invalid source history or opening")
    latest = torch.full_like(born[0], -1)
    seen = []
    for start, order, choice in zip(born, lanes, commands, strict=True):
        previous = latest.gather(-1, order)
        seen.append(previous == start)
        put = torch.where(ports == choice[..., None] - 1, start, previous)
        latest.scatter_(-1, order, put)
    return torch.stack(seen)


def ledger(life, lanes, actions, meal, *, recorded=None):
    """Rebuild physical events and verify the full-information loss identity.

    Rows aggregate by current need, available meal types, prior contact
    with every available surface, actual action type, then measurement.
    Surfaces can change order and are specific to each body.
    """
    flow = life.flow
    if actions.shape != flow.born.shape[:-1]:
        raise ValueError("One intake choice for every step and body required")
    tried = sampled_before(flow.born, lanes, actions).all(-1)
    active = flow.layout.founders()
    path = [state_id(meal.stores, life.reserves, active)]
    states, lives, kinds = [life.reserves], [active], []
    for i, command in enumerate(actions):
        stores, live, feedback = meal.settle(
            states[-1], lives[-1], flow.consequences[i], command
        )
        path.append(state_id(meal.stores, stores, live))
        states.append(stores)
        lives.append(live)
        kinds.append((feedback[..., 0] + 2 * feedback[..., 1]).long())
    live = torch.stack(lives)
    states = torch.stack(states)
    if (actions[~live[:-1]] != 0).any():
        raise ValueError("Dead bodies must be inactive")
    if recorded is not None and any(
        not torch.equal(recorded[k], expected)
        for k, expected in (
            ("choice", actions),
            ("before", states[:-1]),
            ("after", states[1:]),
            ("active", live[:-1]),
            ("alive", live[1:]),
        )
    ):
        raise ValueError("Recovered path differs from the controller rollout")

    kinds = torch.stack(kinds)
    options = flow.consequences.bool().any(-2)
    allowed = torch.cat((torch.ones_like(options[..., :1]), options), -1)
    rule = meal.stores
    future = hindsight(
        transitions(meal, actions.device), allowed, torch.stack(path), kinds
    )
    e, h = states[:-1].unbind(-1)
    hungry = e <= rule.maintenance
    frail = h + rule.repair <= meal.damage
    needs = hungry.long() * 2 + frail.long()
    # Classification assumes every meal supplies enough energy, and
    # waiting always permits a living body to retain positive integrity.
    if meal.food < rule.maintenance:
        raise ValueError("A sample must cover the basal cost")
    possible = options[..., 0] | ~hungry | ~frail
    if not torch.equal(live[:-1] & possible, future.possible > 0):
        raise ValueError("Disagreement about which deaths could be averted")
    address = ((needs * 2 + options[..., 0].long()) * 2 + tried.long()) * 3 + kinds
    rows = torch.stack(
        (
            live[:-1],
            live[1:],
            future.lost,
            future.avoidable,
            future.lost * future.avoidable,
        ),
        -1,
    ).long()
    dims = (len(NEEDS), len(MENUS), len(TRIED), len(ACTIONS), len(SCORES))
    table = rows.new_zeros(dims)
    table.view(-1, len(SCORES)).index_add_(
        0, address.flatten(), rows.view(-1, len(SCORES))
    )
    return {
        "ceiling": int(future.possible[0].sum()),
        "lifetime": int(live[1:].sum()),
        "end": int(live[-1].sum()),
        "table": table.tolist(),
    }

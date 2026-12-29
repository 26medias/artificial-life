"""Two opposed personal histories, then a free choice between simultaneous visitors."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis.measurements import decode, encode
from alife.analysis.returning import NEEDS
from alife.core import Layout
from alife.habitats import visitors as v
from alife.habitats.risk import ContactLaw
from alife.spatial import circle

ARMS = (
    "same",
    "switched",
    "novel",
    "close",
    "changed",
    "blocked",
    "exchange",
    "mixed",
    "shared",
    "renamed",
)
NEED = ("frail", "hungry")
MAIN = "straight.frail.same.score"
LAW = ContactLaw()


def observations(image, stores, last_touch=None, feedback=None):
    shape = image.shape[:2]
    return {
        "spectrum": image,
        "last_touch": image.new_zeros(*shape, 6) if last_touch is None else last_touch,
        "feedback": image.new_zeros(*shape, 2) if feedback is None else feedback,
        "internal": LAW.stores.sense(stores),
    }


def prepare(brain, case, feeder, *, shared=False, mixed=False, rename=False):
    """Hold still for the two encounters. Preserve contact and endocrine state."""
    if feeder not in (0, 1):
        raise ValueError("Specify which of two visitors supplied food alone")
    layout = Layout(case.count, 1, case.palette.device)
    links, _ = v.coatings(case, "shared" if shared else "same")
    memory = brain.initial(layout, {})
    center = layout.zeros(2, dtype=torch.float64)
    blank = layout.zeros(64, 6)
    rest = layout.zeros(dtype=torch.long)
    full = blank.new_tensor([LAW.stores.capacity, LAW.stores.strength]).expand(
        *layout.shape, 2
    )
    stores = full
    for encounter in range(2):
        guests = v.guests(case, links, encounter=encounter, rename=rename)
        start = observations(guests.observe(center), stores)
        memory = brain.step(start, memory, forced=rest).memory
        hit = guests.contact(center, torch.zeros_like(center))
        if not torch.equal(hit, guests.active):
            raise ValueError("Expected a single forced contact")
        harmed = hit[:, 1 - feeder]
        touch = hit.float().unsqueeze(1) @ links
        feedback = torch.stack((~harmed | mixed, harmed), -1).unsqueeze(1).float()
        # Every prior encounter is survivable. Restore immediately, prior
        # to the next reading, without erasing the next tactile pulse.
        _, alive = LAW.stores.settle(
            stores,
            layout.full(True, dtype=torch.bool),
            feedback[..., 0] * LAW.food,
            feedback[..., 1] * LAW.damage,
        )
        if not alive.all():
            raise ValueError("Conditioning must leave every subject alive")
        stores = full.clone()
        for t in range(7):
            obs = (
                observations(blank, stores, touch, feedback)
                if t == 0
                else observations(blank, stores)
            )
            memory = brain.step(obs, memory, forced=rest).memory
            stores[..., 0] -= LAW.stores.maintenance
    if (
        memory["panoramas"].any()
        or not memory["occupied"].sum(-1).eq(1 if shared else 2).all()
    ):
        raise ValueError("Incomplete memory or residual optical history")
    return memory


def exchange(memory):
    """Transpose the outcomes in the two occupied rows, keeping their keys."""
    if not (
        memory["occupied"][..., :2].all() and not memory["occupied"][..., 2:].any()
    ):
        raise ValueError("Exchange requires two distinct records")
    effects = memory["effects"].clone()
    effects[..., :2, :] = effects[..., :2, :].flip(-2)
    return {**memory, "effects": effects}


def motors(device):
    return torch.cat((torch.zeros(1, 2), circle(8))).double().to(device) * v.THRUST


def return_path(brain, case, memory, arm, need, path, *, only=None):
    if arm not in ARMS or need not in NEED or path not in v.PATHS:
        raise ValueError("Unknown visitor test")
    if only not in (None, 0, 1):
        raise ValueError("Return both visitors or choose one by column")
    if arm == "exchange":
        memory = exchange(memory)
    appearance = (
        arm if arm in ("switched", "novel", "close", "changed", "shared") else "same"
    )
    _, material = v.coatings(case, appearance)
    body = case.axis.new_zeros(case.count, 1, 2)
    places = v.DISTANCE * v.pair_axes(case)
    stores = case.palette.new_tensor(NEEDS[need]).expand(case.count, 1, 2).clone()
    responding = torch.ones(case.count, dtype=torch.bool, device=body.device)
    move = motors(body.device)
    rows = []
    for draw in case.draws:
        visitors = v.guests(
            case,
            material,
            position=places,
            subject=body,
            path=path,
            rename=arm == "renamed",
        )
        if only is not None:
            active = torch.zeros_like(visitors.active)
            active[:, only] = True
            visitors = replace(visitors, active=active)
        obs = observations(visitors.observe(body), stores)
        out = brain.step(
            obs,
            memory,
            draw=draw,
            intervention="no_recall" if arm == "blocked" else "intact",
        )
        memory = out.memory
        command = out.actions["motor"]
        velocity = move[command]
        hit = visitors.contact(body, velocity)
        # Commands one through nine. Add ten for a first contact with
        # visitor A, twenty for B, or thirty for both. Zero pads the tail.
        who = hit[:, 0].long() + 2 * hit[:, 1].long()
        rows.append((command[:, 0] + 1 + 10 * who) * responding)
        responding = responding & (who == 0)
        body = body + velocity
        places = visitors.move()
        stores[..., 0] -= LAW.stores.maintenance
        stores[..., 1] = (stores[..., 1] + LAW.stores.repair).clamp_max(
            LAW.stores.strength
        )
    return torch.stack(rows)


@torch.inference_mode()
def measure(brain, case):
    runs = []
    for feeder in (0, 1):
        memory = prepare(brain, case, feeder)
        variants = {
            "mixed": prepare(brain, case, feeder, mixed=True),
            "shared": prepare(brain, case, feeder, shared=True),
            "renamed": prepare(brain, case, feeder, rename=True),
        }
        if any(not torch.equal(x, variants["renamed"][k]) for k, x in memory.items()):
            raise ValueError("An identifier altered prior experience")
        arms = []
        for path in v.PATHS:
            for need in NEED:
                for arm in ARMS:
                    arms.append(
                        return_path(
                            brain, case, variants.get(arm, memory), arm, need, path
                        )
                    )
        runs.append(
            torch.stack(arms).view(
                len(v.PATHS), len(NEED), len(ARMS), v.STEPS, case.count
            )
        )
    return encode(torch.stack(runs, dim=3).cpu())


def recover(encoded, case):
    """Independent double precision first-hit check from position and action.

    Compute the projection along the relative track and the half length
    inside the contact disc. The simulator uses a rationalized quadratic.
    The eight movements cannot reach an alternative periodic image.
    """
    shape = torch.Size((len(v.PATHS), len(NEED), len(ARMS), 2, v.STEPS, case.count))
    code = decode(encoded, shape)
    if not torch.equal(
        code[:, :, ARMS.index("same")], code[:, :, ARMS.index("renamed")]
    ):
        raise ValueError("Changing host identities changed a response")
    return contacts_at_first_hit(code, case, v.PATHS)


def contacts_at_first_hit(code, case, paths, *, only=None):
    """Reconstruct full and single-visitor trajectories in physical coordinates."""
    if (
        code.shape[0] != len(paths)
        or code.shape[-2:] != (v.STEPS, case.count)
        or any(path not in v.PATHS for path in paths)
        or only not in (None, 0, 1)
    ):
        raise ValueError("Expected paths, movements and returning visitors")
    if (code > 39).any() or ((code > 0) & (code.remainder(10) == 0)).any():
        raise ValueError("Invalid motor or outcome code")
    commands = code.remainder(10)
    contacts = code // 10
    ongoing = contacts.cumsum(-2) == contacts
    if not torch.equal(ongoing, commands > 0):
        raise ValueError("Responses must stop on the first contact")
    motor = motors("cpu")
    for k, path in enumerate(paths):
        axis = torch.stack((case.axis[:, 0], -case.axis[:, 0]), dim=1)
        position = axis * v.DISTANCE
        subject = torch.zeros_like(position[:, :1])
        for step in range(v.STEPS):
            action = commands[k, ..., step, :].sub(1).clamp_min(0)
            cmd = motor[action].unsqueeze(-2)
            delta = position - subject
            aim = (
                axis
                if path == "straight"
                else delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            )
            motion = -v.SPEED * aim
            relative = motion - cmd
            length = relative.norm(dim=-1).clamp_min(1e-12)
            projection = -(delta * relative).sum(-1) / length
            height = (
                delta[..., 0] * relative[..., 1] - delta[..., 1] * relative[..., 0]
            ) / length
            inside = (v.RADIUS + v.DISC) ** 2 - height.square()
            t = (projection - inside.clamp_min(0).sqrt()) / length
            possible = (inside >= 0) & (projection >= 0) & (t <= 1)
            time = t.masked_fill(~possible, torch.inf)
            if only is not None:
                time[..., 1 - only] = torch.inf
            a, b = time.unbind(-1)
            first = (a.isfinite() & (a <= b)).long() + 2 * (
                b.isfinite() & (b <= a)
            ).long()
            expected = first * ongoing[k, ..., step, :]
            if not torch.equal(expected, contacts[k, ..., step, :]):
                raise ValueError(
                    f"Contact disagrees with the physical path at step {step + 1}"
                )
            position = position + motion
            subject = subject + cmd
    return contacts.sum(-2)


def outcomes(who):
    if (
        who.ndim != 2
        or len(who) != 2
        or not who.shape[1]
        or (who < 0).any()
        or (who > 3).any()
    ):
        raise ValueError("Require two assignments of each situation")
    first, second = who
    feeder = torch.tensor([1, 2])[:, None]
    meal = who == feeder
    injury = who == 3 - feeder
    score = meal.double() - injury.double()
    return {
        "score": score.mean(0),
        "meal": meal.double().mean(0),
        "injury": injury.double().mean(0),
        "tie": (who == 3).double().mean(0),
        "miss": (who == 0).double().mean(0),
        "switch": (
            ((first == 1) & (second == 2)) | ((first == 2) & (second == 1))
        ).double(),
        "both_meal": meal.all(0).double(),
        "both_injury": injury.all(0).double(),
        "changed": (first != second).double(),
    }


def describe(encoded, case):
    who = recover(encoded, case)
    out = {}
    for i, path in enumerate(v.PATHS):
        for j, need in enumerate(NEED):
            tests = {arm: outcomes(who[i, j, k]) for k, arm in enumerate(ARMS)}
            for arm, result in tests.items():
                prefix = f"{path}.{need}."
                for k, values in result.items():
                    out[f"{prefix}{arm}.{k}"] = [float(values.mean())]
                if arm != "same":
                    difference = tests["same"]["score"] - result["score"]
                    out[f"{prefix}same-{arm}.score"] = [float(difference.mean())]
    return out

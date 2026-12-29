"""Develop one body per living genotype and compare matched first encounters."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.analysis import returning as probe
from alife.analysis.measurements import decode, encode
from alife.core import RandomStream
from alife.habitats import encounters as e
from alife.learning.risk import Course, Stimuli
from alife.neural.disposition import TRAITS, Disposition
from alife.spatial import circle

LINKS = (*TRAITS, "zero")
PAST = ("new", "meal", "injury")
NEEDS = ("frail", "hungry")
STEPS = 8
REPEATS = 4


@dataclass(frozen=True)
class Encounters:
    """CPU draws shared across appearance assignments, histories and genotypes."""

    shape: torch.Size  # worlds, slots, repetitions, materials
    fields: dict
    draws: torch.Tensor

    @property
    def count(self):
        return self.shape.numel()

    def batch(self, start, end, device):
        return (
            Stimuli({k: v[start:end].to(device) for k, v in self.fields.items()}),
            self.draws[:, start:end].to(device),
        )


def schedule(history, scene, law, seed, repeats=REPEATS):
    if (
        not scene.aim
        or scene.surfaces != 1
        or scene.period != STEPS
        or scene.steps != 2 * STEPS
        or scene.inertia
        or scene.fatigue
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("Use two direct approaches and an instantaneous motor")
    worlds, slots = history.tree.shape[1:]
    shape = torch.Size((worlds, slots, repeats, scene.materials))
    base = shape[:-1]
    rng = RandomStream(seed, "cpu", "newborn")

    def shared(x):
        return x.unsqueeze(3).expand(*shape, *x.shape[3:]).flatten(0, 3).contiguous()

    # The first surface reaches a stationary body in one step. The second
    # follows a fresh trajectory independent of its material and earlier effect.
    angles = 2 * math.pi * rng.fork("angles").uniform(*base, 2)
    bearing = e.direction(angles)
    side = torch.stack((-bearing[..., 1, 1], bearing[..., 1, 0]), -1)
    delta = scene.offset * (2 * rng.fork("offset").uniform(*base, 1) - 1)
    first = 0.25 * bearing[..., 0, :]
    last = scene.launch * bearing[..., 1, :] + delta * side
    speed = scene.slow + (scene.fast - scene.slow) * rng.fork("speed").uniform(
        *base, 2, 1
    )
    tactile = (
        history.spectra[:, None, None, :, None]
        .expand(*shape, 2, scene.channels)
        .flatten(0, 3)
        .contiguous()
    )
    noise = shared(rng.fork("noise").normal(*base, 2, scene.channels))
    label = history.labels[:, None, None, :, None].expand(*shape, 2).flatten(0, 3)
    fields = {
        "plan.origin": torch.full((shape.numel(), 1, 2), scene.side / 2),
        "plan.offset": shared(torch.stack((first, last), -2)),
        "plan.velocity": shared(-speed * bearing),
        "plan.touch": tactile,
        "plan.material": tactile + scene.optical_noise * noise,
        "plan.good": label.contiguous(),
        "plan.reserves": torch.tensor(
            [law.stores.capacity, law.stores.strength], dtype=torch.float32
        )
        .expand(shape.numel(), 1, 2)
        .clone(),
    }
    draws = (
        shared(rng.fork("motor").uniform(*base, STEPS, 1)).transpose(0, 1).contiguous()
    )
    return Encounters(shape, fields, draws)


def prepare(course, brain, stimuli, past):
    """Start the approach with an empty body or after one controlled personal contact."""
    if past not in PAST:
        raise ValueError("Unknown contact history")
    if past == "new":
        birth = course.begin(brain, stimuli)
        fields = e.release(course.cfg, birth.fields, birth.body["position"], 1)
        # Only the habitat clock advances. No previous decisions or observations.
        return replace(birth, tick=STEPS, fields=fields)
    labels = stimuli.fields["plan.good"].clone()
    labels[:, 0] = past == "meal"
    data = Stimuli({**stimuli.fields, "plan.good": labels})
    state = course.begin(brain, data)
    rest = data.layout.zeros(dtype=torch.long)
    state, _, event = course.step(brain, state, forced=rest)
    law = course.law
    if (
        not (event["food"] == law.food).all()
        or not (event["damage"] == law.damage * int(past == "injury")).all()
        or not state.alive.all()
    ):
        raise ValueError("Expected exactly one nonfatal meal")
    state = probe.with_stores(state, (law.stores.capacity, law.stores.strength))
    state, trace = course.segment(
        brain, state, STEPS - 1, forced=rest.expand(STEPS - 1, *rest.shape)
    )
    if (
        trace["food"].any()
        or state.memory["panoramas"].any()
        or not state.memory["occupied"].sum(-1).eq(1).all()
        or not state.alive.all()
    ):
        raise ValueError("Expected a single memory and no further contact")
    return state


def first_choices(record):
    """Commands 1–9, plus ten on the first contact, then zeros."""
    hit = record["food"].gt(0)
    keep = (hit.long().cumsum(0) - hit.long()) == 0
    command = record["motor"] + 1 + hit.long() * 10
    if not record["active"][keep].all():
        raise ValueError("Died before the last possible choice")
    return (command * keep).squeeze(-1).byte()


@torch.inference_mode()
def sample(model, history, scene, law, seed, *, repeats=REPEATS, batch_size=2048):
    """The fixed batch includes unused slots but no observation of another test body."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Use a positive batch size")
    device = next(model.parameters()).device
    course = Course(scene, law, device)
    cases = schedule(history, scene, law, seed, repeats)
    alive, genes = history.donors()
    genes["zero"] = torch.zeros_like(genes["connections"])
    rows = []
    for start in range(0, cases.count, batch_size):
        end = min(start + batch_size, cases.count)
        data, draws = cases.batch(start, end, device)
        donor = torch.arange(start, end) // (repeats * scene.materials)
        branches = []
        for key in LINKS:
            links = genes[key].flatten(0, 1)[donor].unsqueeze(1).to(device)
            brain = Disposition(model, fixed=links)
            tests = []
            for past in PAST:
                state = prepare(course, brain, data, past)
                choices = []
                for need in NEEDS:
                    _, _, record = probe.return_trial(course, brain, state, draws, need)
                    choices.append(first_choices(record))
                tests.append(torch.stack(choices))
            branches.append(torch.stack(tests))
        rows.append(torch.stack(branches).cpu())
    values = torch.cat(rows, -1).unflatten(-1, cases.shape)
    values.masked_fill_(~alive[:, :, None, None], 0)
    return encode(values)


def decisions(data, history, scene, law, seed, *, repeats=REPEATS):
    """Recover contacts independently from the eight commands and initial geometry."""
    cases = schedule(history, scene, law, seed, repeats)
    shape = torch.Size((len(LINKS), len(PAST), len(NEEDS), STEPS, *cases.shape))
    code = decode(data, shape)
    hit = code > 10
    alive, _ = history.donors()
    valid = alive[..., None, None] & ((hit.long().cumsum(3) - hit.long()) == 0)
    if (code > 19).any() or (code == 10).any() or not torch.equal(code.gt(0), valid):
        raise ValueError("Invalid command, empty donor or activity after first contact")
    # The arena is centered. Neither body can reach a periodic seam in eight
    # moves. Recompute closest distances with the recorded float32 starts.
    command = (code - 1).clamp_min(0).remainder(10)
    motor = torch.cat((torch.zeros(1, 2), circle(8)), 0) * scene.thrust
    origin = cases.fields["plan.origin"][:, 0].unflatten(0, cases.shape)
    target = origin + cases.fields["plan.offset"][:, 1].unflatten(0, cases.shape)
    drift = cases.fields["plan.velocity"][:, 1].unflatten(0, cases.shape)
    radius = torch.tensor(scene.radius) + scene.disc
    position = origin
    for t in range(STEPS):
        velocity = motor[command[:, :, :, t]]
        delta = target - position
        speed = drift - velocity
        time = (
            -(delta * speed).sum(-1) / speed.square().sum(-1).clamp_min(1e-12)
        ).clamp(0, 1)
        minimum = (delta + time.unsqueeze(-1) * speed).square().sum(-1)
        observed = hit[:, :, :, t]
        if not torch.equal(observed, valid[:, :, :, t] & (minimum <= radius.square())):
            raise ValueError("Recorded contact differs from the movements")
        position = position + velocity
        target = target + drift
    return hit.any(3)


def measures(hit, history):
    """Reduce repetitions, then individuals, then worlds. Keep extinction visible."""
    alive, _ = history.donors()
    if (
        hit.ndim != 7
        or hit.dtype != torch.bool
        or hit.shape[:5] != (len(LINKS), len(PAST), len(NEEDS), *alive.shape)
        or not hit.shape[-2]
        or hit.shape[-1] != history.labels.shape[-1]
        or (hit & ~alive[..., None, None]).any()
    ):
        raise ValueError("Use first contacts from every donor and no empty slot")
    count = alive.sum(1)
    survivors = count > 0
    safe = history.labels[:, None, :]
    frac = hit.double().mean(-2)

    def worlds(mask):
        per_donor = (frac * mask).sum(-1) / mask.sum(-1)
        return per_donor.sum(-1) / count.clamp_min(1)

    yes, no = worlds(safe), worlds(~safe)
    raw = {"safe": yes, "harmful": no, "gap": yes - no, "contact": (yes + no) / 2}
    # For the return test, combine the histories in which the earlier
    # contact agreed with the ancestral outcome and those in which it did not.
    agree = yes[:, 1] - no[:, 2]
    conflict = yes[:, 2] - no[:, 1]
    rows = {}
    for i, links in enumerate(LINKS):
        for j, past in enumerate(PAST):
            for k, need in enumerate(NEEDS):
                for key, x in raw.items():
                    rows[f"{links}.{past}.{need}.{key}"] = x[i, j, k]
        for k, need in enumerate(NEEDS):
            rows[f"{links}.agrees.{need}.gap"] = agree[i, k]
            rows[f"{links}.conflicts.{need}.gap"] = conflict[i, k]
            rows[f"{links}.meal-injury.{need}.contact"] = (
                raw["contact"][i, 1, k] - raw["contact"][i, 2, k]
            )
            rows[f"{links}.meal-injury.{need}.safe"] = yes[i, 1, k] - yes[i, 2, k]
            rows[f"{links}.meal-injury.{need}.harmful"] = no[i, 1, k] - no[i, 2, k]
        rows[f"{links}.new.frail-hungry.gap"] = (
            raw["gap"][i, 0, 0] - raw["gap"][i, 0, 1]
        )
    for k in list(rows):
        if k.startswith("connections."):
            for key in LINKS[1:]:
                suffix = k.removeprefix("connections.")
                rows[f"connections-{key}." + suffix] = (
                    rows[k] - rows[key + "." + suffix]
                )
    out = {
        "occupied": [float(survivors.double().mean())],
        "donors": [float(count.sum())],
    }
    for k, x in rows.items():
        out[k] = [float(x.mean())]
        out["conditional." + k] = (
            [float(x[survivors].mean())] if survivors.any() else None
        )
    return out

"""Paired histories of two feeders followed by a first personal encounter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch

from alife.analysis.measurements import decode, encode, encode_floats, floats
from alife.habitats import witness as h
from alife.habitats.witness import FEEDERS, OBSERVER
from alife.learning.branches import matched_draws, stack_worlds
from alife.learning.segments import signature
from alife.neural.aperture import Aperture


@dataclass(frozen=True)
class Design:
    batches: int = 8
    worlds: int = 256

    def __post_init__(self):
        if not all(type(n) is int and n > 0 for n in (self.batches, self.worlds)):
            raise ValueError("Expected positive batches and pairs")


DESIGN = Design()
SCENES = {
    **dict.fromkeys(h.OPTICS, h.DEFAULT),
    "delay": replace(h.DEFAULT, delay=15),
    "offset": replace(h.DEFAULT, lateral=0.18),
    "coarse": replace(h.DEFAULT, rays=32),
    "fine": replace(h.DEFAULT, rays=128),
}
EDITS = ("erase", "exchange")
ARMS = (*SCENES, *EDITS)
LENGTH = max(cfg.steps for cfg in SCENES.values())
MOTOR = (("populations", OBSERVER, "controller"), 0)


def assignment(initial):
    """Fix which material returns, then vary the effect that material has."""
    f = initial.fields
    harmful = f["index"] != torch.arange(2, device=initial.device)
    return stack_worlds(
        [
            replace(initial, fields={**f, "harm": injury})
            for injury in (harmful, ~harmful)
        ]
    )


def apparatus(brain, treatment, device, *, scenes=SCENES, stride=1):
    cfg = scenes[treatment]
    # Resolution changes the number of private records, never the weights.
    radius = round(brain.radius * cfg.rays / brain.rays)
    actor = Aperture(cfg.rays, brain.field.spec, radius=radius)
    actor.load_state_dict(brain.state_dict())
    mode = treatment if treatment in h.OPTICS else "visible"
    return h.build(actor.eval(), cfg, mode=mode, stride=stride).to(device)


def intervene(state, edit):
    """Replace only the associative matrix, immediately before the offer."""
    pop = state.groups[OBSERVER]
    matrix = pop.memory["links"]
    if edit == "erase":
        matrix = torch.zeros_like(matrix)
    elif edit == "exchange":
        matrix = matrix.roll(state.worlds // 2, 0)
    else:
        raise ValueError("Choose an intervention on private associations")
    new = replace(pop, memory={**pop.memory, "links": matrix})
    return replace(state, groups={**state.groups, OBSERVER: new})


@torch.inference_mode()
def before_offer(engine, worlds, seed, *, length=LENGTH):
    """Hold errors and motor draws fixed even across differences in retention time."""
    state = assignment(engine.start(worlds, seed=seed))
    eye = engine.groups[OBSERVER].sensor
    draws = matched_draws(
        length, state.device, seed, signature(engine, state), worlds=worlds, copies=2
    )
    checks = []
    for t in range(eye.cfg.offer):
        step = engine(state, stream=draws.at(t))
        receiver = step.records[FEEDERS]
        subject = step.records[OBSERVER]
        checks.extend(
            (
                (receiver.events["absorption"] == (t == 1)).all(),
                ~subject.events["absorption"].any(),
                ~step.state.groups[OBSERVER].body["balance"].any(),
            )
        )
        if t not in (2, 3) or eye.mode == "constant":
            left, right = subject.observations["spectrum"].chunk(2)
            checks.append((left == right).all())
        state = step.state
    integrity = state.groups[FEEDERS].body["integrity"]
    checks.append((integrity == 1 - 0.8 * state.fields["harm"].float()).all())
    if not torch.stack(checks).all():
        raise ValueError("Transmission, contact timing or optical isolation failed")
    return state, draws


@torch.inference_mode()
def offer(engine, state, draws):
    step = engine(state, stream=draws.at(draws.steps - 1))
    subject = step.records[OBSERVER]
    net = subject.events["net"]
    opening = subject.actions["open"]
    p = subject.signals["probability"]
    left, right = subject.observations["spectrum"].chunk(2)
    if not torch.stack(
        (
            (left == right).all(),
            (opening == subject.events["absorption"]).all(),
            (net == step.state.groups[OBSERVER].body["balance"]).all(),
        )
    ).all():
        raise ValueError("Unmatched final image or missed personal contact")
    return torch.stack((p, opening, net), -1).view(2, state.worlds // 2, 3)


@torch.inference_mode()
def sample(brain, design, seed, device="cpu", *, scenes=SCENES, strides=None):
    """Keep every probability, shared random draw, command and physical return."""
    shared = []
    if not scenes or next(iter(scenes)) != "visible" or set(scenes).intersection(EDITS):
        raise ValueError(
            "Begin with unmodified optics and reserve the two memory edits"
        )
    length = max(cfg.steps for cfg in scenes.values())
    records = {key: [] for key in (*scenes, *EDITS)}
    for name in scenes:
        engine = apparatus(
            brain, name, device, scenes=scenes, stride=(strides or {}).get(name, 1)
        )
        for i in range(design.batches):
            state, draws = before_offer(
                engine, design.worlds, (seed << 32) + i + 1, length=length
            )
            u = draws.series[MOTOR][-1, : design.worlds, 0]
            if name == "visible":
                shared.append(u)
                for edit in EDITS:
                    records[edit].append(offer(engine, intervene(state, edit), draws))
            elif not torch.equal(shared[i], u):
                raise ValueError("Motor random numbers changed between conditions")
            records[name].append(offer(engine, state, draws))
    result = {"draw": encode_floats(torch.cat(shared).cpu())}
    for key, values in records.items():
        p, choice, net = torch.cat(values, 1).cpu().unbind(-1)
        result[key] = {
            "p": encode_floats(p),
            "open": encode(choice),
            "net": encode(net + 1),
        }
    return result


def inspect(data, design=DESIGN, *, scenes=SCENES):
    arms = (*scenes, *EDITS)
    if set(data) != {"draw", *arms}:
        raise ValueError("Missing or extra treatment")
    n = design.batches * design.worlds
    u = floats(data["draw"], torch.Size([n]))
    if ((u < 0) | (u >= 1)).any():
        raise ValueError("Invalid shared motor draw")
    result = {}
    reference = None
    shape = torch.Size([2, n])
    for name in arms:
        item = data[name]
        p = floats(item["p"], shape)
        chosen = decode(item["open"], shape)
        net = decode(item["net"], shape) - 1
        if ((p < 0) | (p > 1)).any() or not torch.equal(chosen, (p > u).long()):
            raise ValueError("Probability or sampled action changed")
        if not torch.equal(net, chosen * torch.tensor([[1], [-1]])):
            raise ValueError("The personal consequences changed")
        if name == "visible":
            reference = p
        if name in ("erase", "constant") and not torch.equal(p[0], p[1]):
            raise ValueError("A difference survived removal of the signal")
        if name in ("reverse", "exchange") and not torch.allclose(
            p, reference.flip(0), atol=2 * torch.finfo(torch.float32).eps, rtol=0
        ):
            raise ValueError("Inverted optics or memories failed to invert the policy")
        safe, harmful = p
        gap = safe - harmful
        measures = {
            "safe": safe,
            "harmful": harmful,
            "gap": gap,
            "distance": gap.abs(),
            "expected": gap / 2,
            "gain": chosen[0].double(),
            "damage": chosen[1].double(),
            "net": net.double().mean(0),
        }
        for key, value in measures.items():
            result[name + "." + key] = value.mean().view(1)
    for key in arms[1:]:
        result[f"visible-{key}.gap"] = result["visible.gap"] - result[key + ".gap"]
    return result


def protocol(design, *, scenes=SCENES):
    return {
        "design": asdict(design),
        "scenes": {k: asdict(v) for k, v in scenes.items()},
        "edits": list(EDITS),
    }

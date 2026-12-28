"""Counterfactual change in one private motor update after resource transfer."""

from __future__ import annotations

import torch


def debit_effect(controller, pop, record, transfer, reserves):
    """Compare the actual update with a temporary credit for the endowment.

    Only measure parents on the first decision after paying for a child.
    Preserve all sensory drives, the shared logits and regulatory states.
    Return per-world sums. Nothing is written to the living population.
    """
    paid = pop.body["paid"] & pop.alive
    memory = pop.memory
    base = record.signals["probability"]
    reading = (record.observations["internal"] * controller.scale).sum(-1)
    above = reading - memory["measurement"] - memory["baseline"]
    # Transfer is in units of each reserve. The controller sees fractions
    # before it applies its own scale, which can differ between receptors.
    paid_units = torch.full_like(controller.scale, transfer)
    restored = reading + (reserves.sense(paid_units) * controller.scale).sum()
    alt = restored - memory["measurement"] - memory["baseline"]
    gain = (
        pop.genes[controller.gain_gene]
        if controller.learn
        else torch.zeros_like(reading)
    )
    new_bias, _, _ = controller.motor.adapt(
        memory, restored, base.shape[-1], gain=gain, late=controller.late
    )
    # Apply the alternative offset only in the observer. The resulting
    # distribution is proportional to exp(original logits + offset change).
    difference = new_bias - record.signals["motor_bias"]
    weight = base.double() * difference.double().exp()
    proposal = weight / weight.sum(-1, keepdim=True).clamp_min(1e-30)
    # Make the no-intervention identity exact even with float32 policy sums.
    same = difference.eq(0).all(-1, keepdim=True)
    delta = torch.where(same, 0.0, base.double() - proposal)
    last = memory["commands"][..., :1].clamp_min(0)
    repeat = delta.gather(-1, last).squeeze(-1)
    return torch.stack(
        (
            paid.sum(1),
            ((above < 0) & paid).sum(1),
            ((alt < 0) & paid).sum(1),
            (repeat * paid).sum(1),
            (delta.abs().sum(-1) * paid).sum(1) * 0.5,
        ),
        -1,
    )

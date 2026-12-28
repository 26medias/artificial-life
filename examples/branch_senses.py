"""Run both sensory arrays, then test the same life with and without a learned link."""

from dataclasses import replace

import torch

from alife.core import Layout
from alife.experiments import nocturnal, rewiring, twilight
from alife.habitats.vapor import Exposure
from alife.learning.encounters import batch
from alife.learning.vapor import TrailCourse


@torch.inference_mode()
def compare(seed=169171, worlds=128, *, device="cpu"):
    # Only the motor and regulator are transferred. The sensory projection,
    # action history, recurrent state and contact records start empty.
    original = nocturnal.read(twilight.ROOT, 167011, device=device)
    actor = twilight.controller(original, twilight.conditions()["ordinary"])
    task = nocturnal.TASK
    switch = task.steps // 2
    eyes = Exposure("both", switch)

    layout = Layout(worlds, 1, torch.device("cpu"))
    scenes, draws = batch(task, layout, seed, 0)
    course = TrailCourse(task, device, exposure=eyes)
    order = rewiring.wiring(layout, 9, seed, 0, 0)
    course.eye.wire(order[:, None].to(device))

    start = course.begin(actor, scenes.to(device))
    draws = draws.to(device)
    day, checkpoint = course.segment(actor, start, switch, draws)
    weights = checkpoint.memory["association"]
    erased = replace(
        checkpoint,
        memory={**checkpoint.memory, "association": torch.zeros_like(weights)},
    )

    same, _ = course.segment(actor, checkpoint, task.steps, draws)
    cut, _ = course.segment(actor, erased, task.steps, draws)
    return day, same, cut


if __name__ == "__main__":
    torch.set_num_threads(2)
    day, same, cut = compare()
    for label, run in (
        ("Day", day),
        ("Dark with link", same),
        ("Dark without link", cut),
    ):
        gains, injuries = run.contacts.sum(0).mean((0, 1))
        movements = run.effort.sum(0).mean()
        score = run.rewards.sum(0).mean()
        print(
            f"{label:18} gain {gains:.3f}  injury {injuries:.3f}  moves {movements:.2f}  net {score:+.3f}"
        )
    print(
        "Changed at least one action",
        int((same.actions != cut.actions).any(0).sum()),
        "of",
        same.actions.shape[1],
    )

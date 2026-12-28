"""Watch two individuals use the same stores. Runs on CPU from the project root."""

from pathlib import Path

import torch

from alife.experiments.observation import MODEL, ROOT, SEEDS, resident, restore_observer
from alife.habitats.shared_patch import RESIDENT, VISITOR, Patch, arena, ports


@torch.inference_mode()
def first_meal(sim, *, worlds=128, seed=144017):
    cfg = sim.habitat.cfg
    state = sim.start(worlds, seed=seed)
    for _ in range(cfg.opening):
        step = sim(state)
        assert not step.records[VISITOR].events["intake"].any()
        state = step.state

    # All stores are full before this choice. Only the observer running
    # the analysis can look up which materials help the second body.
    assert state.fields["stock"].eq(1).all()
    assert state.groups[VISITOR].body["feedback"].eq(0).all()
    step = sim(state)
    assert not step.records[RESIDENT].events["intake"].any()
    record = step.records[VISITOR]
    useful = state.fields["rich"].gather(-1, ports(state.fields, cfg.opening, VISITOR))
    probabilities = record.signals["logits"].softmax(-1)
    return float((useful * probabilities).sum(-1).mean())


def demo():
    actor, _ = resident(ROOT, MODEL, "cpu")
    path = Path("results/observation/policies") / f"field-{SEEDS[0]}.json.gz"
    visitor, _ = restore_observer(path, "field", SEEDS[0])
    return {
        name: first_meal(
            arena(
                actor, visitor, Patch(wait=wait), visibility=visibility, reverse=reverse
            )
        )
        for name, wait, visibility, reverse in (
            ("Shared needs", 0, "full", False),
            ("Earlier supply changes hidden", 0, "blank", False),
            ("Only the first consumer's needs reversed", 0, "full", True),
            ("Wait 16 extra ticks with full stores", 16, "full", False),
        )
    }


if __name__ == "__main__":
    torch.set_num_threads(min(2, torch.get_num_threads()))
    print("Mean probability of a helpful first meal in 128 new worlds")
    for name, value in demo().items():
        print(f"{value:6.2%}  {name}")

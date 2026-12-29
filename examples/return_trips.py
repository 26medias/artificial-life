"""Use the shared Engine to replay one walk with two reports of the prior meal."""

import torch

from alife.experiments import evaluate_return_trips as e
from alife.experiments import return_trips as tr
from alife.experiments.archive import load
from alife.habitats.detour import build


def visit(weights, world, private):
    steering = tr.effective(weights, private)
    engine = build(world, steering, 120).double()
    state = engine.start()
    for t in range(1, 121):
        result = engine(state)
        record = result.records["walker"]
        if record.events["ate"].item():
            return t
        if record.died.item():
            break
        state = result.state
    return 0


def experiment(seed=360101, training="changing", clearing=2):
    record = load(tr.path(tr.ROOT, seed, training))
    weights = torch.tensor(record["weights"], dtype=torch.float64)
    batch = tr.pair(*e.TEST)

    def terrain(i):
        return {k: v[i : i + 1] for k, v in batch.items()}

    first = terrain(clearing - 1)
    second = terrain(clearing - 1 + e.TEST[0])
    private = weights.new_zeros(tr.SLOW)
    steps = []
    for ground in [first] * 4 + [second]:
        t = visit(weights, ground, private)
        steps.append(t)
        prior = private
        private = tr.remember(weights, prior, torch.tensor(t > 0))
    # The fifth trip really happened. Change its feedback before the
    # sixth, keeping the real starting state of trip five fixed.
    opposite = tr.remember(weights, prior, torch.tensor(steps[-1] == 0))
    return steps, [(x, visit(weights, second, x)) for x in (private, opposite)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    steps, pair = experiment()
    print("First five trips", ", ".join(str(t or "miss") for t in steps))
    for word, (state, t) in zip(("Real result", "False result"), pair, strict=True):
        values = ", ".join(f"{v:.2f}" for v in state)
        print(
            word, "→", values, "→", f"ate on step {t}" if t else "missed in 120 steps"
        )

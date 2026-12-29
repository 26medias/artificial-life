"""Exchange motor inputs after the entire guided history and before free choice."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.analysis import sites as a
from alife.analysis.measurements import decode, encode
from alife.neural.odometry import MotionController, bounded, sample_scores
from alife.probes import sites as p
from alife.probes.approaches import ROUTES

ALIGNED = ROUTES[:2]
TRANSFERS = ("flag", "travel", "both")
DONORS = {"forward": ("side",), "reverse": ("side",), "side": ALIGNED}
MAIN = "side-aligned.score"


@dataclass(frozen=True)
class Exchange:
    """Only the two candidate inputs from the donor can cross this boundary."""

    mode: str
    previous: torch.Tensor
    movement: torch.Tensor

    def __post_init__(self):
        if self.mode not in TRANSFERS:
            raise ValueError("Choose a motor feature to exchange")

    def __call__(self, brain, memory, draws, out):
        signals = out.signals
        options = signals["comparisons"].clone()
        calibrated = out.memory["calibration"]
        if (
            self.previous.shape != memory["command"].shape
            or self.movement.shape != calibrated.shape[:-2] + calibrated.shape[-1:]
        ):
            raise ValueError("Need one incoming command and movement per body")
        if self.mode in ("flag", "both"):
            ids = torch.arange(options.shape[-2], device=options.device)
            options[..., 1] = self.previous.unsqueeze(-1) == ids
        if self.mode in ("travel", "both"):
            # Keep the receiving body's calibration of each candidate command.
            options[..., 3] = (calibrated * bounded(self.movement).unsqueeze(-2)).sum(
                -1
            )
        scores, value, state = brain.network(signals["frame"], options, memory)
        # Changing a motor input does not change the recurrent or value update.
        if not value.equal(signals["value"]) or any(
            not x.equal(out.memory[k]) for k, x in state.items()
        ):
            raise ValueError("A readout intervention altered a nonmotor output")
        command, stats = sample_scores(scores, draws.quantiles)
        return replace(
            out,
            actions={"motor": command},
            memory={**out.memory, "command": command},
            signals={**signals, **stats, "scores": scores, "comparisons": options},
        )


def incoming(batch, memory, mode):
    """Exactly the observation of movement the donor sees at release."""
    k = batch.commands[batch.rows, -1]
    if not k.equal(memory["command"][:, 0]):
        raise ValueError("Missing a guided command")
    movement = batch.motors[batch.rows, k].unsqueeze(1)
    obs, _ = batch.frame(batch.length, movement, batch.lower, batch.layout.zeros(2))
    return Exchange(mode, memory["command"], obs["motion"])


def arms():
    for path in ROUTES:
        for change in ("intact", "identity", "hide", "erase"):
            yield f"{path}.{change}"
        for donor in DONORS[path]:
            for mode in TRANSFERS:
                yield f"{path}.{donor}.{mode}"


@torch.inference_mode()
def measure(encoder, policy, trials):
    if set(trials) != set(ROUTES):
        raise ValueError("All three approaches must be available for transfer")
    brain = MotionController(encoder, policy, 4, 2)
    erased = MotionController(encoder, policy, 4, 2, condition="erase")
    batch = {path: a.Batch(trials[path]) for path in ROUTES}
    states = {k: b.prepare(brain) for k, b in batch.items()}
    output = {}
    for path, b in batch.items():
        state = states[path]
        if not state["recorded"].all():
            raise ValueError("Expected two available intake records")
        original = b.free(brain, state)
        identity = b.free(brain, state, on_release=incoming(b, state, "both"))
        if not identity.equal(original):
            raise ValueError("A self-transfer changed an action")
        output[path + ".intact"] = encode(original)
        output[path + ".identity"] = encode(identity)
        output[path + ".hide"] = encode(b.free(brain, state, hide=True))
        output[path + ".erase"] = encode(b.free(erased, state))
        for donor in DONORS[path]:
            for mode in TRANSFERS:
                transfer = incoming(batch[donor], states[donor], mode)
                choices = b.free(brain, state, on_release=transfer)
                output[f"{path}.{donor}.{mode}"] = encode(choices)
    return output


def summarize(trials, records, *, independent=False):
    if set(records) != set(arms()):
        raise ValueError("Missing release intervention")
    size = len(trials["forward"])
    shape = torch.Size((4, size, p.MOVES))
    towards_old = torch.tensor([t.guide[-1] for t in trials["forward"]])
    towards_new = torch.tensor([t.guide[-1] for t in trials["reverse"]])
    lower_at_old = torch.tensor([[True], [False], [False], [True]])
    expected = torch.where(lower_at_old, towards_old, towards_new)
    other = torch.where(lower_at_old, towards_new, towards_old)
    metrics = {}
    for key in arms():
        path = key.split(".")[0]
        batch = trials[path]
        if key.endswith(".identity") and records[key] != records[path + ".intact"]:
            raise ValueError("Failed self exchange")
        choices = decode(records[key], shape)
        if key.endswith(".hide") and not choices[0::2].equal(choices[1::2]):
            raise ValueError("An unavailable need affected an action")
        first = a.arrivals(batch, choices)
        if independent:
            portable = torch.tensor(
                [
                    [t.arrival(row) for t, row in zip(batch, group, strict=True)]
                    for group in choices.tolist()
                ]
            )
            if not portable.equal(first):
                raise ValueError("Different first site in portable replay")
        out = a.outcomes(first)
        out["first_site"] = float((first == 0).double().mean())
        out["second_site"] = float((first == 1).double().mean())
        moved = choices[:, :, 0]
        last = torch.tensor([t.guide[-1] for t in batch])
        out["continue"] = float((moved == last).double().mean())
        out["initial_correct"] = float((moved == expected).double().mean())
        out["initial_wrong"] = float((moved == other).double().mean())
        out["initial_score"] = out["initial_correct"] - out["initial_wrong"]
        metrics[key] = out

    def average(a, b):
        return {k: (metrics[a][k] + metrics[b][k]) / 2 for k in metrics[a]}

    def difference(a, b):
        return {k: metrics[a][k] - metrics[b][k] for k in metrics[a]}

    for change in ("intact", "hide", "erase"):
        metrics["aligned." + change] = average("forward." + change, "reverse." + change)
    metrics["side-aligned"] = difference("side.intact", "aligned.intact")
    for mode in TRANSFERS:
        metrics["aligned." + mode] = average(
            "forward.side." + mode, "reverse.side." + mode
        )
        metrics["side." + mode] = average(
            "side.forward." + mode, "side.reverse." + mode
        )
        for recipient in ("aligned", "side"):
            metrics[f"{recipient}.{mode}-intact"] = difference(
                recipient + "." + mode, recipient + ".intact"
            )
    return {
        f"{key}.{name}": [value]
        for key, row in metrics.items()
        for name, value in row.items()
    }

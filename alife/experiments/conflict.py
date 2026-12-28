"""Matched histories that distinguish motion from material as evidence."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import RandomStream
from alife.experiments.approach import History, Probe, Return
from alife.habitats.encounters import direction
from alife.spatial import normalize

SEED = 833057
SPEEDS = {"slow": 0.085, "fast": 0.125}
# A and B only occur at one speed. C and D distinguish the two rules.
MATERIAL = (
    ("A", "fast"),
    ("B", "slow"),
    ("C", "fast"),
    ("C", "slow"),
    ("D", "fast"),
    ("D", "slow"),
)
MOTION = (*MATERIAL[:3], MATERIAL[4], MATERIAL[3], MATERIAL[5])
POSITIVE = (True, False, True, True, False, False)
SIGNS = ("positive", "negative")
READOUTS = ("contact", "radial", "transverse", "rest")


@dataclass(frozen=True)
class TestCue:
    material: str
    speed: str

    @property
    def familiar(self):
        return (self.material, self.speed) in MATERIAL


TESTS = tuple(TestCue(m, v) for m in "AB" for v in SPEEDS)


class Conflict(Probe):
    """First half learn from material-consistent evidence, second from motion.

    The two histories have the same marginal cues and sign sequence. They
    differ only in the placement of two events involving materials C and D.
    Neither history has encountered A-slow or B-fast before the decision test.
    """

    def __init__(self, worlds, device, *, seed=SEED, receptor=None):
        super().__init__(worlds, device, seed=seed, receptor=receptor)
        rng = RandomStream(seed, "cpu", "conflict")

        def paired(x):
            return torch.cat([x, x], 0).to(device)

        self.bank = paired(
            normalize(rng.fork("bank").normal(worlds, 4, self.cfg.channels))
        )
        self.directions = paired(
            direction(2 * torch.pi * rng.fork("angles").uniform(worlds, len(POSITIVE)))
        )
        self.noises = paired(
            self.cfg.optical_noise
            * rng.fork("noise").normal(worlds, len(POSITIVE), self.cfg.channels)
        )
        self.speeds = {
            k: torch.full_like(self.bank[:worlds, :1, :1], v) for k, v in SPEEDS.items()
        }

    def event(self, index, polarity):
        if polarity not in SIGNS or not 0 <= index < len(POSITIVE):
            raise ValueError("Invalid experimental branch")
        (a, s), (b, t) = MATERIAL[index], MOTION[index]
        n = self.worlds
        i, j = "ABCD".index(a), "ABCD".index(b)
        cue = torch.cat([self.bank[:n, i : i + 1], self.bank[n:, j : j + 1]])
        speed = torch.cat([self.speeds[s], self.speeds[t]])
        good = POSITIVE[index] == (polarity == "positive")
        return cue, speed, torch.full_like(self.data.fields["plan.good"], good)

    def release_event(self, history, index, polarity):
        cue, speed, good = self.event(index, polarity)
        bearing = self.directions[:, index : index + 1]
        # Keep contact on tick six in both histories, even at different speeds.
        shift = (
            self.cfg.radius + self.cfg.disc + (self.conditioning - 0.5) * speed
        ) * bearing
        material = cue + self.noises[:, index : index + 1]
        f = {
            **history.fields,
            "surfaces.position": self.cfg.box.move(history.body["position"], shift)[0],
            "surfaces.velocity": -bearing * speed,
            "surfaces.active": torch.ones_like(history.fields["surfaces.active"]),
            "surfaces.material": material,
            "contact_spectrum": cue,
            "positive": good,
        }
        return History(history.tick, f, history.body, history.memory)

    @torch.no_grad()
    def learn(self, model, polarity, *, delay=8, intervention="intact", capture=None):
        length = self.conditioning * len(POSITIVE)
        if delay < 1 or length + delay + self.horizon > self.cfg.steps:
            raise ValueError("Invalid empty interval")
        history = History(
            0, *self.course.initial(self.data), model.initial(self.data.layout, {})
        )
        rest = self.data.layout.zeros(dtype=torch.long)
        trace = []
        for t in range(length + delay):
            if t < length and t % self.conditioning == 0:
                history = self.release_event(history, t // self.conditioning, polarity)
            obs = self.course.eye.observe(history.fields, history.body)
            move = model.step(
                obs, history.memory, {}, forced=rest, intervention=intervention
            )
            if capture is not None:
                capture(t, history.fields, history.body, obs, move)
            f, b, _ = self.course.advance(history.fields, history.body, move.actions, t)
            history = History(t + 1, f, b, move.memory)
            trace.append(b["feedback"])
        feedback = torch.stack(trace)
        if not torch.equal(feedback[:, : self.worlds], feedback[:, self.worlds :]):
            raise RuntimeError("Mismatched sequence of outcomes")
        if not feedback.sum((0, 2)).eq(3).all():
            raise RuntimeError("Incorrect number of contacts")
        return history

    def returning(self, history, stimulus):
        if stimulus not in TESTS:
            raise ValueError("Choose a balanced A/B probe")
        f = super().returning(history, Return(speed=SPEEDS[stimulus.speed]))
        index = "AB".index(stimulus.material)
        cue = self.bank[:, index : index + 1]
        # Only the first action and time to first contact are measured. The
        # test itself has the same random outcome assignment in both branches.
        return {
            **f,
            "surfaces.material": cue + self.noise,
            "contact_spectrum": cue,
            "positive": self.novel_effect,
        }


@torch.no_grad()
def factorial(probe, model, *, intervention="intact"):
    records = {}
    for polarity in SIGNS:
        past = probe.learn(model, polarity, intervention=intervention)
        for cue in TESTS:
            test = probe.run(model, past, cue, intervention=intervention)
            records[polarity, cue] = {k: test[k] for k in READOUTS}
    return records


def diagnostic(data):
    """One signed contrast per matched world, averaged before uncertainty.

    For crossed cues take the difference between histories, oriented toward
    the material prediction. For previously experienced cues compare motion
    after benefit and injury, pooled across both valid histories.
    """
    result = {}
    if set(data) != {(s, c) for s in SIGNS for c in TESTS}:
        raise ValueError("All crossed histories and cues are required")
    for metric in next(iter(data.values())):
        conflict = []
        anchor = []
        for (polarity, cue), row in data.items():
            sign = 1 if (polarity == "positive") == (cue.material == "A") else -1
            sample = row[metric]
            if cue.familiar:
                anchor.append(sign * sample.mean(0))
            else:
                conflict.append(sign * (sample[0] - sample[1]))
        result[metric] = {
            "conflict": torch.stack(conflict).mean(0),
            "familiar": 2 * torch.stack(anchor).mean(0),
        }
    return result

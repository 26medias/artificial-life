"""Branch a moving subject's first contact and test its later motor response."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Layout, RandomStream
from alife.habitats.encounters import Passage, direction, plan
from alife.learning.encounters import Course, Stimuli
from alife.spatial import normalize

PROBE_SEED = 522823
DELAYS = (0, 8, 32, 96)


@dataclass(frozen=True)
class Return:
    speed: float = 0.120
    distance: float = 0.75
    novel: bool = False


@dataclass(frozen=True)
class History:
    tick: int
    fields: dict
    body: dict
    memory: dict


class Probe:
    """First half of the batch benefits. The matched second half is injured.

    Force rest during a single physical interception and the blank delay. On
    return all trials have the same body, bearing and test geometry. The sign
    of a material cannot affect motion before contact except through memory.
    """

    horizon = 14
    conditioning = 6

    def __init__(
        self,
        worlds,
        device,
        *,
        seed=PROBE_SEED,
        rays=32,
        receptor=None,
        conditioning_speed=0.1,
    ):
        if not 0 < conditioning_speed <= 0.2:
            raise ValueError("Unsupported conditioning speed")
        cfg = Passage(
            steps=128,
            period=128,
            side=8,
            surfaces=1,
            slow=conditioning_speed,
            fast=conditioning_speed,
            launch=0.2 + 5.5 * conditioning_speed,
            measure_speed=receptor.measure_speed if receptor else False,
            speed_zero=receptor.speed_zero if receptor else 0.0,
            speed_scale=receptor.speed_scale if receptor else 0.1,
            offset=0.0,
            rays=rays,
        )
        self.cfg = cfg
        self.course = Course(cfg, device)
        self.worlds = worlds
        rng = RandomStream(seed, "cpu", "approach")
        layout = Layout(worlds, 1, torch.device("cpu"))
        scene = plan(cfg, layout, rng.fork("start"))

        def duplicate(x, axis=0):
            return torch.cat((x, x), axis).to(device)

        scene = {k: duplicate(v) for k, v in scene.items()}
        scene["plan.good"] = torch.arange(2 * worlds, device=device)[:, None] < worlds
        self.data = Stimuli(scene)
        self.familiar = scene["plan.touch"]
        self.novel = duplicate(
            normalize(rng.fork("material").normal(worlds, 1, cfg.channels))
        )
        self.novel_effect = duplicate(rng.fork("consequences").uniform(worlds, 1) < 0.5)
        self.noise = cfg.optical_noise * duplicate(
            rng.fork("noise").normal(worlds, 1, cfg.channels)
        )
        self.bearing = duplicate(
            direction(2 * torch.pi * rng.fork("bearing").uniform(worlds, 1))
        )
        self.draws = duplicate(
            rng.fork("choices").uniform(self.horizon, worlds, 1), axis=1
        )

    @torch.no_grad()
    def histories(
        self, model, delays=DELAYS, *, intervention="intact", capture=None, exposed=True
    ):
        if (
            not delays
            or min(delays) < 0
            or self.conditioning + max(delays) + self.horizon > self.cfg.steps
        ):
            raise ValueError("Delay exceeds available history")
        fields, body = self.course.initial(self.data)
        if not exposed:
            # Age a naive subject on an empty scene with the same forced rest.
            fields["surfaces.active"] = torch.zeros_like(fields["surfaces.active"])
        memory = model.initial(self.data.layout, {})
        rest = self.data.layout.zeros(dtype=torch.long)
        snapshots = {}
        for t in range(self.conditioning + max(delays)):
            obs = self.course.eye.observe(fields, body)
            decision = model.step(
                obs, memory, {}, forced=rest, intervention=intervention
            )
            if capture is not None:
                capture(t, fields, body, obs, decision)
            fields, body, _ = self.course.advance(fields, body, decision.actions, t)
            memory = decision.memory
            k = t + 1 - self.conditioning
            if (
                exposed
                and k == 0
                and (
                    not body["feedback"][: self.worlds, ..., 0].eq(1).all()
                    or not body["feedback"][self.worlds :, ..., 1].eq(1).all()
                )
            ):
                raise RuntimeError("Expected the first contact at exactly tick six")
            if k in delays:
                snapshots[k] = History(t + 1, fields, body, memory)
        return snapshots

    def returning(self, history, stimulus):
        if not self.cfg.radius + self.cfg.disc < stimulus.distance < self.cfg.reach:
            raise ValueError("A test must start in view and outside contact")
        if abs(stimulus.speed) > 0.2:
            raise ValueError("Unsupported return velocity")
        spectrum = self.novel if stimulus.novel else self.familiar
        pos = history.body["position"] + self.bearing * stimulus.distance
        return {
            **history.fields,
            "surfaces.active": torch.ones_like(history.fields["surfaces.active"]),
            "surfaces.position": self.cfg.box.move(pos, torch.zeros_like(pos))[0],
            "surfaces.velocity": -self.bearing * stimulus.speed,
            "surfaces.material": spectrum + self.noise,
            "contact_spectrum": spectrum,
            "positive": self.novel_effect
            if stimulus.novel
            else self.data.fields["plan.good"],
        }

    def initial_response(self, decision):
        # Compute expected motion before sampling and before the next outcome.
        p = decision.signals["logits"].softmax(-1)
        dirs = self.course.body.directions[1:]
        approach = self.bearing @ dirs.T
        transverse = (
            self.bearing[..., 0:1] * dirs[:, 1] - self.bearing[..., 1:2] * dirs[:, 0]
        ).abs()
        out = {
            "radial": (p[..., 1:] * approach).sum(-1),
            "transverse": (p[..., 1:] * transverse).sum(-1),
            "away": (p[..., 1:] * (approach < -0.5)).sum(-1),
            "toward": (p[..., 1:] * (approach > 0.5)).sum(-1),
            "rest": p[..., 0],
        }
        if "levels" in decision.signals:
            for i in range(decision.signals["levels"].shape[-1]):
                out[f"level{i}"] = decision.signals["levels"][..., i]
                out[f"drive{i}"] = decision.signals["secretion"][..., i]
        return out

    @torch.no_grad()
    def run(
        self, model, history, stimulus=Return(), *, intervention="intact", capture=None
    ):
        fields = self.returning(history, stimulus)
        body, memory = history.body, history.memory
        responses = {}
        time = self.data.layout.full(self.horizon + 1)
        for t in range(self.horizon):
            obs = self.course.eye.observe(fields, body)
            decision = model.step(
                obs, memory, {}, draw=self.draws[t], intervention=intervention
            )
            if capture is not None:
                capture(history.tick + t, fields, body, obs, decision)
            if t == 0:
                responses.update(self.initial_response(decision))
            fields, body, events = self.course.advance(
                fields, body, decision.actions, history.tick + t
            )
            hit = events["touch"].sum(-1) > 0
            time = torch.where(hit, t + 1, time)
            memory = decision.memory
        responses["contact"] = (time <= self.horizon).to(time.dtype)
        responses["time"] = time
        return {k: v.view(2, self.worlds) for k, v in responses.items()}


def paired(x):
    diff = x[0] - x[1]
    return torch.stack(
        (x[0].mean(), x[1].mean(), diff.mean(), diff.std() / diff.numel() ** 0.5)
    )


def summarize(values):
    rows = torch.stack([paired(x) for x in values.values()]).cpu().tolist()
    names = ("after_gain", "after_harm", "difference", "paired_se")
    return {
        k: dict(zip(names, row, strict=True))
        for k, row in zip(values, rows, strict=True)
    }


def suite(probe, model, *, delays=DELAYS, diagnostics=True):
    collected = {}
    history = probe.histories(model, delays)
    traces = {}
    for delay in delays:
        for novel in (False, True):
            label = ("novel" if novel else "familiar") + f"_{delay}"
            result = probe.run(model, history[delay], Return(novel=novel))
            collected[label] = summarize(result)
            if delay == 8:
                traces[label] = result
    if 8 in history:
        a, b = traces["familiar_8"], traces["novel_8"]
        collected["specificity"] = summarize({k: a[k] - b[k] for k in a})
        if diagnostics:
            for label, speed in [
                ("receding", -0.12),
                ("static", 0),
                ("slow", 0.06),
                ("fast", 0.18),
            ]:
                collected[label] = summarize(
                    probe.run(model, history[8], Return(speed=speed))
                )
            controls = [
                "reset",
                "no_motion",
                "no_spectrum",
                "misaligned",
                "no_feedback",
                "no_working",
            ]
            if model.spec.modular:
                controls.extend(
                    ["no_recall", "no_plasticity", "no_regulation", "no_binding"]
                )
            for arm in controls:
                past = probe.histories(model, (8,), intervention=arm)[8]
                response = probe.run(model, past, intervention=arm)
                collected[arm] = summarize(response)
    return collected, traces

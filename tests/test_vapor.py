"""Checks across the sensing boundary for a body that can change modality."""

import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.experiments import coincidence, escape
from alife.habitats.encounters import plan
from alife.habitats.trails import Trails
from alife.habitats.vapor import Deposits, Exposure, build
from alife.learning.encounters import Stimuli, batch, objective
from alife.learning.vapor import TrailCourse
from alife.neural.recall import Mobility, RecallNavigator, motor_basis, orient
from alife.spatial import circle


def actor():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        return RecallNavigator(coincidence.create(51))


class VaporTests(unittest.TestCase):
    def setUp(self):
        self.task = replace(escape.TASK, steps=18, period=6)
        self.layout = Layout(9, 1, torch.device("cpu"))
        self.model = actor()
        self.data, self.draws = batch(self.task, self.layout, 12, 0)

    def test_a_removed_source_leaves_a_fading_trace(self):
        course = TrailCourse(self.task, "cpu", exposure=Exposure("odor"))
        fields, body = course.initial(self.data)
        blank = course.observe(fields, body, 0)
        self.assertFalse(blank["odor"].any())
        # A single release is deposited just beyond the body's rim.
        fields["surfaces.active"].fill_(False)
        fields["surfaces.active"][:, 0] = True
        fields["surfaces.position"][:, 0] = body["position"][:, 0] + body[
            "position"
        ].new_tensor([0.09, 0])
        drop = Deposits(self.task, Trails())
        after = {
            **fields,
            "surfaces.active": torch.zeros_like(fields["surfaces.active"]),
        }
        state = drop.update(fields, after)
        samples = []
        self.assertFalse(after["pulse.amount"].any())
        for i in range(9):
            obs = course.observe(state, body, i + 1)
            samples.append(obs["odor"].expm1().sum(-1))
            state = drop.update(state, state)
        self.assertTrue((torch.stack(samples[:-1]) > 0).all())
        self.assertFalse(samples[-1].any())
        self.assertTrue((samples[0] > samples[1]).all())

    def test_field_and_sensors_do_not_expose_the_hidden_effect(self):
        for name in ("light", "odor"):
            course = TrailCourse(self.task, "cpu", exposure=Exposure(name))
            fields, body = course.initial(self.data)
            fields, body, _ = course.advance(
                fields, body, {"motor": self.layout.zeros(dtype=torch.long)}, 0
            )
            first = course.observe(fields, body, 1)
            self.assertEqual(set(first), {name, "feedback", "velocity", "fatigue"})
            second = course.observe(
                {
                    **fields,
                    "positive": ~fields["positive"],
                    "plan.good": ~fields["plan.good"],
                },
                {
                    **body,
                    "last_touch": torch.randn_like(body["last_touch"]),
                    "balance": body["balance"] + 1,
                },
                1,
            )
            for k in first:
                self.assertTrue(torch.equal(first[k], second[k]))

    def test_write_uses_the_previous_view_even_at_switch(self):
        course = TrailCourse(self.task, "cpu", exposure=Exposure("light", 1))
        f, b = course.initial(self.data)
        before = course.observe(f, b, 0)
        initial = self.model.initial(self.layout, {})
        first = self.model.step(before, initial, {})
        prior = first.memory["prior_key"]
        self.assertFalse(first.memory["occupied"].any())
        self.assertTrue(first.memory["measured"].all())
        f, b, _ = course.advance(f, b, first.actions, 0)
        after = course.observe(f, b, 1)
        after["feedback"] = self.layout.zeros(2)
        after["feedback"][:4, ..., 0] = 1
        after["feedback"][4:8, ..., 1] = 1
        second = self.model.step(after, first.memory, {})
        self.assertTrue(torch.equal(second.memory["keys"][:8, :, 0], prior[:8]))
        self.assertEqual(int(second.memory["occupied"].sum()), 8)
        self.assertTrue((second.memory["effects"][:4, :, 0] == 1).all())
        self.assertTrue((second.memory["effects"][4:8, :, 0] == -1).all())
        self.assertFalse(second.memory["frames_light"].any())
        self.assertTrue(second.memory["frames_odor"].any())
        self.assertFalse(first.memory["occupied"].any())
        self.assertFalse(self.model.initial(self.layout, {})["occupied"].any())

    def test_reflection_preserves_within_modality_decisions(self):
        axes = (
            2
            * (
                RandomStream(9, "cpu", "axes").uniform(*self.layout.shape, 12) > 0.5
            ).float()
            - 1
        )
        for when in (
            Exposure(),
            Exposure("odor"),
            Exposure("light", 12),
            Exposure("odor", 12),
        ):
            course = TrailCourse(self.task, "cpu", exposure=when)
            self.model.odor_axes = torch.ones(12)
            a = course.run(self.model, self.data, self.draws, diagnostics=True)
            self.model.odor_axes = axes
            b = course.run(self.model, self.data, self.draws, diagnostics=True)
            self.assertTrue(
                torch.equal(a.actions[: when.switch], b.actions[: when.switch])
            )
            for k, v in a.signals.items():
                self.assertTrue(
                    torch.equal(v[: when.switch], b.signals[k][: when.switch])
                )
            if when.switch is not None:
                self.assertFalse(torch.equal(a.signals["recall"], b.signals["recall"]))

    def test_frozen_encoders_and_live_regulation(self):
        course = TrailCourse(self.task, "cpu", exposure=Exposure("light", 9))
        trace = course.run(self.model, self.data, self.draws)
        loss, _ = objective(trace, anchor=0.2)
        loss.backward()
        self.assertTrue(all(w.grad is None for w in self.model.codec.parameters()))
        for layer in (
            self.model.regulator.network[0],
            self.model.decoder[0],
            self.model.critic[0],
        ):
            self.assertTrue(layer.weight.grad.norm() > 0)
        for intervention, name in (
            ("no_recall", "recall"),
            ("no_regulation", "levels"),
            ("no_direction", "direction"),
        ):
            run = course.run(
                self.model,
                self.data,
                self.draws,
                diagnostics=True,
                intervention=intervention,
            )
            self.assertFalse(run.signals[name].any())

    def test_rotating_a_measurement_rotates_the_motor_basis(self):
        directions = circle(8)
        blank = torch.ones(2, 1, 8, 3)
        v, _ = orient(blank, directions)
        self.assertFalse(v.any())
        self.assertFalse(motor_basis(v, directions)[..., 1:, :].any())
        x = blank.clone()
        x[..., 1, :] *= 2
        y = x.roll(3, -2)
        a = motor_basis(orient(x, directions)[0], directions)
        b = motor_basis(orient(y, directions)[0], directions)
        torch.testing.assert_close(a.roll(3, -1), b, atol=1e-6, rtol=1e-5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Exposure("radar")
        with self.assertRaises(ValueError):
            Exposure(switch=0)
        with self.assertRaises(ValueError):
            Mobility(sites=2)
        with self.assertRaises(ValueError):
            self.model.step({}, self.model.initial(self.layout, {}), {})

    @torch.no_grad()
    def compare(self, device):
        model = self.model.to(device)
        seed = 852
        for condition in (Exposure(), Exposure("light", 9), Exposure("odor", 6)):
            sim = build(self.task, model, exposure=condition, debug=True).to(device)
            state = sim.start(9, seed=seed)
            layout = Layout(9, 1, state.device)
            data = Stimuli(
                plan(
                    self.task,
                    layout,
                    RandomStream(seed, state.device, "initial", "habitat"),
                )
            )
            draws = torch.stack(
                [
                    RandomStream(
                        seed,
                        state.device,
                        "step",
                        str(t),
                        "populations",
                        "subject",
                        "controller",
                    ).uniform(*layout.shape)
                    for t in range(self.task.steps)
                ]
            )
            course = TrailCourse(self.task, device, exposure=condition)
            run = course.run(model, data, draws, diagnostics=True)
            for tick in range(self.task.steps):
                step = sim(state)
                record = step.records["subject"]
                self.assertTrue(torch.equal(record.actions["motor"], run.actions[tick]))
                torch.testing.assert_close(
                    record.signals, {k: v[tick] for k, v in run.signals.items()}
                )
                state = step.state
            torch.testing.assert_close(state.groups["subject"].body, run.body)
            torch.testing.assert_close(state.groups["subject"].memory, run.memory)

    def test_engine_and_accelerated_rollout(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_engine_and_accelerated_rollout(self):
        self.compare("cuda")

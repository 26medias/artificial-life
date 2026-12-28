import unittest
from dataclasses import replace

import torch

from alife.core import Layout
from alife.experiments import looming
from alife.habitats.encounters import Passage
from alife.habitats.retina import SpectralEye, build
from alife.learning.encounters import Course, batch, objective
from alife.neural.navigation import Navigation
from alife.neural.retina import RetinalNavigator


class VisualMovement(unittest.TestCase):
    def setUp(self):
        self.cfg = Passage(rays=32, steps=9)
        self.layout = Layout(8, 1, torch.device("cpu"))
        self.net = RetinalNavigator(Navigation(latent=21), looming.create(987))
        self.course = Course(self.cfg, "cpu", sensor=SpectralEye)
        self.data, self.draws = batch(self.cfg, self.layout, 989, 0)

    def test_body_sees_only_appearance_and_own_measurements(self):
        fields, body = self.course.initial(self.data)
        obs = self.course.eye.observe(fields, body)
        self.assertEqual(
            set(obs), {"spectrum", "last_touch", "feedback", "velocity", "fatigue"}
        )
        fields["positive"] = ~fields["positive"]
        fields["surfaces.velocity"] *= -1
        fields["contact_spectrum"].normal_()
        torch.testing.assert_close(
            obs, self.course.eye.observe(fields, body), rtol=0, atol=0
        )
        with self.assertRaises(ValueError):
            SpectralEye(replace(self.cfg, measure_speed=True))
        with self.assertRaises(ValueError):
            RetinalNavigator(Navigation(), looming.create(987))

    def test_four_frames_belong_to_an_individual_and_reset_with_it(self):
        x = torch.arange(8.0).view(8, 1, 1, 1).expand(8, 1, 32, 6)
        mem = self.net.initial(self.layout, {})
        for t in range(5):
            image, clip, mem["panoramas"] = self.net.frames(x + t, mem, "intact")
            self.assertTrue(torch.equal(clip[:, :, -1], image))
        for t in range(4):
            self.assertTrue(torch.equal(clip[:, :, t], x + 1 + t))
        blank = self.net.frames(x, mem, "no_vision")
        self.assertFalse(any(a.any() for a in blank))
        _, clip, _ = self.net.frames(x, mem, "reset")
        self.assertFalse(clip[:, :, :-1].any())
        _, still, _ = self.net.frames(x, mem, "no_motion")
        self.assertTrue(torch.equal(still, x.unsqueeze(2).expand_as(still)))
        self.net.snapshot = True
        self.assertTrue(torch.equal(still, self.net.frames(x, mem, "intact")[1]))

    def test_frozen_encoder_and_live_private_state(self):
        trace = self.course.run(self.net, self.data, self.draws)
        loss, _ = objective(trace, anchor=0.2)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.net.codec.parameters()))
        self.assertGreater(self.net.decoder[0].weight.grad.abs().sum(), 0)
        self.assertGreater(self.net.regulator.network[0].weight.grad.abs().sum(), 0)
        self.assertTrue(trace.memory["panoramas"].any())
        self.assertTrue(trace.memory["weights"].isfinite().all())

    @torch.no_grad()
    def compare(self, device):
        sim = build(self.cfg, self.net, debug=True).to(device)
        start = sim.start(9, seed=842)
        course = Course(self.cfg, device, sensor=SpectralEye)
        state = start
        for _ in range(4):
            outcome = sim(state)
            p = state.groups["subject"]
            rec = outcome.records["subject"]
            obs = course.eye.observe(state.fields, p.body)
            torch.testing.assert_close(obs, rec.observations)
            decision = self.net.step(
                obs, p.memory, p.genes, forced=rec.actions["motor"]
            )
            fields, body, events = course.advance(
                state.fields, p.body, decision.actions, state.tick
            )
            torch.testing.assert_close(outcome.state.fields, fields)
            torch.testing.assert_close(outcome.state.groups["subject"].body, body)
            torch.testing.assert_close(
                outcome.state.groups["subject"].memory, decision.memory
            )
            torch.testing.assert_close(events, rec.events)
            state = outcome.state

    def test_engine_equivalence(self):
        self.compare("cpu")

    def test_cuda_equivalence(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        self.compare("cuda")

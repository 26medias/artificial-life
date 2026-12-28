"""Private sensory learning in a moving body and the fully instrumented engine."""

import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.experiments import escape, rewiring
from alife.habitats.encounters import plan
from alife.habitats.vapor import Exposure, build
from alife.learning.encounters import Stimuli, batch
from alife.learning.vapor import TrailCourse
from alife.neural.twilight import LearningNavigator
from tests.test_vapor import actor


class TwilightTests(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(9, 1, torch.device("cpu"))
        self.task = replace(escape.TASK, steps=18, period=6)
        self.exposure = Exposure("both", 9)
        self.model = LearningNavigator()
        self.model.load_state_dict(escape.actor(actor()))
        self.order = rewiring.wiring(self.layout, 9, 23, 0, 0)[:, None]
        self.course = TrailCourse(self.task, "cpu", exposure=self.exposure)
        self.data, self.draws = batch(self.task, self.layout, 29, 0)

    def test_two_full_arrays_and_no_observer_channels(self):
        self.assertTrue(Exposure("both").uses_odor)
        self.assertEqual(self.exposure.at(9), "odor")
        fields, body = self.course.initial(self.data)
        fields, body, _ = self.course.advance(
            fields, body, {"motor": self.layout.zeros(dtype=torch.long)}, 0
        )
        obs = self.course.observe(fields, body, 1)
        self.assertEqual(set(obs), {"light", "odor", "feedback", "velocity", "fatigue"})
        self.assertEqual(obs["light"].shape, (9, 1, 64, 6))
        self.assertEqual(obs["odor"].shape, (9, 1, 8, 9))
        self.course.eye.wire(self.order)
        after = self.course.observe(
            {**fields, "positive": ~fields["positive"]},
            {**body, "last_touch": torch.randn_like(body["last_touch"])},
            1,
        )
        self.assertTrue(torch.equal(obs["light"], after["light"]))
        expected = obs["odor"].gather(
            -1, self.order.unsqueeze(-2).expand_as(obs["odor"])
        )
        self.assertTrue(torch.equal(expected, after["odor"]))
        self.assertNotIn("light", self.course.observe(fields, body, 9))
        for bad in (self.order.float(), self.order[:, 0], self.order * 0):
            with self.assertRaises(ValueError):
                self.course.eye.wire(bad)

    def test_connection_has_no_path_to_daylight_choices(self):
        self.course.eye.wire(self.order)
        live = self.course.run(self.model, self.data, self.draws, diagnostics=True)
        self.model.link.rate = 0.0
        blank = self.course.run(self.model, self.data, self.draws, diagnostics=True)
        self.assertFalse(blank.memory["association"].any())
        self.assertTrue(live.memory["association"].any())
        self.assertTrue(torch.equal(live.actions[:9], blank.actions[:9]))
        for k, v in live.signals.items():
            self.assertTrue(torch.equal(v[:9], blank.signals[k][:9]), k)

    def test_dark_query_changes_only_similarity_to_visual_records(self):
        initial = self.model.initial(self.layout, {})
        both = {"light": torch.randn(9, 1, 64, 6), "odor": torch.rand(9, 1, 8, 9)}
        update, light, _, _, _ = self.model.addresses(both, initial)
        memory = {**initial, **update}
        self.assertTrue(memory["association"].any())
        self.assertFalse(initial["association"].any())
        odor = {"odor": both["odor"]}
        private, measured, query, _, _ = self.model.addresses(odor, memory)
        self.assertFalse(measured[..., :6].any())
        self.assertFalse(light[..., 6:].any())
        self.assertTrue(torch.equal(query[..., 6:], measured[..., 6:]))
        self.assertIs(private["association"], memory["association"])
        self.assertFalse((light * measured).any())
        torch.testing.assert_close((query * light).sum(-1), self.layout.full(1.0))
        torch.testing.assert_close((query * measured).sum(-1), self.layout.full(1.0))
        with self.assertRaises(ValueError):
            self.model.summaries({}, initial)
        with self.assertRaises(ValueError):
            self.model.summaries({"light": both["light"][:, :, :12]}, initial)

    @torch.inference_mode()
    def compare(self, device):
        seed = 73
        model = self.model.to(device)
        order = self.order.to(device)
        sim = build(
            self.task, model, exposure=self.exposure, order=order, debug=True
        ).to(device)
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
        course = TrailCourse(self.task, device, exposure=self.exposure)
        course.eye.wire(order)
        run = course.run(model, data, draws, diagnostics=True)
        for t in range(self.task.steps):
            step = sim(state)
            observed = step.records["subject"]
            torch.testing.assert_close(run.actions[t], observed.actions["motor"])
            torch.testing.assert_close(
                {k: v[t] for k, v in run.signals.items()}, observed.signals
            )
            state = step.state
        torch.testing.assert_close(state.groups["subject"].memory, run.memory)
        torch.testing.assert_close(state.groups["subject"].body, run.body)

    def test_engine_with_private_sensory_weights(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_engine_with_private_sensory_weights(self):
        self.compare("cuda")

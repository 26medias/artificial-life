"""History integrity and observer controls for a sensory switch."""

import unittest
from dataclasses import replace

import torch

from alife.experiments import twilight as tw
from tests.test_vapor import actor


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.task = replace(tw.n.TASK, steps=16, period=2)
        self.trial = tw.conditions(self.task)["ordinary"]
        self.source = actor()
        self.model = tw.controller(self.source, self.trial)
        self.layout = tw.Layout(9, 1, torch.device("cpu"))
        self.data, self.draws = tw.batch(self.task, self.layout, 7, 0)
        self.course = tw.TrailCourse(
            self.task, "cpu", exposure=self.trial.test.exposure
        )

    def test_arbitrary_boundaries_and_read_only_branches(self):
        model = self.model
        course = self.course
        initial = course.begin(model, self.data)
        whole = course.run(model, self.data, self.draws)
        earlier, state = course.segment(model, initial, 5, self.draws)
        snapshot = {k: v.clone() for k, v in state.memory.items()}
        timestamps = []

        def inspect(i, obs, memory):
            timestamps.append(i)
            return {"motor": torch.ones_like(obs["feedback"])}

        clear, _ = course.segment(
            model, state, 16, self.draws, intervention="no_recall", observe=inspect
        )
        later, end = course.segment(model, state, 16, self.draws)
        self.assertEqual(timestamps, list(range(5, 16)))
        self.assertEqual(end.tick, 16)
        self.assertEqual(state.tick, 5)
        self.assertEqual(len(clear.actions), 11)
        torch.testing.assert_close(state.memory, snapshot, atol=0, rtol=0)
        combined = earlier.followed_by(later)
        torch.testing.assert_close(vars(combined), vars(whole), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            course.segment(model, state, 16, self.draws[5:])
        for stop in (3, 5, 17):
            with self.assertRaises(ValueError):
                course.segment(model, state, stop)
        with self.assertRaises(ValueError):
            earlier.followed_by(replace(later, signals={}))

    def test_measured_weights_and_shift(self):
        data = []

        def record(i, obs, old):
            data.append(self.model.summaries(obs, old)[1])

        _, saved = self.course.segment(
            self.model,
            self.course.begin(self.model, self.data),
            8,
            self.draws,
            observe=record,
        )
        original = saved.memory["association"]
        indices = [tw.r.wiring(self.layout, 9, 71, 0, k) for k in (0, 1)]
        maps, counts = tw.alternatives(self.model, saved.memory, data, *indices)
        self.assertEqual(set(maps), set(tw.ARMS))
        self.assertEqual(counts.shape, (9, 2))
        self.assertTrue((counts <= 7).all())
        self.assertFalse(maps["zero"].any())
        self.assertIs(maps["clear"], original)
        torch.testing.assert_close(
            original.sort(-2).values, maps["reconnected"].sort(-2).values
        )
        projected = torch.zeros_like(original)
        for i in range(8):
            projected = self.model.link.observe(
                projected, data[(i + 4) % 8]["odor"], data[i]["light"]
            )
        self.assertTrue(torch.equal(projected, maps["shifted"]))
        with self.assertRaisesRegex(ValueError, "private association"):
            tw.alternatives(
                self.model,
                {**saved.memory, "association": original + 1},
                data,
                *indices,
            )

    def test_timing_and_probe_audit(self):
        cases = tw.conditions(self.task)
        raw = {
            k: tw.measure(
                self.source, trial, 7, 9, probe_seed=37 if k == "ordinary" else None
            )
            for k, trial in cases.items()
        }
        result = tw.score(raw, 9, task=self.task)
        summary = tw.summarize([result], repeats=10)
        self.assertEqual(
            summary["contrasts"]["estimates"]["ordinary.minus_zero.net"]["mean"][0], 0
        )
        self.assertEqual(result["transfer.zero"][0], 0.5)
        raw["ordinary"]["transfer"]["zero"][0] = 0.45
        with self.assertRaisesRegex(ValueError, "transfer"):
            tw.score(raw, 9, task=self.task)
        raw["ordinary"]["transfer"]["zero"][0] = 0.5
        raw["fast"]["arms"]["shifted"]["prefix"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "first half"):
            tw.score(raw, 9, task=self.task)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_switch_and_full_sensor_replay(self):
        raw = tw.measure(self.source.cuda(), self.trial, 7, 9, probe_seed=22)
        self.assertEqual(raw["transfer"]["zero"][0], 0.5)
        self.assertEqual(len({x["prefix"] for x in raw["arms"].values()}), 1)

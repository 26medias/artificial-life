"""Identification checks for substituting a physical signature on a fixed path."""

import unittest
from dataclasses import replace

import torch

from alife.experiments import donors as d
from tests.test_vapor import actor


class DonorTests(unittest.TestCase):
    def setUp(self):
        self.task = replace(d.n.TASK, steps=16, period=2)
        self.layout = d.Layout(9, 1, torch.device("cpu"))
        self.source = actor()
        self.seed = 97
        self.colors = d.palette(
            self.task,
            self.layout,
            d.RandomStream(self.seed, "cpu", "encounter", "0", "surfaces"),
        )

    def test_palette_only_changes_material_measurements(self):
        def batch(**kwargs):
            return d.batch(self.task, self.layout, self.seed, 0, **kwargs)

        original, draws = batch()
        unchanged, _ = batch(spectra=self.colors)
        self.assertTrue(
            all(torch.equal(v, unchanged.fields[k]) for k, v in original.fields.items())
        )
        other, paired = batch(spectra=self.colors.roll(1, 0))
        self.assertTrue(torch.equal(draws, paired))
        for k, v in original.fields.items():
            self.assertEqual(
                torch.equal(v, other.fields[k]),
                k not in ("plan.touch", "plan.material"),
            )

        def noise(x):
            return x.fields["plan.material"] - x.fields["plan.touch"]

        torch.testing.assert_close(noise(original), noise(other))
        for bad in (self.colors[:3], self.colors * 2, self.colors.double()):
            with self.assertRaises(ValueError):
                batch(spectra=bad)

    def test_fork_changes_only_the_private_map(self):
        model, test, course, day, state, draws, maps, lessons = d.acquisition(
            self.source, self.seed, 9, task=self.task
        )
        self.assertTrue(torch.equal(day.memory["association"], maps["own"]))
        self.assertFalse(torch.equal(maps["history"], maps["own"]))
        self.assertEqual(lessons["donor"], lessons["signatures"])
        # A map from a donor with the target signatures and corrected inputs
        # must agree with replaying its measured trajectory using target wiring.
        original, _ = d.batch(
            self.task, self.layout, self.seed, 0, spectra=self.colors.roll(-1, 0)
        )
        shifted = replace(
            original, fields={k: v.roll(1, 0) for k, v in original.fields.items()}
        )
        observed = d.replay(model, course, shifted, day.actions.roll(1, 1))
        torch.testing.assert_close(observed.weights, maps["signatures"])
        self.assertEqual(observed.counts(), lessons["donor"])
        with self.assertRaisesRegex(ValueError, "positions"):
            d.check_history(
                observed, replace(observed, positions=observed.positions + 0.1)
            )
        full = course.run(
            model, d.batch(self.task, self.layout, self.seed, 0)[0], draws
        )
        tail, _ = course.segment(model, state, self.task.steps, draws)
        torch.testing.assert_close(day.followed_by(tail).actions, full.actions)
        self.assertEqual(test.prefix, day.actions.size(0))

    def test_budget_control_and_accounting(self):
        data = d.measure(self.source, self.seed, 9, task=self.task)
        row = d.score(data, 9, task=self.task)
        estimates = d.summarize([row], repeats=16)["contrasts"]["estimates"]
        self.assertAlmostEqual(
            estimates["interaction"]["mean"][-1],
            row["night.own"][-1]
            + row["night.donor"][-1]
            - row["night.history"][-1]
            - row["night.signatures"][-1],
        )
        data["teaching"]["rotate"][0][2] = 1 - int(
            data["teaching"]["rotate"][0][2] == 1
        )
        with self.assertRaisesRegex(ValueError, "movement budget"):
            d.score(data, 9, task=self.task)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_rebuild_fixed_motion_and_contact_checks(self):
        x = d.measure(self.source.cuda(), self.seed, 9, task=self.task)
        row = d.score(x, 9, task=self.task)
        self.assertEqual(row["day.history"], row["day.own"])
        self.assertEqual(row["day.signatures"], row["day.donor"])

import unittest
from copy import deepcopy

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import crowd as c
from alife.experiments.evaluate_crowd import BOOT, summarize
from alife.experiments.resemblance import Design, foundation
from alife.neural.navigation import Navigation, Navigator


class CrowdTests(unittest.TestCase):
    def setUp(self):
        self.design = Design(populations=2, members=8)
        self.cfg = c.Study(worlds=16, seed=130, window=4, exposure=1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11)
            self.sim = c.build(self.cfg, Navigator(Navigation()), "fixed", debug=True)
        _, genes, self.ref, _ = foundation(self.design, 3)
        self.marks = genes["visible"]

    def test_balanced_placement_without_altering_other_materials(self):
        state = c.start(self.sim, self.cfg)
        original = state.groups[c.OTHERS].body["material"].clone()
        one = c.place(state, self.ref, self.marks, "one", "intact")
        four = c.place(state, self.ref, self.marks, "four", "intact")
        blank = c.place(state, self.ref, self.marks, "one", "blank")
        foreign = c.place(state, self.ref, self.marks, "four", "foreign")
        torch.testing.assert_close(original, state.groups[c.OTHERS].body["material"])
        torch.testing.assert_close(one[:, 3::2], original[:, 3::2])
        torch.testing.assert_close(one, blank)
        torch.testing.assert_close(one[:, 1], four[:, 1])
        torch.testing.assert_close(foreign[:, 1::2], four[:, 1::2])
        torch.testing.assert_close(foreign[:, ::2], four[:, ::2].roll(-8, 0))
        torch.testing.assert_close(
            one[:, ::2], self.ref.repeat_interleave(8, 0).expand(-1, 4, -1)
        )
        for block in range(2):
            for i in range(8):
                marks = four[8 * block + i, 1::2]
                torch.testing.assert_close(
                    marks, self.marks[block, (i + torch.arange(4) * 2) % 8]
                )
        with self.assertRaises(ValueError):
            c.place(state, self.ref, self.marks[:, :7], "four", "intact")

    def test_identical_lives_repeat_and_validate_worlds(self):
        args = (self.sim, self.cfg, self.ref, self.marks, "one", "intact")
        data = c.collect(*args)
        row = c.check(self.cfg, data)
        c.collect(*args[:-1], "blank")
        self.assertEqual(data, c.collect(*args))
        torch.testing.assert_close(
            sum(row[k] for k in ("before", "same", "after", "none")),
            torch.ones_like(row["take"]),
        )
        for name, value in (
            ("first_paid", 17),
            ("take", 1e3),
            ("net", 0.91),
            ("moves", 1.5),
            ("spent", -1),
        ):
            bad = deepcopy(data)
            bad[name][2] = value
            with self.assertRaises((ValueError, AssertionError)):
                c.check(self.cfg, bad)

    def test_relative_timing_counts_never_received_and_never_paid(self):
        cfg = c.Study(worlds=6, seed=21, window=2, exposure=1)
        data = dict.fromkeys(c.MEASURES, [0.0] * 6)
        data["first_paid"] = [2, 1, 0, 4, 8, 8]
        data["first_gain"] = [8, 1, 2, 0, 0, 8]
        data["payments"] = data["touch"] = [1] * 4 + [0] * 2
        data["take"] = data["loss"] = [c.RESIDENTS.flux] * 4 + [0] * 2
        data["benefit"] = [0] + [c.RESIDENTS.flux * c.RESIDENTS.efficiency] * 4 + [0]
        data["spent"] = [cfg.steps * cfg.basal] * 6
        data["net"] = [
            data["benefit"][i] - data["loss"][i] - data["spent"][i] for i in range(6)
        ]
        row = c.check(cfg, data)
        self.assertEqual(row["before"].tolist(), [1, 0, 1, 0, 0, 0])
        self.assertEqual(row["after"].tolist(), [0, 0, 0, 1, 0, 0])
        self.assertEqual(row["same"].tolist(), [0, 1, 0, 0, 0, 0])
        self.assertEqual(row["none"].tolist(), [0, 0, 0, 0, 1, 1])

    def test_resampling_uses_whole_fits_for_differences_of_differences(self):
        seeds = [503, 509, 521]
        records = {}
        for i, seed in enumerate(seeds):
            for scene in c.SCENES:
                for where in c.PLACES:
                    for origin in c.ORIGINS:
                        delta = (
                            (i - 1) * (4 if where == "four" else 1)
                            if origin == "selected"
                            else 0
                        )
                        records[seed, scene, where, origin] = {
                            "take": torch.tensor([20, 100 + 2 * delta])
                        }
        s = summarize(records, seeds)
        self.assertEqual(s["units"], 3)
        self.assertEqual(
            s["effects"]["intact_four_minus_one"]["take"],
            {
                k: v
                for k, v in paired_estimate([-3.0, 0.0, 3.0], seed=BOOT).items()
                if k not in ("bootstrap_seed", "repeats")
            },
        )
        self.assertEqual(s["effects"]["blank_one_minus_intact"]["take"]["zero"], 3)

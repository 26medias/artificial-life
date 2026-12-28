import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import companions as c


class FamilyVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path("results/pressures/policies")
        cls.weights, targets, _ = c.m.e.controllers(c.SEEDS[0], cls.root)
        cls.hunter = targets["short"]
        cls.life = c.m.s.Life(
            founders=6,
            capacity=10,
            mature=2,
            age_min=8,
            age_max=12,
            birth_at=1.35,
            transfer=0.76,
        )
        cls.design = replace(c.DESIGN, worlds=7, seed=181001, schedule=(2, 6, 13))

    def run_condition(self, focal, others, device="cpu"):
        return c.build(
            self.weights, self.hunter, focal, others, life=self.life, device=device
        )

    def test_factorial_has_one_common_random_mark(self):
        neutral = self.run_condition("ordinary", "ordinary")
        initial = neutral.start(32, seed=181001)
        before = initial.groups["cohort"]
        tag = before.genes["label"]
        self.assertTrue((tag.sum(1) == 1).all())
        self.assertGreater(len(tag.long().argmax(1).unique()), 1)
        for a, b in c.PAIRS:
            state = self.run_condition(a, b).start(32, seed=181001)
            after = state.groups["cohort"]
            torch.testing.assert_close(initial.fields, state.fields, atol=0, rtol=0)
            self.assertTrue(
                torch.equal(before.body["position"], after.body["position"])
            )
            self.assertTrue(torch.equal(tag, after.genes["label"]))
            for k, mark in ((a, tag), (b, ~tag & after.alive)):
                weights, sight = c.phenotype(self.weights, k)
                self.assertTrue((after.genes["sighted"][mark] == sight).all())
                self.assertTrue((after.genes["steering"][mark] == weights).all())

    def test_mark_has_no_physical_effect_even_after_birth(self):
        marked = self.run_condition("ordinary", "ordinary")
        unmarked = c.m.build(
            self.weights,
            self.hunter,
            c.m.Match(0, masked=True),
            "lethal",
            life=self.life,
        )
        unmarked.groups["cohort"].genome.sight.fill_(True)
        initial = [sim.start(8, seed=181004) for sim in (marked, unmarked)]
        births = 0
        for _ in range(16):
            results = [
                sim(t) for sim, t in zip((marked, unmarked), initial, strict=True)
            ]
            a, b = [r.records["cohort"] for r in results]
            self.assertNotIn("label", a.observations)
            self.assertNotIn("family", a.observations)
            torch.testing.assert_close(a.observations, b.observations, atol=0, rtol=0)
            torch.testing.assert_close(a.events, b.events, atol=0, rtol=0)
            births += int(a.newborn.sum())
            initial = [r.state for r in results]
        self.assertGreater(births, 0)

    def test_original_detects_same_rare_family_and_rejects_changed_assignment(self):
        rare = c.m.build(
            self.weights, self.hunter, c.m.Match(1), "lethal", life=self.life
        )
        expected = c.m.measure(rare, self.design, 181003)
        observed = c.m.measure(
            self.run_condition("ordinary", "adapted"), self.design, 181003
        )
        self.assertEqual(expected, observed)
        altered = deepcopy(expected["founders"])
        altered[0] = altered[0][1:] + altered[0][:1]
        with self.assertRaises(ValueError):
            c.check(observed, self.design, self.life, altered)

    def test_two_factor_contrast_has_the_prescribed_sign(self):
        rows = {
            (a, b): {k: [v] for k in c.METRICS}
            for (a, b), v in zip(c.PAIRS, [21, 4, 0, 9, 8, 0, 0, 0, 0], strict=True)
        }
        data = c.contrast(rows)
        self.assertEqual(data["vs_masked.ordinary.share"], [12])
        self.assertEqual(data["vs_masked.masked.share"], [-4])
        self.assertEqual(data["vs_masked.interaction.share"], [16])
        summary = c.summarize(dict.fromkeys(c.SEEDS, data), repeats=8)
        self.assertEqual(summary["intervals"]["units"], 7)
        self.assertEqual(summary["last_two"]["vs_masked.interaction.share"], [16])
        rows.pop(c.PAIRS[0])
        with self.assertRaises(ValueError):
            c.contrast(rows)

    def test_archive_controls_and_exact_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            options = {
                "out": Path(folder),
                "root": self.root,
                "seeds": c.SEEDS[:1],
                "design": replace(self.design, schedule=(3,)),
                "life": self.life,
            }
            data = c.study(**options)
            self.assertEqual(data, c.study(**options, audit=True))
            self.assertEqual(data, c.study(**options, reproduce=True))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_inheritance_and_accounting(self):
        for a, b in c.PAIRS:
            sim = self.run_condition(a, b, "cuda")
            data = c.m.measure(sim, self.design, 181002)
            stats = c.check(data, self.design, self.life, None)
            self.assertLessEqual(max(stats["tag_founders"]), 1)
            self.assertGreater(stats["tag_body_ticks"][-1], 1)

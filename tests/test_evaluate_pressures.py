import copy
import unittest
from dataclasses import replace

import torch

from alife.experiments import evaluate_pressures as e

p = e.p
CFG = replace(e.BASE, seed=175004, worlds=3, steps=52, start=32)


class PressureEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = {"both": torch.zeros(50)}
        cls.targets = {k: p.opponent(p.SEEDS[0], reach=k) for k in e.RISKS}
        cls.example = e.evaluate("both", cls.weights, cls.targets, CFG, "cpu")

    def test_harmless_pursuer_and_absence_have_matched_motion_for_straight_steering(
        self,
    ):
        self.assertEqual(self.example["absent"], self.example["harmless"])
        report = e.inspect(self.example, CFG)
        for k in e.RISKS:
            metrics = report["metrics"]
            self.assertAlmostEqual(
                sum(metrics[k + "." + x] for x in ("captured", "starved", "survivors")),
                1.0,
            )
            self.assertLess(report["errors"][k + ".surface"], 5e-4)
        bad = copy.deepcopy(self.example)
        bad["absent"]["displacement"][1] += 0.01
        with self.assertRaises(ValueError):
            e.inspect(bad, CFG)

    def test_energy_and_causes_audited(self):
        for key in ("stock", "energy", "refill", "received", "loss"):
            bad = copy.deepcopy(self.example["short"])
            bad[key][0] += 0.02
            with self.assertRaises(ValueError):
                e.inspect_survival(bad, CFG)
        bad = copy.deepcopy(self.example["short"])
        bad["alive"][0][:2] = [5, 6]
        bad["cause"][0][:2] = [1, 1]
        with self.assertRaisesRegex(ValueError, "before recovering"):
            e.inspect_survival(bad, CFG)

    def test_difference_uses_the_larger_single_pressure_within_each_search(self):
        data = {}
        for i, s in enumerate(p.SEEDS):
            values = [0.6 if i else 0.1, 0.7 if i % 2 else 0.2, 0.2 if i % 2 else 0.7]
            data[s] = {
                k: {"metrics": {"absent.joint": v}}
                for k, v in zip(e.PRIMARY, values, strict=True)
            }
        result = e.summarize(data, e.PRIMARY, repeats=100)
        score = result["intervals"]["estimates"]["both-max.absent.joint"]
        self.assertAlmostEqual(score["mean"][0], -0.1)
        self.assertEqual(score["positive"], [0])
        self.assertEqual(result["intervals"]["units"], 7)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU replay")
    def test_cuda_replay_works_with_a_changed_direction_channel(self):
        cfg = replace(CFG, steps=28, start=20)
        x, y = [
            e.evaluate("scrambled", self.weights, self.targets, cfg, "cuda")
            for _ in range(2)
        ]
        self.assertEqual(x, y)
        e.inspect(x, cfg)

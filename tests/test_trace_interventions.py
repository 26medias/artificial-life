import unittest
from dataclasses import replace

import torch

from alife.experiments.evaluate_signaling import (
    actuate,
    by_role,
    choices,
    ledger,
    measures,
    paired,
    releases,
    responses,
    unpack,
)
from alife.habitats.signaling import Patch
from alife.learning.signaling import ClearingCourse
from alife.neural.traces import TraceBrain, TraceSpec


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(192)
        self.cfg = Patch(distance=1)
        self.brain = TraceBrain(TraceSpec())
        self.course = ClearingCourse(self.cfg, "cpu")
        self.plan, self.draws = paired(self.cfg, 48, "cpu")

    @torch.no_grad()
    def test_signs_matched_and_exposure_order_random(self):
        self.assertTrue(self.plan.effect[:48].eq(1).all())
        self.assertTrue(self.plan.effect[48:].eq(-1).all())
        torch.testing.assert_close(self.draws[:, :48], self.draws[:, 48:])
        torch.testing.assert_close(self.plan.first[:48], self.plan.first[48:])
        torch.testing.assert_close(self.plan.offers[:48], self.plan.offers[48:])
        aligned = by_role(self.plan.first, self.plan.first)
        self.assertTrue(aligned[..., 0].ne(0).all())
        self.assertFalse(aligned[..., 1].any())
        self.assertTrue(self.plan.first[:, 0].ne(0).any())
        self.assertTrue(self.plan.first[:, 1].ne(0).any())

    @torch.no_grad()
    def test_ledger_recovers_emissions_and_choices(self):
        trial = self.course.run(self.brain, self.plan, self.draws)
        data = ledger(trial, self.plan)
        p, y, trits = unpack(data, self.cfg.steps)
        torch.testing.assert_close(
            p, choices(trial, self.plan).double(), atol=5.01e-7, rtol=0
        )
        torch.testing.assert_close(trits, releases(trial, self.plan))
        torch.testing.assert_close(
            y, by_role(trial.events["touch"][-1, ..., 0].double(), self.plan.first)
        )
        raw = actuate(self.brain, self.course, self.plan, self.draws)
        torch.testing.assert_close(raw["coupled"], data)
        result = measures(raw, self.cfg)
        self.assertEqual(result["isolated"]["neighbor"]["actual"]["mean"], 0.5)
        self.assertEqual(result["mute_exposed"]["neighbor"]["actual"]["mean"], 0.5)
        self.assertLess(
            abs(result["isolated"]["neighbor"]["expected"]["mean"] - 0.5), 1e-6
        )
        raw["isolated"][0, 0, 1, 1] = raw["isolated"][1, 0, 1, 1]
        with self.assertRaises(ValueError):
            measures(raw, self.cfg)

    @torch.no_grad()
    def test_no_deposit_can_arrive_too_early(self):
        cfg = replace(self.cfg, distance=4, decision=4)
        plan, draws = paired(cfg, 48, "cpu")
        course = ClearingCourse(cfg, "cpu")
        responses_by_type = responses(self.brain, course, plan, draws)
        self.assertEqual(len(set(responses_by_type.values())), 1)
        data = actuate(self.brain, course, plan, draws)
        report = measures(data, cfg)
        self.assertAlmostEqual(
            report["coupled"]["neighbor"]["expected"]["mean"], 0.5, places=6
        )
        self.assertEqual(report["effects"]["opposite"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()

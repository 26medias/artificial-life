import unittest

import torch

from alife.experiments import passing as p


class Reflect(unittest.TestCase):
    def setUp(self):
        self.probe = p.Pass(p.Assay(9, pair_seed=165003), "cpu")
        self.brain = p.e.read(p.ROOT, "history", 161011)
        self.history = self.probe.histories(self.brain, (8,))[8]

    def test_both_sides_have_the_claimed_contact_geometry(self):
        self.assertEqual(len({c.key for c in p.conditions()}), 87)
        for trial in p.conditions():
            params = self.probe.path(self.history, trial)
            self.probe.verify(self.history, trial, params)
            v = params["surfaces.velocity"]
            lateral = (v * p.left(self.probe.bearing)).sum(-1)
            measured = lateral * trial.distance / trial.speed
            torch.testing.assert_close(
                measured, torch.full_like(measured, trial.offset), atol=1e-6, rtol=0
            )
            torch.testing.assert_close(
                v.norm(dim=-1), torch.full_like(lateral, trial.speed)
            )

    def test_mirrored_history_matches_opposite_flight_until_the_decision(self):
        pos = p.Crossing(offset=0.245)
        neg = p.Crossing(offset=-0.245)
        intervention = p.Crossing(offset=0.245, arm="mirrored")
        a, b, x = [self.probe.path(self.history, c) for c in (pos, neg, intervention)]
        for t in (-3, -2, -1, 0, 1, 2, 3):
            donor = b if t < 0 else a
            want = self.probe.frame(donor, t)
            got = self.probe.frame(x, t)
            torch.testing.assert_close(
                want["surfaces.position"], got["surfaces.position"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                want["surfaces.velocity"], got["surfaces.velocity"], rtol=0, atol=0
            )
        self.assertFalse(
            torch.equal(
                self.probe.frame(a, -2)["surfaces.position"],
                self.probe.frame(b, -2)["surfaces.position"],
            )
        )
        torch.testing.assert_close(
            a["surfaces.position"], b["surfaces.position"], atol=0, rtol=0
        )

    def test_turn_and_time_match_the_reference_probe(self):
        x = self.probe.run_path(self.brain, self.history, p.Crossing(offset=0.245))
        standard = p.Encounter(p.Assay(9, pair_seed=165003), "cpu")
        y = standard.run_path(self.brain, self.history, p.Pathway("miss"))
        for k in ("time", "radial", "rest"):
            torch.testing.assert_close(x[k], y[k], atol=1e-6, rtol=0)
        self.assertTrue((x["turn"].abs() <= y["transverse"] + 1e-6).all())

    def test_calibration_sets_side_before_test_outcomes(self):
        design = p.Design(2)
        template = {
            "time": [[1, 1], [15, 15]],
            "rest": [[0] * 2] * 2,
            "radial": [[0] * 2] * 2,
            "turn": [[0] * 2, [-1] * 2],
        }
        arms = {
            c.key: {**template, "time": [[1, 1], [10, 15] if c.offset > 0 else [8, 8]]}
            for c in p.conditions()
        }
        raw = {"calibration": template, "cases": arms}
        score = p.score(raw, design)
        k = "intact.0.120.injury.hit."
        self.assertEqual(score["sign"], -1)
        self.assertEqual(score["curves"][k + "same"], [1.0] * len(p.OFFSETS))
        self.assertEqual(score["curves"][k + "difference"], [0.5] * len(p.OFFSETS))
        template["turn"] = [[0] * 2] * 2
        positive = p.score(raw, design)
        self.assertEqual(positive["sign"], 1)
        self.assertEqual(positive["curves"][k + "difference"], [-0.5] * len(p.OFFSETS))
        fits = [{"history": score, "snapshot": positive}]
        estimates = p.summarize(fits, repeats=5)["intervals"]["estimates"]
        self.assertEqual(estimates["history." + k + "difference"]["mean"][0], 0.5)
        with self.assertRaises(ValueError):
            p.metrics({**template, "time": [[1, 1], [0, 2]]}, design)
        with self.assertRaises(ValueError):
            p.Design(test=165019)
        with self.assertRaises(ValueError):
            p.Crossing(offset=0.2)

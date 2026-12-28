import unittest

import torch

from alife.experiments import conflict as c
from alife.experiments import evidence_order as e
from alife.experiments.motion import CALIBRATED


class EvidenceTests(unittest.TestCase):
    def test_full_schedules_with_shared_target_positions(self):
        n = 70
        base = torch.arange(6).expand(n, -1)
        for order in e.ORDERS:
            trial = e.schedule(n, order)
            torch.testing.assert_close(trial.sort(-1).values, base)
            torch.testing.assert_close(e.schedule(n, order), trial)
            if order == "first":
                self.assertTrue(trial[:, :2].lt(2).all())
            elif order == "last":
                self.assertTrue(trial[:, -2:].lt(2).all())
            elif order == "original":
                torch.testing.assert_close(trial, base)
            else:
                self.assertTrue((trial[:, 0] == 0).any())
                self.assertTrue((trial[:, 0] == 5).any())

    def test_original_exactly_recovers_both_histories(self):
        a = c.Conflict(8, "cpu", seed=e.EXPERIENCE, receptor=CALIBRATED)
        b = e.Ordered(8, "cpu", "original", False, receptor=CALIBRATED)
        for i in range(6):
            for sign in c.SIGNS:
                torch.testing.assert_close(
                    a.event(i, sign), b.event(i, sign), atol=0, rtol=0
                )

    def test_exchange_physical_speeds_and_keep_outcomes_paired(self):
        a = e.Ordered(11, "cpu", "last", False, receptor=CALIBRATED)
        b = e.Ordered(11, "cpu", "last", True, receptor=CALIBRATED)
        for i in range(6):
            for sign in c.SIGNS:
                x, s, g = a.event(i, sign)
                y, t, h = b.event(i, sign)
                torch.testing.assert_close(x, y)
                torch.testing.assert_close(s + t, torch.full_like(s, 0.21))
                torch.testing.assert_close(g, h)
                torch.testing.assert_close(g[:11], g[11:])
                if i >= 4:
                    torch.testing.assert_close(x[:11], x[11:])
                    torch.testing.assert_close(s[:11], s[11:])
        past = c.History(0, *a.course.initial(a.data), {})
        for cue in c.TESTS:
            initial = a.returning(past, cue)
            other = b.returning(past, cue)
            torch.testing.assert_close(
                initial["contact_spectrum"], other["contact_spectrum"]
            )
            torch.testing.assert_close(
                (initial["surfaces.velocity"] + other["surfaces.velocity"]).norm(
                    dim=-1
                ),
                torch.full((22, 1), 0.21),
            )

    def test_positive_contrast_does_not_ensure_correct_preference_in_both(self):
        # Material branch follows speed 3/4 of the time. Motion always
        # controls the other half. There is a positive contrast even though
        # the majority of the first branch chooses the wrong crossed cue.
        raw = {}
        for polarity, cue, key in e.names():
            m = int((polarity == "positive") == (cue.material == "A"))
            s = int((polarity == "positive") == (cue.speed == "fast"))
            raw[key] = [[m, s, s, s], [s] * 4]
        result = e.score(raw, 4)
        self.assertEqual(result["material_crossed"], -0.5)
        self.assertEqual(result["motion_crossed"], 1.0)
        self.assertEqual(result["contrast"], 0.25)
        self.assertEqual(result["material_mark"], 0.25)
        self.assertEqual(result["material_speed"], 0.75)
        raw[key][0][0] = 0.25
        with self.assertRaises(ValueError):
            e.score(raw, 4)


if __name__ == "__main__":
    unittest.main()

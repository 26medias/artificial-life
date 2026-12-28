"""Follow-up windows start after a visit and include misses."""

import unittest

import torch

from alife.analysis.recurrence import next_events, paired_visits


class Spacing(unittest.TestCase):
    def test_waits_match_scan_including_silent_channels(self):
        draws = torch.Generator().manual_seed(31)
        events = torch.rand((71, 4, 3), generator=draws) < 0.14
        events[:, :, -1] = False
        for horizon in (1, 5, 70):
            actual = next_events(events, horizon)
            self.assertEqual(actual.shape, (71 - horizon, 4, 3))
            windows = events.unfold(0, horizon + 1, 1)[..., 1:]
            expected = (
                torch.cat((windows, torch.ones_like(windows[..., :1])), dim=-1)
                .long()
                .argmax(-1)
                + 1
            )
            self.assertTrue(actual.equal(expected))

    def test_concurrent_events_and_actors_without_a_visit(self):
        events = torch.zeros(8, 2, 2)
        events[0, 0] = 1
        events[2, 0, 0] = 1
        events[5, 0, 1] = 1
        events[7, 1, 0] = 1
        result = paired_visits(events, horizon=4, windows=(1, 2, 3, 4))
        self.assertEqual(float(result["events"]), 3)
        self.assertEqual(float(result["contributors"]), 0.5)
        self.assertEqual(float(result["both"]), 0.5)
        self.assertEqual(result["same"].tolist(), [0, 1 / 3, 1 / 3, 1 / 3])
        self.assertEqual(result["other"].tolist(), [0, 1 / 3, 2 / 3, 2 / 3])
        self.assertEqual(float(result["other_capped"]), 3)
        self.assertEqual(float(result["same_capped"]), 10 / 3)

    def test_no_start_has_undefined_conditional_measurements(self):
        events = torch.zeros((7, 2, 2), dtype=torch.long)
        events[-1] = 1
        row = paired_visits(events, horizon=6, windows=(3, 6))
        self.assertEqual(float(row["events"]), 0)
        self.assertIsNone(row["other"])
        self.assertIsNone(row["same_capped"])
        for k in (0, True, 7):
            with self.assertRaises(ValueError):
                next_events(events, k)
        for windows in ((), (1, 1), (2, 1), (1, 4)):
            with self.assertRaises(ValueError):
                paired_visits(events, horizon=3, windows=windows)
        with self.assertRaises(ValueError):
            paired_visits(events.float() + 0.5, horizon=3, windows=(3,))

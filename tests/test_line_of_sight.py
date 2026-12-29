"""Audit the steering comparison, including a guaranteed hidden-target control."""

import unittest
from copy import deepcopy

from alife.experiments.archive import load
from tools import line_of_sight_report as sight


class Sight(unittest.TestCase):
    def test_each_side_is_paired_with_itself(self):
        data = load(sight.ROOT / "trials.json.gz")
        rows, summary = sight.analyze(data)
        self.assertEqual(summary, load(sight.ROOT / "summary.json"))
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["paired_sides"] for r in rows), 4096)
        self.assertEqual(
            summary["counts"],
            {"toward_to_away": 248, "away_to_toward": 164, "paired_sides": 3584},
        )
        self.assertEqual(summary["primary"]["positive"], 4)
        for r in rows:
            self.assertEqual(r["blocked_change"], 0)
            self.assertAlmostEqual(
                r["difference"], (r["side_negative"] + r["side_positive"]) / 2
            )
            self.assertAlmostEqual(r["alone_weight"], 1)
        self.assertEqual(rows[2]["toward_to_away"], 233)

    def test_broken_geometry_or_a_failed_control_cannot_pass(self):
        src = load(sight.ROOT / "trials.json.gz")[0]
        for name in ("missing", "overlap", "hidden", "weight", "bad"):
            data = deepcopy(src)
            row = data["rows"][0]
            if name == "missing":
                data["rows"].pop()
            elif name == "overlap":
                row["neighbor"].append((row["biter"][0] + 4) % 64)
            elif name == "hidden":
                row["blocked"][0] += 0.1
            elif name == "weight":
                row["alone"][4] = 0.95
            elif name == "bad":
                row["4"][3] = float("nan")
            with self.assertRaises(ValueError, msg=name):
                sight.summarize(197011, data)

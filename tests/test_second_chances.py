"""Check the complete set of exchanges and quiet-time controls."""

import unittest
from copy import deepcopy
from pathlib import Path

from alife.experiments.archive import load
from tools import quiet_report as q
from tools import second_chances_report as s


class Exchanges(unittest.TestCase):
    def test_paired_controls_and_holdouts(self):
        records = load(s.ROOT / "trials.json.gz")
        rows, counts, report = s.analyze(records)
        self.assertEqual(len(rows), 160)
        self.assertEqual(counts, load(Path("docs/second-chances.json")))
        self.assertEqual(report, load(s.ROOT / "summary.json"))
        a = counts["197017"]
        self.assertEqual(a["excluded"], [43124])
        self.assertEqual(
            [a["isolated"][k] for k in ("keep", "signals", "four", "book")],
            [255, 38, 41, 255],
        )
        self.assertEqual(
            [a["pond"][k] for k in ("keep", "signals", "four", "book")],
            [0, 110, 106, 0],
        )
        self.assertEqual(report["isolated"]["signals"]["ties"], 6)
        self.assertEqual(sum(row["n"] for row in rows), 40920)
        self.assertEqual(
            report["follow_up"], [197029, 197037, 197049, 197061, 197071, 197079]
        )

    def test_quiet_matched_release(self):
        records = load(q.ROOT / "trials.json.gz")
        rows, counts, comparisons = q.analyze(records)
        self.assertEqual(len(rows), 40)
        self.assertEqual(counts, load(Path("docs/quiet-returns.json")))
        self.assertEqual(comparisons, load(q.ROOT / "summary.json"))
        a = comparisons["197017"]
        self.assertEqual(
            (a["before_after"]["both"], a["before_after"]["neither"]), (35, 221)
        )
        self.assertEqual(a["beforeRestored_before"]["only_a"], 221)
        for seed, totals in counts.items():
            if seed != "197017":
                self.assertEqual(set(totals.values()), {256})

    def test_reject_bad_substitution_or_wrong_endpoint(self):
        batch = load(q.ROOT / "trials.json.gz")[1]
        damaged = deepcopy(batch)
        damaged["rows"][0]["beforeRestored"]["signals"][0] = 0
        with self.assertRaises(ValueError):
            q.summarize(197017, damaged)
        batch = load(s.ROOT / "trials.json.gz")[1]
        batch["rows"][0]["isolated"]["results"]["signals"] = -3
        with self.assertRaises(ValueError):
            s.summarize(197017, batch)
        with self.assertRaises(ValueError):
            s.summarize(197011, batch)

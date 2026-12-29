"""The timing comparison gives one vote to each trained network."""

import json
from pathlib import Path
from statistics import mean
from unittest import TestCase

from tools.timing_report import NETS, counts, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/timing"


class TimingTests(TestCase):
    def test_every_condition_and_first_vector_has_the_published_statistics(self):
        summary = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(json.loads((ROOT / "docs/timing.json").read_text()), summary)
        rows = load(OUT / "encounters.csv")
        self.assertEqual(
            [len(rows[k]) for k in NETS], [254, 254, 256, 256, 255, 256, 256, 256]
        )
        for k in NETS:
            self.assertEqual(counts(rows[k]), summary["networks"][str(k)])
        self.assertEqual(summary["trainingRuns"], len(NETS) - 1)
        for mode, expected in summary["meanEscapePercent"].items():
            absolute = [
                sum(r[mode] == "escape" for r in rows[k]) / len(rows[k])
                for k in NETS[1:]
            ]
            self.assertAlmostEqual(mean(absolute) * 100, expected)
        rates = summary["meanEscapePercent"]
        self.assertAlmostEqual(rates["rush"] - rates["gap"], summary["meanPoints"])
        self.assertAlmostEqual(summary["meanPoints"], 16.5771621148)

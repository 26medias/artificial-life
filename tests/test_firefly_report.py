"""Audit the archived return pairs and keep initial movement separate from contact."""

import csv
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from tools.firefly_report import KEYS, NETS, contrast, read, summarize, timing

ROOT = Path(__file__).resolve().parents[1] / "results" / "firefly"


class FireflyReportTests(TestCase):
    def test_original_visits_support_rates_and_timing(self):
        summary = json.loads((ROOT / "summary.json").read_text())
        with (ROOT / "results.csv").open(newline="") as file:
            data = list(csv.DictReader(file))
        self.assertEqual(len(data), len(NETS) * len(KEYS))
        groups = []
        for n in NETS:
            records = read(ROOT / "returns" / f"{n}.json", n)
            group = summary["networks"][str(n)]
            self.assertEqual(group["contrast"], contrast(records))
            for mode in group["timing"]:
                self.assertEqual(group["timing"][mode], timing(records, mode))
            for row in (r for r in data if int(r["network"]) == n):
                key = "_".join(row[k] for k in ("history", "light", "energy_percent"))
                self.assertEqual(int(row["development"]), int(n == NETS[0]))
                self.assertEqual(int(row["worlds"]), len(records))
                self.assertEqual(
                    int(row["contacts"]), sum(r[key][0] > 0 for r in records)
                )
                self.assertAlmostEqual(
                    float(row["mean_distance_reduced_at_one_second"]),
                    sum(r[key][1] for r in records) / len(records),
                )
            if n != NETS[0]:
                groups.extend(records)
        total = timing(groups, "same")
        self.assertEqual(total, summary["timing"]["same"])
        self.assertEqual(total["both"], 939)
        self.assertEqual(total["earlierAfterFood"], 939)
        self.assertEqual(total["fartherAfterOneSecondAfterSting"], 314)
        self.assertEqual(contrast(groups)["points"], summary["primary"])
        self.assertEqual(contrast(groups)["neither"], 853)

    @skipUnless(
        find_spec("numpy"), "NumPy required to regenerate the bootstrap interval"
    )
    def test_summary_repeats_with_one_vote_per_follow_up_brain(self):
        actual = json.loads(json.dumps(summarize(ROOT / "returns")))
        self.assertEqual(actual, json.loads((ROOT / "summary.json").read_text()))

    def test_incomplete_or_impossible_pairs_are_rejected(self):
        data = json.loads((ROOT / "returns" / f"{NETS[0]}.json").read_text())
        with TemporaryDirectory() as d:
            p = Path(d) / "visits.json"
            for bad in ([1, 0.05], [49, 0.02], [28, 1.5], [31, True]):
                data["rows"][0]["results"][KEYS[0]] = bad
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    read(p, NETS[0])
            del data["rows"][0]["results"][KEYS[0]]
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Missing control"):
                read(p, NETS[0])
            with self.assertRaisesRegex(ValueError, "one return"):
                read(p, NETS[1])

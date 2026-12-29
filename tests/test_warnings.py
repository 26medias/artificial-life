"""Check the birth cohort and the counts used by the public family replay."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.warnings_report import CONTROL, SWITCHES, benefit, load, pairs

DATA = Path(__file__).resolve().parents[1] / "results/warnings"


class WarningTests(unittest.TestCase):
    def test_published_counts_and_matching(self):
        summary = json.loads((DATA / "summary.json").read_text())
        for name, first, count, plans in [
            ("pilot", 20001, 512, CONTROL[:2]),
            ("replication", 30001, 2048, CONTROL),
        ]:
            rows = load(DATA / f"{name}.csv", first=first, count=count, names=plans)
            self.assertEqual(pairs(rows, plans), summary[name])
        self.assertEqual(len(rows), 1949)
        self.assertEqual(
            sum(
                benefit(r, "stable") == 1 and benefit(r, "switched") == -1 for r in rows
            ),
            summary["pebblePattern"],
        )
        self.assertEqual({r["policy"] for r in rows}, set(summary["byPolicy"]))
        for policy, outcomes in summary["byPolicy"].items():
            self.assertEqual(
                pairs([r for r in rows if r["policy"] == policy], CONTROL), outcomes
            )
        for condition, expected in zip(
            SWITCHES, [(298, 110, 397), (109, 160, 40)], strict=True
        ):
            for group, total in zip(CONTROL, expected, strict=True):
                self.assertEqual(
                    sum(bool(r[f"{condition}_{group}_firstBite"]) for r in rows), total
                )
        self.assertEqual(
            summary["benefit"]["interaction"]["points"],
            round(100 * ((298 - 110) - (109 - 160)) / len(rows), 5),
        )

    def test_dropped_fields_or_impossible_outcomes_are_not_zeros(self):
        with (DATA / "replication.csv").open() as raw:
            reader = csv.reader(raw)
            header, first = next(reader), next(reader)
        with TemporaryDirectory() as directory:
            file = Path(directory) / "damaged.csv"
            for field, value in [
                ("stable_empty_feeding", ""),
                ("stable_empty_alive", ""),
                ("stable_empty_firstBite", "0"),
                ("stable_empty_bites", "1"),
                ("child", ""),
                ("seed", "30002"),
            ]:
                row = first.copy()
                row[header.index(field)] = value
                with file.open("w") as out:
                    csv.writer(out).writerows([header, row])
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load(file, first=30001, count=1, names=CONTROL)

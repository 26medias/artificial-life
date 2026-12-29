"""Recount both recipients, flag invalid pairs, and trace the published examples."""

import unittest
from copy import deepcopy
from pathlib import Path

from alife.experiments.archive import load
from tools import firstborn_report as study


class Firstborn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = load(study.ROOT / "trials.json.gz")
        cls.networks, cls.timing, cls.stats = study.summarize(cls.trials)

    def test_counts_and_estimand(self):
        self.assertEqual(self.stats, load(study.ROOT / "summary.json"))
        study.p.table(study.ROOT / "families.csv", self.networks, True)
        study.p.table(study.ROOT / "timing.csv", self.timing, True)
        self.assertEqual(self.stats["others"], list(study.p.SEEDS[1:]))
        self.assertEqual(self.stats["primary"]["positive"], 7)
        self.assertAlmostEqual(self.stats["primary"]["mean"], 20.58708, places=5)
        families = self.stats["families"]
        self.assertEqual(families["n"], 1609)
        self.assertEqual(self.stats["died"], 89)
        self.assertEqual(self.stats["timeout"], 94)
        self.assertEqual(self.stats["without_record"], 0)
        self.assertEqual(self.stats["during"]["n"], 211)
        self.assertEqual(self.stats["between"]["n"], 1398)
        for key, n in {
            "empty_baby": 635,
            "warning_baby": 962,
            "helped_baby": 345,
            "hurt_baby": 18,
            "empty_parent": 1422,
            "warning_parent": 1370,
            "baby_to_parent": 61,
            "parent_to_baby": 7,
            "empty_both": 448,
            "warning_both": 723,
            "deaths_empty": 11,
            "deaths_warning": 13,
        }.items():
            self.assertEqual(families[key], n, key)
        for r in self.networks:
            self.assertEqual(
                r["n"] + r["died"] + r["timeout"] + r["without_record"], 256
            )
            self.assertEqual(
                sum(
                    r[i + "_to_" + j]
                    for i in study.RECIPIENTS
                    for j in study.RECIPIENTS
                ),
                r["n"],
            )
            for who in study.BODY:
                self.assertEqual(
                    r["warning_" + who] - r["empty_" + who],
                    r["helped_" + who] - r["hurt_" + who],
                )
        self.assertEqual(families["no_attack_warning"] + families["no_attack_empty"], 0)
        self.assertNotAlmostEqual(
            families["points_baby"], self.stats["primary"]["mean"]
        )

    def test_families_in_the_view(self):
        page = Path("docs/vivarium.html").read_text()
        for i, pond, empty, warning in ((0, 47091, 2, 1), (6, 47115, 0, 2)):
            row = self.trials[i]["rows"][pond - study.FIRST]
            self.assertEqual(row["seed"], pond)
            self.assertEqual(
                (row["empty"]["bite"], row["warning"]["bite"]), (empty, warning)
            )
            self.assertIn(f"family=Moss&amp;pond={pond}", page)
        self.assertIn("1,609 families", page)
        self.assertIn("345 babies", page)

    def test_rejects_mismatched_times_missing_families_and_impossible_outcomes(self):
        for key, value in (
            ("start", 15),
            ("bite", 3),
            ("elapsed", 397),
            ("survivors", 4),
        ):
            batch = deepcopy(self.trials[0])
            row = batch["rows"][47091 - study.FIRST]
            row["warning"][key] = value
            with self.assertRaises(ValueError):
                study.qualified(batch, batch["policy"])
        for key in ("warning", "empty"):
            batch = deepcopy(self.trials[0])
            del batch["rows"][0][key]
            with self.assertRaises(ValueError):
                study.qualified(batch, batch["policy"])

    def test_starving_before_a_bite_is_not_success(self):
        row = {
            "empty": {"bite": 0, "survivors": 1, "elapsed": 271, "start": 270},
            "warning": {"bite": 1, "survivors": 3, "elapsed": 301, "start": 270},
        }
        counts = study.outcomes([row])
        self.assertEqual(counts["helped_baby"], 1)
        self.assertEqual(counts["hurt_parent"], 1)
        self.assertEqual(counts["helped_both"] + counts["hurt_both"], 0)
        self.assertEqual(counts["deaths_empty"], 1)
        self.assertIsNone(study.outcomes([])["points_baby"])

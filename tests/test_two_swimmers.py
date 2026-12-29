"""Check paired outcomes, bystander costs and the browser's example index."""

import unittest
from copy import deepcopy
from pathlib import Path

from alife.experiments.archive import load
from tools import two_swimmers_report as pairs


class Warnings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = load(pairs.ROOT / "trials.json.gz")
        cls.networks, cls.positions, cls.stats = pairs.analyze(cls.trials)

    def test_archive_and_counts(self):
        self.assertEqual(self.stats, load(pairs.ROOT / "summary.json"))
        self.assertEqual(self.stats["chases"], 43008)
        self.assertEqual(self.stats["networks"], list(pairs.p.SEEDS[1:]))
        self.assertEqual(self.stats["primary"]["positive"], 4)
        self.assertAlmostEqual(self.stats["primary"]["mean"], 100 * 320 / 8960)
        self.assertEqual(len(self.networks), 16)
        self.assertEqual(len(self.positions), 80)
        for mode in pairs.MODES:
            group = self.stats[mode]
            self.assertEqual(group["pairs"], 8960)
            self.assertEqual(len(group["degrees"]), 5)
            for k in pairs.OUTCOMES:
                for col in [f"empty_{k}", f"warned_{k}"]:
                    self.assertEqual(
                        group[col], sum(x[col] for x in group["degrees"].values())
                    )
        visible = self.stats["visible"]
        self.assertEqual(visible["warned_first"] - visible["empty_first"], 193)
        self.assertEqual(visible["warned_safe"] - visible["empty_safe"], 127)
        self.assertEqual(visible["second_to_first"], 188)
        self.assertEqual(self.networks[4]["second_to_first"], 186)
        self.assertEqual(visible["degrees"]["0.0"]["second_to_first"], 81)
        self.assertEqual(visible["degrees"]["0.0"]["second_to_safe"], 3)
        self.assertEqual(self.stats["hidden"]["degrees"]["0.0"]["second_to_first"], 0)

    def test_each_pair_counts_once(self):
        for x in self.networks + self.positions:
            matrix = [
                [x[f"{a}_to_{b}"] for b in pairs.OUTCOMES] for a in pairs.OUTCOMES
            ]
            self.assertEqual(sum(map(sum, matrix)), x["pairs"])
            for i, k in enumerate(pairs.OUTCOMES):
                self.assertEqual(x[f"empty_{k}"], sum(matrix[i]))
                self.assertEqual(x[f"warned_{k}"], sum(r[i] for r in matrix))
            self.assertAlmostEqual(
                x["benefit_first_points"] + x["benefit_second_points"],
                x["benefit_safe_points"],
            )

    def test_all_twenty_thousand_browser_pairs_identify_the_original_recipient(self):
        table = load(Path("docs/two-swimmers.json"))
        self.assertEqual(table, pairs.browser(self.trials))
        self.assertEqual(table["outcomes"], ["first", "second", "safe"])
        for network, record in zip(table["brains"].values(), self.trials, strict=True):
            self.assertEqual(network["network"], record["policy"])
            for mode, (before, after) in pairs.MODES.items():
                for k in pairs.OFFSETS:
                    seq = network[mode][k]
                    self.assertEqual(len(seq), 256)
                    for row in record["rows"]:
                        code = int(seq[row["seed"] - table["first"]])
                        self.assertEqual(
                            table["outcomes"][code // 3], row[k][before][0]
                        )
                        self.assertEqual(table["outcomes"][code % 3], row[k][after][0])

    def test_reject_incomplete_and_impossible_trials(self):
        for bad in ["missing", "duplicate", "angle", "key", "time", "outcome", "alone"]:
            data = deepcopy(self.trials[0])
            row = data["rows"][0]
            if bad == "missing":
                data["rows"].pop()
            elif bad == "duplicate":
                row["seed"] += 1
            elif bad == "angle":
                del row["-4"]
            elif bad == "key":
                del row["0"]["hiddenWarning"]
            elif bad == "time":
                row["4"]["warning"][1] = 12
            elif bad == "outcome":
                row["12"]["hidden"][0] = "unknown"
            else:
                row["alone"][0] = "second"
            with self.assertRaises(ValueError, msg=bad):
                pairs.validate(data["policy"], data)

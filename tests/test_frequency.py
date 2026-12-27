import json
import unittest
from pathlib import Path

from alife.experiments.frequency import assay, expected, successor
from alife.experiments.group_tests import Test as Design
from alife.experiments.rare import endpoints, summarize


class FrequencyTests(unittest.TestCase):
    def test_random_vs_clonal_peers(self):
        a, b = [0.0, 0.5, 1.0], [0.3, 0.4, 0.3]
        self.assertEqual(expected(0.0, a, b), (0.0, 0.3))
        self.assertEqual(expected(1.0, a, b), (1.0, 0.3))
        self.assertEqual(expected(0.25, a, b, assortment=1.0), (1.0, 0.3))
        v, w = expected(0.5, a, b)
        self.assertAlmostEqual(v, 0.5)
        self.assertAlmostEqual(w, 0.35)
        self.assertAlmostEqual(successor(0.5, a, b), 0.5 / 0.85)
        self.assertAlmostEqual(successor(0.2, [0.42] * 14, [0.42] * 14), 0.2)
        with self.assertRaises(ValueError):
            expected(1.1, a, b)

    def test_published_contrasts_match_peers(self):
        results = json.loads(Path("results/collective/frequency.json").read_text())
        self.assertEqual(len(results["records"]), 20)
        for row in results["records"]:
            self.assertEqual(len(row["visible"]), 14)
            for a, b, d in zip(
                row["visible"], row["blind"], row["difference"], strict=True
            ):
                self.assertAlmostEqual(a - b, d, places=5)
            self.assertAlmostEqual(
                row["clonal_gap"], row["visible"][-1] - row["blind"][0], places=5
            )

    def test_paired_individual_replication(self):
        root = Path("results/collective/search")
        design = Design(seed=35, worlds=12, steps=40, burn_in=2)
        r = assay(root, "cpu", design, 3001, "direct", "transparent")
        ticks = endpoints(root, design, 3001, "transparent")
        m = summarize(
            [{"filter": "transparent", "ticks": ticks.tolist()}], design.steps
        )
        for k, i in (("rare", 0), ("common", -1)):
            self.assertAlmostEqual(
                r["focal_difference"][i], m["transparent"][k]["difference"], places=6
            )
            self.assertAlmostEqual(
                r["focal_se"][i], m["transparent"][k]["world_se"], places=6
            )

    def test_reused_worlds_are_one_block(self):
        ticks = [[0, 5, 3, 3], [5, 0, 2, 4]]
        rows = [{"filter": "test", "ticks": ticks}] * 5
        r = summarize(rows, 5)["test"]
        self.assertAlmostEqual(r["rare"]["world_se"], 1)
        self.assertAlmostEqual(r["common"]["difference"], 0.2)

    def test_counterfactual_changes_one_body(self):
        root = Path("results/collective/search")
        x = assay(
            root,
            "cpu",
            Design(seed=35, worlds=3, steps=4, burn_in=2),
            3001,
            "direct",
            "occluded",
        )
        self.assertEqual(len(x["visible"]), 14)
        self.assertAlmostEqual(x["clonal_gap"], x["visible"][-1] - x["blind"][0])
        for a, b, d in zip(x["visible"], x["blind"], x["difference"], strict=True):
            self.assertAlmostEqual(a - b, d, places=5)


if __name__ == "__main__":
    unittest.main()

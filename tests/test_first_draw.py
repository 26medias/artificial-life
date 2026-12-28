import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import abrasion as a
from alife.experiments import first_draw as f
from alife.experiments.archive import load
from alife.experiments.group_tests import controls


class StartingCandidates(unittest.TestCase):
    def test_candidate_order_ranking_and_fresh_innovations(self):
        cfg = replace(
            a.SEARCH, candidates=6, elite=2, replicates=3, generations=2, steps=12
        )
        seed = a.SEEDS[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a.study(root, search=cfg, seeds=[seed])
            matrix, _, expected = f.networks(seed, root, cfg)
            initial, fresh, rough, smooth, center = matrix.split(cfg.candidates)
            refs = controls(cfg, a.policy().dimensions, seed, "cpu")
            self.assertTrue(torch.equal(initial[0], refs["unselected"]))
            self.assertFalse(torch.equal(initial, fresh))
            for key, rows in (("rough", rough), ("smooth", smooth)):
                data = load(root / f"{key}-{seed}.json")
                z = (rows - torch.tensor(data["weights"])) / torch.tensor(data["scale"])
                torch.testing.assert_close(z, fresh / cfg.spread)
                if key == "rough":
                    self.assertEqual(center[0].tolist(), data["weights"])
            # One test world can change all returns without changing nomination.
            small = f.evaluate(matrix, seed, expected, 1, cfg, 4)
            big = f.evaluate(matrix, seed, expected, 8, cfg, 6)
            self.assertEqual(small["winner"], big["winner"])
            self.assertEqual(small["training"], big["training"])
            scores = small["training"]
            self.assertEqual(small["winner"], scores.index(max(scores)))
            self.assertNotEqual(
                len(small["results"]["intake"]), len(big["results"]["intake"])
            )
            own = f.inspect(small, matrix, expected, 1, cfg)
            self.assertEqual(
                own["means"]["winner.intake"],
                small["results"]["intake"][small["winner"]],
            )
            small["winner"] = (small["winner"] + 1) % cfg.candidates
            with self.assertRaises(ValueError):
                f.inspect(small, matrix, expected, 1, cfg)
            with self.assertRaises(ValueError):
                f.check_training(scores, initial, expected[:-1], cfg)
            out = root / "results"
            args = {
                "root": root,
                "out": out,
                "seeds": [seed],
                "worlds": 3,
                "block": 8,
                "search": cfg,
            }
            self.assertEqual(f.study(**args), f.study(**args, audit=True))
            self.assertEqual(
                f.study(**args, resume=True), f.study(**args, reproduce=True)
            )
            with self.assertRaises(ValueError):
                f.study(**{**args, "worlds": 4}, audit=True)

    def test_complete_search_is_the_unit_of_resampling(self):
        records = {
            seed: {
                "means": {
                    g + "." + k: float(i if g == "center" else 1)
                    for g in (*f.GROUPS, "winner")
                    for k in ("intake", "benefit", "displaced", "visits", "impulses")
                }
            }
            for i, seed in enumerate(a.SEEDS)
        }
        result = f.summarize(records, 32)
        self.assertEqual(result["intervals"]["units"], 8)
        self.assertEqual(
            result["intervals"]["estimates"]["center-winner.intake"]["mean"], [2.5]
        )
        records.pop(a.SEEDS[0])
        with self.assertRaises(ValueError):
            f.summarize(records, 32)

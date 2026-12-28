import tempfile
import unittest
from pathlib import Path

import torch

from alife.core import FounderGenome, Genome, Layout, RandomStream, Trait
from alife.experiments.archive import load
from examples.inheritance import compare


class FounderGenomeTests(unittest.TestCase):
    def test_fresh_lives_same_mutation(self):
        g = Genome(coat=Trait(1, shape=(2,), mutation=0.1, low=0, high=2))
        v = torch.ones(1, 3, 2)
        population = FounderGenome(g, {"coat": v})
        v.zero_()
        layout = Layout(2, 3, torch.device("cpu"))
        a = population.founders(layout, RandomStream(133, "cpu"))
        self.assertEqual(a["coat"].shape, (2, 3, 2))
        self.assertTrue(a["coat"].eq(1).all())
        a["coat"][0, 0] = 0
        self.assertTrue(a["coat"][1].eq(1).all())
        b = population.founders(layout, RandomStream(144, "cpu"))
        self.assertTrue(b["coat"].eq(1).all())
        torch.testing.assert_close(
            g.inherit(b, RandomStream(7, "cpu")),
            population.inherit(b, RandomStream(7, "cpu")),
        )
        with self.assertRaises(ValueError):
            population.founders(Layout(1, 5, layout.device), RandomStream(9, "cpu"))
        with self.assertRaises(ValueError):
            FounderGenome(g, {"coat": v - 1})
        with self.assertRaises(ValueError):
            FounderGenome(g, {"coat": v.flatten(1)})
        with self.assertRaises(ValueError):
            FounderGenome(g, {"hidden": v})

    def test_real_grid_matches_fast_assay_for_archived_pairs(self):
        root = Path(__file__).resolve().parents[1] / "results" / "origin"
        for condition, population, pair in [
            ("siblings", 0, 0),
            ("mixed", 10, 11),
            ("isolation", 8, 26),
            ("drift", 15, 127),
        ]:
            name = f"{condition}-101009.json.gz"
            source = root / "policies" / name
            trial = load(root / "evaluation" / name)
            with tempfile.TemporaryDirectory() as folder:
                result = compare(source, population, pair, out=Path(folder))
                self.assertEqual(len(list(Path(folder).glob("*.jsonl"))), 4)
                self.assertEqual(
                    len((Path(folder) / "private-16.jsonl").read_text().splitlines()),
                    14,
                )
            for key, assay in (("shared", "coupled"), ("private", "isolated")):
                expected = torch.tensor(trial[assay][population])[:, pair]
                torch.testing.assert_close(expected, result[key])

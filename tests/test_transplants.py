import unittest
from dataclasses import replace

import torch

from alife.analysis.factorial import contrasts, levels, transplant
from alife.experiments.approach import Probe, Return
from alife.experiments.transplants import GROUPS, LEVELS, measures, probe_states
from alife.neural.navigation import Navigation, Navigator


class FactorTests(unittest.TestCase):
    def test_exact_contrasts(self):
        names = ("x", "y", "z")
        signs = torch.tensor(
            [[1 if s == "+" else -1 for s in row] for row in levels(names)]
        )
        a, b, c = signs.T
        data = (7 + 3 * a - 2 * b + 5 * b * c + 8 * a * b * c)[:, None].repeat(1, 3)
        terms = contrasts(data, names)
        self.assertEqual(len(terms), 7)
        self.assertEqual([terms[(k,)][0].item() for k in names], [6, -4, 0])
        self.assertTrue(terms[("y", "z")].eq(10).all())
        self.assertTrue(terms[names].eq(16).all())
        self.assertTrue(
            torch.equal(
                sum(v for k, v in terms.items() if len(k) % 2), data[0] - data[-1]
            )
        )

    def test_complete_partition_and_pairing(self):
        values = {"a": torch.arange(8), "b": torch.arange(8).view(8, 1)}
        groups = {"one": ("a",), "two": ("b",)}
        mixed = transplant(values, groups, "-+")
        self.assertEqual(mixed["a"].tolist(), [4, 5, 6, 7, 0, 1, 2, 3])
        self.assertEqual(mixed["b"].tolist(), values["b"].tolist())
        torch.testing.assert_close(transplant(mixed, groups, "-+"), values)
        for parts, code in [
            ({"one": ("b",)}, "+"),
            ({"one": ("a", "a", "b")}, "-"),
            (groups, "++-"),
        ]:
            with self.assertRaises(ValueError):
                transplant(values, parts, code)
        with self.assertRaises(ValueError):
            transplant({"a": torch.zeros(3)}, {"one": ("a",)}, "-")

    @torch.no_grad()
    def test_complementary_cells_match_explicit_swaps(self):
        torch.manual_seed(2146)
        model = Navigator(Navigation())
        probe = Probe(16, "cpu", seed=24337)
        past = probe.histories(model, delays=(0, 8))
        with self.assertRaises(ValueError):
            probe_states(probe, model, past[0])
        table, records = probe_states(probe, model, past[8])
        for k, stimulus in (("novel", Return(novel=True)), ("familiar", Return())):
            raw = torch.tensor(records[k])
            self.assertEqual(raw.shape, (16, 16))
            self.assertEqual(measures(raw), table[k]["contact"])
            for idx in (0, 4, 10, 15):
                branch = replace(
                    past[8], memory=transplant(past[8].memory, GROUPS, LEVELS[idx])
                )
                result = probe.run(model, branch, stimulus)
                self.assertTrue(torch.equal(result["contact"][0], raw[idx]))
                self.assertAlmostEqual(
                    result["radial"][0].mean().item(),
                    table[k]["radial"]["cells"][idx],
                    places=6,
                )

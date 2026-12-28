import unittest

import torch

from tools.founder_effects import bootstrap, diagnostics


class PedigreeTests(unittest.TestCase):
    def test_shared_world_indices_preserve_paired_cancellation(self):
        # Opposite differences in two policies on the same worlds.
        d = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]], dtype=torch.float64
        )
        draws = bootstrap(
            d,
            torch.ones_like(d, dtype=torch.bool),
            256,
            torch.Generator().manual_seed(21),
        )
        self.assertFalse(draws.any())

    def test_founder_gap_and_extinction(self):
        active = torch.tensor([[True, True, False], [True, False, True]])
        # Stable descendants all came from the highest-value founder.
        family = torch.zeros(2, 3, 9, dtype=torch.float64)
        family[..., 0] = -1.0
        family[..., -1] = 1.0
        labels = torch.arange(9, dtype=torch.float64).expand(3, -1)
        genomes = {"marker": labels.flip(-1), "memory_capacity": labels}
        actual = 7 * active.double()
        d = diagnostics(
            genomes,
            active,
            family,
            {"marker": -actual, "memory_capacity": actual},
            draws=96,
            boots=1,
        )
        self.assertEqual(d["matched_pairs"], [2, 2])
        self.assertEqual(d["traits"]["marker"]["founders"]["observed"], -8.0)
        self.assertEqual(d["traits"]["memory_capacity"]["expressed"], 7.0)
        self.assertEqual(d["traits"]["memory_capacity"]["transmission_gap"], -1.0)
        self.assertEqual(d["marker_reflection"]["observed"], -7.0)

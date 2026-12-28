import unittest

import torch

from alife.experiments.evaluate_origin import (
    BITS,
    aggregate,
    assays,
    exchange,
    factorial,
    measure,
)
from alife.experiments.origin import Design, founders


class OriginAssays(unittest.TestCase):
    def setUp(self):
        self.design = Design(worlds=3, population=8, generations=4)
        self.cfg, self.model, _ = self.design.setup("mixed")
        self.genes = founders(self.design, "mixed", 1033)
        self.snapshots = {
            "initial": self.genes,
            "coupled": self.genes,
            "within": exchange(self.genes, across=False),
            "across": exchange(self.genes, across=True),
        }

    def test_all_combinations_and_correct_alignment(self):
        self.assertEqual(len(set(BITS)), 32)
        d = factorial(3)
        torch.testing.assert_close(*d.first.chunk(2))
        torch.testing.assert_close(*d.offers.chunk(2))
        self.assertTrue(torch.equal(d.effect[:48], -d.effect[48:]))
        self.assertTrue((d.offers[..., 0] == -d.offers[..., 1]).all())
        self.assertTrue(d.first.abs().sum(-1).eq(1).all())
        self.assertTrue((d.first.mean(0) == 0).all())

    def test_exchange_permutation(self):
        for key, x in self.genes.items():
            a = self.snapshots["across"][key]
            b = self.snapshots["within"][key]
            torch.testing.assert_close(a[:, ::2], x[:, ::2])
            torch.testing.assert_close(b[:, ::2], x[:, ::2])
            torch.testing.assert_close(a[:, 1::2], x[:, 1::2].roll(1, 0))
            torch.testing.assert_close(b[:, 1::2], x[:, 1::2].roll(1, 1))

    def test_chunk_invariance_and_isolation(self):
        data = assays(self.model, self.cfg, self.snapshots, chunk=1)
        other = assays(self.model, self.cfg, self.snapshots, chunk=3)
        torch.testing.assert_close(data, other)
        self.assertTrue(torch.equal(data["initial"], data["coupled"]))
        measurements = measure(data, self.cfg, self.design)
        self.assertEqual(measurements["isolated"]["neighbor"], [0.5] * 3)
        for p, q in zip(
            measurements["coupled"]["neighbor"],
            measurements["opposite"]["neighbor"],
            strict=True,
        ):
            self.assertAlmostEqual(p + q, 1.0)
        scores = aggregate(
            [
                {"arm": arm, "seed": 1033, "trials": measurements}
                for arm in ("mixed", "siblings")
            ]
        )
        self.assertEqual(scores["siblings_minus_mixed"]["percentiles"], [0.0, 0.0])
        data["opposite"][0, 0, 0] ^= 2
        with self.assertRaises(ValueError):
            measure(data, self.cfg, self.design)

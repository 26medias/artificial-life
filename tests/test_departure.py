import unittest

import torch

from alife.analysis.departure import first_departure
from alife.neural.sites import categorical


class DepartureTest(unittest.TestCase):
    def test_nonstationary_mass_and_right_censoring(self):
        probabilities = torch.tensor(
            [[0.8, 0.2], [0.25, 0.75], [0.0, 1.0]], dtype=torch.double
        )
        result = first_departure(probabilities, torch.tensor(0))
        self.assertIsNone(result.first)
        torch.testing.assert_close(
            result.survival, torch.tensor([0.8, 0.2, 0.0], dtype=torch.double)
        )
        torch.testing.assert_close(
            result.mass, torch.tensor([0.2, 0.6, 0.2], dtype=torch.double)
        )
        torch.testing.assert_close(result.cumulative, result.mass.cumsum(0))
        never = first_departure(
            probabilities, torch.tensor(1), torch.tensor([0.9, 0.4, 0.0])
        )
        self.assertEqual(never.first, 4)
        self.assertAlmostEqual(float(never.survival[-1]), 0.15)

    def test_every_interval_including_exact_ties(self):
        p = torch.tensor([0.25, 0.5, 0.25]).expand(2, 3, 4, 3)
        u = torch.tensor([0.0, 0.25, 0.75, 0.9]).expand(2, 3, 4)
        ref = torch.arange(3)[:, None].expand(3, 4)
        result = first_departure(p, ref, u)
        expected = (categorical(p, u) == ref).long().cumprod(0).sum(0) + 1
        self.assertTrue(torch.equal(result.first, expected))
        self.assertTrue(torch.equal(result.stay[0, :, 0], p[0, 0, 0].double()))
        torch.testing.assert_close(
            result.mass.sum(0) + result.survival[-1], torch.ones_like(result.mass[0])
        )

    def test_rounding_remainder_and_absorbing_probabilities(self):
        p = torch.tensor([[1.0, 0.0, 0.0], [0.75, 0.25, 1e-7], [0.25, 0.5, 0.2499999]])
        result = first_departure(p, torch.tensor(2), torch.tensor([0.0, 0.99, 0.75]))
        self.assertEqual(result.stay.tolist(), [0.0, 0.0, 0.25])
        self.assertEqual(result.mass.tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(result.first, 1)
        self.assertEqual(first_departure(p, torch.tensor(0)).survival[0], 1.0)

    def test_reject_invalid_data(self):
        ref = torch.tensor([0])
        p = torch.tensor([[[0.5, 0.5]]])
        for bad in (
            p * 1.2,
            p * torch.nan,
            p.long(),
            p[:0],
            p[..., :1],
            p[:, 0],
            p - 1,
        ):
            with self.assertRaises(ValueError):
                first_departure(bad, ref)
        for index in (ref - 1, ref + 2, ref.float(), ref[0]):
            with self.assertRaises(ValueError):
                first_departure(p, index)
        for draws in (
            p,
            torch.ones(1, 1),
            torch.zeros(1, 1, dtype=torch.long),
            torch.full((1, 1), float("nan")),
        ):
            with self.assertRaises(ValueError):
                first_departure(p, ref, draws)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_departure(self):
        p = torch.tensor([0.125, 0.25, 0.625]).expand(4, 7, 3)
        ref = torch.arange(7) % 3
        u = torch.arange(28).view(4, 7) / 28
        cpu = first_departure(p, ref, u)
        gpu = first_departure(p.cuda(), ref.cuda(), u.cuda())
        self.assertTrue(torch.equal(gpu.first.cpu(), cpu.first))
        torch.testing.assert_close(gpu.mass.cpu(), cpu.mass)

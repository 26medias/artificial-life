import unittest

import torch

from alife.spatial import Box, Grid
from alife.spatial.transport import concentrations, impulse_response


class TracerTests(unittest.TestCase):
    def test_superposition_matches_explicit_transport(self):
        torch.manual_seed(7202)
        for d, periodic in ((2, False), (2, True), (3, False)):
            grid = Grid(Box((1.0,) * d, periodic), (6,) * d)
            x = torch.rand(4, 3, d, dtype=torch.float64)
            y = torch.rand(4, 5, d, dtype=torch.float64)
            emissions = torch.rand(6, 4, 3, 2, dtype=torch.float64)
            k = impulse_response(grid, x, y, 6, rate=0.1, decay=0.13)
            self.assertEqual(k.shape, (6, 4, 5, 3))
            field = x.new_zeros(4, *grid.shape, 2)
            for i, release in enumerate(emissions):
                field = grid.diffuse(grid.deposit(field, x, release), 0.1, 0.13)
                torch.testing.assert_close(
                    grid.sample(field, y),
                    concentrations(k, emissions[: i + 1]),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_first_arrival_and_no_cross_world_leakage(self):
        grid = Grid(Box((11.0, 11.0)), (11, 11))
        x = torch.tensor([[[3.5, 5.5], [6.5, 5.5]]])
        k = impulse_response(grid, x, x, 6, rate=0.19, decay=0.1)
        self.assertFalse(k[:2, 0, 0, 1].any())
        self.assertAlmostEqual(k[2, 0, 0, 1].item(), 0.19**3, places=7)
        emit = torch.zeros(5, 3, 2, 2)
        emit[1, 0, 0, 1] = 1.0
        sampled = concentrations(k, emit)
        self.assertFalse(sampled[1:].any())
        self.assertFalse(sampled[:, :, 0].any())
        self.assertTrue(sampled[0, :, 1].gt(0).all())
        with self.assertRaises(ValueError):
            concentrations(k[:2], emit)
        with self.assertRaises(ValueError):
            impulse_response(grid, x, x, 5, rate=0.25, decay=0.2)

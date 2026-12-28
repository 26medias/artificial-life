import math
import unittest

import torch

from alife.spatial import Box, Grid
from alife.spatial.transport import Plume, concentrations, impulse_response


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


class PlumeTests(unittest.TestCase):
    def check_plumes(self, device):
        for dim in (1, 2, 3):
            p = Plume(Box((12.0,) * dim, True), diffusivity=0.125, loss=0.15)
            x = torch.zeros(2, 3, 2, dim, device=device, dtype=torch.float64)
            y = x.new_zeros(2, 4, dim)
            x[0, 0, 1, 0] = 11.75  # distance .25 across the seam
            x[0, 2, 0, 0] = 2
            y[0, 1, 0] = 2
            y[0, 2, 0] = 5.99
            m = x.new_zeros(2, 3, 2, 2)
            m[0, 0, 0, 0] = 1.0
            m[0, 0, 1, 0] = 2.0
            m[0, 2, 0, 1] = 3.0
            z = p.sample(x, m, y)
            self.assertEqual(z.shape, (2, 4, 2))
            self.assertFalse(z[1].any())
            self.assertFalse(z[:, 2].any())
            self.assertAlmostEqual(
                z[0, 0, 0].item(),
                (1 + 2 * math.exp(-0.125))
                * math.exp(-0.15)
                / (math.pi * 0.5) ** (dim / 2),
                places=11,
            )
            self.assertAlmostEqual(
                z[0, 1, 1].item(),
                3 * math.exp(-0.45) / (math.pi * 1.5) ** (dim / 2),
                places=11,
            )
            torch.testing.assert_close(z, p.sample(x.flip(2), m.flip(2), y))
            torch.testing.assert_close(
                z,
                sum(
                    p.sample(x[:, :, i : i + 1], m[:, :, i : i + 1], y)
                    for i in range(2)
                ),
            )
            # A current carries each old release for its own age.
            flow = x.new_zeros(2, dim)
            flow[:, 0] = 0.25
            moved = x + flow[:, None, None, :] * x.new_tensor([1, 2, 3])[:, None, None]
            torch.testing.assert_close(
                p.sample(x, m, y, flow=flow), p.sample(moved, m, y)
            )
            torch.testing.assert_close(z[0], p.sample(x[0], m[0], y[0]))
            torch.testing.assert_close(
                z.unsqueeze(0), p.sample(x.unsqueeze(0), m.unsqueeze(0), y.unsqueeze(0))
            )

    def test_mixture_wrap_flow_and_age(self):
        self.check_plumes("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_plume_on_cuda(self):
        self.check_plumes("cuda")

    def test_plume_unsupported_geometry_and_shapes(self):
        for args in (
            (Box((10,)),),
            (Box((10,), True), 0.0),
            (Box((10,), True), 0.01, -1),
        ):
            with self.assertRaises(ValueError):
                Plume(*args)
        x = torch.zeros(2, 3, 2, 2)
        m = torch.ones(2, 3, 2, 1)
        y = torch.zeros(2, 4, 2)
        with self.assertRaises(ValueError):
            Plume(Box((1, 1), True)).sample(x, m, y)
        p = Plume(Box((10, 10), True))
        for a, b, c in (
            (x, m[:1], y),
            (x, m[:, :1], y),
            (x, m, y[:1]),
            (x, m, y.long()),
            (x[..., :1], m, y),
            (x[:, :0], m[:, :0], y),
        ):
            with self.assertRaises(ValueError):
                p.sample(a, b, c)
        with self.assertRaises(ValueError):
            p.sample(x, m, y, flow=torch.zeros(2))

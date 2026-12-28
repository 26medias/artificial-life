import unittest

import torch

from alife.spatial import Box, collide


class PairImpact(unittest.TestCase):
    def test_entry_and_final_distances_use_both_parts_of_the_tick(self):
        box = Box((8.0, 8.0), True)
        x = torch.tensor([[7.5, 2.0], [1.0, 1.0], [1.0, 1.0]])
        u = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        y = torch.tensor([[0.5, 2.0], [2.0, 2.0], [2.5, 1.0]])
        z = collide(
            box, x, u, y, torch.zeros_like(y), torch.full((3,), 0.5), inverse_second=0.5
        )
        torch.testing.assert_close(z.time, torch.tensor([0.5, torch.inf, 1.0]))
        torch.testing.assert_close(
            z.first.velocity[:, 0], torch.tensor([1 / 3, 1.0, 1 / 3])
        )
        torch.testing.assert_close(
            z.second.velocity[:, 0], torch.tensor([1 / 3, 0.0, 1 / 3])
        )
        torch.testing.assert_close(
            z.first.position[:, 0], torch.tensor([1 / 6, 2.0, 2.0])
        )
        torch.testing.assert_close(z.first.distance, torch.tensor([2 / 3, 1.0, 1.0]))
        torch.testing.assert_close(z.second.distance, torch.tensor([1 / 6, 0.0, 0.0]))

    def test_moving_apart_and_initial_overlap(self):
        box = Box((10.0,), True)
        x = torch.tensor([[1.0], [1.0], [2.0]])
        y = torch.tensor([[1.0], [1.5], [3.0]])
        u = torch.zeros_like(x)
        v = torch.tensor([[0.0], [0.3], [0.3]])
        z = collide(box, x, u, y, v, torch.ones(3))
        self.assertFalse(z.impulse.any())
        self.assertFalse(z.first.distance.any())
        torch.testing.assert_close(
            z.second.position - z.first.position, torch.tensor([[1.0], [1.3], [1.3]])
        )

    def test_fixed_body_and_elastic_limit(self):
        box = Box((6.0, 6.0), True)
        x = torch.tensor([2.0, 2.0])
        u = torch.tensor([1.0, 0.0])
        y = torch.tensor([2.6, 2.0])
        r = torch.tensor(0.5)
        z = collide(
            box, x, u, y, torch.zeros_like(u), r, inverse_second=0, restitution=1.0
        )
        torch.testing.assert_close(z.second.position, y)
        torch.testing.assert_close(z.first.velocity, -u)
        torch.testing.assert_close(z.first.position, torch.tensor([1.2, 2.0]))
        with self.assertRaises(ValueError):
            collide(box, x, u, y, u, r, inverse_first=0, inverse_second=0)
        with self.assertRaises(ValueError):
            collide(box, x, u, y, u, r, restitution=2)

    def check(self, device):
        rng = torch.Generator(device=device).manual_seed(176041)

        def sample():
            return torch.rand(
                512, 2, 3, dtype=torch.float64, device=device, generator=rng
            )

        box = Box((6.0, 6.0, 6.0), True)
        x = 3 + sample()
        y = x + torch.nn.functional.normalize(sample() - 0.5, dim=-1) * 0.65
        u = sample() - 0.5
        v = sample() - 0.5
        radius = x[..., 0] * 0 + 0.5
        for e in (0.0, 0.6, 1.0):
            out = collide(box, x, u, y, v, radius, inverse_second=0.25, restitution=e)
            a, b = out.first, out.second
            self.assertTrue(out.impulse.gt(0).any())
            self.assertTrue(
                (
                    box.displacement(b.position - a.position).norm(dim=-1)
                    >= radius - 1e-10
                ).all()
            )
            torch.testing.assert_close(a.velocity + 4 * b.velocity, u + 4 * v)
            torch.testing.assert_close(
                a.position + 4 * b.position, x + 4 * y + u + 4 * v
            )
            initial = (u**2 + 4 * v**2).sum(-1)
            final = (a.velocity**2 + 4 * b.velocity**2).sum(-1)
            self.assertTrue((final <= initial + 1e-10).all())
            if e == 1.0:
                torch.testing.assert_close(initial, final)
            reverse = collide(
                box, y, v, x, u, radius, inverse_first=0.25, restitution=e
            )
            torch.testing.assert_close(reverse.first.position, b.position)
            torch.testing.assert_close(reverse.first.velocity, b.velocity)
            torch.testing.assert_close(reverse.second.position, a.position)

    def test_glancing_impacts_in_a_volume(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA pair collisions")
    def test_cuda_glancing_impacts(self):
        self.check("cuda")

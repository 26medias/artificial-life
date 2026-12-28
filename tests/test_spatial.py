import math
import unittest

import torch

from alife.core import Population, RandomStream, State
from alife.spatial import Box, Grid, Surfaces, cast, circle, frame2d, sphere
from alife.spatial.sensors import Internal, Panorama, Receptors


def make_state():
    data = torch.tensor(
        [[[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]], [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]]
    )
    body = {
        "position": data,
        "velocity": torch.zeros_like(data),
        "radius": torch.tensor([[0.1, 0.2, 0.5], [0.1, 0.2, 0.5]]),
        "material": torch.tensor([[[1.0], [0.25], [0.8]], [[1.0], [0.25], [0.8]]]),
        "heading": torch.zeros(2, 3),
        "energy": torch.ones(2, 3),
    }
    ids = torch.tensor([[0, 1, 2], [0, -1, 2]])
    pop = Population(ids, ids - 1, ids * 0, ids * 0, {}, body, {}, torch.tensor([3, 3]))
    return State(0, 0, {"label": torch.ones_like(ids)}, {"one": pop})


class GeometryTests(unittest.TestCase):
    def test_occlusion_absence_and_hidden_labels(self):
        state = make_state()
        rng = RandomStream(1, "cpu")
        sensor = Panorama(Box((5.0, 4.0)), circle(4), 3.0, wall=torch.tensor([0.95]))
        observed = sensor(state, "one", rng)
        self.assertAlmostEqual(observed["material"][0, 0, 0, 0].item(), 0.25)
        self.assertAlmostEqual(observed["material"][1, 0, 0, 0].item(), 0.8)
        self.assertAlmostEqual(observed["proximity"][0, 0, 0].item(), 1 - 0.8 / 3)
        self.assertAlmostEqual(observed["material"][0, 0, 2, 0].item(), 0.95)
        state.fields["label"].zero_()
        b = state.groups["one"].body
        b["velocity"][0, 2, :] = 10
        b["material"][0, 2] = 0.02
        after = sensor(state, "one", rng)
        for key in observed:
            torch.testing.assert_close(observed[key][0, 0], after[key][0, 0])
        self.assertEqual(
            set(observed), {"motion", "material", "present", "touch", "proximity"}
        )

    def test_new_surface_without_class_or_id(self):
        state = make_state()
        pos = torch.tensor([[[1.0, 1.6]], [[1.0, 1.6]]])
        extra = Surfaces(
            pos,
            pos * 0.02,
            torch.full((2, 1), 0.15),
            torch.full((2, 1, 1), 0.612),
            torch.ones((2, 1), dtype=torch.bool),
        )
        sensor = Panorama(Box((5.0, 4.0)), circle(4), 2.0)
        before = sensor(state, "one", None)
        state.fields.update({"surfaces." + k: t for k, t in vars(extra).items()})
        after = sensor(state, "one", None)
        self.assertFalse(before["present"][0, 0, 1])
        self.assertAlmostEqual(after["material"][0, 0, 1, 0].item(), 0.612)
        torch.testing.assert_close(after["motion"][1, 0, 1], pos[1, 0] * 0.02)

    def test_rotational_covariance(self):
        state = make_state()
        b = state.groups["one"].body
        b["velocity"][0, 1, 1] = -0.1
        sensor = Panorama(Box((5.0, 5.0)), circle(8), 1.4)
        a = sensor(state, "one", None)
        b["heading"] += math.pi / 2
        rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        b["position"] = (b["position"] - 2.5) @ rotation + 2.5
        b["velocity"] = b["velocity"] @ rotation
        c = sensor(state, "one", None)
        for k in a:
            torch.testing.assert_close(a[k], c[k])

    def test_seam_and_chunks(self):
        s = make_state()
        b = s.groups["one"].body
        b["position"][:, 0, 0] = 4.85
        b["position"][:, 1, 0] = 0.25
        full = Panorama(Box((5.0, 4.0), True), circle(15), 1.5)
        partial = Panorama(Box((5.0, 4.0), True), circle(15), 1.5, chunk=1)
        a = full(s, "one", None)
        self.assertAlmostEqual(a["proximity"][0, 0, 0].item(), 1 - 0.2 / 1.5, places=5)
        self.assertFalse(a["present"][1, 0, 0])
        for k, v in partial(s, "one", None).items():
            torch.testing.assert_close(v, a[k])

    def test_three_dimensions(self):
        p = torch.tensor([[[1.0, 1.0, 1.0]]])
        q = p + torch.tensor([[[0.0, 0.0, 1.0]]])
        o = Surfaces(
            q,
            torch.zeros_like(p),
            torch.full((1, 1), 0.25),
            p,
            torch.ones((1, 1), dtype=torch.bool),
        )
        basis = torch.eye(3)[None, None, :, :]
        image = cast(
            Box((3.0, 3.0, 3.0)),
            o,
            p,
            torch.zeros_like(p),
            basis,
            torch.eye(3),
            torch.full((1, 1), 1.5),
        )
        torch.testing.assert_close(image.distance, torch.tensor([[[1.5, 1.5, 0.75]]]))
        torch.testing.assert_close(sphere(65).norm(dim=-1), torch.ones(65))
        self.assertTrue(image.present[0, 0, 2])

    def test_motion_at_missing_and_touch(self):
        s = make_state()
        s.groups["one"].body["velocity"][..., 0] = 0.25
        s.groups["one"].body["radius"][0, 0] = 0.85
        a = Panorama(Box((5.0, 4.0)), circle(4), 1.0)(s, "one", None)
        self.assertTrue(a["touch"][0, 0, 0])
        self.assertFalse(a["present"][0, 0, 1])
        self.assertFalse(a["motion"][0, 0, 1].any())

    def test_extreme_speed_reflection(self):
        box = Box((1.0, 2.0))
        x = torch.tensor([[0.1, 0.5], [0.25, 0.25], [0.5, 0.5]])
        v = torch.tensor([[4.2, -5.0], [0.75, -0.25], [-2.5, 3.5]])
        p, m = box.move(x, v)
        torch.testing.assert_close(
            p, torch.tensor([[0.3, 0.5], [1.0, 0.0], [0.0, 0.0]])
        )
        torch.testing.assert_close(
            m, torch.tensor([[4.2, 5.0], [-0.75, 0.25], [2.5, 3.5]])
        )
        rotation = frame2d(torch.tensor([0.0, math.pi / 2]))
        torch.testing.assert_close(
            rotation @ rotation.transpose(1, 2), torch.eye(2).expand(2, 2, 2)
        )


class FieldTests(unittest.TestCase):
    def test_mass_and_adjoint(self):
        torch.manual_seed(9)
        for dim in [1, 2, 3]:
            for periodic in [False, True]:
                grid = Grid(Box((1.0,) * dim, periodic), (4,) * dim)
                field = torch.rand((3, *grid.shape, 2))
                points = torch.rand(3, 11, 2, dim) * 1.5 - 0.2
                amounts = torch.rand(3, 11, 2, 2)
                distribution = grid.deposit(field * 0, points, amounts)
                torch.testing.assert_close(
                    distribution.flatten(1, -2).sum(1), amounts.sum((1, 2))
                )
                torch.testing.assert_close(
                    (field * distribution).sum(),
                    (grid.sample(field, points) * amounts).sum(),
                )
                diffused = grid.diffuse(field, 0.12, 0.1)
                torch.testing.assert_close(
                    diffused.flatten(1, -2).sum(1), 0.9 * field.flatten(1, -2).sum(1)
                )
                self.assertTrue((diffused >= 0).all())

    def test_ordered_deposits_match_serial_corners_and_preserve_gradients(self):
        for periodic in (True, False):
            for shape in ((1, 3), (4, 5)):
                grid = Grid(Box((1.0, 1.0), periodic), shape, ordered_deposits=True)
                for linear in (True, False):
                    points = torch.tensor(
                        [[[0.01, 0.02], [0.01, 0.02], [0.97, 0.99], [0.0, 0.0]]]
                    )
                    field = torch.rand(1, *shape, 3, requires_grad=True)
                    amount = torch.randn(1, 4, 3, requires_grad=True)
                    reference = Grid(grid.box, shape)
                    actual = grid.deposit(field, points, amount, linear=linear)
                    expected = reference.deposit(field, points, amount, linear=linear)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    gradients = torch.autograd.grad(
                        actual.square().sum(), (field, amount)
                    )
                    baseline = torch.autograd.grad(
                        expected.square().sum(), (field, amount)
                    )
                    torch.testing.assert_close(gradients, baseline)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_ordered_cuda_writes_are_replayable_with_collisions(self):
        for periodic in (True, False):
            grid = Grid(Box((1.0, 1.0), periodic), (5, 5), ordered_deposits=True)
            field = torch.rand(64, 5, 5, 2, device="cuda")
            points = torch.rand(64, 12, 2, device="cuda") * 0.01
            amount = torch.rand(64, 12, 2, device="cuda") * 0.05
            first = grid.deposit(field, points, amount)
            for _ in range(6):
                repeat = grid.deposit(field, points, amount)
                torch.testing.assert_close(first, repeat, atol=0, rtol=0)

    def test_competition_independent_of_order(self):
        grid = Grid(Box((4.0,)), (4,))
        supply = torch.tensor([[[1.0], [2.0], [0.0], [1.0]]])
        points = torch.tensor([[[0.2], [0.4], [1.3], [2.2]]])
        demand = torch.tensor([[[3.0], [1.0], [1.0], [1.0]]])
        stock, receipts = grid.share(supply, points, demand)
        torch.testing.assert_close(
            receipts, torch.tensor([[[0.75], [0.25], [1.0], [0.0]]])
        )
        torch.testing.assert_close(stock, torch.tensor([[[0.0], [1.0], [0.0], [1.0]]]))
        again, other = grid.share(supply, points.flip(1), demand.flip(1))
        torch.testing.assert_close(again, stock)
        torch.testing.assert_close(other, receipts.flip(1))

    def test_rotated_receptor(self):
        s = make_state()
        s.fields["signal"] = (
            torch.arange(16).reshape(1, 4, 4, 1).float().expand(2, 4, 4, 1)
        )
        s.groups["one"].body["heading"][1, 0] = math.pi / 2
        sensor = Receptors(
            Grid(Box((4.0, 4.0)), (4, 4)), "signal", torch.tensor([[0.5, 0.0]])
        )
        samples = sensor(s, "one", None)["samples"]
        torch.testing.assert_close(samples[:, 0, 0, 0], torch.tensor([4.5, 3.0]))
        self.assertEqual(list(Internal("energy")(s, "one", None)), ["energy"])
        with self.assertRaises(ValueError):
            Grid(Box((1.0, 1.0)), (2, 2)).diffuse(s.fields["signal"], 0.4)


if __name__ == "__main__":
    unittest.main()

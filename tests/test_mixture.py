import unittest
from dataclasses import replace

import torch

from alife.core import RandomStream
from alife.experiments.collective import simulation
from alife.experiments.group_mixture import contest, mixed_simulation
from alife.experiments.group_tests import Test as Profile
from alife.habitats.pursuit import AngularEye, Arena


class MixedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6)
        self.a = torch.randn(40)
        self.b = torch.randn(40)
        self.cfg = Arena()

    def test_occlusion_preserved(self):
        cfg = replace(self.cfg, count=2)
        sim = simulation(cfg, self.a[None])
        s = sim.start()
        b = s.groups["cohort"].body
        b["position"][0] = torch.tensor([[1.0, 1.0], [1.4, 1.0]])
        b["heading"].zero_()
        s.fields["surfaces.position"][0, 0] = torch.tensor([2.0, 1.0])

        def ray(mode):
            return AngularEye(cfg, mode)(s, "cohort", RandomStream(0, "cpu"))

        self.assertAlmostEqual(ray("intact")["material"][0, 0, 0].item(), 0.22)
        self.assertAlmostEqual(ray("transparent")["material"][0, 0, 0].item(), 0.86)
        self.assertFalse(ray("occluded")["present"][0, 0, 0])
        self.assertFalse(ray("occluded")["motion"][0, 0, 0].any())
        b["position"][0, 1, 1] = 1.5
        self.assertAlmostEqual(ray("occluded")["material"][0, 0, 0].item(), 0.86)

    def test_limits_match_pure_cohorts(self):
        for mode in ("transparent", "occluded"):
            for n in [0, self.cfg.count]:
                pure = simulation(
                    self.cfg,
                    (self.a if n else self.b)[None],
                    eye="intact" if n else mode,
                )
                combined = mixed_simulation(self.cfg, self.a, self.b, n, 5, mode)
                a = pure.start(8, seed=539)
                b = combined.start(8, seed=539)
                for _ in range(8):
                    x = pure(a)
                    y = combined(b)
                    torch.testing.assert_close(
                        x.records["cohort"].actions, y.records["cohort"].actions
                    )
                    torch.testing.assert_close(
                        x.state.groups["cohort"].body, y.state.groups["cohort"].body
                    )
                    a, b = x.state, y.state

    def test_random_assignment_does_not_mark_bodies(self):
        sim = mixed_simulation(self.cfg, self.a, self.b, 3, 5)
        s = sim.start(16, seed=35)
        pop = s.groups["cohort"]
        self.assertTrue(pop.genes["full"].sum(1).eq(3).all())
        self.assertTrue(pop.body["material"].eq(0.22).all())
        self.assertFalse(torch.equal(pop.genes["full"][0], pop.genes["full"][1]))
        x = contest(sim, Profile(worlds=16, steps=28, burn_in=10))
        self.assertAlmostEqual(x["visible"] - x["blind"], x["difference"], places=6)
        self.assertEqual(len(x["world_differences"]), 16)


if __name__ == "__main__":
    unittest.main()

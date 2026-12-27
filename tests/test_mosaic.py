import unittest

import torch

from alife.experiments.mosaic import KINDS, LIFE, Testbed, evaluate, mismatch, system
from alife.neural.sites import SiteBrain, SiteSpec
from alife.spatial import Box, Grid


class MosaicTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(771)
        self.brain = SiteBrain(SiteSpec())

    @torch.no_grad()
    def test_no_yield_or_clock_access(self):
        e = system(self.brain, "stride", Testbed())
        before = e.start(12, seed=451)
        inverted = before.clone()
        inverted.fields["yield"] = 1 - inverted.fields["yield"]
        first, second = e(before), e(inverted)
        a, b = [x.records["agents"] for x in (first, second)]
        self.assertEqual(set(a.observations), {"sites", "feedback"})
        torch.testing.assert_close(a.observations, b.observations)
        torch.testing.assert_close(a.actions, b.actions)
        torch.testing.assert_close(a.events["net"], -b.events["net"])
        torch.testing.assert_close(a.events["gain"], b.events["harm"])
        torch.testing.assert_close(
            first.state.groups["agents"].body["feedback"],
            second.state.groups["agents"].body["feedback"].flip(-1),
        )

    @torch.no_grad()
    def test_body_contact_and_motion(self):
        cfg = Testbed()
        for kind in KINDS:
            e = system(self.brain, kind, cfg, noise=0.0)
            state = e.start(15, seed=192)
            result = e(state)
            body = state.groups["agents"].body
            after = result.state.groups["agents"].body
            misses = mismatch(e, state, result)
            self.assertEqual(misses.shape, (15, cfg.initial))
            if kind == "inertia":
                self.assertGreater(misses.sum().item(), 0)
            else:
                self.assertFalse(misses.any())
            if kind == "rooted":
                torch.testing.assert_close(after["position"], body["position"])
                self.assertFalse(after["velocity"].any())
            else:
                torch.testing.assert_close(after["position"], after["contact"])
                self.assertTrue((after["velocity"].norm(dim=-1) > 0).all())
            self.assertTrue((after["feedback"].sum(-1) <= 1.00001).all())

    @torch.no_grad()
    def test_mass_energy_accounting_includes_unassimilated_stock(self):
        cfg = LIFE
        e = system(self.brain, "stride", cfg)
        e.debug = True
        state = e.start(7, seed=83003)
        deaths = 0
        for _ in range(145):
            surface = e.habitat.replenish(state.fields).flatten(1).sum(1)
            energy = state.groups["agents"].body["energy"].sum(1)
            step = e(state)
            r = step.records["agents"]
            out = step.state
            torch.testing.assert_close(
                r.events["gain"] + r.events["harm"], r.events["received"]
            )
            remaining = out.fields["stock"].flatten(1).sum(1)
            post = out.groups["agents"].body["energy"].sum(1)
            torch.testing.assert_close(
                surface + energy, remaining + post + r.events["lost"].sum(1)
            )
            deaths += r.died.sum().item()
            state = out
        self.assertGreater(deaths, 0)

    def test_no_sequential_side_effects(self):
        cfg = Testbed(steps=8, reversal=4)
        e = system(self.brain, "stride", cfg)
        original = {k: x.clone() for k, x in self.brain.state_dict().items()}
        a = evaluate(e, cfg, 5)
        b = evaluate(e, cfg, 5)
        self.assertEqual(a, b)
        torch.testing.assert_close(self.brain.state_dict(), original, atol=0, rtol=0)

    def test_cached_geometry_across_inference_and_gradient(self):
        box = Box((6.3, 7.4), True)
        grid = Grid(box, (6, 7))
        with torch.inference_mode():
            field = torch.rand(1, 6, 7, 2)
            grid.sample(field, torch.rand(1, 5, 2))
            box.size(field).zero_()
        p = torch.rand(1, 5, 2, requires_grad=True)
        x = grid.sample(torch.rand(1, 6, 7, 2), box.displacement(p))
        x.sum().backward()
        self.assertTrue(p.grad.isfinite().all())
        self.assertGreater(p.grad.abs().sum().item(), 0)
        torch.testing.assert_close(box.size(p), torch.tensor(box.lengths))


if __name__ == "__main__":
    unittest.main()

import unittest
from dataclasses import replace

import torch

from alife.analysis.neighbors import Travel, movement_totals
from alife.analysis.optics import recast_material
from alife.experiments import neighbors as n
from alife.spatial import Box


class TravelTests(unittest.TestCase):
    def setUp(self):
        self.rule = Travel(0.65, 0.1, 4, 4, 0.25, 0.8)
        self.box = Box((5.0, 5.0), True)
        self.uid = torch.arange(4).expand(4, 3, 4).clone()
        self.age = torch.full_like(self.uid, 8)
        self.v = (
            torch.tensor([[0.1, 0.0], [0.1, 0.0], [0.1, 0.0], [-0.1, 0.0]])
            .expand(4, 3, 4, 2)
            .clone()
        )
        x = torch.tensor([[4.85, 0.0], [0.05, 0.0], [0.25, 0.0], [3.0, 3.0]])
        self.x = (x + torch.arange(4)[:, None, None, None] * self.v) % 5

    def measure(self, rule=None, batch=2):
        return movement_totals(
            self.box, self.x, self.v, self.uid, self.age, rule or self.rule, batch=batch
        )

    def test_wrapping_trios_and_exact_conditional_null(self):
        totals = self.measure()
        torch.testing.assert_close(self.measure(batch=1), totals)
        for name, value in {
            "adults": 16,
            "pairs": 48,
            "near": 24,
            "local": 24,
            "aligned": 24,
            "permuted": 0,
            "trio_worlds": 1,
            "trio_windows": 1,
        }.items():
            self.assertEqual(totals[name].tolist(), [value] * 3)
        self.v[:, :, 3] = 0
        totals = self.measure()
        self.assertEqual(totals["movers"].tolist(), [12] * 3)
        self.assertEqual(totals["permuted"].tolist(), [24] * 3)
        self.assertEqual(totals["trio_windows"].tolist(), [1] * 3)

    def test_rest_birth_and_recycled_slots_do_not_count_as_travel(self):
        self.v[:, 0] = 0
        self.age[0, 1, 2] = 1
        self.uid[1, 2, 1] = 16
        result = self.measure()
        self.assertEqual(result["trio_windows"].tolist(), [0, 0, 0])
        self.assertEqual(result["pair_windows"].tolist(), [0, 1, 1])
        self.assertEqual(result["local"].tolist(), [0, 20, 24])
        self.assertEqual(result["near"].tolist(), [24, 20, 24])
        self.uid[:, :, 1:] = -1
        result = self.measure()
        self.assertEqual(result["has_peer"].sum(), 0)
        self.assertEqual(result["distance"].sum(), 0)
        self.assertEqual(result["near"].sum(), 0)
        self.assertEqual(result["permuted"].sum(), 0)

    def test_chain_is_not_a_trio_and_deviations_interrupt_windows(self):
        self.x[:, 0, 2, 0] += 0.4
        self.x[2, 1, 2] = torch.tensor([2.0, 2.0])
        self.v[:, 2, 2] = torch.tensor([0.0, 0.1])
        result = self.measure()
        self.assertEqual(result["trio_worlds"].sum(), 0)
        self.assertEqual(result["pair_windows"].tolist(), [1, 1, 1])
        # Sliding windows share ticks.
        result = self.measure(replace(self.rule, window=2, displacement=0.15))
        self.assertEqual(result["pair_windows"].tolist(), [3, 3, 3])
        self.assertEqual(result["trio_windows"].tolist(), [0, 1, 0])

    def test_individual_above_threshold_but_no_net_travel(self):
        self.v[2:] *= -1
        self.assertEqual(self.measure()["pair_windows"].sum(), 0)
        with self.assertRaises(ValueError):
            self.measure(replace(self.rule, window=5))
        with self.assertRaises(ValueError):
            replace(self.rule, cosine=1.1)
        with self.assertRaises(ValueError):
            self.measure(batch=0)

    def test_same_recycled_occupants_and_counts_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.uid[2:, 0, 1] = 17
        self.uid[:, 1, 3] = -1
        self.v[:, 2, 0] = 0
        gpu = movement_totals(
            self.box,
            self.x.cuda(),
            self.v.cuda(),
            self.uid.cuda(),
            self.age.cuda(),
            self.rule,
        )
        torch.testing.assert_close({k: v.cpu() for k, v in gpu.items()}, self.measure())


class OpticalTests(unittest.TestCase):
    def setUp(self):
        self.brain = n.r.read(n.ROOT, n.r.SEEDS[0], "visible")
        self.engine = n.r.build(self.brain, "visible")
        self.eye = self.engine.groups[n.GROUP].sensor

    def test_move_exactly_one_surface_for_one_viewer(self):
        state = self.engine.start(2, seed=91)
        state.fields["surfaces.active"].fill_(False)
        pop = state.groups[n.GROUP]
        b = pop.body
        b["position"].fill_(2.5)
        b["position"][:, :2] = torch.tensor([[4.9, 0.0], [0.2, 0.0]])
        b["material"][:, 1] = 0.9
        before = state.tensors(clone=True)
        original = self.eye(state, n.GROUP, None)["spectrum"]
        actual = recast_material(self.eye, state, n.GROUP)
        torch.testing.assert_close(original, actual, atol=0, rtol=0)
        target = torch.full_like(pop.uid, -1)
        target[0, 0] = 1
        location = torch.zeros_like(b["position"])
        location[0, 0] = torch.tensor([4.9, 0.3])
        image = recast_material(
            self.eye, state, n.GROUP, target=target, location=location
        )
        torch.testing.assert_close(image[1], original[1])
        torch.testing.assert_close(image[0, 1:], original[0, 1:])
        torch.testing.assert_close(image[0, 0, 16], original[0, 0, 0])
        self.assertAlmostEqual(float(image[0, 0, 16, 0]), 0.9, places=5)
        self.assertEqual(float(image[0, 0, 0].abs().max()), 0)
        torch.testing.assert_close(state.tensors(), before, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            recast_material(self.eye, state, n.GROUP, target=target)

    def test_nearest_uses_a_living_adult_and_shortest_displacement(self):
        pop = self.engine.start(seed=2).groups[n.GROUP]
        pop.age.fill_(27)
        pop.age[0, 2] = 1
        pos = pop.body["position"]
        pos.fill_(2.5)
        pos[0, :3] = torch.tensor([[4.75, 0.0], [0.1, 0.0], [4.7, 0.0]])
        old = replace(pop, body={**pop.body, "position": pos.clone()})
        old.body["position"][0, 1, 0] = 4.98
        valid, index, _, bearing, unit = n.nearest(pop, old)
        self.assertTrue(valid[0, 0])
        self.assertFalse(valid[0, 1])
        self.assertEqual(index[0, 0], 1)
        torch.testing.assert_close(unit[0, 0], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(unit[0, 0], bearing[0, 0])
        old = replace(old, uid=pop.uid + 1)
        self.assertFalse(n.nearest(pop, old)[0].any())

    def test_recasts_leave_the_trajectory_unchanged(self):
        design = n.Design(worlds=3, steps=50, seed=172001, stride=3)
        for optics in ("visible", "transparent"):
            actual = n.run(self.brain, optics, design.seed, design)
            direct = n.run(self.brain, optics, design.seed, design, probes=False)
            self.assertEqual(direct, {k: actual[k] for k in direct})
            row = n.inspect(actual, optics, design)
            self.assertGreater(row["totals"]["probes"], 0)
            self.assertEqual(row["totals"]["mismatch"], 0)
            if optics == "visible":
                self.assertGreater(row["metrics"]["tv"], 0)
            else:
                self.assertEqual(row["metrics"]["tv"], 0)
            for key in (
                "deaths",
                "unseen_change",
                "mismatch",
                "near",
                "extinct",
                "probes",
            ):
                with self.assertRaises(ValueError):
                    n.inspect({**actual, key: [99_999] * design.worlds}, optics, design)

    def test_uncertainty_uses_whole_follow_up_actors(self):
        fits = {
            seed: {
                arm: {
                    "metrics": {"excess": float((i if i else 50) * (arm == "visible"))}
                }
                for arm in n.ARMS
            }
            for i, seed in enumerate(n.r.SEEDS)
        }
        est = n.summary(fits, repeats=256)["main"]
        self.assertEqual(est["units"], 7)
        self.assertEqual(est["estimates"]["visibility"]["excess"]["mean"], 4)
        self.assertEqual(
            est["estimates"]["interaction"], est["estimates"]["visibility"]
        )
        del fits[n.r.SEEDS[0]]["alone"]
        with self.assertRaises(ValueError):
            n.summary(fits)

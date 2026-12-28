import itertools
import unittest

import torch

from alife.analysis.movement import connected_fraction, kinematics, over_time
from alife.experiments.collective import simulation, survival
from alife.experiments.group_tests import Test as Probe
from alife.experiments.group_tests import lethal, movement
from alife.habitats.pursuit import Arena
from alife.spatial import Box


class MovementTests(unittest.TestCase):
    def test_components_and_heading(self):
        pos = torch.tensor([[[0.1, 1.0], [3.93, 1.0], [2.0, 1.0], [2.0, 1.3]]])
        v = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]])
        s = kinematics(Box((4.0, 4.0), True), pos, v)
        metrics = over_time([s], v.mean(1))
        self.assertEqual(metrics["largest_component"].item(), 0.5)
        self.assertEqual(metrics["local_alignment"].item(), 1.0)
        self.assertAlmostEqual(metrics["local_excess"].item(), 4 / 3, places=6)
        self.assertEqual(metrics["translation"].item(), 0.0)
        self.assertEqual(metrics["polarization"].item(), 0.0)
        self.assertAlmostEqual(metrics["nearest_distance"].item(), 0.235, places=5)

    def test_periodic_overlap_thresholds(self):
        box = Box((5.0, 5.0), True)
        x = torch.tensor([[[0.1, 1.0], [4.92, 1.0], [2.0, 2.0], [2.195, 2.0]]])
        v = torch.ones_like(x)
        self.assertNotIn("overlap_1pct", kinematics(box, x, v))
        m = kinematics(box, x, v, diameter=0.21)
        self.assertEqual(m["overlap_1pct"].item(), 1.0)
        self.assertEqual(m["overlap_10pct"].item(), 0.5)

    def test_transitive_connectivity(self):
        distance = torch.arange(10)
        chain = (distance[None, :] - distance[:, None]).abs() <= 1
        broken = chain.clone()
        broken[4, 3] = broken[3, 4] = False
        torch.testing.assert_close(
            connected_fraction(torch.stack([chain, broken, torch.eye(10)])),
            torch.tensor([1.0, 0.6, 0.1]),
        )

    def test_shuffling_baseline_exact(self):
        pos = torch.tensor([[[1.0, 0.6], [1.0, 0.7], [2.0, 1.3], [2.0, 0.5]]]).expand(
            24, -1, -1
        )
        v = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.1, 0.3], [-1.0, -0.6]])
        permutations = torch.stack(
            [v[list(p)] for p in itertools.permutations(range(4))]
        )
        box = Box((3.0, 3.0))
        m = kinematics(box, pos, permutations)
        self.assertAlmostEqual(m["excess_sum"].mean().item(), 0.0, places=6)
        distant = kinematics(box, pos, permutations, radius=0.01)
        sparse = over_time([distant], permutations.mean(1))
        self.assertFalse(sparse["local_defined"].any())
        self.assertTrue(sparse["local_alignment"].isfinite().all())

    def test_circling_and_translation(self):
        b = Box((4.0, 4.0))
        pos = torch.rand((2, 12, 2))
        v = torch.zeros_like(pos)
        v[:, :, 1] = 0.2
        data = kinematics(b, pos, v)
        both = over_time([data, kinematics(b, pos, -v)], torch.zeros(2, 2))
        torch.testing.assert_close(both["polarization"], torch.ones(2))
        torch.testing.assert_close(both["translation"], torch.zeros(2))

    def test_held_out_metric_equals_training_score(self):
        cfg = Probe(worlds=6, steps=24, burn_in=12)
        sim = simulation(Arena(), torch.randn(1, 40))
        trained = survival(sim, cfg.seed, cfg.worlds, cfg.steps)
        logged = lethal(sim, cfg)
        torch.testing.assert_close(trained, logged["survival"])
        self.assertTrue((logged["attempts"] >= logged["captures"]).all())
        self.assertTrue((logged["survival"] >= logged["terminal"]).all())
        with self.assertRaises(ValueError):
            movement(sim, cfg)


if __name__ == "__main__":
    unittest.main()

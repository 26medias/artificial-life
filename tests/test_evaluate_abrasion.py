import copy
import unittest
from dataclasses import replace

import torch

from alife.analysis.abrasion import replay
from alife.experiments import abrasion as a
from alife.experiments import evaluate_abrasion as e


class PairedPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worlds = 128
        cls.search = replace(a.SEARCH, steps=50)
        cls.seed = 176005
        cls.weights = torch.zeros(50)
        # Start the disks close, with independent uniform bearings.
        cls.track = replace(a.TRACK, near=0.24, far=0.25, noise=0.0)
        cls.case = e.Condition("straight", cls.track)
        cls.data = e.observe(
            cls.case, cls.weights, "cpu", cls.seed, cls.worlds, cls.search
        )

    def test_straight_paths_reproduce_actual_smooth_intake(self):
        smooth = replace(self.case, track=replace(self.track, roughness=0.0))
        other = e.observe(
            smooth, self.weights, "cpu", self.seed, self.worlds, self.search
        )
        self.assertEqual(self.data["alone"], other["intake"])
        self.assertEqual(self.data["alone_stock"], other["stock"])
        self.assertEqual(self.data["alone_refill"], other["refill"])
        self.assertGreater(max(self.data["visits"]), 0)
        self.assertGreater(sum(self.data["intake"]), sum(self.data["alone"]))
        self.assertEqual(other["visits"], [0] * self.worlds)
        for k in ("displaced", "distance", "separation", "longest", "impulses"):
            self.assertEqual(self.data[k], other[k])
        e.inspect(other, smooth, self.worlds, self.search.steps)

    def test_analysis_leaves_closed_loop_unchanged(self):
        for case in e.CASES.values():
            w = 0.55 * torch.randn(
                1, 50, generator=torch.Generator().manual_seed(176080)
            )
            sim = a.build(
                w,
                track=case.track,
                contact=case.contact,
                visible=case.visible,
                fixed=case.fixed,
            )
            row = replay(sim, self.seed, self.worlds, 8)
            actual = a.harvest(sim, self.seed, self.worlds, 8)
            torch.testing.assert_close(row["intake"].float(), actual)
            values = {k: v.tolist() for k, v in row.items()}
            e.inspect(values, case, self.worlds, 8)

    def test_physical_contradictions_rejected(self):
        e.inspect(self.data, self.case, self.worlds, self.search.steps)
        for k, value in [
            ("separation", 0.1),
            ("alone_stock", 0),
            ("stock", 0),
            ("visits", self.search.steps),
            ("impulses", 0.5),
            ("displaced", float("inf")),
        ]:
            bad = copy.deepcopy(self.data)
            bad[k][0] = value
            with self.assertRaises(ValueError):
                e.inspect(bad, self.case, self.worlds, self.search.steps)
        with self.assertRaises(ValueError):
            e.inspect(self.data, e.CASES["fixed"], self.worlds, self.search.steps)

    def test_compare_two_policies_on_the_same_rough_disk(self):
        x = {
            s: {
                k: {"means": {"benefit": float(i if k == "rough" else 2)}}
                for k in e.CASES
            }
            for i, s in enumerate(a.SEEDS)
        }
        y = e.summarize(x, repeats=20)["intervals"]
        self.assertEqual(y["units"], 8)
        self.assertEqual(y["estimates"]["rough-smooth.benefit"]["mean"], [1.5])
        self.assertEqual(y["estimates"]["rough-smooth.benefit"]["positive"], [5])
        with self.assertRaises(ValueError):
            e.summarize({})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA surface replay")
    def test_cuda_path_accounting(self):
        sim = a.build(self.weights[None].cuda(), track=self.track)
        values = replay(sim, self.seed, self.worlds, self.search.steps)
        data = {k: v.tolist() for k, v in values.items()}
        e.inspect(data, self.case, self.worlds, self.search.steps)
        income = a.harvest(sim, self.seed, self.worlds, self.search.steps)
        torch.testing.assert_close(values["intake"].float(), income)

import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import mixed_travel as t


class CompetingTravel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path("results/pressures/policies")
        cls.seed = t.p.SEEDS[0]
        cls.weights, cls.targets, _ = t.e.controllers(cls.seed, cls.root)
        cls.life = t.s.Life(
            founders=6,
            capacity=10,
            mature=2,
            age_min=9,
            age_max=13,
            birth_at=1.35,
            transfer=0.76,
        )
        cls.design = t.s.Design(worlds=5, seed=179072, schedule=(2, 7, 15))
        cls.matches = t.matches(cls.life)

    def simulation(self, arm="adapted", stage="lethal", device="cpu"):
        return t.build(
            self.weights,
            self.targets["short"],
            self.matches[arm],
            stage,
            device=device,
            life=self.life,
        )

    def test_before_reproduction_matches_the_original_two_habitats(self):
        life = t.s.Life(capacity=14, mature=100)
        for arm, old in (("all_ordinary", "both"), ("all_adapted", "occluded")):
            sim = t.build(
                self.weights,
                self.targets["short"],
                t.matches(life)[arm],
                "lethal",
                life=life,
            )
            baseline = t.e.assemble(
                old, "short", self.weights, self.targets, t.e.BASE, "cpu"
            )
            x, y = [model.start(8, seed=self.design.seed) for model in (sim, baseline)]
            for _ in range(12):
                a, b = sim(x), baseline(y)
                x, y = a.state, b.state
                torch.testing.assert_close(x.fields, y.fields, rtol=0, atol=0)
                for group in ("cohort", "hunter"):
                    torch.testing.assert_close(
                        a.records[group].observations,
                        b.records[group].observations,
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        a.records[group].actions,
                        b.records[group].actions,
                        rtol=0,
                        atol=0,
                    )
                    self.assertTrue(
                        torch.equal(x.groups[group].alive, y.groups[group].alive)
                    )
                    for name, value in y.groups[group].body.items():
                        self.assertTrue(torch.equal(x.groups[group].body[name], value))

    def test_peer_threshold_preserves_the_pursuer_and_the_ground(self):
        sim = self.simulation("masked")
        other = self.simulation("swap_masked")
        state = sim.start(32, seed=98)
        reverse = other.start(32, seed=98)
        p, q = state.groups["cohort"], reverse.groups["cohort"]
        self.assertTrue((p.genes["label"] != q.genes["label"])[p.alive].all())
        self.assertTrue(torch.equal(p.genes["steering"], q.genes["steering"]))
        images = []
        for world, x in ((sim, state), (other, reverse)):
            image = world(x).records["cohort"].observations
            self.assertEqual(
                set(image),
                {"material", "motion", "touch", "present", "proximity", "samples"},
            )
            self.assertTrue((image["material"] > 0.5).any())
            images.append(image)
        a, b = images
        bright = (a["material"][..., 0] > 0.5) | (b["material"][..., 0] > 0.5)
        for key in ("material", "motion", "proximity", "present", "touch"):
            self.assertTrue(torch.equal(a[key][bright], b[key][bright]))
        self.assertTrue(torch.equal(a["samples"], b["samples"]))
        self.assertFalse(torch.equal(a["present"], b["present"]))

    def test_nearest_living_peer_across_the_boundary_and_isolation(self):
        sim = self.simulation()
        state = sim.start(1, seed=10)
        pop = state.groups["cohort"]
        pop.uid[0, 2:] = -1
        pop.body["position"][0, :3] = torch.tensor(
            [[0.1, 0.3], [3.9, 0.3], [0.11, 0.3]]
        )
        pop.body["heading"][0, :3] = torch.tensor([0.0, 0.0, torch.pi])
        close, aligned = t.neighbors(pop, sim.habitat.cfg.box)
        self.assertEqual(int(close.sum()), 2)
        self.assertEqual(int(aligned.sum()), 2)
        pop.body["heading"][0, 1] = torch.pi
        self.assertFalse(t.neighbors(pop, sim.habitat.cfg.box)[1].any())
        pop.uid[0, 1] = -1
        self.assertFalse(t.neighbors(pop, sim.habitat.cfg.box)[0].any())

    def test_budget_and_causes_with_a_surviving_hunter(self):
        for stage in t.STAGES:
            sim = self.simulation(stage=stage)
            data = t.measure(sim, self.design, 727)
            result = t.inspect(
                data, self.design, self.life, stage, self.matches["adapted"]
            )
            self.assertGreater(result["births"][-1], 0)
            self.assertGreater(result["expired"][-1], 0)
            self.assertLess(max(result["energy_error"]), 0.0002)
            with self.assertRaises(ValueError):
                broken = deepcopy(data)
                broken["events"][-1][0][0][1] += 1
                t.inspect(
                    broken, self.design, self.life, stage, self.matches["adapted"]
                )
            with self.assertRaises(ValueError):
                broken = deepcopy(data)
                broken["events"][-1][0][0][3] = 10**6
                t.inspect(
                    broken, self.design, self.life, stage, self.matches["adapted"]
                )

    def test_paired_runs_validate_labels_and_saved_parameters(self):
        design = replace(self.design, schedule=(2, 4))
        with tempfile.TemporaryDirectory() as name:
            opts = {
                "out": Path(name),
                "root": self.root,
                "seeds": [self.seed],
                "design": design,
                "life": self.life,
            }
            result = t.study(**opts)
            self.assertEqual(result, t.study(**opts, audit=True))
            self.assertEqual(result, t.study(**opts, reproduce=True))
            rows = {s: deepcopy(result[self.seed]) for s in t.p.SEEDS}
            summary = t.summarize(rows, design, repeats=12)
            self.assertEqual(summary["intervals"]["units"], 7)
            self.assertEqual(summary["later"], list(t.p.SEEDS[-3:]))
            for stage in t.STAGES:
                self.assertEqual(
                    summary["means"][stage + ".all_ordinary.share"], [1.0, 1.0]
                )
                self.assertEqual(
                    summary["means"][stage + ".all_adapted.share"], [0.0, 0.0]
                )
            path = Path(name) / f"lethal-swap_masked-{self.seed}.json.gz"
            bad = t.load(path)
            bad["results"]["founders"] = t.load(
                Path(name) / f"lethal-masked-{self.seed}.json.gz"
            )["results"]["founders"]
            t.save(path, bad)
            with self.assertRaises(ValueError):
                t.study(**opts, audit=True)
            bad["settings"]["near"] += 0.01
            t.save(path, bad)
            with self.assertRaises(ValueError):
                t.study(**opts, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_parent_and_contact_replay(self):
        sim = self.simulation(device="cuda")
        original = t.measure(sim, self.design, 725)
        self.assertEqual(original, t.measure(sim, self.design, 725))
        t.inspect(original, self.design, self.life, "lethal", self.matches["adapted"])

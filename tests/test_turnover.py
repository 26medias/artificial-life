import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import turnover as t


class LocalSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hunter = t.p.opponent(t.p.SEEDS[0])
        cls.life = replace(
            t.s.LIFE,
            founders=5,
            capacity=10,
            mature=2,
            age_min=7,
            age_max=10,
            birth_at=1.35,
            transfer=0.72,
        )
        cls.design = t.s.Design(4, 183009, (4, 8, 12))

    def simulation(self, inheritance="mutable", device="cpu"):
        return t.m.population(
            t.Steering(inheritance),
            self.hunter,
            "lethal",
            device=device,
            life=self.life,
        )

    def test_random_founders_matched_in_all_conditions(self):
        layout = Layout(64, 24, torch.device("cpu"))
        start = t.Steering().founders(layout, RandomStream(752, "cpu"))
        weights = start["steering"]
        self.assertEqual(weights.shape, (64, 24, 50))
        self.assertAlmostEqual(weights.mean().item(), 0, delta=0.01)
        self.assertAlmostEqual(weights.std().item(), 0.55, delta=0.01)
        self.assertTrue(start["sighted"].all())
        self.assertTrue(torch.equal(start["family"], torch.arange(24).expand(64, 24)))
        for variant in ("mutable", "standing", "redraw"):
            masked = t.Steering(variant, sighted=False).founders(
                layout, RandomStream(752, "cpu")
            )
            self.assertTrue(torch.equal(masked["steering"], weights))
            self.assertFalse(masked["sighted"].any())

    def test_only_steering_changes_with_inheritance(self):
        layout = Layout(64, 24, torch.device("cpu"))
        parents = t.Steering().founders(layout, RandomStream(951, "cpu"))
        for law in ("mutable", "standing", "redraw"):
            genes = t.Steering(law)
            child = genes.inherit(parents, RandomStream(952, "cpu"))
            self.assertTrue(torch.equal(child["family"], parents["family"]))
            self.assertTrue(torch.equal(child["sighted"], parents["sighted"]))
            w = child["steering"]
            self.assertLessEqual(float(w.abs().max()), 4)
            changed = (w != parents["steering"]).sum(-1).float()
            if law == "standing":
                self.assertEqual(float(changed.max()), 0)
            elif law == "mutable":
                self.assertAlmostEqual(float(changed.mean()), 1, delta=0.10)
                self.assertGreater(float((changed == 0).float().mean()), 0.30)
                delta = w - parents["steering"]
                self.assertAlmostEqual(
                    float(delta[delta != 0].std()), 0.18, delta=0.015
                )
            else:
                self.assertAlmostEqual(float(w.std()), 0.55, delta=0.01)
                other = genes.inherit(
                    {**parents, "steering": -parents["steering"]},
                    RandomStream(952, "cpu"),
                )
                self.assertTrue(torch.equal(w, other["steering"]))

    def test_lives_continue_when_the_table_changes(self):
        design = self.design
        sim = self.simulation()
        state = sim.start(design.worlds, seed=design.seed)
        history = list(t.rollout(sim, state, design.schedule, t.events, block=4))
        end, total = history[-1]
        self.assertGreater(total[:, 0].sum().item(), 0)
        self.assertGreater(total[:, 1].sum().item(), 0)
        self.assertEqual(total[:, 2].sum().item(), 0)
        past, first = history[0]
        final, last = list(t.rollout(sim, past, (12,), t.events, block=4))[0]
        self.assertTrue(torch.equal(final.groups[t.GROUP].uid, end.groups[t.GROUP].uid))
        self.assertTrue(
            torch.equal(
                final.groups[t.GROUP].genes["steering"],
                end.groups[t.GROUP].genes["steering"],
            )
        )
        self.assertTrue(torch.equal(first + last, total))
        with self.assertRaises(ValueError):
            list(t.rollout(sim, state, (3,), t.events, block=4))

    def test_cost_decision_includes_empty_worlds_and_uses_midpoint(self):
        design = t.s.Design(4, 183001, (128,))
        rows = {}
        for cost, births in (
            (0.036, [1, 10, 100, 200]),
            (0.018, [1, 56, 60, 90]),
            (0.024, [1, 12, 100, 120]),
        ):
            rows[cost] = t.inspect(
                {"size": [[0, 0, 22, 12]], "births": [births]}, design
            )
        self.assertEqual(rows[0.036]["median_births"], [55])
        self.assertEqual(rows[0.024]["occupied"], [0.5])
        self.assertEqual(t.choose(rows), 0.024)
        self.assertIsNone(t.choose({0.036: rows[0.036]}))
        with self.assertRaises(ValueError):
            t.inspect(
                {"size": [[0], [1]], "births": [[1], [2]]}, t.s.Design(1, 120, (32, 64))
            )

    def test_audit_and_replay_from_archived_calibration(self):
        with tempfile.TemporaryDirectory() as dest:
            root = Path(dest)
            options = {"design": self.design, "life": self.life, "block": 4}
            first = t.study(root, **options)
            self.assertEqual(t.study(root, **options, audit=True), first)
            self.assertEqual(t.study(root, **options, reproduce=True), first)
            path = root / "cost-0.030.json"
            saved = t.load(path)
            saved["settings"]["steering"]["spread"] = 1.0
            t.save(path, saved)
            with self.assertRaises(ValueError):
                t.study(root, **options, resume=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA segments")
    def test_same_births_and_newborn_networks_with_cuda_graphs(self):
        sim = self.simulation(device="cuda")
        start = sim.start(self.design.worlds, seed=self.design.seed)

        def history(capture):
            return list(
                t.rollout(
                    sim, start, self.design.schedule, t.events, block=4, capture=capture
                )
            )

        for (a, x), (b, y) in zip(history(0), history(4), strict=True):
            self.assertTrue(torch.equal(x, y))
            for k in a.groups[t.GROUP].genes:
                self.assertTrue(
                    torch.equal(a.groups[t.GROUP].genes[k], b.groups[t.GROUP].genes[k])
                )
            self.assertTrue(
                torch.equal(
                    a.groups[t.GROUP].body["position"],
                    b.groups[t.GROUP].body["position"],
                )
            )

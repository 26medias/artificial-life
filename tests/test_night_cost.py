import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.commands import CrossedMotor, movement_logits
from alife.experiments import night_cost as n

d = n.d


class Commands(unittest.TestCase):
    def test_preserves_probability_of_rest_and_conditional_direction(self):
        a = torch.tensor([[20.0, 18.0, -45.0], [-1.0, 0.8, 0.9], [10.0, 110.0, 15.0]])
        b = torch.tensor([[10.0, 103.0, 102.0], [1.0, 0.0, 0.9], [-2.0, 0.5, 1.0]])
        output = movement_logits(a, b)
        torch.testing.assert_close(output.softmax(-1)[:, 0], a.softmax(-1)[:, 0])
        torch.testing.assert_close(output[:, 1:].softmax(-1), b[:, 1:].softmax(-1))
        self.assertTrue(torch.equal(movement_logits(a, a), a))
        with self.assertRaises(ValueError):
            movement_logits(a, b[:, :2])
        with self.assertRaises(ValueError):
            CrossedMotor(None, None, component="unknown")

    @torch.inference_mode()
    def test_uncrossed_motor_replays_every_choice_and_body_exactly(self):
        models = d.actors(d.t.n.read(d.t.ROOT, d.SEEDS[0]))
        ordinary = d.build(models, d.comparisons()["mixed"])
        sim = n.Schedule(models, n.comparisons()["full"], n.DEFAULT.population)
        a = ordinary.start(3, seed=173003)
        b = sim.start(3, seed=173003)
        for _ in range(102):
            x, y = ordinary(a), sim(b)
            self.assertTrue(
                torch.equal(
                    x.records[d.GROUP].actions["motor"],
                    y.records[d.GROUP].actions["motor"],
                )
            )
            self.assertTrue(
                torch.equal(
                    x.records[d.GROUP].signals["logits"],
                    y.records[d.GROUP].signals["logits"],
                )
            )
            a, b = x.state, y.state
        torch.testing.assert_close(a.fields, b.fields, rtol=0, atol=0)
        left, right = a.groups[d.GROUP], b.groups[d.GROUP]
        torch.testing.assert_close(left.body, right.body, rtol=0, atol=0)
        self.assertTrue(torch.equal(left.uid, right.uid))
        for prefix, use in (
            ("a.", left.genes["variant"]),
            ("b.", ~left.genes["variant"]),
        ):
            for key, value in left.memory.items():
                torch.testing.assert_close(
                    value[use], right.memory[prefix + key][use], rtol=0, atol=0
                )

    @torch.inference_mode()
    def test_price_changes_after_day_and_recurs(self):
        models = d.actors(d.t.n.read(d.t.ROOT, d.SEEDS[0]))
        sim = n.Schedule(models, n.comparisons()["free"], n.DEFAULT.population)
        self.assertEqual(sim.night.habitat.cfg, replace(sim.day.habitat.cfg, cost=0))
        state = sim.start(4, seed=173003)
        for _ in range(d.LIGHT.day):
            state = sim(state).state
        free = sim(state)
        ordinary = sim.day(state)
        self.assertTrue(
            torch.equal(
                free.records[d.GROUP].actions["motor"],
                ordinary.records[d.GROUP].actions["motor"],
            )
        )
        diff = (
            ordinary.records[d.GROUP].events["spent"]
            - free.records[d.GROUP].events["spent"]
        )
        self.assertTrue((diff > 0).any())
        self.assertAlmostEqual(float(diff.max()), d.c.BASE.cost, places=5)
        dawn = replace(state, tick=d.LIGHT.period)
        self.assertTrue(
            torch.equal(
                sim(dawn).records[d.GROUP].events["spent"],
                sim.day(dawn).records[d.GROUP].events["spent"],
            )
        )

    def test_matched_assignments_and_audit(self):
        design = replace(n.DEFAULT, worlds=3, seed=173003, schedule=(48, 52))
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = {"design": design, "seeds": d.SEEDS[:1], "out": Path(tmp)}
            fits = n.study(**kwargs)
            self.assertEqual(fits, n.study(**kwargs, audit=True))
            for k, metrics in fits[d.SEEDS[0]]["metrics"].items():
                self.assertEqual(metrics["advantage"][0], 0)
                if k == "free":
                    self.assertEqual(metrics["night.first.move_cost_rate"], [0])
        with self.assertRaises(ValueError):
            n.combine({}, design)

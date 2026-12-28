import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from alife.experiments import pump_access as trial
from alife.experiments.exchange_learning import GROUP, Ecology


class CapabilityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = trial.Community(
            worlds=12,
            slots=6,
            ticks=48,
            interval=12,
            initial=3.8,
            lifetime=22,
            jitter=10,
            mature=1,
        )
        self.env = Ecology(basal=0.013, cost=0.006)

    @torch.inference_mode()
    def test_physical_gate_only(self):
        sim = trial.build(self.cfg, self.env, "first", debug=True)
        state = sim.start(self.cfg.worlds, seed=197)
        other = state.clone()
        genes = other.groups[GROUP].genes
        genes["pump"] = 1 - genes["pump"]
        a, b = (sim(s).records[GROUP] for s in (state, other))
        torch.testing.assert_close(a.observations, b.observations)
        torch.testing.assert_close(a.actions, b.actions)
        torch.testing.assert_close(a.signals, b.signals)
        torch.testing.assert_close(a.intents["velocity"], b.intents["velocity"])
        ready = state.groups[GROUP].genes["pump"]
        ask = a.actions["pump"]
        for row, enabled in ((a, ready), (b, 1 - ready)):
            u = row.intents
            torch.testing.assert_close(
                u["offer"], self.env.flux * (-ask).clamp_min(0) * enabled
            )
            torch.testing.assert_close(
                u["extract"], self.env.flux * ask.clamp_min(0) * enabled
            )
            torch.testing.assert_close(
                u["cost"],
                self.env.basal
                + self.env.work * u["effort"]
                + self.env.cost * ask.abs() * enabled,
            )

    def test_controls_and_rare_allocation(self):
        for a, b in (("rare", "common"), ("first", "second")):
            experiments = [
                trial.build(self.cfg, self.env, x, silent=True) for x in (a, b)
            ]
            pops = [s.start(20, seed=12).groups[GROUP] for s in experiments]
            self.assertTrue((pops[0].genes["pump"] + pops[1].genes["pump"]).eq(1).all())
            for pop, assignment in zip(pops, (a, b), strict=True):
                n = trial.Capability(assignment).count(self.cfg.slots)
                self.assertTrue(pop.genes["pump"].sum(1).eq(n).all())
            records = [
                trial.follow(self.cfg, self.env, x, "cpu", silent=True) for x in (a, b)
            ]
            for left, right in zip(
                records[0]["history"], records[1]["history"], strict=True
            ):
                self.assertEqual(left["size"], right["size"])
                self.assertEqual(left["births"], right["births"])
                self.assertEqual(left["deaths"], right["deaths"])
                self.assertTrue(
                    (torch.tensor(left["traits"]) + torch.tensor(right["traits"]))
                    .squeeze(-1)
                    .eq(torch.tensor(left["size"]))
                    .all()
                )

    @torch.inference_mode()
    def test_uniform_pump_allows_movement_learning_and_resets_offspring(self):
        sim = trial.build(self.cfg, self.env, "all", movement_only=True)
        state = sim.start(self.cfg.worlds, seed=11)
        learned = born = 0
        for _ in range(self.cfg.ticks):
            step = sim(state)
            record = step.records[GROUP]
            p = record.signals["pump_probability"][record.uid >= 0]
            torch.testing.assert_close(p, torch.full_like(p, 1 / 3))
            state = step.state
            population = state.groups[GROUP]
            memory = population.memory
            parts = sim.groups[GROUP].controller.policy.parts(memory["actor"])
            self.assertFalse(parts["pump"].any())
            learned += int(parts["motor"].ne(0).any())
            born += int(record.newborn.sum())
            for value in memory.values():
                self.assertFalse(value[record.newborn].any())
            self.assertTrue(population.genes["pump"][population.alive].eq(1).all())
        self.assertGreater(born, 0)
        self.assertGreater(learned, 0)

    def test_age_report_includes_every_terminal_step(self):
        cfg = replace(
            self.cfg,
            ticks=308,
            lifetime=280,
            jitter=0,
            threshold=3.9999,
            initial=2.7,
            mature=512,
        )
        case = trial.Condition(0.013, 0.006, "none")
        raw = trial.assay(cfg, case, "cpu")
        census, _, totals = trial.check(cfg, case, raw)
        self.assertFalse(census.survived.any())
        self.assertEqual(totals[1::2].sum(), 0)
        self.assertTrue(totals[::2, 0].gt(0).all())
        self.assertEqual(
            totals[::2, trial.MEASURES.index("death")].sum(), cfg.worlds * cfg.slots
        )
        for key in ("give", "take", "paid", "birth", "expense"):
            altered = deepcopy(raw)
            altered["exposure"][0][trial.MEASURES.index(key)] += 1
            with self.assertRaises(ValueError):
                trial.check(cfg, case, altered)

    def test_settings_and_inheritance_checks(self):
        self.assertEqual(len({c.label for c in trial.settings()}), 52)
        case = trial.Condition(0.016, 0.004, "rare")
        raw = trial.assay(self.cfg, case, "cpu")
        trial.check(self.cfg, case, raw)
        raw["change"][0][0][2] = 0.05
        with self.assertRaises(ValueError):
            trial.check(self.cfg, case, raw)
        with self.assertRaises(ValueError):
            trial.Capability("role")
        with self.assertRaises(ValueError):
            replace(self.cfg, slots=7)

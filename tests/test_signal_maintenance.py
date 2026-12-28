import unittest
from dataclasses import replace

import torch

from alife.core import RandomStream
from alife.experiments.evaluate_signaling import by_role, paired
from alife.experiments.maintenance import (
    CONDITIONS,
    SETTING,
    SIBLING,
    STARTING,
    Design,
    advantage,
    mean_field,
    observe,
    resources,
    returns,
    selection,
    validate,
)
from alife.experiments.signaling import conditions
from alife.learning.signaling import ClearingCourse
from alife.neural.traces import TraceBrain, TraceSpec


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(254)
        cls.design = Design(worlds=48, generations=32, replicates=16, population=16)
        cls.brain = TraceBrain(TraceSpec())
        cls.bank = observe(cls.brain, cls.design)

    @torch.no_grad()
    def test_direct_encounter_agrees_with_joint_resource_lookup(self):
        design = self.design
        cfg, _ = conditions()[SETTING]
        plan, draws = paired(cfg, design.worlds, "cpu", seed=design.trial_seed)
        rng = RandomStream(13, "cpu")
        assigned = rng.uniform(design.worlds * 2, 2) < 0.5
        by_exposure = by_role(assigned, plan.first).flatten(0, 1)
        gates = 2 * by_exposure[:, 0].long() + by_exposure[:, 1].long()
        for cost, isolated, _ in set(CONDITIONS.values()):
            direct = ClearingCourse(replace(cfg, cost=cost), "cpu").run(
                self.brain, plan, draws, isolated=isolated, emit=assigned
            )
            accounts = by_role(STARTING + direct.body["balance"], plan.first).flatten(
                0, 1
            )
            weight = resources(self.bank[int(isolated)], cost)
            retrieved = weight[gates, torch.arange(len(gates))]
            torch.testing.assert_close(
                retrieved, accounts.double(), rtol=1e-5, atol=1e-6
            )

    def test_population_absorption_and_drift(self):
        cases, history = selection(self.bank, self.design)
        self.assertEqual(len(cases), len(CONDITIONS) * len(SIBLING))
        self.assertTrue((history[:, 0] == 8).all())
        fixed = (history[:, :-1] == 16) | (history[:, :-1] == 0)
        self.assertTrue(fixed.any())
        self.assertTrue((history[:, :-1][fixed] == history[:, 1:][fixed]).all())
        for row in cases:
            if row["neutral"]:
                self.assertEqual(row["mean_field"], [0.5] * 33)
        _, again = selection(self.bank, self.design)
        torch.testing.assert_close(history, again)

    def test_subset_retains_exact_draws(self):
        labels = (("paid", 0.1), ("neutral", 0.0), ("free", 0.1))
        cases, history = selection(self.bank, self.design)
        partial, counts = selection(self.bank, self.design, treatments=labels)
        for row, label, actual in zip(partial, labels, counts, strict=True):
            self.assertEqual((row["treatment"], row["r"]), label)
            self.assertTrue(torch.equal(actual, history[cases.index(row)]))
        with self.assertRaises(ValueError):
            selection(self.bank, self.design, treatments=[("unknown", 0.1)])

    def test_joint_payoff_and_sibling_criterion(self):
        # Each carrier pays .1. Every exposed carrier gives its partner 1.
        payoffs = torch.tensor([[[3.0, 3.0]], [[3.0, 2.9]], [[2.9, 4.0]], [[2.9, 3.9]]])
        w = returns(payoffs)
        torch.testing.assert_close(
            w,
            torch.tensor([[3.0, 3.5], [2.9, 3.4]], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        for p in (0, 0.2, 0.5, 0.9, 1):
            for r in (0, 0.1, 0.2, 0.8, 1):
                a, b = advantage(w, r, p)
                self.assertAlmostEqual(float(a - b), 0.5 * r - 0.1, places=5)
        self.assertLess(mean_field(w, 0.0, 25)[-1], 0.5)
        self.assertGreater(mean_field(w, 1.0, 25)[-1], 0.5)

    def test_reject_false_emissions_and_unpaired_signs(self):
        table = self.bank.clone()
        table[0, 0, 0, 0, 2] = 1
        with self.assertRaises(ValueError):
            validate(table, self.design)
        table = self.bank.clone()
        table[1, 3, 1, 1, 0] = 1
        with self.assertRaises(ValueError):
            validate(table, self.design)
        with self.assertRaises(ValueError):
            Design(population=15)


if __name__ == "__main__":
    unittest.main()

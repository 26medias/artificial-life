import unittest
from dataclasses import replace

import torch

from alife.experiments import consolidation as training
from alife.experiments import gate_selection as exp
from alife.experiments import learning_ecology as ecology
from alife.experiments.motor_learning import GROUP


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(
            exp.BASE,
            worlds=10,
            slots=6,
            ticks=60,
            initial=3.6,
            maturity=3,
            lifetime=22,
            jitter=8,
        )
        self.brain = training.initialize("leaky", 1199)
        self.case = exp.Case("changing", "ordinary", "first")

    @torch.inference_mode()
    def test_gene_only_changes_the_retention_readout(self):
        sim = exp.build(self.cfg, self.case, self.brain, debug=True)
        state = sim.start(self.cfg.worlds, seed=self.cfg.seed)
        changed = state.clone()
        changed.groups[GROUP].genes["expression"] = (
            1 - state.groups[GROUP].genes["expression"]
        )
        a, b = sim(state), sim(changed)
        left, right = a.records[GROUP], b.records[GROUP]
        torch.testing.assert_close(left.observations, right.observations)
        torch.testing.assert_close(left.actions, right.actions)
        torch.testing.assert_close(
            a.state.groups[GROUP].body, b.state.groups[GROUP].body
        )
        torch.testing.assert_close(
            a.state.groups[GROUP].memory, b.state.groups[GROUP].memory
        )
        for key in ("pool", "drive", "proposed", "embedding", "error"):
            torch.testing.assert_close(left.signals[key], right.signals[key])
        active = state.groups[GROUP].genes["expression"].bool()
        for record, mask in ((left, active), (right, ~active)):
            kept = record.signals["retention"]
            self.assertTrue(kept[~mask].eq(0.99).all())
            torch.testing.assert_close(kept[mask], record.signals["proposed"][mask])

    @torch.inference_mode()
    def test_constant_expression_matches_unregulated_controller_through_births(self):
        cfg = self.cfg
        for account in (False, True):
            plain = ecology.build(cfg, 1 / 128, allocation=account, express=False)
            case = replace(
                self.case,
                assignment="none",
                rule="accounted" if account else "ordinary",
            )
            expr = exp.build(cfg, case, self.brain)
            x, y = [sim.start(cfg.worlds, seed=49) for sim in (plain, expr)]
            n = 0
            for _ in range(32):
                a, b = plain(x), expr(y)
                x, y = a.state, b.state
                torch.testing.assert_close(
                    x.groups[GROUP].body, y.groups[GROUP].body, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    a.records[GROUP].actions, b.records[GROUP].actions
                )
                born = b.records[GROUP].newborn
                n += int(born.sum())
                for v in y.groups[GROUP].memory.values():
                    self.assertFalse(v[born].any())
            self.assertGreater(n, 0)

    def test_silent_competition_cancels_with_complementary_founders(self):
        results = []
        for assignment in exp.ASSIGN:
            case = replace(self.case, assignment=assignment)
            data = exp.follow(self.cfg, case, self.brain, "cpu", silent=True)
            stat = exp.verify(data, self.cfg, case)
            self.assertGreater(stat["births"], 0)
            results.append((data, stat))
        (a, u), (b, v) = results
        self.assertEqual(u["margin"], -v["margin"])
        for left, right in zip(a["history"], b["history"], strict=True):
            self.assertEqual(left["size"], right["size"])
            torch.testing.assert_close(
                torch.tensor(left["traits"]) + torch.tensor(right["traits"]),
                torch.tensor(right["size"]).float().unsqueeze(-1),
            )

    def test_no_resurrection_or_invented_traits(self):
        cfg = replace(self.cfg, ticks=200, lifetime=1, jitter=0)
        data = exp.follow(cfg, self.case, self.brain, "cpu")
        stats = exp.verify(data, cfg, self.case)
        self.assertEqual(stats["margin"], 0)
        self.assertEqual(stats["expression"], 0.5)
        self.assertEqual(stats["survival"], 0)
        data["last"]["values"][0][0][0] = 0.5
        with self.assertRaises(ValueError):
            exp.verify(data, cfg, self.case)
        modes = list(exp.settings())
        self.assertEqual(len({c.name for c in modes}), 32)
        with self.assertRaises(ValueError):
            exp.Expression("first").count(7)

import unittest
from dataclasses import replace

import torch

from alife.analysis import cohorts
from alife.experiments import evaluate_learning_ecology as ev
from alife.experiments import learning_ecology as exp
from alife.experiments.motor_learning import GROUP


class LearningEcologyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = exp.Community(worlds=6, slots=6, ticks=36)

    @torch.inference_mode()
    def test_accident_only_changes_next_mount(self):
        a, b = [exp.build(self.cfg, p, debug=True) for p in (0.0, 1.0)]
        state = a.start(6, seed=29)
        one, two = a(state), b(state)
        r1, r2 = one.records[GROUP], two.records[GROUP]
        self.assertFalse(r1.events["change"].any())
        self.assertTrue(r2.events["change"].all())
        self.assertFalse(
            {"mount", "change", "lifespan", "allocation"} & r1.observations.keys()
        )
        torch.testing.assert_close(r1.observations, r2.observations)
        torch.testing.assert_close(r1.actions, r2.actions)
        left, right = one.state.groups[GROUP], two.state.groups[GROUP]
        torch.testing.assert_close(left.memory, right.memory)
        for k, v in left.body.items():
            expected = (v + 4) % 8 if k == "mount" else v
            torch.testing.assert_close(right.body[k], expected)
        self.assertGreater(len(left.body["lifespan"].unique()), 1)
        self.assertTrue(
            (left.body["lifespan"] - self.cfg.lifetime).abs().max() <= self.cfg.jitter
        )

    @torch.inference_mode()
    def test_only_successful_parents_pay_or_sense_a_transfer(self):
        cfg = replace(self.cfg, initial=3.8, maturity=1, mutation=0)
        plain, sense = [
            exp.build(cfg, 0, allocation=x, debug=True) for x in (False, True)
        ]
        state = plain.start(6, seed=19)
        # Just one slot becomes free. All the surviving adults bid.
        prior = state.groups[GROUP]
        prior.body["lifespan"][:, 0] = 1
        step = plain(state)
        pop = step.state.groups[GROUP]
        rec = step.records[GROUP]
        self.assertTrue(rec.reproduced.sum(1).eq(1).all())
        self.assertTrue(rec.newborn[:, 0].all())
        torch.testing.assert_close(
            pop.body["allocation"], cfg.transfer * rec.reproduced
        )
        self.assertTrue(pop.body["energy"][rec.newborn].eq(cfg.transfer).all())
        for key in pop.memory:
            self.assertFalse(pop.memory[key][rec.newborn].any())
        for key in exp.LOCI:
            torch.testing.assert_close(
                pop.genes[key][rec.newborn], prior.genes[key][rec.reproduced]
            )
        new_stock = step.state.fields["stock"].flatten(1).sum(1)
        opening = plain.habitat.replenish(state.fields).flatten(1).sum(1)
        torch.testing.assert_close(
            opening + prior.body["energy"].sum(1),
            new_stock + pop.body["energy"].sum(1) + rec.events["lost"].sum(1),
        )
        p, a = plain(step.state), sense(step.state)
        left, right = p.records[GROUP], a.records[GROUP]
        torch.testing.assert_close(
            right.observations["allocation"], pop.body["allocation"]
        )
        torch.testing.assert_close(
            right.signals["error"] - left.signals["error"],
            rec.reproduced * (cfg.transfer / 0.05),
        )
        self.assertFalse(p.state.groups[GROUP].body["allocation"].any())

    @torch.inference_mode()
    def test_silent_gene_and_marker_do_not_change_policy(self):
        sim = exp.build(self.cfg, 0.1, express=False, debug=True)
        x = sim.start(5, seed=31)
        y = x.clone()
        for k in exp.LOCI:
            y.groups[GROUP].genes[k].fill_(1.0)
        for _ in range(15):
            x, y = sim(x).state, sim(y).state
            torch.testing.assert_close(x.groups[GROUP].memory, y.groups[GROUP].memory)
            torch.testing.assert_close(x.groups[GROUP].body, y.groups[GROUP].body)

    def test_archive_at_extinction_and_failure_on_damaged_history(self):
        cfg = replace(self.cfg, lifetime=12, jitter=0)
        setting = exp.Condition(128)
        data = exp.evolve(cfg, setting, "cpu")
        census = exp.audit(data, setting, cfg)
        self.assertFalse(census.survived.any())
        self.assertTrue((census.day == 11).all())
        self.assertIsNone(census.summary(exp.LOCI)["living_retention"])
        self.assertAlmostEqual(float(census.average.mean()), exp.MEAN, places=6)
        data["history"][-1]["deaths"][2] -= 1
        with self.assertRaises(ValueError):
            exp.audit(data, setting, cfg)

    def test_competitors_start_fresh_and_silent_origin_counts_reverse(self):
        cfg = replace(
            self.cfg, lifetime=12, jitter=4, initial=3.8, maturity=1, mutation=0
        )
        banks = {}
        for gap in ev.HAZARDS.values():
            setting = exp.Condition(gap)
            run = exp.evolve(cfg, setting, "cpu")
            banks[setting] = exp.audit(run, setting, cfg)
        case = exp.Condition(128, express=False)
        scores = []
        first = ev.assign(banks, cfg.slots, False)
        for reverse in (False, True):
            genes = ev.assign(banks, cfg.slots, reverse)
            torch.testing.assert_close(
                genes, first.roll(cfg.slots // 2 if reverse else 0, 1)
            )
            raw = ev.compete(cfg, genes, case, "cpu", reverse)
            census, score = ev.verify(raw, cfg, genes, case, reverse)
            self.assertFalse(census.change[..., 2].any())
            self.assertGreater(int(census.births.sum()), 0)
            scores.append(score)
            with self.assertRaises(ValueError):
                ev.verify(raw, cfg, genes, case, not reverse)
        torch.testing.assert_close(scores[0], -scores[1], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            ev.assign(banks, 5, True)

    def test_sample_occupied_slots_by_quantile(self):
        live = torch.tensor([[False, True, False, True], [False, True, False, False]])
        genes = torch.tensor([[0, 13, 0, 14], [0, 4, 0, 0]])
        draws = torch.tensor([[0.001, 0.5, 0.25], [0.0, 0.6, 0.999]])
        sample = cohorts.sample(live, genes, draws)
        self.assertEqual(sample.tolist(), [[13, 14, 13], [4, 4, 4]])
        with self.assertRaises(ValueError):
            cohorts.sample(live, genes, draws + 1)


if __name__ == "__main__":
    unittest.main()

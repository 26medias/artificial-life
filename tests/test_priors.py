import unittest

import torch

from alife.core import Layout, RandomStream
from alife.experiments.approach import History, Probe, Return
from alife.experiments.priors import LAWS, ORDERS, Evidence
from alife.habitats.encounters import Passage, assignments, plan
from alife.neural.navigation import Navigation, Navigator


class AssignmentTests(unittest.TestCase):
    def test_conditional_probabilities(self):
        for law, after_good, after_bad in zip(
            LAWS, [1 / 3, 0.5, 0.68], [2 / 3, 0.5, 0.32], strict=True
        ):
            rng = RandomStream(257711, "cpu")

            def draws(key, *dims, rng=rng):
                return rng.fork(key).uniform(100000, *dims)

            good = assignments(Passage(prior=law), draws)
            self.assertAlmostEqual(good.float().mean().item(), 0.5, delta=0.01)
            self.assertAlmostEqual(
                good[good[:, 0], 1].float().mean().item(), after_good, delta=0.01
            )
            self.assertAlmostEqual(
                good[~good[:, 0], 1].float().mean().item(), after_bad, delta=0.01
            )

    def test_only_plan_consequences_differ(self):
        rows = [
            plan(
                Passage(prior=k),
                Layout(48, 1, torch.device("cpu")),
                RandomStream(6225, "cpu"),
            )
            for k in LAWS
        ]
        for key in rows[0]:
            if key == "plan.good":
                self.assertFalse(torch.equal(rows[0][key], rows[1][key]))
            else:
                for row in rows[1:]:
                    torch.testing.assert_close(row[key], rows[0][key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            Passage(prior="clustered", unpredictable=True)

    def test_all_six_orders_have_correct_unique_counts(self):
        p = Probe(12, "cpu")
        e = Evidence(p)
        history = History(0, *p.course.initial(p.data), {})
        self.assertEqual(len(set(ORDERS)), 6)
        for order in ORDERS:
            stages = [e.encounter(history, order, k).fields for k in range(4)]
            for i, x in enumerate(stages):
                self.assertTrue(x["positive"].eq(order[i] == "+").all())
            spectra = torch.stack([x["contact_spectrum"][:, 0] for x in stages], 1)
            for world in range(24):
                pos = spectra[world, [k == "+" for k in order]]
                neg = spectra[world, [k == "-" for k in order]]
                self.assertEqual(len(torch.unique(spectra[world], dim=0)), 3)
                self.assertEqual(torch.equal(pos[0], pos[1]), world < 12)
                self.assertEqual(torch.equal(neg[0], neg[1]), world >= 12)

    def test_matched_bodies_and_test_frame(self):
        p = Probe(12, "cpu")
        e = Evidence(p)
        m = Navigator(Navigation())
        for order in ORDERS:
            past = e.condition(m, order)
            self.assertEqual(past.tick, 32)
            self.assertFalse(past.body["balance"].any())
            image = p.course.eye.observe(
                p.returning(past, Return(novel=True)), past.body
            )
            for value in image.values():
                torch.testing.assert_close(value[:12], value[12:])

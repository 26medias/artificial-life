import unittest

import torch

from alife.experiments.approach import Probe, Return, summarize
from alife.experiments.evaluate_navigation import (
    free,
    ledger_metrics,
)
from alife.experiments.evaluate_navigation import test_batch as shared_batch
from alife.habitats.encounters import Passage
from alife.learning.encounters import Course
from alife.neural.navigation import Navigation, Navigator


class PairedEncounters(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        self.model = Navigator(Navigation())
        self.test = Probe(48, "cpu", seed=11)

    def test_pairing_and_history(self):
        probe = self.test
        h = probe.histories(self.model, delays=(0, 8))
        post = h[0]
        self.assertTrue(post.body["feedback"][:48, ..., 0].eq(1).all())
        self.assertTrue(post.body["feedback"][48:, ..., 1].eq(1).all())
        self.assertFalse(post.memory["occupied"].any())
        prior = h[8]
        self.assertTrue(prior.memory["occupied"].sum(-1).eq(1).all())
        self.assertFalse(prior.body["feedback"].any())
        for k in prior.body:
            if k != "balance":
                torch.testing.assert_close(prior.body[k][:48], prior.body[k][48:])
        familiar = probe.returning(prior, Return())
        novel = probe.returning(prior, Return(novel=True))
        self.assertTrue(
            torch.equal(familiar["surfaces.position"], novel["surfaces.position"])
        )
        self.assertTrue(
            torch.equal(familiar["surfaces.velocity"], novel["surfaces.velocity"])
        )
        self.assertFalse(
            torch.equal(familiar["surfaces.material"], novel["surfaces.material"])
        )
        obs = probe.course.eye.observe(familiar, prior.body)
        for value in obs.values():
            torch.testing.assert_close(value[:48], value[48:], rtol=0, atol=0)
        self.assertTrue(obs["present"].any(-1).all())

    def test_naive_subject_sees_only_blank_frames_before_test(self):
        def check(tick, fields, body, observation, decision):
            self.assertFalse(observation["present"].any())
            self.assertFalse(body["feedback"].any())

        past = self.test.histories(self.model, (8,), exposed=False, capture=check)[8]
        self.assertEqual(past.tick, 14)
        self.assertFalse(past.memory["occupied"].any())
        self.assertTrue(past.body["balance"].eq(0).all())
        before = self.test.run(self.model, past)
        for v in before.values():
            torch.testing.assert_close(v[0], v[1])
        self.assertTrue(
            self.test.histories(self.model, (8,))[8].memory["occupied"].any()
        )

    def test_suppression_makes_the_histories_equivalent(self):
        for arm in ("no_feedback", "reset"):
            h = self.test.histories(self.model, delays=(8,), intervention=arm)[8]
            trial = self.test.run(self.model, h, intervention=arm)
            for key, value in trial.items():
                torch.testing.assert_close(value[0], value[1], msg=key)
            self.assertEqual(summarize(trial)["contact"]["difference"], 0)

    def test_receding_and_no_contacts_before_motor_response(self):
        h = self.test.histories(self.model, delays=(8,))[8]
        passing = self.test.run(self.model, h, Return(speed=-0.12))
        self.assertFalse(passing["contact"].any())
        self.assertTrue(passing["time"].eq(15).all())
        fast = self.test.run(self.model, h, Return(speed=0.18))
        self.assertTrue((fast["time"] >= 3).all())
        with self.assertRaises(ValueError):
            self.test.returning(h, Return(distance=0.15))

    def test_accounting_and_random_rewards(self):
        cfg = Passage(steps=32, period=8, unpredictable=True)
        course = Course(cfg, "cpu")
        data, draws = shared_batch(cfg, 64, "cpu")
        for arm in ("rest", "random", "intact", "no_motion"):
            metrics, ledger = free(self.model, course, data, draws, arm=arm)
            self.assertAlmostEqual(sum(metrics["curve"]), metrics["net"], places=5)
            self.assertAlmostEqual(
                metrics["gain"]
                - metrics["harm"]
                - metrics["active"] * cfg.cost * cfg.steps,
                metrics["net"],
                places=6,
            )
            self.assertEqual(ledger_metrics(ledger, cfg)["net"], metrics["net"])
            if arm == "rest":
                self.assertEqual(metrics["active"], 0)


if __name__ == "__main__":
    unittest.main()

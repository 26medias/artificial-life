import unittest

import torch

from alife.experiments import evaluate_motor as em
from alife.experiments import motor_learning as motor


class MotorEvidenceTests(unittest.TestCase):
    def test_alignment_uses_the_actual_mapping_only_for_measurement(self):
        learner = motor.IntakeLearner()
        theta = torch.zeros(8, 1, 9)
        theta[torch.arange(8), 0, torch.arange(8)] = 6
        mount = torch.arange(8)[:, None]
        sign = em.alignment(learner, theta, mount)
        self.assertTrue(sign.gt(0.95).all())
        torch.testing.assert_close(sign, -em.alignment(learner, theta, (mount + 4) % 8))

    def test_selective_erasure_leaves_the_previous_life_available(self):
        sim = em.engine("retained")
        state = sim.start(7, seed=2)
        for _ in range(4):
            state = sim(state).state
        old = state.groups[motor.GROUP]
        for part in ("critic", "actor"):
            changed = em.reverse(state, part).groups[motor.GROUP]
            self.assertTrue(old.memory[part].any())
            self.assertFalse(changed.memory[part].any())
            self.assertFalse(changed.memory[part + "_trace"].any())
            keep = "actor" if part == "critic" else "critic"
            torch.testing.assert_close(old.memory[keep], changed.memory[keep])
            torch.testing.assert_close(
                changed.body["mount"], (old.body["mount"] + 4) % 8
            )

    def test_payment_rules_agree_until_expenditure_exceeds_opening_funds(self):
        sim = em.engine("uniform")
        legacy = em.engine("uniform")
        legacy.habitat = em.OpeningReserveOnly(sim.habitat.cfg, {motor.GROUP: 1})
        state = sim.start(3, seed=37)
        state.fields["stock"].fill_(0.001)
        state.fields["ceiling"].fill_(0.001)
        state.groups[motor.GROUP].body["energy"].fill_(0.04)
        a = sim(state)
        b = legacy(state)
        torch.testing.assert_close(a.state.tensors(), b.state.tensors(), rtol=0, atol=0)
        self.assertTrue(sim(a.state).records[motor.GROUP].died.all())
        self.assertFalse(legacy(b.state).records[motor.GROUP].died.any())

    def test_check_archive_and_reject_different_actor(self):
        design = em.Design(
            worlds=16, window=2, test=2, seed=115007, transfer_seed=115013
        )
        raw = em.evaluate("retained", design)
        em.analyze(raw, "retained", design)
        repeat = em.repeat_transfer(raw, "retained", design)
        em.corrected(repeat, raw, design)
        with self.assertRaises(ValueError):
            em.corrected({**repeat, "actor": []}, raw, design)
        raw["windows"]["stable"][0]["reserve"][0] += 0.01
        with self.assertRaises(ValueError):
            em.analyze(raw, "retained", design)


if __name__ == "__main__":
    unittest.main()

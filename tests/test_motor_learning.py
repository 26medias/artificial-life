import unittest

import torch

from alife.experiments import motor_learning as motor
from alife.neural.ring import RingActions


class IntakeTests(unittest.TestCase):
    def test_rotation_relates_choices_but_supplies_no_direction(self):
        data = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4, 1)
        tied = RingActions(4)
        x = tied(data)
        torch.testing.assert_close(x[0, 0, 1, :4], data.flatten())
        torch.testing.assert_close(x[0, 0, 2, :4], data.flatten().roll(-1))
        torch.testing.assert_close(
            tied(data.roll(2, 2))[:, :, 1:], x[:, :, 1:].roll(2, 2)
        )
        loose = RingActions(4, tied=False)(data)
        for i in range(4):
            row = loose[0, 0, i + 1, :-1].view(4, 4)
            torch.testing.assert_close(row[i], data.flatten())
            self.assertEqual(row.count_nonzero(), 4)
        with self.assertRaises(ValueError):
            tied(torch.zeros(3, 1, 5, 1))

    def test_motor_mapping_is_private_until_after_first_command(self):
        sim = motor.build(debug=True)
        state = sim.start(32, seed=61313)
        m = state.groups[motor.GROUP].body["mount"]
        a = sim(state).records[motor.GROUP]
        b = sim(motor.transplant(state, mount=(m + 4) % 8)).records[motor.GROUP]
        self.assertNotIn("mount", a.observations)
        torch.testing.assert_close(a.observations, b.observations)
        torch.testing.assert_close(a.actions, b.actions)
        torch.testing.assert_close(a.intents["velocity"], -b.intents["velocity"])
        p = a.signals["probability"]
        torch.testing.assert_close(p, torch.full_like(p, 1 / 9))
        self.assertTrue(a.intents["velocity"].any())
        self.assertFalse(a.signals["error"].any())

    def test_reserve_change_is_first_feedback_on_the_following_tick(self):
        sim = motor.build(debug=True, slots=3)
        state = sim.start(8, seed=1357)
        first = sim(state)
        second = sim(first.state)
        r = first.records[motor.GROUP]
        prior = first.state.groups[motor.GROUP].memory
        net = r.events["food"] - r.events["spent"]
        self.assertFalse(prior["actor"].any())
        self.assertTrue(second.state.groups[motor.GROUP].memory["actor"].any())
        torch.testing.assert_close(
            second.records[motor.GROUP].signals["error"], net / 0.05, atol=5e-5, rtol=0
        )

    def test_state_branch_can_transfer_and_freeze_only_the_actor(self):
        sim = motor.build()
        state = sim.start(12, seed=320)
        for _ in range(7):
            state = sim(state).state
        theta = state.groups[motor.GROUP].memory["actor"]
        new = motor.transplant(sim.start(12, seed=567), actor=theta)
        brain = sim.groups[motor.GROUP].controller
        brain.learn = False
        for _ in range(5):
            new = sim(new).state
            memory = new.groups[motor.GROUP].memory
            torch.testing.assert_close(memory["actor"], theta, atol=0, rtol=0)
            self.assertFalse(memory["critic"].any())
        reset = motor.transplant(state, reset=True)
        self.assertTrue(theta.any())
        for value in reset.groups[motor.GROUP].memory.values():
            self.assertFalse(value.any())
        with self.assertRaises(ValueError):
            motor.transplant(state, actor=theta[:1])
        with self.assertRaises(ValueError):
            motor.transplant(state, mount=torch.full((12, 1), 8))


if __name__ == "__main__":
    unittest.main()

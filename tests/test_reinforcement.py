import unittest

import torch

from alife.core import Layout
from alife.neural.reinforcement import PrivateActorCritic, TraceRates


class LifelongTests(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(3, 2, torch.device("cpu"), torch.float64)
        self.model = PrivateActorCritic(5, 4)
        torch.manual_seed(1351)
        self.choices = torch.randn(3, 2, 6, 5, dtype=torch.float64)
        self.features = torch.randn(3, 2, 4, dtype=torch.float64)
        self.draw = torch.rand(3, 2, dtype=torch.float64)
        self.first = self.model.initial(self.layout)

    def step(self, memory, reward, **options):
        return self.model(
            memory, self.choices, self.features, reward, self.draw, **options
        )

    def test_log_gradient_matches_autograd_with_nonuniform_prior(self):
        start = self.first
        theta = start["actor"] = torch.randn_like(start["actor"]).requires_grad_()
        prior = torch.randn_like(self.choices[..., 0])
        action, new, signals = self.step(start, self.layout.full(1000.0), prior=prior)
        logp = (prior + (theta.unsqueeze(-2) * self.choices).sum(-1)).log_softmax(-1)
        loss = logp.gather(-1, action[..., None]).sum()
        (exact,) = torch.autograd.grad(loss, theta)
        torch.testing.assert_close(new["actor_trace"], exact)
        torch.testing.assert_close(new["critic_trace"], self.features)
        torch.testing.assert_close(new["actor"], theta)
        torch.testing.assert_close(signals["error"], self.layout.zeros())

    def test_feedback_only_changes_the_person_who_acted(self):
        _, memory, _ = self.step(self.first, self.layout.zeros())
        reward = self.layout.zeros()
        reward[2, 1] = 1.0
        _, new, signals = self.step(memory, reward)
        h = self.model.rates
        torch.testing.assert_close(
            new["actor"], h.actor * reward[..., None] * memory["actor_trace"]
        )
        torch.testing.assert_close(
            new["critic"], h.critic * reward[..., None] * memory["critic_trace"]
        )
        torch.testing.assert_close(signals["error"], reward)
        torch.testing.assert_close(
            new["critic_trace"], (1 + h.trace * h.discount) * self.features
        )
        self.assertFalse(memory["actor"].any())
        self.assertFalse(memory["critic"].any())
        self.assertTrue(new["actor"][2, 1].any())
        _, _, other = self.step(new, self.layout.zeros())
        torch.testing.assert_close(other["error"], (h.discount - 1) * signals["value"])

    def test_positive_feedback_raises_probability_of_chosen_action(self):
        decision, memory, old = self.step(self.first, self.layout.zeros())
        gain = self.layout.full(1.0)
        gain[:, 1] = 0
        _, _, now = self.step(memory, self.layout.full(1.0), gain=gain)
        change = (now["probability"] - old["probability"]).gather(
            -1, decision[..., None]
        )
        self.assertTrue(change[:, 0].gt(0).all())
        self.assertTrue(change[:, 1].eq(0).all())

    def test_freezing_clears_eligibility_and_holds_both_readouts(self):
        _, state, _ = self.step(self.first, self.layout.zeros())
        _, state, _ = self.step(state, self.layout.full(1.0))
        _, frozen, _ = self.step(state, self.layout.full(-99.0), learn=False)
        _, resumed, _ = self.step(frozen, self.layout.full(1e4))
        for key in ("actor", "critic"):
            torch.testing.assert_close(frozen[key], state[key])
            torch.testing.assert_close(resumed[key], state[key])
            self.assertFalse(frozen[key + "_trace"].any())
        self.assertFalse(frozen["experienced"].any())

    def test_different_weight_retention_per_body(self):
        _, state, _ = self.step(self.first, self.layout.zeros())
        _, state, _ = self.step(state, self.layout.full(0.1))
        keep = self.layout.full(1.0)
        keep[:, 0] = 0.20
        _, next_state, _ = self.step(
            state, self.layout.zeros(), gain=self.layout.zeros(), retention=keep
        )
        for key in ("actor", "critic"):
            torch.testing.assert_close(next_state[key], state[key] * keep[..., None])
        with self.assertRaises(ValueError):
            self.step(state, self.layout.zeros(), retention=keep[:, 0])

    def test_bound_extreme_errors_and_reject_broadcast(self):
        _, state, _ = self.step(self.first, self.layout.zeros())
        _, new, _ = self.step(state, self.layout.full(1e7))
        for key in ("actor", "critic"):
            torch.testing.assert_close(new[key].norm(dim=-1), self.layout.full(8.0))
        with self.assertRaises(ValueError):
            self.step(state, self.layout.zeros()[:, :1])
        with self.assertRaises(ValueError):
            self.step(state, self.layout.zeros(), prior=torch.zeros(6))
        with self.assertRaises(ValueError):
            self.step(state, self.layout.zeros(), gain=torch.ones(3))
        with self.assertRaises(ValueError):
            TraceRates(trace=1.1)
        with self.assertRaises(ValueError):
            TraceRates(actor=float("nan"))


if __name__ == "__main__":
    unittest.main()

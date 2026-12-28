import unittest

import torch

from alife.core import Layout
from alife.neural.reinforcement import FactoredActorCritic, PrivateActorCritic


class SimultaneousActions(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(2, 3, torch.device("cpu"), torch.float64)
        self.model = FactoredActorCritic({"a": 5, "b": 3}, 4)
        self.one = PrivateActorCritic(8, 4)
        self.state = self.model.initial(self.layout)
        rng = torch.Generator().manual_seed(123181)

        def noise(*shape):
            return torch.randn(2, 3, *shape, dtype=torch.float64, generator=rng)

        self.state["actor"] = noise(8)
        self.features = noise(4)
        self.choices = {"b": noise(3, 3), "a": noise(4, 5)}
        self.draws = {k: torch.rand(2, 3, generator=rng) for k in self.choices}
        self.prior = {"b": noise(3)}
        self.rewards = noise()

    def decide(self, **kw):
        return self.model(
            self.state,
            self.choices,
            self.features,
            self.rewards,
            self.draws,
            prior=self.prior,
            **kw,
        )

    def test_matches_full_joint_distribution_and_learning(self):
        action, memory, signals = self.decide()
        a, b = self.choices["a"], self.choices["b"]
        choices = torch.cat(
            (
                a.unsqueeze(3).expand(2, 3, 4, 3, 5),
                b.unsqueeze(2).expand(2, 3, 4, 3, 3),
            ),
            -1,
        ).flatten(2, 3)
        prior = self.prior["b"].unsqueeze(2).expand(2, 3, 4, 3).flatten(2, 3)
        product = (
            signals["a_probability"].unsqueeze(-1)
            * signals["b_probability"].unsqueeze(-2)
        ).flatten(2, 3)
        joint = 3 * action["a"] + action["b"]
        midpoint = (
            (product.cumsum(-1) - product / 2).gather(-1, joint[..., None]).squeeze(-1)
        )
        selected, full, report = self.one(
            self.state, choices, self.features, self.rewards, midpoint, prior=prior
        )
        torch.testing.assert_close(selected, joint)
        torch.testing.assert_close(report["probability"], product)
        torch.testing.assert_close(full, memory)
        self.state = memory
        _, updated, _ = self.decide()
        _, other, _ = self.one(
            full, choices, self.features, self.rewards, midpoint, prior=prior
        )
        for k in ("actor", "critic", "prediction"):
            torch.testing.assert_close(updated[k], other[k])
        pieces = self.model.parts(updated["actor"])
        self.assertEqual(pieces["a"].shape, (2, 3, 5))
        self.assertEqual(pieces["b"].shape, (2, 3, 3))

    def test_independent_draws_and_gradients(self):
        w = self.state["actor"].requires_grad_()
        action, new, info = self.decide()
        loss = sum(
            info[k + "_probability"].log().gather(-1, action[k][..., None]).sum()
            for k in action
        )
        (gradient,) = torch.autograd.grad(loss, w)
        torch.testing.assert_close(new["actor_trace"], gradient)
        self.draws["b"].zero_()
        other, frozen, report = self.decide(learn=False)
        self.assertTrue(other["b"].eq(0).all())
        torch.testing.assert_close(other["a"], action["a"])
        torch.testing.assert_close(info, report)
        self.assertFalse(frozen["experienced"].any())
        self.assertFalse(frozen["actor_trace"].any())
        self.assertFalse(frozen["critic_trace"].any())

    def test_single_head_matches_original(self):
        model = FactoredActorCritic({"b": 3}, 4)
        one = PrivateActorCritic(3, 4)
        m = model.initial(self.layout)
        for _ in range(3):
            y, m0, s0 = one(
                m,
                self.choices["b"],
                self.features,
                self.rewards,
                self.draws["b"],
                prior=self.prior["b"],
            )
            z, m, s = model(
                m,
                {"b": self.choices["b"]},
                self.features,
                self.rewards,
                {"b": self.draws["b"]},
                prior=self.prior,
            )
            torch.testing.assert_close(y, z["b"])
            torch.testing.assert_close(m0, m, rtol=0, atol=0)
            torch.testing.assert_close(
                s0["probability"], s["b_probability"], rtol=0, atol=0
            )

    def test_reject_missing_unknown_and_broadcast(self):
        with self.assertRaises(ValueError):
            FactoredActorCritic({}, 2)
        with self.assertRaises(ValueError):
            FactoredActorCritic({"invalid": 0}, 2)
        self.prior["absent"] = self.rewards
        with self.assertRaises(ValueError):
            self.decide()
        self.prior.clear()
        self.draws.pop("a")
        with self.assertRaises(ValueError):
            self.decide()
        self.draws["a"] = self.rewards[:, :1]
        with self.assertRaises(ValueError):
            self.decide()
        self.draws["a"] = self.rewards
        self.choices["a"] = self.choices["a"][:, :, :, :3]
        with self.assertRaises(ValueError):
            self.decide()

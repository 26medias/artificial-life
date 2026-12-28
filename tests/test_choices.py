import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.neural.choices import Choice, ChoiceNetwork, SampleValues
from alife.neural.repertoire import Repertoire
from tests.test_repertoire import Motor


class ExchangeableChoices(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(3, 2, torch.device("cpu"))
        with torch.random.fork_rng():
            torch.manual_seed(178001)
            self.net = ChoiceNetwork()
            with torch.no_grad():
                self.net.score.weight.normal_()

    def begin(self, rule, k):
        return {
            **rule.initial(self.layout, k),
            "index": self.layout.zeros(dtype=torch.long),
        }

    def test_permutation_of_a_lived_history(self):
        for n in (2, 3, 7):
            for rule in (self.net, SampleValues()):
                memory = self.begin(rule, n)
                for t in range(9):
                    stream = RandomStream(178002 + t, "cpu")
                    payoff = stream.uniform(*self.layout.shape)
                    draw = stream.uniform(*self.layout.shape)
                    _, updated, _ = rule(memory, payoff, draw)
                    if not t:
                        self.assertFalse(updated["actor"].std(-1).any())
                    order = torch.randperm(n, generator=stream.generator)
                    rev = order.argsort()
                    m = {
                        k: (
                            x[..., order]
                            if x.ndim == 3
                            else x[:, :, order]
                            if x.ndim > 3
                            else x
                        )
                        for k, x in memory.items()
                    }
                    m["index"] = rev[m["index"]]
                    _, actual, _ = rule(m, payoff, draw)
                    for k, x in updated.items():
                        torch.testing.assert_close(
                            actual[k], x[:, :, order] if x.ndim > 2 else x
                        )
                    # Couple physical choices by identity. A uniform draw by
                    # rank alone need not identify the same option after sorting.
                    memory = {**updated, "index": (draw * n).long()}
                self.assertGreater(float(updated["actor"].detach().std(-1).max()), 1e-5)

    def test_value_rule_updates_only_the_option_used(self):
        rule = SampleValues()
        memory = self.begin(rule, 3)
        _, first, _ = rule(memory, self.layout.full(18.0), self.layout.zeros())
        self.assertTrue((first["estimates"] == 1).all())
        _, second, _ = rule(
            {**first, "index": self.layout.full(2, dtype=torch.long)},
            self.layout.full(1.8),
            self.layout.zeros(),
        )
        torch.testing.assert_close(second["estimates"][..., 2], self.layout.full(1.4))
        torch.testing.assert_close(second["actor"][..., 2], self.layout.full(3.2))
        self.assertFalse(second["actor"][..., :2].any())

    def test_future_input_blocks_and_individual_independence(self):
        direct = ChoiceNetwork(replace(self.net.spec, read="direct"))
        direct.load_state_dict(self.net.state_dict())
        for rule in (direct, self.net):
            x = y = self.begin(rule, 3)
            for i in range(6):
                a = self.layout.full(0.7)
                b = a.clone()
                if i == 1:
                    b[0, 1] = 1.7
                _, x, _ = rule(x, a, self.layout.full(0.5))
                _, y, _ = rule(y, b, self.layout.full(0.5))
                self.assertTrue(torch.equal(x["actor"][1:], y["actor"][1:]))
                self.assertTrue(torch.equal(x["actor"][0, 0], y["actor"][0, 0]))
                if i in (1, 2, 3):
                    self.assertFalse(torch.equal(x["actor"], y["actor"]))
                x["index"] = y["index"] = self.layout.zeros(dtype=torch.long)
            self.assertEqual(torch.equal(x["actor"], y["actor"]), rule is direct)

    def test_only_one_choice_every_three_motor_steps(self):
        brain = Repertoire(Motor(), 3, "flux", duration=3, selector=self.net)
        genes = {"gain": self.layout.full(1.0, 3), "tensor": self.layout.zeros(3, 2)}
        memory = brain.initial(self.layout, genes)
        for i in range(7):
            d = brain(
                {"light": self.layout.full(i + 1.0), "flux": self.layout.full(0.75)},
                memory,
                genes,
                RandomStream(i, "cpu"),
            )
            if i % 3:
                self.assertFalse(d.signals["log_prob"].any())
                self.assertTrue(torch.equal(d.memory["actor"], memory["actor"]))
                self.assertTrue(
                    torch.equal(d.memory["choice.pool"], memory["choice.pool"])
                )
            else:
                self.assertTrue((d.signals["log_prob"] < 0).all())
            self.assertTrue((d.actions["thrust"] == i + 1.0).all())
            memory = d.memory
        with self.assertRaises(ValueError):
            Repertoire(Motor(), 3, "flux", learn=False, selector=self.net)

    def test_bounds(self):
        for name in ("hidden", "channels", "frames"):
            with self.assertRaises(ValueError):
                Choice(**{name: 0})
        with self.assertRaises(ValueError):
            SampleValues(rate=1.5)

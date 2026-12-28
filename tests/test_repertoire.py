import unittest

import torch

from alife.core import Controller, Decision, Layout, RandomStream
from alife.neural.reinforcement import TraceRates
from alife.neural.repertoire import Repertoire, choose


class Motor(Controller):
    def forward(self, observations, memory, genes, rng):
        if set(observations) != {"light"}:
            raise ValueError("Unexpected motor observations")
        return Decision(
            {"thrust": observations["light"] * genes["gain"]},
            signals={"test": genes["tensor"]},
        )


class LearnedRepertoire(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(2, 3, torch.device("cpu"))
        self.genes = {
            "gain": torch.arange(12).view(2, 3, 2).float(),
            "tensor": torch.arange(48).view(2, 3, 2, 2, 2).float(),
        }
        self.rates = TraceRates(actor=1.0, critic=0.5, discount=0.0, trace=0.0)
        self.brain = Repertoire(
            Motor(), 2, "flux", duration=3, unit=2, rates=self.rates
        )

    def step(self, brain, state, i, reading, light=1):
        rng = RandomStream(177014, reading.device, "step", str(i))
        return brain(
            {"flux": reading, "light": torch.ones_like(reading) * light},
            state,
            {k: v.to(reading.device) for k, v in self.genes.items()},
            rng,
        )

    def test_feedback_includes_last_movement_and_follows_previous_option(self):
        state = self.brain.initial(self.layout, self.genes)
        results = []
        for i, gain in enumerate((1000, 1, 2, 3, 4, 5, 6)):
            d = self.step(self.brain, state, i, self.layout.full(gain), light=i + 1)
            state = d.memory
            results.append(d)
            self.assertEqual(bool(d.signals["boundary"].all()), i % 3 == 0)
            self.assertTrue(
                torch.equal(state["index"], results[3 * (i // 3)].signals["index"])
            )
            genes = choose(self.genes, state["index"])
            self.assertTrue(torch.equal(d.actions["thrust"], genes["gain"] * (i + 1)))
            self.assertTrue(torch.equal(d.signals["motor.test"], genes["tensor"]))
            if i < 3:
                self.assertFalse(state["actor"].any())
            if i % 3:
                self.assertFalse(d.signals["payoff"].any())
            if i == 3:
                self.assertTrue(torch.equal(d.signals["payoff"], self.layout.full(1.0)))
                direction = (
                    torch.nn.functional.one_hot(results[0].signals["index"], 2).float()
                    - 0.5
                )
                torch.testing.assert_close(state["actor"], direction)
                torch.testing.assert_close(
                    d.signals["probability"], direction.softmax(-1)
                )
            if i == 6:
                torch.testing.assert_close(d.signals["payoff"], self.layout.full(2.5))
                torch.testing.assert_close(d.signals["error"], self.layout.full(2.0))

    def check_independence(self, device):
        brain = self.brain.to(device)
        layout = Layout(2, 3, torch.device(device))
        genes = {k: v.to(device) for k, v in self.genes.items()}
        initial = brain.initial(layout, genes)
        # Offset one individual’s decision clock by one tick.
        initial["phase"][1, 1] = 1
        a = b = initial
        for i in range(8):
            changed = layout.zeros()
            changed[0, 1] = float(i)
            a = self.step(brain, a, i, changed).memory
            b = self.step(brain, b, i, layout.zeros()).memory
            unchanged = changed == 0
            for k in a:
                self.assertTrue(torch.equal(a[k][unchanged], b[k][unchanged]))
            self.assertEqual(int(a["phase"][1, 1]), (i + 2) % 3)
        self.assertTrue(a["actor"][0, 1].any())
        self.assertFalse(b["actor"].any())
        self.assertFalse(initial["actor"].any())

    def test_individual_updates_and_unsynchronized_clocks(self):
        self.check_independence("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA private repertoire")
    def test_cuda_repertoire(self):
        self.check_independence("cuda")

    def test_fixed_readout_uses_only_frozen_preference(self):
        brain = Repertoire(Motor(), 2, "flux", learn=False)
        state = brain.initial(self.layout, self.genes)
        state["actor"][..., 1] = 1.0
        for i in range(5):
            d = self.step(brain, state, i, self.layout.full(5))
            torch.testing.assert_close(
                d.signals["probability"], state["actor"].softmax(-1)
            )
            self.assertFalse(d.memory["actor_trace"].any())
            state = d.memory

    def test_feedback_and_parameter_shapes(self):
        for kwargs in ({"duration": 0}, {"unit": float("inf")}, {"unit": 0}):
            with self.assertRaises(ValueError):
                Repertoire(Motor(), 2, "flux", **kwargs)
        with self.assertRaises(ValueError):
            self.brain.initial(self.layout, {"bad": self.layout.zeros()})
        state = self.brain.initial(self.layout, self.genes)
        with self.assertRaises(ValueError):
            self.step(self.brain, state, 0, self.layout.zeros(1))

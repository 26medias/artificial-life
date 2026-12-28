import unittest
from dataclasses import replace

import torch

from alife.core import Decision, RandomStream
from alife.learning.populations import collect
from alife.learning.returns import actor_critic
from alife.learning.windows import DrawTable, Windows
from tests.test_runtime import Counter, make


class Actor(Counter):
    def forward(self, observations, memory, genes, rng):
        original = super().forward(observations, memory, genes, rng)
        x = original.signals["old"]
        draw = rng.uniform(*x.shape)
        return Decision(
            original.actions,
            original.memory,
            {
                **original.signals,
                "log_prob": self.gain * (draw + 0.1),
                "value": x * 0,
                "entropy": x * 0,
            },
        )


def group():
    model = make()
    model.groups["a"].controller = Actor()
    return model


class LearningWindows(unittest.TestCase):
    def test_credit_follows_a_life_even_with_replacement_in_the_same_step(self):
        engine = group()
        sample = collect(
            engine, engine.start(4), "a", 4, signals=("old",), events=("received",)
        )
        self.assertTrue(sample.died[1, :, 0].all())
        self.assertTrue(sample.newborn[1, :, 0].all())
        self.assertFalse(sample.continues[1, :, 0].any())
        self.assertTrue(sample.continues[0, :, 0].all())
        self.assertTrue(sample.continues[2, :, 0].all())
        self.assertTrue((sample.uid[1, :, 0] != sample.uid[2, :, 0]).all())
        self.assertTrue((sample.signals["old"][2, :, 0] == 0).all())
        self.assertFalse(sample.events["received"].requires_grad)

        logp = sample.signals["log_prob"]
        reward = torch.zeros_like(logp)
        reward[3, :, 0] = 2
        # Vacant cells have neither gradients nor a normalization weight.
        reward[~sample.active] = 1e6
        reward.requires_grad_()
        objective, _ = sample.loss(reward, gamma=1.0, trace=1.0)
        gradient, label = torch.autograd.grad(
            objective, (logp, reward), allow_unused=True
        )
        self.assertIsNone(label)
        expected = torch.zeros_like(gradient)
        expected[2:, :, 0] = -2 / sample.active.sum()
        torch.testing.assert_close(gradient, expected)
        self.assertFalse(gradient[~sample.active].any())

    def test_empty_population_is_finite(self):
        value = torch.randn((3, 5, 2), requires_grad=True)
        empty = torch.zeros_like(value, dtype=torch.bool)
        loss, stats = actor_critic(
            value, value, value, value, continues=empty, active=empty
        )
        self.assertEqual(float(loss.detach()), 0)
        self.assertTrue(all(float(v) == 0 for v in stats.values()))
        self.assertFalse(torch.autograd.grad(loss, value)[0].any())
        with self.assertRaises(ValueError):
            actor_critic(value, value, value, value, active=value)

    def test_default_steps_and_explicit_streams_are_identical(self):
        engine = group()
        state = engine.start(4, seed=251)
        expected = engine(state)
        explicit = engine(state, stream=RandomStream(251, "cpu", "step", "0"))
        torch.testing.assert_close(
            explicit.state.tensors(), expected.state.tensors(), atol=0, rtol=0
        )
        window = collect(engine, state, "a", 2)
        end = engine(expected.state)
        torch.testing.assert_close(
            window.final.tensors(), end.state.tensors(), rtol=0, atol=0
        )

    def test_stream_forks_restart_and_sequence_advances(self):
        draws = DrawTable(4, "cpu", 13)
        step = draws.at(0)
        first = step.fork("actions")
        a = first.uniform(12)
        b = first.uniform(12)
        self.assertFalse(torch.equal(a, b))
        twin = step.fork("actions")
        self.assertTrue(torch.equal(twin.uniform(12), a))
        self.assertTrue(torch.equal(twin.uniform(12), b))
        self.assertFalse(torch.equal(draws.at(1).fork("actions").uniform(12), a))
        other = DrawTable(4, "cpu", 13, draws.signature)
        self.assertTrue(torch.equal(a, other.at(0).fork("actions").uniform(12)))
        with self.assertRaises(ValueError):
            other.at(0).fork("actions").normal(12)
        with self.assertRaises(ValueError):
            other.at(1).normal(12)
        with self.assertRaises(ValueError):
            other.at(4)
        with self.assertRaises(TypeError):
            _ = other.at(0).generator

    def test_prepared_batch_reuses_storage_without_reusing_experience(self):
        model = group()
        batches = Windows(model, 4, 4, 331)
        start, x = batches(0)
        storage = start.state.groups["a"].genes["personal"].data_ptr()
        first = collect(model, start.state, "a", 4, draws=x)
        new, y = batches(1)
        expected = collect(model, new.state, "a", 4, draws=y)
        start.copy_(new)
        x.copy_(y)
        self.assertEqual(storage, start.state.groups["a"].genes["personal"].data_ptr())
        actual = collect(model, start.state, "a", 4, draws=x)
        self.assertFalse(
            torch.equal(actual.signals["log_prob"], first.signals["log_prob"])
        )
        torch.testing.assert_close(actual.signals, expected.signals, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.final.tensors(), expected.final.tensors(), rtol=0, atol=0
        )
        with self.assertRaises(ValueError):
            start.copy_(replace(new, state=replace(new.state, tick=2)))
        with self.assertRaises(ValueError):
            x.copy_(DrawTable(1, "cpu", 11, {}))
        with self.assertRaises(ValueError):
            collect(model, start.state, "a", 3, draws=x)

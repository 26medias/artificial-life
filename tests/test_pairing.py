"""A private cross-sensory prediction must stay inside its own life."""

import unittest

import torch

from alife.core import Layout
from alife.neural.memory import PlasticMap, delta_update
from alife.neural.pairing import Pairing


class PairedTests(unittest.TestCase):
    def test_regression_uses_old_private_prediction_and_preserves_gate_semantics(self):
        layout = Layout(5, 4, torch.device("cpu"))
        model = PlasticMap(3, 7, 2, retention=0.91)
        old = torch.randn(5, 4, 3, 7)
        x = torch.randn(5, 4, 3)
        target = torch.randn(5, 4, 7)
        context = torch.randn(5, 4, 2)
        valid = layout.founders(2)
        bias = layout.full(0.5, 1)
        before = 0.91 * old
        rate = (model.gate(context) + bias).sigmoid() * valid[..., None]
        error = target - (x.unsqueeze(-2) @ before).squeeze(-2)
        new = before + x.unsqueeze(-1) * (error * rate).unsqueeze(-2)
        w, r = model.write(old, x, target, context, valid, bias)
        self.assertTrue(torch.equal(w, new))
        self.assertTrue(torch.equal(r, rate.squeeze(-1)))
        w.square().sum().backward()
        self.assertGreater(float(model.gate.weight.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            delta_update(old, x, target, r[:1])

    def test_private_update_and_reset(self):
        pair = Pairing(2, 3, rate=0.5)
        layout = Layout(2, 2, torch.device("cpu"))
        source = layout.zeros(2)
        source[..., 0] = 2
        target = layout.zeros(3)
        target[0, :, 0] = 3
        target[1, :, 1] = -1
        first = pair.initial(layout)
        next_weights = pair.observe(first, source, target, layout.founders(1))
        self.assertFalse(first.any())
        self.assertFalse(next_weights[:, 1].any())
        self.assertEqual(next_weights[0, 0, 0, 0], 0.5)
        self.assertEqual(next_weights[1, 0, 0, 1], -0.5)
        self.assertEqual(next_weights.count_nonzero(), 2)
        y = pair(next_weights, source)
        self.assertEqual(y[0, 0, 0], 1)
        self.assertEqual(y[1, 0, 1], -1)
        self.assertFalse(pair(next_weights, source.flip(-1)).any())
        second = pair.observe(next_weights, source, target)
        self.assertEqual(second[0, 0, 0, 0], 0.75)
        self.assertTrue(torch.equal(pair.initial(layout), first))
        self.assertFalse(list(pair.parameters()))

    def test_partial_observation_does_not_erase_memory(self):
        pair = Pairing(3, 5, rate=1)
        w = torch.randn(2, 1, 3, 5)
        source, target = torch.randn(2, 1, 3), torch.randn(2, 1, 5)
        for a, b in ((source * 0, target), (source, target * 0)):
            self.assertTrue(torch.equal(pair.observe(w, a, b), w))
        new = pair.observe(w, source, target)
        torch.testing.assert_close(
            pair(new, source), torch.nn.functional.normalize(target, dim=-1)
        )
        with self.assertRaises(ValueError):
            pair.observe(w, source, target, torch.ones(2, 1))
        with self.assertRaises(ValueError):
            pair(w, source[:1])
        with self.assertRaises(ValueError):
            pair.observe(w[:, :, 1:], source, target)
        with self.assertRaises(ValueError):
            Pairing(2, 3, rate=1.1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_private_update(self):
        pair = Pairing(9, 6)
        x, y = torch.randn(5, 3, 9), torch.randn(5, 3, 6)
        w = torch.randn(5, 3, 9, 6)
        active = torch.rand(5, 3) > 0.25
        expected = pair.observe(w, x, y, active)
        gpu = pair.observe(w.cuda(), x.cuda(), y.cuda(), active.cuda())
        torch.testing.assert_close(expected, gpu.cpu())
        torch.testing.assert_close(pair(expected, x), pair(gpu, x.cuda()).cpu())

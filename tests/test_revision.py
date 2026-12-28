import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import revision as r
from alife.experiments.archive import load
from alife.neural.evidence import Evidence, PredictiveMemory


class Retention(unittest.TestCase):
    def test_sensors_same_and_no_change_leaks(self):
        a, b, c = [
            r.experience(501, 3, 16, steps=13, law="motion", change=k, when=7)
            for k in r.CHANGES
        ]
        other = r.experience(
            501, 3, 16, steps=13, law="material", change="stable", when=7
        )
        for v in (b, c, other):
            self.assertTrue(torch.equal(a.cues, v.cues))
            self.assertTrue(torch.equal(a.touch, v.touch))
        self.assertTrue(torch.equal(b.outcomes[:, 7:], a.outcomes[:, 7:].flip(-1)))
        self.assertTrue(torch.equal(c.outcomes[:, 7:], other.outcomes[:, 7:]))
        m = r.create(r.evidence.create(503, "adaptive"), 505, "leaky")
        p, q, s = [r.rollout(m, t, details=True) for t in (a, b, c)]
        for result in (q, s):
            for k in p:
                limit = 7 if k != "prediction" else 8
                self.assertTrue(torch.equal(p[k][:, :limit], result[k][:, :limit]))
        torch.testing.assert_close(
            p["assigned"][:, 7] + q["assigned"][:, 7], torch.ones(16)
        )
        with self.assertRaises(ValueError):
            r.experience(1, 0, 8, change="invalid")
        with self.assertRaises(ValueError):
            r.rollout(m, a, override=torch.ones(1, 2))

    def test_baseline_exact_before_and_after_store_fills(self):
        d = r.experience(511, 0, 9)
        base = r.evidence.create(517, "adaptive")
        model = r.create(base, 519, "leaky")
        ref, _, w = base.predict_sequence(d.cues, d.touch, d.outcomes)
        result = r.rollout(model, d, override=torch.ones(9, 24, 2), details=True)
        torch.testing.assert_close(result["assigned"], (ref * d.outcomes).sum(-1))
        torch.testing.assert_close(result["weights"][:, :-1], w[:, 1:])
        held = r.rollout(
            model, d, override=lambda t, k, p, y: torch.ones_like(k), details=True
        )
        for key in held:
            self.assertTrue(torch.equal(result[key], held[key]))

    def test_inactive_slots_and_fractional_retention(self):
        layout = Layout(2, 2, torch.device("cpu"))
        model = r.create(
            PredictiveMemory(Evidence(5, heads=3, outcomes=3, count=3)), 521, "leaky"
        )
        mask = torch.tensor([[False, True], [True, True]])
        value = torch.tensor([[[1, 0, 0], [0, 0, 0]], [[0, 1, 1], [1, 0, 0]]])
        rates = torch.tensor([0.5, 0.0]).expand(2, 2, 2)
        state = model.initial(layout)
        for _ in range(5):
            before = {k: v.clone() for k, v in state.items()}
            after, info = model.step(
                state, torch.randn(2, 2, 5), value, mask, override=rates
            )
            for k in state:
                self.assertTrue(torch.equal(before[k], state[k]))
                self.assertTrue(torch.equal(before[k][0], after[k][0]))
            self.assertTrue(info["retention"][0].eq(1).all())
            self.assertTrue(after["scores"].eq(0).all())
            state = after
        torch.testing.assert_close(
            state["strength"][1, 1], torch.tensor([1.0, 0.5, 0.25])
        )
        torch.testing.assert_close(
            state["values"][1, 0, 0], torch.tensor([0.0, 0.5, 0.5])
        )
        inactive = model.write(state, torch.randn(2, 2, 5), value, mask & False)
        for k in state:
            self.assertTrue(torch.equal(inactive[k], state[k]))

    def test_only_regulator_and_readout_are_trainable(self):
        base = r.evidence.create(527, "adaptive")
        d = r.experience(531, 0, 16, steps=8)
        for mode in r.MODES:
            model = r.create(
                base,
                533,
                "direct" if mode == "direct" else "leaky",
                tied=mode == "tied",
            )
            result = r.rollout(model, d, details=True)
            if mode == "tied":
                self.assertTrue(torch.equal(*result["retention"].unbind(-1)))
            elif mode == "direct":
                torch.testing.assert_close(result["drive"], result["pool"])
            (-result["assigned"].log().mean()).backward()
            for k, v in model.named_parameters():
                if k.startswith("base."):
                    self.assertIsNone(v.grad)
                    self.assertFalse(v.requires_grad)
                else:
                    self.assertTrue(v.grad.isfinite().all())
                    self.assertGreater(v.grad.abs().sum().item(), 0)
        self.assertTrue(base.project.weight.requires_grad)

    def test_training_repeats_and_checks_frozen_parameters(self):
        seed = r.SEEDS[0]
        fit = r.Fit(steps=7, batches=2, worlds=4, decay=1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            r.study(root, seeds=[seed], fit=fit)
            r.study(root, seeds=[seed], fit=fit, audit=True)
            data = load(root / f"leaky-{seed}.json.gz")
            self.assertEqual(data, r.train(seed, "leaky", fit=fit))
            with self.assertRaises(ValueError):
                r.validate(data, seed, "leaky", fit=replace(fit, worlds=5))
            data["parameters"]["base.project.bias"][0] += 0.1
            with self.assertRaises(ValueError):
                r.validate(data, seed, "leaky", fit=fit)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_gpu_matches_cpu_private_state(self):
        m = r.create(r.evidence.create(533, "adaptive"), 537, "leaky")
        d = r.experience(541, 0, 7)
        ref = r.rollout(m, d, details=True)
        dev = r.Contacts(d.cues.cuda(), d.touch.cuda(), d.outcomes.cuda())
        actual = r.rollout(m.cuda(), dev, details=True)
        for k in ref:
            torch.testing.assert_close(ref[k], actual[k].cpu(), atol=3e-5, rtol=3e-5)

import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import evaluate_credit as ev
from alife.experiments import train_credit as train


class CreditEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ev.Trial(worlds=12, window=5, delay=2)
        self.brain = train.initialize("leaky", 167)
        self.course = ev.Course(self.brain, "cpu")
        self.life, self.draws = self.course.batch(
            self.cfg.worlds, self.cfg.steps, self.cfg.seed
        )

    def test_birth_is_never_traded_for_a_real_update(self):
        x = torch.arange(self.cfg.steps)
        shifted = ev.delay_gain(x, self.cfg)
        self.assertEqual(shifted[0], 0)
        self.assertEqual(shifted[:5].tolist(), [0, 3, 4, 1, 2])
        self.assertEqual(shifted[-5:].tolist(), [18, 19, 15, 16, 17])
        self.assertEqual(
            shifted.view(4, -1).sort().values.flatten().tolist(), x.tolist()
        )
        with self.assertRaises(ValueError):
            ev.delay_gain(x[:-1], self.cfg)

    @torch.no_grad()
    def test_only_one_rule_changes_between_competing_copies(self):
        d = self.draws
        self.brain.gate.readout.bias.copy_(torch.tensor([9.0, -9.0]))
        regular = ev.setting("focal", "leaky", d)
        ours = self.course.run(self.brain, self.life, d, **regular)
        other = ev.setting("focal", "lottery_0", d)
        fixed = self.course.run(self.brain, self.life, d, **other)
        self.assertTrue(ours.signals["gain"][:, :, 0, 0].eq(3).all())
        self.assertTrue(fixed.signals["gain"][:, :, 0, 0].eq(0).all())
        torch.testing.assert_close(
            ours.signals["gain"][:, :, 1:],
            fixed.signals["gain"][:, :, 1:],
            atol=0,
            rtol=0,
        )
        self.assertTrue(regular["override_mask"][:, 1:].all())
        with self.assertRaises(ValueError):
            self.course.run(
                self.brain, self.life, d, override_mask=regular["override_mask"]
            )

    def test_audit_rejects_inconsistent_costs_and_probabilities(self):
        c = self.cfg
        x = ev.measured(c, "home", self.brain, "cpu", ["direct"])["direct"]
        ev.verify(c, "home", "direct", x)
        for key in ("gain", "ledger", "total", "probability"):
            bad = deepcopy(x)
            if key == "gain":
                bad["means"]["motor_gain"][0] = 3
            if key == "total":
                bad["contexts"]["away_idle"]["count"] -= 1
            if key == "ledger":
                bad["means"]["spent"][0] += 0.01
            if key == "probability":
                bad["contexts"]["contact_used"]["probability"] = 1.3
            with self.assertRaises((ValueError, AssertionError)):
                ev.verify(c, "home", "direct", bad)

    def test_restore_and_audit_every_comparison(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            cfg = ev.Trial(worlds=3, window=4, delay=1)
            fit = train.Fit(worlds=4, steps=6, batches=2)
            train.study(root / "policies", "cpu", fit=fit, seeds=(5,))
            train.study(
                root / "independent",
                "cpu",
                fit=replace(fit, budgeted=False),
                seeds=(5,),
                kinds=("leaky",),
            )
            settings = {
                "root": root,
                "out": root / "evaluation",
                "device": "cpu",
                "cfg": cfg,
                "fit": fit,
                "seeds": (5,),
            }
            a = ev.study(**settings)
            b = ev.study(**settings, audit=True)
            self.assertEqual(a, b)
            home = a["scenes"]["home"]
            self.assertIn(home["best"]["early"]["lottery"], ev.LOTTERY)
            self.assertIn("delay", home["effects"]["all"])
            self.assertEqual(len(home["stats"]["direct"]["net"]["all"]), 1)
            with self.assertRaises(ValueError):
                ev.study(**{**settings, "cfg": replace(cfg, delay=2)}, audit=True)

    @torch.inference_mode()
    def test_intermediate_ledger_requires_exact_settlement(self):
        h = self.course.run(self.brain, self.life, self.draws, details=True)
        ev.describe(h, self.life, "home", self.cfg)
        opening = h.signals["opening"].clone()
        opening[3, 0, 0] += 0.001
        broken = replace(h, signals={**h.signals, "opening": opening})
        with self.assertRaises(AssertionError):
            ev.describe(broken, self.life, "home", self.cfg)

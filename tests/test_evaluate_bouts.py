import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import bout_updates
from alife.experiments import evaluate_bouts as e


class SwitchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = e.Course(
            worlds=24,
            pre=4,
            post=6,
            probe=2,
            window=2,
            settings=e.b.Settings(duration=8),
        )
        cls.w = e.b.bank(e.b.a.SEEDS[0])
        cls.data = e.Assay(cls.cfg).evaluate(cls.w, 177031)
        cls.row = e.inspect(cls.data, cls.cfg)

    def test_transfer_frozen_and_reset_at_the_same_checkpoint(self):
        self.assertLess(self.row["error"], 1e-5)
        for k in e.TYPES:
            rows = self.data["paths"][k]
            p = torch.tensor(self.data["actors"][k]).softmax(-1)[:, 0]
            self.assertGreater(float((p - 0.5).abs().max()), 0.01)
            for key in ("stay", "switch", "erase"):
                start = torch.tensor(rows[key]["history"][0])[:, 0]
                torch.testing.assert_close(
                    start, p if key != "erase" else torch.full_like(p, 0.5)
                )
            for key in ("probe_smooth", "probe_rough", "freeze"):
                torch.testing.assert_close(torch.tensor(rows[key]["last"])[:, 0], p)
            self.assertEqual(
                rows["switch"]["trajectory"][0], rows["freeze"]["trajectory"][0]
            )
            for key, expected in zip(e.CONTROLS, (0.5, 1.0, 0.0), strict=True):
                for phase in (key, key + "_pre"):
                    self.assertTrue(
                        all(x[0] == expected for x in rows[phase]["trajectory"])
                    )
        self.assertNotEqual(self.data["actors"]["rough"], self.data["actors"]["smooth"])

    def test_independent_logit_computation_and_delayed_credit(self):
        w = self.cfg.settings
        first = torch.tensor(
            [[[0.5, 1.0, w.unit], [0.5, 0.0, w.unit]]], dtype=torch.float64
        )
        logits, err = e.reconstruct(first, w)
        self.assertEqual(err, 0)
        torch.testing.assert_close(logits, first.new_tensor([[0.4, -0.4], [-0.4, 0.4]]))
        corrupted = torch.cat((first, first))
        self.assertGreater(e.reconstruct(corrupted, w)[1], 0.1)

    def test_tampering_is_detected(self):
        for kind in ("actor", "trajectory", "choice", "missing", "private"):
            data = deepcopy(self.data)
            rows = data["paths"]["smooth"]
            if kind == "actor":
                data["actors"]["smooth"][0][0] += 0.1
            elif kind == "trajectory":
                rows["freeze"]["mean"][0][2] += 0.01
            elif kind == "choice":
                rows["pre"]["history"][1][0][1] = 0.2
            elif kind == "missing":
                del rows["chance_pre"]
            else:
                rows["switch"]["history"][1][1][0] += 0.1
            with self.assertRaises(ValueError):
                e.inspect(data, self.cfg)

    def test_signed_log_odds_explanation_reconstructs_the_lived_path(self):
        for k in e.TYPES:
            history = self.data["paths"][k]
            pre, after = [
                torch.tensor(history[part]["history"], dtype=torch.float64)
                for part in ("pre", "switch")
            ]
            terms = bout_updates.explain(pre, after, self.cfg.settings)
            self.assertLess(terms["maximum_error"], 1e-5)
            for i, value in enumerate(terms["log_odds"]):
                accounted = sum(
                    terms[key][i] for key in ("rough", "smooth", "decay", "clip")
                )
                self.assertAlmostEqual(value - terms["log_odds"][0], accounted)
            after[1, 0, 0] = 0.123
            with self.assertRaises(ValueError):
                bout_updates.explain(pre, after, self.cfg.settings)

    def test_paired_contrast_orients_both_histories_and_omits_pilot(self):
        records = {seed: deepcopy(self.row) for seed in e.SEEDS}
        for i, seed in enumerate(e.SEEDS):
            m = records[seed]["metrics"]
            m["rough.stay.late.probability"] = 0.7 if i else 0.0
            m["rough.switch.late.probability"] = 0.3
            m["smooth.switch.late.probability"] = 0.6
            m["smooth.stay.late.probability"] = 0.4
            m["rough.switch.total"] = 8.0
            m["rough.rough.total"] = 4.0 if i % 2 else 10.0
            m["rough.smooth.total"] = 10.0 if i % 2 else 4.0
        estimates = e.estimates(records, repeats=32)["intervals"]["estimates"]
        self.assertAlmostEqual(estimates["effect.late.probability"]["mean"][0], 0.3)
        self.assertEqual(estimates["effect.late.probability"]["positive"], [7])
        self.assertEqual(estimates["rough.switch-best.total"]["mean"], [-2.0])
        with self.assertRaises(ValueError):
            e.estimates({})

    def test_archive_replay_requires_matching_settings(self):
        cfg = e.Course(
            worlds=5,
            pre=2,
            post=2,
            window=1,
            probe=1,
            settings=e.b.Settings(duration=2),
        )
        with tempfile.TemporaryDirectory() as tmp:
            opt = {"out": Path(tmp), "seeds": e.SEEDS[:1]}
            data = e.study(cfg=cfg, **opt)
            self.assertEqual(e.study(cfg=cfg, reproduce=True, **opt), data)
            self.assertEqual(e.study(cfg=cfg, audit=True, **opt), data)
            with self.assertRaises(ValueError):
                e.study(cfg=replace(cfg, worlds=6), audit=True, **opt)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA bouts")
    def test_captured_trajectories_equal_eager_after_branching(self):
        cfg = replace(self.cfg, settings=e.b.Settings(duration=4))
        a = e.Assay(cfg, "cuda", capture=2).evaluate(self.w, 177032)
        b = e.Assay(cfg, "cuda").evaluate(self.w, 177032)
        self.assertEqual(a, b)
        self.assertLess(e.inspect(a, cfg)["error"], 1e-5)

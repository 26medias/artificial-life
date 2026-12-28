import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from alife.experiments import evaluate_revision as e
from alife.experiments import revision as r
from alife.experiments.archive import load, save


class MemoryTests(unittest.TestCase):
    def test_controls_use_only_experienced_outcome_and_prediction(self):
        z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        p = torch.tensor([[0.05, 0.95], [0.90, 0.10], [0.33, 0.67]])
        w = torch.full_like(p, 0.7)
        rule = e.Rule("surprise", 0.1, 0.5)
        expected = torch.tensor([[0.0, 0.5], [1.0, 1.0], [1.0, 1.0]])
        torch.testing.assert_close(rule(w, p, z), expected)
        fixed = e.Rule("constant", 0.25, 0.625)
        torch.testing.assert_close(
            fixed(w, p, z), torch.tensor([0.25, 0.625]).expand_as(p)
        )
        self.assertTrue(e.Rule("full")(w, p, z).eq(1).all())

    def test_replay_changes_only_requested_fraction(self):
        fresh = torch.tensor([[[0.35, 0.65]], [[0.65, 0.35]]])
        old = torch.rand(2, 5, 2)
        for control, (records, scores) in e.REPLAY.items():
            held = e.replay(old, control)(2, fresh, None, None)
            for i, use_old in enumerate((records, scores)):
                expected = old[:, 2:3, i] if use_old else fresh[:, :, i]
                self.assertTrue(torch.equal(held[:, :, i], expected))

    def test_participant_identity_persists_in_replay(self):
        m = r.create(r.evidence.create(63, "adaptive"), 67, "leaky")
        assay = e.Assay(lives=6, boundary=3)
        s = e.streams(assay)
        base = r.rollout(m, s["material", "stable"], details=True)
        for kind in e.REPLAY:
            a = r.rollout(
                m,
                s["material", "stable"],
                override=e.replay(base["retention"], kind),
                details=True,
            )
            for k, v in a.items():
                self.assertTrue(torch.equal(v, base[k]))
            b = r.rollout(
                m,
                s["material", "reverse"],
                override=e.replay(base["retention"], kind),
                details=True,
            )
            for j, clamp in enumerate(e.REPLAY[kind]):
                if clamp:
                    self.assertTrue(
                        torch.equal(b["retention"][..., j], base["retention"][..., j])
                    )

    def test_calibration_and_recomputation(self):
        fit = r.Fit(worlds=5, steps=6, batches=2)
        assay = e.Assay(lives=7, calibration=6, boundary=3)
        seed = r.SEEDS[0]
        little = {k: v[:2] for k, v in e.CHOICES.items()}
        with tempfile.TemporaryDirectory() as folder, patch.dict(e.CHOICES, little):
            root = Path(folder)
            r.study(root, seeds=[seed], fit=fit)
            opt = {"seeds": [seed], "fit": fit, "assay": assay}
            report = e.study(root, root, **opt)
            self.assertEqual(report, e.study(root, root, **opt, resume=True))
            self.assertEqual(report, e.study(root, root, **opt, audit=True))
            for mode in (*r.MODES, *e.CONTROLS, *e.REPLAY):
                row = report["fits"][mode][0]
                self.assertEqual(len(row), 5 if mode in e.REPLAY else 7)
                self.assertAlmostEqual(row[0], sum(row[1:]) / (len(row) - 1))
            path = root / f"{seed}.json.gz"
            data = load(path)
            for state in data["calibration"].values():
                best = state["loss"].index(min(state["loss"]))
                self.assertEqual(state["candidates"][best], state["selected"])
            data["measurements"]["material.reverse"]["full"]["mean"] = 7
            save(path, data)
            with self.assertRaises(ValueError):
                e.study(root, root, **opt, audit=True)

import tempfile
import unittest
from pathlib import Path

import torch

from alife.experiments.appraisal import Fit, export, train
from alife.experiments.archive import load, save
from alife.experiments.evaluate_appraisal import (
    Assay,
    audit,
    design,
    matched,
    measure,
    paired_metrics,
    record,
    study,
)
from alife.habitats.current import Current
from alife.neural.appraisal import Appraisal


class AnticipationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Current(steps=6)
        self.assay = Assay(worlds=14, calibration=8, pairs=17, intervals=1024)
        torch.manual_seed(7223)

    def test_no_state_path_in_fixed_mode_except_recall(self):
        brain = Appraisal(mode="fixed")
        contrasts = paired_metrics(matched(brain, self.assay, "cpu"), self.assay)
        for p in contrasts.values():
            self.assertEqual(p["no_recall"]["contrast"], [0.0] * 6)
            self.assertEqual(p["accept"], p["swap_both"])
            self.assertEqual(p["injury"]["injury"], [0.5] * 6)
        data = record(brain, self.cfg, self.assay, "cpu")
        for original, clamp in (("usual", "clamp"), ("single", "single_clamp")):
            self.assertEqual(data["counts"][original], data["counts"][clamp])

    def test_delayed_recall_requires_distinct_observations(self):
        brain = Appraisal()
        data = matched(brain, self.assay, "cpu")
        metrics = paired_metrics(data, self.assay)
        self.assertGreater(metrics["familiar"]["match"]["injury"][0], 0.9)
        self.assertLess(metrics["novel"]["match"]["injury"][0], 0.1)
        self.assertEqual(
            metrics["familiar"]["match"]["benefit"],
            metrics["familiar"]["match"]["injury"],
        )

    def test_forced_histories_unchanged_across_modes(self):
        a = record(Appraisal(mode="decoded"), self.cfg, self.assay, "cpu")
        b = record(Appraisal(mode="latent"), self.cfg, self.assay, "cpu")
        torch.testing.assert_close(
            torch.tensor(a["forced"]["values"]) % 4,
            torch.tensor(b["forced"]["values"]) % 4,
        )
        obs, table = design(self.cfg, self.assay)
        summary = measure(a, "decoded", self.cfg, self.assay, obs, table)
        self.assertIn("decoded", summary["forecast"])
        self.assertGreaterEqual(summary["reference"]["regret"], 0.0)
        a["counts"]["single"][1][0] += 1
        with self.assertRaises(ValueError):
            measure(a, "decoded", self.cfg, self.assay, obs, table)

    def test_full_evaluation_rejects_bad_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "results"
            for mode in ("latent", "grounded"):
                brain, r = train(mode, 41, self.cfg, Fit(batches=2, worlds=4), "cpu")
                export(root / f"{mode}-41.json.gz", brain, r)
            study(
                root,
                out,
                "cpu",
                seeds=[41],
                modes=["latent", "grounded"],
                assay=self.assay,
            )
            self.assertEqual(audit(out), 2)
            summary = load(out / "summary.json")
            summary["summary"]["means"]["latent"]["forecast"]["direct"] += 0.1
            save(out / "summary.json", summary)
            with self.assertRaises(ValueError):
                audit(out)

import tempfile
import unittest
from pathlib import Path

import torch

from alife.analysis.estimates import label_flips
from alife.experiments import evaluate_specialization as ev
from alife.experiments.archive import load, save
from tests.test_evaluate_residents import MATCH, TINY


class TestOptics(unittest.TestCase):
    def test_matching_assignments_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = ev.s.SEEDS[:1]
            ev.s.study(root, seeds=seeds, protocol=TINY)
            args = {"root": root, "seeds": seeds, "design": MATCH, "protocol": TINY}
            folder = root / "eval"
            before = ev.study(folder, **args)
            self.assertEqual(before, ev.study(folder, audit=True, **args))
            self.assertEqual(before, ev.study(folder, reproduce=True, **args))
            record = folder / "dark-1-171101.json.gz"
            old = load(record)
            self.assertEqual(old["settings"]["world_seed"], 171201)
            old["results"]["founders"] = load(folder / "visible-0-171101.json.gz")[
                "results"
            ]["founders"]
            save(record, old)
            with self.assertRaisesRegex(ValueError, "matched locations"):
                ev.study(folder, audit=True, **args)

    def test_resample_starts_only(self):
        data = {
            seed: {k: [i / 100] for k in ("visible", "dark", "interaction", "average")}
            for i, seed in enumerate(ev.s.SEEDS)
        }
        report = ev.summarize(data, repeats=8)
        self.assertEqual(report["main"]["units"], 7)
        self.assertEqual(report["positive_pairs"]["dark"], [21])
        self.assertAlmostEqual(report["by_start"]["dark"][0][0], 0.08)
        self.assertAlmostEqual(report["main"]["estimates"]["dark"]["mean"][0], 0.12)
        data.pop(171101)
        with self.assertRaises(ValueError):
            ev.summarize(data)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_crossover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = ev.s.SEEDS[:1]
            ev.s.study(root, seeds=seeds, protocol=TINY)
            out = ev.study(
                root / "results",
                root=root,
                seeds=seeds,
                design=MATCH,
                protocol=TINY,
                device="cuda",
            )
            x = out[seeds[0]]
            self.assertEqual(x["visible"][-1] - x["dark"][-1], x["interaction"][-1])

    def test_exchangeable_labels(self):
        data = [[1.0, -1.0, 0.0]] * 4
        report = label_flips(data, seed=52, repeats=8192)
        self.assertEqual(report, label_flips(data, seed=52, repeats=8192))
        # Identical paired outcomes share the same orientation draw.
        self.assertEqual(report["two_sided"], report["maximum_adjusted"])
        self.assertEqual(report["two_sided"][2], 1.0)
        self.assertAlmostEqual(report["two_sided"][0], 2 / 16, delta=0.015)
        with self.assertRaises(ValueError):
            label_flips([1, 2], seed=7)

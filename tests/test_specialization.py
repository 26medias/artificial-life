"""A changed schedule must keep its source actor and use fresh populations."""

import tempfile
import unittest
from pathlib import Path

import torch

from alife.experiments import specialization as s
from alife.experiments.archive import load
from tests.test_residents import P


class RepeatTrainingTests(unittest.TestCase):
    def test_every_start_has_three_schedules(self):
        pairs = s.schedule(s.SEEDS)
        self.assertEqual(len({k for k, _ in pairs}), 24)
        self.assertEqual([v for _, v in pairs], list(s.r.SEEDS) * 3)
        with self.assertRaises(ValueError):
            s.schedule([171101, 171101])
        with self.assertRaises(ValueError):
            s.start_actor(171001)

    def test_prior_identical_only_training_streams_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s.study(root, seeds=[171101, 171109], protocol=P)
            s.study(root, seeds=[171101, 171109], protocol=P, audit=True)
            for mode in s.OPTICS:
                x = load(root / f"{mode}-171101.json.gz")
                y = load(root / f"{mode}-171109.json.gz")
                for k in (
                    "previous",
                    "initialization",
                    "eye",
                    "seed",
                    "habitat",
                    "protocol",
                    "mode",
                ):
                    self.assertEqual(x[k], y[k])
                self.assertNotEqual(x["weights"], y["weights"])
                with self.assertRaisesRegex(ValueError, "population seed"):
                    s.r.validate(x, s.r.SEEDS[0], mode, P, population_seed=171109)
                with self.assertRaisesRegex(ValueError, "population seed"):
                    s.r.validate(x, s.r.SEEDS[0], mode, P)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_sample_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s.study(root, seeds=[171101], device="cuda", graph=True, protocol=P)
            a = s.read(root, 171101, "visible", protocol=P)
            b = s.read(root, 171101, "dark", protocol=P)
            for k, v in a.codec.state_dict().items():
                torch.testing.assert_close(v, b.codec.state_dict()[k])

import tempfile
import unittest
from pathlib import Path

import torch

from alife.experiments.archive import load, save
from alife.experiments.train_credit import Fit, read, train, write


class TrainingTests(unittest.TestCase):
    def test_budgeted_training_has_a_portable_record(self):
        fit = Fit(worlds=8, batches=4, steps=10)
        settings = ("direct", 271, fit)
        brain, report = train(*settings, "cpu", every=3)
        rows = report["curve"]
        self.assertEqual([p["batch"] for p in rows], [3, 4])
        for row in rows:
            self.assertAlmostEqual(row["pump"] + row["motor"], 3, places=5)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fit.json.gz"
            write(path, brain, report)
            restored, info = read(path, expected=settings)
            self.assertEqual(info, report)
            torch.testing.assert_close(
                brain.state_dict(), restored.state_dict(), rtol=0, atol=0
            )
            with self.assertRaises(ValueError):
                read(path, expected=("leaky", 271, fit))
            packet = load(path)
            packet["weights"]["gate.readout.bias"] = [1.0]
            save(path, packet)
            with self.assertRaises(ValueError):
                read(path)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_captured_training_matches_eager(self):
        fit = Fit(worlds=12, batches=6, steps=12)
        settings = ("leaky", 311, fit, "cuda")
        a, x = train(*settings, every=1)
        b, y = train(*settings, graph=True, every=1)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(x["curve"], y["curve"], rtol=0, atol=0)

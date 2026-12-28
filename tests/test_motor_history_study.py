import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.experiments import motor_history as m


class FeedbackStudy(unittest.TestCase):
    def test_measurement_rejects_early_or_impossible_updates(self):
        totals = torch.zeros(6, 3, dtype=torch.double)
        counts = torch.zeros(6, 7, dtype=torch.double)
        counts[:4, 0] = 4
        for arm in m.ARMS:
            m.inspect_weights(totals.tolist(), arm, counts, 4)
            for t in (0, 1, 5):
                x = totals.clone()
                x[t, 0] = 1
                with self.assertRaises(ValueError):
                    m.inspect_weights(x.tolist(), arm, counts, 4)
        totals[2, 1] = 0.25
        m.inspect_weights(totals.tolist(), "learn", counts, 4)
        for arm in ("frozen", "late"):
            with self.assertRaises(ValueError):
                m.inspect_weights(totals.tolist(), arm, counts, 4)
        with self.assertRaises(ValueError):
            m.engine(None, "unknown", m.Body())

    def test_five_independent_fits_and_archive_integrity(self):
        seed = m.r.SEEDS[0]
        design = m.r.Design(worlds=9, batches=1, steps=7, first=192001)
        model = m.r.h.create("immediate", 192001)
        with (
            TemporaryDirectory() as tmp,
            patch.object(m.r.h, "read", return_value=model),
        ):
            root = Path(tmp)
            m.save(root / f"immediate-{seed}.json.gz", {"name": "source"})
            opts = {
                "root": root,
                "out": root / "trial",
                "seeds": [seed],
                "design": design,
            }
            out = m.study(**opts)[seed]
            m.study(**opts, reproduce=True)
            m.study(**opts, audit=True)
            report = m.summarize(dict.fromkeys(m.r.SEEDS, out), repeats=12)
            self.assertEqual(report["units"], 5)
            self.assertEqual(
                report["estimates"][m.PRIMARY]["mean"], out[m.PRIMARY].tolist()
            )
            self.assertTrue(
                torch.equal(out["anchor.learn.lifetime"], out["anchor.learn.early"])
            )
            path = opts["out"] / f"learn-{seed}.json.gz"
            archive = m.load(path)
            archive["records"]["anchor3"][0]["physical"]["counts"][2][1] += 1
            m.save(path, archive)
            with self.assertRaises(ValueError):
                m.study(**opts, audit=True)
            m.save(root / f"immediate-{seed}.json.gz", {"name": "modified"})
            with self.assertRaises(ValueError):
                m.study(**opts, resume=True)

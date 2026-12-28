import tempfile
import unittest
from pathlib import Path

import torch

from alife.analysis.contacts import pack
from alife.experiments import sampling as s
from alife.experiments.archive import load, save


class CollectAndRead(unittest.TestCase):
    def test_irrelevant_first_contact_and_blended_spectra(self):
        task = s.x.a.TASK
        x = torch.zeros(6, 1, 1, task.feature_width)
        x[0, :, :, 4] = 1
        x[1:3, :, :, 0] = 1
        x[3, :, :, 1] = 1
        x[4, :, :, 2] = 1
        x[2, :, :, task.channels] = 1
        feedback = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
        ).view(6, 1, 1, 2)
        h = pack(x, feedback, 3, offset=190)
        before = s.describe(h, task, 190)
        self.assertEqual(before.tolist(), [[2, 3, 4, 1, 2, 1, 1]])
        muted = pack(x, torch.zeros_like(feedback), 3)
        self.assertFalse(s.describe(muted, task, 0).any())

    def test_components_add_up_for_all_interactions(self):
        for data in ([0.0, 1.0, 2.0, 3.0], [0.5, 0.9, 0.3, 2.0], [0.5, 1.5, 1.5, 0.5]):
            summary = s.decompose(*data)
            self.assertAlmostEqual(
                summary["collection"] + summary["interpretation"], data[-1] - data[0]
            )
        baseline = s.decompose(1, 2, 4, 5)
        self.assertEqual(baseline["interaction"], 0)
        self.assertEqual(baseline["interpretation"], 1)
        self.assertEqual(baseline["collection"], 3)

    def exercise(self, device):
        assay = s.x.Assay(lives=6, blocks=2, block=14, queries=4, world_seed=157003)
        seed = s.SEEDS[0]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            rows = s.study(s.x.DEFAULT, out, device, seeds=[seed], assay=assay)
            self.assertEqual(
                rows, s.study(s.x.DEFAULT, out, seeds=[seed], assay=assay, audit=True)
            )
            summary = s.summarize(rows)
            self.assertEqual(summary["effects"]["units"], 1)
            self.assertEqual(rows[0]["max_error"], 0)
            path = out / f"{seed}.json.gz"
            data = load(path)
            data["lives"]["leaky.material.switch"]["readers"]["leaky"][1][0] += 50
            save(path, data)
            with self.assertRaisesRegex(ValueError, "Own replay"):
                s.study(s.x.DEFAULT, out, seeds=[seed], assay=assay, audit=True)

    def test_full_replay_cpu(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_full_replay_cuda(self):
        self.exercise("cuda")

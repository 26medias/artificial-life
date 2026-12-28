import unittest
from pathlib import Path

import torch

from alife.experiments import rivals
from alife.experiments.archive import load
from tools.check_lineage_transfer import difference, summarize


class DeviceReplay(unittest.TestCase):
    def test_detect_first_change_separately_from_identity_turnover(self):
        trace = torch.zeros(2, 4, 1, 2, 4, dtype=torch.long)
        trace[1, 1, 0, 0, 1] = 1
        trace[1, 2, 0, 1, 0] = 2
        trace[1, 2, 0, 1, 1] = 3
        data = summarize(trace)
        self.assertEqual(data["decisions"], 8)
        self.assertEqual(data["same_occupant"], 7)
        self.assertEqual(data["different_commands"], 1)
        self.assertEqual(data["first_disagreement"], [2])

    def test_reconcile_paired_replay_with_both_source_histories(self):
        root = Path("results/lineage-test")
        data = load(root / "device.json")
        arm, seed = "immediate.anchor.no_export", data["seed"]
        for device, folder in (("cpu", root / "cpu"), ("cuda", root)):
            report = rivals.trial(seed, arm, folder, audit=True)
            source = load(folder / f"{arm}-{seed}.json.gz")
            self.assertEqual(data["origin"], source["settings"]["origin"])
            self.assertEqual(data["ground"], source["settings"]["seed"])
            self.assertEqual(device, source["device"])
            records = data[device]
            self.assertEqual(len(records), 2)
            for record, history in zip(records, source["records"], strict=True):
                sizes = [[x[-1] for x in pair] for pair in history[-1]]
                count = sum(x[2] for pair in history[-1] for x in pair)
                self.assertEqual(record["decisions"], count)
                self.assertEqual(record["same_occupant"], count)
                self.assertEqual(record["different_commands"], 0)
                self.assertEqual(record["first_disagreement"], [0] * len(sizes))
                self.assertEqual(record["source_count"], sizes)
                self.assertEqual(record["copy_count"], sizes)
            self.assertAlmostEqual(
                report["advantage"][-1].item(), difference(records, "copy_count")
            )

import json
import unittest
from pathlib import Path

import torch

from alife.analysis.abrasion import replay
from alife.experiments import abrasion as a
from alife.experiments.archive import load
from examples.record_surface import ABRASION, disk, peers


class RecordedSurface(unittest.TestCase):
    def check(self, name, short):
        record = json.loads(Path(f"docs/records/surface-{name}.json").read_text())
        self.assertEqual(record["rings"], short["rings"])
        for panel, expected in zip(record["panels"], short["panels"], strict=True):
            for k in ("layers", "rings", "frames"):
                self.assertEqual(panel[k][: len(expected[k])], expected[k])
        return record

    def test_ground_and_motor_disturbances_shared_at_the_start(self):
        record = self.check("peers", peers(steps=3))
        left, right = record["panels"]
        self.assertEqual(left["layers"][0], right["layers"][0])
        self.assertEqual(left["frames"][0][1], right["frames"][0][1])
        for x, y in zip(left["frames"][0][2], right["frames"][0][2], strict=True):
            self.assertEqual(x[:5], y[:5])
        self.assertFalse(any(body[6] for row in right["frames"] for body in row[2]))
        self.assertTrue(any(body[6] for body in left["frames"][0][2]))
        self.assertEqual(record["startTick"], 97)

    def test_display_shift_and_running_totals(self):
        sample = self.check("disk", disk(steps=20))
        self.assertEqual(sample["markerShape"], "disk")
        self.assertTrue(sample["initialField"])
        weights = a.validate(load(ABRASION / "rough-176101.json"), 176101, "rough")
        for panel, k in zip(sample["panels"], ("rough", "smooth"), strict=True):
            engine = a.build(weights[None], track=a.TRACKS[k])
            measurements = replay(engine, 176401, 1, 20)
            frame = panel["frames"][20]
            for i, name in enumerate(("intake", "alone", "displaced")):
                self.assertAlmostEqual(
                    frame[1][i], float(measurements[name][0]), places=5
                )
            center = torch.tensor(frame[2][0][1:3])
            marker = torch.tensor(frame[3][0][:2])
            self.assertLess(float((center - marker).norm()), 0.23)
            self.assertLess(float((center - a.TRACK.side / 2).norm()), 0.4)
        self.assertEqual(sample["startTick"], 19)

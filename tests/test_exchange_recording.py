import json
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, receptor_ring
from examples.record_exchange import record


class DirectionalRecordingTests(unittest.TestCase):
    def test_ring_validation_and_optional_center(self):
        x = torch.tensor([[0.0, 0.25, 1.0, -0.25]])
        r = receptor_ring("Pressure", x, limits=(-0.1, 0.1), center=True)
        self.assertEqual(r.spec["tips"], 3)
        self.assertEqual(r.samples, x.tolist())
        f = Frame(0, [1], [[0, 0.5, 0.5, 0.1, 0]], [], rings=(r,))

        def make(g):
            return comparison(
                "sample",
                ("a", [f]),
                ("b", [g]),
                extent=(1, 1),
                periodic=False,
                metrics=["speed"],
            )

        pair = make(f)
        self.assertNotIn("field", pair)
        self.assertEqual(pair["panels"][0]["rings"], [[x.tolist()]])
        for g in [
            replace(f, rings=()),
            replace(f, bodies=[]),
            replace(f, rings=(replace(r, spec={**r.spec, "name": "unrelated"}),)),
        ]:
            with self.assertRaises(ValueError):
                make(g)
        for bad in (x[0], x[:, :1], x * float("nan"), torch.zeros(1, 66)):
            with self.assertRaises(ValueError):
                receptor_ring("x", bad, limits=(0, 1), center=True)

    def test_replay_matches_archive_with_one_changed_reserve_reading(self):
        data = record("sensing", steps=6)
        archive = json.loads(Path("docs/records/exchange-sensing.json").read_text())
        for panel, ref in zip(data["panels"], archive["panels"], strict=True):
            for key in ["layers", "rings", "frames"]:
                self.assertEqual(panel[key], ref[key][:7])
        a, b = data["panels"]
        self.assertIn([4, "First different choice"], data["landmarks"])
        self.assertEqual(a["rings"][:5], b["rings"][:5])
        self.assertEqual(a["frames"][0], b["frames"][0])
        main, hidden = [p["frames"][1][1] for p in [a, b]]
        self.assertEqual(main[3], hidden[3])
        self.assertAlmostEqual(main[2] - hidden[2], 49.5, delta=0.13)
        self.assertEqual(a["frames"][2][1][2:], b["frames"][2][1][2:])
        self.assertNotEqual(main[0], hidden[0])

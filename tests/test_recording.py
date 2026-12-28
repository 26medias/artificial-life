import base64
import json
import unittest
from pathlib import Path

import torch

from alife.analysis.recording import (
    Frame,
    comparison,
    population_rows,
    receptor_ring,
    scalar_field,
)
from examples.record_anticipation import record as anticipation
from examples.record_contact import ROOT as POLICIES
from examples.record_contact import record as contact
from examples.record_grazing import record as grazing
from examples.record_motor import record as motor
from examples.record_movement import ROOT, record
from examples.record_pursuit import record as pursuit
from examples.record_resemblance import record as resemblance
from examples.record_succession import record as succession


class RecordingTests(unittest.TestCase):
    def test_sensory_history_and_score_only_intervention(self):
        pairs = []
        for name, swapped in (("cues", False), ("swap", True)):
            archive = json.loads(
                Path(f"docs/records/anticipation-{name}.json").read_text()
            )
            pair = anticipation(exchange=swapped)
            self.assertEqual(pair, archive)
            self.assertFalse(pair["optics"]["relative"])
            pairs.append(pair["panels"])
        (first, second), (source, target) = pairs
        self.assertEqual(first["frames"], source["frames"])
        self.assertEqual(source["frames"][:44], target["frames"][:44])
        self.assertEqual(source["rings"][:44], target["rings"][:44])
        self.assertEqual(
            second["frames"][44][2][0][9:13], target["frames"][44][2][0][9:13]
        )
        self.assertNotEqual(
            source["frames"][44][2][0][9:13], target["frames"][44][2][0][9:13]
        )
        self.assertEqual(source["frames"][44][3], target["frames"][44][3])
        self.assertEqual(source["frames"][44][1][2], 6)
        self.assertEqual(source["frames"][48][1][2], 7)
        self.assertEqual(target["frames"][-1][1][2], 6)

    def test_population_rows_keep_parents_within_inherited_types(self):
        original = [[7, 2, 1, 0.1, 0, 2], [8, 1, 1, 0.1, 0, -1]]
        rows = population_rows(original, [1, 0], 2, parent_property=0)
        self.assertEqual([(r[0], r[-1]) for r in rows], [(15, 5), (16, -1)])
        self.assertEqual(original[0][0], 7)
        self.assertEqual(original[0][-1], 2)
        for labels in ([1], [1, 2], [True, 0]):
            with self.assertRaises(ValueError):
                population_rows(original, labels, 2)
        with self.assertRaises(ValueError):
            population_rows(original, [1, 0], 2, parent_property=-1)

    def test_two_types_occupy_the_same_slots_and_can_be_followed(self):
        data = json.loads(Path("docs/records/succession-mixed.json").read_text())
        prefix = succession(steps=64)
        self.assertEqual(prefix["populations"], data["populations"])
        for a, b in zip(data["panels"], prefix["panels"], strict=True):
            for name in ("layers", "frames"):
                self.assertEqual(a[name][:17], b[name])
            self.assertEqual(b["frames"][0][1], [7, 7, 14, 1])
        with self.assertRaises(ValueError):
            succession(steps=6)

    def test_centerless_rotating_field_matches_the_sensor_archive(self):
        data = json.loads(Path("docs/records/grazing-transfer.json").read_text())
        prefix = grazing(steps=3)
        self.assertEqual(prefix["field"], data["field"])
        self.assertEqual(prefix["rings"], data["rings"])
        self.assertFalse(data["field"]["center"])
        self.assertTrue(data["field"]["relative"])
        self.assertEqual(data["field"]["tips"], 24)
        for a, b in zip(data["panels"], prefix["panels"], strict=True):
            for name in ("layers", "frames", "rings"):
                self.assertEqual(a[name][:4], b[name])
        plane = torch.zeros(3, 3)
        samples = torch.zeros(2, 1)
        kwargs = {"limits": (0, 1), "samples": samples, "span": 0.2}
        single = scalar_field("One", plane, center=False, **kwargs)
        self.assertEqual(single.spec["tips"], 1)
        for bad in ({}, {"center": 1}, {"relative": "north", "center": False}):
            with self.assertRaises(ValueError):
                scalar_field("Missing", plane, **bad, **kwargs)
        with self.assertRaises(ValueError):
            scalar_field("Absent", plane, relative=True, limits=(0, 1))
        with self.assertRaises(ValueError):
            receptor_ring("Light", samples, limits=(0, 1), relative=1)

    def test_recording_preserves_the_matched_encounters(self):
        for case in ("frequent", "rare"):
            pair = resemblance(case)
            saved = json.loads(
                Path(f"docs/records/resemblance-{case}.json").read_text()
            )
            self.assertEqual(saved, pair)
            a, b = pair["panels"]
            self.assertEqual(a["frames"][:28], b["frames"][:28])
            self.assertEqual(a["rings"][:28], b["rings"][:28])
            self.assertEqual(a["frames"][28][3], b["frames"][28][3])
            if case == "rare":
                self.assertEqual(a["frames"], b["frames"])
                self.assertEqual(a["rings"], b["rings"])
            else:
                self.assertGreater(a["rings"][28][0][0][0], 0.8)
                self.assertEqual(b["rings"][28][0][0][0], 0)

    def test_short_record_matches_packaged_history(self):
        short = record(ROOT, 3001, "free", steps=10)
        archived = json.loads(Path("docs/records/free-3001.json").read_text())
        for a, b in zip(short["panels"], archived["panels"], strict=True):
            for row, expected in zip(a["frames"], b["frames"][:10], strict=True):
                self.assertEqual(row[0], expected[0])
                for x, y in zip(row[1], expected[1], strict=True):
                    self.assertAlmostEqual(x, y, places=4)

    def test_contact_is_the_held_out_probe(self):
        path = Path("docs/records/encounter-contact-503.json")
        archived = json.loads(path.read_text())
        recorded = contact(POLICIES, 503, "contact")
        for a, b in zip(recorded["panels"], archived["panels"], strict=True):
            for x, y in zip(a["frames"], b["frames"], strict=True):
                self.assertEqual(x[0], y[0])
                for m, n in zip(x[1], y[1], strict=True):
                    self.assertAlmostEqual(m, n, places=4)
                self.assertEqual(x[2][0][:5], y[2][0][:5])
        left, right = recorded["panels"]
        self.assertEqual(left["frames"][14][3], right["frames"][14][3])
        self.assertEqual(left["frames"][6][1][0], 1)
        self.assertEqual(right["frames"][6][1][0], -1)

    def test_recorded_pursuit_follows_both_lives(self):
        path = Path("docs/records/pursuit-fast-503.json")
        archived = json.loads(path.read_text())
        recorded = pursuit(Path("results"), "appearance", 503, "fast")
        for a, b in zip(recorded["panels"], archived["panels"], strict=True):
            for x, y in zip(a["frames"], b["frames"], strict=True):
                self.assertEqual(x[0], y[0])
                self.assertEqual([v[0] for v in x[2]], [v[0] for v in y[2]])
                for m, n in zip(x[1], y[1], strict=True):
                    self.assertAlmostEqual(m, n, places=4)
                for u, v in zip(x[2], y[2], strict=True):
                    for m, n in zip(u, v, strict=True):
                        self.assertAlmostEqual(m, n, places=4)

    def test_field_matches_the_predecision_stock_and_receptors(self):
        archived = json.loads(Path("docs/records/motor-reversal.json").read_text())
        prefix = motor("reversal", ticks=4)
        self.assertEqual(archived["field"], prefix["field"])
        for a, b in zip(archived["panels"], prefix["panels"], strict=True):
            self.assertEqual(a["layers"][:4], b["layers"])
            self.assertEqual(a["frames"][:4], b["frames"])

    def test_neural_regulation_is_recorded_at_the_decision(self):
        archived = json.loads(Path("docs/records/motor-regulated.json").read_text())
        pair = motor("regulated", ticks=333)
        self.assertEqual(pair["metrics"], archived["metrics"])
        self.assertEqual(pair["properties"], archived["properties"])
        left, right = pair["panels"]
        self.assertEqual(left["frames"][320][1], right["frames"][320][1])
        self.assertNotEqual(left["frames"][321][1], right["frames"][321][1])
        for a, b in zip(pair["panels"], archived["panels"], strict=True):
            for t in [0, 319, 320, 321, 332]:
                self.assertEqual(a["layers"][t], b["layers"][t])
                for section in (1, 2):
                    actual, expected = [panel["frames"][t][section] for panel in (a, b)]
                    torch.testing.assert_close(
                        torch.tensor(actual),
                        torch.tensor(expected),
                        atol=0.0001,
                        rtol=0,
                    )

    def test_map_uses_row_major_pixels_without_changing_field(self):
        x = torch.tensor([[0.0, 0.2, 0.4], [0.6, 0.8, 1.0]])
        before = x.clone()
        layer = scalar_field("Density", x, limits=(0, 1))
        self.assertEqual(layer.spec["cells"], [2, 3])
        self.assertEqual(
            list(base64.b64decode(layer.pixels)), [0, 153, 51, 204, 102, 255]
        )
        torch.testing.assert_close(x, before)
        with self.assertRaises(ValueError):
            scalar_field("Bad", x, limits=(0, 0))
        with self.assertRaises(ValueError):
            scalar_field("Bad", x, limits=(0, 1), span=0.1)
        a = Frame(0, [0.5], [], [], layer)
        b = Frame(0, [0.5], [], [])
        with self.assertRaises(ValueError):
            comparison(
                "different",
                ("a", [a]),
                ("b", [b]),
                extent=(2, 3),
                periodic=True,
                metrics=["x"],
            )

    def test_reject_mismatched_times_and_channels(self):
        a = Frame(0, [0.5], [], [])
        b = Frame(1, [0.5], [], [])
        with self.assertRaises(ValueError):
            comparison(
                "measure",
                ("a", [a]),
                ("b", [b]),
                extent=(4, 4),
                periodic=True,
                metrics=["value"],
            )
        with self.assertRaises(ValueError):
            comparison(
                "measure",
                ("a", [a]),
                ("b", [a]),
                extent=(4, 4),
                periodic=True,
                metrics=["x", "y"],
            )


if __name__ == "__main__":
    unittest.main()

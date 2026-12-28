import json
import unittest
from pathlib import Path

from alife.analysis.recording import Frame, comparison
from examples.record_contact import ROOT as POLICIES
from examples.record_contact import record as contact
from examples.record_movement import ROOT, record
from examples.record_pursuit import record as pursuit


class RecordingTests(unittest.TestCase):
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

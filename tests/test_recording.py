import json
import unittest
from pathlib import Path

from alife.analysis.recording import Frame, comparison
from examples.record_movement import ROOT, record


class RecordingTests(unittest.TestCase):
    def test_short_record_matches_packaged_history(self):
        short = record(ROOT, 3001, "free", steps=10)
        archived = json.loads(Path("docs/records/free-3001.json").read_text())
        for a, b in zip(short["panels"], archived["panels"], strict=True):
            for row, expected in zip(a["frames"], b["frames"][:10], strict=True):
                self.assertEqual(row[0], expected[0])
                for x, y in zip(row[1], expected[1], strict=True):
                    self.assertAlmostEqual(x, y, places=4)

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

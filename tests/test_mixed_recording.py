import json
import unittest
from pathlib import Path

from examples.record_mixed_travel import NAME, record


class FamilyReplay(unittest.TestCase):
    def test_recreate_the_first_two_captures(self):
        saved = json.loads((Path("docs/records") / NAME).read_text())
        early = record(steps=46)
        for key in ("optics", "metrics", "properties", "focusBody", "startTick"):
            self.assertEqual(saved[key], early[key])
        for panel, replay in zip(saved["panels"], early["panels"], strict=True):
            for key in ("frames", "layers", "rings"):
                self.assertEqual(panel[key][:47], replay[key])
        a, b = saved["panels"]
        self.assertEqual(a["frames"][:39], b["frames"][:39])
        self.assertEqual(a["frames"][46][1], [6, 6, 12, 0])
        self.assertEqual(b["frames"][46][1], [7, 7, 14, 0])
        for t, identity, parent in ((159, 42, 15), (252, 51, 42)):
            row = next(x for x in b["frames"][t][2] if x[0] == identity)
            self.assertEqual(row[5:7], [0, parent])
            self.assertEqual(row[8], 5)

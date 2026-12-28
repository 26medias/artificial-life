import json
import unittest
from pathlib import Path

from examples.record_roaming import recording


class RoamingRecording(unittest.TestCase):
    def test_recreate_both_sides_from_the_same_first_meal(self):
        saved = json.loads(Path("docs/records/roaming.json").read_text())
        recreated = json.loads(json.dumps(recording()))
        self.assertEqual(saved, recreated)

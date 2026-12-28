import json
import unittest
from pathlib import Path

from examples.record_risk import recording


class RiskRecording(unittest.TestCase):
    def test_recreate_selected_survivors_and_their_counterfactual(self):
        saved = json.loads(Path("docs/records/risk.json").read_text())
        self.assertEqual(json.loads(json.dumps(recording())), saved)
        self.assertIn("Pair 2 was the first of 64", saved["guide"][-1])

"""The anatomy diagram is a view of one engine step with real interventions."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from examples import anatomy


class Blueprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = anatomy.capture()

    def test_all_three_originals_and_edits_use_measured_values(self):
        archive = json.loads(anatomy.BROWSER.read_text())
        self.assertEqual(self.cases.keys(), archive.keys())

        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    compare(a[k], b[k])
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            elif isinstance(a, float):
                self.assertAlmostEqual(a, b, places=5)
            else:
                self.assertEqual(a, b)

        compare(self.cases, archive)
        for case in self.cases.values():
            self.assertEqual(
                tuple(case["parts"]), ("sensor", "controller", "body", "habitat")
            )
            for part in case["parts"].values():
                self.assertTrue(Path(part["file"]).is_file())
            for kind in ("original", "changed"):
                start, end = (case[kind][k] for k in ("before", "after"))
                self.assertEqual(end["tick"], start["tick"] + 1)
                self.assertEqual(end["uid"], start["uid"])

    def test_explanation_reports_what_the_engine_did(self):
        text = anatomy.explain(self.cases)
        for phrase in (
            "from pad 11 to pad 10",
            "stays on pad 11",
            "27.5° left",
            "2.4° right",
            "Rooted Nori opens arm 4",
            "moves 1.2 units",
            "Antennae → Turning → Legs → Clearing",
        ):
            self.assertIn(phrase, text)
        # The summary must use the actual outcome, even when a body cannot
        # carry out the turn the controller asked for.
        cases = deepcopy(self.cases)
        changed = cases["beetle"]["changed"]
        changed["after"]["body"]["phi"] = changed["before"]["body"]["phi"]
        message = anatomy.explain(cases)
        self.assertIn("keeps the same heading", message)
        self.assertNotIn("2.4° right", message)

    def test_the_environment_can_change_the_hop_without_memory(self):
        pair = self.cases["hopper"]
        a, b = pair["original"], pair["changed"]
        self.assertEqual(a["before"]["memory"], {})
        self.assertEqual(a["before"]["body"], b["before"]["body"])
        self.assertNotEqual(a["before"]["observations"], b["before"]["observations"])
        self.assertEqual([x["after"]["body"]["node"] for x in [a, b]], [10, 11])
        self.assertEqual(a["before"]["events"], b["before"]["events"])

    def test_the_sensor_changes_a_turn_before_a_collision(self):
        pair = self.cases["beetle"]
        a, b = pair["original"]["before"], pair["changed"]["before"]
        self.assertEqual(a["body"], b["body"])
        self.assertEqual(a["memory"], b["memory"])
        x, y = a["observations"]["readings"], b["observations"]["readings"]
        self.assertEqual(x[:3], y[:3])
        self.assertEqual((x[3:], y[3:]), ([1.0, 1.0, 0.0], [0.0, 0.0, 0.0]))
        self.assertLess(a["actions"]["turn"], 0)
        self.assertGreater(b["actions"]["turn"], 0)
        self.assertEqual(a["events"], b["events"])
        self.assertFalse(a["events"]["blocked"])
        self.assertEqual(
            pair["changed"]["after"]["observations"]["readings"][3:5], [1.0, 1.0]
        )

    def test_same_measurement_and_action_different_body(self):
        pair = self.cases["feeder"]
        a, b = pair["original"], pair["changed"]
        for k in ("actions", "memory", "observations", "signals", "events", "body"):
            self.assertEqual(a["before"][k], b["before"][k])
        self.assertEqual(a["before"]["actions"]["intake"], 4)
        self.assertNotEqual(a["before"]["intents"], b["before"]["intents"])
        self.assertNotEqual(a["after"]["observations"], b["after"]["observations"])
        self.assertEqual(a["after"]["memory"], b["after"]["memory"])
        self.assertEqual(
            b["after"]["body"]["position"], b["before"]["events"]["contact"]
        )

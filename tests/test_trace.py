import io
import json
import tempfile
import unittest
from pathlib import Path

from alife.core.trace import Life, inspect_life, write_life
from alife.experiments.adaptation import export
from alife.habitats.sampling import Trial, assay
from alife.neural.sites import SiteBrain, SiteSpec
from examples.experience import experiment
from tests.test_evaluation import Succession


class HistoryTests(unittest.TestCase):
    def test_life_identity_persists_across_replacement(self):
        trial = Trial()
        sim = assay(SiteBrain(SiteSpec()), trial, slots=2)
        sim.habitat = Succession(trial)
        state = sim.start(seed=58)
        for _ in range(4):
            state = sim(state).state
        exchange = sim(state)
        group = "subjects"
        child, old, parent = Life(group, 0, 2), Life(group, 0, 1), Life(group, 0, 0)
        self.assertIsNone(inspect_life(child, state, exchange))
        self.assertTrue(inspect_life(old, state, exchange)["died"])
        self.assertEqual(inspect_life(parent, state, exchange)["children"], [2])
        after = sim(exchange.state)
        stream = io.StringIO()
        self.assertFalse(write_life(stream, old, exchange.state, after))
        self.assertTrue(
            write_life(
                stream,
                child,
                exchange.state,
                after,
                fields=["memory", "genes", "intents"],
            )
        )
        data = json.loads(stream.getvalue())
        self.assertEqual(data["age"], 0)
        self.assertEqual(data["parent"], 0)
        self.assertFalse(data["memory"]["experienced"])
        with self.assertRaises(ValueError):
            inspect_life(child, state, after)

    def test_replay_after_export(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            policy = root / "policy.json.gz"
            export(policy, SiteBrain(SiteSpec()), {"seed": 9, "method": "hybrid"})
            self.assertTrue(experiment(policy, root, tick=13)["reproduced"])
            actual = (root / "actual.jsonl").read_text().splitlines()
            changed = (root / "counterfactual.jsonl").read_text().splitlines()
            self.assertEqual(len(actual), 19)
            a, b = [json.loads(x[0]) for x in [actual, changed]]
            self.assertEqual(a["observations"]["sites"], b["observations"]["sites"])
            self.assertNotEqual(
                a["observations"]["feedback"], b["observations"]["feedback"]
            )
            self.assertEqual(a["body"]["balance"], b["body"]["balance"])


if __name__ == "__main__":
    unittest.main()

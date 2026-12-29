"""Check the chapter on training against both original archives and every chase."""

import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import risk
from alife.experiments.archive import load
from tools import swim_checkpoints as c
from tools import swimming_report as r


class Stages(unittest.TestCase):
    def test_frozen_vision_endpoints_and_training_records(self):
        for seed in risk.SEEDS:
            row = load(c.OUT / f"{seed}.json")
            c.audit(seed, row)
            t = row["training"]
            self.assertEqual((t["clips"], t["worlds"], t["steps"]), (256000, 128, 64))
            self.assertEqual((len(t["contactLoss"]), len(t["alive"])), (40, 48))
            self.assertTrue(
                all(not k.startswith(("eye.", "value.")) for k in row["stages"]["0"])
            )
        bad = deepcopy(row)
        bad["stages"]["500"]["rest.bias"] = "AAAA"
        with self.assertRaises(ValueError):
            c.audit(seed, bad)
        row["stages"]["1200"] = row["stages"]["400"]
        with self.assertRaises(ValueError):
            c.audit(seed, row)

    def test_observation_of_an_update_preserves_the_optimizer(self):
        seed = risk.SEEDS[0]
        options = {
            "fit": replace(risk.FIT, worlds=3, batches=2),
            "cfg": replace(risk.SCENE, steps=4),
        }
        stages = {}

        def capture(n, model):
            stages[n] = c.motor(model)

        actual = risk.train(seed, "buffered", checkpoint=capture, **options)
        expected = risk.train(seed, "buffered", **options)
        self.assertEqual(actual, expected)
        self.assertEqual(list(stages), [0, 2])
        self.assertNotEqual(stages[0], stages[2])
        self.assertEqual(
            stages[2], c.motor(risk.validate(actual, seed, "buffered", **options))
        )

    def test_every_row_in_the_browser_and_measurements(self):
        records = load(r.ROOT / "trials.json.gz")
        stages, results, counts, summary = r.analyze(records)
        self.assertEqual(len(stages), 104)
        self.assertEqual(counts, load(Path("docs/swimming-results.json")))
        self.assertEqual(summary, load(r.ROOT / "summary.json"))
        self.assertEqual([row["network"] for row in results], list(risk.SEEDS))
        self.assertEqual(summary["primary"]["positive"], 2)
        self.assertEqual(summary["primary"]["negative"], 3)
        self.assertEqual(summary["stages"][6]["both"], 1792)
        self.assertEqual(summary["stages"][11]["only_a"], 784)
        self.assertEqual(sum(x["a"] + x["b"] for x in stages), 42792)
        self.assertEqual(summary["stages"][12]["only_a"], 497)

    def test_reject_malformed_trials(self):
        data = load(r.ROOT / "trials.json.gz")[0]
        trace = c.traces(data["policy"])
        for field, value in [(0, 0), (0, 1), (0, -40), (2, 1.01), (3, torch.inf)]:
            bad = deepcopy(data)
            bad["rows"]["100"][0][field] = value
            with self.assertRaises(ValueError):
                r.summarize(data["policy"], bad, trace)
        data["rows"]["0"].pop()
        with self.assertRaises(ValueError):
            r.summarize(data["policy"], data, trace)

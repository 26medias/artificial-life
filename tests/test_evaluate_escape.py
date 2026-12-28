import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from alife.experiments import escape as e
from alife.experiments import evaluate_escape as testbed
from alife.experiments.archive import load

SEED = e.SEEDS[0]
ASSAY = testbed.Assay(pairs=6, lives=7)


class ImageResponse(unittest.TestCase):
    def setUp(self):
        self.model = e.create(SEED, "history")
        self.probe = testbed.Encounter(ASSAY, "cpu")
        self.start = self.probe.histories(self.model, (8,))[8]

    def test_equal_trainable_start_and_distinct_frozen_eyes(self):
        other = e.create(SEED, "snapshot")
        torch.testing.assert_close(e.actor(self.model), e.actor(other), rtol=0, atol=0)
        self.assertTrue(
            any(
                not torch.equal(a, b)
                for a, b in zip(
                    self.model.codec.parameters(), other.codec.parameters(), strict=True
                )
            )
        )
        for model in (self.model, other):
            self.assertEqual(
                sum(w.numel() for w in model.parameters() if w.requires_grad), 13916
            )
            self.assertFalse(any(w.requires_grad for w in model.codec.parameters()))
        with self.assertRaises(ValueError):
            e.create(SEED, "history", task=replace(e.TASK, measure_speed=True))

    def test_save_and_validate_the_right_eye(self):
        fit = replace(e.FIT, batches=2, worlds=8)
        task = replace(e.TASK, steps=6)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for audit in (False, True):
                e.study(
                    root,
                    seeds=(SEED,),
                    modes=("history",),
                    task=task,
                    fit=fit,
                    audit=audit,
                )
            raw = load(root / f"history-{SEED}.json.gz")
            self.assertEqual(raw["private_bytes"], 5776)
            self.assertFalse(any(name.startswith("codec.") for name in raw["weights"]))
            with self.assertRaises(ValueError):
                e.validate(
                    {**raw, "eye": "swapped"}, SEED, "history", task=task, fit=fit
                )

    def test_shared_first_image_and_secretion_clock(self):
        trials = {}
        for case in ("approach", "retreat", "miss", "sudden"):
            path = []

            def capture(t, fields, body, obs, decision, records=path):
                if t <= 0:
                    records.append((obs, decision))

            self.probe.run_path(
                self.model, self.start, testbed.CASES[case], capture=capture
            )
            self.assertEqual(len(path), 4)
            for obs, choice in path[:3]:
                self.assertFalse(choice.actions["motor"].any())
                self.assertEqual(bool(obs["spectrum"].any()), case != "sudden")
            trials[case] = path
        for path in trials.values():
            torch.testing.assert_close(
                path[-1][0], trials["approach"][-1][0], atol=0, rtol=0
            )
            for (_, choice), (_, prior) in zip(path, trials["sudden"], strict=True):
                self.assertTrue(
                    torch.equal(choice.memory["phase"], prior.memory["phase"])
                )
        self.assertFalse(
            torch.equal(
                trials["approach"][0][0]["spectrum"],
                trials["retreat"][0][0]["spectrum"],
            )
        )

    def test_previous_contact_and_invalid_controls(self):
        trial = testbed.Pathway("retreat", speed=0.19, distance=0.57)
        with self.assertRaises(ValueError):
            self.probe.run_path(self.model, self.start, trial)
        with self.assertRaises(ValueError):
            testbed.Pathway(preview=2)
        with (
            self.assertRaisesRegex(RuntimeError, "test"),
            testbed.intervene(self.model, "no_head") as arm,
        ):
            self.assertEqual(arm, "intact")
            self.assertFalse(self.model.read_forecast)
            raise RuntimeError("test")
        self.assertTrue(self.model.read_forecast)

    def test_precontact_behavior_and_accounting(self):
        test_model = e.create(SEED, "snapshot")
        with patch.object(e, "TASK", replace(e.TASK, steps=6)):
            paired = testbed.pairs(test_model, ASSAY, "cpu")
            free = testbed.lives(test_model, ASSAY, "cpu")
            raw = {"pairs": paired, "lives": free}
            values = testbed.flatten(testbed.score(raw, "snapshot", ASSAY))
            self.assertEqual(values["naive.contact.gap"], 0)
            self.assertEqual(values["intact_minus.no_motion.net"], 0)
            self.assertEqual(values["no_regulation.approach.drive1.harm"], 0)
            self.assertAlmostEqual(
                values["free.ordinary.net"],
                values["free.ordinary.gain"]
                - values["free.ordinary.harm"]
                - 6 * e.TASK.cost * values["free.ordinary.active"],
            )
            row = {"history": values, "snapshot": values}
            report = testbed.summarize([row, row], repeats=64)
            self.assertEqual(
                report["estimates"]["history_minus_snapshot.free.ordinary.net"][
                    "percentiles"
                ],
                [0, 0],
            )
            for name, key in (("naive", "time"), ("no_regulation.approach", "level2")):
                item = paired[name][key][0]
                prev = item[0]
                item[0] = 2 if prev != 2 else 1
                with self.assertRaises(ValueError):
                    testbed.score(raw, "snapshot", ASSAY)
                item[0] = prev
            free["rest"][0][2] = 1
            with self.assertRaises(ValueError):
                testbed.score(raw, "snapshot", ASSAY)

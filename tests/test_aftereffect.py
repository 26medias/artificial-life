import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from alife.analysis.crossover import effects, policy_difference, tape
from alife.experiments import aftereffect as ae
from alife.experiments.archive import load, save

SMALL = ae.Design(pairs=5, delays=(0, 3))


class Crossover(unittest.TestCase):
    def test_pathways_can_push_in_opposite_directions(self):
        matched = torch.tensor([[0.6, 0.2, 0.2]])
        left = torch.tensor([[0.2, 0.6, 0.2]])
        right = torch.tensor([[0.5, 0.2, 0.3]])
        measured = effects(matched, left, right, matched)
        self.assertFalse(measured.total.any())
        torch.testing.assert_close(measured.replay, (right - left) / 2)
        torch.testing.assert_close(measured.replay, -measured.presentation)
        with self.assertRaises(ValueError):
            effects(matched, left, right[0], matched)

    def test_signed_action_projections_and_total_variation(self):
        change = torch.tensor([[0.2, 0.3, -0.5]])
        out = policy_difference(change, torch.tensor([[1.0, -1.0]]))
        for k, v in (("active", -0.2), ("toward", 0.8), ("magnitude", 0.5)):
            self.assertAlmostEqual(out[k].item(), v)
        with self.assertRaises(ValueError):
            policy_difference(change, change)

    def test_replay_keys_only_expose_the_requested_channels(self):
        rows = {
            1: {"one": torch.tensor(0.7), "hidden": torch.tensor(1.4)},
            2: {"one": torch.tensor(0.2)},
        }
        read = tape(rows, [1, 1, 2], ["one"])
        for i, value in enumerate((0.7, 0.7, 0.2)):
            self.assertEqual(set(read(i, {})), {"one"})
            self.assertAlmostEqual(float(read(i, {})["one"]), value)
        with self.assertRaises(ValueError):
            read(3, {})
        with self.assertRaises(ValueError):
            tape(rows, [1, 2], ["hidden"])


class InterruptedApproach(unittest.TestCase):
    def setUp(self):
        self.model = ae.escape.read(ae.ROOT, "history", ae.escape.SEEDS[0])
        self.task = ae.Presentation(self.model, SMALL)

    def test_cue_disappears_and_test_surface_is_independent(self):
        a, b = [self.task.views[path] for path in ae.PATHS]
        for key in (("cue", 0), "blank", "new", "familiar"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        self.assertFalse(
            torch.equal(a["cue", -3]["spectrum"], b["cue", -3]["spectrum"])
        )
        self.assertFalse(torch.equal(a["new"]["spectrum"], a["familiar"]["spectrum"]))
        self.assertTrue(all(not v.any() for v in a["blank"].values()))
        for obs in a.values():
            self.assertFalse(obs["feedback"].any())
            for value in obs.values():
                first, second = value.chunk(2)
                self.assertTrue(torch.equal(first, second))
        with self.assertRaises(ValueError):
            ae.Design(presentation=12, test=12)
        with self.assertRaises(ValueError):
            ae.Design(delays=(0, 0))

    def test_every_signal_follows_its_donor_and_the_hook_is_temporary(self):
        a, r = ae.PATHS
        donor = self.task.run(r)
        before = self.task.run(a)
        mixed = self.task.run(a, donor)
        for key in self.task.order:
            torch.testing.assert_close(
                mixed.outputs[key], donor.outputs[key], atol=0, rtol=0
            )
        self.assertFalse(
            torch.equal(before.probability["new", 3], mixed.probability["new", 3])
        )
        after = self.task.run(a)
        torch.testing.assert_close(
            before.probability, after.probability, atol=0, rtol=0
        )

    def test_probing_does_not_change_later_choices(self):
        other = ae.Presentation(self.model, ae.Design(pairs=SMALL.pairs, delays=(3,)))
        for path in ae.PATHS:
            reference = other.run(path)
            measured = self.task.run(path)
            for key, v in reference.probability.items():
                torch.testing.assert_close(v, measured.probability[key], atol=0, rtol=0)

    def test_identity_presentations_cannot_produce_a_contrast(self):
        a, r = ae.PATHS
        self.task.views[r] = self.task.views[a]
        result = ae.statistics(self.task, *self.task.cross())
        for name, v in result.items():
            if ".approach." not in name and ".retreat." not in name:
                self.assertEqual(v, [0.0, 0.0], name)

    def test_matched_contrasts_and_persistent_records(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            options = {"seeds": ae.escape.SEEDS[:1], "design": SMALL}
            fits = ae.study(out, **options)
            key = "new.total.interaction.active"
            for row in fits[0].values():
                for t in range(2):
                    self.assertAlmostEqual(
                        row[key][t],
                        row["new.regulation.interaction.active"][t]
                        + row["new.presentation.interaction.active"][t],
                    )
                    self.assertGreaterEqual(
                        row["new.total.interaction.magnitude"][t],
                        abs(row[key][t]) - 1e-12,
                    )
            summary = ae.summarize(fits, repeats=32)
            self.assertEqual(summary["units"], 1)
            self.assertEqual(len(summary["estimates"]["history." + key]["mean"]), 2)
            with patch.object(ae, "measure", side_effect=AssertionError):
                self.assertEqual(fits, ae.study(out, **options, resume=True))
            self.assertEqual(fits, ae.study(out, **options, audit=True))
            path = out / f"history-{ae.escape.SEEDS[0]}.json.gz"
            data = load(path)
            data["statistics"][key][0] += 1
            save(path, data)
            with self.assertRaisesRegex(ValueError, "replay"):
                ae.study(out, **options, audit=True)

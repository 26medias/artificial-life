"""Compare intended commands to physical history, excluding future information."""

import unittest
from dataclasses import replace

import torch

from alife.analysis.exploration import DESIGN
from alife.analysis.heading import cosines, measure, references
from alife.experiments import evaluate_odometry as trial
from tools import inspect_heading as study


class HeadingTests(unittest.TestCase):
    def setUp(self):
        self.movement = torch.tensor(
            [[[2, 0]], [[3, 0]], [[3, 0]], [[0, 1]], [[0, -1]]]
        )
        self.bounds = torch.tensor([10, 10])
        self.start = torch.tensor([[0, 0]])
        self.centers = torch.tensor([[[2, 0], [5, 0]]])
        self.events = torch.tensor([[[1, 0]], [[0, 1]], [[0, 0]], [[1, 0]], [[0, 0]]])
        self.stores = torch.tensor(
            [[[16, 15]], [[15, 16]], [[14, 15]], [[16, 14]], [[15, 13]]]
        )

    def history(self, events=None):
        return references(
            self.movement,
            self.start,
            self.centers,
            self.bounds,
            self.events if events is None else events,
            self.stores,
        )

    def test_only_previous_receipts_and_the_lower_store_define_a_target(self):
        back, toward, mask = self.history()
        self.assertEqual(mask.flatten().tolist(), [False, False, True, True, True])
        # A earned at x=2. After two moves the next command leaves x=5.
        self.assertEqual(back[2, 0].tolist(), [-3, 0])
        self.assertTrue(back[2].equal(toward[2]))
        # At x=8 going back 6 is different from going forward 4.
        self.assertEqual(back[3, 0].tolist(), [-6, 0])
        self.assertEqual(toward[3, 0].tolist(), [4, 0])
        # A new pulse switches which nutrient has the lower supply at t=4.
        self.assertEqual(back[4, 0].tolist(), [-3, -1])
        alternative = self.events.clone()
        alternative[3:] = 1 - alternative[3:]
        for x, y in zip(self.history(), self.history(alternative), strict=True):
            self.assertTrue(x[:4].equal(y[:4]))

    def test_rotation_and_periodic_translation_preserve_cosines(self):
        first = cosines(self.movement, *self.history())
        self.assertAlmostEqual(float(first["eligible"]), 0.6)
        self.assertAlmostEqual(float(first["disagree"]), 1 / 3)
        self.assertEqual(first["opposed_center"], 0)
        self.start += self.bounds * 3
        self.centers += self.bounds * 7
        self.assertEqual(first, cosines(self.movement, *self.history()))
        rotated = cosines(self.movement.flip(-1), *(x.flip(-1) for x in self.history()))
        self.assertEqual(first, rotated)

    def test_no_qualifying_step_is_undefined(self):
        row = cosines(self.movement, *self.history(torch.zeros_like(self.events)))
        self.assertEqual(float(row["eligible"]), 0.0)
        self.assertTrue(all(v is None for k, v in row.items() if k != "eligible"))
        with self.assertRaises(ValueError):
            self.history(self.events * 2)
        with self.assertRaises(ValueError):
            cosines(0 * self.movement, *self.history())

    def test_use_commands_for_intent_and_disturbances_for_actual_history(self):
        motor = torch.zeros((5, 1), dtype=torch.long)
        axes = torch.tensor([[[-1, 0], [1, 0]]])
        noise = self.movement - axes[:, 0]
        layout = (self.bounds, self.start, self.centers, axes, noise)
        effects = torch.cat(
            (self.events.sum(-1, keepdim=True), self.events, self.stores), -1
        )
        stats = measure(motor, effects, layout, True, begin=3)
        self.assertEqual(stats["opposed_endpoint"], 1)
        self.assertEqual(stats["opposed_center"], -1)
        self.assertEqual(stats["disagree"], 0.5)
        # Without disturbance, two successive negative commands take the
        # individual farther from each earlier endpoint along the x axis.
        steady = measure(motor, effects, layout, False, begin=3)
        self.assertEqual(steady["endpoint"], -1)
        self.assertEqual(steady["center"], 1)
        with self.assertRaises(ValueError):
            measure(motor, effects, layout, False, begin=5)

    def test_recovery_checks_the_archived_trajectory(self):
        design = replace(DESIGN, worlds=3, period=4, block=2)
        seed = trial.e.SEEDS[0]
        model = trial.e.create(seed)
        from alife.learning.routes import FIT, train

        mixture, encoder, _ = train(
            seed - trial.e.OFFSET, replace(FIT, batches=2, batch=12, check=24)
        )
        data = trial.generate(
            (encoder, model),
            mixture,
            design,
            {"bodies": {"plane": 76, "volume": 86}},
            "cpu",
        )
        rows = study.inspect(data, design)
        self.assertEqual(len(rows), 96)
        self.assertTrue(0 <= float(rows["plane.steady.intact.eligible"]) <= 1)
        data["plane"]["records"]["steady"]["intact"]["positions"] = "broken"
        with self.assertRaisesRegex(ValueError, "Trajectory"):
            study.inspect(data, design)

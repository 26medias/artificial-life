import unittest

import torch

from alife.analysis.interventions import intercept
from alife.experiments.approach import Probe
from alife.experiments.regulation import (
    FEEDBACK,
    LEVELS,
    TEST,
    assay,
    clamp,
    donor,
    report,
)
from alife.neural.navigation import Navigation, Navigator


class RegulationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        self.policy = Navigator(Navigation())
        self.probe = Probe(12, "cpu", seed=64)
        self.reg = self.policy.regulator

    def test_scoped_channels_and_cleanup_on_error(self):
        layout = self.probe.data.layout
        state = self.policy.initial(layout, {})
        x = layout.zeros(self.reg.features)
        base = self.reg(x, state)
        with intercept(self.reg, clamp({3}), start=3):
            suppressed = self.reg(x, state)
            self.assertFalse(suppressed["pool"].any())
            self.assertFalse(suppressed["drive"].any())
            self.assertTrue(base["pool"].ne(0).all())
            torch.testing.assert_close(base["phase"], suppressed["phase"])
            torch.testing.assert_close(self.reg(x, state), base)
        for operation in (lambda t, v: {"pool": x}, lambda t, v: {"missing": x}):
            with self.assertRaises(ValueError), intercept(self.reg, operation):
                self.reg(x, state)
            torch.testing.assert_close(self.reg(x, state), base)

    def test_replay_only_supplies_intended_times_worlds_and_channels(self):
        values = {k: torch.arange(24 * 4).view(24, 1, 4).float() for k in LEVELS}
        history = [{k: x + i for k, x in values.items()} for i in range(TEST)]
        t = FEEDBACK
        twin = donor(history, "twin")
        self.assertIsNone(twin(FEEDBACK - 1, values))
        self.assertIsNone(twin(TEST, values))
        self.assertTrue(twin(t, values)["pool"][0].eq(history[t]["pool"][12]).all())
        same = donor(history, "within")(t, values)
        torch.testing.assert_close(same["pool"][12], history[t]["pool"][23])
        avg = donor(history, "average")(t, values)
        torch.testing.assert_close(*avg["pool"].chunk(2))
        partial = donor(history, "first")(t, values)
        torch.testing.assert_close(
            partial["drive"][12, 0, :2], history[t]["drive"][0, 0, :2]
        )
        torch.testing.assert_close(
            partial["drive"][12, 0, 2:], values["drive"][12, 0, 2:]
        )
        with self.assertRaises(ValueError):
            donor(history[:-1], "first")

    def test_replay_and_block_checks(self):
        full = assay(self.probe, self.policy)
        tables = report(full, 12)
        self.assertEqual(len(tables["novel"]), 16)
        for probe in tables.values():
            self.assertEqual(probe["intact"]["change"]["contact"]["difference"], 0)
        self.assertFalse(self.reg._forward_hooks)
        full["novel"]["intact"]["contact"][0, 0] = 2.0
        with self.assertRaises(ValueError):
            report(full, 12)

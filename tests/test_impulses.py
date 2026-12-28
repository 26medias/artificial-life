import unittest

import torch

from alife.analysis.impulses import record, replace_once
from alife.core import Layout
from alife.neural.regulation import Regulator, reservoirs


class ImpulseTests(unittest.TestCase):
    def test_one_replacement_at_every_origin_matches_separate_full_replays(self):
        layout = Layout(3, 4, torch.device("cpu"))
        module = Regulator(5, 7, reservoirs(3), frames=3, period=2)
        x = torch.randn(14, *layout.shape, 5)
        y = x.roll(1, 1)
        h0 = module.initial(layout)
        tape = record(module, h0, x)
        for restore in ({}, {3: ("pool", "drive")}):
            responses = list(
                replace_once(module, tape, y, start=1, horizon=6, restore=restore)
            )
            self.assertEqual(len(responses), 7)
            for i in range(1, 8):
                current = h0
                for t in range(i + 7):
                    for key in restore.get(t - i, ()):
                        current = {**current, key: tape.states[key][t]}
                    current = module(y[t] if t == i else x[t], current)
                    if t >= i:
                        step = responses[t - i]
                        self.assertEqual(step.lag, t - i)
                        for key, v in current.items():
                            torch.testing.assert_close(
                                step.changed[key][i - 1], v, atol=1e-6, rtol=0
                            )
                            torch.testing.assert_close(
                                step.reference[key][i - 1],
                                tape.states[key][t + 1],
                                rtol=0,
                                atol=0,
                            )
                            if restore and t - i >= 3:
                                torch.testing.assert_close(
                                    v, tape.states[key][t + 1], rtol=0, atol=0
                                )
        self.assertFalse(tape.states["pool"].requires_grad)
        torch.testing.assert_close(tape.states["history"][0], h0["history"])
        with self.assertRaises(ValueError):
            list(replace_once(module, tape, y, horizon=14))
        with self.assertRaises(ValueError):
            list(replace_once(module, tape, y, horizon=2, restore={1: ("unknown",)}))

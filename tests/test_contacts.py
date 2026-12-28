import unittest

import torch

from alife.analysis.contacts import Capture, pack
from alife.experiments import revision as r


class ContactHistory(unittest.TestCase):
    def test_sparse_blocks_keep_order_and_all_slots(self):
        x = torch.arange(12 * 2 * 3 * 8, dtype=torch.float32).view(12, 2, 3, 8)
        effect = torch.zeros(12, 2, 3, 2)
        effect[[1, 3, 4, 8], 0, 0, 0] = 1
        effect[0, 1, 2, 1] = 2
        effect[7, 0, 1] = torch.tensor([1.0, 1.0])
        h = pack(x, effect, 4, offset=12)
        self.assertEqual(h.tick.shape, (2, 3, 3, 2))
        self.assertEqual(h.tick[0, 0].tolist(), [[13, 15], [16, -1], [20, -1]])
        self.assertEqual(h.tick[1, 2].tolist(), [[12, -1], [-1, -1], [-1, -1]])
        self.assertFalse(h.readings[h.tick < 0].any())
        self.assertEqual(h.feedback[0, 1, 1, 0].tolist(), [1, 1])
        model = r.create(r.evidence.create(513, "adaptive"), 519, "leaky")
        state = model.initial(h.layout)
        checkpoints = iter(h.replay(model))
        for i in range(12):
            state = model.write(state, x[i], effect[i], h.layout.founders())
            if i % 4 == 3:
                torch.testing.assert_close(next(checkpoints), state)

    def test_capture_owns_readings_and_handles_empty_segment(self):
        capture = Capture("skin", "effects")
        obs = {"skin": torch.ones(3, 1, 8), "effects": torch.ones(3, 1, 2)}
        capture(2, obs)
        obs["skin"].zero_()
        obs["effects"].zero_()
        with self.assertRaises(ValueError):
            capture(2, obs)
        capture(3, obs)
        h = capture.history(1)
        self.assertTrue(h.readings[:, :, 0].eq(1).all())
        empty = pack(torch.zeros(6, 2, 3, 8), torch.zeros(6, 2, 3, 2), 2)
        self.assertEqual(empty.tick.shape, (2, 3, 3, 0))
        model = r.create(r.evidence.create(523, "adaptive"), 527, "leaky")
        initial = model.initial(empty.layout)
        states = list(empty.replay(model, initial=initial))
        self.assertEqual(len(states), 3)
        for state in states:
            torch.testing.assert_close(state, initial)
        with self.assertRaises(ValueError):
            capture.history(3)
        with self.assertRaises(ValueError):
            Capture().history(1)

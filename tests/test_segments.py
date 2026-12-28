import unittest
from dataclasses import replace

import torch

from alife.experiments import bouts as b
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable


def measure(before, step):
    r = step.records[b.GROUP]
    return torch.stack(
        [
            r.events["received"],
            r.actions["turn"],
            r.signals["probability"][..., 0],
            r.signals["index"],
        ],
        -1,
    )


def equal_state(case, left, right):
    def check(x, y):
        if isinstance(x, dict):
            case.assertEqual(x.keys(), y.keys())
            for k in x:
                check(x[k], y[k])
        elif isinstance(x, torch.Tensor):
            case.assertTrue(torch.equal(x, y))
        else:
            case.assertEqual(x, y)

    check(left.tensors(), right.tensors())


class Segments(unittest.TestCase):
    def engine(self, device):
        w = b.bank(b.a.SEEDS[0])[None].to(device)
        return b.build(w, b.a.TRACK, cfg=replace(b.Settings(), duration=5))

    @torch.inference_mode()
    def check(self, device, capture):
        engine = self.engine(device)
        runner = Segment(engine, measure, capture=capture)
        for seed in (177035, 177036):
            state = engine.start(32, seed=seed)
            table = DrawTable(44, state.device, seed, signature(engine, state))
            state.groups[b.GROUP].memory["actor"][..., 0].fill_(0.5)
            original = state.clone()
            records = []
            current = state
            for t in range(44):
                step = engine(current, stream=table.at(t))
                records.append(measure(current, step))
                current = step.state
            final, trace = runner(state, table, 44)
            self.assertTrue(torch.equal(trace, torch.stack(records)))
            equal_state(self, final, current)
            prefix, first = runner(state, table, 12)
            branch = prefix.clone()
            branch.groups[b.GROUP].memory["actor"].zero_()
            _, changed = runner(branch, table, 32)
            other, second = runner(prefix, table, 32)
            self.assertFalse(torch.equal(changed, second))
            self.assertTrue(torch.equal(torch.cat([first, second]), trace))
            equal_state(self, other, final)
            equal_state(self, original, state)
            again, third = runner(state, table, 32, offset=12)
            self.assertEqual(again.tick, 32)
            self.assertFalse(torch.equal(third, trace[:32]))
            self.assertTrue(torch.equal(trace, torch.stack(records)))
        if capture:
            bad = DrawTable(44, state.device, seed, {})
            with self.assertRaises(ValueError):
                runner(state, bad, 44)
            with self.assertRaises(ValueError):
                runner(state, table, 5)

    def test_independent_cpu_branches_with_common_draws(self):
        self.check("cpu", 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA segments")
    def test_cuda_trajectory_and_replacement_of_starting_state(self):
        self.check("cuda", 4)

    def test_reject_unprepared_or_partial_tables(self):
        engine = self.engine("cpu")
        runner = Segment(engine, measure)
        state = engine.start(1)
        table = DrawTable(3, state.device, 5, signature(engine, state))
        with self.assertRaises(ValueError):
            runner(state, DrawTable(3, state.device, 1), 2)
        with self.assertRaises(ValueError):
            runner(state, table, 2, offset=2)
        with self.assertRaises(ValueError):
            Segment(engine, measure, capture=1)(state, table, 3)

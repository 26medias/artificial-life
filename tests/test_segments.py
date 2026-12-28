import unittest
from dataclasses import replace

import torch

from alife.experiments import bouts as b
from alife.learning.segments import Segment, paired_replay, signature, trace_blocks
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

    @torch.inference_mode()
    def copy_inputs(self, destination):
        engine = self.engine("cpu")
        source = engine.start(8, seed=177035)
        table = DrawTable(12, source.device, 177035, signature(engine, source))
        state, _ = Segment(engine, measure)(source, table, 4)
        branch = state.copy_to(destination)
        copied = table.copy_to(destination)
        self.assertEqual(copied.device, branch.device)
        self.assertEqual(copied.signature, table.signature)
        self.assertEqual(copied.seed, table.seed)
        self.assertEqual(copied.steps, table.steps)
        equal_state(self, state, branch.copy_to("cpu"))
        for k, draw in table.series.items():
            self.assertTrue(torch.equal(draw, copied.series[k].cpu()))
            self.assertNotEqual(draw.data_ptr(), copied.series[k].data_ptr())
        reference, trace = Segment(engine, measure)(state, table, 8)
        end, other = Segment(self.engine(destination), measure)(branch, copied, 8)
        torch.testing.assert_close(trace, other.cpu(), rtol=1e-4, atol=1e-5)
        self.assertTrue(
            torch.equal(end.groups[b.GROUP].uid.cpu(), reference.groups[b.GROUP].uid)
        )
        branch.groups[b.GROUP].uid.fill_(-1)
        self.assertTrue((state.groups[b.GROUP].uid >= 0).any())
        with self.assertRaises(ValueError):
            DrawTable(3, "cpu", 5).copy_to(destination)

    def test_same_device_copy_is_independent(self):
        self.copy_inputs("cpu")

    def test_paired_replay_keeps_block_offsets_and_inputs(self):
        engine = self.engine("cpu")
        initial = engine.start(4, seed=177036)
        left = Segment(engine, measure)
        right = Segment(self.engine("cpu"), measure)
        twin = paired_replay(left, right, initial, 24, block=8)
        standard = trace_blocks(engine, initial, 24, measure, block=8)
        for (first, second), expected in zip(twin, standard, strict=True):
            for state, trace in (first, second):
                equal_state(self, state, expected[0])
                self.assertTrue(torch.equal(trace, expected[1]))
            self.assertNotEqual(first[1].data_ptr(), second[1].data_ptr())
        self.assertEqual(initial.tick, 0)
        with self.assertRaises(ValueError):
            next(paired_replay(left, right, initial, 23, block=8))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA transferred inputs")
    def test_rolling_life_and_realized_draws_move_to_gpu(self):
        self.copy_inputs("cuda")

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

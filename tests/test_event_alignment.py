import unittest

import torch

from alife.analysis.estimates import paired_curves, paired_estimate
from alife.analysis.events import FirstEvents
from alife.experiments.exchange_learning import GROUP, build


class FirstEventTests(unittest.TestCase):
    @torch.inference_mode()
    def test_first_transition_per_world_and_a_new_draw_stream(self):
        sim = build()
        state = sim.start(4, seed=68)
        history = [state]
        events = FirstEvents()
        for tick in range(4):
            step = sim(state)
            eligible = torch.tensor([tick >= 2, tick == 0, False, tick == 1])
            events.observe(
                state, step.state, eligible, command=step.records[GROUP].actions
            )
            state = step.state
            history.append(state)
        pair = events.finish(seed=82)
        self.assertEqual(pair.worlds.tolist(), [0, 1, 3])
        self.assertEqual(pair.ticks.tolist(), [2, 0, 1])
        self.assertEqual(events.times.tolist(), [2, 0, -1, 1])
        self.assertEqual((pair.before.tick, pair.after.tick), (0, 1))
        self.assertEqual((pair.before.seed, pair.after.seed), (82, 82))
        for i, (w, t) in enumerate(zip(pair.worlds, pair.ticks, strict=True)):
            for offset, snapshot in enumerate((pair.before, pair.after)):
                pop = snapshot.groups[GROUP]
                original = history[int(t) + offset]
                for name in ("body", "memory"):
                    for k, v in getattr(pop, name).items():
                        torch.testing.assert_close(
                            v[i],
                            getattr(original.groups[GROUP], name)[k][w],
                            rtol=0,
                            atol=0,
                        )
                for k, v in snapshot.fields.items():
                    torch.testing.assert_close(
                        v[i], original.fields[k][w], rtol=0, atol=0
                    )
            for k, v in pair.measurements["command"].items():
                expected = sim(history[int(t)]).records[GROUP].actions[k]
                torch.testing.assert_close(v[i], expected[w])
        self.assertEqual(sim(pair.after).state.worlds, 3)
        pair.before.fields["stock"].zero_()
        self.assertTrue(events.finish(seed=82).before.fields["stock"].any())

    def test_requires_contiguous_batches_and_stable_schema(self):
        sim = build()
        a = sim.start(2, seed=57)
        b = sim(a).state
        c = sim(b).state
        events = FirstEvents()
        with self.assertRaises(ValueError):
            events.finish(seed=13)
        with self.assertRaises(ValueError):
            events.observe(a, c, torch.tensor([True, False]))
        with self.assertRaises(ValueError):
            events.observe(a, b, torch.tensor([1, 0]))
        events.observe(a, b, torch.tensor([False, False]), metric=a.fields["stock"])
        with self.assertRaises(ValueError):
            events.observe(a, b, torch.tensor([True, False]))
        with self.assertRaises(ValueError):
            events.observe(b, c, torch.tensor([True, False]), another=b.fields["stock"])
        with self.assertRaises(ValueError):
            events.observe(
                b, c, torch.tensor([True, False]), metric=b.fields["stock"][:, :1]
            )
        self.assertEqual(events.finish(seed=11).worlds.numel(), 0)

    def test_simultaneous_outcome_bootstrap_agrees_with_individual_resamples(self):
        d = torch.randn(
            12, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(201)
        )
        all_values = paired_curves(
            {"first": d[:, :3], "last": d[:, 3:]}, seed=17, repeats=2177
        )
        for i in range(4):
            result = all_values["estimates"]["first" if i < 3 else "last"]
            single = paired_estimate(d[:, i], seed=17, repeats=2177)
            self.assertAlmostEqual(result["mean"][i % 3], single["mean"])
            for j in range(2):
                self.assertAlmostEqual(
                    result["percentiles"][i % 3][j], single["percentiles"][j]
                )
        with self.assertRaises(ValueError):
            paired_curves({"a": d, "b": d[:-1]}, seed=4)
        with self.assertRaises(ValueError):
            paired_curves({"a": d[:0]}, seed=4)

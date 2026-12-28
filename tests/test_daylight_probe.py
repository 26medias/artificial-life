import unittest
from copy import deepcopy

import torch

from alife.experiments import daylight_probe as p
from alife.experiments import daylight_records as r
from alife.spatial import circle


class IsolatedProbe(unittest.TestCase):
    def test_exposure_history_preserves_record_timing_and_original_scores(self):
        models = p.d.actors(p.d.t.n.read(p.d.t.ROOT, p.d.SEEDS[0]))
        row = r.measure(models, 173002, 5)
        reference = p.measure(models, 173002, 5)
        report = r.inspect(row, reference)
        self.assertEqual(sum(report["coverage"]), sum(reference["living"]))
        self.assertLessEqual(
            report["metrics"]["mean_writes"], report["metrics"]["mean_contact_ticks"]
        )
        self.assertGreater(report["metrics"]["mean_known"], 0)
        self.assertLess(report["metrics"]["mean_known"], 4)
        self.assertGreater(report["metrics"]["query.encountered.seen"], 0.98)
        damaged = deepcopy(row)
        damaged["samples"][0][0] += 1
        with self.assertRaises(ValueError):
            r.inspect(damaged, reference)
        reference["sums"][0][0][1] += 0.5
        with self.assertRaises(ValueError):
            r.inspect(row, reference)

    def test_rest_hits_and_moving_away_escapes(self):
        directions = torch.cat((torch.zeros(1, 2), circle(8)))
        actual = p.hits(directions)
        self.assertEqual(
            actual.tolist(), [True, True, True, True, False, False, False, True, True]
        )

    def test_identical_or_absent_queries_split_ties(self):
        target = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]])
        queries = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
        self.assertEqual(p.recognition(queries, target, 0).tolist(), [[0.25, 0.5, 0.0]])
        self.assertEqual(p.recognition(queries, target, 2).tolist(), [[0.25, 0.0, 1.0]])

    @torch.inference_mode()
    def test_one_query_never_changes_the_living_body(self):
        models = p.d.actors(p.d.t.n.read(p.d.t.ROOT, p.d.SEEDS[0]))
        engine = p.d.build(models, p.TRIAL)
        state = engine.start(worlds=4, seed=173002)
        for _ in range(p.d.LIGHT.day):
            state = engine(state).state
        before = state.tensors(clone=True)
        row = p.probe(engine, state)
        torch.testing.assert_close(state.tensors(), before, rtol=0, atol=0)
        report = p.inspect(row, 4)
        m = report["metrics"]
        self.assertEqual(m["zero"]["accuracy"], 0.5)
        self.assertEqual(m["zero"]["identity"], 0.25)
        self.assertEqual(m["own"]["identity"], m["records"]["identity"])
        self.assertEqual(m["query"]["identity"], 1.0)
        self.assertGreater(m["both"]["accuracy"], 0.95)
        self.assertGreater(m["both"]["gain"], m["both"]["harm"])
        self.assertEqual(row, p.probe(engine, state))
        for j in ("accuracy", "net"):
            damaged = deepcopy(row)
            damaged["sums"][p.ARMS.index("zero")][0][p.METRICS.index(j)] += 0.1
            with self.assertRaises(ValueError):
                p.inspect(damaged, 4)
        with self.assertRaises(ValueError):
            p.probe(engine, state, p.Probe(0.8, 0.12))

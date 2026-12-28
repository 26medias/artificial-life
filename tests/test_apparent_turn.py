import copy
import math
import unittest
from dataclasses import replace

import torch

from alife.analysis.apparent_turn import ApparentTurn, receivers, response
from alife.experiments import apparent_turn as t
from alife.habitats.pursuit import direction


class VisualIntervention(unittest.TestCase):
    def test_only_direct_observers_see_a_turn(self):
        arena = replace(t.p.ARENA, threat=False, lethal=False, count=3)
        a = t.p.g.build(torch.zeros(1, 50), arena=arena)
        b = t.p.g.build(torch.zeros(1, 50), arena=arena)
        a.groups[t.GROUP].sensor.eye = ApparentTurn(arena, 2, 0.3)
        b.groups[t.GROUP].sensor.eye = ApparentTurn(arena, 2, -0.3)
        state = a.start(1, seed=175035)
        body = state.groups[t.GROUP].body
        # The middle body fully covers the far one from the first observer.
        body["position"].copy_(torch.tensor([[[0.5, 1.0], [1.0, 1.0], [1.5, 1.0]]]))
        body["heading"].zero_()
        body["velocity"].copy_(arena.speed * direction(body["heading"]))
        x = a(state)
        y = b(state)
        pos = x.records[t.GROUP]
        neg = y.records[t.GROUP]
        hits = receivers(pos, neg, 2, arena.speed, 0.3)
        self.assertEqual(hits.tolist(), [[0, 1, 0]])
        self.assertGreater(float(pos.observations["motion"][0, 1, 0, 1]), 0)
        self.assertLess(float(neg.observations["motion"][0, 1, 0, 1]), 0)
        self.assertTrue(torch.equal(t.velocities(x.state), t.velocities(y.state)))
        self.assertTrue(
            torch.equal(body["velocity"], arena.speed * direction(body["heading"]))
        )
        pos.observations["proximity"][0, 0, 0] += 0.1
        with self.assertRaises(ValueError):
            receivers(pos, neg, 2, arena.speed, 0.3)

    def test_projection_normalization_and_sign(self):
        for angle in (-0.7, 0.0, 2.1):
            v = torch.full((2, 4), float(angle))
            z = direction(v)
            x = direction(v + 0.3)
            y = direction(v - 0.3)
            u = response(z, x, y, 2, 0.3)
            torch.testing.assert_close(u, torch.ones_like(u))
            torch.testing.assert_close(
                response(z, y, x, 2, 0.3), u * torch.tensor([-1.0, 1.0])
            )
            self.assertFalse(response(z, z, z, 2, 0.3).any())
            with self.assertRaises(ValueError):
                response(z, x, y, 9, 0.3)

    def check(self, device):
        cfg = t.Probe(worlds=20, warmup=5, source=6, steps=(1, 2, 4))
        rng = torch.Generator().manual_seed(175045)
        weights = {key: torch.randn(50, generator=rng) for key in t.e.PRIMARY}
        weights["starve"].zero_()
        data = t.evaluate(weights, cfg, device)
        r = t.inspect(data, cfg)
        self.assertGreater(r["counts"]["direct"], 1)
        self.assertGreater(r["counts"]["indirect"], 1)
        self.assertEqual(r["metrics"]["both.indirect.magnitude"][0], 0.0)
        self.assertEqual(r["metrics"]["starve.peers.magnitude"], [0.0])
        self.assertEqual(
            r["metrics"]["both.direct.signed"][0],
            r["metrics"]["blanked.direct.signed"][0],
        )
        self.assertGreater(r["metrics"]["both.direct.magnitude"][0], 0)
        self.assertGreater(max(r["metrics"]["both.indirect.magnitude"][1:]), 0)
        bad = copy.deepcopy(data)
        bad["responses"]["both"][0][0][cfg.source][1] = 0.2
        with self.assertRaises(ValueError):
            t.inspect(bad, cfg)
        bad = copy.deepcopy(data)
        bad["hits"][0][cfg.source] = 1
        with self.assertRaises(ValueError):
            t.inspect(bad, cfg)
        records = {seed: copy.deepcopy(r) for seed in t.p.SEEDS}
        for s in t.p.SEEDS[:2]:
            records[s]["metrics"]["both.peers.signed"][0] = 7.0
        summary = t.summarize(records, repeats=64)
        self.assertEqual(summary["intervals"]["units"], 6)
        measured = summary["intervals"]["estimates"]["both.peers.signed"]["mean"][0]
        self.assertTrue(math.isclose(measured, r["metrics"]["both.peers.signed"][0]))

    def test_shared_scenes_subset_checks_and_propagation(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA optical response")
    def test_cuda_intervention(self):
        self.check("cuda")

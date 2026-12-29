import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis.nursery import Census
from alife.experiments import nursery as n
from alife.habitats import nursery as h
from tests.test_risk import model

GROUP = h.GROUP
SMALL = n.Design(worlds=4, founders=3, capacity=5, ticks=(8, 24), block=8)


class Sharing(unittest.TestCase):
    def setUp(self):
        self.sim = h.build(model(), founders=2, capacity=3, debug=True)
        self.state = self.sim.start(8, seed=257001)
        self.census = Census(h.SCENE, h.LAW, 2, 3)
        self.pop = self.state.groups[GROUP]
        self.state.fields["surfaces.active"].zero_()

    @torch.inference_mode()
    def test_sees_every_bearing_but_cannot_sense_assignment(self):
        self.state.fields["surfaces.active"].fill_(True)
        other = self.state.clone()
        for key in ("positive", "effects"):
            other.fields[key].logical_not_()
        other.fields["contact_spectrum"].zero_()
        left, right = [self.sim(s).records[GROUP] for s in (self.state, other)]
        self.assertEqual(
            set(left.observations), {"spectrum", "internal", "feedback", "last_touch"}
        )
        self.assertEqual(left.observations["spectrum"].shape, (8, 3, 64, 6))
        self.assertTrue(left.observations["spectrum"].any())
        torch.testing.assert_close(
            left.observations, right.observations, rtol=0, atol=0
        )
        torch.testing.assert_close(left.signals, right.signals, rtol=0, atol=0)

    @torch.inference_mode()
    def test_tied_contact_is_exclusive_and_cannot_be_renewed_immediately(self):
        field = self.state.fields
        field["surfaces.active"][:, 0] = True
        field["positive"][:, 0] = False
        self.pop.body["position"][:, :2] = field["surfaces.position"][:, :1]
        step = self.sim(self.state)
        events = step.records[GROUP].events
        for key in ("injuries", "meals", "missed"):
            self.assertTrue(events[key].sum(1).eq(1).all())
        self.assertFalse(step.state.fields["surfaces.active"][:, 0].any())
        self.assertFalse(self.census.measure(self.state, step)[:, -1].any())
        events["meals"][:, 0] += 1
        self.assertTrue(self.census.measure(self.state, step)[:, -1].all())

    @torch.inference_mode()
    def test_only_accepted_parent_pays(self):
        self.pop.age[:, :2] = 7
        self.pop.body["reserves"][:, :2, 0] = 23
        step = self.sim(self.state)
        row = step.records[GROUP]
        pop = step.state.groups[GROUP]
        fuel = pop.body["reserves"][..., 0]
        self.assertTrue(row.reproduced.sum(1).eq(1).all())
        self.assertTrue(fuel[row.reproduced].eq(10).all())
        self.assertTrue(fuel[self.pop.alive & ~row.reproduced].eq(22).all())
        self.assertTrue(fuel[row.newborn].eq(12).all())
        torch.testing.assert_close(
            pop.parent[row.newborn], self.pop.uid[row.reproduced]
        )
        self.assertFalse(self.census.measure(self.state, step)[:, -1].any())
        fuel[row.reproduced] += 1
        self.assertTrue(self.census.measure(self.state, step)[:, -1].all())

    @torch.inference_mode()
    def test_empty_memories_even_when_replacing_an_experienced_body(self):
        self.pop.age[:, 0] = 7
        self.pop.age[:, 1] = 127
        self.pop.body["reserves"][:, :2, 0] = 24
        self.pop.memory["occupied"][:, :2] = True
        self.pop.memory["history"][:, :2] = 1
        self.pop.memory["pool"][:, :2] = 0.5
        step = self.sim(self.state)
        after, row = step.state.groups[GROUP], step.records[GROUP]
        self.assertTrue((row.newborn & row.died)[:, 1].all())
        self.assertTrue((after.parent[:, 1] == self.pop.uid[:, 0]).all())
        self.assertTrue(after.generation[:, 1].eq(1).all())
        for k, v in after.memory.items():
            self.assertFalse(v[:, 1].any(), k)
        self.assertFalse(after.body["feedback"][:, 1].any())
        self.assertFalse(self.census.measure(self.state, step)[:, -1].any())

    @torch.inference_mode()
    def test_no_reviving_from_starvation(self):
        self.pop.body["reserves"][:, :2, 0] = 1
        step = self.sim(self.state)
        self.assertFalse(step.state.groups[GROUP].alive.any())
        self.assertFalse(self.sim(step.state).state.groups[GROUP].alive.any())
        self.assertFalse(self.census.measure(self.state, step)[:, -1].any())


class Calibration(unittest.TestCase):
    def test_rule_requires_both_criteria_and_keeps_the_smallest_density(self):
        def row(worlds, births):
            return {"occupied": [48, worlds], "median_births": [8, births]}

        counts = {"48": row(35, 142), "64": row(44, 119.5)}
        self.assertIsNone(n.choose(counts, 48))
        counts.update({"112": row(40, 140), "96": row(36, 120)})
        self.assertEqual(n.choose(counts, 48), 96)

    def test_census_and_energy_must_balance(self):
        census = Census(replace(h.SCENE, surfaces=64), h.LAW, 3, 5)
        data = n.calibration(model(), 257001, census, SMALL)
        census.inspect(data, SMALL.ticks, SMALL.worlds)
        for key in ("births", "energy", "lost", "size", "meals", "decisions"):
            wrong = deepcopy(data)
            wrong[key][-1][1] += 1
            with self.assertRaises(ValueError, msg=key):
                census.inspect(wrong, SMALL.ticks, SMALL.worlds)

    def test_replay_and_bound_policy(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(n.r, "read", return_value=model()),
        ):
            path = Path(folder)
            encoder = path / f"history-{n.r.SEEDS[0] - 38000}.json.gz"
            encoder.write_bytes(b"eye")
            (path / f"buffered-{n.r.SEEDS[0]}.json.gz").write_bytes(b"brain")
            opts = {
                "root": path,
                "policies": path,
                "design": SMALL,
                "sources": (24, 32),
            }
            summary = n.study(path, **opts)
            self.assertEqual(n.study(path, **opts, reproduce=True), summary)
            self.assertEqual(n.study(path, **opts, audit=True), summary)
            with self.assertRaises(ValueError):
                n.study(path, **opts, birth_at=18, audit=True)
            encoder.write_bytes(b"other eye")
            with self.assertRaises(ValueError):
                n.study(path, **opts, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_recorded_chunks_equal_eager_execution(self):
        brain = model().cuda()
        census = Census(h.SCENE, h.LAW, 3, 5)
        args = brain, 257001, census, SMALL
        self.assertEqual(n.calibration(*args), n.calibration(*args, capture=4))

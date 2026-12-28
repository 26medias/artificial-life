"""Continuous sensing, crossings and exploration schedules."""

import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import wayfinding as a
from alife.analysis.exploration import Design
from alife.core import RandomStream
from alife.experiments import exploration as training
from alife.experiments import wayfinding as e
from alife.experiments.archive import load
from alife.habitats import wayfinding as h
from alife.learning import routes as learning
from alife.neural.exploration import ExploringRoutes
from tests.test_exploration import FIT, SEED, SMALL, source

GROUP = h.GROUP
TINY = Design(4, 4, 4)


class Fields(unittest.TestCase):
    def setUp(self):
        self.mixture, self.model, _ = learning.train(SEED, FIT)
        self.brain = ExploringRoutes(self.model, 4, training.create(SEED))
        self.plane = h.SPACES["plane"]

    def test_entries_include_crossings_wrap_and_two_contacts_but_not_departure(self):
        engine = h.build(
            self.plane, self.mixture, self.brain, disturbed=False, debug=True
        )
        start = engine.start(5, seed=717001)
        pop = start.groups[GROUP]
        positions = torch.tensor(
            [
                [[0.625, 1.4375]],
                [[1.0, 1.0]],
                [[4.5, 1.0]],
                [[0.6875, 1.0]],
                [[0.625, 1.5625]],
            ]
        )
        targets = torch.tensor(
            [
                [[1.0, 1.0], [3.0, 3.0]],
                [[1.0, 1.0], [3.0, 3.0]],
                [[0.125, 1.0], [3.0, 3.0]],
                [[1.0, 0.53125], [1.4, 1.46875]],
                [[1.0, 1.0], [3.0, 3.0]],
            ]
        )
        fields = {**start.fields, "sources": h.snap(targets)}
        body = {
            **pop.body,
            "position": positions,
            "stores": torch.full((5, 1, 2), 0.25),
        }
        state = replace(start, fields=fields, groups={GROUP: replace(pop, body=body)})
        change = engine.habitat(
            state,
            {GROUP: {"motion": torch.tensor([0.75, 0.0]).expand_as(positions)}},
            RandomStream(5, "cpu"),
        )
        obs = change.groups[GROUP].events
        self.assertEqual(
            obs["absorbed"][:, 0].tolist(), [[1, 0], [0, 0], [1, 0], [1, 1], [0, 0]]
        )
        self.assertEqual(obs["stores"][1, 0].tolist(), [0.1875, 0.1875])
        self.assertEqual(obs["stores"][3, 0].tolist(), [1, 1])

    def test_local_interpolation_does_not_receive_source_positions(self):
        terrain = replace(self.plane, noise=0)
        engine = h.build(terrain, self.mixture, self.brain, debug=True)
        state = engine.start(2, seed=717004)
        pop = state.groups[GROUP]
        material = torch.zeros_like(state.fields["material"])
        material[:, 1, 0] = 1.0
        body = {**pop.body, "position": torch.tensor([[[1.0, 0.5]], [[0.0, 0.5]]])}
        fields = {**state.fields, "material": material}
        local = replace(state, fields=fields, groups={GROUP: replace(pop, body=body)})
        changed = replace(
            local, fields={**fields, "sources": fields["sources"].roll(1, 0)}
        )
        eye = engine.groups[GROUP].sensor
        first = eye(local, GROUP, RandomStream(6, "cpu"))
        other = eye(changed, GROUP, RandomStream(6, "cpu"))
        self.assertEqual(set(first), {"texture", "intake", "internal"})
        self.assertTrue(first["texture"][0].eq(0.5).all())
        self.assertTrue(first["texture"][1].eq(0).all())
        for k in first:
            self.assertTrue(first[k].equal(other[k]))
        with self.assertRaises(ValueError):
            h.Terrain((3, 3, 3), step=1)

    def test_no_shared_consumption_and_independent_disturbances(self):
        engine = h.build(self.plane, self.mixture, self.brain, slots=2, debug=True)
        state = engine.start(5, seed=717006)
        step = engine(state)
        delta = step.records[GROUP].events["disturbance"]
        self.assertFalse(delta[:, 0].equal(delta[:, 1]))
        self.assertTrue(delta.lt(1 / 16).all() and delta.ge(-1 / 16).all())
        self.assertTrue(h.snap(delta).equal(delta))
        self.assertTrue(step.state.groups[GROUP].alive.all())


class Recording(unittest.TestCase):
    def test_replay_paths_and_reject_inconsistent_physics(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            policies = root / "policies"
            training.study(policies, seeds=[SEED], root=root, fit=SMALL)
            test = e.experiment(policies, SMALL)
            out = root / "out"
            kwargs = {"root": root, "design": TINY}
            row = test.trial(SEED, out, **kwargs)
            for operation in ("audit", "reproduce"):
                other = test.trial(SEED, out, **kwargs, **{operation: True})
                self.assertTrue(other[e.PRIMARY].equal(row[e.PRIMARY]))
            data = load(out / f"{SEED}.json.gz")["records"]["volume"]
            for key in ("positions", "effects"):
                changed = deepcopy(data)
                changed["records"]["disturbed"]["own"][key] = "bad"
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    a.inspect(changed, h.SPACES["volume"], TINY)
            bad = deepcopy(data)
            bad["layout"]["motors"][0][0] = [100] * 3
            with self.assertRaisesRegex(ValueError, "motor basis"):
                a.inspect(bad, h.SPACES["volume"], TINY)
            data["layout"]["disturbance"] = ""
            with self.assertRaises(ValueError):
                a.inspect(data, h.SPACES["volume"], TINY)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_graph_and_ordinary_trajectories_match(self):
        mixture, model, _ = learning.train(SEED, FIT)
        terrain = h.SPACES["volume"]
        args = (model, mixture, training.create(SEED), terrain, 717007)
        trial = a.sample(*args, design=TINY, device="cuda")
        captured = a.sample(*args, design=TINY, device="cuda", capture=2)
        self.assertEqual(captured, trial)
        a.inspect(captured, terrain, TINY)

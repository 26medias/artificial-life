import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments import grazing as exp
from alife.experiments.archive import load, save
from alife.experiments.collective import Search
from alife.experiments.grazing_pilot import calibrate
from alife.spatial import Box, Grid
from alife.spatial.cover import Cover


class CoveredSurface(unittest.TestCase):
    def test_calibration_separates_controller_and_start(self):
        pilot = calibrate(candidates=3, trials=2, steps=9)
        self.assertEqual(pilot["arena"]["projection_steps"], 4)
        self.assertEqual(pilot["ground"]["cost"], 0.04)
        self.assertEqual(len(pilot["weights"]), 3)
        data = pilot["results"]
        self.assertEqual(set(data), {"covered", "bare", "no-persistence"})
        for trial in data.values():
            self.assertEqual(torch.tensor(trial["motion"]).shape, (3, 2, 4))
            self.assertEqual(torch.tensor(trial["income"]).shape, (3, 2))
            self.assertEqual(
                torch.tensor(trial["minimum_cumulative_net"]).shape, (3, 2, 14)
            )
        self.assertGreater(torch.tensor(data["bare"]["income"]).mean(), 0.1)
        with self.assertRaises(ValueError):
            calibrate(trials=0)

    def test_cell_update(self):
        layer = Cover()
        grid = Grid(Box((4.0,), True), (4,))
        points = torch.tensor([[[0.5], [0.5], [1.5], [2.5]]])
        start = layer.start(grid, 1)
        active = torch.tensor([[True, True, True, False]])
        first, paid = layer.contact(grid, start, points, active)
        torch.testing.assert_close(paid, torch.tensor([[0.027, 0.027, 0.0135, 0.0]]))
        torch.testing.assert_close(
            first, torch.tensor([[[0.946, 0.18], [0.9865, 0.09], [1.0, 0], [1.0, 0]]])
        )
        torch.testing.assert_close(start, layer.start(grid, 1))
        second, zero = layer.contact(grid, first, points, ~torch.ones_like(active))
        torch.testing.assert_close(
            second[..., 0], first[..., 0] + 0.004 * (1 - first[..., 0])
        )
        torch.testing.assert_close(second[..., 1], 0.92 * first[..., 1])
        self.assertFalse(zero.any())

    def test_contact_saturates_and_revives_exhausted_stock(self):
        layer = Cover(refill=0.1, initial=1.0, closure=0.0)
        grid = Grid(Box((2.0, 2.0, 2.0), True), (2, 2, 2))
        points = torch.zeros(3, 16, 3)
        points[:, ::2] = 2.0
        init = layer.start(grid, len(points))
        new, paid = layer.contact(
            grid, init, points, torch.ones(3, 16, dtype=torch.bool)
        )
        torch.testing.assert_close(paid, torch.full_like(paid, 1 / 16))
        self.assertTrue(new[:, 0, 0, 0, 0].eq(0).all())
        _, more = layer.contact(grid, new, points, torch.ones(3, 16, dtype=torch.bool))
        torch.testing.assert_close(more, torch.full_like(paid, 0.1 / 16))
        with self.assertRaises(ValueError):
            layer.contact(grid, new, points, torch.ones(3, 16))
        with self.assertRaises(ValueError):
            Cover(wear=-0.01)
        with self.assertRaises(ValueError):
            Cover(initial=1.1)

    def test_budget_and_disappearance(self):
        arena = replace(exp.ARENA, count=2)
        ground = replace(exp.GROUND, cost=0.2, reserve=0.1)
        sim = exp.build(torch.zeros(1, 50), arena=arena, ground=ground)
        s = sim.start(4, seed=821)
        for t in range(2):
            step = sim(s)
            r = step.records["cohort"]
            prior = s.groups["cohort"].body["energy"]
            current = step.state.groups["cohort"].body["energy"]
            torch.testing.assert_close(
                prior + r.events["received"], current + r.events["loss"]
            )
            self.assertTrue(current.eq(0).all())
            self.assertEqual(bool(r.died.all()), t == 0)
            self.assertEqual(bool(r.events["received"].gt(0).all()), t == 0)
            s = step.state

    def test_field_bearing_in_body_coordinates(self):
        a = replace(exp.ARENA, count=2, rays=4)
        g = replace(exp.GROUND, cells=4, span=1.0)
        sim = exp.build(torch.zeros(1, 50), arena=a, ground=g)
        s = sim.start(1)
        b = s.groups["cohort"].body
        b["position"][:] = torch.tensor([[[1.5, 1.5], [3.5, 3.5]]])
        b["heading"].fill_(torch.pi / 2)
        s.fields["surface"][0, 1, 2] = torch.tensor([0.7, 0.3])
        sight = sim(s).records["cohort"].observations
        torch.testing.assert_close(sight["samples"][0, 0, 0], torch.tensor([0.7, 0.3]))
        self.assertFalse(sight["present"][0, 0].any())
        far = s.clone()
        far.fields["surface"][0, 3, 3] = torch.tensor([0.2, 0.6])
        torch.testing.assert_close(
            sim(far).records["cohort"].observations["samples"][0, 0],
            sight["samples"][0, 0],
        )
        v = exp.policy(a)
        genes = {"steering": torch.ones(1, 2, 50) * 0.3}
        mirrored = {
            k: x.index_select(2, torch.tensor([0, 3, 2, 1])) for k, x in sight.items()
        }
        mirrored["motion"][..., 1] *= -1
        original = v(sight, {}, genes, None)
        flip = v(mirrored, {}, genes, None)
        torch.testing.assert_close(
            original.actions["turn"], -flip.actions["turn"], atol=1e-5, rtol=0
        )
        with self.assertRaises(ValueError):
            v({**sight, "samples": sight["samples"][..., :1]}, {}, genes, None)

    def check_sensor_boundaries(self, device):
        x = RandomStream(1001, device).normal(1, 50) * 0.55
        model = exp.build(x)
        state = model.start(4, seed=121)
        old = state
        for _ in range(12):
            step = model(state)
            new = step.state
            stock = state.fields["surface"][..., 0]
            plus = stock + 0.004 * (1 - stock)
            paid = step.records["cohort"].events["received"]
            torch.testing.assert_close(
                (plus - new.fields["surface"][..., 0]).sum((1, 2)), paid.sum(1)
            )
            state = new
        rec = model(state).records["cohort"]
        covered = exp.build(x, eye="occluded")(state).records["cohort"]
        blind = exp.build(x, contact=False)(state).records["cohort"]
        torch.testing.assert_close(
            rec.observations["samples"], covered.observations["samples"]
        )
        self.assertFalse(covered.observations["present"].any())
        for k in ("present", "material", "motion", "proximity"):
            torch.testing.assert_close(rec.observations[k], blind.observations[k])
        blank = blind.observations["samples"]
        self.assertTrue(blank[..., 0].eq(1).all() and blank[..., 1].eq(0).all())
        self.assertFalse(rec.observations["samples"].equal(blank))
        self.assertTrue(old.fields["surface"][..., 0].eq(1).all())
        for _ in range(12):
            old = model(old).state
        torch.testing.assert_close(old.tensors(), state.tensors(), atol=0, rtol=0)

    def test_sensors_and_replay(self):
        self.check_sensor_boundaries("cpu")

    def test_cuda_sensors_and_replay(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        self.check_sensor_boundaries("cuda")

    def test_fitness_and_replicas(self):
        w = torch.randn(1, 50).repeat(3, 1) * 0.55
        for name in exp.REGIMES:
            sim = exp.build(w, replicas=3, **exp.conditions(name))
            score = exp.performance(sim, 99, 9, 52)
            torch.testing.assert_close(score[:3].repeat(3), score, rtol=0, atol=0)
            s = sim.start(9, seed=99)
            observed = []
            for _ in range(52):
                r = sim(s)
                s = r.state
                observed.append(
                    s.groups["cohort"].alive.float()
                    if sim.habitat.cfg.lethal
                    else r.records["cohort"].events["received"]
                )
            torch.testing.assert_close(score, torch.stack(observed).mean((0, 2)))

    def test_search_archive_rejects_prior_ground(self):
        cfg = Search(generations=2, candidates=4, replicates=2, steps=4, elite=2)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exp.study(root, "cpu", seeds=[13], cfg=cfg)
            self.assertEqual(set(exp.read(root, 13, cfg)), set(exp.REGIMES))
            exp.study(root, "cpu", seeds=[13], cfg=cfg, audit=True)
            path = exp.path_for(root, "ground", 13)
            item = load(path)
            item["settings"]["cover"]["wear"] = 0.5
            save(path, item)
            with self.assertRaises(ValueError):
                exp.read(root, 13, cfg)

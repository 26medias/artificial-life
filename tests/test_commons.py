import unittest
from dataclasses import replace

import torch

from alife.analysis.demography import change, mean_living
from alife.core import Engine, Layout, Organism, RandomStream, State
from alife.experiments.capacity import Focal, MemoryGenome, ecology, garden
from alife.habitats.commons import (
    Commons,
    Community,
    ContactEye,
    LivingMotor,
    build,
    contest,
)
from alife.habitats.encounters import swept
from alife.neural.navigation import Navigation, Navigator
from alife.spatial import entry_time

CPU = torch.device("cpu")


class ContactTests(unittest.TestCase):
    def test_first_entry_and_inactive_race(self):
        cfg = Commons(surfaces=1)
        paths = torch.tensor(
            [[1.0, 0], [0.0, 0.1], [3.7, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 0.0]]
        )
        velocity = torch.tensor(
            [[-2.0, 0], [0.0, 0], [0.5, 0], [-1.0, 0], [1.0, 0], [0.0, 0.0]]
        )
        t = entry_time(cfg.box, paths, velocity, torch.tensor(0.2))
        torch.testing.assert_close(t[:3], torch.tensor([0.4, 0, 0.2]))
        self.assertTrue(t[3:].isinf().all())
        position = torch.tensor([[[0.0, 0.0], [0.5, 0.0], [0.62, 0.0]]])
        velocity = torch.tensor([[[1.0, 0.0], [0.5, 0.0], [1.0, 0.0]]])
        alive = torch.tensor([[True, True, False]])
        fields = {
            "surfaces.position": torch.tensor([[[1.0, 0.0]]]),
            "surfaces.velocity": torch.zeros(1, 1, 2),
            "surfaces.radius": torch.full((1, 1), 0.1),
            "surfaces.active": torch.ones(1, 1, dtype=torch.bool),
        }
        radius = torch.full((1, 3), 0.1)
        win, eligible = contest(
            cfg.box, fields, position, velocity, radius, alive, RandomStream(1, CPU)
        )
        self.assertEqual(eligible[..., 0].tolist(), [[True, True, False]])
        self.assertEqual(win[..., 0].tolist(), [[False, True, False]])
        fields["surfaces.active"].zero_()
        win, eligible = contest(
            cfg.box, fields, position, velocity, radius, alive, RandomStream(1, CPU)
        )
        self.assertFalse(eligible.any() or win.any())

    def test_first_entry_agrees_with_swept_paths(self):
        rng = RandomStream(719, CPU)
        box = Commons().box
        paths = (rng.uniform(4096, 2) - 0.5) * 2
        radii = rng.uniform(4096) * 0.4
        speed = rng.uniform(4096, 2) - 0.5
        time = entry_time(box, paths, speed, radii)
        self.assertTrue(
            torch.equal(time.isfinite(), swept(box, paths, speed) <= radii.square())
        )

    @torch.no_grad()
    def test_cross_group_ties_and_all_body_vision(self):
        cfg = Commons(surfaces=1, turnover=0, replenish=0)
        groups = {
            k: Organism(1, ContactEye(cfg), Navigator(Navigation()), LivingMotor(cfg))
            for k in ("two", "one")
        }
        env = Engine(Community(cfg, {"one": 1, "two": 1}), groups, debug=True)
        s = env.start(80, seed=123)
        s.fields["surfaces.position"].fill_(1.0)
        s.fields["surfaces.position"][:, :, 0] += 0.7
        s.fields["surfaces.active"].fill_(True)
        p = s.groups["one"]
        other = s.groups["two"]
        p.body["position"].fill_(1.0)
        other.body["position"].fill_(1.0)
        other.body["position"][:, :, 0] += 0.35
        eye = groups["one"].sensor
        image = eye(s, "one", None)
        torch.testing.assert_close(image["spectrum"][:, :, 0], other.body["material"])
        s.fields["positive"].logical_not_()
        s.fields["effects"].logical_not_()
        s.fields["contact_spectrum"].zero_()
        s.fields["spectra"].zero_()
        torch.testing.assert_close(image, eye(s, "one", None))
        s.fields["surfaces.position"].fill_(1.0)
        other.body["position"].fill_(1.0)
        step = env(s)
        total = [v.events["touch"].sum(-1) for v in step.records.values()]
        self.assertTrue((sum(total) == 1).all())
        self.assertFalse(step.state.fields["surfaces.active"].any())
        self.assertTrue(all(v.sum() >= 15 for v in total))
        replay = env(State.from_tensors(s.tensors(clone=True)))
        torch.testing.assert_close(step.state.tensors(), replay.state.tensors())

    def test_invalid_geometry_and_dynamics(self):
        for kw in (
            {"materials": 3},
            {"basal": -1},
            {"replenish": 1.01},
            {"side": 2},
            {"inertia": 1},
            {"recovery": -0.01},
        ):
            with self.assertRaises(ValueError):
                Commons(**kw)


class LifeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(817)

    def test_limit_discards_history_before_read(self):
        controller = Navigator(Navigation())
        cfg = Commons()
        sim = build(cfg, controller, MemoryGenome(), capacity=9)
        state = sim.start(3, seed=100)
        p = state.groups["residents"]
        obs = sim.groups["residents"].sensor(state, "residents", None)
        obs["feedback"][..., 0] = 1
        obs["last_touch"].normal_()
        obs["present"].fill_(True)
        obs["spectrum"] = obs["last_touch"].unsqueeze(-2).expand_as(obs["spectrum"])
        obs["last_touch"] = obs["last_touch"].clone()
        choice = controller.step(obs, p.memory, p.genes)
        full = controller.step(obs, p.memory, {})
        cap = p.genes["memory_capacity"]
        self.assertTrue((choice.memory["occupied"].sum(-1) == (cap > 0).long()).all())
        self.assertFalse(choice.signals["recall"][cap == 0].any())
        torch.testing.assert_close(
            choice.signals["recall"][cap > 0], full.signals["recall"][cap > 0]
        )
        self.assertTrue(choice.memory["weights"][cap == 0].any())
        for k in ("keys", "occupied", "effects"):
            self.assertFalse(choice.memory[k][cap == 0].any())
        with self.assertRaises(ValueError):
            controller.memory.limit(choice.memory, cap.float())

    @torch.no_grad()
    def test_competing_lives_gene_accounting_and_fresh_newborns(self):
        cfg = Commons()
        cfg = replace(
            cfg,
            life=replace(cfg.life, lifespan=8, mature=1, birth_at=2.1, transfer=0.9),
        )
        env = build(
            cfg,
            Navigator(Navigation()),
            MemoryGenome(mutation=1.0),
            capacity=12,
            debug=True,
        )
        s = env.start(6, seed=413)
        p = s.groups["residents"]
        for k in ("memory_capacity", "marker"):
            self.assertTrue(mean_living(p.genes[k], p).eq(4).all())
        p.body["balance"][:, :9].fill_(4.0)
        p.body["health"][:, 0].fill_(-1)
        born = 0
        for _ in range(15):
            first = s.groups["residents"]
            transition = env.step(s)
            s = transition.state
            last = s.groups["residents"]
            rec = transition.records["residents"]
            born += rec.newborn.sum()
            self.assertTrue(
                torch.equal(
                    first.size + rec.reproduced.sum(1) - rec.died.sum(1), last.size
                )
            )
            torch.testing.assert_close(
                first.body["balance"].sum(1)
                + rec.events["touch"][..., 0].sum(1)
                - rec.events["lost"].sum(1),
                last.body["balance"].sum(1),
            )
            for name in ("memory_capacity", "marker"):
                terms = change(first, last, rec, name)
                delta = mean_living(last.genes[name], last) - mean_living(
                    first.genes[name], first
                )
                expected = torch.where(last.size > 0, delta, 0.0)
                torch.testing.assert_close(sum(terms.values()), expected)
            self.assertTrue(
                (last.memory["occupied"].sum(-1) <= last.genes["memory_capacity"]).all()
            )
            private = env.groups["residents"].controller.initial(
                Layout(6, 12, CPU), last.genes
            )
            for key, x in last.memory.items():
                torch.testing.assert_close(x[rec.newborn], private[key][rec.newborn])
            self.assertTrue(
                (last.body["balance"][rec.newborn] == cfg.life.transfer).all()
            )
            self.assertTrue((last.age[rec.newborn] == 0).all())
            if s.tick == 1:
                self.assertTrue(rec.newborn[:, 0].all())
                self.assertTrue(rec.died[:, 0].all())
        self.assertGreater(int(born), 0)

    @torch.no_grad()
    def test_unpredictable_law_does_not_change_geometry_at_birth(self):
        a, b = [
            build(
                Commons(predictable=v), Navigator(Navigation()), MemoryGenome()
            ).start(3, seed=888)
            for v in (True, False)
        ]
        for k, v in a.fields.items():
            if k == "positive":
                self.assertFalse(torch.equal(v, b.fields[k]))
            else:
                torch.testing.assert_close(v, b.fields[k])

    @torch.no_grad()
    def test_blocked_free_storage_does_not_change_a_life(self):
        cfg = Commons(upkeep=0.0)
        model = Navigator(Navigation(), intervention="no_recall")
        small, large = (garden(model, cfg, 8, 35, 1245, n) for n in (0, 8))
        self.assertGreater(sum(large.pop("occupied")), 0)
        self.assertEqual(sum(small.pop("occupied")), 0)
        self.assertEqual(small, large)
        with self.assertRaises(ValueError):
            Focal(9)

    @torch.no_grad()
    def test_small_census_and_terminal_extinction(self):
        cfg = Commons()
        cfg = replace(cfg, life=replace(cfg.life, lifespan=3))
        model = Navigator(Navigation())
        here = ecology(model, cfg, 5, 5, 222, interval=2)
        self.assertEqual(here["times"], [0, 2, 4, 5])
        self.assertEqual(here["history"]["size"][-1], [0] * 5)
        self.assertEqual(here["totals"]["deaths"], [9] * 5)
        self.assertEqual(here["totals"]["exposure"], [27] * 5)
        for k in ("marker", "memory_capacity"):
            self.assertEqual(here["history"][k][0], [[1] * 9] * 5)
            self.assertEqual(here["history"][k][-1], [[0] * 9] * 5)

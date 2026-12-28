import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import RandomStream, State
from alife.experiments.archive import load, save
from alife.experiments.collective import Search, simulation, survival
from alife.experiments.hunt import (
    build,
    habitat,
    objective,
    path_for,
    read,
    study,
)
from alife.experiments.hunt_graph import Capture
from alife.habitats.predation import Predation, contact
from alife.habitats.pursuit import direction


class OpticalHuntTests(unittest.TestCase):
    def setUp(self):
        self.cfg = replace(habitat("short"), count=4)
        self.straight = torch.zeros(1, 40)
        self.weights = 0.55 * RandomStream(439, "cpu").normal(2, 40)

    def test_ordinary_placement_and_propulsion_match_the_one_sided_world(self):
        a = replace(self.cfg, detection=1e-8)
        one = simulation(a, self.weights, replicates=6)
        two = build(a, self.weights, self.straight, replicas=6)
        old, new = one.start(12, seed=3943), two.start(12, seed=3943)
        for _ in range(24):
            hunter = new.groups["hunter"]
            torch.testing.assert_close(
                old.fields["surfaces.position"], hunter.body["position"], atol=0, rtol=0
            )
            for k in ("attempt", "recovery"):
                torch.testing.assert_close(old.fields[k], new.fields[k])
            torch.testing.assert_close(
                old.tensors()["groups"]["cohort"],
                new.tensors()["groups"]["cohort"],
                atol=0,
                rtol=0,
            )
            a1, a2 = one(old), two(new)
            torch.testing.assert_close(
                a1.records["cohort"].observations, a2.records["cohort"].observations
            )
            old, new = a1.state, a2.state

    def test_only_nearest_visible_surface_and_own_motor_limits(self):
        a = replace(self.cfg, count=3, noise=0.0)
        near = build(a, self.straight, self.weights[:1])
        far = build(replace(a, detection=1.65), self.straight, self.weights[:1])
        base = near.start(1, seed=7)
        for k, pos in [
            ("cohort", [[1.45, 1.0], [1.51, 1.0], [1.0, 2.0]]),
            ("hunter", [[1.0, 1.0]]),
        ]:
            b = base.groups[k].body
            b["position"][:] = torch.tensor(pos)
            b["heading"].zero_()
            b["velocity"][:] = direction(b["heading"]) * (
                a.speed if k == "cohort" else a.hazard_speed
            )
        s = near(base)
        long_view = far(base)
        rec = s.records["hunter"]
        self.assertEqual(
            set(rec.observations),
            {"material", "motion", "touch", "proximity", "present"},
        )
        self.assertTrue(rec.observations["present"][0, 0, 0])
        self.assertFalse(rec.observations["present"][0, 0, 6])
        self.assertTrue(long_view.records["hunter"].observations["present"][0, 0, 6])
        torch.testing.assert_close(
            s.records["cohort"].observations, long_view.records["cohort"].observations
        )
        other = base.clone()
        other.groups["cohort"].body["velocity"][:, 1:] *= -1
        hidden = near(other).records["hunter"]
        torch.testing.assert_close(
            rec.observations, hidden.observations, atol=0, rtol=0
        )
        torch.testing.assert_close(rec.actions, hidden.actions)
        self.assertLessEqual(
            rec.intents["rotate"].abs().max().item(), a.hazard_turn + 1e-6
        )
        self.assertLessEqual(
            s.records["cohort"].intents["rotate"].abs().max().item(), a.turn + 1e-6
        )
        self.assertFalse(any(k.startswith("surfaces") for k in base.fields))

    def test_single_physical_contact_including_wrap_and_blocked_strikes(self):
        a = self.cfg
        p = {
            "position": torch.tensor([[[3.92, 1.0], [0.06, 1.0], [2.0, 2.0]]]).repeat(
                4, 1, 1
            ),
            "radius": torch.full((4, 3), a.radius),
        }
        h = {
            "position": torch.tensor([[[0.01, 1.0]]]).repeat(4, 1, 1),
            "radius": torch.full((4, 1), a.hazard_radius),
        }
        active = torch.tensor(
            [[1, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 1]], dtype=torch.bool
        )
        ready = torch.tensor([1, 1, 1, 0], dtype=torch.bool)
        expected = torch.tensor(
            [[0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool
        )
        self.assertTrue(torch.equal(contact(a.box, p, h, active, ready), expected))
        cfg = replace(a, speed=0.01, hazard_speed=0.01, collisions=False)
        world = build(cfg, self.straight, self.straight)
        state = world.start(1, seed=57)
        for value in state.groups.values():
            value.body["position"].fill_(2)
            value.body["heading"].zero_()
        for t in range(10):
            r = world(state)
            state = r.state
            self.assertEqual(state.fields["attempt"].item(), t in (0, 7))
            self.assertEqual(r.records["cohort"].died.sum().item(), int(t in (0, 7)))
            self.assertEqual(state.groups["cohort"].size.item(), 3 - int(t >= 7))
        with self.assertRaises(ValueError):
            Predation(replace(a, interference=1.0))
        with self.assertRaises(ValueError):
            Predation(replace(a, threat=False))

    def test_sensory_interventions_do_not_change_world_or_other_eye_directly(self):
        a = self.cfg

        def model(mode):
            return build(a, self.straight, self.straight, eye=mode)

        engine = model("intact")
        state = engine.start(32, seed=101)
        base = engine(state)
        for mode in ("transparent", "scrambled", "occluded"):
            other = model(mode)(state)
            torch.testing.assert_close(other.state.tensors(), base.state.tensors())
            torch.testing.assert_close(
                other.records["hunter"].observations,
                base.records["hunter"].observations,
            )
            alt = model(mode)(
                State(state.seed, 0, state.fields, dict(reversed(state.groups.items())))
            )
            torch.testing.assert_close(
                alt.records["cohort"].observations, other.records["cohort"].observations
            )
            if mode != "scrambled":
                self.assertFalse(
                    (other.records["cohort"].observations["material"] == 0.22).any()
                )

    def test_paired_search_and_sources(self):
        self.assertEqual(objective(3, "occluded"), objective(3, "intact"))
        self.assertNotEqual(objective(3, "hunter"), objective(3, "intact"))
        params = Search(candidates=6, generations=3, elite=2, replicates=2, steps=6)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            settings = {
                "out": out,
                "device": "cpu",
                "cfg": params,
                "reaches": ["short"],
                "seeds": [83],
            }
            study(**settings)
            weights = read(out, "short", 83, cfg=params)
            self.assertEqual(set(weights), {"hunter", "intact", "occluded"})
            study(**settings, resume=True)
            path = path_for(out, "short", 83, "occluded")
            record = load(path)
            record["opponent"][9] += 1.0
            save(path, record)
            with self.assertRaises(ValueError):
                study(**settings, audit=True)

    def test_replicates_and_capture_guards(self):
        cohort = self.weights[:1].repeat(3, 1)
        hunter = self.weights[1:].repeat(3, 1)
        sim = build(self.cfg, cohort, hunter, replicas=5)
        n = sim.start(15, seed=432)
        for _ in range(10):
            n = sim(n).state
        for group in n.groups.values():
            for x in group.body.values():
                torch.testing.assert_close(
                    x[:5].repeat(3, *([1] * (x.ndim - 1))), x, atol=0, rtol=0
                )
        with self.assertRaises(ValueError):
            Capture(sim, 15)
        with self.assertRaises(ValueError):
            Capture(build(self.cfg, cohort, hunter, eye="scrambled"), 15)

    def test_cuda_capture_preserves_full_state_after_changing_genomes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        for eye in ("intact", "occluded"):
            cohort, hunter = self.weights.cuda(), self.weights.flip(0).cuda()
            sim = build(habitat("short"), cohort, hunter, eye=eye, replicas=16)
            fast = Capture(sim, 32)
            for seed in (212, 311):
                cohort.mul_(-0.8)
                hunter.add_(0.19)
                expected = survival(sim, seed, 32, 39)
                got = fast(seed, 39)
                torch.testing.assert_close(expected, got, rtol=0, atol=0)
                state = sim.start(32, seed=seed)
                for _ in range(39):
                    state = sim(state).state
                for key in ("groups", "fields"):
                    torch.testing.assert_close(
                        state.tensors()[key], fast.state.tensors()[key], atol=0, rtol=0
                    )

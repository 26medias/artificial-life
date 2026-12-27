import math
import unittest
from dataclasses import replace

import torch

from alife.core import RandomStream
from alife.experiments.collective import simulation, survival
from alife.habitats.pursuit import Arena, direction, project_discs, strike
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy


class PursuitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52)
        self.cfg = Arena(count=6)
        self.weights = torch.randn(1, 40) * 0.55

    def test_reflection_is_equivariant(self):
        p = AngularPolicy(24)
        genes = {"steering": self.weights.expand(3, 6, 40)}
        base = {
            "present": torch.rand(3, 6, 24) > 0.5,
            "proximity": torch.rand(3, 6, 24),
            "material": torch.rand(3, 6, 24, 1),
            "motion": torch.randn(3, 6, 24, 2) * 0.1,
        }
        opposite = {
            k: v.index_select(2, (-torch.arange(24)) % 24) for k, v in base.items()
        }
        opposite["motion"][..., 1].neg_()
        a = p(base, {}, genes, None)
        b = p(opposite, {}, genes, None)
        torch.testing.assert_close(
            a.actions["turn"], -b.actions["turn"], atol=2e-6, rtol=1e-5
        )
        base["present"].zero_()
        self.assertFalse(p(base, {}, genes, None).actions["turn"].any())

    def test_attack_interference_and_cooldown(self):
        cfg = replace(self.cfg, interference=1.0)
        pos = torch.tensor(
            [[[0.1, 0.0], [0.27, 0.2], [-0.25, 0.0], [0.8, 0.0]]]
        ).expand(4, 4, 2)
        ready = torch.tensor([True, True, False, True])
        alive = torch.ones(4, 4, dtype=torch.bool)
        alive[-1] = False
        angle = torch.zeros(4)
        draws = torch.tensor([0.45, 0.55, 0.1, 0.2])
        caught, attempt, p = strike(cfg, pos, angle, alive, ready, draws)
        torch.testing.assert_close(attempt, torch.tensor([True, True, False, False]))
        torch.testing.assert_close(p[:3], torch.full((3,), 0.5))
        self.assertEqual(caught.sum().item(), 1)
        self.assertTrue(caught[0, 0])
        caught, _, p = strike(self.cfg, pos, angle, alive, ready, draws)
        self.assertEqual(caught.sum().item(), 2)
        self.assertTrue((p == 1.0).all())

    def test_overlap_resolution(self):
        box = self.cfg.box
        position = torch.tensor([[[0.03, 1.0], [3.95, 1.0], [2.0, 2.0]]])
        r = torch.full((1, 3), 0.08)
        alive = torch.ones(1, 3, dtype=torch.bool)
        after = project_discs(box, position, r, alive)
        diff = box.displacement(after - position)
        torch.testing.assert_close(diff.sum(1), torch.zeros(1, 2))
        self.assertAlmostEqual(diff[0, 0, 0].item(), 0.04, places=5)
        alive[0, 1] = False
        torch.testing.assert_close(project_discs(box, position, r, alive), position)

    def test_optical_interventions_are_not_physics(self):
        cfg = replace(self.cfg, noise=0.0)
        w = torch.zeros_like(self.weights)
        sim = simulation(cfg, w)
        base = sim.start(10, seed=731)
        ref = sim(base)
        self.assertEqual(
            set(ref.records["cohort"].observations),
            {"proximity", "present", "material", "motion", "touch"},
        )
        for eye in ["transparent", "scrambled", "motionless", "monochrome"]:
            other = simulation(cfg, w, eye=eye)
            step = other(base)
            torch.testing.assert_close(step.state.tensors(), ref.state.tensors())
            if eye == "transparent":
                m = step.records["cohort"].observations["material"]
                self.assertFalse((m == 0.22).any())
            elif eye == "scrambled":
                a = ref.records["cohort"].observations
                b = step.records["cohort"].observations
                torch.testing.assert_close(a["material"], b["material"])
                torch.testing.assert_close(a["proximity"], b["proximity"])
                self.assertFalse(torch.equal(a["motion"], b["motion"]))

    def test_no_threat_preserves_population(self):
        sim = simulation(replace(self.cfg, threat=False), self.weights)
        state = sim.start(4, seed=7181)
        for _ in range(40):
            state = sim(state).state
            self.assertTrue(state.groups["cohort"].alive.all())
            self.assertFalse(state.fields["surfaces.active"].any())
            v = state.groups["cohort"].body["velocity"]
            torch.testing.assert_close(
                v.norm(dim=-1), torch.full(v.shape[:-1], self.cfg.speed)
            )
        with self.assertRaises(ValueError):
            survival(sim, 33, 4, 6)

    def test_replicates_and_in_place_candidate_replacement(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            x = self.weights.repeat(2, 1).to(device)
            model = simulation(self.cfg, x, replicates=4)
            start = model.start(8, seed=41)
            self.assertFalse(
                torch.equal(
                    start.groups["cohort"].body["position"][0],
                    start.groups["cohort"].body["position"][1],
                )
            )
            state = start
            for _ in range(12):
                state = model(state).state
                for values in [state.fields, state.groups["cohort"].body]:
                    for val in values.values():
                        torch.testing.assert_close(val[:4], val[4:])
            x[1, -5:] *= -1
            other = model.start(8, seed=41)
            torch.testing.assert_close(
                other.groups["cohort"].genes["steering"][4, 0], x[1]
            )
            self.assertFalse(
                torch.equal(
                    model(start).records["cohort"].actions["turn"],
                    model(other).records["cohort"].actions["turn"],
                )
            )

    def test_selection_depends_only_on_provided_scores(self):
        d = Distribution.start(3, 0.1)
        candidates = d.sample(8, RandomStream(8, "cpu"))
        scores = torch.tensor([0.5, 0.6, 0.9, 0.0, 0.7, 0.8, 0.1, 0.2])
        next_d = d.select(candidates, scores, 2, rate=1.0, floor=0.09)
        torch.testing.assert_close(next_d.center, candidates[[2, 5]].mean(0))
        self.assertTrue((next_d.scale >= 0.09).all())
        with self.assertRaises(ValueError):
            d.select(candidates, scores, 0)

    def test_heading_direction(self):
        torch.testing.assert_close(
            direction(torch.tensor([0.0, math.pi / 2.0])), torch.eye(2)
        )


if __name__ == "__main__":
    unittest.main()

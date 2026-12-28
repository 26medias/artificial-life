import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import pressures as p
from alife.experiments.archive import load
from alife.experiments.hunt_graph import Capture
from alife.habitats.foraging import Risks


class MixedRisks(unittest.TestCase):
    def setUp(self):
        self.w = torch.zeros(1, 50)
        self.target = p.opponent(p.SEEDS[0])[None]
        self.arena = replace(p.ARENA, count=5, projection_steps=3)

    @torch.inference_mode()
    def test_with_free_reserve_reproduces_the_original_pursuit(self):
        old = p.h.build(self.arena, torch.zeros(1, 40), self.target)
        mixed = p.build(
            self.w, self.target, arena=self.arena, risks=Risks(starvation=False)
        )
        left, right = [engine.start(8, seed=175007) for engine in (old, mixed)]
        for _ in range(80):
            x, y = old(left), mixed(right)
            for group in ("cohort", "hunter"):
                self.assertTrue(
                    torch.equal(x.records[group].died, y.records[group].died)
                )
                for k, v in x.records[group].observations.items():
                    self.assertTrue(torch.equal(v, y.records[group].observations[k]))
            left, right = x.state, y.state
        self.assertFalse(left.groups["cohort"].alive.all())

    @torch.inference_mode()
    def test_intake_and_starvation_match_ground_when_the_hunter_cannot_kill(self):
        # Zero steering removes the effect of seeing the additional body.
        old = p.g.build(self.w, arena=replace(self.arena, threat=False))
        mixed = p.build(
            self.w, self.target, arena=self.arena, risks=Risks(capture=False)
        )
        left, right = [engine.start(8, seed=175009) for engine in (old, mixed)]
        for _ in range(90):
            x, y = old(left), mixed(right)
            a, b = x.records["cohort"], y.records["cohort"]
            self.assertTrue(torch.equal(a.died, b.events["starved"]))
            for key in ("received", "loss"):
                self.assertTrue(torch.equal(a.events[key], b.events[key]))
            left, right = x.state, y.state
        self.assertFalse(left.groups["cohort"].alive.all())
        self.assertTrue(torch.equal(left.fields["surface"], right.fields["surface"]))

    @torch.inference_mode()
    def test_all_contacts_settle_and_end_a_life_once(self):
        world = p.build(
            self.w,
            self.target,
            arena=self.arena,
            ground=replace(p.g.GROUND, reserve=0.001, cost=1.0),
        )
        state = world.start(3, seed=175010)
        cohort = state.groups["cohort"]
        hunter = state.groups["hunter"]
        hunter.body["position"].copy_(cohort.body["position"][:, :1])
        outcome = world(state)
        r = outcome.records["cohort"]
        v = r.events
        self.assertTrue(r.died.all())
        self.assertTrue(torch.equal(v["starved"] ^ v["captured"], r.died))
        self.assertTrue(torch.equal(v["caught"], v["captured"]))
        self.assertTrue(torch.equal(v["captured"].sum(1), torch.ones(3)))
        torch.testing.assert_close(v["loss"], v["received"] + cohort.body["energy"])
        self.assertTrue((v["received"] > 0).all())
        self.assertTrue(
            torch.equal(r.events["captured"].any(1), outcome.state.fields["attempt"])
        )

    def test_mutation_replicas_and_archive(self):
        search = replace(
            p.SEARCH, generations=2, candidates=4, elite=2, replicates=2, steps=6
        )
        w = self.w.expand(4, -1)
        sim = p.build(w, self.target, replicas=search.replicates)
        initial = sim.start(8, seed=175011)
        state = sim(initial).state
        x = state.groups["cohort"].body["position"]
        self.assertTrue(torch.equal(x, x[:2].repeat(4, 1, 1)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            seeds = p.SEEDS[:1]
            kwargs = {
                "out": folder,
                "seeds": seeds,
                "search": search,
                "regimes": ("both", "capture"),
            }
            p.study(**kwargs)
            p.study(**kwargs, audit=True)
            p.study(**kwargs, reproduce=True)
            data = load(folder / f"both-{seeds[0]}.json")
            bad = copy.deepcopy(data)
            bad["settings"]["risks"]["capture"] = False
            with self.assertRaises(ValueError):
                p.validate(bad, seeds[0], "both", self.target[0], search)
            with self.assertRaises(ValueError):
                p.validate(data, seeds[0], "both", self.target[0] + 1, search)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU engine")
    @torch.inference_mode()
    def test_graph_replays_moving_hunter_reserve_and_surface(self):
        weights = self.w.cuda().repeat(3, 1)
        sim = p.build(weights, self.target.cuda(), replicas=4, arena=self.arena)
        fast = Capture(sim, 12)
        for seed in (175014, 175015):
            weights.normal_(generator=torch.Generator(device="cuda").manual_seed(seed))
            got = fast(seed, 71)
            state = sim.start(12, seed=seed)
            alive = 0
            for _ in range(71):
                state = sim(state).state
                alive += state.groups["cohort"].size
            torch.testing.assert_close(
                got, alive.float() / 71 / self.arena.count, atol=0, rtol=0
            )
            for key in ("groups", "fields"):
                torch.testing.assert_close(
                    state.tensors()[key], fast.state.tensors()[key], atol=0, rtol=0
                )

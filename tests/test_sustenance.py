import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import sustenance as a
from alife.experiments import routes
from alife.experiments import sustenance as e
from alife.experiments.archive import load, save
from alife.habitats import routes as h
from alife.learning import routes as learning
from alife.learning.branches import (
    PairedSegment,
    matched_draws,
    stack_worlds,
    take_worlds,
)
from alife.learning.segments import trace_blocks
from alife.neural.sustenance import ReinforcedRoutes

FIT = replace(learning.FIT, batches=3, batch=12, check=24)
SMALL = a.Design(4, 6, 3, 6)
SEED = 507000


class PairedLives(unittest.TestCase):
    def setUp(self):
        self.mixture, self.model, _ = learning.train(SEED, FIT)
        self.space = h.SPACES["plane"]

    def build(self, **options):
        control = a.agent(self.model, self.space, SMALL, **options)
        return h.build(
            self.space,
            self.mixture,
            control,
            textures=4,
            maintenance=1 / 16,
            debug=True,
        )

    def test_separate_runs_have_the_same_draws_memories_and_physics(self):
        runner = self.build()
        start = runner.start(SMALL.worlds, seed=SEED)
        stacked = stack_worlds([start] * 3)
        scale = (
            torch.tensor([1.0, 0.0, -1.0]).repeat_interleave(SMALL.worlds).view(-1, 1)
        )
        segment = PairedSegment(
            self.build(scale=scale), a.measure, worlds=SMALL.worlds, block=SMALL.block
        )
        all_states, all_rows = segment(stacked, SMALL.end)
        for i, gain in enumerate((1.0, 0.0, -1.0)):
            initial = take_worlds(stacked, i * SMALL.worlds, SMALL.worlds)
            blocks = list(
                trace_blocks(
                    self.build(scale=gain),
                    initial,
                    SMALL.end,
                    a.measure,
                    block=SMALL.block,
                )
            )
            final = blocks[-1][0]
            trace = torch.cat([row for _, row in blocks])
            twin = take_worlds(all_states, i * SMALL.worlds, SMALL.worlds)
            self.assertTrue(trace.equal(all_rows.split(SMALL.worlds, dim=1)[i]))
            for name, x in twin.groups[a.GROUP].memory.items():
                torch.testing.assert_close(x, final.groups[a.GROUP].memory[name])
            if gain == 0:
                self.assertFalse(twin.groups[a.GROUP].memory["choice.actor"].any())
        with self.assertRaises(ValueError):
            segment(start, SMALL.end)
        with self.assertRaises(ValueError):
            stack_worlds([start, all_states])
        with self.assertRaises(ValueError):
            take_worlds(start, 0, start.worlds + 1)
        with self.assertRaises(ValueError):
            matched_draws(
                3,
                start.device,
                0,
                {"bad": ("normal", (3,), torch.float32)},
                worlds=3,
                copies=2,
            )

    def test_only_actor_is_erased_and_future_bouts_cannot_relearn(self):
        engine = self.build()
        start = engine.start(SMALL.worlds, seed=SEED)
        segment = PairedSegment(
            engine, a.measure, worlds=SMALL.worlds, block=SMALL.block
        )
        state, _ = segment(start, SMALL.branch)
        old = state.groups[a.GROUP].memory
        before = old["choice.actor"].clone()
        self.assertTrue(before.any())
        altered = a.erase(state)
        new = altered.groups[a.GROUP].memory
        self.assertEqual({k for k in old if not old[k].equal(new[k])}, {"choice.actor"})
        self.assertTrue(before.equal(old["choice.actor"]))
        segment = PairedSegment(
            self.build(learn=False), a.measure, worlds=SMALL.worlds, block=SMALL.block
        )
        for base in (state, altered):
            after, _ = segment(base, SMALL.end)
            self.assertTrue(
                after.groups[a.GROUP]
                .memory["choice.actor"]
                .equal(base.groups[a.GROUP].memory["choice.actor"])
            )

    def test_initial_movement_cost_and_partial_refill(self):
        engine = self.build()
        state = engine.start(SMALL.worlds, seed=SEED)
        fields = {**state.fields, "supply": state.fields["supply"].clone()}
        fields["supply"][..., 0] = 1
        fields["supply"][..., 1] = 0
        state = replace(state, fields=fields)
        for _ in range(19):
            state = engine(state).state
        body = state.groups[a.GROUP].body
        self.assertTrue(body["stores"][..., 0].eq(1).all())
        self.assertFalse(body["stores"][..., 1].any())
        fields = {**fields, "supply": fields["supply"].flip(-1)}
        s = engine(replace(state, fields=fields)).state.groups[a.GROUP].body["stores"]
        self.assertTrue(s[..., 0].eq(15 / 16).all())
        self.assertTrue(s[..., 1].eq(1).all())
        with self.assertRaises(ValueError):
            h.Sites(self.space, self.mixture, maintenance=-1)
        with self.assertRaises(ValueError):
            a.Design(10, 7, 3, 2)
        with self.assertRaises(ValueError):
            ReinforcedRoutes(
                [a.f.member(self.model, 4, 0), a.f.member(self.model, 4, 1)], duration=0
            )


class Archive(unittest.TestCase):
    def test_cumulative_encounters_include_bodies_missing_both_and_repeat_visits(self):
        hits = torch.zeros(4, 4, 2, dtype=torch.long)
        hits[0, :3, 0] = 1
        hits[1, 0, 1] = 1
        hits[1, 1, 0] = 1
        hits[2, 1, 1] = 1
        values = a.acquisition(hits, 2)
        self.assertEqual(values["both"].tolist(), [0.25, 0.5])
        self.assertEqual(values["one"].tolist(), [0.5, 0.25])
        self.assertEqual(values["neither"].tolist(), [0.25, 0.25])
        self.assertEqual(values["repeat_one"].tolist(), [0.25, 0.0])
        with self.assertRaises(ValueError):
            a.acquisition(hits, 3)
        hits[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            a.acquisition(hits, 2)

    def test_independent_reconstruction_rejects_changed_values(self):
        mix, model, _ = learning.train(SEED, FIT)
        space = h.SPACES["network"]
        raw = a.sample(model, mix, space, SEED, design=SMALL)
        results = a.inspect(raw, space, SMALL)
        self.assertEqual(len(results["distinct"]["learn.reserve"]), 8)
        self.assertEqual(len(results["repeated"]["keep.reserve"]), 2)
        for key in ("effects", "feedback", "site"):
            other = deepcopy(raw)
            learner = other["records"]["distinct"]["learn"]
            if key == "site":
                other["fork"]["site"] = a.r.encode(torch.full((3 * SMALL.worlds,), 255))
            elif key == "feedback":
                learner[key][1][0] += 1
            else:
                learner[key] = ""
            with self.assertRaises(ValueError):
                a.inspect(other, space, SMALL)

    def test_record_audit_and_regeneration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "record"
            seed = routes.SEEDS[0]
            save(
                root / f"{seed}.json.gz",
                {
                    "settings": routes.settings(seed),
                    "encoder": routes.fit_encoder(SEED, FIT),
                },
            )
            row = e.trial(seed, out, root=root, design=SMALL)
            self.assertTrue(row[e.PRIMARY].isfinite().all())
            for key in ("audit", "reproduce"):
                copy = e.trial(seed, out, root=root, design=SMALL, **{key: True})
                self.assertTrue(copy[e.PRIMARY].equal(row[e.PRIMARY]))
            file = out / f"{seed}.json.gz"
            data = load(file)
            data["settings"]["levels"] += 1
            save(file, data)
            with self.assertRaises(ValueError):
                e.trial(seed, out, root=root, design=SMALL, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_and_eager_paths_agree_on_cuda(self):
        mix, model, _ = learning.train(SEED, FIT)
        space = h.SPACES["volume"]
        raw = a.sample(model, mix, space, SEED, design=SMALL, device="cuda")
        replay = a.sample(
            model, mix, space, SEED, design=SMALL, device="cuda", capture=2
        )
        self.assertEqual(raw, replay)
        a.inspect(raw, space, SMALL)

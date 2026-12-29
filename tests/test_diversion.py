"""Natural routes, single physical store exchanges and readout-only omissions."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import diversion as a
from alife.experiments import diversion as e
from alife.experiments.archive import load
from alife.habitats.wayfinding import GROUP, SPACES
from alife.learning.branches import PairedSegment
from alife.neural.odometry import MotionController
from tests.test_exploration import SMALL, source
from tests.test_tiles import models

DESIGN = a.Design(8, 24, 4)
PILOT = e.SEEDS[0]
PLANE = SPACES["plane"]


class Measure(unittest.TestCase):
    def test_exchange_is_once_and_leaves_other_senses_and_memory_intact(self):
        mix, eye, net = models()
        engine = a.h.build(
            PLANE,
            mix,
            a.Probe(eye, net, PLANE),
            motion_noise=a.o.NOISE,
            fixed_at_birth=True,
        )
        initial = engine.start(4, seed=134)
        state = engine(initial).state
        pop = state.groups[GROUP]
        stores = torch.tensor([[[0.25, 0.75]]]).expand_as(pop.body["stores"])
        pop = replace(pop, body={**pop.body, "stores": stores})
        original = replace(state, groups={GROUP: pop})
        start = a.branch(original)
        # A hook on the actual learned policy sees no intervention label.
        log = []

        def hook(model, inputs):
            frame, options, memory = inputs
            self.assertNotIn("intervention", memory)
            log.append((frame.detach(), options.detach()))

        handle = net.register_forward_pre_hook(hook)
        try:
            once = engine(start)
            engine(once.state)
        finally:
            handle.remove()
        self.assertEqual(len(log), 2)
        for index, (condition, kind) in enumerate(a.ARMS):
            rows = slice(index * 4, index * 4 + 4)
            fork = start.groups[GROUP]
            want = stores.flip(-1) if kind == "swap" else stores
            self.assertTrue(want.equal(fork.body["stores"][rows]))
            for key, x in pop.memory.items():
                if key != "intervention":
                    self.assertTrue(x.equal(fork.memory[key][rows]))
            for key, x in pop.body.items():
                if key != "stores":
                    self.assertTrue(x.equal(fork.body[key][rows]))
            carried = once.state.groups[GROUP]
            self.assertFalse(carried.memory["intervention"][rows, :, 1].any())
            self.assertEqual(
                bool(carried.memory["intervention"][rows, :, 0].all()),
                condition == "hide",
            )
            receipt = carried.body["intake"][rows]
            self.assertTrue(
                carried.body["stores"][rows].equal(
                    (want - 1 / 16 + receipt).clamp_max(1)
                )
            )
            for j, (frame, options) in enumerate(log):
                item = options[rows]
                previous = item[..., 1]
                if condition == "omit" and j == 0:
                    self.assertFalse(previous.any())
                    self.assertFalse(item[..., 3].any())
                else:
                    self.assertTrue(previous.sum(-1).eq(1).all())
                if condition == "erase":
                    self.assertFalse(item[..., -2:].any())
                if condition == "hide":
                    self.assertTrue(frame[rows, ..., 5:7].eq(0.5).all())
        self.assertFalse(pop.memory["intervention"].any())

    def test_ordinary_run_matches_parent_across_all_resets_and_tiling(self):
        mix, eye, net = models()
        for terrain in SPACES.values():
            brain = MotionController(eye, net, terrain.actions, len(terrain.shape))
            engine = a.h.build(
                terrain, mix, brain, motion_noise=a.o.NOISE, fixed_at_birth=True
            )
            run = PairedSegment(
                engine, a.o.measure, worlds=DESIGN.worlds, block=DESIGN.block
            )
            _, data = run(engine.start(DESIGN.worlds, seed=711), DESIGN.end)
            raw = a.sample(eye, mix, net, terrain, 711, design=DESIGN)
            p = a.reconstruct(raw, terrain, DESIGN)
            self.assertTrue(p.motor[:, :, 0].flatten(0, 1).equal(data[..., 0].long()))
            self.assertTrue(p.meals[:, :, 0].flatten(0, 1).equal(data[..., 2:4].bool()))
            self.assertTrue(
                p.reserves[:, :, 0].flatten(0, 1).equal(data[..., 4:6].long())
            )
            self.assertFalse(p.eligible[0].any())
            self.assertTrue(a.summarize(p)["hide.score"] in (None, 0.0))
            shape = torch.Size((DESIGN.end, len(a.ARMS), DESIGN.worlds))
            for branch, msg in ((-1, "duplicate"), (3, "Hidden"), (1, "path")):
                motor = a.decode(raw["motor"], shape)
                motor[2, branch, 2] ^= 1
                with self.assertRaisesRegex(ValueError, msg):
                    a.reconstruct({**raw, "motor": a.encode(motor)}, terrain, DESIGN)
            with self.assertRaisesRegex(ValueError, "intake"):
                a.reconstruct({**raw, "effects": "invalid"}, terrain, DESIGN)

    def test_scores_distinguish_matching_choices_reversals_and_joint_hits(self):
        k, n = len(a.ARMS), 4
        meals = torch.zeros((1, 3, k, n, 2), dtype=torch.bool)
        # In the unchanged order channel 0 is low. One pair goes to the
        # appropriate sites, one always goes left, and one misses on exchange.
        meals[0, 1, 0, :3, 0] = True
        meals[0, 1, 1, 0, 1] = True
        meals[0, 1, 1, 1, 0] = True
        meals[0, 0, :2, 3, :] = True
        meals[0, 2, :2, 3, 0] = True
        mask = torch.ones(1, n, dtype=torch.bool)
        prefix = torch.tensor([1, 12]).expand(1, n, 2)
        initial = prefix[:, None].expand(1, k, n, 2).clone()
        initial[:, 1] = initial[:, 1].flip(-1)
        p = a.Paths(
            torch.zeros((1, 3, k, n), dtype=torch.long),
            meals,
            a.integrate(initial, meals),
            prefix,
            mask,
            mask,
            mask,
            mask,
        )
        values = a.summarize(p)
        self.assertEqual(values["intact.score"], 0.375)
        self.assertEqual(values["intact.own"], 0.75)
        self.assertEqual(values["intact.swap"], 0)
        self.assertEqual(values["intact.both"], 0.25)
        self.assertEqual(values["intact.swap_miss"], 0.25)
        self.assertAlmostEqual(
            float(values["intact.forced"]), (0 + 0 + 0 + (16 + 15 + 14)) / (4 * 3 * 16)
        )
        self.assertEqual(values["intact.across.score"], None)
        none = a.summarize(replace(p, visited=~mask))
        self.assertEqual(none["intact.all"], 0)
        self.assertEqual(none["opportunities"], 0)
        self.assertIsNone(none["intact.score"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_branch_reset_and_evaluation(self):
        mix, eye, net = models()
        for terrain in SPACES.values():
            args = (eye, mix, net, terrain, 944)
            ordinary = a.sample(*args, design=DESIGN, device="cuda")
            captured = a.sample(*args, design=DESIGN, device="cuda", capture=2)
            self.assertEqual(ordinary, captured)
            a.reconstruct(captured, terrain, DESIGN)

    def test_replay_and_policy_binding(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            e.pilot.study(root / "fits", root=root, seeds=[PILOT], fit=SMALL)
            study = e.experiment(
                pilot_root=root, pilot_policies=root / "fits", fit=SMALL
            )
            args = {"seed": PILOT, "out": root / "data", "design": DESIGN}
            initial = study.trial(**args)
            raw = load(root / "data" / f"{PILOT}.json.gz")
            self.assertEqual(raw["settings"]["bodies"]["volume"], PILOT + 770000)
            for op in ("reproduce", "resume", "audit"):
                self.assertEqual(initial, study.trial(**args, **{op: True}))
            with self.assertRaisesRegex(ValueError, "Changed fitted"):
                study.trial(**{**args, "design": a.Design(12, 24, 4)}, audit=True)
            with self.assertRaisesRegex(ValueError, "both bodies"):
                e.verify({"volume": None}, DESIGN)

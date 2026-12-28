"""Self-motion measurements, co-moving axes, motor permutations and training."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import Layout, RandomStream
from alife.experiments import odometry as e
from alife.experiments.archive import load
from alife.habitats import wayfinding as h
from alife.learning import routes as learning
from alife.neural.odometry import (
    MotionController,
    MotionMemory,
    comparisons,
    sample_scores,
)
from tests.test_exploration import FIT, SMALL, source

SEED = e.SEEDS[0]
GROUP = h.GROUP


class MotionTests(unittest.TestCase):
    def test_born_uncalibrated_track_only_after_receipt(self):
        unit = MotionMemory(3, 2, 2)
        layout = Layout(1, 2, torch.device("cpu"))
        state = unit.initial(layout)
        zero = layout.zeros(2)
        initial, _ = unit(state, zero, zero)
        self.assertFalse(initial["samples"].any())

        def step(mem, index, dx, receipt):
            obs = {**mem, "command": layout.full(index, dtype=torch.long)}
            move = torch.tensor([[dx, [0.0, 0.0]]])
            last = torch.tensor([[receipt, [0.0, 0.0]]])
            return unit(obs, move, last)[0]

        a = step(initial, 1, [1.0, 0.0], [1.0, 0.0])
        self.assertFalse(a["displacement"].any())
        b = step(a, 0, [0.0, 2.0], [0.0, 1.0])
        c = step(b, 1, [3.0, 0.0], [0.0, 0.0])
        d = step(c, 2, [-3.0, 0.0], [1.0, 0.0])
        self.assertEqual(c["displacement"][0, 0].tolist(), [[3.0, 2.0], [3.0, 0.0]])
        self.assertEqual(d["displacement"][0, 0].tolist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(
            d["calibration"][0, 0].tolist(), [[0.0, 2.0], [2.0, 0.0], [-3.0, 0.0]]
        )
        self.assertEqual(d["samples"][0, 0].tolist(), [1, 2, 1])
        self.assertFalse(d["recorded"][0, 1].any())
        self.assertFalse(initial["recorded"].any())
        reset = step(c, 0, [0.0, -1.0], [1.0, 0.0])
        self.assertEqual(
            reset["displacement"][0, 0].tolist(), [[0.0, 0.0], [3.0, -1.0]]
        )
        with self.assertRaises(ValueError):
            unit(state, layout.zeros(3), zero)
        with self.assertRaises(ValueError):
            MotionMemory(0, 2, 2)

    def test_rotating_axes_and_renaming_commands_preserves_the_decision(self):
        rng = torch.Generator().manual_seed(31)
        model = e.create(SEED)
        layout = Layout(7, 2, torch.device("cpu"))
        state = model.gland.initial(layout)
        frame = torch.randn((*layout.shape, model.gland.features), generator=rng)
        movement = torch.randn((7, 2, 3), generator=rng)
        traces = torch.randn((7, 2, 2, 3), generator=rng)
        means = torch.randn((7, 2, 6, 3), generator=rng)
        used = torch.rand((7, 2, 6), generator=rng) > 0.75
        samples = torch.ones_like(used, dtype=torch.long)
        draws = torch.rand((7, 2, 6), generator=rng)

        def score(mean, trace, moved, last):
            row = {"calibration": mean, "displacement": trace, "samples": samples}
            length, op = comparisons(row, last, moved)
            return length, model(frame, op, state)[0]

        length, original = score(means, traces, movement, used)
        Q = torch.linalg.qr(torch.randn((3, 3), generator=rng)).Q
        perm = torch.tensor([2, 5, 3, 1, 0, 4])
        rotated, changed = score(
            means[..., perm, :] @ Q, traces @ Q, movement @ Q, used[..., perm]
        )
        torch.testing.assert_close(rotated, length)
        torch.testing.assert_close(changed, original[..., perm])
        a, _ = sample_scores(original, draws)
        b, _ = sample_scores(changed, draws[..., perm])
        self.assertTrue(a.equal(perm[b]))

    def test_only_accumulated_projections_change_at_the_fork(self):
        layout = Layout(8, 1, torch.device("cpu"))
        _, model, _ = learning.train(SEED, FIT)
        policy = e.create(SEED)

        def copy(condition):
            return MotionController(model, policy, 4, 2, condition=condition)

        mem = copy("intact").initial(layout, {})
        mem.update(
            command=layout.full(1, dtype=torch.long),
            recorded=layout.full(True, 2, dtype=torch.bool),
        )
        obs = {
            "motion": layout.full(0.4, 2),
            "intake": layout.zeros(2),
            "internal": layout.full(0.2, 2),
            "texture": layout.full(0.25, 12),
        }

        def decide(condition):
            return copy(condition)(obs, mem, {}, RandomStream(13, "cpu"))

        a = decide("intact")
        x = a.signals["comparisons"]
        self.assertGreater(x[..., 4:].abs().sum(), 0)
        for name, factor in (("erase", 0), ("reverse", -1)):
            b = decide(name)
            y = b.signals["comparisons"]
            self.assertTrue(y[..., :4].equal(x[..., :4]))
            self.assertTrue(y[..., 4:].equal(x[..., 4:] * factor))
            for k in ("frame", "levels", "value"):
                self.assertTrue(a.signals[k].equal(b.signals[k]))
            for k in set(a.memory) - {"command"}:
                self.assertTrue(a.memory[k].equal(b.memory[k]))
        self.assertTrue(decide("uniform").signals["probability"].eq(0.25).all())
        with self.assertRaises(ValueError):
            copy("unknown")

    def test_device_senses_the_actual_short_move_after_crossing_boundary(self):
        mixture, model, _ = learning.train(SEED, FIT)
        brain = MotionController(model, e.create(SEED), 4, 2)
        plane = h.SPACES["plane"]
        simulation = h.build(plane, mixture, brain, motion_noise=0, debug=True)
        state = simulation.start(4, seed=1701)
        sensor = simulation.groups[GROUP].sensor
        obs = sensor(state, GROUP, RandomStream(74, "cpu"))
        self.assertEqual(set(obs), {"intake", "internal", "texture", "motion"})
        self.assertFalse(obs["motion"].any())
        hidden = replace(
            state,
            fields={**state.fields, "sources": state.fields["sources"].roll(1, 0)},
        )
        other = sensor(hidden, GROUP, RandomStream(74, "cpu"))
        for k, v in obs.items():
            self.assertTrue(v.equal(other[k]))
        state.groups[GROUP].body["position"][..., 0] = 4.875
        state.groups[GROUP].body["motor_vectors"][..., 0] = 0.75
        step = simulation(state)
        group = step.state.groups[GROUP]
        self.assertTrue(group.body["position"][..., 0].lt(1).all())
        next_obs = sensor(step.state, GROUP, RandomStream(75, "cpu"))
        self.assertTrue(
            next_obs["motion"].equal(step.records[GROUP].events["displacement"])
        )
        self.assertTrue(next_obs["motion"][..., 0].gt(0.68).all())
        self.assertFalse(group.memory["samples"].any())
        following = simulation(step.state)
        unit = following.state.groups[GROUP]
        self.assertTrue(unit.memory["calibration"].sum(-2).equal(next_obs["motion"]))
        self.assertTrue(unit.memory["samples"].sum(-1).eq(1).all())
        with self.assertRaises(ValueError):
            h.build(plane, mixture, brain, motion_noise=-1)

    def test_fit_restores_the_actor_critic_and_regulator(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            args = {"out": root / "fit", "root": root, "seeds": [SEED], "fit": SMALL}
            e.study(**args)
            e.study(**args, audit=True)
            e.study(**args, reproduce=True)
            policy = e.read(SEED, policies=args["out"], root=root, fit=SMALL)
            init = e.create(SEED)
            for k in ("actor", "critic", "gland"):
                before = dict(getattr(init, k).named_parameters())
                self.assertTrue(
                    any(
                        not p.equal(before[n])
                        for n, p in getattr(policy, k).named_parameters()
                    )
                )
            bad = load(args["out"] / f"{SEED}.json.gz")["policy"]
            bad["settings"]["motion_error"] = 10.0
            with self.assertRaisesRegex(ValueError, "training record"):
                e.validate(bad, SEED, root=root, fit=SMALL)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_ordinary_and_captured_training_agree(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            args = {"root": root, "device": "cuda", "fit": SMALL}
            self.assertEqual(e.train(SEED, **args), e.train(SEED, **args, graph=True))


class TransferTests(unittest.TestCase):
    def test_recover_the_path_under_each_motion_intervention(self):
        from alife.analysis import odometry as a
        from alife.analysis.exploration import Design
        from alife.experiments.evaluate_odometry import PRIMARY, experiment

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            out = root / "policies"
            e.study(out, root=root, seeds=[SEED], fit=SMALL)
            test = experiment(out, SMALL)
            opt = {"root": root, "out": root / "evaluation", "design": Design(4, 4, 4)}
            row = test.trial(SEED, **opt)
            self.assertEqual(test.development, 1)
            self.assertIn("volume.disturbed.intact.visits.same", row)
            self.assertEqual(row[PRIMARY].numel(), 1)
            for op in ("reproduce", "audit"):
                again = test.trial(SEED, **opt, **{op: True})
                for key, v in row.items():
                    if v is None:
                        self.assertIsNone(again[key])
                    else:
                        self.assertTrue(v.equal(again[key]))
            data = load(opt["out"] / f"{SEED}.json.gz")["records"]["plane"]
            del data["records"]["steady"]["erase"]
            with self.assertRaisesRegex(ValueError, "intervention"):
                a.inspect(data, h.SPACES["plane"], opt["design"])

    def test_arms_agree_until_a_history_can_make_a_difference(self):
        from alife.analysis.odometry import ARMS, check_prefix

        commands = {k: torch.zeros(10, 2, dtype=torch.long) for k in ARMS}
        receipt = torch.zeros(10, 2, 2)
        receipt[2, 0, 0] = 1
        commands["reverse"][4, 0] = 2
        check_prefix(commands, receipt)
        commands["erase"][3, 0] = 1
        with self.assertRaisesRegex(ValueError, "directional"):
            check_prefix(commands, receipt)
        commands["erase"][3, 0] = 0
        commands["reverse"][9, 1] = 1
        with self.assertRaisesRegex(ValueError, "directional"):
            check_prefix(commands, receipt)
        commands["exact"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "Newborn"):
            check_prefix(commands, receipt)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_graph_and_ordinary_transfers_agree(self):
        from alife.analysis import odometry as a
        from alife.analysis.exploration import Design

        mixture, model, _ = learning.train(SEED, FIT)
        terrain = h.SPACES["volume"]
        args = (model, mixture, e.create(SEED), terrain, 827001)
        kwargs = {"design": Design(4, 4, 4), "device": "cuda"}
        regular = a.sample(*args, **kwargs)
        fast = a.sample(*args, **kwargs, capture=2)
        self.assertEqual(regular, fast)
        a.inspect(fast, terrain, kwargs["design"])

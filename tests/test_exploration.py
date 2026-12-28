"""Private exploration mixtures and training from physical outcomes."""

import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import Layout, RandomStream
from alife.experiments import exploration as e
from alife.experiments import routes
from alife.experiments.archive import load, save
from alife.habitats import routes as h
from alife.learning import routes as learning
from alife.neural.exploration import ExplorationRate, ExploringRoutes, mix_commands
from alife.neural.routes import RouteController

FIT = replace(learning.FIT, batches=3, batch=12, check=24)
SMALL = e.learn.Fit(batches=5, worlds=8, steps=10)
SEED = e.SEEDS[0]


def source(base):
    seed = SEED - e.OFFSET
    save(
        base / f"{seed}.json.gz",
        {"settings": routes.settings(seed), "encoder": routes.fit_encoder(seed, FIT)},
    )


class Mixtures(unittest.TestCase):
    def test_overlap_ties_and_actual_movement_gradient(self):
        scores = torch.tensor(
            [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        )
        rate = torch.tensor([0.4, 0.2, 0.6], requires_grad=True)
        draws = torch.tensor(
            [[0.1, 0.4, 0.3, 0.9], [0.7, 0.1, 0.2, 0.9], [0.7, 0.8, 0.1, 0.3]]
        )
        command, row = mix_commands(scores, rate, torch.tensor([0.0, 1.0, 0.0]), draws)
        self.assertEqual(command.tolist(), [3, 0, 1])
        self.assertEqual(row["uniform"].tolist(), [True, False, True])
        self.assertEqual(row["departure"].tolist(), [True, False, False])
        torch.testing.assert_close(
            row["probability"],
            torch.tensor(
                [
                    [0.4, 0.4, 0.1, 0.1],
                    [0.85, 0.05, 0.05, 0.05],
                    [0.25, 0.25, 0.25, 0.25],
                ]
            ),
        )
        torch.testing.assert_close(
            row["log_prob"].exp(), torch.tensor([0.1, 0.85, 0.25])
        )
        row["log_prob"].sum().backward()
        torch.testing.assert_close(
            rate.grad, torch.tensor([1 / 0.4, -0.75 / 0.85, 0.0])
        )
        with self.assertRaises(ValueError):
            mix_commands(scores, rate[:1], rate, draws)

    def test_same_random_stream_as_planner_or_uniform_with_arbitrary_action_space(self):
        mixture, model, _ = learning.train(217000, FIT)
        regulator = e.create(SEED)
        for body in h.SPACES.values():
            for chance, policy in ((0.0, "plan"), (1.0, "random")):

                def build(brain, body=body):
                    return h.build(
                        body,
                        mixture,
                        brain,
                        maintenance=e.learn.MAINTENANCE,
                        debug=True,
                    )

                engine = build(
                    ExploringRoutes(model, body.actions, regulator, fixed=chance)
                )
                reference = build(RouteController(model, body.actions, policy=policy))
                x, y = engine.start(8, seed=221), reference.start(8, seed=221)
                for _ in range(20):
                    a, b = engine(x), reference(y)
                    x, y = a.state, b.state
                    sent = a.records[h.GROUP].actions["motor"]
                    self.assertTrue(sent.equal(b.records[h.GROUP].actions["motor"]))
                    self.assertTrue(sent.equal(x.groups[h.GROUP].memory["command"]))
                    self.assertTrue(
                        a.records[h.GROUP].signals["entropy"].isfinite().all()
                    )
                for k, v in y.groups[h.GROUP].memory.items():
                    self.assertTrue(x.groups[h.GROUP].memory[k].equal(v))

    def test_direct_reserve_mask_leaves_planning_and_physiology_intact(self):
        mix, model, _ = learning.train(217000, FIT)
        regulator = e.create(SEED)
        normal = ExploringRoutes(model, 4, regulator)
        masked = ExploringRoutes(model, 4, regulator, mask_stores=True)
        layout = Layout(2, 1, torch.device("cpu"))
        memory = normal.initial(layout, {})
        obs = {
            "texture": layout.full(1.0, 12),
            "intake": layout.zeros(2),
            "internal": layout.full(0.25, 2),
        }
        first = normal(obs, memory, {}, RandomStream(1, "cpu"))
        obs["intake"][..., 0] = 1.0
        a = normal(obs, first.memory, {}, RandomStream(2, "cpu"))
        b = masked(obs, first.memory, {}, RandomStream(2, "cpu"))
        self.assertEqual(a.signals["scores"].max(), 0.75)
        self.assertTrue(a.signals["scores"].equal(b.signals["scores"]))
        self.assertTrue((b.signals["frame"][..., 5:7] == 0.5).all())
        self.assertTrue((obs["internal"] == 0.25).all())
        self.assertTrue(first.memory["count"].eq(1).all())
        with self.assertRaises(ValueError):
            ExploringRoutes(model, 4, regulator, fixed=-0.5)
        with self.assertRaises(ValueError):
            ExploringRoutes(model, 4, ExplorationRate(9))


class FitChecks(unittest.TestCase):
    def test_fresh_episodes_replay_and_bad_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source(root)
            opts = {"root": root, "out": root / "fit", "fit": SMALL, "seeds": [SEED]}
            e.study(**opts)
            e.study(**opts, reproduce=True)
            e.study(**opts, audit=True)
            data = load(root / "fit" / f"{SEED}.json.gz")["policy"]
            model = e.read(SEED, policies=root / "fit", root=root, fit=SMALL)
            self.assertFalse(model.training)
            init = e.create(SEED)
            self.assertFalse(init.actor.weight.equal(model.actor.weight))
            changed = deepcopy(data)
            changed["weights"]["actor.weight"] = [[float("nan")] * 4]
            with self.assertRaisesRegex(ValueError, "weights"):
                e.validate(changed, SEED, root=root, fit=SMALL)
            data["curve"][0]["departure"] = 2.0
            with self.assertRaisesRegex(ValueError, "training record"):
                e.validate(data, SEED, root=root, fit=SMALL)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fitted_regulator_agrees_with_captured_learning(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source(root)
            eager = e.train(SEED, root=root, device="cuda", fit=SMALL)
            graph = e.train(SEED, root=root, device="cuda", fit=SMALL, graph=True)
            self.assertEqual(eager, graph)


class Timing(unittest.TestCase):
    def test_complete_life_replay_in_all_bodies_and_changed_timing(self):
        from alife.analysis import exploration as a
        from alife.experiments.evaluate_exploration import PRIMARY, experiment

        design = a.Design(5, 4, 4)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source(root)
            policies = root / "policies"
            e.study(policies, root=root, seeds=[SEED], fit=SMALL)
            test = experiment(policies, SMALL)
            out = root / "test"
            opts = {"root": root, "out": out, "design": design}
            results = test.trial(SEED, **opts)
            self.assertEqual(results[PRIMARY].numel(), 1)
            for op in ("audit", "reproduce"):
                again = test.trial(SEED, **opts, **{op: True})
                self.assertTrue(again[PRIMARY].equal(results[PRIMARY]))
            self.assertEqual(test.development, 1)
            shape = torch.Size((design.worlds, design.end))
            data = load(out / f"{SEED}.json.gz")["records"]["plane"]
            for row in data["records"].values():

                def schedule(key, row=row):
                    return a.r.decode(row[key]["mask_and_draw"], shape) % 2

                self.assertTrue(schedule("shift").equal(schedule("own").roll(1, 0)))
                self.assertFalse(schedule("p0").any())
                self.assertTrue(schedule("p32").all())
                self.assertTrue((schedule("p1") <= schedule("p2")).all())
            shifted = data["records"]["distinct"]["shift"]
            changed = a.r.decode(shifted["mask_and_draw"], shape)
            changed[0, 0] ^= 1
            shifted["mask_and_draw"] = a.r.encode(changed)
            with self.assertRaisesRegex(ValueError, "Reassigned schedule"):
                a.inspect(data, h.SPACES["plane"], design)
            changed[0, 0] = 0
            shifted["mask_and_draw"] = a.r.encode(changed)
            with self.assertRaisesRegex(ValueError, "command set"):
                a.inspect(data, h.SPACES["plane"], design)
        with self.assertRaises(ValueError):
            a.Design(1, 4, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_schedule_shift_and_ordinary_replay_agree(self):
        from alife.analysis import exploration as a

        mix, model, _ = learning.train(SEED, FIT)
        body = h.SPACES["volume"]
        args = (model, mix, e.create(SEED), body, 7190)
        design = a.Design(4, 4, 4)
        ordinary = a.sample(*args, device="cuda", design=design)
        captured = a.sample(*args, device="cuda", design=design, capture=2)
        self.assertEqual(captured, ordinary)
        a.inspect(captured, body, design)

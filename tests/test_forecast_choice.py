import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import forecast_choice as a
from alife.core import Layout, RandomStream
from alife.experiments import forecast_choice as e
from alife.experiments import routes
from alife.experiments.archive import load, save
from alife.learning import routes as learning
from alife.neural.forecast_choice import ForecastChoice, PredictiveRoutes
from alife.neural.routes import MapSpec, TransitionMemory

FIT = replace(learning.FIT, batches=3, batch=8, check=12)
SMALL = a.r.Design(5, 7, 3)


class Predictions(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(1, 2, torch.device("cpu"))

    def test_abstain_hit_miss_and_individual_commitment(self):
        judge = ForecastChoice(2)
        zero = judge.initial(self.layout)
        truth = torch.tensor([[[0.0, 2.0], [0.0, 3.0]]])
        forecast = torch.eye(2).expand(1, 2, 2, 2)
        valid = torch.tensor([[[True, True], [True, False]]])
        active = torch.tensor([[True, False]])
        first, choice, score = judge(zero, forecast, valid, truth, active)
        self.assertEqual(score.tolist(), [[[-1, 1], [-1, 0]]])
        self.assertEqual(choice.tolist(), [[1, 1]])
        self.assertEqual(first["selected"].tolist(), [[1, -1]])
        new = first
        for _ in range(2):
            new, choice, _ = judge(new, forecast.flip(-1), valid, truth, active)
        self.assertEqual(choice.tolist(), [[1, 0]])
        released, choice, _ = judge(new, forecast, ~valid, truth, ~active)
        self.assertEqual(released["selected"].tolist(), [[-1, 0]])
        self.assertEqual(first["evidence"].tolist(), score.tolist())
        self.assertFalse(zero["evidence"].any())
        with self.assertRaises(ValueError):
            judge(zero, forecast, valid.float(), truth, active)
        with self.assertRaises(ValueError):
            ForecastChoice(0)
        with self.assertRaises(ValueError):
            ForecastChoice(2, 1.5)

    def test_prediction_is_read_before_replacement(self):
        book = TransitionMemory(2, MapSpec(width=2, capacity=3))
        state = book.initial(self.layout)
        _, valid = book.forecast(state)
        self.assertFalse(valid.any())
        for i in (0, 1, 0):
            state = book.observe(
                state, torch.eye(2)[i].expand(1, 2, 2), self.layout.zeros(2)
            )
            state["command"] = torch.tensor([[0, 1]])
        state["command"] = torch.tensor([[0, 0]])
        forecast, valid = book.forecast(state)
        self.assertEqual(valid.tolist(), [[True, False]])
        self.assertEqual(forecast.tolist(), [[[0, 1], [0, 0]]])
        altered = book.observe(
            state, torch.eye(2)[0].expand(1, 2, 2), self.layout.zeros(2)
        )
        altered["command"] = state["command"]
        self.assertFalse(book.forecast(altered)[0].equal(forecast))
        self.assertTrue(book.forecast(state)[0].equal(forecast))

    def test_one_executed_command_for_all_members(self):
        _, model, _ = learning.train(407000, FIT)
        agent = a.combination(model, 4)
        empty = agent.initial(self.layout, {})
        obs = {
            "texture": self.layout.full(1.0, 12),
            "internal": self.layout.zeros(2),
            "intake": self.layout.zeros(2),
        }
        step = agent(obs, empty, {}, RandomStream(451, "cpu"))
        self.assertFalse(step.signals["assessment"].any())
        self.assertFalse(step.signals["expert"].any())
        for i in range(3):
            part = agent.get(step.memory, i)
            self.assertTrue(part["command"].equal(step.actions["motor"]))
            if i == 2:
                self.assertTrue(part["commands"][..., 0].equal(step.actions["motor"]))
        with self.assertRaises(ValueError):
            PredictiveRoutes([a.member(model, 4, 0), a.member(model, 3, 1)])


class Comparisons(unittest.TestCase):
    def test_fresh_recordings_replay_and_raise_on_changed_choices(self):
        with TemporaryDirectory() as base:
            root = Path(base)
            out = root / "results"
            seed = routes.SEEDS[0]
            save(
                root / f"{seed}.json.gz",
                {
                    "settings": routes.settings(seed),
                    "encoder": routes.fit_encoder(407000, FIT),
                },
            )
            row = e.trial(seed, out, root=root, design=SMALL)
            for name in ("audit", "reproduce"):
                fresh = e.trial(seed, out, root=root, design=SMALL, **{name: True})
                self.assertTrue(row[e.PRIMARY].equal(fresh[e.PRIMARY]))
            data = load(out / f"{seed}.json.gz")["records"]
            changed = deepcopy(data)
            template = changed["plane"]["scenes"]["distinct"]
            template["selected"] = a.r.encode(torch.full((SMALL.worlds,), 3))
            with self.assertRaisesRegex(ValueError, "Selected memory"):
                e.verify(changed, SMALL)
            template["selected"] = data["plane"]["scenes"]["distinct"]["selected"]
            template["forecasts"] = a.r.encode(
                torch.full((SMALL.explore, SMALL.worlds), 27)
            )
            with self.assertRaisesRegex(ValueError, "forecast digits"):
                e.verify(changed, SMALL)
            template["forecasts"] = data["plane"]["scenes"]["distinct"]["forecasts"]
            template["outcomes"]["selected"] = template["outcomes"]["selected"][:-4]
            with self.assertRaises(ValueError):
                e.verify(changed, SMALL)

    def test_yoked_control_uses_body_frequencies_and_best_fixed_is_per_fit(self):
        reports = {}
        for body in a.habitat.SPACES:
            offset = 0 if body == "plane" else 1
            for j, texture in enumerate(a.TEXTURES):
                index = (j % 2 + offset) % 2
                one = torch.ones(2, dtype=torch.double)
                row = {"selected": one, "early16": one, "early64": one, "hits": one}
                for i, k in enumerate(a.NAMES):
                    row[k] = row["large_" + k] = one * (i == index)
                    row["selected.use." + k] = row[k][:1]
                reports[body + "." + texture] = row
        metrics = a.contrasts(reports)
        self.assertAlmostEqual(float(metrics["plane.independent"][-1]), 5 / 9)
        self.assertAlmostEqual(float(metrics["all.within"][-1]), 1.0)
        self.assertAlmostEqual(float(metrics["all.selected-within"][-1]), 0.0)
        self.assertAlmostEqual(float(metrics["plane.best32"][-1]), 2 / 3)
        self.assertAlmostEqual(float(metrics["all.best32"][-1]), 5 / 9)
        self.assertAlmostEqual(float(metrics[e.PRIMARY][-1]), 4 / 9)

        # If half the individuals need each memory in one setting, an
        # assignment made without their experience gets half right.
        for k in a.NAMES[:2]:
            report = reports["plane.repeated"]
            report["selected.use." + k] = torch.tensor([0.5])
            report[k] = torch.full((2,), 0.5)
        metrics = a.contrasts(reports)
        self.assertAlmostEqual(
            float(metrics["plane.repeated.selected-within"][-1]), 0.5
        )

    def test_forecast_encoding_and_noncausal_report(self):
        values = torch.cartesian_prod(*[torch.arange(-1, 2) for _ in range(3)]).view(
            3, 9, 3
        )
        raw = a.pack_assessments(values)
        self.assertTrue(a.unpack_assessments(raw, a.r.Design(9, 3, 1)).equal(values))
        with self.assertRaises(ValueError):
            a.pack_assessments(values + 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gpu_lifetimes_match_their_forced_replays(self):
        mixture, model, _ = learning.train(407000, FIT)
        space = a.habitat.SPACES["network"]
        shared, row = a.sample(
            model, mixture, space, "intermediate", 407001, design=SMALL, device="cuda"
        )
        a.inspect(row, a.unpack(shared, space, SMALL), SMALL)

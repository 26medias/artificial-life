"""Spatial association at a fixed parameter count and with separate optical images."""

import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import witness as a
from alife.experiments import evaluate_neighborhood as test
from alife.experiments import neighborhood as e
from alife.experiments.archive import load
from alife.habitats import witness as h
from alife.neural.transitions import CircularMean

SEED = e.SEEDS[0]
TINY = replace(e.FIT, batches=5, worlds=8)
SHORT = a.Design(batches=1, worlds=8)


class Geometry(unittest.TestCase):
    def test_food_and_receiver_never_share_a_sampled_bearing(self):
        d = e.SCENE.lateral
        for r in (0.67, 0.87):
            self.assertGreater(
                math.atan(d / r),
                math.asin(0.105 / math.hypot(d, r)) + math.asin(0.14 / 1.15),
            )
        self.assertLess(math.hypot(0.08, d), 0.245)
        brain = e.w.create(SEED, e.SCENE)
        cfg = replace(e.SCENE, noise=0.0, background=0)
        engine = h.build(brain, cfg, debug=True)
        state = engine.start(48, seed=13)
        material = state.fields["materials"]
        previous = []
        for t in range(4):
            step = engine(state)
            view = step.records[h.OBSERVER].observations["spectrum"][:, 0]
            food = (view.unsqueeze(-2) == material.unsqueeze(1)).all(-1)
            coat = state.fields["coatings"] * state.groups[h.FEEDERS].body[
                "integrity"
            ].unsqueeze(-1)
            receiver = (view.unsqueeze(-2) == coat.unsqueeze(1)).all(-1)
            self.assertTrue(receiver.any(1).all())
            if t < 2:
                self.assertTrue(food.any(1).all())
                previous.append(food)
            else:
                self.assertFalse(food.any())
                for old in previous:
                    self.assertFalse((old & receiver).any())
            self.assertTrue(
                (step.records[h.FEEDERS].events["absorption"] == (t == 1)).all()
            )
            state = step.state

    def test_scrambling_preserves_all_noisy_values_and_consecutive_histories(self):
        brain = e.w.create(SEED)
        normal = a.apparatus(brain, "visible", "cpu", scenes=test.SCENES)
        scrambled = a.apparatus(
            brain, "scrambled", "cpu", scenes=test.SCENES, stride=13
        )
        first, second = (x.start(10, seed=691) for x in (normal, scrambled))
        order = (13 * torch.arange(64)) % 64
        for _ in range(e.SCENE.steps):
            one, two = normal(first), scrambled(second)

            def image(step):
                return step.records[h.OBSERVER].observations["spectrum"]

            self.assertTrue(image(two).equal(image(one)[..., order, :]))
            torch.testing.assert_close(
                one.records[h.OBSERVER].signals["probability"],
                two.records[h.OBSERVER].signals["probability"],
            )
            first, second = one.state, two.state
        with self.assertRaises(ValueError):
            h.Eye(e.SCENE, stride=4)

    def test_circular_pooling_wraps_and_preserves_the_angular_receptive_field(self):
        x = torch.zeros(2, 1, 16, 5, requires_grad=True)
        y = CircularMean(2)(x)
        y[0, 0, 0, 2].backward()
        expected = torch.zeros_like(x)
        expected[0, 0, [14, 15, 0, 1, 2], 2] = 0.2
        self.assertTrue(x.grad.equal(expected))
        values = torch.randn_like(x)
        op = CircularMean(3)
        torch.testing.assert_close(op(values.roll(2, -2)), op(values).roll(2, -2))
        self.assertIs(CircularMean(0)(values), values)
        with self.assertRaises(ValueError):
            CircularMean(8)(x)
        with self.assertRaises(ValueError):
            CircularMean(-1)
        point, local = (e.w.create(SEED, radius=n) for n in (0, 4))
        self.assertEqual(list(point.state_dict()), list(local.state_dict()))
        for k, v in point.state_dict().items():
            self.assertTrue(v.equal(local.state_dict()[k]))
        for name, r in (("visible", 4), ("fine", 8), ("coarse", 2)):
            net = a.apparatus(local, name, "cpu", scenes=test.SCENES)
            self.assertEqual(net.groups[h.OBSERVER].controller.radius, r)

    def test_only_written_records_depend_on_the_current_neighborhood(self):
        point, local = (e.w.create(SEED, radius=n) for n in (0, 4))
        first = h.build(point, e.SCENE)
        second = h.build(local, e.SCENE)
        initial = first.start(7, seed=447)
        step = first(initial)
        a1, a2 = (net(step.state) for net in (first, second))
        for key in ("recall", "attention", "probability", "reconstruction"):
            self.assertTrue(
                a1.records[h.OBSERVER]
                .signals[key]
                .equal(a2.records[h.OBSERVER].signals[key])
            )
        x, y = (s.state.groups[h.OBSERVER].memory for s in (a1, a2))
        self.assertTrue(x["previous"].equal(y["previous"]))
        self.assertFalse(x["links"].equal(y["links"]))


class Trials(unittest.TestCase):
    def test_shift_changes_only_where_the_writer_looks_for_current_evidence(self):
        from tools.inspect_neighborhood import DISTANCES, Shift, generate, measure

        codes = torch.arange(64).view(1, 1, 64, 1).float()
        neighborhood = CircularMean(4)
        moved = Shift(neighborhood, 16)(codes)
        self.assertEqual(moved[0, 0, 0, 0].item(), 16)
        self.assertEqual(moved[0, 0, 55, 0].item(), 7)
        self.assertTrue(Shift(neighborhood, 0)(codes).equal(neighborhood(codes)))
        with self.assertRaises(ValueError):
            Shift(neighborhood, 64)
        brain = e.w.create(SEED, e.SCENE, radius=4)
        normal = a.sample(
            brain, SHORT, SEED + 1000, scenes=test.SCENES, strides=test.STRIDES
        )
        sweep = generate(brain, SEED, SHORT, normal, "cpu")
        values = measure(sweep, normal, SHORT)
        self.assertEqual(len(values["magnitude.gap"]), len(DISTANCES))
        self.assertEqual(values["magnitude.gap"][0], values["gap"][7])
        self.assertEqual(values["magnitude.gap"][-1], values["gap"][-1])
        self.assertEqual(
            values["magnitude.gap"][1], (values["gap"][6] + values["gap"][8]) / 2
        )
        sweep["0"] = sweep["32"]
        with self.assertRaisesRegex(ValueError, "original"):
            measure(sweep, normal, SHORT)

    def test_pairing_archive_and_controls(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            policies = root / "policies"
            opt = {"out": policies, "fit": TINY, "seeds": [SEED]}
            e.study(**opt)
            e.study(**opt, reproduce=True)
            with self.assertRaisesRegex(ValueError, "settings"):
                e.w.read(SEED, policies=policies / "local", fit=TINY, scene=e.SCENE)
            trial = test.experiment(policies, TINY)
            options = {"out": root, "seeds": [SEED], "design": SHORT}
            baseline = trial.study(**options)
            metrics = baseline[SEED]
            self.assertEqual(
                metrics[test.PRIMARY],
                metrics["local.visible.gap"] - metrics["point.visible.gap"],
            )
            self.assertLess(float(metrics["point.scramble.maximum"]), 1e-6)
            self.assertEqual(trial.study(**options, reproduce=True), baseline)
            self.assertEqual(trial.study(**options, audit=True), baseline)
            data = load(root / f"{SEED}.json.gz")["records"]
            data["local"]["draw"] = "altered"
            with self.assertRaisesRegex(ValueError, "draws"):
                test.verify(data, SHORT)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_accelerated_training_preserves_the_local_writer(self):
        opt = {
            "seed": SEED,
            "fit": TINY,
            "radius": 4,
            "scene": e.SCENE,
            "device": "cuda",
        }
        self.assertEqual(e.w.train(**opt), e.w.train(**opt, graph=True))

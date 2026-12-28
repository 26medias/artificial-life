"""Causal checks for a learned, movable receptor."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import aperture as f
from alife.experiments import evaluate_aperture as e
from alife.habitats import aperture as a
from alife.habitats import optics as o
from alife.neural.viewpoint import ViewValue


class ApertureTests(unittest.TestCase):
    def test_positions_and_local_coordinates(self):
        pos = f.EYE.positions(torch.zeros(2))
        self.assertEqual(pos.shape, (9, 2))
        self.assertEqual(pos[0].count_nonzero(), 0)
        self.assertTrue(pos.norm(dim=1).max() < f.CAMERA.radius)
        ref = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        z = a.joints(ref, 4)
        torch.testing.assert_close(
            z[0], torch.tensor([[1.0, 0.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 1.0]])
        )
        torch.testing.assert_close(z[1], z[0].roll(1, dims=0))
        with self.assertRaises(ValueError):
            a.Aperture(choices=0)
        with self.assertRaises(ValueError):
            f.TemporalRing(f.SPEC, touch_channels=0)

    def test_identical_center_can_hide_different_skin_and_side_signals(self):
        cfg = f.CAMERA
        scenes = a.paired_range(cfg, 171, 471)
        positions = f.EYE.positions(scenes[0].position)[None].expand(171, -1, -1)
        views = [a.read(cfg, s, positions) for s in scenes]
        for i, scene in enumerate(scenes):
            images = o.camera(cfg, scene)
            self.assertTrue(torch.equal(views[i][:, 0], images[:, -1]))
            self.assertTrue(torch.equal(o.camera(cfg, scenes[0]), images))
            self.assertTrue((o.skin(cfg, scene)[0].gt(0) == (i == 0)).all())
        self.assertTrue(views[0][:, 1:].ne(views[1][:, 1:]).any())
        self.assertTrue(
            torch.equal(
                f.before(images),
                f.expose(scene, images, torch.zeros(171, dtype=torch.long)),
            )
        )
        with self.assertRaises(ValueError):
            a.read(cfg, scenes[0], positions[:, 0])
        with self.assertRaises(ValueError):
            a.stack(images, images[:, -1], positions)
        with self.assertRaises(ValueError):
            a.paired_range(replace(cfg, radius=0.09), 10, 0)

    def test_only_central_history_is_available_at_decision(self):
        small, large = a.paired_range(f.CAMERA, 28, 473)
        eye, policy = f.make(475)
        left = e.measure(eye, policy, small)
        right = e.measure(eye, policy, large)
        self.assertTrue(torch.equal(left.gains, right.gains))
        self.assertFalse(torch.equal(left.logits, right.logits))
        scores = e.score(
            [left, right], e.MAIN, torch.arange(28).roll(1), identical=True
        )
        self.assertEqual(scores["center"]["tied"], 1)
        self.assertEqual(scores["center"]["rank"], 0)
        # Turning the image one actuator interval rotates all values by one.
        rolled = e.evaluate_options(eye, policy, left.center.roll(8, dims=-2))
        torch.testing.assert_close(rolled, left.gains.roll(1, dims=-1))
        changed = replace(left, gains=left.gains + 1)
        with self.assertRaisesRegex(ValueError, "pre-movement"):
            e.score([changed, right], e.MAIN, torch.arange(28), identical=True)

    def test_prices_randomization_and_refusal_to_move(self):
        values = torch.tensor([[0.05, 0.02], [0.03, 0.01], [0.03, 0.06], [0.02, -0.02]])
        self.assertEqual(ViewValue.choose(values, 0.03).tolist(), [1, 0, 2, 0])
        self.assertEqual(ViewValue.choose(values, 0.06).tolist(), [0] * 4)
        with self.assertRaises(ValueError):
            ViewValue.choose(values, -0.1)
        sample = e.measure(*f.make(479), o.draw(f.CAMERA, 4, 481))
        moved = replace(sample, gains=torch.nn.functional.pad(values, (0, 6)))
        trial = e.steps(moved, 0.03, torch.tensor([1, 2, 3, 0]))
        for arm in ("permuted", "random_direction", "reversed"):
            self.assertEqual(trial[arm]["movement"].mean().item(), 0.5)
        self.assertEqual(trial["uniform"]["movement"].mean().item(), 1)
        for row in trial.values():
            torch.testing.assert_close(
                row["priced"] - row["loss"], row["movement"] * 0.03
            )
        selected = trial["chosen"]["action"]
        x = f.expose(o.draw(f.CAMERA, 4, 481), sample.center, selected[:, 0])
        torch.testing.assert_close(
            e.odds(f.make(479)[0], x),
            sample.logits.gather(1, selected)[:, 0],
            atol=1.0e-5,
            rtol=1.0e-5,
        )

    def test_reproduce_and_reject_corrupted_history(self):
        schedule = f.Schedule(4, 3, 12)
        assay = e.Assay(12, 12, 12, 12)
        seeds = (487,)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "weights"
            out = Path(tmp) / "evaluation"
            f.study(root, seeds=seeds, schedule=schedule)
            f.study(root, seeds=seeds, schedule=schedule, audit=True)
            path = root / "enriched-487.json.gz"
            ref = f.load(path)
            f.save(path, {k: v for k, v in ref.items() if k != "policy"})
            f.study(root, seeds=seeds, schedule=schedule, resume=True)
            self.assertEqual(f.load(path), ref)

            def test(**kwargs):
                return e.study(
                    root, out, seeds=seeds, schedule=schedule, assay=assay, **kwargs
                )

            result = test()
            self.assertEqual(result, test(audit=True))
            self.assertEqual(result, test(resume=True))
            cases = result["means"]["ordinary"]["0.03"]
            cx = cases["mixture"]["chosen"]["priced"]
            self.assertAlmostEqual(
                cx, sum(cases[k]["chosen"]["priced"] * w for k, w in e.MIX.items())
            )
            trial = out / "ordinary-487.json.gz"
            values = e.load(trial)
            values["scores"]["0.03"]["clear"]["chosen"]["rank"] = 2
            e.save(trial, values)
            with self.assertRaisesRegex(ValueError, "differ"):
                test(audit=True)

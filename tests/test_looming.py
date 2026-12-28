import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import evaluate_looming as e
from alife.experiments import looming as l
from alife.habitats import optics as o


class OpticalHistories(unittest.TestCase):
    def test_browser_export_comes_from_the_first_pair_of_fits(self):
        from tools.export_looming import CHECK, EXPORT, encode, export

        eyes, examples = export()
        self.assertTrue(EXPORT.read_text() == encode(eyes))
        for a, b in zip(json.loads(CHECK.read_text()), examples, strict=True):
            self.assertEqual(a["trial"], b["trial"])
            self.assertEqual(a["rays"], b["rays"])
            self.assertEqual(a["port"], b["port"])
            for m in l.MODES:
                torch.testing.assert_close(
                    torch.tensor(a["prediction"][m]), torch.tensor(b["prediction"][m])
                )

    def test_equal_images_different_future_skin_readings(self):
        for clutter in (False, True):
            triples = o.matching(l.CAMERA, 129, 451, background=clutter)
            batches = {k: o.sense(l.CAMERA, scene) for k, scene in triples.items()}
            e.check(batches, scale=False)
            self.assertFalse(
                torch.equal(batches["approach"].images, batches["retreat"].images)
            )
            self.assertTrue(batches["approach"].port.ge(3 * l.CAMERA.rays + 1).all())
            torch.testing.assert_close(
                batches["approach"].skin, triples["approach"].texture[:, 0]
            )
            self.assertFalse(batches["miss"].skin.any())
        pair = o.ambiguous(l.CAMERA, 125, 457)
        data = {k: o.sense(l.CAMERA, v) for k, v in pair.items()}
        e.check(data, scale=True)
        self.assertTrue((data["small"].port > 4 * l.CAMERA.rays).all())
        self.assertFalse(data["large"].port.any())
        address, _ = o.skin(replace(l.CAMERA, horizon=6), pair["large"])
        self.assertTrue(address.gt(5 * l.CAMERA.rays).all())

    def test_occlusion_across_multiple_frames_and_no_future_leakage(self):
        cfg = replace(l.CAMERA, surfaces=2)
        scene = o.draw(cfg, 1, 461)
        scene.active.fill_(True)
        scene.radius.fill_(0.1)
        scene.position[0] = torch.tensor([[0.43, 0.0], [0.93, 0.0]])
        scene.velocity.zero_()
        x = o.camera(cfg, scene)
        self.assertTrue(torch.equal(x[0, -1, 0], scene.color[0, 0]))
        scene.texture.normal_()
        scene.color[:, 1].normal_()
        scene.velocity[:, 1, 0] = -0.16
        self.assertTrue(torch.equal(x, o.camera(cfg, scene)))
        where, what = o.skin(cfg, scene)
        self.assertEqual(where.item(), 4 * cfg.rays + 1)
        torch.testing.assert_close(what, scene.texture[:, 1])

    def test_uniform_logits_and_angular_seam(self):
        cfg = replace(l.CAMERA, rays=8)
        batch = o.sense(cfg, o.draw(cfg, 3, 463))
        batch = replace(batch, port=torch.tensor([0, 1, 9]))
        logits = torch.full((3, 1 + cfg.rays * cfg.horizon), -50.0)
        logits[:, 8] = 0
        logits[:, 0] = 0
        values = e.estimate(batch, logits.double(), batch.skin)
        self.assertTrue(values["probability"].eq(0.5).all())
        self.assertTrue(values["angle"][1:].eq(45.0).all())
        self.assertAlmostEqual(values["time"][2].item(), 1.0)
        self.assertEqual(values["skin"].sum(), 0)

    def test_shared_weights_rotate_with_the_receptor_array(self):
        model = l.create(467)
        x = o.sense(l.CAMERA, o.draw(l.CAMERA, 6, 467)).images.reshape(2, 3, 4, 64, 6)
        old = model.encode(x)
        moved = model.encode(x.roll(7, dims=-2))
        torch.testing.assert_close(moved, old.roll(7, dims=-2))
        self.assertEqual(model.decode(moved).shape, x.shape)
        a, p = model.forecast(old)
        b, q = model.forecast(moved)
        torch.testing.assert_close(q, p)
        torch.testing.assert_close(
            b[..., 1:].unflatten(-1, (5, 64)),
            a[..., 1:].unflatten(-1, (5, 64)).roll(7, dims=-1),
        )
        self.assertEqual(model(x[:, :, :, :48])[0].shape, (2, 3, 241))
        with self.assertRaises(ValueError):
            model(x[:, :, :2])

    def test_small_fits_evaluations_and_replay(self):
        fit = l.Fit(batches=2, worlds=10)
        assay = e.Assay(worlds=256, block=64, pairs=33, scale=29)
        seeds = (479,)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            l.study(root, seeds=seeds, fit=fit)
            l.study(root, seeds=seeds, fit=fit, audit=True)
            self.assertEqual(
                l.train("snapshot", 479, fit), l.load(root / "snapshot-479.json.gz")
            )
            summary = e.study(root, root, seeds=seeds, fit=fit, assay=assay)
            self.assertEqual(
                summary,
                e.study(root, root, seeds=seeds, fit=fit, assay=assay, audit=True),
            )
            row = summary["fits"][0]
            self.assertEqual(row["clutter.snapshot.over_retreat"], 0)
            self.assertEqual(row["scale.history.small"], row["scale.history.large"])
            trial = l.load(root / "479.json.gz")
            bins = trial["streams"]["ordinary"]["history"]["calibration"]
            self.assertEqual(sum(bins["n"]), assay.worlds)
            self.assertAlmostEqual(
                sum(bins["predicted_sum"]) / assay.worlds,
                row["ordinary.history.probability"],
            )
            trial["probes"]["clutter"]["history"]["approach"] = 0.67
            l.save(root / "479.json.gz", trial)
            with self.assertRaisesRegex(ValueError, "disagree"):
                e.study(root, root, seeds=seeds, fit=fit, assay=assay, audit=True)

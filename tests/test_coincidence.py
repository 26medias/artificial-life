"""Physical, sensory and private-state checks for recall across modalities."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import coincidence as c
from alife.experiments import evaluate_coincidence as ev
from alife.experiments.archive import load, save
from alife.habitats.optics import skin
from alife.habitats.trails import Trails, environment, material_emission, sense, visit
from alife.neural.coincidence import Address, ArrayEncoder, Concurrent, coincidence
from alife.neural.memory import Episodes
from alife.spatial import entry_time, normalize


class TrailTests(unittest.TestCase):
    def test_mixed_readings_and_independent_channels(self):
        cfg = Trails()
        scene = environment(cfg, 16, 2)
        sample = sense(cfg, scene)
        self.assertEqual(set(sample), {"light", "odor"})
        self.assertEqual(sample["light"].shape, (16, 4, 64, 6))
        self.assertEqual(sample["odor"].shape, (16, 4, 8, 9))
        changed = sense(cfg, replace(scene, color=-scene.color))
        self.assertTrue(torch.equal(sample["odor"], changed["odor"]))
        self.assertTrue(torch.equal(-sample["light"], changed["light"]))
        changed = sense(cfg, replace(scene, texture=-scene.texture))
        self.assertTrue(torch.equal(sample["light"], changed["light"]))
        self.assertFalse(torch.equal(sample["odor"], changed["odor"]))
        self.assertTrue((sample["odor"] >= 0).all())
        unit = material_emission(scene.texture, cfg.compounds, cfg.contrast)
        self.assertTrue((unit > 0).all())
        torch.testing.assert_close(unit.sum(-1), torch.ones_like(scene.radius))
        # Spatially superpose each source, undoing receptor compression first.
        total = 0
        for i in range(cfg.window.surfaces):
            mask = scene.active & (torch.arange(cfg.window.surfaces) == i)
            total = total + sense(cfg, replace(scene, active=mask))["odor"].expm1()
        torch.testing.assert_close(sample["odor"].expm1(), total)
        dark = sense(cfg, replace(scene, active=torch.zeros_like(scene.active)))
        self.assertFalse(any(x.any() for x in dark.values()))

    def test_each_visit_has_the_claimed_future_contact(self):
        for cfg in (
            c.SCENE,
            Trails(sites=3, window=replace(c.SCENE.window, rays=32, radius=0.05)),
        ):
            w = cfg.window
            texture = normalize(torch.randn(64, w.channels))
            for t in (1, 3, 5):
                state = visit(cfg, texture, 3, t, steps=t)
                address, felt = skin(w, state)
                torch.testing.assert_close(felt, texture)
                self.assertTrue(((address - 1) // w.rays == t - 1).all())
                old = entry_time(
                    w.box,
                    state.position,
                    -(w.frames + cfg.releases - 1) * state.velocity,
                    w.radius + state.radius,
                )
                self.assertFalse((state.active & old.isfinite()).any())

    def test_change_wind_and_remove_a_single_trail(self):
        layout = Layout(16, 1, torch.device("cpu"))
        _, _, identity = ev.contacts(c.SCENE, layout, 2, 0)
        normal, wind, absent = [
            ev.probes(c.SCENE, identity, 2, 0, k)
            for k in ("ordinary", "flow", "absent")
        ]
        for k in ev.SENSES:
            self.assertTrue(torch.equal(absent[0][k], absent[1][k]))
        for a, b in zip(normal, wind, strict=True):
            self.assertTrue(torch.equal(a["light"], b["light"]))
            self.assertFalse(torch.equal(a["odor"], b["odor"]))

    def test_guard_unsupported_histories(self):
        for kw in (
            {"sites": 0},
            {"compounds": 6},
            {"releases": 99},
            {"diffusivity": 1.0},
            {"loss": -1},
        ):
            with self.assertRaises(ValueError):
                Trails(**kw)
        with self.assertRaises(ValueError):
            visit(c.SCENE, torch.zeros(2, 6), 3, 1, steps=7)
        with self.assertRaises(ValueError):
            sense(c.SCENE, environment(c.SCENE, 4, 12), flow=torch.randn(2))


class CoincidenceTests(unittest.TestCase):
    def test_location_invariance_and_single_sense_input(self):
        m = c.create(3)
        x = torch.randn(2, 3, 4, 9, 6)
        z = m({"light": x})["light"]
        self.assertEqual(z.shape, (2, 3, m.spec.keys))
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(2, 3))
        torch.testing.assert_close(z, m["light"](x.flip(-2)))
        self.assertEqual(z.shape, m["light"](x[..., :1, :]).shape)
        full = m({"light": x, "odor": torch.randn(2, 3, 4, 1, 9)})
        self.assertTrue(torch.equal(z, full["light"]))
        with self.assertRaises(ValueError):
            m({"identity": x})
        with self.assertRaises(ValueError):
            m["light"](x[..., :2, :, :])
        with self.assertRaises(ValueError):
            Concurrent({"test": 5})
        with self.assertRaises(ValueError):
            Address(local=0)

    def test_alignment_gradients_and_shuffle(self):
        x = torch.eye(5)
        self.assertLess(coincidence(x, x), coincidence(x, x.roll(1, 0)))
        with self.assertRaises(ValueError):
            coincidence(x, x[:2])
        m = c.create(13)
        obs = sense(c.SCENE, environment(c.SCENE, 8, 22))
        loss, stats = c.objective(m, obs, "together", c.Training())
        _, control = c.objective(m, obs, "shuffled", c.Training())
        self.assertTrue(torch.equal(stats[1:], control[1:]))
        loss.backward()
        for name, p in m.named_parameters():
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0, name)
        encoder = ArrayEncoder(7, Address(frames=2))
        y = torch.randn(2, 5, 7)
        self.assertEqual(encoder.decode(encoder.encode(y)).shape, y.shape)

    def test_reversing_contact_outcomes_leaves_all_keys_unchanged(self):
        layout = Layout(16, 1, torch.device("cpu"))
        past, sign, texture = ev.contacts(c.SCENE, layout, 27, 0)
        query = ev.probes(c.SCENE, texture, 27, 0, "ordinary")
        m = c.create(4)
        store = Episodes(m.spec.keys, 1, 2, recency=0)
        seen = [m["light"](o["light"]) for o in past]
        smelled = [m["odor"](o["odor"]) for o in query]
        a = ev.remember(store, layout, seen, sign)
        b = ev.remember(store, layout, seen, -sign)
        self.assertTrue(torch.equal(a["keys"], b["keys"]))
        self.assertTrue(torch.equal(a["effects"], -b["effects"]))
        first = ev.responses(store, a, smelled, sign)
        other = ev.responses(store, b, smelled, sign)
        torch.testing.assert_close(first[:, 1], -other[:, 1])
        torch.testing.assert_close(first[:, 0] + other[:, 0], torch.ones(16))
        empty = ev.responses(store, store.initial(layout), smelled, sign)
        self.assertTrue((empty[:, 0] == 0.5).all())
        self.assertFalse(empty[:, 1:3].any())

    def test_saved_run_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit = c.Training(worlds=4, batches=2)
            args = {"seeds": (318,), "fit": fit}
            c.study(root, **args)
            c.study(root, **args, audit=True)
            params = {**args, "root": root, "assay": ev.Assay(batch=3, worlds=6)}
            out = root / "audit"
            first = ev.study(out, **params)
            self.assertEqual(first, ev.study(out, **params, audit=True))
            self.assertEqual(first, ev.study(out, **params, resume=True))
            self.assertEqual(ev.aggregate(first, repeats=8)["units"], 1)
            p = out / "shuffled-318.json.gz"
            record = load(p)
            record["observations"]["light.odor.absent"][0][0] = 1.0
            save(p, record)
            for kwarg in ("resume", "audit"):
                with self.assertRaises(ValueError):
                    ev.study(out, **params, **{kwarg: True})

    def test_unpaired_scene_and_independent_change_of_odor_coordinates(self):
        own, other = [
            c.readings(c.SCENE, 8, 24, 0, k, "cpu") for k in ("together", "independent")
        ]
        self.assertTrue(torch.equal(own["light"], other["light"]))
        self.assertFalse(torch.equal(own["odor"], other["odor"]))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fit = c.Training(worlds=4, batches=2)
            args = {"seeds": (135,), "fit": fit}
            c.study(root, **args, modes=("together", "independent"))
            args.update(root=root, controls=True, assay=ev.Assay(batch=8, worlds=16))
            out = root / "test"
            rows = ev.study(out, **args)
            self.assertEqual(rows, ev.study(out, **args, audit=True))
            for k in ("light.light", "odor.odor"):
                for metric in ev.MEASURES:
                    key = k + "." + metric
                    self.assertEqual(
                        rows[0]["reflected"][key], rows[0]["together"][key]
                    )
            self.assertNotEqual(
                rows[0]["reflected"]["light.odor.signed"],
                rows[0]["together"]["light.odor.signed"],
            )
            blocks = {
                m: [
                    load(out / "controls" / f"{m}-135.json.gz")["observations"][
                        "light.odor.ordinary"
                    ]
                ]
                for m in ev.CONTROLS
            }
            check = ev.scene_estimates(blocks, repeats=10)
            self.assertEqual(check["units"], 2)
            self.assertEqual(
                check["estimates"]["together"]["mean"][0],
                rows[0]["together"]["light.odor.correct"][0],
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_same_measurements_on_gpu(self):
        x = environment(c.SCENE, 32, 57)
        y = replace(x, **{k: v.cuda() for k, v in vars(x).items()})
        cpu = sense(c.SCENE, x)
        gpu = sense(c.SCENE, y)
        model = c.create(43)
        first = model(cpu)
        last = model.cuda()(gpu)
        for k in cpu:
            torch.testing.assert_close(cpu[k], gpu[k].cpu(), atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(first[k], last[k].cpu(), atol=3e-5, rtol=1e-5)

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import scatter as s
from alife.core import Layout
from alife.experiments import risk as r
from alife.experiments import scatter as experiment
from alife.experiments.archive import load, save
from alife.habitats import risk, scatter
from alife.neural.risk import AppraisedMotion, RiskSpec

SCENE = replace(r.SCENE, steps=10, rays=24)
SEED = 200002


def model(mode="buffered"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return AppraisedMotion(r.looming.create(SEED), RiskSpec(rays=24), mode=mode)


class Dispersal(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(16, 1, torch.device("cpu"))
        self.fields = s.conditions(SCENE)

    def test_common_field_and_matched_draws(self):
        drift, other, draws = s.schedule(self.fields["drift"], r.LAW, 16, SEED, 0)
        fixed, _, uniforms = s.schedule(self.fields["still"], r.LAW, 16, SEED, 0)
        self.assertTrue(torch.equal(draws, uniforms))
        for key, value in drift.fields.items():
            if key != "plan.good":
                self.assertTrue(torch.equal(value, other.fields[key]))
            if key != "plan.velocity":
                self.assertTrue(torch.equal(value, fixed.fields[key]))
        self.assertFalse(fixed.fields["plan.velocity"].any())
        self.assertTrue(drift.fields["plan.velocity"].norm(dim=-1).gt(0.1).all())
        self.assertTrue(drift.fields["plan.offset"].norm(dim=-1).gt(0.2).all())
        original = drift.fields["plan.good"]
        altered = other.fields["plan.good"]
        self.assertFalse(torch.equal(original, altered))
        self.assertTrue(torch.equal(original.sum(1), altered.sum(1)))
        with self.assertRaises(ValueError):
            s.schedule(SCENE, r.LAW, 16, SEED, 0)

    @torch.inference_mode()
    def test_engine_accepts_the_same_controller_on_the_inertial_body(self):
        scene = self.fields["inertial"]
        sim = risk.build(scene, r.LAW, model(), schedule=scatter.plan, debug=True)
        state = sim.start(16, seed=SEED)
        previous = state.fields["surfaces.active"]
        for _ in range(scene.steps):
            step = sim(state)
            actual = step.records[sim.habitat.group].observations
            self.assertEqual(
                set(actual), {"spectrum", "internal", "last_touch", "feedback"}
            )
            state = step.state
            current = state.fields["surfaces.active"]
            self.assertFalse((current & ~previous).any())
            previous = current

    def test_physical_reconstruction_rejects_an_extra_meal(self):
        field = self.fields["still"]
        plan = s.schedule(field, r.LAW, 16, SEED, 0)[0].fields
        tracks = s.paths(field, plan)
        row = {
            key: torch.zeros(10, 16, dtype=torch.long)
            for key in ("command", "meals", "injuries")
        }
        row["active"] = torch.ones(10, 16, dtype=torch.bool)
        s.verify_contacts(field, plan, tracks, row)
        row["meals"][0, 0] = 1
        with self.assertRaises(ValueError):
            s.verify_contacts(field, plan, tracks, row)

    @torch.inference_mode()
    def verify(self, device, mode):
        layout = replace(self.layout, device=torch.device(device))
        data = s.sample(model(mode).to(device), SCENE, r.LAW, layout, SEED, 0)
        stats = s.inspect(data, mode, SCENE, r.LAW, 16, SEED, 0)
        self.assertEqual(stats["still.rest.contact"], 0)
        self.assertGreater(stats["drift.rest.contact"], 0)
        self.assertEqual(stats["still.intact-no_need.lifetime"], 0)
        self.assertIn(
            experiment.MAIN, experiment.contrasts(dict.fromkeys(r.MODES, stats))
        )
        data["drift"]["shuffled"] = data["drift"]["intact"]
        with self.assertRaisesRegex(ValueError, "recorded motion"):
            s.inspect(data, mode, SCENE, r.LAW, 16, SEED, 0)

    def test_unfelt_transfer(self):
        self.verify("cpu", "unfelt")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA field replay")
    def test_cuda_records_rebuilt_on_cpu(self):
        self.verify("cuda", "unfelt")

    def test_archive_binds_the_initial_scene_and_motor(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(r, "read", return_value=model()),
        ):
            root = Path(folder)
            name = "buffered-197011.json.gz"
            (root / name).write_bytes(b"training")
            out = root / "test"
            opts = {
                "out": out,
                "policies": root,
                "mode": "buffered",
                "seed": 197011,
                "scene": replace(SCENE, steps=3),
                "design": replace(experiment.TEST, worlds=2, batches=1),
            }
            baseline = experiment.trial(**opts)
            self.assertEqual(baseline, experiment.trial(**opts, audit=True))
            self.assertEqual(baseline, experiment.trial(**opts, reproduce=True))
            saved = load(out / name)
            saved["settings"]["transfer"]["inertial"]["inertia"] = 0
            save(out / name, saved)
            with self.assertRaises(ValueError):
                experiment.trial(**opts, audit=True)

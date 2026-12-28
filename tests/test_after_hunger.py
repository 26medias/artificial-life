import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import satiation as s
from alife.core import Layout
from alife.experiments import after_hunger as experiment
from alife.learning.risk import Course
from alife.neural.risk import AppraisedMotion, RiskSpec

LAW = experiment.r.LAW
SCENE = replace(experiment.r.SCENE, rays=24)


def model(mode="buffered"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(197002)
        return AppraisedMotion(
            experiment.r.looming.create(197002), RiskSpec(rays=24), mode=mode
        )


class AfterHunger(unittest.TestCase):
    def setUp(self):
        self.brain = model()
        self.layout = Layout(4, 1, torch.device("cpu"))
        self.course = Course(s.scene(SCENE), LAW)
        self.data, self.draws = s.schedule(self.course, self.layout, 197002, 0)

    @torch.inference_mode()
    def test_after_three_frames_only_concentration_can_matter(self):
        state = s.prepare(self.course, self.brain, self.data, 3)
        self.assertTrue(torch.equal(*state.memory["history"].chunk(2)))
        self.assertFalse(torch.equal(*state.memory["pool"].chunk(2)))
        first = s.follow(self.course, self.brain, state, self.draws)
        alternate = s.follow(
            self.course, self.brain, s.exchange(state, "pool"), self.draws
        )
        s.verify_exchange(first, alternate)
        self.assertFalse(torch.equal(first["probability"], alternate["probability"]))
        state.memory["keys"][0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            s.verify_pairs(state, 3, unfelt=False)

    @torch.inference_mode()
    def test_at_restoration_history_and_pool_both_vary(self):
        state = s.prepare(self.course, self.brain, self.data, 0)
        self.assertFalse(torch.equal(*state.memory["history"].chunk(2)))
        frames = s.exchange(state, "frames")
        self.assertTrue(torch.equal(frames.memory["pool"], state.memory["pool"]))
        self.assertFalse(torch.equal(frames.memory["history"], state.memory["history"]))
        s.verify_exchange(
            s.follow(self.course, self.brain, state, self.draws),
            s.follow(self.course, self.brain, s.exchange(state, "both"), self.draws),
        )
        with self.assertRaises(ValueError):
            s.prepare(self.course, self.brain, self.data, 20)

    def samples(self, mode, device="cpu"):
        brain = model(mode).to(device)
        layout = Layout(4, 1, torch.device(device))
        course = Course(s.scene(SCENE), LAW, device)
        row = experiment.sample(course, brain, layout, 197002, 1)
        stats = experiment.inspect(row, course.cfg, 4, mode)
        for cue in experiment.CUES:
            self.assertTrue(
                torch.equal(
                    stats[cue + ".change"][:1],
                    stats[cue + ".frame_effect"] + stats[cue + ".pool_effect"],
                )
            )
            self.assertTrue(
                torch.equal(
                    stats[cue + ".change"], stats[cue + ".gain"] - stats[cue + ".loss"]
                )
            )
        return row, stats

    def test_rounding_allowed_only_for_policy_probabilities(self):
        values = torch.tensor([0.25, 0.125])
        flipped = values.flip(0)
        rounded = flipped.nextafter(torch.zeros_like(flipped))
        s.verify_exchange({"probability": values}, {"probability": rounded})
        with self.assertRaises(ValueError):
            s.verify_exchange({"probability": values}, {"probability": flipped + 1e-6})
        for key in ("action", "stores", "food"):
            with self.assertRaises(ValueError):
                s.verify_exchange({key: values}, {key: rounded})

    def test_blind_histories_and_archive_corruption(self):
        row, stats = self.samples("unfelt")
        for key in ("change", "tv", "projection", "distance"):
            self.assertFalse(stats["injury." + key].any())
        row["3"]["exchange_pool"]["commands"] = ""
        with self.assertRaises(ValueError):
            experiment.inspect(row, self.course.cfg, 4, "unfelt")

    def test_rebuild_collisions_from_movement(self):
        origin = torch.tensor([[0.9, 0.0]])
        drift = torch.tensor([[-0.13, 0.0]])
        code = torch.zeros(2, 2, 1, 8, dtype=torch.long)
        with self.assertRaises(ValueError):
            experiment.verify_motion(code, self.course.cfg, (origin, drift))
        code[..., 5] = 16
        self.assertTrue(
            experiment.verify_motion(code, self.course.cfg, (origin, drift)).all()
        )
        code[..., 0] = 16
        with self.assertRaises(ValueError):
            experiment.verify_motion(code, self.course.cfg, (origin, drift))

    def test_trial_reproduction_and_source_binding(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(experiment.r, "read", return_value=self.brain),
        ):
            root = Path(folder)
            path = root / "buffered-197011.json.gz"
            path.write_bytes(b"source")
            opts = {
                "policies": root,
                "out": root / "test",
                "cfg": SCENE,
                "seed": 197011,
                "mode": "buffered",
                "design": replace(experiment.TEST, worlds=2, batches=1),
            }
            trial = experiment.trial(**opts)
            for check in ("reproduce", "audit"):
                copy = experiment.trial(**opts, **{check: True})
                torch.testing.assert_close(copy, trial, atol=0, rtol=0)
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                experiment.trial(**opts, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU recovery and exchange")
    def test_cuda_population_has_exact_swaps(self):
        self.samples("buffered", "cuda")
        self.samples("instant", "cuda")

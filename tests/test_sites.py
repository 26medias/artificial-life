"""A controlled arrival test with a separate standard-library implementation."""

import math
import random
import unittest
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import sites as a
from alife.analysis.measurements import decode, encode
from alife.experiments import sites as study
from alife.neural.odometry import MotionController
from alife.probes import approaches as release
from alife.probes import sites as p
from tests.test_tiles import models


class Host(unittest.TestCase):
    def test_portable_route_evaluation(self):
        records = release.evaluate(release.continue_motion, seed=6421, count=17)
        self.assertEqual(records["forward"]["first_site"], 1.0)
        self.assertEqual(records["reverse"]["second_site"], 1.0)
        self.assertEqual(records["side"]["miss"], 1.0)
        self.assertTrue(all(x["score"] == 0 for x in records.values()))
        with self.assertRaises(ValueError):
            release.evaluate(release.continue_motion, count=0)

    def test_direction_control_changes_only_the_guided_approach(self):
        variants = release.approach(823, 17)
        for f, r, s in zip(*variants.values(), strict=True):
            self.assertEqual(f.guide[:-4], r.guide[:-4])
            self.assertEqual(sorted(f.guide), sorted(r.guide))
            for t in (r, s):
                self.assertEqual(f, replace(t, guide=f.guide))
            for t, expected in ((f, 0), (r, 1), (s, 2)):
                self.assertEqual(t.arrival([t.guide[-1]] * p.MOVES), expected)
                self.assertEqual(sum(sum(obs.intake) for obs in t.guide_frames(0)), 2)
        with self.assertRaises(ValueError):
            release.variations(
                p.draw(random.Random(18), shape="corner"), random.Random(18)
            )

    def test_arrivals_origin_and_intake_follow_executed_commands(self):
        for d in (2, 3):
            for shape in p.SHAPES:
                for test in a.cases(337, 4, d, shape):
                    self.assertEqual(sorted(test.guide[: 2 * d]), list(range(2 * d)))
                    # Rebuild in reverse, taking release as the origin.
                    position = (0.0,) * d
                    for j in range(len(test.guide), 0, -1):
                        if j in test.arrivals:
                            self.assertEqual(
                                position, test.sites[test.arrivals.index(j)]
                            )
                        position = p.add(
                            position, p.along(test.motors[test.guide[j - 1]], -1)
                        )
                    self.assertAlmostEqual(
                        math.hypot(*test.sites[0]),
                        math.hypot(*test.sites[1]),
                        delta=4 / p.SCALE,
                    )
                    for first in (0, 1):
                        frames = list(test.guide_frames(first))
                        self.assertEqual(
                            [i for i, r in enumerate(frames) if r.intake[first]],
                            [test.arrivals[0]],
                        )
                        self.assertEqual(
                            [i for i, r in enumerate(frames) if r.intake[1 - first]],
                            [test.arrivals[1]],
                        )
                        self.assertEqual(
                            [r.previous for r in frames] + [test.release(0).previous],
                            [None, *test.guide],
                        )
                        self.assertEqual(
                            replace(test.release(0), internal=(14 / 16, 8 / 16)),
                            test.release(1),
                        )

    def test_boundary_and_complete_pair_denominator(self):
        self.assertEqual(
            {f.name for f in fields(p.Reading)},
            {"previous", "motion", "intake", "texture", "internal", "draws"},
        )
        self.assertEqual(p.entry((0.75, 0), (-0.5, 0)), 0.5)
        self.assertEqual(p.entry((0.5, 0.5), (-1, 0)), 0.5)
        self.assertEqual(p.entry((0.75, 0), (0, 1)), math.inf)
        self.assertEqual(p.entry((0.1, 0), (0, 0)), 0.0)
        self.assertEqual(p.summarize([[0, 1, 1, 0]])["both"], 1)
        self.assertEqual(p.summarize([[1, 0, 0, 1]])["opposite"], 1)
        self.assertEqual(p.summarize([[0, 0, 2, 3]])["score"], 0)
        for invalid in ([], [[0, 1]], [[4, 0, 1, 2]]):
            with self.assertRaises(ValueError):
                p.summarize(invalid)
        case = p.draw(random.Random(13))
        for invalid in ([0], [False] * 6, [-1] * 6, [0] * 5 + [4]):
            with self.assertRaises(ValueError):
                case.arrival(invalid)

    def test_reference_controls_expose_always_retracing(self):
        for d in (2, 3):
            for mode in p.MODES:
                row = p.evaluate(
                    lambda k, m=mode: p.Reference(k, m),
                    seed=337,
                    count=8,
                    dimension=d,
                    shape="diagonal",
                )
                self.assertEqual(row["score"], float(mode == "scarce"))
                if mode == "last":
                    self.assertEqual(row["correct"], 0.5)
                    self.assertEqual(row["wrong"], 0.5)


class Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.eye, cls.net = models()

    def test_each_host_reading_matches_its_batched_counterpart(self):
        for d in (2, 3):
            trials = a.cases(423, 5, d, "corner")
            batch = a.Batch(trials)
            frames = list(batch.guidance())
            for j, (first, need) in enumerate(a.COPIES):
                for i, test in enumerate(trials):
                    row = j * len(trials) + i
                    for t, x in enumerate(test.guide_frames(first)):
                        obs, draw, cmd = frames[t]
                        self.assertEqual(int(cmd[row]), test.guide[t])
                        self.assertEqual(
                            set(obs), {"texture", "motion", "internal", "intake"}
                        )
                        for key, v in obs.items():
                            torch.testing.assert_close(
                                v[row, 0], torch.tensor(getattr(x, key), dtype=v.dtype)
                            )
                        torch.testing.assert_close(
                            draw.quantiles[row, 0], torch.tensor(x.draws)
                        )
                    self.assertEqual(
                        tuple(batch.lower[row, 0].tolist()), test.release(need).internal
                    )

    @torch.inference_mode()
    def test_exchange_changes_only_two_displacement_vectors_at_release(self):
        batch = a.Batch(release.approach(812, 7)["side"])
        controls = []
        run = batch.free

        def record(actor, memory, *, hide):
            controls.append(
                (actor.condition, hide, {k: x.clone() for k, x in memory.items()})
            )
            return run(actor, memory, hide=hide)

        with patch.object(batch, "free", side_effect=record):
            batch.measure(self.eye, dict.fromkeys(a.FITS, self.net))
        for intact, hidden, erased, exchanged in (controls[:4], controls[4:]):
            self.assertEqual(intact[:2], ("intact", False))
            self.assertEqual(hidden[:2], ("intact", True))
            self.assertEqual(erased[:2], ("erase", False))
            self.assertEqual(exchanged[:2], ("intact", False))
            for k, v in intact[2].items():
                self.assertTrue(v.equal(hidden[2][k]))
                self.assertTrue(v.equal(erased[2][k]))
                expected = v.flip(-2) if k == "displacement" else v
                self.assertTrue(expected.equal(exchanged[2][k]))
            self.assertFalse(
                intact[2]["displacement"].equal(exchanged[2]["displacement"])
            )

    @torch.inference_mode()
    def test_every_free_choice_matches_a_sequential_actor(self):
        trials = a.cases(908, 3, 2, "corner")
        batch = a.Batch(trials)
        actor = MotionController(self.eye, self.net, 4, 2)
        decisions = batch.free(actor, batch.prepare(actor))

        class Single:
            def __init__(self, d):
                self.memory = actor.initial(a.Layout(1, 1, "cpu"), {})

            def __call__(self, x):
                if x.previous is not None:
                    self.memory["command"] = torch.tensor([[x.previous]])
                obs = {
                    k: torch.tensor(getattr(x, k), dtype=torch.float32)[None, None]
                    for k in ("motion", "internal", "intake", "texture")
                }
                out = actor(
                    obs, self.memory, {}, a.Draws(torch.tensor(x.draws)[None, None])
                )
                self.memory = out.memory
                return int(out.actions["motor"][0, 0])

        for i, (first, need) in enumerate(a.COPIES):
            for j, trial in enumerate(trials):
                self.assertEqual(
                    trial.run(Single, first, need), tuple(decisions[i, j].tolist())
                )

    def check_archive(self, device):
        trials = a.cases(227, 8, 3, "diagonal")
        _, eye, net = models()
        raw = a.Batch(trials, device).measure(eye, dict.fromkeys(a.FITS, net))
        raw.update({m: a.reference(trials, m) for m in p.MODES})
        row = a.inspect(trials, raw, independent=True)
        self.assertEqual(row["fixed-repeated.intact.score"], [0.0])
        self.assertEqual(row["fixed.hide.score"], [0.0])
        x = decode(raw["fixed.hide"], torch.Size((4, 8, p.MOVES)))
        x[1, 0, 0] = (x[0, 0, 0] + 1) % 6
        with self.assertRaisesRegex(ValueError, "reserve"):
            a.inspect(trials, {**raw, "fixed.hide": encode(x)})
        x[1, 0, 0] = 6
        with self.assertRaises(ValueError):
            a.arrivals(trials, x)
        with self.assertRaises(ValueError):
            a.inspect(trials, {"uniform": raw["uniform"]})

    def test_rebuild_archive_and_detect_invalid_controls(self):
        self.check_archive("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA paired site test")
    def test_rebuild_device_actions_with_the_portable_host(self):
        self.check_archive("cuda")

    def test_changed_archive_binding(self):
        seed = study.SEEDS[0]
        reader = study.h.experiment()
        with (
            TemporaryDirectory() as temp,
            patch.object(
                study.h,
                "experiment",
                return_value=replace(
                    reader,
                    read=lambda *_: (None, (self.eye, dict.fromkeys(a.FITS, self.net))),
                ),
            ),
        ):
            path = Path(temp)
            weights = path / f"{seed}.json.gz"
            weights.write_bytes(b"steering")
            eye = path / f"{seed - study.h.e.prior.OFFSET}.json.gz"
            eye.write_bytes(b"sensory")
            args = {
                "out": path / "tests",
                "root": path,
                "policies": path,
                "baseline": path,
                "count": 3,
                "seeds": [seed],
            }
            expected = study.study(**args)
            self.assertEqual(expected, study.study(**args, audit=True))
            self.assertEqual(expected, study.study(**args, reproduce=True))
            eye.write_bytes(b"different")
            with self.assertRaises(ValueError):
                study.study(**args, audit=True)

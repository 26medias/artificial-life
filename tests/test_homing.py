"""The same initial brain and draw streams with a different source distribution."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import homing as a
from alife.analysis.exploration import Design
from alife.experiments import evaluate_homing as trial
from alife.experiments import homing as e
from alife.experiments.archive import load
from alife.habitats import tiles as h
from alife.habitats import wayfinding as w
from alife.learning.windows import Windows
from alife.neural.odometry import MotionController
from tests.test_exploration import SMALL, source
from tests.test_tiles import models

SEED = e.SEEDS[0]
SPACE = w.SPACES["plane"]
DESIGN = Design(4, 4, 4)


class Supply(unittest.TestCase):
    def test_training_starts_at_the_same_fork_as_the_independent_evaluation(self):
        mix, encoder, net = models()
        control = MotionController(encoder, net, 4, 2)
        settings = (SPACE, mix, control)
        fixed = e.HABITAT(*settings, motion_noise=0.02, debug=True)
        ordinary = h.build(*settings, motion_noise=0.02, debug=True)
        control = w.build(*settings, motion_noise=0.02, debug=True)
        for seed in (34, 53):
            a1 = fixed.start(16, seed=seed)
            a2 = h.restrict(ordinary.start(16, seed=seed), "nearest")
            a3 = control.start(16, seed=seed)
            self.assertTrue(a1.fields["limited"].all())
            for key, x in a1.fields.items():
                self.assertTrue(x.equal(a2.fields[key]), key)
            subjects = [
                sim(initial).records[h.GROUP]
                for sim, initial in ((fixed, a1), (ordinary, a2), (control, a3))
            ]
            for other in subjects[1:]:
                for key, x in subjects[0].observations.items():
                    self.assertTrue(x.equal(other.observations[key]))
                self.assertTrue(
                    subjects[0].actions["motor"].equal(other.actions["motor"])
                )
        one, two = (Windows(engine, 8, 5, 919)(2) for engine in (fixed, control))
        self.assertEqual(one[1].signature, two[1].signature)
        for key, x in one[1].series.items():
            self.assertTrue(x.equal(two[1].series[key]))

    def test_never_finding_food_and_losing_access_count_in_full(self):
        meals = torch.zeros(DESIGN.end, DESIGN.worlds, 2, dtype=torch.bool)
        meals[0, 0] = True
        meals[-1, 1] = True
        meals[-1, 2, 0] = True
        stores = torch.zeros_like(meals, dtype=torch.long)
        stores[-1, 1] = 16
        row = a.measures(meals, stores, DESIGN)
        self.assertEqual(row["found"][-1], 0.5)
        self.assertEqual(row["late_both"], 0.25)
        self.assertEqual(row["late_reserve"], 1 / 64)
        self.assertEqual(row["late_supplied"], 1 / 64)

    def test_reconstructed_contacts_on_both_landscapes_and_unobserved_sources(self):
        mix, encoder, net = models()
        raw = a.sample(
            encoder, mix, {"fixed": net, "repeated": net}, SPACE, 381, design=DESIGN
        )
        row = a.inspect(raw, SPACE, DESIGN)
        self.assertTrue(row["fixed-repeated.nearest.intact.late_reserve"].eq(0).all())
        self.assertEqual(raw["records"]["fixed"], raw["records"]["repeated"])
        moved = raw["records"]["fixed"]["intact"]["nearest"]
        moved["keep"][0][0][0] += 1
        with self.assertRaisesRegex(ValueError, "Retained"):
            a.inspect(raw, SPACE, DESIGN)
        moved["keep"][0][0][0] -= 1
        moved["positions"] = "changed"
        with self.assertRaisesRegex(ValueError, "Invalid path"):
            a.inspect(raw, SPACE, DESIGN)
        del raw["records"]["fixed"]["intact"]["nearest"]
        with self.assertRaisesRegex(ValueError, "supply"):
            a.inspect(raw, SPACE, DESIGN)


class Training(unittest.TestCase):
    def test_train_archive_and_evaluate_matching_initializations(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            fixed, baseline = root / "fixed", root / "baseline"
            opt = {"root": root, "seeds": [SEED], "fit": SMALL}
            e.prior.study(baseline, **opt)
            e.study(fixed, **opt)
            e.study(fixed, **opt, reproduce=True)
            with self.assertRaisesRegex(ValueError, "training record"):
                e.read(SEED, policies=baseline, root=root, fit=SMALL)
            first = load(fixed / f"{SEED}.json.gz")["policy"]["settings"]
            second = load(baseline / f"{SEED}.json.gz")["policy"]["settings"]
            self.assertEqual(first.pop("supply"), "nearest_at_birth")
            self.assertEqual(first, second)
            test = trial.experiment(fixed, baseline, SMALL)
            args = {"root": root, "out": root / "test", "design": DESIGN}
            stats = test.trial(SEED, **args)
            self.assertEqual(stats[trial.PRIMARY].numel(), 1)
            for op in ("reproduce", "audit"):
                record = test.trial(SEED, **args, **{op: True})
                for key, x in stats.items():
                    self.assertTrue(x.equal(record[key]))
            with self.assertRaisesRegex(ValueError, "Changed"):
                trial.experiment(baseline, fixed, SMALL).trial(SEED, **args, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_training_with_a_fixed_pair_matches_graph(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            kwargs = {"root": root, "fit": SMALL, "device": "cuda"}
            self.assertEqual(
                e.train(SEED, **kwargs), e.train(SEED, graph=True, **kwargs)
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_both_schedules_and_both_terrain_branches_match_graph(self):
        mix, model, net = models()
        networks = {"fixed": net, "repeated": e.prior.create(SEED + 1)}
        args = (model, mix, networks, w.SPACES["volume"], 456)
        setup = {"design": DESIGN, "device": "cuda"}
        one = a.sample(*args, **setup)
        two = a.sample(*args, **setup, capture=2)
        self.assertEqual(one, two)
        a.inspect(two, w.SPACES["volume"], DESIGN)

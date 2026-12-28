import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import evaluate_hunger as e

TINY = e.Design(batches=1, worlds=16, probe=16, seed=187009, pairs=187010)


class SurvivalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = e.h.create("latent", 187011)
        cls.data = e.evaluate(cls.brain, "latent", design=TINY)

    def test_resource_accounts_and_both_causes_of_death(self):
        cells = e.inspect(self.data, "latent", TINY)
        for case in e.TESTS:

            def value(k, case=case):
                return cells[case + "." + k]

            self.assertEqual(
                float(value("starved") + value("died_injured") + value("survivors")),
                1.0,
            )
            self.assertEqual(float(value("lifetime")), float(value("survival").sum()))
        for key in ("energy", "health_loss", "alive", "starved", "injuries"):
            bad = deepcopy(self.data)
            bad["lives"]["ordinary"][0]["counts"][0][e.LEDGER.index(key)] += 91
            with self.assertRaises(ValueError):
                e.inspect(bad, "latent", TINY)

    def test_donor_has_no_access_to_the_recipients_future(self):
        layout = Layout(TINY.worlds, 1, torch.device("cpu"))
        meal = e.h.MEAL
        life, draws = e.batch(e.h.DEFAULT, meal, layout, TINY.seed, 0)
        with torch.inference_mode():
            normal = e.rollout(self.brain, meal, life, draws)
            readings = normal["sensed"].roll(-1, 1)
            self.assertTrue(
                torch.equal(readings[0, -1], meal.stores.sense(life.reserves)[0])
            )
            after_death = ~normal["active"][1:]
            self.assertTrue(after_death.any())
            self.assertTrue(
                torch.equal(
                    normal["sensed"][1:][after_death],
                    meal.stores.sense(normal["after"][:-1])[after_death],
                )
            )
            donor = e.rollout(self.brain, meal, life, draws, readings=readings)
            replacement = readings.clone()
            replacement[1:] = 1 - replacement[1:]
            altered = e.rollout(self.brain, meal, life, draws, readings=replacement)
            self.assertTrue(
                torch.equal(donor["probability"][0], altered["probability"][0])
            )
            self.assertTrue(torch.equal(donor["before"][0], life.reserves))

    def test_both_readings_and_individual_pool_exchanges(self):
        cells = e.check_pairs(self.data["pairs"], "latent", TINY)
        for outcome in e.VIEWS:
            for material in e.SIGNATURES:
                prefix = f"{outcome}.{material}."
                change = cells[prefix + "conflict"]
                torch.testing.assert_close(
                    cells[prefix + "pool0"] + cells[prefix + "pool1"], change
                )
                torch.testing.assert_close(
                    cells[prefix + "hunger"] - cells[prefix + "injury"], change
                )
        altered = deepcopy(self.data["pairs"])
        altered["harmful.familiar"][-1][0][2] = 0.88
        with self.assertRaises(ValueError):
            e.check_pairs(altered, "latent", TINY)
        absent = e.paired(self.brain, "unfelt", TINY, "cpu")
        self.assertFalse(
            e.check_pairs(absent, "unfelt", TINY)["harmful.familiar.conflict"].any()
        )

    def test_paired_comparisons_resample_fits(self):
        row = e.inspect(self.data, "latent", TINY)
        rows = {(s, m): row for s in e.SEEDS for m in e.MODES}
        result = e.summarize(rows, {}, repeats=12)
        self.assertEqual(result["units"], 8)
        self.assertEqual(
            result["estimates"]["latent-unfelt.ordinary.lifetime"]["zero"], [8]
        )
        self.assertEqual(
            result["estimates"]["latent-grounded.ordinary.survival"]["zero"], [8] * 48
        )

    def test_compatible_policy_and_reference_archive(self):
        with tempfile.TemporaryDirectory() as path:
            fit = replace(e.h.FIT, worlds=8, batches=1)
            config = {"seeds": e.SEEDS[:1], "modes": ["unfelt"], "fit": fit}
            root = Path(path)
            e.h.study(root, **config)
            params = {**config, "out": root / "eval", "root": root, "design": TINY}
            rows = e.study(**params)
            first = e.SEEDS[0]
            self.assertEqual(
                float(rows[first, "unfelt"]["ordinary-donor.lifetime"]), 0.0
            )
            e.study(**params, audit=True)
            e.study(**params, reproduce=True)
            with self.assertRaises(ValueError):
                e.study(**{**params, "design": replace(TINY, worlds=8)}, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_replays_paired_inputs_and_survival_accounts(self):
        brain = e.h.create("grounded", 187014).cuda()
        output = e.evaluate(brain, "grounded", design=TINY, device="cuda")
        e.inspect(output, "grounded", TINY)
        self.assertEqual(e.paired(brain, "grounded", TINY, "cuda"), output["pairs"])

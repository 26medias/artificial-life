import copy
import unittest

import torch

from alife.experiments import evaluate_arbitration as e

a = e.a
SEED = a.SEEDS[0]
MINI = e.Design(8, 4, 174004)


class EvaluateArbitrationTests(unittest.TestCase):
    def test_schedules_and_controls(self):
        streams = set()
        for case in e.MAIN:
            for seed in a.SEEDS:
                trial, n = e.schedule(case, seed)
                cal, m = e.schedule(case, seed, calibrate=True)
                streams.update([trial, cal])
                self.assertEqual(n, 4 * m)
        self.assertEqual(len(streams), 32)
        for case in ("reversal", "drift"):
            self.assertEqual(e.schedule(case, SEED), e.schedule("sparse", SEED))
            with self.assertRaises(ValueError):
                e.schedule(case, SEED, calibrate=True)
        with self.assertRaises(ValueError):
            e.Design(8, 3)

    def test_half_weight_day_equivalence_counts_and_sensitivity(self):
        models = {mode: a.create(SEED, mode) for mode in a.MODES}
        for case in e.MAIN:
            row = e.measure(models, case, SEED, MINI, weight=0.5)
            summary = e.inspect(row, case, SEED, MINI, weight=0.5)
            for label in ("direct", "calibrated", "half"):
                self.assertEqual(row["arms"][label], row["arms"]["pool"])
                self.assertEqual(summary[label]["all"]["weight_sd"], 0)
            self.assertEqual(summary["plain"]["all"]["influence"], 0)
            self.assertGreater(summary["pool"]["all"]["influence"], 0)
            self.assertIsNone(models["pool"].fixed)
            bad = copy.deepcopy(row)
            bad["arms"]["full"]["worlds"][0][1] += 1
            with self.assertRaises(ValueError):
                e.inspect(bad, case, SEED, MINI, weight=0.5)
            with self.assertRaises(ValueError):
                e.inspect(row, case, SEED, MINI, weight=0.7)
            with self.assertRaises(ValueError):
                e.inspect(row, case, SEED, MINI)

    @torch.inference_mode()
    def test_gate_difference_allowed_at_dusk_motor_difference_rejected(self):
        brain = a.create(SEED, "pool")
        state = a.sparse(brain).start(2, seed=174002)
        other = state.clone()
        memory = other.groups[a.SINGLE].memory
        memory["g.pool"].add_(1)
        e.compare(state, other, a.SINGLE)
        memory["b.pool"].add_(1)
        with self.assertRaises(AssertionError):
            e.compare(state, other, a.SINGLE)

    def test_best_fixed_hindsight_is_per_motor_and_shared_across_settings(self):
        def metrics(x):
            y = dict.fromkeys(
                (
                    "net",
                    "gain",
                    "harm",
                    "effort",
                    "influence",
                    "weight",
                    "weight_sd",
                    "disagreement",
                ),
                x,
            )
            return {"all": y, "blocks": [y] * 4}

        fits = {}
        for i, seed in enumerate(a.SEEDS):
            rows = {
                case: {label: metrics(0.0) for label in e.arms(case)}
                for case in e.WORLDS
            }
            winner = "plain" if i % 2 else "full"
            rows["sparse"][winner] = metrics(8.0)
            rows["crowded"]["half"] = metrics(6.0)
            rows["sparse"]["pool"] = metrics(7.0)
            rows["crowded"]["pool"] = metrics(3.0)
            if i == 0:
                rows["sparse"]["pool"] = metrics(-1000.0)
            fits[seed] = e.summarize_motor(rows)
            self.assertEqual(fits[seed]["best"], winner)
        report = e.summarize(fits, repeats=50)
        self.assertEqual(report["means"]["score.pool"], [5.0])
        self.assertEqual(report["means"]["score.best"], [4.0])
        self.assertEqual(
            report["intervals"]["estimates"]["score.pool-best"]["positive"], [7]
        )
        with self.assertRaises(ValueError):
            e.check_moments(
                torch.tensor([0.1, 0.3, 0.5, 0.1, 0.5, 0.5]), torch.tensor(1.0), None
            )

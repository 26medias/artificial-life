import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from alife.experiments import first_use as f


class ControlledChoice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = f.t.SEEDS[0]
        cls.rules = {name: f.t.read(f.ROOT, cls.seed, name) for name in f.t.MODES}
        cls.bank = f.b.bank(f.b.a.SEEDS[0])
        cls.design = f.Design(
            worlds=12, pre=3, post=5, check=4, settings=f.b.Settings(duration=6)
        )
        cls.samples = {
            k: f.evaluate(cls.rules["pool"], cls.bank, k, cls.seed, cls.design)
            for k in f.CASES
        }

    def audit(self, data, case):
        return f.inspect(data, self.rules, self.bank, case, self.seed, self.design)

    def test_reproduce_decisions_in_three_settings(self):
        for case, data in self.samples.items():
            with self.subTest(case=case):
                report = self.audit(data, case)
                self.assertEqual(report["evidence"][0], 0.0)
                for key in f.RULES:
                    self.assertEqual(report[key + ".effect"][0], 0.0)
                    self.assertTrue(
                        all(
                            abs(a) <= b + 1e-10
                            for a, b in zip(
                                report[key + ".effect"],
                                report[key + ".absolute"],
                                strict=True,
                            )
                        )
                    )
                for name in f.FUTURES:
                    ref = torch.tensor(data["reference"])
                    free = torch.tensor(data[name]["free"])
                    used = (free[..., -3] != ref).long().cummax(0).values
                    self.assertEqual(
                        used.double().mean(1).tolist(), report["observed." + name]
                    )
                    for key in f.RULES:
                        series = report[key + "." + name]
                        self.assertEqual(series, sorted(series))
                        self.assertLessEqual(series[-1], 1.0)
                    self.assertEqual(
                        report["late." + name][0], report["pool." + name][0]
                    )

    def test_unseen_future_cannot_change_the_report(self):
        # Make the future literally the same in both conditions.
        for case, sample in self.samples.items():
            copy = {**sample, "change": sample["same"]}
            scores = self.audit(copy, case)
            self.assertFalse(any(scores["evidence"]))
            self.assertFalse(any(scores["reading_over_01"]))
            for name in f.RULES:
                self.assertFalse(any(scores[name + ".absolute"]))
                self.assertFalse(any(scores[name + ".different"]))

    def test_inlet_holds_initial_band_and_only_metabolism_changes(self):
        engine, start, draws, _ = f.prepare(
            self.rules["pool"], self.bank, "flow", self.seed, self.design
        )
        checkpoint, _ = f.Segment(engine, f.measure)(start, draws, self.design.pre)
        change = f.future("flow", checkpoint, True)
        self.assertTrue(
            torch.equal(start.fields["usable"], checkpoint.fields["usable"])
        )
        self.assertTrue(
            torch.equal(
                change.fields["usable"],
                (checkpoint.fields["usable"] + 1) % f.FLOW.bands,
            )
        )
        self.assertIs(change.groups, checkpoint.groups)
        for name in set(change.fields) - {"usable"}:
            self.assertIs(change.fields[name], checkpoint.fields[name])

    def test_modified_report_reference_or_action_fails(self):
        for name, col in (
            ("free", -2),
            ("locked", -3),
            ("locked", 0),
            ("free", -3),
            ("free", -1),
        ):
            data = deepcopy(self.samples["flow"])
            data["same"][name][0][0][col] += 0.01
            with self.assertRaises(ValueError):
                self.audit(data, "flow")
        bad = deepcopy(self.samples["stop"])
        bad["reference"][2] = 1
        with self.assertRaises(ValueError):
            self.audit(bad, "stop")

    def test_exact_prefix_includes_proposals_on_the_divergent_decision(self):
        ref = torch.tensor([1])
        held = torch.tensor([[[0.2, 0.8, 1.0, 0.5, 1.0]], [[0.7, 0.3, 1.0, 1.0, 1.0]]])
        free = held.clone()
        free[1, 0, 2] = 0
        free[1, 0, -1] = 0.25
        u = torch.tensor([[0.4], [0.6]])
        self.assertEqual(int(f.check_free(held, free, ref, u)[0]), 2)
        free[1, 0, :2] = torch.tensor([0.8, 0.2])
        with self.assertRaises(ValueError):
            f.check_free(held, free, ref, u)

    def test_archive_and_assignment(self):
        with tempfile.TemporaryDirectory() as folder:
            opts = {"out": Path(folder), "design": self.design, "seeds": [self.seed]}
            result = f.study(**opts)
            self.assertEqual(result, f.study(**opts, audit=True))
            self.assertEqual(result, f.study(**opts, reproduce=True))
            rows = {k: deepcopy(result[self.seed]) for k in f.t.SEEDS}
            rows[self.seed]["flow"]["pool.same"] = [1] * self.design.post
            s = f.summarize(rows, self.design, repeats=8)
            self.assertEqual(s["intervals"]["units"], 7)
            self.assertEqual(s["endpoints"], [4, 5])
            self.assertAlmostEqual(
                s["means"]["flow.pool.same"][0],
                result[self.seed]["flow"]["pool.same"][0],
            )
            path = opts["out"] / f"stop-{self.seed}.json.gz"
            data = f.load(path)
            data["settings"]["world_seed"] += 1
            f.save(path, data)
            with self.assertRaises(ValueError):
                f.study(**opts, audit=True)

    def test_invalid_inputs(self):
        for kwargs in ({"check": 0}, {"check": 4, "post": 3}, {"worlds": 1.5}):
            with self.assertRaises(ValueError):
                f.Design(**kwargs)
        with self.assertRaises(ValueError):
            f.study(seeds=[])
        with self.assertRaises(ValueError):
            f.conditions("other", self.design)

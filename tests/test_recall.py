import unittest
from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis.factorial import ordered_switches
from alife.experiments import recall as r
from examples.record_recall import recording


class Switches(unittest.TestCase):
    def test_all_orders_with_interactions_for_each_subject(self):
        values = torch.arange(16 * 3 * 4).double().sin().reshape(16, 3, 4)
        measured = ordered_switches(values, r.GROUPS)
        wanted = dict.fromkeys(r.GROUPS, 0.0)
        for order in permutations(r.GROUPS):
            current = 0
            for key in order:
                other = current | r.MASKS[key]
                wanted[key] = wanted[key] + (values[other] - values[current]) / 24
                current = other
        torch.testing.assert_close(measured, wanted)
        torch.testing.assert_close(sum(measured.values()), values[-1] - values[0])
        for groups in ((), ("x",), ("x", "x", "y", "z")):
            with self.assertRaises(ValueError):
                ordered_switches(values, groups)

    def test_two_individually_sufficient_stores_split_credit(self):
        x = torch.tensor([(i & 12) != 0 for i in range(16)]).double()[:, None, None]
        results = r.analyze(x)
        self.assertAlmostEqual(float(results["record"]), 0.5)
        self.assertAlmostEqual(float(results["synapses"]), 0.5)
        self.assertEqual(float(results["record.first"]), 1.0)
        self.assertEqual(float(results["record.last"]), 0.0)
        self.assertEqual(float(results["interaction"]), -1.0)
        self.assertEqual(float(results["regulation"]), 0.0)


class Exchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = r.Design(4, 186001, 1)
        cls.model = r.e.e.read(r.ROOT, "history", r.SEEDS[0])
        cls.probe = r.e.Encounter(r.e.Assay(pairs=4, pair_seed=186001), "cpu")
        cls.prior = cls.probe.histories(cls.model, (8,))[8]

    def test_replay_loses_escape_only_after_exchange(self):
        pair = recording()
        left, right = pair["panels"]
        for key in ("frames", "rings"):
            self.assertEqual(left[key][:14], right[key][:14])
        for t in range(14, 18):
            self.assertEqual(left["rings"][t][3:], right["rings"][t][3:])
            self.assertEqual(left["frames"][t][3], right["frames"][t][3])
        self.assertLess(left["frames"][17][1][1], 0)
        self.assertGreater(right["frames"][17][1][1], 0)
        for panel, events in ((left, [6]), (right, [6, 21])):
            self.assertEqual(
                [f[0] for f in panel["frames"] if f[2][0][-1] == -1], events
            )

    def test_all_exchanges_preserve_optical_frames(self):
        prior = self.prior
        for code in r.LEVELS:
            moved = r.switched(prior, code)
            self.assertIs(moved.memory["panoramas"], prior.memory["panoramas"])
            for sign, keys in zip(code, r.GROUPS.values(), strict=True):
                for k in keys:
                    v = prior.memory[k]
                    self.assertTrue(
                        torch.equal(moved.memory[k], v if sign == "+" else v.roll(4, 0))
                    )
        for field in ("panoramas", "unknown"):
            memory = {**prior.memory, field: torch.ones_like(prior.memory["panoramas"])}
            with self.assertRaises(ValueError):
                r.switched(replace(prior, memory=memory), "++++")

    def test_cannot_change_current_receptor_reading(self):
        prior = self.prior
        body = {**prior.body, "fatigue": prior.body["fatigue"].clone()}
        body["fatigue"][1, 0] = 0.5
        with self.assertRaises(ValueError):
            r.assay(
                self.probe, self.model, replace(prior, body=body), r.TESTS["familiar"]
            )

    def test_complements_and_explicit_exchanges_agree(self):
        trial = r.TESTS["familiar"]
        records = r.assay(self.probe, self.model, self.prior, trial)
        for i in (0, 3, 10, 14, 15):
            past = r.switched(self.prior, r.LEVELS[i])
            preview = r.Preview(4)
            result = self.probe.run_path(self.model, past, trial, capture=preview)
            torch.testing.assert_close(
                records[i], preview.metrics(result)[0], rtol=0, atol=2e-6
            )

    def test_effort_excludes_decisions_after_contact(self):
        p = r.Preview(1)
        p.effort = [torch.ones(2, 1, dtype=torch.bool) for _ in range(4)]
        v = p.metrics(
            {
                "time": torch.tensor([[3.0], [15.0]]),
                "rest": torch.zeros(2, 1),
                "radial": torch.zeros(2, 1),
            }
        )
        self.assertEqual(v[:, 0, -1].tolist(), [3, 4])

    def test_measurement_checks_source_and_all_16_combinations(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            config = {
                "out": root,
                "design": self.config,
                "seeds": r.SEEDS[:1],
                "modes": ["history"],
            }
            rows = r.study(**config)
            r.study(**config, audit=True)
            file = next(root.glob("*.gz"))
            data = r.load(file)
            trial = deepcopy(data["outcomes"])
            trial["8.familiar"][0][0][0] = 1
            with self.assertRaises(ValueError):
                r.inspect(trial, self.config)
            data["settings"]["source"] = "changed"
            r.save(file, data)
            with self.assertRaises(ValueError):
                r.study(**config, audit=True)
            all_rows = {
                (m, s): next(iter(rows.values())) for m in r.MODES for s in r.SEEDS
            }
            summary = r.summarize(all_rows, 12)
            self.assertEqual(summary["units"], 7)
            self.assertEqual(
                summary["estimates"]["difference.8.familiar.total"]["zero"], [7] * 4
            )

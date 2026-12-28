import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis.cohorts import cyclic_groups
from alife.experiments import relatives as r


class Rotation(unittest.TestCase):
    def test_every_slot_receives_every_donor_in_each_assignment(self):
        for n in (1, 3, 7, 14):
            traits = torch.arange(2 * n).view(2, n)
            mixed, uniform = cyclic_groups(traits)
            self.assertTrue(torch.equal(mixed[:, :, 0], traits))
            for group in (mixed, uniform):
                self.assertEqual(group.shape, (2, n, n))
                self.assertTrue(
                    torch.equal(
                        group.sort(1).values, traits[:, :, None].expand_as(group)
                    )
                )
            self.assertTrue(
                torch.equal(mixed.sort(2).values, traits[:, None].expand_as(mixed))
            )
            self.assertTrue(torch.equal(uniform, traits[:, :, None].expand_as(uniform)))
        with self.assertRaises(ValueError):
            cyclic_groups(torch.empty(2, 0))

    def test_multi_axis_traits_preserved(self):
        matrix = torch.arange(5 * 4 * 2 * 3).view(5, 4, 2, 3)
        mixed, uniform = cyclic_groups(matrix)
        self.assertTrue(torch.equal(mixed[:, 3, 3], matrix[:, 2]))
        self.assertTrue(torch.equal(uniform[:, 3, 3], matrix[:, 3]))


class Family(unittest.TestCase):
    def setUp(self):
        self.seed = r.d.SEEDS[0]
        self.design = r.d.t.s.Design(4, 183022, (4, 8))
        self.tests = replace(r.TESTS, seed=191001, steps=6, start=3, window=2)
        n = r.d.t.s.LIFE.capacity
        rng = torch.Generator().manual_seed(6)
        self.founders = torch.randn(4, 14, 50, generator=rng) * 0.1
        families = torch.full((4, n), -1)
        families[0] = 7
        families[1, 0] = 6
        families[2] = 5
        families[2, -1] = 12
        w = r.g.gather(self.founders, families.clamp_min(0))
        self.records = {
            "family": families.tolist(),
            "steering": w[families >= 0].tolist(),
        }

    def test_founder_draw_is_conditioned_on_whole_census(self):
        live, idx, net = r.assign(
            "standing", self.founders, self.records, 191001, design=self.design
        )
        self.assertEqual(live.tolist(), [True, True, False, False])
        self.assertTrue(idx[1].eq(0).all())
        for key in r.CASES:
            self.assertEqual(net[key].shape, (56, 14, 50))
            self.assertTrue(torch.equal(net[key][13, 9], self.founders[0, 7]))
        self.records["steering"][0][0] += 0.1
        with self.assertRaises(ValueError):
            r.assign(
                "standing", self.founders, self.records, 191001, design=self.design
            )

    def exercise(self, device):
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                r.d, "trial", return_value=(self.founders, self.records, None)
            ),
        ):
            root = Path(tmp)
            for name in ("founders", *r.ARMS):
                r.save(root / f"{name}-{self.seed}.json.gz", {"name": name})
            opts = {
                "seeds": [self.seed],
                "root": root,
                "design": self.design,
                "tests": self.tests,
                "out": root / "reports",
                "device": device,
            }
            exact = {**opts, "arms": ["standing"]}
            record = r.study(**exact)
            self.assertEqual(record, r.study(**exact, audit=True))
            self.assertEqual(record, r.study(**exact, reproduce=True))
            self.assertEqual(
                record[self.seed]["standing"]["values"]["relatives-copies.joint"], 0
            )
            for i, row in enumerate(self.records["steering"]):
                row[0] = i / 20
            variable = {**opts, "arms": ["mutable", "harmless"]}
            x = r.study(**variable)
            self.assertEqual(x, r.study(**variable, audit=True))
            report = r.summarize(
                dict.fromkeys(r.d.SEEDS, {**record[self.seed], **x[self.seed]}),
                repeats=8,
            )
            self.assertEqual(report["units"], 7)
            self.assertIn(r.PRIMARY, report["estimates"])
            path = opts["out"] / f"standing-{self.seed}.json.gz"
            bad = r.load(path)
            bad["results"]["copies"]["survival"]["alive"][0][0] = -1
            r.save(path, bad)
            with self.assertRaises(ValueError):
                r.study(**exact, audit=True)
            with self.assertRaises(ValueError):
                r.study(**variable, audit=True, reproduce=True)
            with self.assertRaises(ValueError):
                r.study(**{**opts, "tests": replace(self.tests, replicas=1)})

    def test_audit_and_reproduce(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA family transfers")
    def test_gpu_trials(self):
        self.exercise("cuda")

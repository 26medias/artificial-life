import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import evaluate_descent as g


class MatchedDescendants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = g.d.t.s.Design(4, 183022, (4, 8))
        cls.life = replace(g.d.t.s.LIFE, mature=2, birth_at=1.46)
        cls.tests = g.Tests(replicas=2, steps=5, start=2, window=2)
        cls.seed = g.d.SEEDS[0]
        cls.hunter = g.e.p.opponent(cls.seed)

    def test_per_world_networks_match_the_group_version_when_repeated(self):
        cfg = self.tests.config(self.design, self.seed)
        bank = torch.randn(cfg.worlds, 50, generator=torch.Generator().manual_seed(2))
        for lethal in (False, True):
            build = g.e.p.build if lethal else g.e.p.g.build
            args = (self.hunter[None],) if lethal else ()
            a = build(bank, *args)
            b = build(bank[:, None].expand(-1, 14, -1), *args)
            x, y = (
                a.start(cfg.worlds, seed=cfg.seed),
                b.start(cfg.worlds, seed=cfg.seed),
            )
            for _ in range(3):
                x, y = a(x).state, b(y).state
                self.assertTrue(
                    torch.equal(
                        x.groups["cohort"].body["position"],
                        y.groups["cohort"].body["position"],
                    )
                )
            with self.assertRaises(ValueError):
                build(bank[:, None].expand(-1, 13, -1), *args)

    def test_balanced_order_and_family_identity_even_with_few_survivors(self):
        founders = torch.arange(4 * 14 * 50, dtype=torch.float32).view(4, 14, 50) / 1000
        family = torch.full((4, self.life.capacity), -1)
        family[0, :] = torch.arange(self.life.capacity) % 14
        family[1, [3, 12, 16]] = torch.tensor([0, 0, 6])
        family[2, 4] = 13
        kinds = family >= 0
        network = g.gather(founders, family.clamp_min(0))
        data = {"family": family.tolist(), "steering": network[kinds].tolist()}
        alive, slots, groups = g.samples(
            "standing", founders, data, 172, design=self.design, life=self.life
        )
        self.assertTrue(
            torch.equal(alive, torch.tensor([1, 1, 1, 0], dtype=torch.bool))
        )
        self.assertEqual(slots[0].unique().numel(), 14)
        self.assertEqual(
            sorted(slots[1].unique(return_counts=True)[1].tolist()), [4, 5, 5]
        )
        self.assertTrue(slots[2].eq(4).all())
        self.assertTrue(slots[3].eq(-1).all())
        self.assertTrue(
            torch.equal(groups["descendants"][alive], groups["ancestral"][alive])
        )
        self.assertEqual(groups["random"][1].unique(dim=0).size(0), 2)
        self.assertTrue(torch.equal(groups["start"], founders))
        self.assertFalse(torch.equal(groups["random"][2, 0], founders[2, 13]))
        data["steering"][0][0] = 5.0
        with self.assertRaises(ValueError):
            g.samples(
                "mutable", founders, data, 172, design=self.design, life=self.life
            )

    def test_partial_extinction_and_fixed_starts(self):
        cfg = self.tests.config(self.design, self.seed)
        networks = torch.rand(4, 14, 50, generator=torch.Generator().manual_seed(2))

        def trial(active):
            return g.assay(networks, active, self.hunter, True, cfg, g.d.GROUND, "cpu")

        active = torch.tensor([False, True, True, False])
        full = trial(torch.ones_like(active))
        subset = trial(active)
        self.assertEqual(subset, g.select_rows(full, [2, 3, 4, 5]))
        rows = dict.fromkeys(g.CASES, subset)
        report = g.inspect(rows, active, "standing", cfg)
        self.assertEqual(report["occupied"], 2)
        self.assertEqual(
            report["all"]["descendants.ticks"],
            report["living"]["descendants.ticks"] / 2,
        )
        self.assertEqual(report["living"]["vs_ancestral.ticks"], 0)
        rows["ancestral"] = deepcopy(subset)
        rows["ancestral"]["survival"]["alive"][0][0] = 0
        with self.assertRaises(ValueError):
            g.inspect(rows, active, "standing", cfg)

    def test_empty_arms_retain_all_starts_and_omit_conditional_estimates(self):
        cfg = self.tests.config(self.design, self.seed)
        rows = dict.fromkeys(g.CASES)
        active = torch.zeros(4, dtype=torch.bool)
        empty = g.inspect(rows, active, "mutable", cfg)
        self.assertIsNone(empty["living"])
        self.assertEqual(empty["all"]["vs_random.joint"], 0)
        fits = {k: dict.fromkeys(g.d.ARMS, empty) for k in g.d.SEEDS}
        result = g.summarize(fits, repeats=32)
        estimates = result["intervals"]["estimates"]
        self.assertEqual(estimates["all.mutable.vs_random.joint"]["mean"], [0.0])
        self.assertNotIn("living.mutable.vs_random.joint", estimates)
        rows["switch"] = {}
        with self.assertRaises(ValueError):
            g.inspect(rows, active, "mutable", cfg)

    def exercise(self, device):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            opts = {
                "design": self.design,
                "seeds": [self.seed],
                "life": self.life,
                "block": 4,
                "arms": ["standing", "mutable"],
                "device": device,
            }
            g.d.study(out / "descent", **opts)
            args = {**opts, "root": out / "descent", "tests": self.tests}
            report = g.study(out / "garden", **args)
            self.assertEqual(report, g.study(out / "garden", audit=True, **args))
            self.assertEqual(report, g.study(out / "garden", reproduce=True, **args))
            with self.assertRaises(ValueError):
                g.study(
                    out / "garden",
                    audit=True,
                    **{**args, "tests": replace(self.tests, order=1)},
                )

    def test_complete_small_trials(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA descendant tests")
    def test_graph_free_gpu_replay(self):
        self.exercise("cuda")

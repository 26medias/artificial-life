import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import mobile_trials as t

EVO = replace(t.p.DEFAULT, worlds=2, population=8, generations=1, interval=1)
DESIGN = t.Design(batch=8, half=3, window=2, check=2, duration=2)


class MobileInheritance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motors = torch.stack([t.b.bank(s) for s in t.b.a.SEEDS])
        cls.genes = EVO.parts()[1].founders(
            Layout(16, 1, torch.device("cpu")), RandomStream(182001, "cpu")
        )
        cls.data = {}
        for key in t.ARMS:
            weights = cls.genes if t.source_name(key) else None
            cls.data[key] = t.evaluate(key, 182001, cls.motors, weights, DESIGN, EVO)

    def test_bank_assignment_and_gene_identity_in_every_batch(self):
        branches = t.Branches("rise", self.motors, self.genes, DESIGN, EVO)
        for i in range(2):
            state = branches.start(i, 231)
            pop = state.groups[t.b.GROUP]
            self.assertTrue(torch.equal(pop.genes["steering"][:, 0], self.motors))
            for name, values in self.genes.items():
                self.assertTrue(
                    torch.equal(
                        pop.genes["selector." + name], values[i * 8 : (i + 1) * 8]
                    )
                )
            for x in pop.memory.values():
                self.assertFalse(x.any())
            images = branches.engines["rough"](state).records[t.b.GROUP].observations
            self.assertEqual(
                set(images),
                {
                    "samples",
                    "material",
                    "intake",
                    "motion",
                    "present",
                    "touch",
                    "proximity",
                },
            )

    def test_two_copies_have_same_early_history(self):
        for arm, data in self.data.items():
            t.inspect(data, arm, DESIGN, EVO)
            for initial, changed in (("smooth", "start"), ("rough", "stop")):
                self.assertEqual(data[initial]["curve"][:3], data[changed]["curve"][:3])
                self.assertEqual(
                    data[initial]["curve"][3][0][:2], data[changed]["curve"][3][0][:2]
                )
        for key in ("rough", "smooth"):
            self.assertTrue(
                all(
                    x[0] == x[1] == float(key == "rough")
                    for x in self.data[key]["start"]["curve"][-1]
                )
            )
        self.assertEqual(self.data["rise"], self.data["fixed"])
        self.assertNotEqual(self.data["rise"], self.data["rise_half"])

    def test_constant_reports_allow_private_updates_without_response_to_meals(self):
        data = self.data["constant"]
        for x, y in zip(data["smooth"]["curve"], data["rough"]["curve"], strict=True):
            self.assertEqual([z[:2] for z in x], [z[:2] for z in y])
        self.assertNotEqual(
            data["smooth"]["curve"][0][0][0], data["smooth"]["curve"][-1][0][0]
        )

    def test_repeated_controls_and_intervals_pair_whole_populations(self):
        combined = t.combine(self.data, DESIGN, EVO)
        summary = t.summarize(dict.fromkeys(t.SEEDS, combined), repeats=18)
        self.assertEqual(summary["intervals"]["units"], 8)
        est = summary["intervals"]["estimates"]
        self.assertEqual(est["rise-fixed.start.future"]["zero"], [8])
        self.assertEqual(est["scaled_half.start.future"]["zero"], [8])
        for field in t.STAGES:
            by_motor = summary["by_motor"]
            for i, x in enumerate(by_motor[f"best.{field}.future"]):
                self.assertEqual(
                    x,
                    max(
                        by_motor[f"{k}.{field}.future"][i] for k in ("rough", "smooth")
                    ),
                )
        copy = deepcopy(self.data["rise"])
        copy["start"]["banks"][0][1][1] += 0.03
        with self.assertRaises(ValueError):
            t.inspect(copy, "rise", DESIGN, EVO)
        with self.assertRaises(ValueError):
            replace(DESIGN, batch=9)

    def test_archive_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t.p.study(root, seeds=t.SEEDS[:1], design=EVO)
            options = {
                "root": root,
                "out": root / "mobile",
                "design": replace(DESIGN, half=2),
                "evo": EVO,
                "seeds": t.SEEDS[:1],
                "arms": ("rise", "constant", "smooth"),
            }
            t.study(**options)
            t.study(**options, audit=True)
            t.study(**options, reproduce=True)
            with self.assertRaises(ValueError):
                t.study(**{**options, "design": DESIGN}, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_capture_preserves_every_batch_and_inherited_controller(self):
        for key in ("rise", "constant", "chance"):
            params = (
                key,
                182001,
                self.motors.cuda(),
                self.genes if key != "chance" else None,
                DESIGN,
                EVO,
            )
            self.assertEqual(t.evaluate(*params), t.evaluate(*params, capture=2))

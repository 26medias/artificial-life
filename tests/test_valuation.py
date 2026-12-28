import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.core import Genome, Trait
from alife.experiments import valuation as v
from alife.neural.motor_history import InheritedMeasure, Practice

b = v.b
SMALL = replace(
    b.LIFE, founders=4, slots=7, mature=1, youngest=12, oldest=20, threshold=8
)
DESIGN = b.Design(6, 196000, (8, 16, 24))


def fixed(*values):
    return Genome(**{k: Trait(float(x)) for k, x in zip(v.TRAITS, values, strict=True)})


class Valuation(unittest.TestCase):
    def setUp(self):
        self.model = b.h.create("immediate", 196000)

    def test_reading_is_individual_and_export_is_a_one_time_offset(self):
        read = InheritedMeasure(("a", "b"), "c")
        genes = {
            "a": torch.tensor([[1.0, -1.0]]),
            "b": torch.tensor([[1.0, 0.0]]),
            "c": torch.tensor([[0.5, -1.0]]),
        }
        x = torch.tensor([[[4.0, 5.0], [2.0, 7.0]]])
        y = torch.tensor([[[1.0, 3.0], [0.0, 3.0]]])
        value, extra = read(x, y, genes)
        self.assertEqual(value.tolist(), [[9, -2]])
        self.assertEqual(extra.tolist(), [[2, -3]])
        self.assertIsNone(InheritedMeasure(("a", "b"))(x, y, genes)[1])
        with self.assertRaises(ValueError):
            read(x, None, genes)
        with self.assertRaises(ValueError):
            read(x[..., :1], y, genes)

    @torch.inference_mode()
    def test_prescribed_coefficients_exactly_recover_both_learners(self):
        # Two copies of each newborn receive the same observations, then
        # repeat the comparison across births and actual resource transfers.
        for compensate in (False, True):
            genome = fixed(1, 1, compensate, 0)
            a = v.engine(
                self.model, "anchor", "full", life=SMALL, genome=genome, debug=True
            )
            ordinary = Practice(
                self.model, (12.0, 12.0), outflow_key="outflow" if compensate else None
            )
            z = b.build(
                ordinary,
                genome,
                SMALL,
                regrowth=0.30,
                sense_outflow=compensate,
                debug=True,
            )
            states = [sim.start(8, seed=196000) for sim in (a, z)]
            payments = 0
            for _ in range(24):
                left, right = [
                    sim(state) for sim, state in zip((a, z), states, strict=True)
                ]
                states = [left.state, right.state]
                left_record, right_record = (
                    step.records[b.GROUP] for step in (left, right)
                )
                payments += int(left_record.reproduced.sum())
                for key in ("probability", "motor_bias", "sensitivity"):
                    self.assertTrue(
                        torch.equal(left_record.signals[key], right_record.signals[key])
                    )
                for key, item in left.state.groups[b.GROUP].memory.items():
                    self.assertTrue(
                        torch.equal(item, right.state.groups[b.GROUP].memory[key])
                    )
            self.assertGreater(payments, 0)

    @torch.inference_mode()
    def test_hidden_export_and_neutral_marker_have_no_motor_route(self):
        def sample(expression, export, marker):
            sim = v.engine(
                self.model,
                "anchor",
                expression,
                life=SMALL,
                genome=fixed(1.0, 1.0, export, marker),
            )
            return v.p.run(sim, 196000, DESIGN, block=8, survey=v.SURVEY)["history"]

        ref = sample("reserves", -1, 1)
        alt = sample("reserves", 1, -1)
        all_zero = sample("full", 0, 0)
        adjusted = sample("full", 1, 0)
        for k in (*v.p.COUNTS, *v.p.CONTINUOUS, "size", "receipts"):
            self.assertEqual(ref[k], alt[k])
            self.assertEqual(ref[k], all_zero[k])
        self.assertNotEqual(ref["intake"], adjusted["intake"])

    def sample(self, expression="full", *, life=SMALL, device="cpu", capture=0):
        sim = v.engine(self.model, "anchor", expression, life=life).to(device)
        return v.p.run(sim, 196000, DESIGN, block=8, capture=capture, survey=v.SURVEY)

    def test_silent_alleles_still_mutate_and_each_locus_is_accounted_for(self):
        for expression in v.EXPRESSION:
            row = self.sample(expression)
            report = v.inspect(row, expression, DESIGN, SMALL)
            self.assertGreater(float(report["births"][-1]), 0)
            active = report["fraction_adapted"].gt(0).any()
            self.assertEqual(bool(active), expression != "silent")
            for k in v.TRAITS:
                self.assertTrue(report["last_" + k].abs().gt(0).any())
                corrupt = deepcopy(row)
                corrupt["history"][k + "_birth"][-1][0] += 0.01
                with self.assertRaises(ValueError):
                    v.inspect(corrupt, expression, DESIGN, SMALL)
            if expression == "full":
                torch.testing.assert_close(
                    report["net_export"],
                    report["last_export"]
                    - (report["last_fuel"] + report["last_integrity"]) * 0.5,
                )
            if row["endpoint"]:
                row["endpoint"][0].pop()
                with self.assertRaises(ValueError):
                    v.inspect(row, expression, DESIGN, SMALL)

    def test_all_empty_worlds_are_retained(self):
        life = replace(SMALL, youngest=2, oldest=2, threshold=12)
        row = self.sample(life=life)
        self.assertFalse(row["endpoint"])
        self.assertFalse(v.inspect(row, "full", DESIGN, life)["occupied"].any())

    def test_archive_and_contrasts(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(b.h, "read", return_value=self.model),
        ):
            root = Path(folder)
            seed = v.SEEDS[-1]
            for mode in b.MODES:
                v.save(root / f"{mode}-{seed}.json.gz", {"mode": mode})
            opts = {
                "root": root,
                "out": root / "population",
                "life": SMALL,
                "block": 8,
                "design": replace(DESIGN, ticks=(8,)),
            }
            fit = v.study(seeds=[seed], **opts)[seed]
            self.assertIn(v.PRIMARY, fit)
            replay = v.study(seeds=[seed], audit=True, **opts)[seed]
            self.assertTrue(torch.equal(fit[v.PRIMARY], replay[v.PRIMARY]))
            v.study(seeds=[seed], arms=v.ARMS[:1], reproduce=True, **opts)
            v.save(root / f"immediate-{seed}.json.gz", {"changed": True})
            with self.assertRaises(ValueError):
                v.study(seeds=[seed], audit=True, **opts)
        with self.assertRaises(ValueError):
            v.p.Survey(("marker", "marker"))
        with self.assertRaises(ValueError):
            v.study(seeds=[seed, seed])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA valuation")
    def test_cuda_graph_matches_eager_with_mutations_and_exports(self):
        direct = self.sample(device="cuda")
        graph = self.sample(device="cuda", capture=4)
        self.assertEqual(direct, graph)
        v.inspect(graph, "full", DESIGN, SMALL)

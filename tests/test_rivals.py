import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import lineages
from alife.core import Layout, RandomStream
from alife.experiments import rivals as x
from alife.experiments.archive import load, save

LIFE = replace(
    x.b.LIFE, founders=4, slots=7, mature=1, youngest=12, oldest=20, threshold=8
)
SEED = 201001
TICKS = (8, 16, 24)


class Lineages(unittest.TestCase):
    def setUp(self):
        self.model = x.b.h.create("immediate", SEED)
        self.donors = torch.tensor([[0.8, -0.2, 0.5, -0.01], [1.0, -0.75, -0.7, 0.1]])

    def sim(self, case="same", reverse=False, device="cpu", life=LIFE):
        return x.engine(
            self.model,
            "anchor",
            case,
            self.donors,
            reverse,
            life=life,
        ).to(device)

    def test_generic_tensor_traits_and_assignment(self):
        cohort = {"array": torch.arange(12.0).reshape(2, 2, 3)}
        rival = {"array": -cohort["array"]}
        layout = Layout(2, 7, torch.device("cpu"))
        for reverse in (False, True):
            genome = lineages.compete(
                cohort, rival, founders=4, slots=7, reverse=reverse
            )
            genes = genome.founders(layout, None)
            for i in range(4):
                original = (i < 2) ^ reverse
                self.assertTrue(genes[lineages.LABEL][:, i].eq(int(original)).all())
                expected = cohort if original else rival
                self.assertTrue(torch.equal(genes["array"][:, i], expected["array"]))
            inherited = genome.inherit(genes, RandomStream(1, "cpu"))
            self.assertTrue(torch.equal(inherited["array"], genes["array"]))
        with self.assertRaises(ValueError):
            lineages.compete(cohort, rival, founders=3, slots=7)
        with self.assertRaises(ValueError):
            lineages.compete(cohort, {"array": torch.zeros(1)}, founders=4, slots=7)

    def test_payment_preserving_change_and_other_variants(self):
        original = dict(zip(x.v.TRAITS, self.donors.unbind(-1), strict=True))
        matched = x.alter(original, "matched")

        def offset(d):
            return d["export"] - (d["fuel"] + d["integrity"]) * 0.5

        torch.testing.assert_close(offset(original), offset(matched))
        self.assertFalse(matched["integrity"].any())
        self.assertTrue(torch.equal(original["fuel"], matched["fuel"]))
        for variant in x.VARIANTS:
            changed = x.alter(original, variant)
            self.assertTrue(torch.equal(changed["marker"], original["marker"]))
            if variant.startswith("no_") and variant != "no_update":
                self.assertFalse(changed[variant[3:]].any())
        self.assertTrue(original["integrity"].ne(0).all())

    @torch.inference_mode()
    def test_observer_catches_substitution_in_a_newborn(self):
        sim = self.sim()
        state = sim.start(2, seed=SEED)
        for _ in range(20):
            step = sim(state)
            prior = state.groups[x.b.GROUP]
            after = step.state.groups[x.b.GROUP]
            record = step.records[x.b.GROUP]
            self.assertFalse(lineages.invalid_inheritance(prior, after, record).any())
            if record.newborn.any():
                after.genes["marker"][record.newborn] += 0.1
                self.assertTrue(
                    torch.equal(
                        record.newborn.any(1),
                        lineages.invalid_inheritance(prior, after, record),
                    )
                )
                return
            state = step.state
        self.fail("Expected a paid birth")

    def test_assignments_reverse_exactly(self):
        data = [
            x.follow(self.sim(reverse=reverse), 2, SEED, ticks=TICKS, block=8).tolist()
            for reverse in (False, True)
        ]
        report = x.inspect(data, "same", 2, ticks=TICKS, life=LIFE)
        for key in ("advantage", "delta_births", "delta_damage", "delta_intake"):
            self.assertFalse(report[key].any())
        self.assertTrue(
            torch.equal(
                sum(
                    report[k]
                    for k in ("only_original", "only_variant", "both", "neither")
                ),
                torch.ones(len(TICKS)),
            )
        )
        altered = deepcopy(data)
        altered[0][-1][0][0][0] += 1
        for case in ("same", "matched"):
            with self.assertRaises(ValueError):
                x.inspect(altered, case, 2, ticks=TICKS, life=LIFE)

    def test_no_organisms_in_a_source_and_no_imputed_contrast(self):
        row = {"history": {"size": [[0, 0]]}, "endpoint": []}
        indices, donors = x.sample_survivors(row, SEED, LIFE)
        self.assertEqual(len(indices), 0)
        self.assertEqual(donors.shape, (0, 4))
        self.assertIsNone(x.inspect([], "same", 0)["advantage"])
        fits = {seed: {x.PRIMARY: [1.0]} for seed in x.SEEDS}
        fits[x.SEEDS[2]][x.PRIMARY] = None
        report = x.summary(fits, repeats=16)
        self.assertNotIn(x.PRIMARY, report["estimates"])
        self.assertIn(x.PRIMARY, report["sensitivity"]["later"]["estimates"])

    def test_small_roundtrip_rejects_a_changed_source(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            origin = ({"donors": self.donors.tolist()}, self.donors)
            kwargs = {
                "seed": x.SEEDS[0],
                "arm": "immediate.anchor.no_export",
                "out": out,
                "ticks": TICKS,
                "block": 8,
                "origin": origin,
                "brain": self.model,
            }
            initial = x.trial(**kwargs)
            for op in ("audit", "reproduce"):
                torch.testing.assert_close(
                    initial, x.trial(**kwargs, **{op: True}), atol=0, rtol=0
                )
            path = next(out.glob("*.json.gz"))
            data = load(path)
            data["settings"]["origin"]["donors"][0][0] += 1
            save(path, data)
            with self.assertRaises(ValueError):
                x.trial(**kwargs, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA lineage check")
    def test_captured_labels_and_earnings_match_eager_execution(self):
        for case in ("same", "matched"):
            sim = self.sim(case, device="cuda")
            reference = x.follow(sim, 2, SEED, ticks=TICKS, block=8)
            captured = x.follow(sim, 2, SEED, ticks=TICKS, block=8, capture=4)
            self.assertTrue(torch.equal(reference, captured))

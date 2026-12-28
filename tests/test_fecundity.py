import base64
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis.parenthood import debit_effect
from alife.experiments import fecundity as f

LIFE = replace(
    f.LIFE, founders=4, slots=4, mature=3, youngest=12, oldest=24, threshold=8
)
DESIGN = f.b.Design(24, 195001, (24,))


class Export(unittest.TestCase):
    def setUp(self):
        self.model = f.b.h.create("immediate", DESIGN.first)

    def run_case(self, case, life=LIFE, *, device="cpu", capture=0):
        sim = f.engine(self.model, life, 0.30, case, debug=device == "cpu").to(device)
        return f.run(sim, DESIGN.first, DESIGN, block=8, capture=capture)

    def test_paid_receipt_alters_only_the_private_update(self):
        ordinary = f.engine(self.model, LIFE, 0.30, "learn", debug=True)
        corrected = f.engine(self.model, LIFE, 0.30, "adjust", debug=True)
        state = ordinary.start(8, seed=DESIGN.first)
        pop = state.groups[f.b.GROUP]
        pop.body["paid"][:, 0] = True
        pop.body["energy"][:, 0] = 5
        pop.body["integrity"][:, 0] = 5
        pop.memory["commands"][:, 0, 0] = 1
        pop.memory["score"][:, 0, 0] = 0.5
        pop.memory["measurement"][:, 0] = 18
        a, z = ordinary(state), corrected(state)
        before, after = (s.records[f.b.GROUP] for s in (a, z))
        self.assertNotIn("outflow", before.observations)
        for k, x in before.observations.items():
            self.assertTrue(torch.equal(x, after.observations[k]))
        self.assertTrue(torch.equal(before.signals["levels"], after.signals["levels"]))
        self.assertTrue(before.signals["motor_bias"][:, 0, 1].eq(-3.2).all())
        self.assertTrue(after.signals["motor_bias"][:, 0, 1].eq(0.8).all())
        # The actual measurement at this step must remain the next reference.
        for case in (a, z):
            memory = case.state.groups[f.b.GROUP].memory
            self.assertTrue(memory["measurement"][:, 0].eq(10).all())
        self.assertTrue(
            z.state.groups[f.b.GROUP].memory["baseline"][:, 0].eq(0.2).all()
        )
        observer = debit_effect(
            ordinary.groups[f.b.GROUP].controller,
            pop,
            before,
            LIFE.transfer,
            ordinary.habitat.meal.stores,
        )
        delta = before.signals["probability"][:, 0] - after.signals["probability"][:, 0]
        torch.testing.assert_close(
            observer[:, 3].float(), delta[:, 1], atol=2e-7, rtol=0
        )
        with self.assertRaises(ValueError):
            ordinary.groups[f.b.GROUP].controller.motor.adapt(
                pop.memory, pop.memory["measurement"], 5, outflow=torch.zeros(1)
            )

    def test_no_replacement_and_first_transfer_prefix(self):
        for count in (1, LIFE.slots):
            life = replace(LIFE, founders=count)
            cases = {k: self.run_case(k, life) for k in f.CASES}
            report = f.compare(cases, life, DESIGN)
            self.assertGreater(report["learn.first"], 0)
            self.assertEqual(report["learn.first"], report["adjust.first"])
            self.assertEqual(report["keep_learn.payments"], 0)
            self.assertAlmostEqual(
                float(report["learn.payments"]),
                float(report["learn.again"] + report["learn.first"]),
            )
            self.assertEqual(report["keep_fixed.adapted"], 0)
            if count == 1:
                self.assertEqual(report["learn.first"], report["keep_learn.first"])
                self.assertEqual(report["learn.neighbor_food"], 0)
            else:
                self.assertGreater(report["learn.neighbor_food"], 0)
            bad = deepcopy(cases)
            seq = bytearray(base64.b64decode(bad["adjust"]["events"]))
            seq[0] = 1 if seq[0] != 1 else 2
            bad["adjust"]["events"] = base64.b64encode(seq).decode("ascii")
            with self.assertRaises(ValueError):
                f.compare(bad, life, DESIGN)

    def test_reject_missing_contacts_and_impossible_payments(self):
        row = self.run_case("fixed")
        for name in (*f.COLUMNS, "lifespan", "events"):
            changed = deepcopy(row)
            if name == "events":
                changed[name] = base64.b64encode(b"x").decode("ascii")
            else:
                changed[name][0] = 10000.0
            with self.subTest(name=name), self.assertRaises(ValueError):
                f.inspect(changed, "fixed", LIFE, DESIGN)
        with self.assertRaises(ValueError):
            f.inspect(row, "keep_fixed", LIFE, DESIGN)

    def test_same_focal_start_and_replay(self):
        seed = f.p.SEEDS[-1]
        with (
            TemporaryDirectory() as d,
            patch.object(f.b.h, "read", return_value=self.model),
        ):
            folder = Path(d)
            source = folder / f"immediate-{seed}.json.gz"
            f.save(source, {"model": 1})
            args = {
                "out": folder / "out",
                "extra": folder,
                "life": LIFE,
                "design": DESIGN,
                "block": 8,
                "seeds": [seed],
                "arms": ["immediate.usual.shared", "immediate.scarce.alone"],
            }
            f.study(**args)
            f.study(**args, audit=True)
            f.study(**args, reproduce=True)
            f.save(source, {"model": 2})
            with self.assertRaises(ValueError):
                f.study(**args, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA controlled payments")
    def test_capture_preserves_accounting(self):
        a = self.run_case("adjust", device="cuda")
        b = self.run_case("adjust", device="cuda", capture=4)
        self.assertEqual(a, b)
        f.inspect(a, "adjust", LIFE, DESIGN)

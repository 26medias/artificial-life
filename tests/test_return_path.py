import tempfile
import unittest
from pathlib import Path

import torch

from alife.experiments import channels, return_path
from alife.experiments.evaluate_return import audit, measure, probe, study
from alife.experiments.origin import Design, evolve, read
from alife.habitats.signaling import GROUP, build
from alife.learning.signaling import ClearingCourse, Schedule


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.design = Design(worlds=2, population=10, generations=10)
        self.cfg, self.brain, self.genome = self.design.setup("siblings")

    def test_direct_one_way_grid(self):
        sim = build(
            self.cfg,
            self.brain,
            genome=self.genome,
            return_path=False,
            sense_own=False,
            debug=True,
        )
        state = sim.start(48, seed=8828)
        genes = state.groups[GROUP].genes
        plan = Schedule(**{k: state.fields[k] for k in ("first", "offers", "effect")})
        reference = ClearingCourse(self.cfg, "cpu").run(
            self.brain,
            plan,
            None,
            inherited=genes,
            receive_external=plan.first.eq(0),
            sense_own=False,
            diagnostics=True,
        )
        for t in range(self.cfg.steps):
            step = sim(state)
            r = step.records[GROUP]
            self.assertFalse(r.observations["scent"][plan.first.ne(0)].any())
            torch.testing.assert_close(
                r.observations, {k: v[t] for k, v in reference.measurements.items()}
            )
            torch.testing.assert_close(
                r.actions, {k: v[t] for k, v in reference.decisions.items()}
            )
            state = step.state

    def test_exchanging_one_deposit_cannot_arrive_early(self):
        sim = build(self.cfg, self.brain, genome=self.genome)
        s = sim.start(64, seed=3347)
        genes = s.groups[GROUP].genes
        plan = Schedule(**{k: s.fields[k] for k in ("first", "offers", "effect")})
        course = ClearingCourse(self.cfg, "cpu")

        def run(**opts):
            return course.run(
                self.brain,
                plan,
                None,
                inherited=genes,
                diagnostics=True,
                sense_own=False,
                **opts,
            )

        baseline = run()
        deposits = baseline.events["release"].clone()
        deposits[2, :, 0] = 1 - deposits[2, :, 0]
        mask = torch.zeros_like(deposits[..., 0], dtype=torch.bool)
        mask[2, :, 0] = True
        altered = run(donors=deposits, donor_mask=mask)
        a, b = (r.measurements["scent"] for r in (baseline, altered))
        torch.testing.assert_close(a[:3], b[:3])
        torch.testing.assert_close(a[:4, :, 0], b[:4, :, 0])
        self.assertFalse(torch.equal(a[3, :, 1], b[3, :, 1]))
        with self.assertRaises(ValueError):
            run(donor_mask=mask)
        with self.assertRaises(ValueError):
            run(receive_external=mask)

    def test_compare_original_partner_only_condition(self):
        a, b = evolve(self.design, "mixed", 433, sense_own=False, transmission=True)
        self.assertTrue(b["return_path"])
        channels.check(b, "mixed", "other", 433)
        return_path.validate(b, "mixed", "return", 433)
        records = probe(self.brain, self.cfg, a)
        metrics = measure(records, self.cfg, self.design)
        self.assertTrue((torch.tensor(metrics["outward_advantage"]) <= 0).all())
        records["choices"][0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            measure(records, self.cfg, self.design)

    def test_evaluation_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            return_path.run(self.design, root, seeds=[242])
            _, r = read(root / "mixed-outward-242.json.gz")
            self.assertFalse(r["return_path"])
            study(root, root / "tested", "fresh", seeds=[242])
            self.assertEqual(audit(root / "tested"), 8)

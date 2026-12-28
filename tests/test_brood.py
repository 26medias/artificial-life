import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.experiments import brood as b
from alife.experiments import provision
from alife.habitats.brood import Brood, build
from alife.habitats.roaming import stores
from tests.test_roaming import Open

SMALL = Brood(founders=2, slots=3, mature=1, youngest=5, oldest=8)


class Births(unittest.TestCase):
    def test_only_successful_parent_pays_both_endowments(self):
        sim = build(Open(1), b.genes(0), SMALL, debug=True)
        state = sim.start(16, seed=193000)
        pop = state.groups[b.GROUP]
        state.fields["yield"].fill_(1)
        pop.body["energy"][pop.alive] = 12
        pop.body["integrity"][pop.alive] = 12
        step = sim(state)
        after = step.state.groups[b.GROUP]
        record = step.records[b.GROUP]
        self.assertTrue(record.events["eligible"].sum(1).eq(2).all())
        self.assertTrue(record.reproduced.sum(1).eq(1).all())
        self.assertTrue(torch.equal(record.reproduced, after.body["paid"]))
        self.assertTrue(stores(after.body)[record.reproduced].eq(7).all())
        self.assertTrue(stores(after.body)[record.newborn].eq(5).all())
        self.assertTrue(stores(after.body)[pop.alive & ~record.reproduced].eq(12).all())
        self.assertTrue(
            torch.equal(stores(after.body).sum(1), record.events["after"].sum(1))
        )
        self.assertTrue(after.generation[record.newborn].eq(1).all())
        self.assertTrue(after.body["lifespan"].ge(5).all())
        self.assertTrue(after.body["lifespan"].le(8).all())
        self.assertFalse(after.body["feedback"][record.newborn].any())
        self.assertEqual(set(record.observations), {"sites", "internal", "feedback"})
        self.assertFalse(sim(step.state).state.groups[b.GROUP].body["paid"].any())

    @torch.inference_mode()
    def test_newborn_in_a_recently_vacated_slot_has_no_private_state(self):
        life = replace(SMALL, slots=2, threshold=6)
        sim = b.engine(
            b.h.create("immediate", 193000), "flow", life, mutation=0.15, debug=True
        )
        state = sim.start(32, seed=193000)
        pop = state.groups[b.GROUP]
        pop.body["energy"].fill_(12)
        pop.body["integrity"].fill_(12)
        pop.body["lifespan"][:, 1] = 1
        pop.memory["commands"].fill_(1)
        pop.memory["sensitivity"].fill_(1.0)
        pop.memory["pool"].fill_(0.5)
        pop.memory["occupied"].fill_(True)
        pop.genes["plasticity"][:, 0] = 0.9
        step = sim(state)
        after = step.state.groups[b.GROUP]
        rec = step.records[b.GROUP]
        self.assertTrue(rec.died[:, 1].all())
        self.assertTrue(rec.newborn[:, 1].all())
        self.assertTrue(rec.reproduced[:, 0].all())
        self.assertTrue(after.parent[:, 1].eq(0).all())
        self.assertTrue(after.age[:, 1].eq(0).all())
        self.assertTrue(after.memory["commands"][:, 1].eq(-1).all())
        for k in (
            "pool",
            "history",
            "sensitivity",
            "baseline",
            "previous",
            "score",
            "occupied",
        ):
            self.assertFalse(after.memory[k][:, 1].any(), k)
        self.assertTrue((after.genes["plasticity"][:, 1] > 0.2).all())
        self.assertFalse(after.genes["plasticity"][:, 1].eq(0.9).all())
        self.assertFalse(b.counts(state, step)[2].any())

    def test_metabolic_death_takes_precedence_over_old_age(self):
        sim = build(Open(0), b.genes(0.0), SMALL, debug=True)
        state = sim.start(6, seed=193000)
        body = state.groups[b.GROUP].body
        body["energy"][:, 0] = 2
        body["lifespan"][:, :2] = 1
        step = sim(state)
        rec = step.records[b.GROUP]
        self.assertTrue(rec.events["expired"][:, 1].all())
        self.assertFalse(rec.events["expired"][:, 0].any())
        self.assertFalse(step.state.groups[b.GROUP].alive.any())
        self.assertFalse(sim(step.state).state.groups[b.GROUP].alive.any())
        self.assertFalse(b.counts(state, step)[2].any())

    @torch.inference_mode()
    def test_the_unexpressed_marker_cannot_redirect_actions(self):
        sim = b.engine(b.h.create("latent", 193000), "anchor", SMALL, debug=True)
        start = sim.start(12, seed=193000)
        copy = start.clone()
        copy.groups[b.GROUP].genes["marker"][:, :2] = 0.8
        for _ in range(6):
            left, right = sim(start), sim(copy)
            for k in ("intake",):
                self.assertTrue(
                    torch.equal(
                        left.records[b.GROUP].actions[k],
                        right.records[b.GROUP].actions[k],
                    )
                )
            start, copy = left.state, right.state
            self.assertTrue(torch.equal(start.fields["stock"], copy.fields["stock"]))

    def test_invalid_life_histories(self):
        for opts in (
            {"threshold": 5},
            {"mature": 100},
            {"dispersal": -1},
            {"slots": 11},
        ):
            with self.assertRaises(ValueError):
                Brood(**opts)
        with self.assertRaises(ValueError):
            build(Open(0), b.genes(0), Brood(initial=13))


class Calibration(unittest.TestCase):
    def test_all_rates_checked_and_only_the_lowest_viable_rate_transfers(self):
        sampled = []

        def answer(mode, body, rate, **kwargs):
            sampled.append((mode, body, rate))
            return {
                "occupied": 31 if rate <= 0.30 else 33,
                "median": 22 if rate == 0.35 else 25,
            }

        with (
            TemporaryDirectory() as folder,
            patch.object(provision, "case", side_effect=answer),
        ):
            cfg = provision.study(out=Path(folder))
            self.assertEqual(cfg["chosen"], 0.375)
            self.assertEqual([x[2] for x in sampled[:7]], list(provision.RATES))
            self.assertEqual(len(sampled), 12)
            self.assertEqual({x[2] for x in sampled[7:]}, {0.375})
            self.assertEqual(cfg, provision.study(out=Path(folder), audit=True))

    def test_median_includes_empty_worlds_and_rule_can_fail(self):
        design = b.Design(worlds=2, ticks=(32,))
        rows = {
            b.name(fit, mode, body, threshold): {
                "size": [[2, 0]],
                "births": [[8, 0]],
                "deaths": [[8, 2]],
            }
            for fit in b.FIT
            for mode in b.MODES
            for body in b.BODIES
            for threshold in b.THRESHOLDS
        }
        self.assertEqual(b.choose(rows, SMALL, design)["chosen"], 10)
        for t in b.THRESHOLDS:
            x = rows[b.name(b.FIT[0], "immediate", "flow", t)]
            x["size"] = [[0, 0]]
            x["deaths"] = [[10, 2]]
            self.assertEqual(
                b.choose(rows, SMALL, design)["chosen"], {10: 8, 8: 6, 6: None}[t]
            )
        x["size"] = [[1, 0]]
        with self.assertRaises(ValueError):
            b.choose(rows, SMALL, design)

    def test_audits_and_holds_source_constant(self):
        design = b.Design(worlds=3, ticks=(4, 8))
        model = b.h.create("immediate", 193000)
        with TemporaryDirectory() as tmp, patch.object(b.h, "read", return_value=model):
            root = Path(tmp)
            for fit in b.FIT:
                for mode in b.MODES:
                    b.save(root / f"{mode}-{fit}.json.gz", {"trial": mode})
            opts = {
                "root": root,
                "out": root / "results",
                "design": design,
                "block": 4,
                "life": SMALL,
            }
            data = b.study(**opts)
            self.assertEqual(data, b.study(**opts, audit=True))
            self.assertEqual(data, b.study(**opts, reproduce=True))
            b.save(root / f"immediate-{b.FIT[0]}.json.gz", {"trial": "other"})
            with self.assertRaises(ValueError):
                b.study(**opts, resume=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA two-reserve life cycle")
    def test_captured_trajectory_matches_eager_trial(self):
        model = b.h.create("latent", 193000)
        sim = b.engine(model, "stride", SMALL, mutation=0).to("cuda")
        opts = {"seed": 193000, "design": b.Design(worlds=8, ticks=(8, 16)), "block": 4}
        self.assertEqual(
            b.calibration(sim, **opts), b.calibration(sim, capture=4, **opts)
        )

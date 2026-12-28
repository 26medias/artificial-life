import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.core import Genome, Layout, Trait
from alife.experiments import revaluation as r
from alife.habitats.roaming import RenewalCycle
from alife.neural.motor_history import InheritedMeasure, Practice
from alife.neural.valuation import RegulatedChange

b = r.b
LIFE = replace(
    b.LIFE, founders=4, slots=7, mature=1, youngest=12, oldest=20, threshold=8
)
DESIGN = b.Design(6, 203000, (8, 16, 24))


class Measurement(unittest.TestCase):
    def test_one_set_of_prices_for_both_ends_of_a_change(self):
        read = RegulatedChange(
            ("level",), (("a",), ("b",)), offset="transfer", context="signal"
        )
        layout = Layout(1, 2, torch.device("cpu"))
        m = read.initial(layout)
        g = {
            "level": layout.full(0.5),
            "transfer": layout.full(1),
            "a": torch.tensor([[0.5, -1.0]]),
            "b": torch.tensor([[-1.5, 1.5]]),
        }
        level = layout.full(8, 1)
        cash = layout.full(0, 1)
        m["signal"] = cash
        first = read(level, cash, g, m)
        self.assertFalse(first.signals["change"].any())
        m = {**first.memory, "signal": layout.full(1, 1)}
        steady = read(level, cash, g, m)
        self.assertFalse(steady.signals["change"].any())
        self.assertEqual(
            steady.signals["valuation"].tolist(), [[[1, -0.5], [-0.5, 1.5]]]
        )
        step = read(level - 1, cash + 2, g, m)
        self.assertEqual(step.signals["change"].tolist(), [[-2, 3.5]])
        self.assertEqual(step.signals["fixed_change"].tolist(), [[1.5, 1.5]])
        # An unchanged signal has zero slope input. A transfer is counted once.
        later = read(level - 1, cash, g, {**step.memory, "signal": m["signal"]})
        self.assertTrue(torch.equal(later.signals["valuation"][..., 0], g["level"]))
        self.assertFalse(later.signals["change"].any())

    def test_named_context_can_have_more_than_two_inputs(self):
        rule = RegulatedChange(("a",), (("x", "y", "z"),))
        layout = Layout(2, 3, torch.device("cpu"))
        state = rule.initial(layout)
        genes = dict.fromkeys(("a", "x", "y", "z"), layout.full(0.5))
        state["pool"] = layout.full(1, 3)
        value = rule(layout.full(0, 1), None, genes, state)
        self.assertIsNone(value.offset)
        self.assertTrue(value.signals["valuation"].eq(1.5).all())
        state["pool"] = layout.full(1, 2)
        with self.assertRaises(ValueError):
            rule(layout.full(0, 1), None, genes, state)
        for slopes in ((), ((),), (("z", "z"),), (("a",),), (("z",), ("b", "c"))):
            with self.assertRaises(ValueError):
                RegulatedChange(("a",), slopes)


class Revaluation(unittest.TestCase):
    def setUp(self):
        self.model = b.h.create("latent", 203000)

    @torch.inference_mode()
    def test_no_route_from_phase_to_receptors(self):
        for args in ((0.5, 0.2, 3), (0, 2, 1), (0, 1, 0)):
            with self.assertRaises(ValueError):
                RenewalCycle(*args)
        sim = r.engine(self.model, "cycle", "active", life=LIFE, debug=True)
        a = sim.start(32, seed=203000)
        phase = a.fields["phase"]
        self.assertGreater(len(phase.unique()), 10)
        self.assertTrue(((phase >= 0) & (phase < 32)).all())
        # Hold every physical reading fixed while reversing the growth rate.
        z = replace(a, fields={**a.fields, "phase": (phase + 16) % 32})
        left, right = sim(a), sim(z)
        stock = left.state.fields["stock"]
        self.assertFalse(stock.equal(right.state.fields["stock"]))
        self.assertTrue(left.state.fields["phase"].equal((phase + 1) % 32))
        old, new = left.records[b.GROUP], right.records[b.GROUP]
        for d, e in (
            (old.observations, new.observations),
            (old.actions, new.actions),
            (old.signals, new.signals),
        ):
            for k, item in d.items():
                self.assertTrue(item.equal(e[k]), k)
        tick = a
        for _ in range(32):
            tick = sim(tick).state
        self.assertTrue(tick.fields["phase"].equal(phase))

    @torch.inference_mode()
    def test_zero_or_silenced_matrix_recovers_previous_learner_exactly(self):
        fixed = {
            "fuel": Trait(0.7),
            "integrity": Trait(-0.25),
            "export": Trait(0.8),
            "marker": Trait(0.3),
        }
        policy = Practice(
            self.model,
            (12.0, 12.0),
            b.RULE,
            outflow_key="outflow",
            measure=InheritedMeasure(r.v.TRAITS[:2], "export"),
        )
        ref = b.build(
            policy,
            Genome(**fixed),
            LIFE,
            regrowth=r.SUPPLY["cycle"],
            sense_outflow=True,
            debug=True,
        )
        for expression, coeff in (("active", 0.0), ("silent", 1.5)):
            genome = Genome(**fixed, **dict.fromkeys(r.SLOPES, Trait(coeff)))
            sim = r.engine(
                self.model, "cycle", expression, genome=genome, life=LIFE, debug=True
            )
            a, z = (engine.start(6, seed=203000) for engine in (ref, sim))
            births = 0
            for _ in range(24):
                left, right = ref(a), sim(z)
                before = z.groups[b.GROUP]
                a, z = left.state, right.state
                record = right.records[b.GROUP]
                births += int(record.newborn.sum())
                self.assertEqual(
                    record.signals["fixed_change"].tolist(),
                    record.signals["change"].tolist(),
                )
                old, new = a.groups[b.GROUP], z.groups[b.GROUP]
                for u, w in (
                    (old.body, new.body),
                    (old.memory, new.memory),
                    (left.records[b.GROUP].signals, record.signals),
                    (left.records[b.GROUP].actions, record.actions),
                    (a.fields, z.fields),
                ):
                    for k, value in u.items():
                        self.assertTrue(value.equal(w[k]), k)
                live = new.alive & ~record.newborn
                self.assertTrue(
                    new.memory["prior_context"][live].equal(before.memory["pool"][live])
                )
                self.assertTrue(new.memory["has_reading"].equal(live))
            self.assertGreater(births, 0)

    def test_loci_mutate_and_each_experienced_transition_is_counted(self):
        for expression in r.EXPRESSION:
            sim = r.engine(self.model, "cycle", expression, life=LIFE)
            row = r.run(sim, 203000, DESIGN, block=8)
            result = r.inspect(row, expression, DESIGN, LIFE)
            self.assertGreater(result["updates"][-1], 0)
            for k in r.TRAITS:
                self.assertNotEqual(result["last_" + k][-1], 0)
            for key in r.OBSERVED[1:]:
                self.assertEqual(bool(result[key][-1] > 0), expression == "active")
            for section, key in (
                ("history", "fuel_2_transmission"),
                ("changes", "updates"),
                ("changes", "changed"),
            ):
                bad = deepcopy(row)
                bad[section][key][-1][0] += 10000
                with self.assertRaises(ValueError):
                    r.inspect(bad, expression, DESIGN, LIFE)

    def test_descent_and_null_donor_comparison(self):
        data = torch.ones(4, len(r.TRAITS))
        sim = r.rivals(self.model, "steady", data, False, life=LIFE)
        founders = sim.start(4, seed=2).groups[b.GROUP]
        for k in r.TRAITS:
            values = founders.genes[k][:, : LIFE.founders]
            self.assertTrue(values[:, :2].eq(1).all())
            self.assertTrue(values[:, 2:].eq(0 if k in r.SLOPES else 1).all())
        data[:, len(r.v.TRAITS) :] = 0
        histories = []
        for reverse in (False, True):
            sim = r.rivals(self.model, "cycle", data, reverse, life=LIFE)
            histories.append(
                r.x.follow(sim, len(data), 4, ticks=(8, 16), block=8).tolist()
            )
        result = r.x.compare(
            histories, len(data), identical=True, ticks=(8, 16), life=LIFE
        )
        self.assertFalse(result["advantage"].any())

    def test_transfer_includes_unexpressed_donors_and_missing_contrasts(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(b.h, "read", return_value=self.model),
        ):
            root = Path(folder)
            seed = r.SEEDS[0]
            for mode in b.MODES:
                r.save(root / f"{mode}-{seed}.json.gz", {"mode": mode})
            opts = {
                "root": root,
                "out": root / "cohorts",
                "life": LIFE,
                "design": replace(DESIGN, ticks=(8,)),
                "ticks": (8,),
                "block": 8,
                "seeds": [seed],
            }
            fit = r.study(**opts)[seed]
            self.assertTrue(
                torch.equal(
                    fit[r.PRIMARY],
                    fit["latent.cycle.active.advantage"]
                    - fit["latent.cycle.silent.advantage"],
                )
            )
            r.study(**opts, audit=True)
            arm = "latent.cycle.silent"
            r.study(**opts, arms=[arm], reproduce=True)
            path = opts["out"] / f"{arm}-{seed}.json.gz"
            sample = r.load(path)
            self.assertTrue(sample["donors"]["worlds"])
            sample["donors"]["genes"][0][-1] += 0.1
            r.save(path, sample)
            with self.assertRaises(ValueError):
                r.study(**opts, arms=[arm], audit=True)
            opts.update(
                out=root / "extinct",
                life=replace(LIFE, youngest=2, oldest=2, threshold=12),
            )
            unknown = r.study(**opts)[seed]
            self.assertIsNone(unknown[r.PRIMARY])
            self.assertEqual(unknown[arm + ".sources"].item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA regulatory change")
    def test_graph_replays_world_cycles_and_donor_competitions(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(b.h, "read", return_value=self.model),
        ):
            root = Path(folder)
            seed = r.SEEDS[0]
            r.save(root / f"latent-{seed}.json.gz", {"mode": "latent"})
            opts = {
                "root": root,
                "out": root / "cohorts",
                "life": LIFE,
                "design": DESIGN,
                "ticks": (8, 16),
                "block": 8,
                "seeds": [seed],
                "arms": ["latent.cycle.active"],
                "device": "cuda",
            }
            r.study(**opts)
            r.study(**opts, capture=4, reproduce=True)

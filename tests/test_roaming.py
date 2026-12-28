import base64
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.core import Controller, Decision
from alife.experiments import roaming as r
from alife.habitats.roaming import build, stores
from alife.spatial import Box, Grid, sphere

SMALL = r.Design(worlds=8, batches=1, steps=7, first=189001)


class Open(Controller):
    def __init__(self, command):
        super().__init__()
        self.command = command

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        return Decision(
            {
                "intake": torch.full(
                    x.shape[:2], self.command, dtype=torch.long, device=x.device
                )
            }
        )


class Meadow(unittest.TestCase):
    def test_two_bodies_split_food_and_damage_then_stock_grows(self):
        grid = Grid(Box((8.0, 8.0), True), (1, 1))
        sim = build(Open(1), grid=grid, slots=2, debug=True)
        state = sim.start(2, seed=189001)
        b = state.groups["bodies"].body
        state.fields["yield"][0].zero_()
        state.fields["yield"][1].fill_(1.0)
        b["energy"].fill_(10.0)
        b["integrity"].fill_(8.0)
        step = sim(state)
        rec = step.records["bodies"]
        self.assertTrue(rec.events["received"].eq(2.5).all())
        self.assertTrue(rec.events["damage"][0].eq(2.5).all())
        self.assertFalse(rec.events["damage"][1].any())
        self.assertTrue(step.state.fields["stock"].eq(1.25).all())
        now = stores(step.state.groups["bodies"].body)
        self.assertEqual(now[:, 0].tolist(), [[10.5, 6.5], [10.5, 9.0]])
        more = sim(step.state).records["bodies"]
        self.assertEqual(
            more.observations["feedback"][:, 0].tolist(), [[0.0, 1.0], [1.0, 0.0]]
        )
        self.assertTrue(more.events["received"].eq(0.625).all())
        self.assertTrue(state.fields["stock"].eq(5.0).all())

    def test_same_views_and_contact_with_different_motion(self):
        sims = [
            build(Open(2), anchored=kind, noise=0.0, debug=True)
            for kind in [True, False]
        ]
        states = [sim.start(24, seed=189001) for sim in sims]
        for state in states:
            b = state.groups["bodies"].body
            b["energy"].fill_(12.0)
            b["integrity"].fill_(12.0)
        steps = [s(old) for s, old in zip(sims, states, strict=True)]
        left, right = [s.records["bodies"] for s in steps]
        self.assertEqual(set(left.observations), {"sites", "internal", "feedback"})
        torch.testing.assert_close(
            left.observations, right.observations, atol=0, rtol=0
        )
        torch.testing.assert_close(left.events, right.events, atol=0, rtol=0)
        p = [s.state.groups["bodies"].body["position"] for s in steps]
        self.assertTrue(torch.equal(p[0], states[0].groups["bodies"].body["position"]))
        self.assertTrue(torch.equal(p[1], right.events["contact"]))
        self.assertFalse(torch.equal(*p))
        measured = sims[1].habitat.grid.sample(
            states[1].fields["texture"], p[1], linear=False
        )
        torch.testing.assert_close(measured, right.observations["sites"][..., 1, :])

    def test_wait_and_sample_at_an_empty_tip(self):
        for command in (0, 2):
            sim = build(Open(command), debug=True)
            state = sim.start(4, seed=189001)
            state.groups["bodies"].body["energy"].fill_(6.0)
            state.fields["stock"].zero_()
            step = sim(state)
            e = step.records["bodies"].events
            self.assertFalse(e["touch"].any())
            self.assertTrue(e["after"][..., 0].eq(4.0).all())
            self.assertEqual(
                torch.equal(
                    step.state.groups["bodies"].body["position"],
                    state.groups["bodies"].body["position"],
                ),
                command == 0,
            )

    def test_general_adapter_accepts_volume_and_other_tip_counts(self):
        grid = Grid(Box((4.0, 4.0, 4.0), True), (5, 5, 5))
        sim = build(
            r.h.create("latent", 189001), grid=grid, offsets=sphere(7), debug=True
        )
        step = sim(sim.start(4, seed=189001))
        self.assertEqual(
            step.records["bodies"].observations["sites"].shape, (4, 1, 7, 6)
        )
        self.assertEqual(step.records["bodies"].events["contact"].shape, (4, 1, 3))
        with self.assertRaises(ValueError):
            build(Open(0), grid=grid)


class Comparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = r.h.create("immediate", 189001)

    def test_each_arm_and_shared_balance_are_independently_replayable(self):
        for arm in r.ARMS:
            sim = r.engine(self.model, "shared", arm)
            out = r.sample(sim, "shared", arm, SMALL.first, SMALL)
            replay = r.sample(sim, "shared", arm, SMALL.first, SMALL, saved=out)
            self.assertEqual(replay, out)
        altered = deepcopy(out)
        altered["counts"][0][1] += 1
        with self.assertRaises(ValueError):
            r.sample(sim, "shared", arm, SMALL.first, SMALL, saved=altered)
        with self.assertRaises(ValueError):
            r.decode(base64.b64encode(b"\xff" * 8 * 8 * 7), SMALL, "shared")

    def test_block_readout_preserves_contact_writes(self):
        sim = r.engine(self.model, "stride", "immediate_blocked")
        state = sim.start(64, seed=189001)
        pop = state.groups["bodies"]
        pop.body["integrity"].fill_(12.0)
        pop.body["energy"].fill_(12.0)
        step = sim(state)
        following = sim(step.state)
        self.assertTrue(following.state.groups["bodies"].memory["occupied"].any())
        self.assertFalse(following.records["bodies"].signals["recall"].any())

    def test_rejected_unavailable_port_and_changed_scene(self):
        sim = r.engine(self.model, "stride", "immediate")
        state = sim.start(8, seed=189001)
        observer = r.Observer(state, "stride", "immediate")
        step = sim(state)
        step.records["bodies"].observations["sites"].add_(0.125)
        with self.assertRaises(ValueError):
            observer.check_observation(step.records["bodies"])
        with self.assertRaises(ValueError):
            r.decode("AA==", SMALL, "stride")

    def test_study_checks_sources_and_reports_seven_followup_fits(self):
        with (
            TemporaryDirectory() as path,
            patch.object(r.h, "read", return_value=self.model),
        ):
            root = Path(path)
            for m in r.h.MODES:
                r.save(root / f"{m}-187101.json.gz", {"name": m})
            options = {
                "out": root / "out",
                "root": root,
                "design": SMALL,
                "seeds": [187101],
            }
            fits = r.study(**options)
            r.study(**options, audit=True)
            r.study(**options, arms=["immediate"], reproduce=True)
            stats = r.summarize(dict.fromkeys(r.SEEDS, fits[187101]), repeats=12)
            self.assertEqual(stats["units"], 7)
            self.assertEqual(
                stats["estimates"][r.PRIMARY]["mean"], fits[187101][r.PRIMARY].tolist()
            )
            r.save(root / "latent-187101.json.gz", {"changed": True})
            with self.assertRaises(ValueError):
                r.study(**options, audit=True)

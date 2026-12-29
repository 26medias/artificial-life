"""The body editor uses the same habitat and matched tip noise as Nori."""

import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import roaming
from examples.body_plan import BodyPlan, assemble, outcomes


class BodyPlanTests(unittest.TestCase):
    def test_saved_plan_is_complete_and_unambiguous(self):
        plan = BodyPlan("10110110", 1.8, walk=True, recall=False)
        self.assertEqual(plan.mounts, [0, 2, 3, 5, 6])
        with TemporaryDirectory() as d:
            file = Path(d) / "body.json"
            file.write_text(json.dumps(asdict(plan)))
            self.assertEqual(BodyPlan.load(file), plan)
            for bad in [{}, dict(asdict(plan), action=1), [], {"arms": "11000000"}]:
                file.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    BodyPlan.load(file)
        for bad in [
            {"arms": "00000000"},
            {"arms": "1010"},
            {"arms": "abc"},
            {"reach": -1},
            {"version": True},
            {"walk": 1},
            {"recall": "false"},
        ]:
            with self.assertRaises(ValueError):
                BodyPlan(**bad)

    @torch.inference_mode()
    def test_original_channels_are_unchanged_even_when_other_tips_are_inserted(self):
        net = roaming.h.create("immediate", 189001)
        base = roaming.engine(net, "limited_anchor", "immediate")
        rebuilt = assemble(BodyPlan(), net)
        expanded = assemble(BodyPlan("11111111"), net)
        s, t, u = (e.start(17, seed=123) for e in (base, rebuilt, expanded))
        for _ in range(7):
            a, b, c = base(s), rebuilt(t), expanded(u)
            x, y, z = (d.records["bodies"] for d in (a, b, c))
            self.assertTrue(
                torch.equal(x.observations["sites"], y.observations["sites"])
            )
            self.assertTrue(torch.equal(x.actions["intake"], y.actions["intake"]))
            self.assertTrue(torch.equal(x.events["after"], y.events["after"]))
            if not s.tick:
                self.assertTrue(
                    torch.equal(
                        y.observations["sites"], z.observations["sites"][:, :, ::2]
                    )
                )
            s, t, u = a.state, b.state, c.state

    def test_live_network_reproduces_all_sixteen_ends(self):
        from examples.body_plan import FIT

        net = roaming.h.read(roaming.ROOT, "immediate", FIT)
        a = outcomes(assemble(BodyPlan(), net))
        b = outcomes(assemble(BodyPlan("11101010"), net))
        self.assertEqual(
            [sum(r[-1]["alive"] for r in lives) for lives in (a, b)], [7, 8]
        )
        self.assertEqual([len(r) for r in [a[1], b[1], a[2], b[2]]], [48, 4, 14, 48])
        self.assertFalse(any(r["action"] == 2 for r in b[2]))
        self.assertEqual([a[2][3]["action"], b[2][3]["action"]], [4, 4])
        # The same ordinal opens G on Nori and E on the edited body. Letters
        # preserve physical identity when the fifth arm is inserted.
        self.assertEqual(BodyPlan().mounts[3], 6)
        self.assertEqual(BodyPlan("11101010").mounts[3], 4)

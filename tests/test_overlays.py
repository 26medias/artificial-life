import unittest

import torch

from alife.experiments import overlays as o


class OverlayTests(unittest.TestCase):
    def test_same_paths_once_per_condition_with_distinct_trace_ids(self):
        labels = torch.arange(24).reshape(6, 4)

        def paths(sign):
            age = labels.expand(3, 6, 4) * sign
            position = age[..., None].expand(-1, -1, -1, 2)
            alive = (age.abs() != 3) & (age.abs() != 9)
            return position, position + 1, alive, age

        active = None
        for arm in o.ARMS:
            pos, move, uid, age = o.overlay(paths(1), paths(-1), arm)
            self.assertEqual(uid.shape, (3, 12, 4))
            self.assertTrue(torch.equal(pos[..., 0], age))
            self.assertTrue(torch.equal(move, pos + 1))
            sample = age[0][uid[0] >= 0].sort().values
            if active is None:
                active = sample
            self.assertTrue(torch.equal(active, sample))
            self.assertTrue(
                torch.equal(uid[uid >= 0], torch.arange(4).expand_as(uid)[uid >= 0])
            )
            scheduled = age[0].abs() // 4
            for row in scheduled:
                self.assertEqual(row.unique().numel(), 4 if arm == "independent" else 1)
            if arm == "mixed":
                self.assertEqual(age[0, 1].tolist(), [4, 5, -6, -7])

    def test_release_draws_match_and_harvest_stays_private(self):
        key = o.n.GROUP
        brain = o.n.r.read(o.n.ROOT, o.n.r.SEEDS[0], "visible")
        sim = o.build(brain, 4, False)
        state = sim.start(8, seed=252)
        first = state.groups[key].body["position"]
        self.assertEqual(first[:4].unique(dim=0).size(0), 4)
        for name in (
            "surfaces.position",
            "surfaces.material",
            "effects",
            "positive",
            "spectra",
        ):
            x = state.fields[name]
            torch.testing.assert_close(x[0], x[3])
        self.assertFalse(
            torch.equal(state.fields["spectra"][0], state.fields["spectra"][4])
        )
        reverse = o.build(brain, 4, True)
        other = reverse.start(8, seed=252)
        torch.testing.assert_close(state.tensors(), other.tensors(), atol=0, rtol=0)
        self.assertTrue(
            torch.equal(
                sim.habitat.consequences(state), ~reverse.habitat.consequences(other)
            )
        )
        # Change just one placement so a surface is already in contact.
        state.fields["surfaces.active"][:4] = False
        state.fields["surfaces.active"][:4, 0] = True
        state.fields["surfaces.position"][:4, 0] = torch.tensor([0.0, 0.0])
        state.fields["surfaces.velocity"][:4, 0] = 0
        first[0] = 0
        first[1:4] = 2
        with torch.inference_mode():
            result = sim(state)
            pair = sim(other)
        touch = result.records[key].events["touch"].sum(-1)
        self.assertEqual(touch[:4].flatten().tolist(), [1, 0, 0, 0])
        self.assertFalse(result.state.fields["surfaces.active"][0, 0])
        self.assertTrue(result.state.fields["surfaces.active"][1, 0])
        # No action, contact or state can change in unaffected worlds.
        for name in result.state.fields:
            torch.testing.assert_close(
                result.state.fields[name][4:], pair.state.fields[name][4:]
            )

    def test_conserved_adult_time_and_motor_activity(self):
        design = o.Design(groups=8, bodies=4, steps=64, seed=172002)
        brain = o.n.r.read(o.n.ROOT, o.n.r.SEEDS[0], "visible")
        row = o.measure(brain, design.seed, design)
        fits = o.inspect(row, design)
        self.assertEqual(len({v["metrics"]["moving"] for v in fits.values()}), 1)
        row["independent"]["movers"][0] += 1
        with self.assertRaises(ValueError):
            o.inspect(row, design)
        with self.assertRaises(ValueError):
            o.Design(groups=2, bodies=4)
        with self.assertRaises(ValueError):
            o.Proposals(None, 3, True)._draw(torch.rand, 8, 2)

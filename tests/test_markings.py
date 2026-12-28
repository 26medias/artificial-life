import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import evaluate_markings as ev
from alife.experiments import markings as m
from alife.experiments.archive import load, save
from alife.experiments.navigation import export
from alife.neural.navigation import Navigation, Navigator


def brain():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(28)
        return Navigator(Navigation()).eval()


class MarkingTests(unittest.TestCase):
    def setUp(self):
        self.c = m.Study(worlds=8, exposure=5, window=2)

    @torch.inference_mode()
    def test_only_surface_changes_and_resident_policy_cannot_read_it(self):
        for kind in m.KINDS:
            sim = m.build(self.c, brain(), kind, debug=True)
            state, _ = m.expose(sim, self.c)
            a = sim(state)
            for label, xor in (("opposite", 1), ("matched", 2)):
                copy = m.branch(state, label, "full", self.c)
                self.assertIs(copy.groups[m.FOCAL], state.groups[m.FOCAL])
                pop = state.groups[m.OTHERS]
                alt = copy.groups[m.OTHERS]
                self.assertIs(pop.memory, alt.memory)
                for k, v in pop.body.items():
                    if k == "material":
                        torch.testing.assert_close(
                            alt.body[k], v[:, torch.arange(m.SLOTS) ^ xor]
                        )
                    else:
                        self.assertIs(v, alt.body[k])
                b = sim(copy)
                for name in (m.FOCAL, m.OTHERS):
                    x = a.records[name].observations
                    y = b.records[name].observations
                    self.assertFalse(torch.equal(x["spectrum"], y["spectrum"]))
                    for k in x.keys() - {"spectrum"}:
                        torch.testing.assert_close(x[k], y[k], atol=0, rtol=0)
                self.assertEqual(
                    a.records[m.OTHERS].actions.keys(),
                    b.records[m.OTHERS].actions.keys(),
                )
                for k, v in a.records[m.OTHERS].actions.items():
                    torch.testing.assert_close(
                        v, b.records[m.OTHERS].actions[k], atol=0, rtol=0
                    )

    @torch.inference_mode()
    def test_probe_tracks_current_appearance_and_preserves_previous_experience(self):
        sim = m.build(self.c, brain(), "fixed")
        state, _ = m.expose(sim, self.c)
        before = state.groups[m.FOCAL]
        for k in m.FROZEN:
            before.memory[k].fill_(1)
        erased = m.branch(state, "intact", "erase", self.c).groups[m.FOCAL]
        self.assertIs(erased.body, before.body)
        for k, v in before.memory.items():
            if k in m.FROZEN:
                self.assertTrue(v.eq(1).all())
                self.assertFalse(erased.memory[k].any())
            else:
                self.assertIs(v, erased.memory[k])
        limited = m.branch(state, "intact", "scarce", self.c).groups[m.FOCAL]
        self.assertIs(limited.memory, before.memory)
        self.assertTrue(limited.body["energy"].eq(self.c.scarce).all())
        for k, v in before.body.items():
            if k != "energy":
                self.assertIs(v, limited.body[k])
        y = m.probe(sim, state, self.c)
        moved = m.branch(state, "opposite", "full", self.c)
        z = m.probe(sim, moved, self.c)
        torch.testing.assert_close(y[:, torch.arange(m.SLOTS) ^ 1], z, atol=0, rtol=0)
        self.assertTrue((y - z).abs().max() > 0)

    @torch.inference_mode()
    def test_single_contact_is_a_measurement_outside_the_body(self):
        sim = m.build(self.c, brain(), "fixed")
        state = m.start(sim, self.c)
        pop = state.groups[m.OTHERS]
        pop.body["position"].fill_(0)
        state.groups[m.FOCAL].body["position"].fill_(1.5)
        slots = torch.arange(self.c.worlds)
        pop.body["position"][slots, slots] = 1.5
        step = sim(state)
        seen = m.single(sim, state, step)
        expected = torch.diag(1 - 2 * slots.remainder(2))
        torch.testing.assert_close(seen, expected)
        touch = step.state.groups[m.FOCAL].body["last_touch"][:, 0]
        torch.testing.assert_close(touch, pop.body["material"][slots, slots])
        # Two coincident contacts still generate a tactile mixture.
        pop.body["position"][slots, slots ^ 1] = 1.5
        second = sim(state)
        self.assertFalse(m.single(sim, state, second).any())
        self.assertTrue(
            second.state.groups[m.FOCAL].body["last_touch"].norm(dim=-1).gt(0).all()
        )
        self.assertFalse(
            {"last", "tick", "counts", "uid", "polarity"}
            & set(step.records[m.FOCAL].observations)
        )

    def test_archive_round_trip_checks_state_and_outcomes(self):
        cfg = replace(self.c, worlds=4, exposure=2, window=1, scarce=0.00001)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "test"
            export(
                root / "hybrid-39.json.gz", brain(), {"seed": 39, "method": "hybrid"}
            )
            args = root, out, "cpu"
            a = ev.study(*args, cfg=cfg, seeds=(39,))
            b = ev.study(*args, cfg=cfg, seeds=(39,), audit=True)
            self.assertEqual(a, b)
            path = out / "fixed-39.json.gz"
            packet = load(path)
            for key in ("positive", "net", "alive"):
                wrong = deepcopy(packet["data"])
                wrong["branches"]["full_intact"]["windows"][0][0][
                    m.KEYS.index(key)
                ] += 1
                with self.assertRaises((ValueError, AssertionError)):
                    ev.check(cfg, "fixed", wrong)
            packet["data"]["last"][0][0] = -1
            save(path, packet)
            with self.assertRaises(ValueError):
                ev.study(*args, cfg=cfg, seeds=(39,), audit=True)
            with self.assertRaises(ValueError):
                ev.study(*args, cfg=cfg, seeds=(39, 39), audit=True)

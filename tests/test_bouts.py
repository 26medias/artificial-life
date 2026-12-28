import unittest
from dataclasses import replace

import torch

from alife.experiments import bouts as b


class LearnWhenToPush(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = b.bank(b.a.SEEDS[0])

    @torch.inference_mode()
    def test_fixed_choices_recover_both_original_paths(self):
        w = self.library
        for track in b.a.TRACKS.values():
            sim = b.build(w[:, None, :].repeat(1, 2, 1), track, replicas=5)
            original = b.a.build(w, track=track, replicas=5)
            x, y = (engine.start(10, seed=177041) for engine in (sim, original))
            for _ in range(80):
                step, old = sim(x), original(y)
                self.assertTrue(
                    torch.equal(
                        step.records[b.GROUP].observations["intake"],
                        x.groups[b.GROUP].body["intake"],
                    )
                )
                x, y = step.state, old.state
                for k, v in y.fields.items():
                    self.assertTrue(torch.equal(x.fields[k], v))
                for k, v in old.records[b.GROUP].events.items():
                    self.assertTrue(torch.equal(step.records[b.GROUP].events[k], v))
                self.assertTrue(
                    torch.equal(
                        x.groups[b.GROUP].body["intake"],
                        old.records[b.GROUP].events["received"],
                    )
                )
            self.assertTrue(x.groups[b.GROUP].memory["experienced"].all())

    @torch.inference_mode()
    def test_abrupt_change_cannot_reach_the_controller_before_contact(self):
        w = self.library[None]
        cfg = replace(b.Settings(), duration=8)
        rough, smooth = [b.build(w, t, cfg=cfg) for t in b.a.TRACKS.values()]
        state = rough.start(30, seed=177039)
        for _ in range(48):
            state = rough(state).state
        x = rough(state)
        y = smooth(state)
        self.assertFalse(
            torch.equal(x.state.fields["surface"], y.state.fields["surface"])
        )
        for key, v in x.records[b.GROUP].observations.items():
            self.assertTrue(torch.equal(v, y.records[b.GROUP].observations[key]))
        self.assertTrue(
            torch.equal(
                x.records[b.GROUP].events["received"],
                y.records[b.GROUP].events["received"],
            )
        )
        self.assertTrue(
            torch.equal(
                x.records[b.GROUP].actions["turn"], y.records[b.GROUP].actions["turn"]
            )
        )
        self.assertTrue(
            torch.equal(
                x.state.groups[b.GROUP].memory["actor"],
                y.state.groups[b.GROUP].memory["actor"],
            )
        )

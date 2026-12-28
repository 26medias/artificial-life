import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import abrasion as a
from alife.experiments.archive import load
from alife.habitats.abrasion import Track


class PassiveContact(unittest.TestCase):
    def setUp(self):
        self.weights = torch.zeros(1, a.policy().dimensions)
        self.track = replace(a.TRACK, noise=0)

    @torch.inference_mode()
    def check_contact(self, device):
        sims = {
            k: a.build(
                self.weights.to(device),
                track=replace(self.track, roughness=r),
                visible=k != "hidden",
                fixed=k == "fixed",
            )
            for k, r in (("rough", 5), ("smooth", 0), ("hidden", 5), ("fixed", 5))
        }
        states = {k: sim.start(2, seed=176001) for k, sim in sims.items()}
        for state in states.values():
            # A straight shove. Place the second disk out of the path.
            body = state.groups["subject"].body
            body["position"].fill_(1.0)
            body["heading"].zero_()
            body["velocity"][..., 0].fill_(self.track.speed)
            body["velocity"][..., 1].zero_()
            disk = state.fields["surfaces.position"]
            disk.fill_(1.0)
            disk[0, 0, 0] = 1.24
            disk[1, 0, 1] = 1.24
        benefit = []
        for tick in range(48):
            steps = {k: sim(states[k]) for k, sim in sims.items()}
            states = {k: step.state for k, step in steps.items()}
            events = {k: step.records["subject"].events for k, step in steps.items()}
            ref = events["rough"]
            if tick == 0:
                self.assertGreater(float(ref["impulse"][0]), 0)
                self.assertEqual(float(ref["impulse"][1]), 0)
                self.assertTrue(
                    steps["rough"].records["subject"].observations["present"].any()
                )
                self.assertFalse(
                    steps["hidden"].records["subject"].observations["present"].any()
                )
                self.assertEqual(
                    set(steps["rough"].records["subject"].observations),
                    {"proximity", "motion", "material", "present", "samples", "touch"},
                )
            for key in ("rough", "smooth", "hidden", "fixed"):
                e = events[key]
                self.assertFalse((e["cells"][..., 0] == e["cells"][..., 1]).any())
                self.assertEqual(float(e["displaced"][1]), 0.0)
                if key != "fixed":
                    for channel in ("impulse", "distance", "displaced", "cells"):
                        self.assertTrue(torch.equal(ref[channel], e[channel]))
            self.assertFalse(events["fixed"]["displaced"].any())
            self.assertTrue(torch.equal(ref["received"], events["hidden"]["received"]))
            self.assertTrue(
                torch.equal(ref["received"][1], events["smooth"]["received"][1])
            )
            benefit.append(float((ref["received"] - events["smooth"]["received"])[0]))
        self.assertEqual(benefit[:3], [0.0] * 3)
        self.assertGreater(sum(benefit), 1.0)

    def test_only_later_visits_gain_from_disk_motion(self):
        self.check_contact("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA passive contact")
    def test_cuda_later_gain(self):
        self.check_contact("cuda")

    def test_initial_conditions_and_motor_noise_repeat_across_candidates(self):
        sim = a.build(self.weights.repeat(3, 1), replicas=4)
        sim.debug = True
        state = sim.start(12, seed=176010)
        for _ in range(8):
            state = sim(state).state
            for x in (*state.fields.values(), *state.groups["subject"].body.values()):
                self.assertTrue(torch.equal(x, x[:4].repeat(3, *([1] * (x.ndim - 1)))))
        self.assertEqual(
            state.groups["subject"].body["heading"][:4].unique().numel(), 4
        )

    def test_geometry_limits(self):
        for args in (
            {"mass": 0},
            {"roughness": -1},
            {"near": 0.22},
            {"retention": 1},
            {"speed": 0.8},
            {"far": 1.7},
            {"turn": float("nan")},
        ):
            with self.assertRaises(ValueError):
                Track(**args)
        with self.assertRaises(ValueError):
            a.build(self.weights, ground=replace(a.GROUND, cells=20))
        with self.assertRaises(ValueError):
            a.build(self.weights[:, 1:])

    def test_search_and_archive(self):
        search = replace(
            a.SEARCH, generations=2, candidates=5, elite=2, steps=16, replicates=2
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            seed = a.SEEDS[0]
            kwargs = {"out": out, "search": search, "seeds": [seed]}
            a.study(**kwargs)
            a.study(**kwargs, reproduce=True)
            a.study(**kwargs, audit=True)
            a.study(**kwargs, resume=True)
            record = load(out / f"rough-{seed}.json")
            with self.assertRaises(ValueError):
                a.validate(record, seed, "smooth", search)
            bad = copy.deepcopy(record)
            bad["weights"][0] = float("nan")
            with self.assertRaises(ValueError):
                a.validate(bad, seed, "rough", search)

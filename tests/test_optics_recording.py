import json
import unittest
from pathlib import Path

import torch

from alife.analysis.recording import comparison, observe_populations
from alife.experiments.hunt import build, habitat
from examples.record_hunt import GROUPS, record, snapshot


class OpticalRecording(unittest.TestCase):
    def test_matching_ids_after_removal_and_parent_links(self):
        w = torch.zeros(1, 40)
        sim = build(habitat("short"), w, w)
        state = sim.start(1, seed=109)
        props = {k: (p.parent,) for k, p in state.groups.items()}
        state.groups["cohort"].uid[0, 0] = -1
        state.groups["cohort"].parent[0, 1] = 0
        state.groups["hunter"].uid[0, 0] = 5
        state.groups["hunter"].parent[0, 0] = 1
        frame = observe_populations(
            state, GROUPS, 0, [1], properties=props, parent_property=0
        )
        self.assertEqual(frame.bodies[0][0], 2)
        self.assertEqual(frame.bodies[0][-1], 0)
        self.assertEqual(frame.bodies[1][-1], -1)
        self.assertEqual(frame.bodies[-1][0], 11)
        self.assertEqual(frame.bodies[-1][-1], 3)
        with self.assertRaises(ValueError):
            observe_populations(state, ("hunter", "hunter"), 0, [1])
        with self.assertRaises(ValueError):
            observe_populations(state, GROUPS, 0, [1], properties={"cohort": ()})

    def test_optics_metadata_rejects_unusable_readings(self):
        w = torch.zeros(1, 40)
        arena = habitat("short")
        sim = build(arena, w, w)
        state = sim.start(1, seed=9011)
        frame = snapshot(state, sim(state), arena)

        def make(spec):
            return comparison(
                "Example",
                ("A", [frame]),
                ("B", [frame]),
                extent=arena.box.lengths,
                periodic=True,
                metrics=("A", "B", "C", "D"),
                properties=("E", "F", "G", "H"),
                optics=spec,
            )

        good = {"present": 2, "proximity": 1, "reach": 2}
        self.assertEqual(make(good)["optics"], good)
        for bad in [{"reach": 4}, {"present": 1}, {"proximity": -0.5}]:
            with self.assertRaises(ValueError):
                make({**good, **bad})
        frame.rings[1].samples[0][0] = 0.75
        frame.rings[2].samples[0][0] = 0
        with self.assertRaises(ValueError):
            make(good)

    def test_public_replays_match_engine_measurements(self):
        for reach in ("short", "long"):
            sample = record(reach, steps=3)
            saved = json.loads(Path(f"docs/records/optics-{reach}.json").read_text())
            for key in ("populations", "optics", "rings", "properties", "metrics"):
                self.assertEqual(sample[key], saved[key])
            for old, new in zip(saved["panels"], sample["panels"], strict=True):
                self.assertEqual(old["frames"][:4], new["frames"])
                self.assertEqual(old["rings"][:4], new["rings"])

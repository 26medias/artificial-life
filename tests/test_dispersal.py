import tempfile
import unittest
from pathlib import Path

import torch

from alife.core import RandomStream, gather
from alife.core.generations import litters
from alife.experiments.archive import load, save
from alife.experiments.collective import simulation, survival
from alife.experiments.dispersal import (
    Selection,
    community,
    evolve,
    exposure,
    read,
    related,
    sampling,
    study,
    tag,
)


class DispersalTests(unittest.TestCase):
    def setUp(self):
        self.spec = Selection(populations=2, groups=4, generations=3, steps=9)
        self.arena = self.spec.habitat("direct")

    def test_move_after_inheritance(self):
        genome, layout, genes = sampling(self.spec, self.arena, "cpu", 123)
        scores = RandomStream(17, "cpu").uniform(*layout.shape)
        width = self.arena.count

        def birth(disperse, size=width):
            return litters(
                genes,
                genome,
                scores,
                rng=RandomStream(997, "cpu"),
                size=size,
                disperse=disperse,
            )

        intact, parents, birth_order = birth(False)
        shuffled, placed, order = birth(True)
        self.assertTrue(torch.equal(birth_order, order.sort(1).values))
        self.assertTrue(torch.equal(gather(parents, order), placed))
        self.assertTrue(
            torch.equal(gather(intact["steering"], order), shuffled["steering"])
        )
        self.assertFalse(
            torch.equal(intact["steering"], gather(genes["steering"], parents))
        )
        maximum = layout.slots * (width - 1)
        self.assertTrue((related(parents, width) == maximum).all())
        self.assertTrue((related(placed, width) < maximum).all())
        with self.assertRaises(ValueError):
            birth(False, 3)

    def test_individual_ticks_match_post_step_group_survival(self):
        for mode in ("direct", "interference"):
            arena = self.spec.habitat(mode)
            n, steps = 7, 48
            values = RandomStream(853, "cpu").normal(n, 40)
            for eye in ("intact", "occluded"):
                sim = community(
                    arena, values[:, None, :].expand(-1, arena.count, -1), eye=eye
                )
                earlier = simulation(arena, values, eye=eye)
                ticks, alive = exposure(sim, n, 271, steps)
                self.assertTrue((ticks >= 1).all())
                self.assertTrue((ticks[alive] == steps).all())
                self.assertTrue((~alive).any())
                post = ticks.sum(1) - arena.count + alive.sum(1)
                torch.testing.assert_close(
                    post / (steps * arena.count), survival(earlier, 271, n, steps)
                )

    def test_drift_matching_and_block_independence(self):
        w, info = evolve(self.spec, 73, "cpu", "drift", "intact", "together")
        for placement in ("together", "dispersed"):
            x, meta = evolve(self.spec, 73, "cpu", "drift", "occluded", placement)
            self.assertEqual(
                [a[0][2] for a in meta["trajectory"]],
                [a[0][2] for a in info["trajectory"]],
            )
            self.assertFalse(torch.equal(x[0], x[1]))
            if placement == "together":
                self.assertTrue(torch.equal(w, x))

    def test_round_trip_checks_metadata_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "attacks": ["interference"],
                "sights": ["occluded"],
                "placements": ["together"],
            }
            study(self.spec, [47], root, "cpu", **cases)
            path = root / tag("interference", "occluded", "together", 47)
            w, info = read(path)
            x, meta = evolve(
                self.spec, 47, "cpu", "interference", "occluded", "together"
            )
            self.assertTrue(torch.equal(w, x))
            self.assertEqual(info, meta)
            data = load(path)
            data["info"]["trajectory"][0][0][4] = 0
            save(path, data)
            with self.assertRaises(ValueError):
                study(self.spec, [47], root, "cpu", resume=True, **cases)

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.experiments import depletion as d
from alife.habitats.roaming import build
from alife.spatial import Box, Grid
from tests.test_roaming import Open

SMALL = d.r.Design(worlds=12, batches=1, steps=6, first=190001)


class Transport(unittest.TestCase):
    def test_shift_only_the_supply_and_conserve_food(self):
        for dim, shift in ((2, (1, 0)), (3, (-2, 0, 1))):
            grid = Grid(Box((8.0,) * dim, True), (8,) * dim)
            offsets = torch.eye(dim)
            sim = build(
                Open(1), grid=grid, offsets=offsets, anchored=True, stock_shift=shift
            )
            fixed = build(Open(1), grid=grid, offsets=offsets, anchored=True)
            states = [s.start(8, seed=190001) for s in (sim, fixed)]
            for state in states:
                state.groups["bodies"].body["integrity"].fill_(12)
            for _ in range(2):
                a, b = (s(state) for s, state in zip((sim, fixed), states, strict=True))
                ar, br = a.records["bodies"], b.records["bodies"]
                torch.testing.assert_close(
                    ar.observations, br.observations, rtol=0, atol=0
                )
                av, bv = a.state.fields, b.state.fields
                for k in av:
                    if k != "stock":
                        self.assertTrue(torch.equal(av[k], bv[k]))
                if a.state.tick == 1:
                    self.assertTrue(
                        torch.equal(
                            av["stock"],
                            torch.roll(bv["stock"], shift, tuple(range(1, dim + 1))),
                        )
                    )
                    self.assertEqual(av["stock"].sum(), bv["stock"].sum())
                else:
                    self.assertTrue(ar.events["received"].eq(5).all())
                    self.assertTrue(br.events["received"].eq(1.25).all())
                states = [a.state, b.state]

    def test_only_shift_by_integer_cells_on_periodic_grid(self):
        for dims in ((1,), (0, 0, 0), (1, 0.5)):
            with self.assertRaises(ValueError):
                build(Open(1), stock_shift=dims)
        with self.assertRaises(ValueError):
            build(Open(1), grid=Grid(Box((4, 4)), (4, 4)), stock_shift=(1, 0))

    def test_repeated_meals_at_the_maintenance_boundary(self):
        for rate, final in ((0.375, 10.875), (0.4, 12.0), (0.425, 12.0)):
            sim = build(Open(2), anchored=True, regrowth=rate)
            state = sim.start(12, seed=190001)
            state.fields["yield"].fill_(1)
            state.groups["bodies"].body["energy"].fill_(9)
            for _ in range(10):
                state = sim(state).state
            self.assertTrue(state.groups["bodies"].body["energy"].eq(final).all())


class Measurement(unittest.TestCase):
    def test_distinguish_tip_and_cell_and_include_fatal_meal(self):
        commands = torch.tensor(
            [[2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4], [1, 0, 1, 1], [1, 2, 3, 4]]
        ).T
        sites = torch.tensor(
            [[7, 7, 7, 7], [1, 2, 3, 4], [2, 2, 2, 2], [6, 6, 6, 6], [1, 1, 1, 1]]
        ).T
        amounts = 1.25 * (commands > 0).float()
        amounts[0].fill_(5)
        damage = torch.zeros_like(amounts)
        damage[1, 2] = 1.25
        starved = torch.zeros_like(commands, dtype=torch.bool)
        starved[-1, :2] = True
        x = d.returning(commands, sites, amounts, damage, starved)
        self.assertEqual(
            {k: int(v) for k, v in x.items()},
            {
                "small": 14,
                "repeat": 10,
                "cell": 2,
                "tip": 2,
                "cell_death": 1,
                "tip_death": 2,
            },
        )
        self.assertEqual(
            d.returning(commands[:2], sites[:2], amounts[:2], damage[:2], starved[:2])[
                "cell"
            ],
            0,
        )

    def test_matching_prefix_ends_after_different_intake(self):
        actions = torch.ones((3, 2), dtype=torch.long)
        changed = actions.clone()
        changed[2, 0] = 2
        food = actions.float()
        reduced = food.clone()
        reduced[1, 0] = 0.5
        d.matched((actions, food), changed, reduced)
        changed[1, 0] = 2
        with self.assertRaises(ValueError):
            d.matched((actions, food), changed, reduced)

    def test_all_rates_sources_replay_and_independent_units(self):
        model = d.r.h.create("immediate", 190001)
        with (
            TemporaryDirectory() as path,
            patch.object(d.r.h, "read", return_value=model),
        ):
            root = Path(path)
            d.save(root / "immediate-187101.json.gz", {"weights": "example"})
            opts = {
                "out": root / "out",
                "root": root,
                "seeds": [187101],
                "design": SMALL,
            }
            f = d.study(**opts)[187101]
            d.study(**opts, audit=True)
            d.study(**opts, reproduce=True)
            d.study(**opts, extend=True)
            d.study(**opts, extend=True, audit=True)
            stats = d.summarize(dict.fromkeys(d.r.SEEDS, f), repeats=8)
            self.assertEqual(stats["units"], 6)
            self.assertEqual(
                stats["estimates"][d.PRIMARY]["mean"], f[d.PRIMARY].tolist()
            )
            src = opts["out"] / "187101.json.gz"
            saved = d.load(src)
            saved["records"]["flow.stride.intact.0.5"][0]["counts"][1][0] += 1
            d.save(src, saved)
            with self.assertRaises(ValueError):
                d.study(**opts, extend=True, audit=True)
            with self.assertRaises(ValueError):
                d.study(**opts, audit=True)
            with self.assertRaises(ValueError):
                d.study(**opts, audit=True, resume=True)
            d.save(root / "immediate-187101.json.gz", {"weights": "changed"})
            with self.assertRaises(ValueError):
                d.study(**opts, audit=True)

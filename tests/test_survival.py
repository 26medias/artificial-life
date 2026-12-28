import unittest
from itertools import product

import torch

from alife.analysis.survival import hindsight


class Hindsight(unittest.TestCase):
    def test_every_continuation_of_every_path(self):
        # Three living states. A meal that buys time in one can kill in another.
        body = torch.tensor([[1, -1, 2], [-1, 0, 0], [1, 1, -1]])
        # Only the final menu leaves state two without a viable action.
        menus = torch.tensor([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 0, 1]]).bool()
        legal = [row.nonzero().flatten().tolist() for row in menus]

        def trace(seed, actions):
            path = [seed]
            for a in actions:
                s = path[-1]
                path.append(int(body[s, a]) if s != -1 else -1)
            return path

        def best(s, t):
            return max(
                sum(q >= 0 for q in trace(s, a)[1:]) for a in product(*legal[t:])
            )

        paths = []
        acts = []
        expected = []
        for start in (-1, 0, 1, 2):
            for decisions in product(*legal):
                p = trace(start, decisions)
                paths.append(p)
                acts.append(decisions)
                expected.append([best(p[t], t) for t in range(len(decisions))])
        p = torch.tensor(paths).T
        action = torch.tensor(acts).T
        actual = hindsight(
            body, menus[:, None, :].expand(-1, len(paths), -1), p, action
        )
        self.assertEqual(actual.possible.T.tolist(), expected)
        self.assertTrue(
            torch.equal(actual.chosen[:-1], actual.possible[1:] + (p[1:-1] >= 0))
        )
        self.assertTrue(torch.equal(actual.chosen[-1], (p[-1] >= 0).long()))
        self.assertTrue(
            torch.equal(actual.avoidable, (actual.possible > 0) & (p[1:] == -1))
        )
        self.assertTrue((actual.lost[~actual.avoidable] > 0).any())
        self.assertTrue((actual.lost[actual.avoidable] > 0).all())

    def test_single_life_and_extra_slot_axis(self):
        table = torch.tensor([[0, -1]])
        choices = torch.tensor([0, 1, 0])
        path = torch.tensor([0, 0, -1, -1])
        menus = torch.ones(3, 2, dtype=torch.bool)
        case = hindsight(table, menus, path, choices)
        self.assertEqual(case.lost.tolist(), [0, 2, 0])
        batch = hindsight(
            table,
            menus[:, None, None].expand(-1, 4, 3, -1),
            path[:, None, None].expand(-1, 4, 3),
            choices[:, None, None].expand(-1, 4, 3),
        )
        torch.testing.assert_close(
            batch.lost, case.lost[:, None, None].expand(-1, 4, 3)
        )

    def test_illegal_meals_and_resurrection(self):
        table = torch.tensor([[0, -1]])
        menus = torch.tensor([[True, False], [True, True]])
        act = torch.tensor([0, 1])
        path = torch.tensor([0, 0, -1])
        for bad in (
            (table + 2, menus, path, act),
            (table, menus, path[:-1], act),
            (table, menus, path, act.float()),
            (table, menus, torch.tensor([0, -1, 0]), act),
            (table, menus, torch.tensor([-1, 0, -1]), act),
            (table, menus, path, act + 1),
            (table, menus.flip(-1), path, act),
            (table, torch.zeros_like(menus), path, act),
        ):
            with self.assertRaises(ValueError):
                hindsight(*bad)

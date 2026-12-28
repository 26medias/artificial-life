import unittest

import torch

from alife.core import Genome, RandomStream, Trait
from alife.core.generations import (
    binary_offspring,
    choose_parents,
    offspring,
    paired_parents,
)


class GenerationTests(unittest.TestCase):
    def test_zero_weight_and_boundary(self):
        resource = torch.tensor([[0.0, 1.0, 0.0, 1.0], [2.0, 0.0, 0.0, 0.0]])
        q = torch.tensor([[0.0, 0.499, 0.500, 0.999], [0.6, 0.8, 0.3, 0.1]])
        torch.testing.assert_close(
            choose_parents(resource, q), torch.tensor([[1, 1, 3, 3], [0, 0, 0, 0]])
        )
        twin = torch.tensor([[True, False], [False, True]])
        torch.testing.assert_close(
            paired_parents(resource, q.roll(1, 1), twin),
            torch.tensor([[3, 3, 1, 3], [0, 0, 0, 0]]),
        )

    def test_heritable_channels_and_reset(self):
        genome = Genome(label=Trait(0, shape=(2,)), body=Trait(0, mutation=0.1))
        label = torch.arange(16.0).view(2, 4, 2)
        genes = {"label": label, "body": label[..., 0]}
        w = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

        def hatch():
            return offspring(
                genes, genome, w, rng=RandomStream(162, "cpu"), shared_parent=1.0
            )

        children, parents = hatch()
        torch.testing.assert_close(parents, torch.tensor([[1] * 4, [3] * 4]))
        torch.testing.assert_close(
            children["label"], label[[0, 1], [1, 3]].unsqueeze(1).expand_as(label)
        )
        self.assertFalse(torch.equal(children["body"][:, 0], children["body"][:, 1]))
        torch.testing.assert_close(hatch(), (children, parents))
        torch.testing.assert_close(genes["label"], torch.arange(16.0).view(2, 4, 2))

    def test_binary_marginal_matches_parent_lottery(self):
        w = torch.tensor([[0.5, 1.0, 1.5, 0.0], [1.0, 2.0, 2.0, 1.0]])
        rng = RandomStream(937, "cpu")
        q = rng.uniform(2, 1024)
        paired = rng.uniform(2, 512) < 0.35
        fraction = w[:, :2].sum(1) / w.sum(1)
        exact = paired_parents(w, q, paired) < 2
        self.assertTrue(torch.equal(exact, binary_offspring(fraction, q, paired)))

    def test_invalid_lottery(self):
        a = torch.ones(1, 4)
        for weights, draws in (
            (a * 0, a * 0.5),
            (-a, a * 0),
            (a, a),
            (a, a * -1),
            (a * torch.inf, a * 0.2),
        ):
            with self.assertRaises(ValueError):
                choose_parents(weights, draws)
        with self.assertRaises(ValueError):
            paired_parents(a, a[:, :3] * 0, a.bool())

    def test_weighted_sampling_and_sibling_fraction(self):
        rng = RandomStream(97, "cpu")
        weights = torch.tensor([[0.1, 0.9], [0.5, 0.5]])
        draws = rng.uniform(2, 50000)
        shared = rng.uniform(2, 25000) < 0.4
        selected = paired_parents(weights, draws, shared)
        self.assertTrue((selected[:, 0::2][shared] == selected[:, 1::2][shared]).all())
        torch.testing.assert_close(
            selected.float().mean(1), weights[:, 1], rtol=0, atol=0.01
        )
        equality = (selected[1, ::2] == selected[1, 1::2]).float().mean()
        self.assertAlmostEqual(float(equality), 0.7, delta=0.015)


if __name__ == "__main__":
    unittest.main()

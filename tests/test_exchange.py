import unittest

import torch

from alife.spatial import Box
from alife.spatial.exchange import contacts, settle


class ExchangeTests(unittest.TestCase):
    def test_crossing_at_speed_wrap_and_mask(self):
        box = Box((4.0, 5.0), True)
        x = torch.tensor([[[0.2, 1], [3.8, 1], [0.2, 1], [1.2, 1]]])
        v = torch.tensor([[[-0.5, 0], [0.5, 0], [0.0, 0.0], [0.1, 0]]])
        eligible = torch.tensor([[True, True, False, True]])
        touched = contacts(
            box, x, v, torch.full_like(eligible, 0.04, dtype=torch.float32), eligible
        )
        self.assertEqual(torch.nonzero(touched).tolist(), [[0, 0, 1], [0, 1, 0]])

    def test_competing_requests_cannot_overspend_or_reuse_incoming_energy(self):
        touch = torch.tensor(
            [[[False, True, True], [True, False, False], [True, False, False]]]
        )
        # A has .6, offers .4 across two neighbors, and faces withdrawals of
        # .2 and .6. B has nothing but will receive .2 in this same tick.
        energy = torch.tensor([[0.6, 0.0, 0.3]])
        give = torch.tensor([[0.4, 0.5, 0.1]])
        take = torch.tensor([[0.0, 0.2, 0.6]])
        x = settle(touch, energy, give, take)
        torch.testing.assert_close(x.paid(), torch.tensor([[0.6, 0.0, 0.1]]))
        torch.testing.assert_close(x.received(), torch.tensor([[0.1, 0.2, 0.4]]))
        torch.testing.assert_close(x.offered[:, 0], torch.tensor([[0.0, 0.1, 0.1]]))
        torch.testing.assert_close(x.extracted[:, 0], torch.tensor([[0.0, 0.1, 0.3]]))
        colors = x.tactile(torch.eye(3).unsqueeze(0))
        torch.testing.assert_close(
            colors, torch.tensor([[[0, 2 / 7, 5 / 7], [1.0, 0, 0], [1.0, 0, 0]]])
        )

    def test_no_contact_no_exchange(self):
        none = torch.zeros((1, 2, 2), dtype=torch.bool)
        want = torch.ones((1, 2), requires_grad=True)
        move = settle(none, want, want, want)
        self.assertFalse(move.received().any())
        self.assertFalse(move.tactile(torch.ones(1, 2, 2)).any())
        move.paid().sum().backward()
        self.assertTrue(want.grad.isfinite().all())

    def test_permutation_invariance_and_independent_bounded_accounts(self):
        rng = torch.Generator().manual_seed(271)
        n = 16
        touch = torch.rand(17, n, n, generator=rng) > 0.8
        touch = (touch | touch.mT) & ~torch.eye(n, dtype=torch.bool)
        args = torch.rand(3, 17, n, generator=rng)
        x = settle(touch, *args)
        self.assertTrue((x.paid() <= args[0] + 1e-6).all())
        torch.testing.assert_close(x.paid().sum(1), x.received().sum(1))
        p = torch.randperm(n, generator=rng)
        other = settle(touch[:, p][:, :, p], *args[:, :, p])
        torch.testing.assert_close(other.extracted, x.extracted[:, p][:, :, p])
        torch.testing.assert_close(other.offered, x.offered[:, p][:, :, p])
        alone = settle(touch[6:7], *args[:, 6:7])
        torch.testing.assert_close(alone.received(), x.received()[6:7])


if __name__ == "__main__":
    unittest.main()

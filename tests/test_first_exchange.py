import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from alife.experiments import first_exchange as trial
from alife.experiments.exchange_learning import GROUP, build


class FirstTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = trial.Study(
            worlds=48, batches=1, search=48, window=4, first_seed=128933
        )
        cls.results = trial.collect(cls.cfg, 0, "cpu")

    def test_identify_only_single_unopposed_transfers(self):
        sim = build(slots=3)
        state = sim.start(5, seed=138)
        body = state.groups[GROUP].body
        body["position"][:] = torch.tensor([[1.0, 1.0], [1.2, 1.0], [2.0, 2.0]])
        body["position"][3, 2] = torch.tensor([1.4, 1.0])
        body["position"][4, 2] = torch.tensor([0.85, 1.0])
        current = sim(state).records[GROUP]
        commands = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )
        record = replace(
            current,
            actions={"pump": commands},
            events={"extracted": commands * 0.055},
            intents={"velocity": torch.zeros_like(body["position"])},
        )
        eligible, take, partner = trial.identify(
            sim.habitat.cfg, state.groups[GROUP], record
        )
        self.assertEqual(eligible.tolist(), [True, True, False, False, False])
        self.assertEqual(take.tolist(), [True, False, False, False, False])
        self.assertTrue(partner[:2, 1].all())

    def test_block_preserves_decisions_positions_and_every_other_body(self):
        sim = build(slots=self.cfg.slots)
        pairs = trial.discover(sim, self.cfg, 0)
        blocked = trial.block(sim, pairs)
        a, b = [s.groups[GROUP] for s in (pairs.after, blocked)]
        torch.testing.assert_close(a.memory, b.memory, atol=0, rtol=0)
        torch.testing.assert_close(
            a.body["position"], b.body["position"], atol=0, rtol=0
        )
        different = a.body["energy"] != b.body["energy"]
        self.assertTrue(different.sum(-1).eq(2).all())
        self.assertTrue(different[:, 0].all())
        self.assertTrue(different[pairs.measurements["partner"]].all())
        for branch, report in ((pairs.after, blocked), (blocked, pairs.after)):
            _, values = trial.continue_learning(self.cfg, sim, branch, report)
            name = "hidden" if branch is pairs.after else "reported"
            self.assertEqual(values, self.results["branches"][name])

    def test_same_report_matches_first_update_and_rejects_corruption(self):
        r = trial.verify(self.cfg, self.results)
        for a, b in (("natural", "reported"), ("hidden", "blocked")):
            torch.testing.assert_close(
                r[a + "_scene"][:, 0], r[b + "_scene"][:, 0], rtol=0, atol=0
            )
        self.assertTrue(r["took"].any())
        self.assertTrue((~r["took"]).any())
        self.assertGreater(
            float((r["natural_scene"][:, 0] - r["blocked_scene"][:, 0]).abs().max()), 0
        )
        for key in ("worlds", "ticks", "partner", "delta", "choices", "branches"):
            data = deepcopy(self.results)
            if key == "worlds":
                data[key][0] = data[key][1]
            if key == "ticks":
                data[key][0] = -1
            if key == "partner":
                data[key][0] = 0
            if key in ("delta", "choices"):
                data[key][0][0] += 1
            if key == "branches":
                data[key]["natural"]["probe"][0][0][0][0] += 0.05
            with self.assertRaises(ValueError):
                trial.verify(self.cfg, data)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_all_four_physical_and_sensory_branches_on_gpu(self):
        result = trial.collect(self.cfg, 0, "cuda")
        self.assertGreater(len(result["worlds"]), 0)
        trial.verify(self.cfg, result)

    def test_reject_exhaustion_and_unmatched_indices(self):
        with self.assertRaises(ValueError):
            replace(self.cfg, search=1800)
        with self.assertRaises(ValueError):
            self.cfg.seeds(-1)

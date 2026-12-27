import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from alife.core import Layout, RandomStream
from alife.experiments.adaptation import export, restore
from alife.experiments.retention import STORES, contrasts, exposure, probe, transplant
from alife.habitats.sampling import Trial, offered
from alife.learning.sampling import objective
from alife.neural.memory import Associations
from alife.neural.sites import SiteBrain, SiteSpec, budget


class AssociationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(521)
        self.layout = Layout(3, 2, torch.device("cpu"))
        self.keys = torch.eye(4).expand(3, 2, 4, 4)
        self.valid = self.layout.founders()

    def test_update_refreshes_and_evicts_by_last_write(self):
        memory = Associations(4, 1, 3)
        state = memory.initial(self.layout)
        for i, idx in enumerate([0, 1, 2, 0, 3]):
            state = memory.write(
                state, self.keys[..., idx, :], self.layout.full(i + 1, 1), self.valid
            )
        torch.testing.assert_close(state["keys"], self.keys[..., [3, 0, 2], :])
        self.assertEqual(state["effects"][1, 1].flatten().tolist(), [5, 4, 3])
        scores = memory(self.keys, state)[0, 1, :, 0]
        self.assertLess(scores[1], 1e-6)
        self.assertTrue(scores[0] > scores[2])
        self.assertFalse(memory.initial(self.layout)["occupied"].any())

    def test_per_individual_update_and_skipped_write(self):
        m = Associations(4, 1, 3, rate=0.25)
        state = m.initial(self.layout)
        for i in (0, 1):
            state = m.write(
                state, self.keys[..., i, :], self.layout.full(i, 1), self.valid
            )
        prev = {k: v.clone() for k, v in state.items()}
        cue = self.keys[..., 0, :].clone()
        cue[0] = self.keys[0, ..., 1, :]
        cue[1] = self.keys[1, ..., 3, :]
        cue[2] = F.normalize(cue[2] + 0.1 * self.keys[2, ..., 2, :], dim=-1)
        out = m.write(state, cue, self.layout.full(2, 1), self.layout.founders(1))
        torch.testing.assert_close(state, prev)
        for k in out:
            torch.testing.assert_close(out[k][:, 1], prev[k][:, 1])
        self.assertEqual(out["occupied"][:, 0].sum(-1).tolist(), [2, 3, 2])
        self.assertEqual(out["effects"][:, 0, 0, 0].tolist(), [1.25, 2.0, 0.5])
        torch.testing.assert_close(out["keys"][:, 0, 0].norm(dim=-1), torch.ones(3))
        self.assertGreater(out["keys"][2, 0, 0, 2], 0)

    def test_single_slot_and_limits(self):
        mem = Associations(4, 1, 1)
        x = mem.initial(self.layout)
        for i in range(4):
            x = mem.write(x, self.keys[..., i, :], self.layout.full(i, 1), self.valid)
            torch.testing.assert_close(x["keys"][..., 0, :], self.keys[..., i, :])
        for key in ("rate", "match"):
            for value in [0.0, 1.1]:
                with self.assertRaises(ValueError):
                    Associations(3, 2, 1, **{key: value})

    def test_only_memory_configuration_changes(self):
        base = SiteBrain(SiteSpec())
        for config in STORES.values():
            new = transplant(base, config)
            self.assertEqual(
                budget(base.spec)["parameters"], budget(new.spec)["parameters"]
            )
            torch.testing.assert_close(
                dict(new.named_parameters()),
                dict(base.named_parameters()),
                rtol=0,
                atol=0,
            )
        with self.assertRaises(ValueError):
            transplant(SiteBrain(SiteSpec(modular=False)), STORES["recent5"])

    def test_gradients_save_and_fresh_state(self):
        spec = replace(SiteSpec(), merge_threshold=0.8, merge_rate=0.25)
        brain = SiteBrain(spec)
        samples = offered(Trial(steps=9), self.layout, RandomStream(135, "cpu"))
        loss, _ = objective(brain, samples, torch.rand(9, 3, 2), anchor=0.5)
        loss.backward()
        for name, p in brain.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json.gz"
            export(path, brain, {})
            twin, _ = restore(path)
        self.assertEqual(twin.spec, spec)
        torch.testing.assert_close(twin.state_dict(), brain.state_dict())
        self.assertFalse(twin.initial(self.layout, {})["occupied"].any())

    def test_pairs_only_differ_in_assigned_outcome(self):
        data = exposure(32, 6, 0.09, 3, "cpu")
        torch.testing.assert_close(data.frames[:, :, 0], data.frames[:, :, 1])
        torch.testing.assert_close(data.test[:, 0], data.test[:, 1])
        torch.testing.assert_close(data.outcomes[1:, :, 0], data.outcomes[1:, :, 1])
        self.assertFalse((data.outcomes[0, :, 0] == data.outcomes[0, :, 1]).any())
        shuffled = replace(data, outcomes=data.outcomes.flip(2))
        brain = transplant(SiteBrain(SiteSpec()), STORES["merge5"])
        a = probe(brain, data)
        b = probe(brain, shuffled)
        for k in a:
            torch.testing.assert_close(a[k], -b[k])
        self.assertFalse(probe(brain, data, intervention="reset")["choice/64"].any())

    def test_exact_long_gap_and_reversal(self):
        data = exposure(32, 6, 0, 64, "cpu")
        fixed = exposure(32, 6, 0, None, "cpu")
        brain = SiteBrain(SiteSpec())
        # Force all distractors to have the opposite embedding. Random
        # encoders can make a distractor indistinguishable from the target.
        with torch.no_grad():
            brain.encoder[0].bias.zero_()
            brain.encoder[0].weight.copy_(torch.eye(12, 6))
        frames, test = data.frames.clone(), data.test.clone()
        frames[0, ..., 0, :] = 1.0
        frames[1:, ..., 0, :] = -1.0
        test[..., 0, :] = 1.0
        data = replace(data, frames=frames, test=test)
        short = probe(brain, data)
        self.assertFalse(short["recall/64"].any())
        for name in ("sharp80", "merge80"):
            long = transplant(brain, STORES[name])
            torch.testing.assert_close(
                probe(long, data)["recall/64"], torch.full((32,), 1 / 1.1)
            )
        replace_fast = probe(transplant(brain, STORES["merge16"]), fixed, reverse=True)
        replace_slow = probe(transplant(brain, STORES["slow16"]), fixed, reverse=True)
        self.assertLess(replace_fast["recall/1"].mean(), -0.85)
        self.assertGreater(replace_slow["recall/1"].mean(), 0.4)
        self.assertLess(replace_slow["recall/4"].mean(), 0.0)

    def test_paired_uncertainty(self):
        a = {"key": torch.tensor([-1.0, 1.0, -1.0, 1.0])}
        b = {"key": a["key"] + 0.1}
        self.assertAlmostEqual(contrasts(a, b)["key"]["change"], -0.1)
        self.assertAlmostEqual(contrasts(a, b)["key"]["paired_se"], 0)

import copy
import unittest
from dataclasses import replace

import torch

from alife.experiments import arbitration_memory as m

a = m.a
SEED = a.SEEDS[0]
DESIGN = replace(
    m.DEFAULT, lives=12, worlds=4, recipient=174021, single=174031, crowd=174041
)


class PrivateSignalTests(unittest.TestCase):
    @torch.inference_mode()
    def test_donors_change_only_the_gate(self):
        brain = a.create(SEED, "pool")
        sim = a.sparse(brain)
        one, _ = m.e.daylight(sim, a.SINGLE, 6, 174022)
        many, _ = m.e.daylight(a.crowded(brain), a.d.GROUP, 3, 174023)
        donor = many.groups[a.d.GROUP]
        old = one.groups[a.SINGLE]
        sources, count, ids = m.donors(old, donor, 6)
        self.assertGreaterEqual(count, 6)
        self.assertEqual(len(ids), 6)
        copied = m.transfer(one, sources["-+"])
        m.e.compare(one, copied, a.SINGLE)
        other = copied.groups[a.SINGLE]
        torch.testing.assert_close(
            other.memory["g.history"], old.memory["g.history"], atol=0, rtol=0
        )
        self.assertFalse(torch.equal(other.memory["g.pool"], old.memory["g.pool"]))
        torch.testing.assert_close(
            other.memory["g.pool"][0, 0],
            donor.memory["g.pool"][tuple(ids[0])],
            atol=0,
            rtol=0,
        )
        with self.assertRaises(ValueError):
            m.transfer(one, {"drive": old.memory["g.drive"]})
        with self.assertRaises(ValueError):
            m.donors(old, replace(donor, age=donor.age - 1), 6)

    @torch.inference_mode()
    def check(self, device):
        results = {}
        for mode in a.MODES:
            brain = a.create(SEED, mode).to(device)
            brain.gate.readout.weight.fill_(0.7)
            row = m.measure(brain, SEED, DESIGN)
            stats = m.inspect(row, mode, DESIGN)
            results[mode] = row
            self.assertGreater(stats["replay.both.absolute"][1], 0)
            if mode == "direct":
                self.assertEqual(sum(stats["replay.both.absolute"][3:]), 0)
                self.assertEqual(sum(stats["replay.pool.absolute"]), 0)
            else:
                self.assertGreater(stats["replay.pool.absolute"][5], 0)
            bad = copy.deepcopy(row)
            bad["scores"]["both.tv"][4] = 1.0
            with self.assertRaises(ValueError):
                m.inspect(bad, mode, DESIGN)
            bad = copy.deepcopy(row)
            bad["donors"][1] = bad["donors"][0]
            with self.assertRaises(ValueError):
                m.inspect(bad, mode, DESIGN)
        self.assertEqual(results["pool"]["day"], results["direct"]["day"])
        self.assertEqual(results["pool"]["donors"], results["direct"]["donors"])

    def test_private_state_replay(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA private state")
    def test_cuda_private_state_replay(self):
        self.check("cuda")

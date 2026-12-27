import unittest

import torch

from alife.core import Genome, Trait
from alife.experiments.mosaic import Testbed, mismatch, system
from alife.neural.sites import SiteBrain, SiteSpec


class ProbeTests(unittest.TestCase):
    @torch.no_grad()
    def test_probes_at_landing_sites(self):
        brain = SiteBrain(SiteSpec())
        for genome, drift in [
            (None, 0.55),
            (Genome(drift=Trait(0.55, shape=(1,))), 0.0),
        ]:
            sim = system(brain, "inertia", Testbed(), genome=genome, drift=drift)
            state = sim.start(9, seed=128)
            for _ in range(8):
                step = sim(state)
                self.assertFalse(mismatch(sim, state, step).any())
                state = step.state

    @torch.no_grad()
    def test_motor_does_not_consult_receptor_placement(self):
        brain = SiteBrain(SiteSpec())
        e = system(brain, "inertia", Testbed(), drift=0.55)
        a = e.start(7, seed=121)
        b = a.clone()
        b.groups["agents"].body["drift"] = torch.ones(7, 6, 1)
        spec = e.groups["agents"]
        flag = {"site": torch.randint(8, (7, 6))}
        commands = [spec.body(s.groups["agents"].body, flag, {}, None) for s in (a, b)]
        torch.testing.assert_close(*commands)


if __name__ == "__main__":
    unittest.main()

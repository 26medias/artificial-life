import unittest
from dataclasses import replace

import torch

from alife.core import FounderGenome
from alife.experiments.evaluate_origin import expose, factorial
from alife.experiments.field_memory import probe as prior_assay
from alife.experiments.origin import Design, founders
from alife.experiments.persistence import (
    INTERVENTIONS,
    TIMES,
    aggregate,
    measure,
    previous,
    probe,
    unpack,
)
from alife.habitats.signaling import GROUP, build, trace_field
from alife.spatial.transport import concentrations


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = Design(worlds=2, population=4, generations=5)
        self.cfg, self.brain, self.genome = self.spec.setup("isolation")
        self.genes = founders(self.spec, "isolation", 544003)

    def test_truncation_and_rescaling(self):
        k = self.cfg.kernel()
        release = torch.rand(1, 7, 2, 2).expand(len(k), -1, -1, -1)
        for i in range(1, len(k) + 1):
            y = release[:i]
            torch.testing.assert_close(concentrations(k, y, horizon=1), k[0] @ y[-1])
            torch.testing.assert_close(
                concentrations(k, y, horizon=1, preserve_constant=True),
                concentrations(k, y),
            )
        pulse = torch.zeros_like(release).contiguous()
        pulse[0] = 1
        self.assertTrue(concentrations(k, pulse).gt(0).all())
        self.assertFalse(concentrations(k, pulse, horizon=3).any())
        far = replace(self.cfg, distance=3).kernel()
        with self.assertRaises(ValueError):
            concentrations(far, release, horizon=1, preserve_constant=True)
        with self.assertRaises(ValueError):
            concentrations(k, release, horizon=0)

    def test_endpoints_and_damage(self):
        codes = probe(self.brain, self.cfg, self.genes, chunk=1)
        previous(codes, prior_assay(self.brain, self.cfg, self.genes))
        d = measure(codes)
        arms = [{"seed": 31, "arm": arm, **d} for arm in ("mixed", "siblings")]
        self.assertEqual(aggregate(arms)["matched"]["differences"], d["primary"])
        codes[0, 2, 1, 0] ^= 4
        with self.assertRaises(ValueError):
            unpack(codes)

    def test_direct_exchange_of_full_spatial_fields(self):
        cfg = self.cfg
        genes = expose(self.genes)
        n = self.spec.worlds * self.spec.population // 2
        plan = factorial(n)
        tests, _ = unpack(probe(self.brain, cfg, self.genes))
        sim = build(cfg, self.brain, genome=FounderGenome(self.genome, genes))
        s = sim.start(plan.layout.worlds)
        p = s.groups[GROUP].body["position"]
        s.fields.update(vars(plan))
        s.fields["substrate"] = cfg.grid.deposit(
            torch.zeros_like(s.fields["substrate"]),
            p,
            plan.first.unsqueeze(-1),
            linear=False,
        )
        grid = cfg.grid
        for t in range(cfg.decision):
            step = sim(s)
            prior = grid.diffuse(s.fields["chemical"], cfg.rate, cfg.decay)
            s = step.state
            last = trace_field(
                cfg,
                torch.zeros_like(prior),
                p,
                step.records[GROUP].events["release"],
                torch.eye(2),
            )
            torch.testing.assert_close(prior + last, s.fields["chemical"])
            if t + 1 not in TIMES:
                continue
            pop = s.groups[GROUP]
            private = pop.memory["activity"]
            for mask, key in enumerate(INTERVENTIONS):

                def donor(value, flag, mask=mask):
                    return value.roll(len(value) // 2, 0) if mask & flag else value

                variant = replace(
                    s,
                    fields={**s.fields, "chemical": donor(prior, 1) + donor(last, 2)},
                    groups={
                        GROUP: replace(pop, memory={"activity": donor(private, 4)})
                    },
                )
                for _ in range(t + 1, cfg.steps):
                    final = sim(variant)
                    variant = final.state
                benefit = final.records[GROUP].events["touch"][..., 0].bool()
                actual = (benefit & plan.first.ne(0)).any(1)
                expected = tests[key][:, TIMES.index(t + 1)].transpose(0, 1).flatten()
                self.assertTrue(torch.equal(actual, expected), (t + 1, key))

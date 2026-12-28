import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Engine, Organism, RandomStream
from alife.experiments import chains
from alife.experiments import observation as obs
from alife.experiments.evaluate_chains import score
from alife.habitats.sampling import Sampler
from alife.habitats.shared_patch import RESIDENT, VISITOR, Receptors, Stores, ports


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.design = chains.Design(pairs=14, length=5, cut=3)

    def test_all_sequences_round_trip_between_actions_and_compact_records(self):
        indices = torch.arange(2**16)
        actions = chains.decode(indices)
        torch.testing.assert_close(chains.encode(actions), indices)
        self.assertEqual(actions[6].tolist(), [2, 1, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            chains.decode([2**16])
        with self.assertRaises(ValueError):
            chains.encode(actions[:1] + 4)

    def test_every_new_watcher_has_shared_inputs_across_the_pair(self):
        p = chains.Pairs(self.design, 0, "cpu")
        w = self.design.pairs
        for j in range(2):
            f, u = p.encounter(j)
            self.assertEqual("rich" in f, j == 0)
            for k in ("order", "image", "stock"):
                torch.testing.assert_close(f[k][:w], f[k][w:])
            torch.testing.assert_close(u[:, :w], u[:, w:])
            self.assertTrue(f["stock"].eq(1).all())
        self.assertTrue((p.benefit[:w] ^ p.benefit[w:]).all())
        mixed = chains.schedule("mixed", 5, 3)
        self.assertEqual(
            mixed,
            [
                ("field", obs.SEEDS[-1]),
                ("hybrid", obs.SEEDS[0]),
                ("recurrent", obs.SEEDS[1]),
            ],
        )

    @torch.inference_mode()
    def compare(self, device):
        pairs = chains.Pairs(self.design, 0, device)
        cfg = pairs.patch
        w = 2 * self.design.pairs
        actor = obs.resident(obs.ROOT, 401, device)[0]
        memory = None
        for j in range(3):
            fields, _ = pairs.encounter(j)
            watcher = obs.create(obs.METHODS[j], 5032 + j, cfg, device)
            own = "blank" if j == 1 else "full"
            hidden = "blank" if j == 2 else "full"
            sim = Engine(
                Stores(cfg, neutral=j > 0),
                {
                    RESIDENT: Organism(
                        1, Receptors(cfg, own, amount=j > 0), actor, Sampler()
                    ),
                    VISITOR: Organism(1, Receptors(cfg, hidden), watcher, Sampler()),
                },
                debug=True,
            ).to(device)
            state = sim.start(w, seed=1749 + j)
            start = state.groups[RESIDENT]
            if memory is None:
                memory = start.memory
            state = replace(
                state,
                fields=fields,
                groups={**state.groups, RESIDENT: replace(start, memory=memory)},
            )
            draws = torch.stack(
                [
                    torch.cat(
                        [
                            RandomStream(
                                state.seed,
                                state.device,
                                "step",
                                str(t),
                                "populations",
                                key,
                                "controller",
                            ).uniform(w, 1)
                            for key in (RESIDENT, VISITOR)
                        ],
                        1,
                    )
                    for t in range(cfg.access + 1)
                ]
            )
            new, choices, distribution = chains.visit(
                cfg,
                fields,
                draws,
                actor,
                memory,
                watcher,
                founder=j == 0,
                mask_own=j == 1,
                mask_view=j == 2,
            )
            for t in range(cfg.access + 1):
                event = sim(state)
                r = event.records[RESIDENT]
                v = event.records[VISITOR]
                self.assertFalse(v.observations["feedback"].any())
                self.assertEqual(set(v.observations), {"sites", "feedback"})
                if t < cfg.access:
                    order = ports(fields, t, RESIDENT)
                    target = order.gather(-1, r.actions["site"].unsqueeze(-1))
                    torch.testing.assert_close(target[..., 0], choices[..., t])
                    self.assertTrue(r.events["intake"].eq(cfg.portion).all())
                    if j > 0:
                        self.assertFalse(r.events["net"].any())
                        self.assertFalse(r.observations["feedback"].any())
                    if t == 0:
                        torch.testing.assert_close(
                            distribution.gather(-1, order),
                            r.signals["logits"].softmax(-1),
                        )
                state = event.state
            torch.testing.assert_close(state.groups[VISITOR].memory, new)
            actor, memory = watcher, new

    def test_decisions_match_engine_across_a_change_of_individual(self):
        self.compare("cpu")

    def test_decisions_match_engine_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare("cuda")

    @torch.inference_mode()
    def test_no_reappearance_and_equal_actions_after_a_break(self):
        cfg = self.design
        pairs = chains.Pairs(cfg, 0, "cpu")
        first = obs.resident(obs.ROOT, 401, "cpu")[0]
        net = obs.restore_observer(
            Path("results/observation/policies/field-143011.json.gz"), "field", 143011
        )[0]
        actors = [net] * cfg.length
        data = {"rich": pairs.benefit[: cfg.pairs, 0].tolist(), "runs": {}}
        for k in chains.CONDITIONS:
            x, p = chains.sequence(pairs, first, actors, k)
            data["runs"][k] = chains.archive(cfg, x, p)
        stats = score(cfg, data)
        self.assertAlmostEqual(stats["broken"]["probability"][-1], 0.5, places=6)
        self.assertEqual(stats["broken"]["different"][cfg.cut :], [0.0] * 3)
        for key in ("broken", "first", "final"):
            bad = deepcopy(data)
            if key == "broken":
                bad["runs"]["broken"]["meals"][-1][0][1] ^= 1
            elif key == "first":
                bad["runs"]["hidden"]["first"][1] = 0.25
            else:
                bad["runs"]["intact"]["final"][0] = 1.1
            with self.assertRaises(ValueError):
                score(cfg, bad)

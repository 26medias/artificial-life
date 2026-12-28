import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import residents as r
from alife.learning.populations import collect
from alife.learning.windows import Windows

P = r.Protocol(
    r.c.Population(2, 4), steps=6, fit=r.Fit(batches=2, worlds=3, reconstruct=0)
)
SEED = r.SEEDS[0]


class Residents(unittest.TestCase):
    def test_a_body_can_be_visible_dark_or_transparent(self):
        brain, _ = r.create(SEED, "visible", P)
        cfg = replace(r.c.BASE, surfaces=1)
        engine = r.build(brain, "visible", P, cfg)
        state = engine.start(1, seed=124)
        body = state.groups[r.GROUP].body
        body["position"][0, :2] = torch.tensor([[2.0, 2.0], [2.5, 2.0]])
        body["material"].fill_(0.3)
        state.fields["surfaces.position"][0, 0] = torch.tensor([3.0, 2.0])
        state.fields["surfaces.material"].fill_(0.8)
        state.fields["surfaces.active"].fill_(True)
        for mode, expected in (("visible", 0.3), ("dark", 0.0), ("transparent", 0.8)):
            eye = r.CommunityEye(cfg, bodies=mode)
            before = state.tensors(clone=True)
            obs = eye(state, r.GROUP, None)
            self.assertEqual(
                set(obs), {"spectrum", "last_touch", "feedback", "velocity", "fatigue"}
            )
            torch.testing.assert_close(
                obs["spectrum"][0, 0, 0], torch.full((6,), expected)
            )
            torch.testing.assert_close(state.tensors(), before, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            r.CommunityEye(cfg, bodies="labels")

    def test_learning_target_cannot_refer_to_a_previous_occupant(self):
        touch = torch.zeros(6, 1, 1, 2)
        touch[0, 0, 0, 0] = touch[1, 0, 0, 1] = 1
        awake = torch.ones_like(touch[..., 0], dtype=torch.bool)
        cont = awake.clone()
        secretion = torch.zeros(6, 1, 1, 4)
        self.assertGreater(r.recent(touch, awake, cont, secretion), 0)
        cont[1] = False
        self.assertEqual(r.recent(touch, awake, cont, secretion), 0)
        touch[2, 0, 0, 0] = 1
        self.assertGreater(r.recent(touch, awake, cont, secretion), 0)

    def test_life_boundaries_and_private_memory_when_turnover_is_fast(self):
        brain, _ = r.create(SEED, "visible", P)
        cfg = replace(
            r.c.BASE,
            life=replace(
                r.c.BASE.life, lifespan=2, mature=1, birth_at=1.5, transfer=0.5
            ),
        )
        engine = r.build(brain, "visible", P, cfg)
        sample, draws = Windows(engine, 3, 5, 13)(0)
        lives = collect(
            engine,
            sample.state,
            r.GROUP,
            5,
            draws=draws,
            signals=r.SIGNALS,
            events=r.EVENTS,
        )
        self.assertTrue(lives.newborn.any())
        self.assertTrue(lives.died.any())
        torch.testing.assert_close(lives.continues, lives.active & ~lives.died)
        self.assertTrue(lives.signals["updated"][1:][lives.newborn[:-1]].all())
        loss, stats = r.objective(lives)
        self.assertTrue(all(v.isfinite() for v in stats.values()))
        loss.backward()
        self.assertIsNone(next(brain.codec.parameters()).grad)
        self.assertGreater(brain.decoder[0].weight.grad.abs().sum(), 0)
        self.assertGreater(brain.regulator.network[0].weight.grad.abs().sum(), 0)

    def test_same_initialization_and_validated_metadata(self):
        actors = [r.create(SEED, mode, P)[0] for mode in r.OPTICS]
        fresh, meta = r.create(SEED, "fresh", P)
        self.assertIsNone(meta["previous"])
        self.assertEqual(r.optics("fresh"), "visible")
        torch.testing.assert_close(
            actors[0].codec.state_dict(), fresh.codec.state_dict(), atol=0, rtol=0
        )
        self.assertFalse(
            torch.equal(actors[0].decoder[0].weight, fresh.decoder[0].weight)
        )
        for other in actors[1:]:
            torch.testing.assert_close(
                actors[0].state_dict(), other.state_dict(), atol=0, rtol=0
            )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for audit in (False, True):
                r.study(
                    root, seeds=(SEED,), modes=("visible",), protocol=P, audit=audit
                )
            record = r.load(root / f"visible-{SEED}.json.gz")
            self.assertEqual(record["curve"][-1]["batch"], P.fit.batches)
            with self.assertRaises(ValueError):
                r.validate(record, SEED, "dark", P)
            with self.assertRaises(ValueError):
                r.validate(record, SEED, "visible", replace(P, steps=7))

    def test_graph_replays_fresh_worlds_and_matches_eager_training(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        protocol = replace(P, fit=replace(P.fit, batches=7))

        def fit(graph):
            return r.train(
                SEED, "visible", "cuda", protocol=protocol, graph=graph, every=1
            )

        eager, captured = fit(False), fit(True)
        for a, b in zip(eager["curve"], captured["curve"], strict=True):
            self.assertEqual(a["gain"], b["gain"])
            self.assertEqual(a["harm"], b["harm"])
            self.assertEqual(a["effort"], b["effort"])
            self.assertAlmostEqual(a["gradient"], b["gradient"], places=5)
        models = [r.validate(x, SEED, "visible", protocol) for x in (eager, captured)]
        torch.testing.assert_close(
            *[m.state_dict() for m in models], atol=3e-6, rtol=3e-5
        )

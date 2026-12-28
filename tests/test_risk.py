import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.core import Layout, RandomStream
from alife.experiments import risk as r
from alife.habitats import risk
from alife.learning.risk import Course, Stimuli, batch, objective
from alife.neural.risk import AppraisedMotion, RiskSpec


def model(mode="buffered"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(197001)
        return AppraisedMotion(r.looming.create(197001), RiskSpec(), mode=mode)


class Contact(unittest.TestCase):
    def setUp(self):
        self.brain = model()
        self.course = Course(r.SCENE, r.LAW)
        self.layout = Layout(16, 1, torch.device("cpu"))
        self.data, self.draws = batch(r.SCENE, r.LAW, self.layout, 197001, 0)
        self.state = self.course.begin(self.brain, self.data)

    def test_no_trajectory_or_value_access_before_contact(self):
        fields = self.state.fields
        before = self.course.eye.observe(fields, self.state.body)
        self.assertEqual(
            set(before), {"spectrum", "feedback", "last_touch", "internal"}
        )
        self.assertEqual(before["spectrum"].shape, (16, 1, 64, 6))
        for key in ("positive", "plan.good"):
            fields[key] = ~fields[key]
        fields["surfaces.velocity"] = -fields["surfaces.velocity"]
        fields["contact_spectrum"] = torch.zeros_like(fields["contact_spectrum"])
        after = self.course.eye.observe(fields, self.state.body)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        self.assertGreaterEqual(float(self.state.body["reserves"][..., 0].min()), 8.0)
        with self.assertRaises(ValueError):
            risk.Eye(replace(r.SCENE, measure_speed=True), r.LAW)

    def test_contact_moves_both_stores_and_death_cannot_reverse(self):
        state = self.state
        fields = state.fields
        fields["surfaces.active"].zero_()
        fields["surfaces.active"][:, 0] = True
        fields["surfaces.position"][:, 0] = state.body["position"][:, 0]
        fields["positive"][:, 0] = False
        state.body["reserves"][:, 0] = torch.tensor([8.0, 18.0])
        state.body["reserves"][0, 0, 1] = 17.0
        forced = torch.zeros(self.layout.shape, dtype=torch.long)
        next_state, _, event = self.course.step(self.brain, state, forced=forced)
        self.assertTrue(event["food"].eq(14).all())
        self.assertTrue(event["damage"].eq(18).all())
        self.assertTrue(next_state.body["reserves"][..., 0].eq(21).all())
        self.assertFalse(next_state.alive[0])
        self.assertTrue(next_state.alive[1:].all())
        self.assertTrue(next_state.body["feedback"].eq(1).all())
        self.assertFalse(next_state.memory["occupied"].any())
        again, _, _ = self.course.step(self.brain, next_state, forced=forced)
        self.assertTrue(again.memory["occupied"][1:, :, 0].all())
        self.assertFalse(again.alive[0])
        self.assertEqual(int(again.body["reserves"][0, 0, 1]), 0)

    @torch.inference_mode()
    def test_general_engine_and_training_path_match_until_and_including_death(self):
        seed = 197003
        sim = risk.build(r.SCENE, r.LAW, self.brain, debug=True)
        engine = sim.start(self.layout.worlds, seed=seed)
        data = Stimuli(
            risk.plan(
                r.SCENE,
                r.LAW,
                self.layout,
                RandomStream(seed, "cpu", "initial", "habitat"),
            )
        )
        fast = self.course.begin(self.brain, data)
        group = sim.habitat.group
        for t in range(r.SCENE.steps):
            stream = RandomStream(
                seed, "cpu", "step", str(t), "populations", group, "controller"
            )
            active = fast.alive
            fast, d, event = self.course.step(
                self.brain, fast, draw=stream.uniform(*self.layout.shape)
            )
            result = sim(engine)
            engine = result.state
            record = result.records[group]
            self.assertTrue(torch.equal(fast.alive, engine.groups[group].alive))
            self.assertTrue(
                torch.equal(d.actions["motor"][active], record.actions["motor"][active])
            )
            for name, actual in event.items():
                self.assertTrue(
                    torch.equal(actual[active], record.events[name][active])
                )
            for name in ("levels", "logits", "attention"):
                torch.testing.assert_close(
                    d.signals[name][active],
                    record.signals[name][active],
                    atol=0,
                    rtol=0,
                )
        self.assertTrue((~fast.alive).any())

    def test_need_reaches_action_only_via_the_concentrations(self):
        obs = self.course.eye.observe(self.state.fields, self.state.body)
        mem = self.state.memory
        other = {**obs, "internal": 1 - obs["internal"]}
        original = self.brain.step(obs, mem)
        changed = self.brain.step(other, mem)
        self.assertFalse(
            torch.equal(original.signals["levels"], changed.signals["levels"])
        )
        fixed = self.brain.step(other, mem, levels=original.signals["levels"])
        self.assertTrue(
            torch.equal(original.signals["logits"], fixed.signals["logits"])
        )
        blind = model("unfelt")
        a, b = [blind.step(row, mem) for row in (obs, other)]
        self.assertTrue(torch.equal(a.signals["logits"], b.signals["logits"]))
        self.assertTrue(torch.equal(a.signals["levels"], b.signals["levels"]))

    def test_memory_routes_can_be_separated_without_erasing_the_store(self):
        obs = self.course.eye.observe(self.state.fields, self.state.body)
        obs["last_touch"][:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        obs["feedback"].fill_(1.0)
        obs["spectrum"][:] = obs["last_touch"].unsqueeze(-2)

        def run(condition):
            return self.brain.step(obs, self.state.memory, intervention=condition)

        both, none, actor, gland = map(
            run, ("intact", "no_recall", "no_gland_recall", "no_motor_recall")
        )
        self.assertTrue(torch.equal(actor.signals["levels"], none.signals["levels"]))
        self.assertTrue(torch.equal(gland.signals["levels"], both.signals["levels"]))
        self.assertFalse(torch.equal(gland.signals["levels"], none.signals["levels"]))
        self.assertFalse(torch.equal(actor.signals["logits"], none.signals["logits"]))
        self.assertTrue(torch.equal(both.memory["keys"], none.memory["keys"]))
        self.assertTrue(both.signals["recall"].gt(0).all())
        self.assertFalse(none.signals["recall"].any())

    def test_segment_boundary_preserves_draws_memory_and_reserve_accounting(self):
        def part(state, start, stop):
            return self.course.segment(
                self.brain,
                state,
                stop - start,
                draws=self.draws[start:stop],
                diagnostics=True,
            )

        end, all_ticks = part(self.state, 0, 24)
        mid, a = part(self.state, 0, 11)
        final, b = part(mid, 11, 24)
        for k, x in all_ticks.items():
            self.assertTrue(torch.equal(x, torch.cat((a[k], b[k]))))
        torch.testing.assert_close(end.memory, final.memory, atol=0, rtol=0)
        self.assertTrue(torch.equal(all_ticks["alive"][:-1], all_ticks["active"][1:]))
        loss, _ = objective(all_ticks, r.LAW, r.PILOT)
        loss.backward()
        self.assertGreater(float(self.brain.steer[0].weight.grad.abs().sum()), 0)
        self.assertGreater(
            float(self.brain.regulator.network[0].weight.grad.abs().sum()), 0
        )
        self.assertTrue(all(v.grad is None for v in self.brain.eye.parameters()))


class Archive(unittest.TestCase):
    def test_canonical_settings_and_frozen_eye_are_bound_to_the_weights(self):
        with (
            TemporaryDirectory() as path,
            patch.object(r.looming, "read", return_value=r.looming.create(197000)),
        ):
            root = Path(path)
            f = root / "history-159011.json.gz"
            f.write_bytes(b"example")
            opts = {
                "root": root,
                "cfg": replace(r.SCENE, steps=6),
                "fit": replace(r.PILOT, batches=2, worlds=4),
            }
            args = {"seeds": r.SEEDS[:1], "modes": ["buffered"], **opts}
            r.study(root, **args)
            r.study(root, **args, reproduce=True)
            r.study(root, **args, audit=True)
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.study(root, **args, audit=True)

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA differentiable visual survival"
    )
    def test_graph_replays_new_approaches_and_choices(self):
        with (
            TemporaryDirectory() as path,
            patch.object(r.looming, "read", return_value=r.looming.create(197000)),
        ):
            root = Path(path)
            (root / "history-159011.json.gz").write_bytes(b"camera")
            opts = {
                "root": root,
                "cfg": replace(r.SCENE, steps=10),
                "fit": replace(r.PILOT, batches=5, worlds=12),
                "device": "cuda",
            }
            a = r.train(r.SEEDS[0], "buffered", graph=True, **opts)
            b = r.train(r.SEEDS[0], "buffered", graph=False, **opts)
            self.assertEqual(a, b)

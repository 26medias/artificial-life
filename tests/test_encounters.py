import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.navigation import Fit, design, export, read
from alife.habitats.encounters import Passage, build, plan, swept
from alife.learning.encounters import (
    Course,
    NavigatorTrainer,
    Stimuli,
    batch,
    objective,
)
from alife.neural.navigation import Navigation, Navigator, budget

CPU = torch.device("cpu")


class ContactTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(152)
        self.layout = Layout(12, 1, CPU)
        self.cfg = Passage(steps=39)
        self.data, self.draw = batch(self.cfg, self.layout, 1443, 1)
        self.course = Course(self.cfg, CPU)

    def test_swept_contact_and_periodic_seam(self):
        rel = torch.tensor([[-0.4, 0.1], [0.0, 0.23], [3.7, 0.06], [-0.3, 0]])
        vel = torch.tensor([[0.8, 0.0], [0.0, 0.0], [0.4, 0.0], [-0.4, 0.0]])
        dist = swept(self.cfg.box, rel, vel).sqrt()
        torch.testing.assert_close(dist, torch.tensor([0.1, 0.23, 0.06, 0.30]))
        with self.assertRaises(ValueError):
            replace(self.cfg, fast=1.9)

    def test_rate_and_valence_do_not_change_vision(self):
        fields, body = self.course.initial(self.data)
        obs = self.course.eye.observe(fields, body)
        other = {k: v.clone() for k, v in fields.items()}
        other["positive"] = ~fields["positive"]
        other["contact_spectrum"].zero_()
        for k in other:
            if k.startswith("plan."):
                other[k].zero_()
        swapped = self.course.eye.observe(other, body)
        torch.testing.assert_close(obs, swapped, rtol=0, atol=0)
        self.assertEqual(
            set(obs),
            {
                "present",
                "proximity",
                "motion",
                "spectrum",
                "fatigue",
                "feedback",
                "last_touch",
                "velocity",
            },
        )
        self.assertFalse(obs["motion"][~obs["present"]].any())
        self.assertFalse(obs["spectrum"][~obs["present"]].any())

    def test_occluded_contact_geometry_is_not_in_the_image(self):
        fields, body = self.course.initial(self.data)
        body["position"].fill_(1.0)
        fields["surfaces.position"] = torch.tensor(
            [[1.34, 1.0], [1.75, 1.0], [2.0, 1.0], [2.2, 1.0]]
        ).expand(12, -1, -1)
        before = self.course.eye.observe(fields, body)
        changed = {k: v.clone() for k, v in fields.items()}
        changed["surfaces.material"][:, 1:] *= -1
        changed["surfaces.velocity"][:, 1:] += 0.5
        after = self.course.eye.observe(changed, body)
        torch.testing.assert_close(before, after)
        changed["surfaces.active"][:, 0] = False
        behind = self.course.eye.observe(changed, body)
        torch.testing.assert_close(
            behind["spectrum"][:, 0, 0], changed["surfaces.material"][:, 1]
        )

    def test_simultaneous_contacts_and_accounting(self):
        fields, body = self.course.initial(self.data)
        fields["surfaces.position"] = body["position"].expand(-1, 4, -1).clone()
        fields["surfaces.active"][:, 2:] = False
        fields["positive"][:, 0] = True
        fields["positive"][:, 1] = False
        motor = {"motor": self.layout.full(1, dtype=torch.long)}
        updated, fresh, event = self.course.advance(fields, body, motor, 0)
        self.assertTrue(event["touch"].eq(1).all())
        self.assertFalse(updated["surfaces.active"].any())
        torch.testing.assert_close(fresh["balance"], self.layout.full(-self.cfg.cost))
        torch.testing.assert_close(
            fresh["last_touch"][:, 0], fields["contact_spectrum"][:, :2].mean(1)
        )
        _, again, event = self.course.advance(updated, fresh, motor, 1)
        self.assertFalse(event["touch"].any())
        self.assertFalse(again["last_touch"].any())
        self.assertFalse(body["balance"].any())

    def test_releases_are_relative_to_position_and_inactive_slots_are_hidden(self):
        f, b = self.course.initial(self.data)
        f["surfaces.active"].zero_()
        motor = {"motor": self.layout.full(1, dtype=torch.long)}
        for t in range(self.cfg.period):
            self.assertFalse(self.course.eye.observe(f, b)["present"].any())
            f, b, _ = self.course.advance(f, b, motor, t)
        self.assertTrue(f["surfaces.active"][:, -1].all())
        self.assertFalse(f["surfaces.active"][:, :-1].any())
        delta = self.cfg.box.displacement(
            f["surfaces.position"][:, -1] - b["position"][:, 0]
        )
        torch.testing.assert_close(delta, f["plan.offset"][:, self.cfg.surfaces])

    def test_stationary_interceptions(self):
        cfg = replace(self.cfg, surfaces=1, period=16, steps=48, offset=0.0)
        course = Course(cfg, CPU)
        data, _ = batch(cfg, self.layout, 55, 0)
        fields, body = course.initial(data)
        total = 0
        for t in range(48):
            fields, body, event = course.advance(
                fields, body, {"motor": self.layout.zeros(dtype=torch.long)}, t
            )
            total += event["touch"].sum(-1)
        self.assertTrue(total.eq(3).all())


class NavigationTests(unittest.TestCase):
    @torch.no_grad()
    def test_engine_and_accelerated_course_match(self):
        for device in [CPU] + (
            [torch.device("cuda:0")] if torch.cuda.is_available() else []
        ):
            layout = Layout(8, 1, device)
            cfg = Passage(steps=29, period=8, reverse=True, inertia=0.35)
            for name in ("hybrid", "recurrent"):
                model = Navigator(design(name, cfg.channels, cfg.rays)).to(device)
                runtime = build(cfg, model, debug=True).to(device)
                seed = 645
                s = runtime.start(8, seed=seed)
                data = Stimuli(
                    plan(cfg, layout, RandomStream(seed, device, "initial", "habitat"))
                )
                draws = torch.stack(
                    [
                        RandomStream(
                            seed,
                            device,
                            "step",
                            str(i),
                            "populations",
                            "subject",
                            "controller",
                        ).uniform(*layout.shape)
                        for i in range(cfg.steps)
                    ]
                )
                c = Course(cfg, device)
                run = c.run(model, data, draws, diagnostics=True)
                f, b = c.initial(data)
                for t in range(cfg.steps):
                    st = runtime(s)
                    r = st.records["subject"]
                    torch.testing.assert_close(r.observations, c.eye.observe(f, b))
                    torch.testing.assert_close(r.actions["motor"], run.actions[t])
                    torch.testing.assert_close(r.events["touch"], run.contacts[t])
                    torch.testing.assert_close(r.events["net"], run.rewards[t])
                    for k, value in r.signals.items():
                        torch.testing.assert_close(value, run.signals[k][t])
                    f, b, _ = c.advance(f, b, r.actions, t)
                    s = st.state
                torch.testing.assert_close(run.memory, s.groups["subject"].memory)
                torch.testing.assert_close(run.body, s.groups["subject"].body)
                torch.testing.assert_close(run.rewards.sum(0), run.body["balance"])

    def test_gradients_and_save(self):
        torch.manual_seed(143)
        cfg = Passage(steps=24)
        course = Course(cfg, CPU)
        data, draws = batch(cfg, Layout(16, 1, CPU), 3981, 0)
        params = []
        for name in ("hybrid", "recurrent"):
            spec = design(name, 6, 32)
            model = Navigator(spec)
            params.append(budget(spec)["parameters"])
            run = course.run(model, data, draws)
            loss, _ = objective(run, anchor=0.2 if name == "hybrid" else 0)
            loss.backward()
            for k, p in model.named_parameters():
                self.assertIsNotNone(p.grad, k)
                self.assertTrue(p.grad.isfinite().all(), k)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.json.gz"
                export(path, model, {"method": name})
                other, info = read(path, rays=40)
            self.assertEqual(info["method"], name)
            torch.testing.assert_close(model.state_dict(), other.state_dict())
            self.assertEqual(other.rays.shape, (40, 2))
        self.assertLess(abs(params[0] - params[1]), 10)

    @torch.no_grad()
    def test_rotation_equivariance_and_blank_rays(self):
        cfg = Passage()
        layout = Layout(8, 1, CPU)
        model = Navigator(Navigation())
        data, _ = batch(cfg, layout, 439, 0)
        course = Course(cfg, CPU)
        obs = course.eye.observe(*course.initial(data))
        m = model.initial(layout, {})
        a = model.step(obs, m, {})
        rotated = dict(obs)
        for k in ("spectrum", "motion", "present", "proximity"):
            rotated[k] = obs[k].roll(8, 2)
        v = rotated["motion"]
        rotated["motion"] = torch.stack([-v[..., 1], v[..., 0]], -1)
        b = model.step(rotated, m, {})
        x, y = a.signals["logits"], b.signals["logits"]
        torch.testing.assert_close(x[..., 0], y[..., 0])
        torch.testing.assert_close(x[..., 1:].roll(2, -1), y[..., 1:])
        blank = model.step(obs, m, {}, intervention="no_vision")
        self.assertFalse(blank.signals["attention"].any())
        self.assertFalse(blank.signals["logits"][..., 1:].any())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_parity(self):
        cfg = Passage(steps=20)
        layout = Layout(16, 1, torch.device("cuda"))
        models = [Navigator(Navigation()).cuda() for _ in range(2)]
        models[1].load_state_dict(models[0].state_dict())
        trainers = [
            NavigatorTrainer(m, Fit(), Course(cfg, "cuda"), anchor=0.2, graph=bool(i))
            for i, m in enumerate(models)
        ]
        for step in range(6):
            values = [t.update(*batch(cfg, layout, 511, step), step) for t in trainers]
            torch.testing.assert_close(values[0], values[1])
            torch.testing.assert_close(models[0].state_dict(), models[1].state_dict())

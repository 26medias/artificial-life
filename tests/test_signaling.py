import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.signaling import Fit, export, read, train
from alife.habitats.signaling import GROUP, Patch, arrange, build
from alife.learning.signaling import ClearingCourse, Schedule, batch, objective
from alife.neural.traces import TraceBrain, TraceSpec

CPU = torch.device("cpu")


class DiffusionTrials(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.layout = Layout(32, 2, CPU)
        self.model = TraceBrain(TraceSpec())
        self.cfg = Patch()
        self.course = ClearingCourse(self.cfg, CPU)
        self.plan, self.draws = batch(self.cfg, self.layout, 1627, 0)

    @torch.no_grad()
    def test_engine_matches_accelerated_course(self):
        for distance, isolated in ((1, False), (3, False), (2, True)):
            seed = 694
            cfg = replace(self.cfg, distance=distance, isolated=isolated)
            setup = Schedule(
                **arrange(
                    cfg, self.layout, RandomStream(seed, CPU, "initial", "habitat")
                )
            )
            quantiles = torch.stack(
                [
                    RandomStream(
                        seed, CPU, "step", str(t), "populations", GROUP, "controller"
                    ).uniform(*self.layout.shape, 2)
                    for t in range(cfg.steps)
                ]
            )
            engine = build(cfg, self.model, debug=True)
            state = engine.start(self.layout.worlds, seed=seed)
            for key, value in vars(setup).items():
                torch.testing.assert_close(value, state.fields[key])
            measured = ClearingCourse(cfg, CPU).run(
                self.model, setup, quantiles, diagnostics=True
            )
            for t in range(cfg.steps):
                mass = state.fields["chemical"].sum((1, 2)).unflatten(-1, (2, 2))
                step = engine(state)
                state = step.state
                record = step.records[GROUP]
                amount = state.fields["chemical"].sum((1, 2)).unflatten(-1, (2, 2))
                torch.testing.assert_close(
                    amount, (mass + record.events["release"]) * (1 - cfg.decay)
                )
                for actual, approx in (
                    (record.observations, measured.measurements),
                    (record.actions, measured.decisions),
                    (record.events, measured.events),
                    (record.signals, measured.signals),
                ):
                    torch.testing.assert_close(
                        actual, {k: v[t] for k, v in approx.items()}
                    )
            final = state.groups[GROUP]
            torch.testing.assert_close(final.memory, measured.state)
            torch.testing.assert_close(
                {k: final.body[k] for k in measured.body}, measured.body
            )
            with self.assertRaises(ValueError):
                engine(state)

    @torch.no_grad()
    def test_no_hidden_assignment_in_neighbor_measurements(self):
        a, b = [
            self.course.run(
                self.model, plan, self.draws, isolated=True, diagnostics=True
            )
            for plan in (self.plan, replace(self.plan, effect=-self.plan.effect))
        ]
        neighbor = self.plan.first == 0
        self.assertTrue(neighbor.sum(-1).eq(1).all())
        self.assertEqual(
            set(a.measurements), {"sites", "center", "scent", "feedback", "last_touch"}
        )
        for group in ("measurements", "decisions", "signals"):
            for key, x in getattr(a, group).items():
                y = getattr(b, group)[key]
                torch.testing.assert_close(
                    x[:, neighbor], y[:, neighbor], rtol=0, atol=0
                )
                torch.testing.assert_close(x[0], y[0], rtol=0, atol=0)
        self.assertFalse(a.measurements["sites"][:-1].any())
        self.assertFalse(a.measurements["center"][1:].any())
        self.assertFalse(a.measurements["scent"][0].any())
        self.assertFalse(a.measurements["feedback"][:, neighbor].any())
        self.assertTrue(
            (a.events["touch"][-1] + b.events["touch"][-1])[neighbor].eq(1).all()
        )

    @torch.no_grad()
    def test_travel_time_and_replay(self):
        def f(**opts):
            return self.course.run(
                self.model, self.plan, self.draws, diagnostics=True, **opts
            )

        a = f()
        restored = f(donors=a.events["release"])
        for key in vars(a):
            torch.testing.assert_close(
                getattr(a, key), getattr(restored, key), rtol=0, atol=0
            )
        deposits = torch.zeros_like(a.events["release"])
        deposits[1, :, :, 0] = 1
        silent = torch.zeros_like(self.plan.first)
        b = f(donors=deposits, emit=silent)
        scent = b.measurements["scent"]
        self.assertFalse(scent[: self.cfg.distance + 1].any())
        self.assertTrue((scent[self.cfg.distance + 1, :, :, 0] > 0).all())
        self.assertFalse(scent[..., 1].any())
        self.assertFalse(b.events["release"].any())
        self.assertFalse(b.events["cost"].any())
        torch.testing.assert_close(b.body["balance"], b.events["net"].sum(0))
        with self.assertRaises(ValueError):
            f(donors=deposits, isolated=True)

    @torch.no_grad()
    def test_partner_switch_and_costs(self):
        other = TraceBrain(TraceSpec())
        a, b = [
            self.course.run(m, self.plan, self.draws, isolated=True)
            for m in (self.model, other)
        ]
        joint = self.course.run(
            self.model, self.plan, self.draws, partner=other, isolated=True
        )
        first = self.plan.first != 0
        for k, v in joint.decisions.items():
            torch.testing.assert_close(
                v, torch.where(first, a.decisions[k], b.decisions[k])
            )
        muted = self.course.run(self.model, self.plan, self.draws, emit=~first)
        self.assertFalse(muted.events["release"][:, first].any())
        torch.testing.assert_close(
            muted.events["cost"], muted.events["release"].sum(-1) * self.cfg.cost
        )
        self.assertTrue(muted.events["touch"].sum((0, 3)).eq(1 + first.int()).all())

    def test_update_export_and_no_gradient_through_emissions(self):
        run = self.course.run(self.model, self.plan, self.draws)
        self.assertFalse(run.events["release"].requires_grad)
        loss, stats = objective(
            run, self.plan, share=1.0, entropy=0.003, reconstruct=0.01
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(self.model.emit.weight.grad.norm()), 0)
        self.assertGreater(float(self.model.preference.weight.grad.norm()), 0)
        self.assertGreater(float(self.model.sense[0].weight.grad.norm()), 0)
        self.assertTrue(torch.isfinite(stats["return"]))
        personal = run.events["net"].sum(0) - self.plan.first * self.plan.effect
        torch.testing.assert_close(stats["return"], personal.mean())
        fitted, info = train(
            "shared-1-paid",
            109,
            Fit(batches=3, worlds=16),
            "cpu",
            every=2,
            verbose=False,
        )
        self.assertEqual([v["batch"] for v in info["curve"]], [2, 3])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.json.gz"
            export(path, fitted, info)
            new, metadata = read(path)
            self.assertEqual(metadata, info)
            torch.testing.assert_close(fitted.state_dict(), new.state_dict())

    def test_impossible_setup(self):
        for kw in ({"decision": 1}, {"rate": 0.26}, {"distance": 0}, {"cost": -1}):
            with self.assertRaises(ValueError):
                Patch(**kw)
        with self.assertRaises(ValueError):
            batch(self.cfg, Layout(4, 1, CPU), 1, 2)

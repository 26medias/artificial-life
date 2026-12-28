import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import Layout, RandomStream
from alife.experiments import observation as experiment
from alife.habitats.shared_patch import (
    ORDER,
    RESIDENT,
    VISITOR,
    Patch,
    arena,
    arrange,
    observe,
    ports,
    take,
)
from alife.learning.observation import Trial, batch, expose, meals, objective
from alife.neural.field_memory import FieldMemory, FieldSpec
from alife.neural.sites import FieldPolicy, SiteSpec


class FieldTests(unittest.TestCase):
    def test_permutation_variable_site_count_and_bounded_writes(self):
        layout = Layout(3, 2, torch.device("cpu"))
        net = FieldMemory(FieldSpec(7))
        m = net.initial(layout)
        x = RandomStream(240, "cpu").normal(*layout.shape, 9, 7)
        old, mem, stats = net(x, m)
        self.assertFalse(old.any())
        self.assertFalse(m.any())
        self.assertTrue((stats["field_write"].sum(-1) <= 1).all())
        y = x[:, :, :5]
        recalled, new, probe = net(y, mem)
        other, swapped, info = net(y.flip(-2), mem)
        torch.testing.assert_close(recalled, other.flip(-2))
        torch.testing.assert_close(new, swapped)
        torch.testing.assert_close(probe["field_write"], info["field_write"].flip(-1))
        self.assertTrue(recalled.abs().max() > 0)
        perm = x.clone()
        perm[0, 0] = 0
        _, changed, _ = net(perm, m)
        torch.testing.assert_close(mem[1:], changed[1:])
        torch.testing.assert_close(mem[0, 1], changed[0, 1])
        with self.assertRaises(ValueError):
            net(y[:, :, :0], mem)
        with self.assertRaises(ValueError):
            FieldSpec(7, retention=1.1)
        with self.assertRaises(ValueError):
            FieldPolicy(SiteSpec(features=6), FieldSpec(7))

    def test_silent_field_retains_only_residual_and_uses_no_absent_sample(self):
        layout = Layout(2, 1, torch.device("cpu"))
        mem = FieldMemory(FieldSpec(6, retention=0.8))
        m = mem.initial(layout) + 1
        samples = torch.randn(2, 1, 3, 6)
        mask = torch.zeros(samples.shape[:-1], dtype=torch.bool)
        samples[0, 0, 2] = float("nan")
        recall, new, s = mem(samples, m, present=mask)
        self.assertFalse(recall.any())
        self.assertFalse(s["field_write"].any())
        self.assertFalse(s["field_error"].any())
        torch.testing.assert_close(new, 0.8 * m)
        mask[:, :, 0] = True
        x, y, z = mem(samples, m, present=mask)
        a, b, c = mem(samples[:, :, :1], m)
        torch.testing.assert_close(x[:, :, :1], a)
        torch.testing.assert_close(y, b)
        torch.testing.assert_close(z["field_error"], c["field_error"])
        with self.assertRaises(ValueError):
            mem(samples, m, present=mask.float())


class ObservationTests(unittest.TestCase):
    def test_supply_consumption_independent_of_outcome_and_hidden_state(self):
        cfg = Patch(noise=0, access=5, wait=2)
        layout = Layout(16, 1, torch.device("cpu"))
        fields = arrange(cfg, layout, RandomStream(123, "cpu"))
        initial = fields["stock"]
        choice = layout.zeros(dtype=torch.long)
        for t in range(cfg.access):
            action = ports(fields, t, RESIDENT).argmin(-1)
            x, g = take(cfg, fields, t, action)
            y, h = take(cfg, fields, t, action, reverse=True)
            torch.testing.assert_close(g, h.flip(-1))
            torch.testing.assert_close(x, y)
            expected = (
                fields["stock"][:, :, 0] * (1 - cfg.renewal) + cfg.renewal - cfg.portion
            )
            torch.testing.assert_close(x[:, :, 0], expected)
            torch.testing.assert_close(x[:, :, 1:], initial[:, :, 1:])
            self.assertTrue(x.min() >= 0)
            fields = {**fields, "stock": x}
        zero = layout.zeros(2)
        a = observe(cfg, fields, cfg.access, VISITOR, zero)
        b = observe(cfg, {**fields, "rich": ~fields["rich"]}, cfg.access, VISITOR, zero)
        torch.testing.assert_close(a, b)
        self.assertEqual(set(a), {"sites", "feedback"})
        self.assertLess(a["sites"][..., -1].min(), 1)
        hidden = observe(cfg, fields, cfg.access, VISITOR, zero, visibility="blank")
        torch.testing.assert_close(hidden["sites"][..., -1], initial)
        torch.testing.assert_close(hidden["sites"][..., :-1], a["sites"][..., :-1])
        last = observe(cfg, fields, cfg.access, VISITOR, zero, visibility="last")
        torch.testing.assert_close(a, last)
        for t in range(cfg.access, cfg.opening):
            x, g = take(cfg, fields, t, choice)
            torch.testing.assert_close(x, initial)
            self.assertFalse(g.any())
        with self.assertRaises(ValueError):
            take(cfg, fields, cfg.steps, choice)
        with self.assertRaises(ValueError):
            Patch(portion=0.5)
        with self.assertRaises(ValueError):
            Patch(sites=5)

    @torch.inference_mode()
    def compare(self, device, visibility="full", reverse=False):
        cfg = Patch(access=4, wait=2, meals=3)
        resident, _ = experiment.resident(experiment.ROOT, 401, device)
        observer = experiment.create("field", 143003, cfg, device)
        sim = arena(
            resident, observer, cfg, visibility=visibility, reverse=reverse, debug=True
        ).to(device)
        state = sim.start(19, seed=104171)
        draws = torch.stack(
            [
                torch.cat(
                    [
                        RandomStream(
                            state.seed,
                            device,
                            "step",
                            str(t),
                            "populations",
                            k,
                            "controller",
                        ).uniform(19, 1)
                        for k in ORDER
                    ],
                    1,
                )
                for t in range(cfg.steps)
            ]
        )
        schedule = Trial(state.fields)
        seen = expose(
            cfg,
            schedule,
            draws,
            resident,
            observer,
            visibility=visibility,
            reverse=reverse,
        )
        log = meals(cfg, schedule, draws, observer, seen.memory, history=seen.history)
        for t in range(cfg.steps):
            if t == cfg.opening:
                torch.testing.assert_close(seen.memory, state.groups[VISITOR].memory)
                self.assertTrue(state.fields["stock"].eq(1).all())
                self.assertFalse(state.groups[VISITOR].body["feedback"].any())
            event = sim(state)
            a = event.records[RESIDENT]
            b = event.records[VISITOR]
            torch.testing.assert_close(b.actions["site"], log["action"][t])
            for k in ("log_prob", "value", "entropy", "forecast", "field_error"):
                torch.testing.assert_close(log[k][t], b.signals[k])
            if t < cfg.access:
                torch.testing.assert_close(a.actions["site"], seen.choices[t])
                torch.testing.assert_close(a.events["net"], seen.first[t])
            else:
                self.assertFalse(a.events["intake"].any())
            if t < cfg.opening:
                self.assertFalse(b.events["intake"].any())
            else:
                torch.testing.assert_close(
                    log["feedback"][t - cfg.opening],
                    event.state.groups[VISITOR].body["feedback"],
                )
            state = event.state

    def test_engine_and_training_course_agree(self):
        self.compare("cpu")
        self.compare("cpu", "last", True)
        self.compare("cpu", "blank")

    def test_graph_and_engine_agree_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare("cuda")
        cfg = Patch(access=3, meals=2)
        fit = experiment.Fit(worlds=64, batches=6)
        layout = Layout(fit.worlds, 1, torch.device("cuda"))
        actor, _ = experiment.resident(experiment.ROOT, 401, "cuda")
        ag = []
        for use_graph in (False, True):
            net = experiment.create("field", 117, cfg, "cuda")
            trainer = experiment.Trainer(net, actor, cfg, fit, graph=use_graph)
            for i in range(fit.batches):
                trainer.update(*batch(cfg, layout, 103, i), i)
            ag.append(net.state_dict())
        torch.testing.assert_close(ag[0], ag[1])

    def test_teacher_receives_no_gradients_and_checkpoint_round_trip(self):
        cfg = Patch(access=3, meals=2)
        fit = experiment.Fit(worlds=32, batches=2)
        teacher, _ = experiment.resident(experiment.ROOT, 401, "cpu")
        teacher.requires_grad_(True)
        visitor = experiment.create("field", 15, cfg, "cpu")
        trial, draws = batch(cfg, Layout(32, 1, torch.device("cpu")), 211, 2)
        loss, _ = objective(cfg, trial, draws, teacher, visitor, fit)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in visitor.parameters()
            )
        )
        self.assertGreater(visitor.field_memory.address.weight.grad.abs().max(), 0)
        with TemporaryDirectory() as root:
            for method in experiment.METHODS:
                model = experiment.train(
                    method, 14, cfg, fit, experiment.ROOT, Path(root), "cpu"
                )
                path = Path(root) / f"{method}-14.json.gz"
                saved, _ = experiment.restore_observer(path, method, 14)
                torch.testing.assert_close(
                    saved.state_dict(), model.state_dict(), rtol=0, atol=0
                )
                with self.assertRaises(ValueError):
                    experiment.restore_observer(path, method, 17)

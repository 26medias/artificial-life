import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import arbitration as a
from alife.experiments.archive import load, save
from alife.neural.arbitration import Arbiter, Gate, combine

MOTOR = a.SEEDS[0]
TINY = replace(a.DEFAULT, single=5, communities=2, batches=2, steps=54)


class ArbitrationTests(unittest.TestCase):
    def test_exact_convex_mixture_and_extreme_gradients(self):
        x = torch.tensor(
            [
                [10.0, -3.0, 0.0],
                [-100.0, 10.0, -5.0],
                [300.0, -10.0, -45.0],
                [22.0, -90.0, 3.0],
            ]
        )
        y = x.roll(1, 1)
        y[-1] = x[-1]
        w = torch.tensor([0.0, 1.0, 0.37, 0.5], requires_grad=True)
        m = combine(x, y, w)
        self.assertTrue(torch.equal(m[0], y[0].log_softmax(-1)))
        self.assertTrue(torch.equal(m[[1, 3]], x[[1, 3]].log_softmax(-1)))
        torch.testing.assert_close(
            m.exp(), torch.lerp(y.softmax(-1), x.softmax(-1), w[:, None])
        )
        m.sum().backward()
        self.assertTrue(w.grad.isfinite().all())
        self.assertEqual(w.grad[-1], 0)
        self.assertNotEqual(w.grad[2], 0)
        with self.assertRaises(ValueError):
            combine(x, y, w[:, None])

    def test_integration_extends_memory_past_the_input_frames(self):
        layout = Layout(2, 1, torch.device("cpu"))
        for read in a.MODES:
            gate = Arbiter(Gate(1, read=read))
            with torch.no_grad():
                for p in gate.regulator.network.parameters():
                    p.fill_(0.07)
                gate.readout.weight.fill_(0.3)
                state = gate.initial(layout)
                _, _, value = gate(torch.ones(2, 1, 1), state)
                self.assertEqual(value.shape, layout.shape)
                state, w, _ = gate(torch.tensor([[[1.0]], [[0.0]]]), state)
                self.assertNotEqual(w[0], w[1])
                for _ in range(3):
                    state, w, _ = gate(layout.zeros(1), state)
                self.assertTrue((state["history"] == 0).all())
                if read == "direct":
                    self.assertEqual(w[0], w[1])
                    self.assertEqual(state["pool"].abs().sum(), 0.0)
                else:
                    self.assertNotEqual(w[0], w[1])
        with self.assertRaises(ValueError):
            Gate(0)

    @torch.inference_mode()
    def test_fixed_endpoints_replay_the_original_policies(self):
        for w, side in [(0.0, "second"), (1.0, "first")]:
            brain = a.create(MOTOR, "pool")
            brain.fixed = w
            base = a.sparse(getattr(brain, side))
            trial = a.sparse(brain)
            s, t = [sim.start(7, seed=174003) for sim in (base, trial)]
            for _ in range(96):
                u, v = base(s), trial(t)
                r, q = u.records[a.SINGLE], v.records[a.SINGLE]
                self.assertTrue(torch.equal(r.actions["motor"], q.actions["motor"]))
                self.assertTrue(
                    torch.equal(
                        r.signals["logits"].log_softmax(-1), q.signals["logits"]
                    )
                )
                s, t = u.state, v.state
            torch.testing.assert_close(s.fields, t.fields, rtol=0, atol=0)
            torch.testing.assert_close(
                s.groups[a.SINGLE].body, t.groups[a.SINGLE].body, rtol=0, atol=0
            )
            self.assertEqual(q.signals["features"].shape, (7, 1, len(a.LABELS)))

    @torch.inference_mode()
    def test_fresh_concentrations_and_two_empty_libraries_at_birth(self):
        sim = a.crowded(a.create(MOTOR, "pool"))
        group = a.d.GROUP
        state = sim.start(6, seed=174005)
        count = 0
        for _ in range(65):
            step = sim(state)
            state = step.state
            fresh = step.records[group].newborn
            count += int(fresh.sum())
            pop = state.groups[group]
            for prefix in ("a.", "b."):
                for k in a.d.PRIVATE:
                    self.assertFalse(pop.memory[prefix + k][fresh].any())
            for k in ("drive", "history", "pool"):
                self.assertFalse(pop.memory["g." + k][fresh].any())
            order = pop.body["wiring"][fresh]
            self.assertTrue(
                torch.equal(
                    order.sort(-1).values,
                    torch.arange(a.CHEM.compounds).expand_as(order),
                )
            )
        self.assertGreater(count, 0)
        self.assertTrue(pop.memory["a.association"].any())
        self.assertFalse(pop.memory["b.association"].any())
        self.assertTrue(pop.memory["g.pool"].any())

    def test_optimizer_only_updates_gate_and_archive_verifies_provenance(self):
        brain = a.create(MOTOR, "pool").train()
        self.assertFalse(brain.first.training or brain.second.training)
        before = copy.deepcopy(brain.state_dict())
        routine = a.trainer(brain, 174006, TINY)
        stats = routine.update(*routine.batch(0), 0)
        self.assertGreater(stats["gradient"], 0)
        for name in ("first", "second"):
            self.assertTrue(torch.isclose(stats[name + ".weight"], torch.tensor(0.5)))
        self.assertFalse(
            torch.equal(before["gate.readout.weight"], brain.gate.readout.weight)
        )
        for k, v in brain.state_dict().items():
            if not k.startswith("gate."):
                self.assertTrue(torch.equal(v, before[k]))
        self.assertFalse(any(p.grad is not None for p in brain.first.parameters()))
        args = (MOTOR, "direct", a.d.t.ROOT, TINY)
        data = a.train(MOTOR, "direct", fit=TINY)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json.gz"
            save(path, data)
            model = a.restore(load(path), *args)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
        corrupt = copy.deepcopy(data)
        corrupt["settings"]["motor"] = "changed"
        with self.assertRaises(ValueError):
            a.restore(corrupt, *args)
        corrupt = copy.deepcopy(data)
        corrupt["gate"]["regulator.kinetics.retention"][0] += 0.05
        with self.assertRaises(ValueError):
            a.restore(corrupt, *args)
        with self.assertRaises(ValueError):
            a.sparse(brain, cycle=a.d.Cycle(100, 1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph")
    def test_cuda_replaces_two_world_starts_and_draw_tables(self):
        fit = replace(TINY, batches=6)
        for mode in a.MODES:

            def fit_model(graph, mode=mode):
                return a.train(
                    MOTOR, mode, "cuda", fit=fit, graph=graph, every=1, index=174007
                )

            eager, captured = fit_model(False), fit_model(True)
            torch.testing.assert_close(
                captured["curve"], eager["curve"], atol=2e-5, rtol=2e-4
            )
            torch.testing.assert_close(
                captured["gate"], eager["gate"], atol=2e-5, rtol=2e-4
            )

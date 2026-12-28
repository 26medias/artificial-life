import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import transfer_choice as t
from alife.habitats.inlets import Flow, Inlets, rooted
from alife.neural.choices import SampleValues


class StationaryFeeder(unittest.TestCase):
    def test_physics_and_receptors(self):
        for n, h in ((2, 1.0), (3, 0.0), (6, 0.25)):
            sim = rooted(SampleValues(), Flow(bands=n, hazard=h))
            sim.debug = True
            state = sim.start(64, seed=178021)
            for _ in range(8):
                f = state.fields
                step = sim(state)
                r = step.records[Inlets.name]
                self.assertEqual(set(r.observations), {"sample", "intake"})
                self.assertTrue(
                    torch.equal(r.observations["sample"], f["concentration"])
                )
                chosen = r.signals["index"][:, 0]
                worlds = torch.arange(state.worlds)
                image = f["concentration"][:, 0]
                valves = image[worlds, :, chosen].argmax(-1)
                self.assertTrue(torch.equal(r.actions["open"][:, 0], valves))
                actual = image[worlds, valves]
                self.assertTrue(torch.equal(r.events["absorbed"][:, 0], actual))
                reward = (
                    f["base"][:, 0]
                    + f["coefficient"][:, 0] * actual[worlds, f["usable"][:, 0]]
                )
                self.assertTrue(torch.equal(r.events["received"][:, 0], reward))
                state = step.state
                self.assertTrue(
                    torch.equal(state.groups[Inlets.name].body["intake"][:, 0], reward)
                )
                change = state.fields["usable"] != f["usable"]
                self.assertTrue(torch.equal(change, r.events["change"]))
                if h in (0, 1):
                    self.assertTrue((change == bool(h)).all())

    def test_no_reading_of_hidden_nutrition_before_the_meal(self):
        sim = rooted(SampleValues())
        x = sim.start(16, seed=178022)
        y = replace(x, fields={**x.fields, "usable": (x.fields["usable"] + 1) % 3})
        a, b = sim(x), sim(y)
        a, b = a.records[Inlets.name], b.records[Inlets.name]
        self.assertTrue(torch.equal(a.actions["open"], b.actions["open"]))
        self.assertTrue(torch.equal(a.signals["probability"], b.signals["probability"]))
        self.assertFalse(torch.equal(a.events["received"], b.events["received"]))

    def test_training_control_initialization_and_replay(self):
        seed = t.SEEDS[0]
        fit = t.Fit(worlds=8, steps=6, batches=6)
        a, b = [t.create(seed, mode) for mode in t.MODES]
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            t.study(path, fit=fit, seeds=[seed])
            t.study(path, fit=fit, seeds=[seed], reproduce=True)
            for mode in t.MODES:
                trained = t.read(path, seed, mode, fit=fit)
                self.assertFalse(trained.training)
                self.assertFalse(any(x.requires_grad for x in trained.parameters()))
                self.assertTrue(trained.score.weight.any())
                data = t.load(path / f"{mode}-{seed}.json.gz")
                data["network"]["regulator.kinetics.uptake"][0] = 0.0
                with self.assertRaises(ValueError):
                    t.restore(data, seed, mode, fit)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA inlets")
    def test_graph_training_preserves_choices_and_gradients(self):
        for mode in t.MODES:
            kw = {"fit": t.Fit(worlds=32, steps=6, batches=6), "device": "cuda"}
            a = t.train(178033, mode, **kw)
            b = t.train(178033, mode, graph=True, **kw)
            self.assertEqual(a["curve"], b["curve"])
            self.assertEqual(a["network"], b["network"])

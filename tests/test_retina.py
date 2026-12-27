import json
import shutil
import subprocess
import unittest
from pathlib import Path

import torch

from alife.core import Population, State
from alife.experiments.calibration import pooled
from alife.experiments.perception import Projection, errs, habitat, rollout
from alife.neural.encoding import AttentionPool, PointCodec, moments
from alife.retina import CHANNELS, Retina, pretrained
from alife.spatial import Box, Grid, frame2d

ROOT = Path(__file__).resolve().parents[1]


class SensoryTests(unittest.TestCase):
    def test_pretrained_portability(self):
        torch.manual_seed(115)
        before = torch.random.get_rng_state()
        model = pretrained()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        x = torch.randn(7, 3, 18, 12)
        z = model.encode(x)
        self.assertEqual(z.shape, (7, 3, 18, 8))
        torch.testing.assert_close(model.decode(z), model(x))
        self.assertFalse(model.training)

    def test_multisensory_attention(self):
        torch.manual_seed(18)
        context = torch.randn(7, 3, 8, requires_grad=True)
        x = torch.randn(7, 3, 17, 5, requires_grad=True)
        codec = PointCodec(5, 3, 6)
        pool = AttentionPool(3, 8, 7)
        local = codec.encode(x)
        output, weights = pool(local, context)
        self.assertEqual(output.shape, (7, 3, 7))
        self.assertTrue(torch.all(weights > 0))
        torch.testing.assert_close(weights.sum(-1), torch.ones(7, 3))
        p = torch.randperm(17)
        y, w = pool(local[..., p, :], context)
        torch.testing.assert_close(y, output)
        torch.testing.assert_close(w, weights[..., p])
        output[2, 1].sum().backward()
        self.assertTrue(x.grad[2, 1].norm(dim=-1).gt(0).all())
        self.assertEqual(x.grad[2, 0].abs().sum().item(), 0)
        self.assertGreater(context.grad[2, 1].abs().sum().item(), 0)

    def test_counterfactual_materials(self):
        a, x = rollout(5, 0.7, 4, 20, 93, "cpu")
        b, y = rollout(5, 0.7, 4, 20, 93, "cpu", material_seed=311)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        keep = [
            CHANNELS.index(k)
            for k in (
                "proximity",
                "closing",
                "crossing",
                "light",
                "scent",
                "touch",
                "selfMotion",
            )
        ]
        torch.testing.assert_close(x[:, keep], y[:, keep], atol=0, rtol=0)
        self.assertTrue((x[:, 1] != y[:, 1]).any())
        self.assertEqual(errs(torch.nn.Identity(), x)["false_negatives"], 0)
        original = torch.zeros(100, 12)
        mixed = pooled(original, torch.ones(45, 12), 42)
        self.assertEqual(mixed[:, 0].sum().item(), 25)
        torch.testing.assert_close(mixed, pooled(original, torch.ones(45, 12), 42))
        self.assertEqual(original.sum().item(), 0)
        with self.assertRaises(ValueError):
            pooled(original, torch.ones(15, 12), 42)

    def test_projection_and_no_future(self):
        training = torch.randn(72, 12)
        m = Projection(training, 8)
        self.assertEqual(torch.linalg.matrix_rank(m.projection).item(), 8)
        torch.testing.assert_close(m(m(training)), m(training))
        model = pretrained()
        sim = habitat(model, 3)
        state = sim.start(2, seed=47)
        state.fields["illumination"] = torch.full((2,), 0.7)
        step = sim(state)
        self.assertEqual(
            set(step.records["test"].observations), {"eye.frame", "body.energy"}
        )
        self.assertEqual(
            step.records["test"].observations["eye.frame"].shape, (2, 3, 48, 12)
        )
        self.assertTrue(step.records["test"].actions["ports"].isfinite().all())

    @unittest.skipUnless(shutil.which("node"), "Node.js required for adapter parity")
    def test_physical_and_encoding_parity(self):
        # Off-axis rays include a wall, an empty background, a touching body
        # and two overlapping profiles. All coordinates are away from ties.
        source = r"""
        const api = require('./adapters/panorama.cjs');
        const weights = require('./alife/assets/retina.json');
        const f = api.scan(
          {x:0.61,y:1.2,vx:0.025,vy:-0.043,heading:0.716,range:1.53,light:0.79},
          {width:4,height:4,sample:()=>0.044,surfaces:[
          {x:1.5,y:1.1,vx:-0.09,vy:0.01,rgb:[0.75,0.42,0.21],hardness:0.6,radius:0.23},
          {x:1.89,y:1.2,vx:0.2,vy:0.07,rgb:[0.9,0.84,0.22],hardness:0.4,radius:0.29},
          {x:0.66,y:1.43,vx:0,vy:0,rgb:[0.12,0.32,0.19],glow:0.78,radius:0.19},
          ]});
        console.log(JSON.stringify([api.channels, [...f.frame], [...api.project(f, weights)]]));
        """
        names, frame, features = json.loads(
            subprocess.check_output(["node", "-e", source], cwd=ROOT)
        )
        self.assertEqual(names, list(CHANNELS))
        body = {
            "position": torch.tensor(
                [[[0.61, 1.2], [1.5, 1.1], [1.89, 1.2], [0.66, 1.43]]]
            ),
            "heading": torch.tensor([[0.716, 0.0, 0.0, 0.0]]),
            "velocity": torch.tensor(
                [[[0.025, -0.043], [-0.09, 0.01], [0.2, 0.07], [0.0, 0.0]]]
            ),
            "material": torch.tensor(
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.75, 0.42, 0.21, 0.6, 0.0],
                        [0.9, 0.84, 0.22, 0.4, 0.0],
                        [0.12, 0.32, 0.19, 0.0, 0.78],
                    ]
                ]
            ),
            "radius": torch.tensor([[0.07, 0.23, 0.29, 0.19]]),
        }
        ids = torch.arange(4)[None]
        pop = Population(
            ids, ids - 1, ids * 0, ids * 0, {}, body, {}, torch.tensor([4])
        )
        grid = Grid(Box((4.0, 4.0)), (8, 8))
        state = State(
            5,
            0,
            {"stock": torch.full((1, 8, 8, 1), 0.044), "light": torch.tensor([0.79])},
            {"a": pop},
        )
        sense = Retina(grid, 1.53, illumination="light")
        x = sense(state, "a", None)["frame"][0, 0]
        torch.testing.assert_close(
            x, torch.tensor(frame).view_as(x), atol=2e-6, rtol=1e-5
        )
        self.assertGreater(x[:, 10].sum().item(), 0)
        z = pretrained().encode(x)
        world = sense.directions @ frame2d(body["heading"][0, 0])
        torch.testing.assert_close(
            moments(z, world, x[:, 0]).flatten(),
            torch.tensor(features),
            atol=2e-6,
            rtol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()

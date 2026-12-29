import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from alife.evaluate import load_brain
from alife.export import read_bundle
from alife.reversal import assay, bundle
from alife.world import Arena


class ReversalTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_browser_replays_whole_reversal_lives(self):
        """Compare all 512 movement steps, including cases with no contact."""
        brain = load_brain(read_bundle()["cost4"]["seed2"])
        memory = bundle()
        torch.set_num_threads(2)

        class RecordingArena(Arena):
            def start(self, hue):
                super().start(hue)
                self.first = True

            def step(self, command):
                if self.first:
                    x, y = self.other[0].tolist()
                    schedule.append(
                        {
                            "angle": math.atan2(y, x),
                            "distance": math.hypot(x, y),
                            "target": self.target[0].tolist(),
                            "hue": self.hue.item(),
                            "danger": self.danger.item(),
                            "speed": self.speed.item(),
                        }
                    )
                    self.first = False
                super().step(command)
                steps.append(
                    [
                        *self.pos[0].tolist(),
                        self.body.recall.item(),
                        float(self.contact.item()),
                        float(self.hit.item()),
                    ]
                )

        js = """
const {runReversal} = require('./docs/sim.js');
const {models} = require('./tools/ecosystem.cjs');
const schedule = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const life = runReversal(models.policies.cost4.seed2, models.contact, schedule, process.argv[1]);
console.log(JSON.stringify(life.flatMap(visit=>visit.frames.slice(1)
  .map(f=>[...f.pos,f.recall,+f.contact,+f.hit]))));
"""
        for mode in ("slot", "frozen", "blocked", "gru", "binary"):
            schedule, steps = [], []
            with self.subTest(mode=mode), patch("alife.reversal.Arena", RecordingArena):
                assay(brain, memory, mode, True, n=1)
                browser = json.loads(
                    subprocess.check_output(
                        ["node", "-e", js, mode], text=True, input=json.dumps(schedule)
                    )
                )
                torch.testing.assert_close(
                    torch.tensor(steps), torch.tensor(browser), atol=2e-4, rtol=0
                )

    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_contact_gru_matches_torch(self):
        x = torch.tensor(
            [[1.0, 1.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [1.0, 0.0]]
        )
        logits, h = bundle()(x[:, None])
        js = """
const {contactUpdate}=require('./docs/sim.js');
const {models}=require('./tools/ecosystem.cjs');
let state;
const output=JSON.parse(process.argv[1]).map(([cue,hurt])=>{
 state=contactUpdate(models.contact,state?.hidden,cue,hurt);
 return state.risk;
});
console.log(JSON.stringify([output,state.hidden]));
"""
        out, memory = json.loads(
            subprocess.check_output(["node", "-e", js, json.dumps(x.tolist())])
        )
        torch.testing.assert_close(torch.tensor(out), logits[:, 0].sigmoid())
        torch.testing.assert_close(torch.tensor(memory), h[0, 0])

    def test_matched_pre_switch_and_frozen_control(self):
        data = json.loads(Path("results/reversal.json").read_text())
        self.assertEqual(len(data["policies"]), 15)
        for run in data["policies"].values():
            for variant in run["flip"]:
                self.assertEqual(run["flip"][variant][:4], run["stable"][variant][:4])
            self.assertEqual(run["flip"]["slot"][:4], run["flip"]["frozen"][:4])
            for pair in run["flip"]["gru"]:
                self.assertLessEqual(pair["bites"], pair["risk_contact"])

    def test_cpu_assay_reproducible(self):
        torch.set_num_threads(2)
        brain = load_brain(read_bundle()["cost4"]["seed2"])
        contact = bundle()
        a = assay(brain, contact, "binary", True, n=64)
        b = assay(brain, contact, "binary", True, n=64)
        self.assertEqual(a, b)
        self.assertGreater(a[4]["bites"], a[7]["bites"])

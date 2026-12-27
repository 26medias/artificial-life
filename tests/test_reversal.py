import json
import shutil
import subprocess
import unittest
from pathlib import Path

import torch

from alife.evaluate import load_brain
from alife.export import read_bundle
from alife.reversal import assay, bundle


class ReversalTests(unittest.TestCase):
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

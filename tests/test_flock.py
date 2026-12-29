"""Compare standalone browser decisions to isolated PyTorch steps from study 65."""

import json
import shutil
import subprocess
import unittest
from dataclasses import replace

import torch

from alife.core import RandomStream
from alife.experiments import pressures as p
from alife.experiments.archive import load
from tools.package_flock import FITS, OUT, ROOT, pack

SCRIPT = """
const W=require('./docs/flock-world.js'),data=require('./docs/flock-weights.json');
const cases=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const results=cases.map(input=>{
 const s=W.create(data,input);
 const actors=s.animals;
 W.release(s,0,0);
 for(const [i,b] of [...actors,s.hunter].entries()){
   [b.x,b.y,b.angle,b.energy]=input.bodies[i];
 }
 s.stock.set(input.stock);s.access.set(input.access);s.cooldown=input.cooldown;
 const signals=[...actors,s.hunter].map(b=>{
    const {turn,votes,eye}=W.sense(s,b,true);
    return {turn,votes,near:eye.map(r=>r.near),light:eye.map(r=>r.light),
      motion:eye.map(r=>[r.forward,r.lateral]),samples:eye.map(r=>r.samples)};
 });
 W.step(s,input.noise);
 return {signals,bodies:[...actors,s.hunter].map(b=>[b.x,b.y,b.angle,b.energy]),
   access:[...s.access],stock:[...s.stock],cooldown:s.cooldown};
});
console.log(JSON.stringify(results));
"""


def members(state):
    rows = []
    for group in ("cohort", "hunter"):
        b = state.groups[group].body
        heading = b["heading"]
        rows.extend(
            torch.cat(
                (
                    b["position"],
                    heading[..., None],
                    b.get("energy", torch.zeros_like(heading))[..., None],
                ),
                -1,
            )[0].tolist()
        )
    floor = state.fields["surface"]
    return {
        "bodies": rows,
        "stock": floor[..., 0].flatten().tolist(),
        "access": floor[..., 1].flatten().tolist(),
        "cooldown": int(state.fields["recovery"].item()),
    }


class BrowserFlock(unittest.TestCase):
    def test_export(self):
        self.assertEqual(OUT.read_text(), pack())

    @unittest.skipUnless(
        shutil.which("node"), "Node is required for the interactive runtime"
    )
    @torch.inference_mode()
    def test_eye_turn_contact_and_harvest(self):
        cases, expected = [], []
        for brain, kind, vision in [
            (175104, "both", "see"),
            (175106, "capture", "mask"),
            (175103, "starve", "see"),
        ]:
            hunter = p.opponent(brain)
            model = p.validate(
                load(FITS / f"{kind}-{brain}.json"), brain, kind, hunter, p.SEARCH
            )
            sim = p.build(
                model[None],
                hunter[None],
                arena=replace(p.ARENA, lethal=False),
                eye={"see": "intact", "mask": "occluded"}[vision],
            )
            state = sim.start(1, seed=411)
            for i in range(18):
                if i == 0:
                    # The lens of a dim foreground animal still blocks the hunter.
                    xy = state.groups["cohort"].body["position"]
                    state.groups["hunter"].body["position"].copy_(xy[:, :1] + 0.01)
                step = sim(state)
                if i in (0, 3, 10, 17):
                    draws = RandomStream(
                        state.seed, state.device, "step", str(state.tick)
                    ).fork("habitat")
                    noise = sim.habitat.disturbances(
                        state.groups["cohort"].layout(torch.float32), draws
                    )
                    cases.append(
                        dict(
                            brain=brain,
                            pressure=kind,
                            vision=vision,
                            noise=torch.cat(noise, 1).flatten().tolist(),
                            **members(state),
                        )
                    )
                    expected.append(step)
                state = step.state
        run = subprocess.run(
            ["node", "-e", SCRIPT],
            input=json.dumps(cases),
            text=True,
            check=True,
            capture_output=True,
            cwd=ROOT,
        )
        results = json.loads(run.stdout)
        for step, row in zip(expected, results, strict=True):
            for name, target in members(step.state).items():
                torch.testing.assert_close(
                    torch.tensor(row[name]),
                    torch.tensor(target),
                    rtol=0,
                    atol=3e-5,
                    msg=lambda m, name=name: name + " " + m,
                )
            for group, samples in [
                ("cohort", row["signals"][:-1]),
                ("hunter", row["signals"][-1:]),
            ]:
                trace = step.records[group]
                obs = trace.observations
                wanted = {
                    "turn": trace.actions["turn"],
                    "votes": trace.signals["votes"],
                    "near": obs["proximity"],
                    "light": obs["material"].squeeze(-1),
                    "motion": obs["motion"],
                }
                if group == "cohort":
                    wanted["samples"] = obs["samples"]
                for name, reference in wanted.items():
                    actual = torch.tensor(
                        [r[name] for r in samples], dtype=reference.dtype
                    )
                    with self.subTest(group=group, step=step.state.tick, signal=name):
                        torch.testing.assert_close(
                            actual, reference[0], rtol=0, atol=3e-5
                        )

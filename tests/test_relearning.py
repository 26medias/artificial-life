import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import relearning as x
from alife.experiments.archive import load, save
from alife.habitats.encounters import build

SEED = x.a.SEEDS[0]


class Transfer(unittest.TestCase):
    def test_same_actor_for_all_retention_options(self):
        original = x.assemble(x.DEFAULT, SEED, "full")
        fixed = {
            k: v
            for k, v in original.state_dict().items()
            if not k.startswith("memory.")
        }
        for mode in x.MODES:
            body = x.assemble(x.DEFAULT, SEED, mode)
            for k, v in fixed.items():
                self.assertTrue(torch.equal(v, body.state_dict()[k]))
            self.assertFalse(any(v.requires_grad for v in body.parameters()))

    @torch.no_grad()
    def test_reversal_and_stable_exactly_follow_physical_course(self):
        assay = x.Assay(lives=6, blocks=2, block=18, queries=3)
        plans = x.scenes(assay, "cpu")
        scenes, _, draws = plans
        model = x.assemble(x.DEFAULT, SEED, "leaky")
        raw = x.measure(model, assay, "cpu", plans)
        for law in x.r.LAWS:
            for case in ("stable", "reverse"):
                cfg = replace(assay.task(law), reverse=case == "reverse")
                traj = x.Course(cfg, "cpu").run(model, scenes[law], draws)
                per_tick = torch.cat((traj.contacts[:, :, 0], traj.effort), -1)
                original = (
                    per_tick.reshape(2, assay.block, assay.lives, 3).sum(1).long()
                )
                for i, part in enumerate(("before", case)):
                    self.assertTrue(
                        torch.equal(original[i], torch.tensor(raw[law][part])[:, 0, :3])
                    )

    @torch.no_grad()
    def test_rule_swap_changes_all_pending_effects_and_no_sensors(self):
        assay = x.Assay(lives=12, blocks=2, block=24, queries=5)
        scenes, probes, draws = x.scenes(assay, "cpu")
        model = x.assemble(x.DEFAULT, SEED, "direct")
        data = scenes["motion"]
        cfg = assay.task("motion")
        c = x.Course(cfg, "cpu")
        start = x.State(*c.initial(data), model.initial(data.layout, {}))
        mid, _, _ = x.phase(c, model, assay, start, draws, probes["motion"], 0)
        observation = c.eye.observe(mid.fields, mid.body)
        altered, q = x.branch(mid, assay, "motion", "switch", scenes, probes)
        self.assertIs(q, probes["material"])
        self.assertIs(altered.memory, mid.memory)
        self.assertIs(altered.body, mid.body)
        torch.testing.assert_close(
            observation, c.eye.observe(altered.fields, altered.body)
        )
        new = scenes["material"].fields["plan.good"]
        self.assertTrue(torch.equal(new, altered.fields["plan.good"]))
        self.assertTrue(torch.equal(new[:, 2:6], altered.fields["positive"]))
        self.assertFalse(
            torch.equal(mid.fields["positive"], altered.fields["positive"])
        )
        snapshot = {k: v.clone() for k, v in altered.memory.items()}
        q.evaluate(model, altered.memory)
        torch.testing.assert_close(snapshot, altered.memory, rtol=0, atol=0)

    def test_private_states_in_ordinary_engine(self):
        model = x.assemble(x.DEFAULT, SEED, "tied")
        s = build(x.a.TASK, model, debug=True)
        state = s.start(9, seed=8219)
        for _ in range(22):
            state = s(state).state
        memory = state.groups["subject"].memory
        self.assertTrue(memory["strength"].any())
        self.assertTrue(memory["revision.pool"].any())
        self.assertNotEqual(memory["revision.history"].shape, memory["history"].shape)

    def test_scorer_and_archive_validation(self):
        assay = x.Assay(lives=5, blocks=2, block=4, queries=5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            opts = {"assay": assay, "seeds": (SEED,), "modes": ("full",)}
            data = x.study(x.DEFAULT, root, **opts)
            self.assertEqual(data, x.study(x.DEFAULT, root, audit=True, **opts))
            path = root / f"full-{SEED}.json.gz"
            broken = load(path)
            broken["lives"]["material"]["before"][0][0][0] = 18
            save(path, broken)
            with self.assertRaises(ValueError):
                x.study(x.DEFAULT, root, audit=True, **opts)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_transfer_on_cuda(self):
        assay = x.Assay(lives=7, blocks=2, block=18, queries=3)
        rows = []
        for device in ("cpu", "cuda"):
            model = x.assemble(x.DEFAULT, SEED, "leaky", device)
            rows.append(x.measure(model, assay, device))
        for law in x.r.LAWS:
            for branch, a in rows[0][law].items():
                b = rows[1][law][branch]
                torch.testing.assert_close(
                    torch.tensor(a)[..., :3], torch.tensor(b)[..., :3]
                )
                torch.testing.assert_close(
                    torch.tensor(a)[..., 3], torch.tensor(b)[..., 3], rtol=0, atol=6
                )

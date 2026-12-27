import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from alife.core import (
    Births,
    Body,
    Controller,
    Decision,
    Engine,
    Founders,
    Genome,
    Habitat,
    Initial,
    Organism,
    Outcome,
    RandomStream,
    Resolution,
    Sensor,
    SensorArray,
    Trait,
    checkpoint,
)
from alife.core.runtime import allocate


class Counter(Controller):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.5))

    def initial(self, layout, genes):
        return {"history": layout.zeros(2, 3)}

    def forward(self, observations, memory, genes, rng):
        value = observations["probe.value"]
        past = memory["history"]
        return Decision(
            {"emit": value * self.gain + 1},
            {"history": past + 1},
            {"old": past[..., 0, 0]},
        )


class Probe(Sensor):
    def forward(self, state, group, rng):
        return {"value": state.groups[group].body["stock"]}


class Store(Body):
    def develop(self, layout, placement, genes, rng):
        return {"stock": placement["initial"] + genes["offset"]}


class Exchange(Habitat):
    """An intentionally non-spatial test. Each group receives the other's proposals."""

    def __init__(self, birth=True):
        super().__init__()
        self.birth = birth

    def start(self, layouts, rng):
        return Initial(
            {},
            {
                name: Founders(
                    layout.founders(2),
                    {"initial": layout.full(3 if name == "a" else 6)},
                )
                for name, layout in layouts.items()
            },
        )

    def forward(self, state, intents, rng):
        results = {}
        for name, group in state.groups.items():
            stock = intents["b" if name == "a" else "a"]["emit"]
            bids = None
            survive = group.alive
            if self.birth:
                # First step leaves a hole. The next inserts a child in the
                # dying parent's slot. Bids include padded rows to test masking.
                survive = survive & ~((group.uid == 0) & (state.tick == 1))
                bids = Births(
                    torch.ones_like(survive),
                    {"initial": stock + 100},
                    {"stock": stock - 0.2},
                )
            results[name] = Outcome(
                {"stock": stock}, survive, bids, {"received": stock}
            )
        return Resolution({}, results)


def make(device="cpu", order=("a", "b"), birth=True):
    return Engine(
        Exchange(birth),
        {
            key: Organism(
                3,
                SensorArray(probe=Probe()),
                Counter(),
                Store(),
                Genome(offset=Trait(0), personal=Trait(0, spread=0.5, shape=(2, 3))),
            )
            for key in order
        },
        debug=True,
    ).to(device)


def assert_tree(case, a, b):
    if isinstance(a, dict):
        case.assertEqual(a.keys(), b.keys())
        for key in a:
            assert_tree(case, a[key], b[key])
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        case.assertEqual(a, b)


class RuntimeTests(unittest.TestCase):
    def test_order_independence_and_no_mutation(self):
        a, b = make(), make(order=("b", "a"))
        first = a.start(4, seed=55)
        clone = first.clone()
        result = a.step(first)
        assert_tree(self, first.tensors(), clone.tensors())
        result2 = b.step(b.start(4, seed=55))
        assert_tree(self, result.state.tensors(), result2.state.tensors())
        self.assertEqual(result.records["a"].actions["emit"][0, 0].item(), 2.5)
        self.assertEqual(result.records["b"].actions["emit"][0, 0].item(), 4)
        # Reproduction is not charged to either unsuccessful parent.
        for row in result.state.groups["a"].body["stock"]:
            torch.testing.assert_close(row[:2].sort().values, torch.tensor([3.8, 4.0]))

    def test_slot_reuse_and_identity(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                engine = make(device)
                s = engine.start(7, seed=2)
                self.assertTrue((s.groups["a"].size == 2).all())
                previous = engine.step(s).state
                step = engine.step(previous)
                for name, p in step.state.groups.items():
                    r = step.records[name]
                    self.assertTrue(r.died[:, 0].all())
                    self.assertTrue(r.newborn[:, 0].all())
                    self.assertTrue((p.uid[:, 0] == 3).all())
                    self.assertTrue((p.memory["history"][:, 0] == 0).all())
                    self.assertTrue((p.memory["history"][:, 1] == 2).all())
                    self.assertTrue((p.age[:, 0] == 0).all())
                    self.assertTrue((p.next_id == 4).all())
                    old = previous.groups[name]
                    torch.testing.assert_close(
                        p.genes["personal"][:, 0], old.genes["personal"][r.reproduced]
                    )
                    torch.testing.assert_close(p.parent[:, 0], old.uid[r.reproduced])
                    torch.testing.assert_close(
                        p.generation[:, 0], old.generation[r.reproduced] + 1
                    )
                last = engine.step(step.state)
                self.assertFalse(last.records["a"].reproduced.any())

    def test_allocation_exhaustive(self):
        for k in range(1, 6):
            masks = torch.tensor(
                [[bool(i & (1 << j)) for j in range(k)] for i in range(2**k)]
            )
            alive = masks.repeat(2**k, 1)
            bids = masks.repeat_interleave(2**k, dim=0)
            won, fresh, parents = allocate(alive, bids, RandomStream(7, "cpu"))
            self.assertFalse((won & ~bids).any())
            self.assertFalse((fresh & alive).any())
            count = torch.minimum(bids.sum(1), (~alive).sum(1))
            torch.testing.assert_close(count, fresh.sum(1))
            torch.testing.assert_close(count, won.sum(1))
            self.assertTrue((won.gather(1, parents) == fresh).all())
            expected = torch.arange(k).expand_as(parents)
            torch.testing.assert_close(parents.sort(1).values, expected)

    def test_gradients_and_masked_padding(self):
        engine = make(birth=False)
        state = engine.start(3)
        result = engine(state)
        self.assertTrue((result.records["a"].actions["emit"][:, 2] == 0).all())
        self.assertTrue((result.state.groups["a"].memory["history"][:, 2] == 0).all())
        second = engine(result.state)
        loss = second.state.groups["a"].body["stock"].sum()
        loss.backward()
        # Each of the six live A slots now contains 1 + b * (1 + 3a).
        self.assertEqual(engine.groups["a"].controller.gain.grad.item(), 6 * 0.5 * 3)
        self.assertEqual(
            engine.groups["b"].controller.gain.grad.item(), 6 * (1 + 3 * 0.5)
        )

    def test_independent_streams(self):
        rng = RandomStream(13, "cpu")
        original = rng.fork("sensor").normal(100)
        rng.fork("simulation").normal(99)
        torch.testing.assert_close(original, rng.fork("sensor").normal(100))
        self.assertFalse(torch.equal(original, rng.fork("other").normal(100)))

    def test_inheritance_and_bounds(self):
        g = Genome(
            a=Trait(0.5, mutation=100, low=0, high=1),
            b=Trait(1, mutation=0.5, probability=0),
        )
        parents = {"a": torch.full((4, 5), 0.5), "b": torch.ones(4, 5)}
        children = g.inherit(parents, RandomStream(981, "cpu"))
        self.assertTrue((children["a"] <= 1).all() and (children["a"] >= 0).all())
        self.assertTrue((children["a"] != 0.5).any())
        torch.testing.assert_close(children["b"], parents["b"])

    def test_state_restore_and_mismatched_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.pt"
            engine = make()
            state = engine.step(engine.start(16, seed=202)).state
            checkpoint.save(path, engine, state, recipe={"treatment": 1})
            other = make()
            other.groups["a"].controller.gain.data.zero_()
            restored = checkpoint.load(path, other, recipe={"treatment": 1})
            assert_tree(
                self,
                engine.step(state).state.tensors(),
                other.step(restored).state.tensors(),
            )
            with self.assertRaisesRegex(ValueError, "recipe"):
                checkpoint.load(path, other, recipe={"treatment": 2})

    def test_debug_fails_early(self):
        engine = make()
        s = engine.start()
        obs = s.groups["a"].body
        obs["stock"][0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "observations"):
            engine.step(s)
        with self.assertRaisesRegex(ValueError, "populations"):
            engine.step(replace(s, groups={"a": s.groups["a"]}))


if __name__ == "__main__":
    unittest.main()

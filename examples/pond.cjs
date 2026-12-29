// Reproduce an encounter without a browser. Run "node examples/pond.cjs 87"
// or pass a starting pond number and a count for a range of fresh starts.
"use strict";
const { readFileSync } = require("node:fs");
const { Life, compare } = require("../docs/pond-lab.js");
const W = require("../docs/pond-world.js");
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
  new WebAssembly.Module(readFileSync(require.resolve("../docs/vision.wasm"))),
);
function test(seed) {
  const l = new Life(brain, seed),
    s = l.world,
    b = s.bodies[0],
    food = s.fruit[0];
  const start = { x: b.x, y: b.y };
  let path = 0,
    first = null,
    straight = 0;
  while (s.tick < W.hz * 20) {
    const prev = { x: b.x, y: b.y };
    l.step();
    if (!first) {
      path += W.distance(prev, b);
      if (b.meals) {
        first = s.tick;
        straight = W.distance(start, b) / path;
      }
    }
  }
  const result = {
    seed,
    firstMeal: first / W.hz,
    directness: straight,
    firstBitten: s.events.some((e) => e.type === "bite" && e.tick < 16 * W.hz),
    rightFruit: s.events.some(
      (e) => e.type === "eat" && e.item === food.id && e.tick < 6 * W.hz,
    ),
  };
  const challenge = l.forBody(1);
  if (!challenge) return result;
  const [a, bare] = compare(challenge, brain);
  return { ...result, remember: a.result.type, forget: bare.result.type };
}
if (require.main === module) {
  const first = Number(process.argv[2] ?? 87),
    count = Number(process.argv[3] ?? 1);
  if (!Number.isSafeInteger(count) || count < 1)
    throw Error("Use a positive number of ponds.");
  const cases = Array.from({ length: count }, (_, i) => test(first + i));
  if (count === 1) console.log(cases[0]);
  else {
    const sum = (f) => cases.reduce((s, q) => s + Number(f(q)), 0);
    const both = (a, b) => sum((q) => q.remember === a && q.forget === b);
    const fed = sum((q) => q.rightFruit);
    console.log(
      JSON.stringify(
        {
          first,
          count,
          brain: brain.seed,
          firstFruitBeforeAttack: fed,
          meanTimeToFirstFruit: fed
            ? sum((q) => (q.rightFruit ? q.firstMeal : 0)) / fed
            : null,
          meanDirectness: fed
            ? sum((q) => (q.rightFruit ? q.directness : 0)) / fed
            : null,
          firstBitten: sum((q) => q.firstBitten),
          returnsWithMemory: sum((q) => !!q.remember),
          onlyRememberEscapes: both("miss", "bite"),
          onlyForgetEscapes: both("bite", "miss"),
          bothEscape: both("miss", "miss"),
          bothBitten: both("bite", "bite"),
        },
        null,
        2,
      ),
    );
  }
}
module.exports = { test };

// A matched supply experiment in the same headless host as the live page.
const { readFileSync } = require("node:fs");
const assert = require("node:assert/strict");
const W = require("../docs/living-world.js");
const binary = readFileSync(require.resolve("../docs/vision.wasm"));
const brain = require("../docs/creature-brain.js").compile(
  require("../docs/brains/197011.json"),
  new WebAssembly.Module(binary),
);

const run = W.begin(brain, 31415);
for (let i = 0; i < 32; i++) W.tick(run, brain);
W.fork(run);
for (let i = 0; i < 4; i++) W.tick(run, brain);
assert.deepEqual(run.control, run.current);
W.finish(run, "retry");
W.apply(run.current, brain, { type: "supply", level: 0 });
const show = () => {
  const row = (world) => {
    const n = W.census(world);
    return [
      n.living,
      Object.keys(n.families).length,
      n.births - run.origin.counts.births,
    ];
  };
  console.log(
    run.current.tick,
    ...row(run.control),
    " | ",
    ...row(run.current),
  );
};
console.log("Step  Unchanged (alive, families, births)  |  No replenishment");
show();
for (let i = 0; i < 128; i++) {
  W.tick(run, brain);
  if ((i + 1) % 32 === 0) show();
}
assert.deepEqual(W.restore(JSON.stringify(run), brain), run);

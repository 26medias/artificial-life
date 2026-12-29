// Verify that the target and neighbor illuminate matched receptors, then
// measure how much removing the target changes a single steering request.
"use strict";
const assert = require("node:assert/strict");
const T = require("../examples/timing.cjs");
const C = require("../docs/second-chances.js");
const S = require("../docs/pond-sight.js");

function target(r) {
  return r.item.indices.map((i) => [
    i,
    ...r.view.obs.spectrum.slice(i * 6, i * 6 + 6),
  ]);
}

function neighbor(r, offset) {
  const other = r.surfaces.find((p) => p.kind === "body");
  return other.indices
    .map((i) => [
      (i - offset + 64) % 64,
      ...r.view.obs.spectrum.slice(i * 6, i * 6 + 6),
    ])
    .sort((a, b) => a[0] - b[0]);
}

function measure(r) {
  // Components along and perpendicular to the line away from the biter.
  const dx = r.body.x - r.item.p.x,
    dy = r.body.y - r.item.p.y,
    d = Math.hypot(dx, dy);
  const components = (m) => [
    (m.x * dx + m.y * dy) / d,
    (m.x * dy - m.y * dx) / d,
  ];
  return [
    ...components(r.view.command),
    ...components(r.without.command),
    r.item.weight,
  ];
}
function test(brain, seed) {
  const s = C.quiet(brain, seed, "before");
  const alone = S.inspect(s, 1, brain, "hunter-" + s.hunter.id),
    rays = target(alone);
  assert.ok(rays.length > 0);
  const scene = S.setup(s, brain);
  const blocked = S.inspect(scene.start, 1, brain, scene.key);
  assert.deepEqual(blocked.item.indices, []);
  assert.deepEqual(blocked.view.obs, blocked.without.obs);
  assert.deepEqual(blocked.view.command, blocked.without.command);
  const adjacent = neighbor(blocked, 0);
  const row = {
    seed,
    biter: rays.map((r) => r[0]),
    neighbor: adjacent.map((r) => r[0]),
    alone: measure(alone),
    blocked: measure(blocked),
  };
  for (const offset of [-12, -4, 4, 12]) {
    const world = S.place(scene, offset);
    const v = S.inspect(world, 1, brain, scene.key);
    assert.deepEqual(target(v), rays);
    assert.deepEqual(neighbor(v, offset), adjacent);
    const back = new Float32Array(384);
    for (const [index, ...bands] of adjacent)
      back.set(bands, 6 * ((index + offset + 64) % 64));
    assert.deepEqual(v.without.obs.spectrum, back);
    for (const [index, ...bands] of rays) back.set(bands, 6 * index);
    assert.deepEqual(v.view.obs.spectrum, back);
    row[offset] = measure(v);
  }
  return row;
}
if (require.main === module) {
  const [policy = 197011, first = 87, count = 1] = process.argv
    .slice(2)
    .map(Number);
  if (
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    count + first > 2 ** 32
  )
    throw RangeError("Choose a valid pond range.");
  const brain = T.compile(policy);
  const rows = Array.from({ length: count }, (_, i) => test(brain, first + i));
  console.log(JSON.stringify({ policy, first, count, rows }));
}
module.exports = { test };

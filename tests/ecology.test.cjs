const { test } = require("node:test");
const assert = require("node:assert/strict");
const { models, run, eco: E } = require("../tools/ecosystem.cjs");
test("save/load preserves births, mutations and future decisions", () => {
  const a = E.create(31);
  a.mode = "binary";
  run(a, 283);
  assert.ok(a.births > 0);
  const b = E.restore(JSON.stringify(a));
  run(a, 375, 420);
  run(b, 375, 420);
  assert.equal(JSON.stringify(a), JSON.stringify(b));
  assert.equal(a.agents.length, 20 + a.births - a.deaths);
  assert.ok(a.agents.some((x) => x.generation > 0));
});
test("unfamiliar snapshot formats and broken memory vectors are rejected", () => {
  assert.throws(() => E.restore('{"version":0}'));
  const s = E.create(1, 1);
  s.agents[0].memory.hidden = [1];
  assert.throws(() => E.restore(JSON.stringify(s)));
});
test("a switch does not reveal the dangerous color to the brain", () => {
  const s = E.create(),
    t = E.restore(JSON.stringify(s));
  E.reverse(t);
  const a = s.agents[0],
    b = t.agents[0];
  assert.deepEqual(E.perceive(s, a).obs, E.perceive(t, b).obs);
  assert.deepEqual(a.memory, b.memory);
});
test("a bite changes private recall, a newborn inherits traits and no experiences", () => {
  const s = E.create(7, 2),
    a = s.agents[0],
    b = s.agents[1];
  E.learn(s, a, 1, true, models.contact);
  assert.equal(E.risk(s, a, 1), 1);
  assert.equal(E.risk(s, b, 1), 0);
  s.freeze = true;
  E.learn(s, a, -1, true, models.contact);
  assert.equal(E.risk(s, a, 1), 1);
  s.mutation = false;
  const child = E.spawn(s, a, a);
  assert.deepEqual(child.genes, a.genes);
  assert.notEqual(child.genes, a.genes);
  assert.equal(child.policy, a.policy);
  assert.equal(child.memory.hidden, null);
  assert.equal(child.parent, a.id);
  assert.equal(child.experience.length, 0);
  s.mutation = true;
  assert.notDeepEqual(E.spawn(s, b, b).genes, b.genes);
});
test("rocks occlude vision, scent disperses and fades", () => {
  const s = E.create(2, 1);
  s.rocks = [{ x: 2, y: 1, r: 0.22 }];
  const a = s.agents[0];
  a.x = 1.5;
  a.y = 1;
  s.plants = [{ x: 2.5, y: 1, flavor: 0, mass: 1 }];
  s.visitors = [];
  E.perceive(s, a);
  assert.notEqual(a.tracking, "sight");
  s.rocks = [];
  E.perceive(s, a);
  assert.equal(a.tracking, "sight");
  run(s, 9);
  assert.ok(s.scent.filter((v) => v > 0).length > 1);
  const peak = Math.max(...s.scent);
  s.plants = [];
  run(s, 18);
  assert.ok(Math.max(...s.scent) < peak);
});
test("starvation can end a lineage without resetting the world", () => {
  const s = E.create(7, 3);
  s.plants = [];
  s.visitors = [];
  run(s, 1300);
  assert.equal(s.agents.length, 0);
  assert.equal(s.deaths, 3);
  run(s, 5);
  assert.equal(s.tick, 1305);
});
test("standalone controller is isolated, rotation equivariant and restorable", () => {
  const api = require("../docs/controller.js");
  const options = {
    policy: models.policies.cost4.seed2,
    contact: models.contact,
  };
  const input = {
    self: { x: 0, y: 0 },
    visitor: { x: 0.7, y: 0, hue: 1 },
    goal: { x: 0.1, y: 0.1 },
  };
  const a = api.create(options),
    b = api.create(options);
  a.contact(1, true);
  assert.equal(b.act(input).recall, 0);
  assert.ok(a.act(input).recall > 0.9);
  const c = api.create({ ...options, state: a.save() });
  assert.deepEqual(c.act(input), a.act(input));
  const d = api.create(options),
    e = api.create(options);
  const [x, y] = d.act(input).move;
  const [rx, ry] = e.act({
    ...input,
    visitor: { x: 0, y: 0.7, hue: 1 },
    goal: { x: -0.1, y: 0.1 },
  }).move;
  assert.ok(Math.abs(x - ry) < 1e-10 && Math.abs(y + rx) < 1e-10);
});

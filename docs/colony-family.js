// Branch the original population at a real birth. No changes to policy weights,
// senses, birth rules or attention. "Copy" only fills one existing memory slot.
"use strict";
const ColonyFamily = (() => {
  const E = typeof module === "undefined" ? Ecosystem : require("./ecology.js");
  const at = (world, id) => world.agents.find((a) => a.id === id);
  const birth = 240,
    span = 100;
  function start(seed, models, childId = null) {
    const s = E.create(seed);
    while (s.tick < birth) E.tick(s, models);
    const found = s.agents
      .filter(
        (a) => a.age === 0 && a.parent && at(s, a.parent).memory.last != null,
      )
      .sort((a, b) => a.id - b.id);
    const child =
      childId === null ? found[0] : found.find((a) => a.id === childId);
    if (!child) return null;
    return { world: s, child: child.id, parent: child.parent };
  }
  function branch(
    snapshot,
    { copy = false, flip = false, opposite = false } = {},
  ) {
    if (copy && opposite) throw Error("Choose a single starting memory");
    const s = structuredClone(snapshot.world);
    const child = at(s, snapshot.child),
      parent = at(s, snapshot.parent);
    if (copy) child.memory.last = parent.memory.last;
    if (opposite) child.memory.last = -parent.memory.last;
    if (flip) E.reverse(s);
    return { world: s, child, parent };
  }
  // Include every family selected at birth, even if the child subsequently dies.
  function follow(snapshot, models, options = {}, record = null) {
    const { world, child, parent } = branch(snapshot, options);
    const result = { firstBite: null, bites: 0, feeding: 0, alive: true };
    record?.(world, child, parent);
    for (let i = 1; i <= span; i++) {
      E.tick(world, models);
      if (child.bites && result.firstBite === null) result.firstBite = i;
      result.bites = child.bites;
      if (child.food > 0) result.feeding++;
      result.alive = world.agents.includes(child);
      record?.(world, child, parent);
      if (!result.alive) break;
    }
    return { world, result };
  }
  return { start, branch, follow, birth, span };
})();
if (typeof module !== "undefined") module.exports = ColonyFamily;

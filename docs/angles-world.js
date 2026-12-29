// A live trial uses the network. A recorded ancestor instead replays its
// original commands through the same contact, movement and energy rules.
"use strict";
const AngleWorld = (() => {
  const B =
    typeof module === "undefined" ? BloomWorld : require("./bloom-world.js");
  const kinds = ["quarter", "eighth", "drift", "rooted", "hidden"];
  const degrees = [45, 90, 135, 180];
  function options(kind) {
    if (!kinds.includes(kind)) throw new RangeError("Choose a live treatment");
    return {
      walk: kind !== "rooted",
      growth: kind === "quarter" ? 0.25 : 0.125,
      drift: kind === "drift",
      recall: kind !== "hidden",
    };
  }
  function body(raw, arm) {
    if (!Number.isInteger(arm) || !degrees[arm])
      throw new RangeError("Unknown arm angle");
    const slots = [0, arm + 1];
    const offsets = slots.map((i) => raw.points[i].slice());
    return { ...raw, slots, offsets, steps: 48 };
  }
  function live(data, brain, kind, arm = 3, i = data.example) {
    if (data.version !== 1 || brain.seed !== data.network || !data.worlds[i])
      throw new Error("Unknown shore or brain");
    const raw = data.worlds[i];
    const world = body(
      {
        ...raw,
        index: i,
        texture: B.array(raw.texture, 384),
        draws: B.array(raw.draws, 48),
        noise: B.array(raw.noise, 48 * 12),
      },
      arm,
    );
    const rows = B.run(world, brain, options(kind));
    return { kind, world, rows };
  }
  function bytes(text, n, max) {
    const raw = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    if (raw.length !== n || raw.some((v) => v > max))
      throw Error("Invalid recorded sequence");
    return raw;
  }
  function population(record) {
    const { size, changes, network, population: id } = record;
    if (
      record.version !== 1 ||
      network !== 187102 ||
      changes !== 24 ||
      size !== 64 ||
      record.steps !== 48 ||
      !Number.isInteger(id) ||
      id < 1 ||
      id > 16 ||
      record.grounds.length !== changes
    )
      throw Error("Unknown family record");
    const trees = {};
    for (const key of [...kinds, "neutral"]) {
      const source = record.trees[key];
      if (source.length !== changes + 1)
        throw Error("Incomplete family history");
      trees[key] = source.map((entry, t) => {
        const angles = bytes(entry.angles, size, 3);
        const counts = degrees.map(
          (_, j) => angles.filter((k) => k === j).length,
        );
        const batch = { angles, counts };
        if (t < changes) {
          batch.parents = bytes(entry.parents, size, size - 1);
          batch.children = Array.from({ length: size }, () => []);
          batch.parents.forEach((p, i) => batch.children[p].push(i));
          if (key !== "neutral") {
            batch.steps = bytes(entry.steps, size, 48);
            batch.alive = bytes(entry.alive, size, 1);
            batch.actions = bytes(entry.actions, 12 * size, 255);
            if (batch.steps.includes(0)) throw Error("Missing lifetime");
          }
        }
        return batch;
      });
    }
    const grounds = record.grounds.map((g) => ({
      starts: B.array(g.bodies, 14 * size),
      patches: bytes(g.patches, 32 * size, 255),
    }));
    return { id, trees, grounds, size, changes };
  }
  function ancestry(pop, kind, t, i) {
    const tree = pop.trees[kind];
    if (!tree?.[t] || !Number.isInteger(i) || i < 0 || i >= pop.size)
      throw new RangeError("Choose a recorded descendant");
    const line = [];
    while (t >= 0) {
      const generation = tree[t],
        prev = tree[t - 1],
        parent = prev?.parents[i];
      line.unshift({
        t,
        i,
        angle: generation.angles[i],
        parent,
        changed: !!(prev && prev.angles[parent] !== generation.angles[i]),
        children: generation.children?.[i],
        steps: generation.steps?.[i],
        alive: generation.alive?.[i],
      });
      t--;
      i = parent;
    }
    return line;
  }
  // Member indices along all branches, irrespective of later mutations.
  // Index by the actual generation, leaving earlier generations empty.
  function descendants(pop, kind, t, i) {
    const lineage = ancestry(pop, kind, t, i);
    const tree = pop.trees[kind];
    const members = Array.from({ length: tree.length }, () => []);
    members[t].push(lineage.at(-1).i);
    for (let k = t; k < tree.length - 1; k++) {
      members[k + 1] = members[k]
        .flatMap((j) => tree[k].children[j])
        .sort((a, b) => a - b);
    }
    return members;
  }
  function moves(pop, kind, t, i) {
    const group = pop.trees[kind]?.[t];
    if (!group?.actions || !(Number.isInteger(i) && i >= 0 && i < pop.size))
      throw new RangeError("This census has no recorded life");
    const codes = group.actions.subarray(12 * i, 12 * (i + 1));
    return Array.from(
      { length: group.steps[i] },
      (_, j) => (codes[j >> 2] >> ((j % 4) * 2)) & 3,
    );
  }
  function replay(pop, kind, t, i) {
    const commands = moves(pop, kind, t, i),
      g = pop.trees[kind][t],
      ground = pop.grounds[t];
    const start = ground.starts.slice(i * 14, (i + 1) * 14);
    const texture = [],
      harmless = [];
    for (let j = 0; j < 64; j++) {
      const value = (ground.patches[i * 32 + (j >> 1)] >> ((j % 2) * 4)) & 15;
      harmless.push(value >> 3);
      // An archived surface needs only a drawing color. It is never fed
      // back into a brain. Reconstruct the physical effects from bit 3.
      texture.push(value & 7, 0, 0, 0, 0, 0);
    }
    const world = body(
      {
        index: t * pop.size + i,
        position: start.slice(0, 2),
        stores: start.slice(2, 4),
        points: Array.from({ length: 5 }, (_, j) =>
          start.slice(4 + 2 * j, 6 + 2 * j),
        ),
        texture,
        harmless,
      },
      g.angles[i],
    );
    const rows = [];
    let state = B.start(world);
    const mode = options(kind);
    for (const action of commands) {
      const row = B.resolve(world, state, { action, state: null }, mode);
      rows.push(row);
      state = row.next;
    }
    if (
      +state.alive !== g.alive[i] ||
      (state.alive && rows.length !== world.steps)
    )
      throw Error("The recovered life disagrees with the archive");
    return { kind, world, rows };
  }
  return {
    kinds,
    degrees,
    options,
    live,
    population,
    ancestry,
    descendants,
    moves,
    replay,
  };
})();
if (typeof module !== "undefined") module.exports = AngleWorld;

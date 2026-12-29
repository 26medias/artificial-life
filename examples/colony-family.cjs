// Did a parent's last warning help? Run one family or all eligible births in
// a consecutive series of worlds (one newborn per world). See ECOSYSTEM.md.
"use strict";
const { models } = require("../tools/ecosystem.cjs");
const { start, follow, birth, span } = require("../docs/colony-family.js");
function trial(seed, childId = null, control = false) {
  const snapshot = start(seed, models, childId);
  if (!snapshot) return { seed, child: null };
  const { child, parent, world } = snapshot;
  const policy = world.agents.find((a) => a.id === child).policy;
  const condition = (flip) => {
    const empty = follow(snapshot, models, { flip }).result;
    const copy = follow(snapshot, models, { copy: true, flip }).result;
    if (!control) return { empty, copy };
    return {
      empty,
      copy,
      opposite: follow(snapshot, models, { opposite: true, flip }).result,
    };
  };
  return {
    seed,
    child,
    parent,
    policy,
    stable: condition(false),
    switched: condition(true),
  };
}
function compare(rows, condition) {
  const result = {
    families: 0,
    both: 0,
    neither: 0,
    onlyEmpty: 0,
    onlyCopy: 0,
  };
  for (const row of rows) {
    if (row.child === null) continue;
    const { empty, copy } = row[condition];
    const k = empty.bites
      ? copy.bites
        ? "both"
        : "onlyEmpty"
      : copy.bites
        ? "onlyCopy"
        : "neither";
    result.families++;
    result[k]++;
  }
  return result;
}
if (require.main === module) {
  const { positionals, values } = require("node:util").parseArgs({
    allowPositionals: true,
    options: { control: { type: "boolean" } },
  });
  const first = Number(positionals[0] ?? 20001),
    count = Number(positionals[1] ?? 1),
    id = positionals[2] === undefined ? null : Number(positionals[2]);
  if (
    positionals.length > 3 ||
    !Number.isSafeInteger(first) ||
    first < 0 ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    first + count > 2 ** 32 ||
    (id !== null && (count !== 1 || !Number.isSafeInteger(id) || id <= 0))
  )
    throw Error(
      "Expected a world number, count and optional child number for a single world",
    );
  const rows = Array.from({ length: count }, (_, i) =>
    trial(first + i, id, values.control),
  );
  console.log(
    JSON.stringify(
      {
        first,
        count,
        birth,
        span,
        stable: compare(rows, "stable"),
        switched: compare(rows, "switched"),
        rows,
      },
      null,
      2,
    ),
  );
}
module.exports = { trial, compare };

// Replay a single body from the exact archive used for the paper's measurements.
// Physical site numbers are used only for checking and drawing the record.
"use strict";
const RouteBook = (() => {
  const policies = ["plan", "immediate", "rewired", "random"];
  const labels = {
    plan: "Plan",
    immediate: "One step",
    rewired: "Rewired",
    random: "Random",
  };
  function check(condition, message = "Inconsistent route recording") {
    if (!condition) throw new Error(message);
  }
  function bytes(value, length) {
    const raw = atob(value);
    check(raw.length === length, "Wrong trace length");
    return Uint8Array.from(raw, (c) => c.charCodeAt(0));
  }
  function parse(archive, body, appearance) {
    const { spec, design, spaces } = archive.settings;
    const { worlds, explore, steps } = design;
    const { shape, ports } = spaces[body];
    const size = shape.reduce((a, b) => a * b, 1);
    const actions = ports || 2 * shape.length;
    const data = archive.records[body + "." + appearance];
    const row = actions + 8;
    const recordings = {};
    for (const name of policies) {
      recordings[name] = data[name].map((raw) =>
        bytes(raw, steps * worlds * row),
      );
    }
    return {
      spec,
      shape,
      size,
      actions,
      worlds,
      explore,
      steps,
      row,
      body,
      appearance,
      recordings,
      start: bytes(data.start, worlds),
      targets: bytes(data.targets, worlds * 2),
      history: bytes(data.explore, explore * worlds * row),
      wiring: bytes(data.wiring, worlds * actions),
      paths: ports ? bytes(data.paths, worlds * size * ports) : null,
    };
  }

  function movement(batch, index) {
    const { shape, actions, size, wiring, paths } = batch;
    const motors = Array.from(
      wiring.slice(index * actions, (index + 1) * actions),
    );
    check(new Set(motors).size === actions && Math.max(...motors) < actions);
    return Array.from({ length: size }, (_, site) =>
      motors.map((motor) => {
        if (paths) return paths[(index * size + site) * actions + motor];
        const axis = motor % shape.length;
        const stride = shape.slice(axis + 1).reduce((a, b) => a * b, 1);
        const before = Math.floor(site / stride) % shape[axis];
        const after =
          (before + (motor < shape.length ? 1 : -1) + shape[axis]) %
          shape[axis];
        return site + (after - before) * stride;
      }),
    );
  }

  function read(batch, index, raw, t) {
    const offset = (t * batch.worlds + index) * batch.row;
    const [command, arrival, a, b, x, y, key, fresh, ...immediate] =
      raw.subarray(offset, offset + batch.row);
    return {
      command,
      arrival,
      intake: [a, b],
      stores: [x, y],
      key,
      fresh,
      immediate,
    };
  }
  function individual(batch, index) {
    check(
      Number.isInteger(index) && index >= 0 && index < batch.worlds,
      "Unknown world",
    );
    const { actions, spec, explore, steps, size } = batch;
    const graph = movement(batch, index);
    const targets = Array.from(batch.targets.slice(index * 2, index * 2 + 2));
    const start = batch.start[index];
    check(targets[0] !== targets[1] && Math.max(...targets, start) < size);
    const trace = (raw, n) =>
      Array.from({ length: n }, (_, i) => read(batch, index, raw, i));
    const past = trace(batch.history, explore);
    const branches = {};
    for (const policy of policies) {
      branches[policy] = batch.recordings[policy].map((raw) =>
        trace(raw, steps),
      );
    }
    return { start, graph, targets, past, branches, actions, spec };
  }

  // First bind the previous command's effect, then evaluate the next command.
  function empty(life) {
    return {
      site: life.start,
      stores: [1, 1],
      previous: null,
      nodes: [],
      writes: 0,
      errors: 0,
      samples: 0,
    };
  }
  function copy(state) {
    return {
      ...state,
      stores: [...state.stores],
      nodes: state.nodes.map((n) => ({ ...n, links: [...n.links] })),
    };
  }
  function observe(life, state, row) {
    const { capacity } = life.spec;
    const { nodes, previous, site } = state;
    const { key, fresh } = row;
    check(key < capacity && fresh <= 1);
    if (fresh) {
      check(key === state.writes % capacity, "Wrong replacement order");
      if (nodes[key])
        for (const node of nodes) {
          node.links.forEach((edge, i) => {
            if (edge?.to === key) node.links[i] = null;
          });
        }
      nodes[key] = {
        origin: site,
        links: Array(life.actions).fill(null),
        uses: 0,
      };
      state.writes++;
    }
    check(!!nodes[key], "Unoccupied memory address");
    if (nodes[key].origin !== site) state.errors++;
    nodes[key].uses++;
    state.samples++;
    if (previous && !(fresh && previous.key === key)) {
      nodes[previous.key].links[previous.command] = {
        to: key,
        intake: previous.intake,
      };
    }
  }
  function advance(life, state, row) {
    check(
      life.graph[state.site][row.command] === row.arrival,
      "Impossible movement",
    );
    for (let need = 0; need < 2; need++) {
      check(row.intake[need] === Number(life.targets[need] === row.arrival));
      check(
        row.stores[need] === Math.min(1, state.stores[need] + row.intake[need]),
      );
    }
    state.site = row.arrival;
    state.stores = [...row.stores];
    state.previous = row;
  }
  function explore(life, n = life.past.length) {
    check(Number.isInteger(n) && n >= 0 && n <= life.past.length);
    const state = empty(life);
    for (let i = 0; i < n; i++) {
      const row = life.past[i];
      observe(life, state, row);
      check(
        row.immediate.every((value) => !value),
        "Intake has value with full stores",
      );
      advance(life, state, row);
    }
    return state;
  }
  // A separate integer distance calculation. Only a stored destination and
  // its measured intake can influence the ranking. Tied choices are recorded.
  function score(life, state, row, policy) {
    const { nodes, stores } = state;
    const { depth, discount } = life.spec;
    const horizon = policy === "immediate" ? 1 : depth;
    const target = (edge) =>
      (edge.to + Number(policy === "rewired")) % nodes.length;
    const pays = (edge) =>
      edge && edge.intake.some((count, i) => count && !stores[i]);
    const one = nodes.map((node) =>
      node.links.map((edge) => (pays(edge) ? 1 : Infinity)),
    );
    check(
      row.immediate.every((v, i) => v === Number(one[row.key][i] === 1)),
      "Immediate predictions disagree",
    );
    let costs = one;
    if (policy === "random")
      costs = nodes.map((node) => node.links.map(() => Infinity));
    else
      for (let k = 1; k < horizon; k++) {
        const shortest = costs.map((values) => Math.min(...values));
        costs = nodes.map((node, i) =>
          node.links.map((edge, j) =>
            edge ? Math.min(one[i][j], 1 + shortest[target(edge)]) : Infinity,
          ),
        );
      }
    const distances = costs[row.key];
    const distance = distances[row.command];
    check(
      distance === Math.min(...distances),
      "Command skipped a better prediction",
    );
    const scores = distances.map((length) =>
      Number.isFinite(length) ? discount ** (length - 1) : 0,
    );
    // If continuations tie, give one possible explanation of the first
    // command. Only the first command is actually chosen at this instant.
    const path = [];
    if (Number.isFinite(distance)) {
      let address = row.key,
        command = row.command;
      for (let k = distance; k >= 1; k--) {
        const edge = nodes[address].links[command];
        check(!!edge);
        const next = k === 1 ? edge.to : target(edge);
        path.push({ address, command, next });
        if (k === 1) check(pays(edge));
        else {
          address = next;
          command = costs[next].indexOf(k - 1);
          check(command >= 0, "Cannot reconstruct continuation");
        }
      }
    }
    return { scores, path, distances };
  }

  function branch(life, policy, need, base = explore(life)) {
    check(policies.includes(policy) && (need === 0 || need === 1));
    const state = copy(base);
    state.stores[need] = 0;
    return life.branches[policy][need].map((row) => {
      observe(life, state, row);
      const frame = { ...copy(state), row, ...score(life, state, row, policy) };
      advance(life, state, row);
      return frame;
    });
  }
  function during(life, step) {
    const state = explore(life, step);
    const row = life.past[step];
    check(!!row);
    observe(life, state, row);
    const frame = { ...copy(state), row, ...score(life, state, row, "random") };
    advance(life, state, row);
    return frame;
  }
  function arrival(life, policy, need) {
    return (
      life.branches[policy][need].findIndex((row) => row.stores[need] === 1) + 1
    );
  }
  return {
    parse,
    individual,
    policies,
    labels,
    explore,
    branch,
    during,
    arrival,
  };
})();
if (typeof module !== "undefined") module.exports = RouteBook;

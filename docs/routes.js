"use strict";

const RouteLab = (() => {
  const $ = (id) => document.getElementById(id);
  const book = RouteBook;
  const start = {
    body: "plane",
    world: 9,
    textures: "distinct",
    need: 0,
    policy: "plan",
    move: 1,
  };
  const url = new URL(location.href);
  const state = { ...start };
  const summary = $("summary");
  const guided = {
    plane: "Plane · 5 × 5 sites",
    volume: "Volume · 3 slices of 3 × 3",
    network: "Network · 24 sites",
  };
  const colors = {
    teal: "#006c5a",
    green: "#006652",
    goal: "#b65313",
    pale: "#ddede5",
    old: "#7eaaa0",
    ink: "#132f2e",
    muted: "#526b66",
    faint: "#c9dad4",
    line: "#91aba1",
    focus: "#444fa5",
  };
  let archive, batch, life, branch;
  const batches = new Map();
  function put(parent, tag, text, attrs = {}) {
    const part = document.createElement(tag);
    if (text !== null) part.textContent = text;
    for (const [key, value] of Object.entries(attrs))
      part.setAttribute(key, value);
    parent.append(part);
    return part;
  }
  function svg(parent, tag, attrs = {}, text = null) {
    const child = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (text !== null) child.textContent = text;
    for (const [key, value] of Object.entries(attrs))
      child.setAttribute(key, value);
    parent.append(child);
    return child;
  }
  function textAt(layer, x, y, value, fill, size = 12, weight = 500) {
    return svg(
      layer,
      "text",
      {
        x,
        y,
        fill,
        "font-size": size,
        "font-weight": weight,
        "text-anchor": "middle",
        "dominant-baseline": "central",
      },
      value,
    );
  }
  function coordinates(i) {
    if (state.body === "plane")
      return [67 + (i % 5) * 58, 43 + Math.floor(i / 5) * 58];
    if (state.body === "network") {
      const theta = (2 * Math.PI * i) / 24 - Math.PI / 2;
      return [183 + 136 * Math.cos(theta), 159 + 136 * Math.sin(theta)];
    }
    const layer = Math.floor(i / 9);
    return [
      (layer === 2 ? 140 : 55 + layer * 170) + (i % 3) * 43,
      44 + Math.floor((i % 9) / 3) * 43 + (layer === 2 ? 152 : 0),
    ];
  }
  function circle(layer, [cx, cy], r, fill, stroke = "none", width = 1) {
    return svg(layer, "circle", {
      cx,
      cy,
      r,
      fill,
      stroke,
      "stroke-width": width,
    });
  }
  function segment(
    layer,
    p,
    q,
    color,
    width,
    arrow = 0,
    dashed = false,
    trim = 0,
  ) {
    const [x, y] = p,
      [a, b] = q,
      len = Math.hypot(a - x, b - y);
    const style = {
      fill: "none",
      stroke: color,
      "stroke-width": width,
      "stroke-linecap": "round",
      "stroke-dasharray": dashed ? "6 5" : "none",
    };
    if (len < 1) {
      svg(layer, "path", {
        ...style,
        d: "M" + x + " " + (y - 9) + " c -31 -17 32 -17 8 2",
      });
      if (arrow)
        svg(layer, "path", {
          d: "M" + (x + 5) + " " + (y - 5) + "l3 -10 6 6Z",
          fill: color,
        });
      return;
    }
    const dx = (a - x) / len,
      dy = (b - y) / len,
      t = Math.min(trim, len * 0.26);
    const endX = a - t * dx,
      endY = b - t * dy;
    svg(layer, "line", {
      x1: x + dx * t,
      y1: y + dy * t,
      x2: endX - dx * arrow * 0.65,
      y2: endY - dy * arrow * 0.65,
      ...style,
    });
    if (arrow) {
      const baseX = endX - dx * arrow,
        baseY = endY - dy * arrow,
        w = 0.57 * arrow;
      svg(layer, "polygon", {
        points: [
          endX,
          endY,
          baseX - dy * w,
          baseY + dx * w,
          baseX + dy * w,
          baseY - dx * w,
        ].join(" "),
        fill: color,
      });
    }
  }
  function edge(
    layer,
    a,
    b,
    color,
    width,
    arrow = 0,
    dashed = false,
    trim = 0,
  ) {
    // A wrapped step leaves one edge and enters at the opposite edge.
    const span = state.body === "plane" ? 232 : 86;
    if (
      state.body !== "network" &&
      ((Math.abs(a[0] - b[0]) === span && a[1] === b[1]) ||
        (Math.abs(a[1] - b[1]) === span && a[0] === b[0]))
    ) {
      const margin = state.body === "volume" ? 29 : 35;
      const v = [
        Math.sign(a[0] - b[0]) * margin,
        Math.sign(a[1] - b[1]) * margin,
      ];
      segment(layer, a, [a[0] + v[0], a[1] + v[1]], color, width, 0, dashed, 0);
      segment(
        layer,
        [b[0] - v[0], b[1] - v[1]],
        b,
        color,
        width,
        arrow,
        dashed,
        trim,
      );
    } else segment(layer, a, b, color, width, arrow, dashed, trim);
  }
  function background(layer) {
    layer.replaceChildren();
    if (state.body === "volume") {
      for (let i = 0; i < 3; i++) {
        const [x, y] = coordinates(i * 9 + 4);
        svg(layer, "rect", {
          x: x - 65,
          y: y - 64,
          width: 130,
          height: 129,
          rx: 10,
          fill: "#f6f8f6",
        });
        textAt(layer, x - 41, y + 76, "Z" + (i + 1), colors.muted, 11);
      }
    }
    if (state.body === "network") {
      for (let i = 0; i < life.graph.length; i++)
        for (const dest of life.graph[i]) {
          segment(
            layer,
            coordinates(i),
            coordinates(dest),
            "#e6eeeb",
            1,
            4,
            false,
            14,
          );
        }
    }
  }
  function physical(frame, testing, step) {
    const layer = $("worldMap"),
      row = frame.row;
    const sites = life.graph.map((_, i) => coordinates(i));
    const size =
      state.body === "plane" ? 21 : state.body === "network" ? 12 : 15;
    background(layer);
    if (state.body !== "network") {
      sites.forEach(([x, y]) =>
        svg(layer, "rect", {
          x: x - size - 3,
          y: y - size - 3,
          width: 2 * size + 6,
          height: 2 * size + 6,
          rx: 7,
          fill: "#eef3f0",
        }),
      );
    }
    const before = testing
      ? [
          life.past.at(-1).arrival,
          ...branch.slice(0, step).map((f) => f.row.arrival),
        ]
      : [life.start, ...life.past.slice(0, step).map((r) => r.arrival)].slice(
          -9,
        );
    for (let i = 1; i < before.length; i++)
      edge(layer, sites[before[i - 1]], sites[before[i]], colors.old, 3);
    const goal =
      testing && !frame.stores[state.need] ? life.targets[state.need] : -1;
    const source = sites[frame.site],
      dest = sites[row.arrival];
    sites.forEach((p, i) => {
      const target = life.targets.indexOf(i);
      if (target >= 0) {
        if (i === goal) circle(layer, p, size + 4, "none", colors.goal, 2.4);
        circle(
          layer,
          p,
          size - 1,
          i === goal ? "#ffedd8" : "#fffaf1",
          "#c1875c",
          1.4,
        );
        textAt(
          layer,
          ...p,
          "AB"[target],
          colors.goal,
          state.body === "plane" ? 18 : 13,
          700,
        );
      } else if (i !== frame.site) {
        circle(
          layer,
          p,
          state.body === "network" ? 10 : 3.5,
          state.body === "network" ? "white" : colors.line,
          colors.line,
        );
      }
    });
    const here = life.targets.includes(frame.site);
    const from = here
      ? [source[0] + size * 0.72, source[1] - size * 0.72]
      : source;
    if (row.arrival !== frame.site)
      circle(
        layer,
        dest,
        life.targets.includes(row.arrival) ? size + 1 : 10,
        "none",
        colors.teal,
        1.9,
      );
    edge(
      layer,
      source,
      dest,
      colors.teal,
      3.8,
      10,
      false,
      life.targets.includes(row.arrival) ? size + 3 : 11,
    );
    circle(layer, from, here ? 6 : 10, colors.teal, "#fff", 2);
    // Keep the supply label visible even if an arrow crosses it.
    if (here) {
      circle(layer, source, size * 0.62, "white");
      textAt(
        layer,
        ...source,
        "AB"[life.targets.indexOf(frame.site)],
        colors.goal,
        size * 0.85,
        700,
      );
    }
    const label =
      "Site " +
      (frame.site + 1) +
      " to site " +
      (row.arrival + 1) +
      ". A at " +
      (life.targets[0] + 1) +
      ", B at " +
      (life.targets[1] + 1) +
      ".";
    layer.setAttribute("aria-label", label);
    $("physical").textContent = guided[state.body];
    $("direction").textContent = label;
  }
  function memory(frame) {
    const layer = $("memoryMap"),
      key = frame.row.key,
      nodes = frame.nodes;
    background(layer);
    if (state.body === "network") layer.replaceChildren();
    const points = nodes.map((node, id) => {
      const [x, y] = coordinates(node.origin);
      const ids = nodes
        .map((v, i) => (v.origin === node.origin ? i : -1))
        .filter((i) => i >= 0);
      if (ids.length < 2) return [x, y];
      const angle = (2 * Math.PI * ids.indexOf(id)) / ids.length;
      return [x + Math.cos(angle) * 11, y + Math.sin(angle) * 11];
    });
    life.graph.forEach((_, i) => circle(layer, coordinates(i), 3, "#e5eeeb"));
    nodes.forEach((node, i) =>
      node.links.forEach((link) => {
        if (link) edge(layer, points[i], points[link.to], colors.faint, 1.4);
      }),
    );
    const end = frame.path.at(-1)?.next;
    const plan = new Set(frame.path.map((p) => p.next));
    const mismatch = frame.site !== nodes[key].origin;
    for (const p of frame.path)
      edge(
        layer,
        points[p.address],
        points[p.next],
        colors.focus,
        3,
        8,
        true,
        15,
      );
    const size = state.body === "plane" ? 16 : 12;
    nodes.forEach((node, i) => {
      const p = points[i],
        matched = i === key;
      const col = matched
        ? mismatch
          ? colors.goal
          : colors.green
        : colors.focus;
      if (i === end) circle(layer, p, size + 3, "none", colors.focus, 1.8);
      const g = svg(layer, "g");
      svg(
        g,
        "title",
        {},
        "Record " +
          (i + 1) +
          " · first stored at site " +
          (node.origin + 1) +
          " · " +
          node.uses +
          " readings",
      );
      circle(
        g,
        p,
        size,
        matched ? col : plan.has(i) ? "#e3e3fb" : "#f3f7f4",
        matched || plan.has(i) ? col : colors.line,
        1.3,
      );
      textAt(
        g,
        ...p,
        i + 1,
        matched ? "white" : colors.ink,
        size === 16 ? 13 : 11,
        matched ? 700 : 500,
      );
    });
    const phrase =
      "Record " +
      (key + 1) +
      " first came from site " +
      (nodes[key].origin + 1) +
      ". ";
    $("coverage").textContent =
      nodes.length + " of " + life.spec.capacity + " records used";
    $("match").textContent =
      phrase + (mismatch ? "The body is elsewhere." : "It matches this site.");
    layer.setAttribute(
      "aria-label",
      phrase +
        "Possible continuation through records " +
        (frame.path.map((p) => p.next + 1).join(", ") || "none") +
        ".",
    );
  }
  function choices(frame, testing) {
    const row = frame.row;
    const policy = testing ? state.policy : "random";
    const ties = frame.scores.filter(
      (v) => v === frame.scores[row.command],
    ).length;
    $("scores").replaceChildren();
    $("prediction").textContent = "Value of each command";
    frame.scores.forEach((value, index) => {
      const chosen = row.command === index;
      const bar = put($("scores"), "div", null, {
        class: "bar" + (chosen ? " taken" : ""),
      });
      put(bar, "span", (chosen ? "→ " : "") + "M" + (index + 1));
      const meter = put(bar, "span", null, {
        class: "meter",
        "aria-hidden": "true",
      });
      put(meter, "span", "").style.width = 100 * value + "%";
      put(bar, "span", value.toFixed(3), { class: "value" });
    });
    const desc = $("explanation");
    desc.replaceChildren();
    put(
      desc,
      "strong",
      "M" +
        (1 + row.command) +
        (ties === 1
          ? " has the highest score."
          : " was drawn from " + ties + " tied commands."),
    );
    const steps = frame.path.length;
    const predicted =
      policy === "random"
        ? "This choice ignores predictions."
        : frame.stores[state.need]
          ? "Both stores are full. All actions tie."
          : steps
            ? "The record predicts intake in " +
              steps +
              " move" +
              (steps === 1 ? "" : "s") +
              "."
            : "No valued intake is visible within this rule’s horizon.";
    put(desc, "p", predicted);
    const explanation = {
      plan: "The body can look up to six moves ahead. It chooses again after each one.",
      immediate: "Only intake on the next move affects the choice.",
      rewired:
        "Continuation links shift by one record. Immediate intake predictions stay intact.",
      random: testing
        ? "Commands are sampled uniformly."
        : "Exploration continues while both stores are full.",
    };
    put(desc, "p", explanation[policy]);
    const conflict = frame.site !== frame.nodes[row.key].origin;
    summary.classList.toggle("error", conflict);
    const received = row.intake.findIndex(Boolean);
    const result =
      received < 0
        ? "This move brings no intake."
        : "This move brings nutrient " + "AB"[received] + ".";
    const event = conflict
      ? "The reading matches a record from a different place."
      : row.fresh
        ? "The body opens a new record."
        : "The body recognizes its current site.";
    const before = testing
      ? frame.stores[state.need]
        ? "Both stores are full."
        : "Store " + "AB"[state.need] + " is empty."
      : "Both stores are full.";
    summary.textContent = [before, event, result].join(" ");
  }
  function selectGroup(id, key) {
    for (const button of $(id).querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button.dataset.value === String(key));
    }
  }
  let push;
  function render() {
    const key = state.body + "." + state.textures;
    if (!batches.has(key))
      batches.set(key, book.parse(archive, state.body, state.textures));
    batch = batches.get(key);
    life = book.individual(batch, state.world - 1);
    branch = book.branch(life, state.policy, state.need);
    const test = state.move > 0;
    const index = test ? state.move - 1 : batch.explore - 1 + state.move;
    const frame = test ? branch[index] : book.during(life, index);
    $("body").value = state.body;
    $("world").value = state.world;
    $("policy").value = state.policy;
    selectGroup("textures", state.textures);
    selectGroup("need", state.need);
    selectGroup("moves", state.move);
    $("explore").value = test ? batch.explore + 1 : index + 1;
    $("clock").textContent = test
      ? "Move " + state.move + " of " + batch.steps
      : "Explore " + (index + 1) + " of " + batch.explore;
    $("explore").setAttribute(
      "aria-valuetext",
      test ? "Start of test" : $("clock").textContent,
    );
    physical(frame, test, index);
    memory(frame);
    choices(frame, test);
    for (const item of $("results").children) {
      const policy = item.dataset.value;
      const move = book.arrival(life, policy, state.need);
      item.querySelector("strong").textContent = move
        ? "Move " + move
        : "No refill";
    }
    selectGroup("results", state.policy);
    url.hash = location.hash;
    for (const k of Object.keys(start)) url.searchParams.set(k, state[k]);
    clearTimeout(push);
    if (test) history.replaceState(null, "", url);
    else push = setTimeout(() => history.replaceState(null, "", url), 120);
  }
  function error(reason) {
    $("notice").hidden = false;
    $("notice").textContent =
      "The route record could not be read. " + reason.message;
    $("controls").hidden = true;
  }
  function choose(update) {
    Object.assign(state, update);
    try {
      render();
    } catch (reason) {
      error(reason);
    }
  }
  function integer(key, lo, hi) {
    const value = url.searchParams.get(key);
    const n = Number(value);
    return value !== null &&
      value !== "" &&
      Number.isInteger(n) &&
      lo <= n &&
      n <= hi
      ? n
      : start[key];
  }
  function setup() {
    for (const [name, options] of Object.entries({
      body: Object.keys(guided),
      textures: ["distinct", "repeated"],
      policy: book.policies,
    })) {
      if (options.includes(url.searchParams.get(name)))
        state[name] = url.searchParams.get(name);
    }
    const { worlds, explore, steps } = archive.settings.design;
    state.world = integer("world", 1, worlds);
    state.move = integer("move", 1 - explore, steps);
    state.need = integer("need", 0, 1);
    for (let i = 1; i <= steps; i++)
      put($("moves"), "button", i, {
        type: "button",
        "data-value": i,
        "aria-label": "Move " + i,
      });
    for (const policy of book.policies) {
      const button = put($("results"), "button", null, {
        type: "button",
        "data-value": policy,
      });
      put(button, "span", book.labels[policy]);
      put(button, "strong", null);
    }
    for (const [id, name] of [
      ["moves", "move"],
      ["textures", "textures"],
      ["need", "need"],
      ["results", "policy"],
    ]) {
      for (const button of $(id).querySelectorAll("button"))
        button.addEventListener("click", () => {
          const value = button.dataset.value;
          choose({
            [name]: typeof start[name] === "number" ? Number(value) : value,
          });
        });
    }
    for (const k of ["body", "policy"])
      $(k).addEventListener("change", () => choose({ [k]: $(k).value }));
    $("world").addEventListener("change", () => {
      const world = $("world").valueAsNumber;
      choose({
        world:
          Number.isInteger(world) && world >= 1 && world <= worlds
            ? world
            : state.world,
      });
    });
    $("world").addEventListener("keydown", (event) => {
      if (event.key === "Enter") $("world").blur();
    });
    $("prev").addEventListener("click", () =>
      choose({ world: ((state.world + worlds - 2) % worlds) + 1 }),
    );
    $("next").addEventListener("click", () =>
      choose({ world: (state.world % worlds) + 1 }),
    );
    $("reset").addEventListener("click", () => choose(start));
    $("explore").addEventListener("input", () =>
      choose({ move: $("explore").valueAsNumber - explore }),
    );
    render();
    $("notice").hidden = true;
    $("controls").disabled = false;
    $("controls").hidden = false;
  }
  async function load() {
    const response = await fetch("records/routes/207101.json.gz");
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = new Uint8Array(await response.arrayBuffer());
    let stream = new Blob([data]).stream();
    if (data[0] === 0x1f && data[1] === 0x8b)
      stream = stream.pipeThrough(new DecompressionStream("gzip"));
    archive = await new Response(stream).json();
    setup();
    return archive;
  }
  const ready = load();
  ready.catch(error);
  return {
    ready,
    show: (options) => choose({ ...start, ...options }),
    current: () => ({ ...state }),
  };
})();

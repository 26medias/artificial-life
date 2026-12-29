// Only a viewer. Every birth, last living step and head count comes from
// examples/family-tree.cjs. Layout and portraits are for the reader.
"use strict";
(() => {
  const { tag, dot, halo, swimmer, mix, ramp, ease } = Encounter;
  const options = [
    ["leave", "Leave the food alone"],
    ["rich", "Replace food faster"],
    ["swap", "Swap which food hurts"],
    ["stop", "Stop replacing food"],
  ];
  const splitTime = 4.8;
  const when = [0, 1.8, 3.4, splitTime, 8.4, 12, 15.6];
  const ticks = [0, 8, 24, 32, 80, 128, 160];
  function clock(t, stage) {
    if (stage === ticks.length - 1) return ticks.at(-1);
    return mix(
      ticks[stage],
      ticks[stage + 1],
      ramp(t, when[stage], when[stage + 1]),
    );
  }
  function explain(stage, mode) {
    if (stage === 0)
      return [
        "Meet Mica.",
        "One of twelve swimmers in a crowded world. Mica needs energy to have a child. All food gives energy, but some food also hurts.",
      ];
    if (stage === 1)
      return [
        "A first child.",
        "Mica gives up half a full energy store. The baby inherits a slightly different set of brain connections. Its own memories start empty.",
      ];
    if (stage === 2)
      return [
        "A grandchild already.",
        "Mica’s first child has a baby too. Watch the next few steps. A faded ring means that swimmer died.",
      ];
    const story = {
      leave: [
        [
          "Same pond, same food.",
          "Food drifts past. As swimmers eat, new food appears. The pond has room for only sixteen swimmers at once.",
        ],
        [
          "The last one died.",
          "Injuries killed Mica on step 38. The last child died of injuries on step 78. Sixteen members of other families are still alive.",
        ],
        [
          "The pond is full.",
          "The other families filled all sixteen places. Counting the whole population would hide what happened to Mica’s family.",
        ],
        [
          "No descendants left.",
          "All six members of this family died. The pond still has sixteen swimmers. Try replacing food faster from step 32.",
        ],
      ],
      rich: [
        [
          "Food returns faster.",
          "We refill empty spaces more often. More food means more chances to raise a child, but the harmful kind returns faster too.",
        ],
        [
          "Just one left.",
          "On step 80 a single swimmer carries on the family. A great-grandchild of Mica, born just five steps ago.",
        ],
        [
          "Three are still alive.",
          "That lone survivor had children. Follow the bright branches to the right to see where the family grew.",
        ],
        [
          "Seven descendants alive.",
          "That one survivor on step 80 has seven living descendants. Mica died one step earlier than in the pond we left alone.",
        ],
      ],
      swap: [
        [
          "The safe food now hurts.",
          "The food that used to hurt is now safe. The adults still have their old memories. Newborns have to find out for themselves.",
        ],
        [
          "One great-grandchild.",
          "Mica ran out of energy on step 55. The last surviving relative is a child of Mica’s first grandchild.",
        ],
        [
          "Four are still alive.",
          "Some branches have already faded. The next 32 steps decide whether any of Mica’s family is left at the end.",
        ],
        [
          "Gone by step 142.",
          "The last descendant ran out of energy. Swapping the foods kept the family going longer here. Fourteen other swimmers remain.",
        ],
      ],
      stop: [
        [
          "Only leftovers.",
          "The world stops replacing food. What’s already in the water stays until it disappears or gets eaten.",
        ],
        [
          "Four in the whole pond.",
          "Mica’s last child ran out of energy on step 69. Now just four swimmers from other families remain.",
        ],
        [
          "The pond is empty.",
          "The last swimmer died on step 97. Without a survivor there can be no more births.",
        ],
        [
          "Nobody survived.",
          "First Mica’s family disappeared, then the whole population. Try replacing food faster from step 32.",
        ],
      ],
    };
    return story[mode][stage - 3];
  }

  // Place siblings next to one another. Use only births already observed, so
  // the four choices also have the same layout up to the intervention.
  function layout(nodes, w, h) {
    const positions = new Map(),
      byParent = new Map();
    for (const n of nodes) {
      if (!byParent.has(n.parent)) byParent.set(n.parent, []);
      byParent.get(n.parent).push(n);
    }
    let levels = [[nodes[0]]];
    for (;;) {
      const next = levels.at(-1).flatMap((n) => byParent.get(n.id) || []);
      if (!next.length) break;
      levels.push(next);
    }
    const height = h - 132;
    const column = Math.min(
      w * 0.385,
      (w - 110) / Math.max(1, levels.length - 1),
    );
    const row = Math.min(
      height / Math.max(...levels.map((a) => a.length)),
      128,
    );
    const radius = Math.min(58, row * 0.345, column * 0.27);
    levels.forEach((generation, i) => {
      const x = w / 2 + (i - (levels.length - 1) / 2) * column;
      generation.forEach((n, j) => {
        const y = h / 2 + (j - (generation.length - 1) / 2) * row;
        positions.set(n.id, { x, y, r: radius * (n.parent ? 0.92 : 1.05) });
      });
    });
    return positions;
  }
  function position(nodes, age, w, h) {
    const current = layout(nodes, w, h),
      last = nodes.at(-1).birth;
    if (!last || age >= last + 1.5) return current;
    const old = layout(
      nodes.filter((n) => n.birth < last),
      w,
      h,
    );
    const move = ease(ramp(age, last, last + 1.5));
    for (const n of nodes) {
      const prev = old.get(n.id) || old.get(n.parent),
        dest = current.get(n.id);
      dest.x = mix(prev.x, dest.x, move);
      dest.y = mix(prev.y, dest.y, move);
      dest.r = mix(n.birth === last ? 0.14 * prev.r : prev.r, dest.r, move);
    }
    return current;
  }
  let focus = 0,
    frame = null;
  const selection = document.createElement("select");
  selection.setAttribute("aria-label", "Trace a life");
  const caption = document.createElement("p");
  caption.setAttribute("aria-live", "polite");
  function life(nodes, tick, pos, w) {
    // The list also makes small circles selectable with a keyboard.
    if (frame?.nodes.at(-1) !== nodes.at(-1)) {
      if (!nodes.some((n) => n.id === focus)) focus = 0;
      selection.replaceChildren(
        new Option("Trace a life", "0"),
        ...nodes.map(
          (n) =>
            new Option(n.parent ? "Swimmer #" + n.id : "Mica", String(n.id)),
        ),
      );
      selection.value = String(focus);
    }
    frame = { nodes, pos, w };
    const n = nodes.find((n) => n.id === focus);
    let text = "Tap a face or a cross to see who it was and what happened.";
    if (n) {
      const parent = n.parent === 1 ? "Mica" : "#" + n.parent;
      const birth = n.parent
        ? "Born to " +
          parent +
          " on step " +
          n.birth +
          ". " +
          (n.changes === 0
            ? "Same wiring as its parent."
            : n.changes === 1
              ? "One connection changed."
              : n.changes + " connections changed.")
        : "One of the twelve founders.";
      const end =
        n.death && n.death <= tick
          ? {
              energy: "Ran out of energy",
              injury: "Died of injuries",
              age: "Reached old age",
            }[n.cause] +
            " on step " +
            n.death +
            "."
          : "Still alive.";
      text = birth + " " + end;
    }
    if (caption.textContent !== text) caption.textContent = text;
  }
  function draw({ c, w, h, t, stage }, record) {
    const age = clock(t, stage);
    const tick = Math.floor(age);
    const nodes = record.tree.filter((n) => n.birth <= tick);
    const live = (n) => !n.death || n.death > tick;
    const growing = new Set(nodes.filter(live).map((n) => n.id));
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      if (growing.has(n.id)) growing.add(n.parent);
    }
    const pos = position(
      nodes,
      stage === when.length - 1 ? age + 2 : age,
      w,
      h,
    );
    life(nodes, tick, pos, w);
    for (const n of nodes) {
      if (!n.parent) continue;
      const a = pos.get(n.parent),
        b = pos.get(n.id);
      c.beginPath();
      c.moveTo(a.x, a.y);
      const mid = (a.x + b.x) / 2;
      c.bezierCurveTo(mid, a.y, mid, b.y, b.x, b.y);
      c.strokeStyle = growing.has(n.id) ? "#d4f7ab" : "#cbefe777";
      c.lineWidth = growing.has(n.id) ? 4 : 2.6;
      c.stroke();
    }
    for (const n of nodes) {
      const { x, y, r } = pos.get(n.id);
      if (n.id === focus)
        dot(c, x, y, r * (live(n) ? 1.38 : 1.12), null, "#ffda73", 3.6);
      if (live(n)) {
        const angle = -0.09 + 0.13 * Math.sin(t * 2.1 + 0.5 * n.id);
        halo(c, x, y, r * 2.5, "255,221,140", 0.62);
        swimmer(c, 1, x, y, angle, r, t, { stroke: t * 4.5 + n.id });
        if (!n.parent && tick < 8)
          tag(c, x, y - r * 1.85, "Mica", "#fff6db", "#163932", 21);
      } else {
        dot(
          c,
          x,
          y,
          r * 0.77,
          "#144744",
          growing.has(n.id) ? "#d4f7ab" : "#92bfb8",
          2.4,
        );
        const d = r * 0.25;
        c.beginPath();
        c.moveTo(x - d, y - d);
        c.lineTo(x + d, y + d);
        c.moveTo(x - d, y + d);
        c.lineTo(x + d, y - d);
        c.strokeStyle = "#b4d3cd";
        c.lineWidth = 2.8;
        c.stroke();
      }
    }
    const total = record.alive[tick],
      count = record.family[tick];
    const first = count === 0 ? "Family gone" : count + " in Mica’s family";
    const titleSize = w < 600 ? 21 : 19;
    tag(
      c,
      w * 0.24,
      34,
      first,
      count ? "#dbffc4" : "#ffe0d3",
      count ? "#134035" : "#842f22",
      titleSize,
      false,
    );
    tag(
      c,
      w * 0.83,
      34,
      "Step " + tick,
      "#113d37",
      "#f5fce9",
      titleSize,
      false,
    );
    tag(
      c,
      w / 2,
      h - 34,
      total + " alive in the whole pond",
      "#113d37",
      "#fcf8df",
      titleSize,
      false,
    );
  }

  const chosen = new URLSearchParams(location.search).get("family");
  const initial = options.find((e) => e[0] === chosen)?.[0];
  let experiment;
  const show = Encounter.mount({
    initial,
    choices: options,
    repeatFrom: splitTime,
    question: "On step 32, what would you change?",
    steps: when.map((time, i) => [
      time,
      [
        "One family",
        "A birth",
        "Three generations",
        "Your choice",
        "Step 80",
        "Step 128",
        "Step 160",
      ][i],
    ]),
    render(scene) {
      const record = experiment.traces[scene.mode];
      draw(scene, record);
      return explain(scene.stage, scene.mode);
    },
    select(mode) {
      selection.value = "0";
      focus = 0;
      document.getElementById("tree-pair").href =
        "nursery.html?family=" + mode + "#measurements";
    },
    explain:
      "<strong>How to read this tree.</strong> A face is a living swimmer. A cross marks a death. A bright branch leads to a living relative. These are four recordings of the same starting pond. Chance, crowding and competition all matter. A single family can’t tell us whether a trait helps it survive. <a href='https://github.com/26medias/artificial-life/blob/main/VIVARIUM.md'>How the population works ↗</a>",
    more: "Run a live population",
  });
  const canvas = document.querySelector(".ec-view");
  const trace = document.createElement("div");
  trace.className = "trace-life";
  trace.append(selection, caption);
  document.querySelector(".ec-stage").append(trace);
  function pick(id) {
    const toggle = document.querySelector(".ec-toggle");
    if (toggle.getAttribute("aria-label") === "Pause") toggle.click();
    focus = id;
    selection.value = String(id);
    show.update();
  }
  selection.onchange = () => pick(+selection.value);
  canvas.onclick = (e) => {
    if (!frame) return;
    const bounds = canvas.getBoundingClientRect(),
      scale = frame.w / bounds.width;
    const px = (e.clientX - bounds.left) * scale,
      py = (e.clientY - bounds.top) * scale;
    let best = Infinity,
      id = 0;
    for (const [key, { x, y, r }] of frame.pos) {
      const d = Math.hypot(x - px, y - py);
      if (d < best && d < Math.max(22 * scale, 1.6 * r)) {
        best = d;
        id = key;
      }
    }
    if (id || focus) pick(id);
  };
  document
    .querySelector(".ec-actions")
    .insertAdjacentHTML(
      "beforeend",
      '<a id="tree-pair" target="_blank" rel="noopener" hidden>Try this change live on step 32 ↗</a>',
    );
  fetch("family-tree.json")
    .then((r) => r.json())
    .then((data) => {
      experiment = data;
      show.start();
      document.getElementById("tree-pair").hidden = false;
    })
    .catch(() =>
      show.error(
        "Refresh to load the family tree. You can still try the live population below.",
      ),
    );
})();

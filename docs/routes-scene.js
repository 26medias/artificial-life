// A replay of world nine from study 94. Leaf patterns illustrate actual
// memory matches. They are not the raw twelve-channel sensations.
"use strict";
(() => {
  const { mount, tau, point, ease, ramp, dot, halo, trail, tag, berry } =
    Encounter;
  const options = {
    berry: { need: 0, textures: "distinct", policy: "plan" },
    star: { need: 1, textures: "distinct", policy: "plan" },
    short: { need: 0, textures: "distinct", policy: "immediate" },
    same: { need: 0, textures: "repeated", policy: "plan" },
  };
  const foods = ["Berry", "Star fruit"];
  const journeys = {};
  let take;
  function drawLeaf(c, x, y, scale, k, match, t) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    if (match) {
      halo(c, 0, 0, 49, "255,226,104", 0.6);
      dot(c, 0, 0, 33 + 1.45 * Math.sin(4 * t), null, "#ffea83", 3);
    }
    c.rotate(0.2 * Math.sin(k * 23) + (k % 5) * 1.21);
    const [a, b] = [
      ["#c9e992", "#509652"],
      ["#a5eac8", "#359c88"],
      ["#d5de78", "#7c9e41"],
      ["#dad0ed", "#8d79b0"],
      ["#faddac", "#c78554"],
    ][k % 5];
    const g = c.createRadialGradient(-10, -8, 1, 0, 0, 29);
    g.addColorStop(0, a);
    g.addColorStop(1, b);
    c.beginPath();
    c.moveTo(0, 0);
    c.arc(0, 0, 28, 0.26, tau - 0.22);
    c.closePath();
    c.shadowColor = "#01211c77";
    c.shadowOffsetY = 5;
    c.fillStyle = g;
    c.fill();
    c.shadowOffsetY = 0;
    c.lineWidth = 1.5;
    c.strokeStyle = a;
    c.stroke();
    for (let v = 0; v < 5; v++) {
      const ang = 1 + v * 1.1;
      trail(
        c,
        [
          [0, 0],
          [22 * Math.cos(ang), 22 * Math.sin(ang)],
        ],
        "#1f6a374d",
        1.8,
        [],
      );
    }
    for (let v = 0; v <= Math.floor(k / 5); v++) {
      const ang = 1.44 + v * 0.37;
      dot(c, 19 * Math.cos(ang), 19 * Math.sin(ang), 2.45, "#f6ffd3cc");
    }
    c.restore();
  }
  function sprig(c, x, y, r, d, t, altitude, meal) {
    c.save();
    c.translate(x, y);
    c.scale(r / 30, r / 30);
    const radius = 24 - 6 * altitude;
    c.beginPath();
    c.ellipse(0, 11, radius, radius * 0.45, 0, 0, tau);
    c.fillStyle = "#14281b7d";
    c.fill();
    c.translate(0, -2 - 23 * altitude);
    c.rotate(d * 0.15 + Math.sin(4 * t) * 0.03);
    const bend = Math.sin(t * 5) * 3;
    for (let side of [-1, 1]) {
      trail(
        c,
        [
          [side * 9, -10],
          [side * (13 + bend), -25],
          [side * (18 + bend), -29],
        ],
        "#342437",
        2.7,
        [],
      );
      dot(c, side * (18 + bend), -29, 4.2, "#ffd97b", "#5c3730", 1.8);
      trail(
        c,
        [
          [side * 10, 7],
          [side * 15, 18 + altitude * 6],
          [side * 19, 17 + altitude * 6],
        ],
        "#45293a",
        4,
        [],
      );
    }
    const g = c.createRadialGradient(-10, -16, 1, 0, 0, 27);
    g.addColorStop(0, "#fff3ab");
    g.addColorStop(0.66, "#ffb65d");
    g.addColorStop(1, "#fa7654");
    c.beginPath();
    c.ellipse(0, -3, 25, 21, 0, 0, tau);
    c.fillStyle = g;
    c.fill();
    c.strokeStyle = "#5d3432";
    c.lineWidth = 2.5;
    c.stroke();
    c.beginPath();
    c.ellipse(d * 3, 8, 16, 8, 0, 0, tau);
    c.fillStyle = "#ffe5a1";
    c.fill();
    for (const side of [-1, 1]) {
      const x = side * 10.7 + d * 4;
      if (meal)
        trail(
          c,
          [
            [x - 4, -4],
            [x, -7],
            [x + 4, -4],
          ],
          "#422339",
          2.8,
          [],
        );
      else {
        dot(c, x, -4, 6.6, "#432638");
        dot(c, x + 1, -6, 2.3, "#fff");
        dot(c, x + d * 2, -1, 1, "#fffbdd");
      }
    }
    if (meal) dot(c, d * 4, 6, 4, "#764335");
    else
      trail(
        c,
        [
          [d * 4 - 4, 4],
          [d * 4 - 2, 6],
          [d * 4 + 1, 6],
          [d * 4 + 3, 4],
        ],
        "#462835",
        2.25,
        [],
      );
    c.restore();
  }
  function replay(source, key) {
    const { need, textures, policy } = options[key];
    const life = RouteBook.individual(
      RouteBook.parse(source, "plane", textures),
      8,
    );
    const frames = RouteBook.branch(life, policy, need);
    const found = RouteBook.arrival(life, policy, need);
    const steps = found || frames.length;
    const leaves = [];
    for (let i = 0; i < life.past.length; i++) {
      const site = i ? life.past[i - 1].arrival : life.start;
      const k = life.past[i].key;
      if (leaves[site] != null && leaves[site] !== k)
        throw Error("Several memory matches for a pad");
      leaves[site] = k;
    }
    const first = frames[0];
    return {
      need,
      leaves,
      steps,
      found,
      prior: life.past.slice(-5).map((r) => r.arrival),
      sequence: [
        first.site,
        ...frames.slice(0, steps).map((f) => f.row.arrival),
      ],
      origin: first.nodes[first.row.key].origin,
      targets: life.targets,
    };
  }
  function label(c, x, y, word, color, size = 20, weight = 670) {
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillStyle = color;
    c.font = weight + " " + size + "px 'DM Sans',sans-serif";
    c.fillText(word, x, y);
  }
  const story = mount({
    choices: [
      ["berry", "Find the berry"],
      ["star", "Find the star"],
      ["short", "Look one step ahead"],
      ["same", "Repeat the patterns"],
    ],
    question: "Change the journey",
    steps: [
      [0, "Exploration"],
      [2.45, "A new need"],
      [4.75, "The way back"],
      [9.25, "Outcome"],
    ],
    explain:
      "<strong>What can Sprig sense?</strong> The texture underfoot, what the last hop supplied and how full each store is. We see the food locations. The patterns show which pads matched the same memory. We wrote the planning rule. Sprig learned the routes by exploring. These are the recorded hops from world 9, up to the first refill or six moves.",
    more: "Follow a single choice",
    select(mode, user) {
      take = journeys[mode];
      if (user) RouteLab.show(options[mode]);
    },
    render({ c, w, h, t, stage, mode }) {
      const { need, leaves, found, prior, sequence, targets, origin, steps } =
        take;
      const first = sequence[0];
      const pad = Math.min(w * 0.135, h * 0.191),
        cx = w * 0.356,
        cy = h * 0.5;
      const place = (i) => [
        cx + ((i % 5) - 2) * pad,
        cy + (Math.floor(i / 5) - 2) * pad,
      ];
      const route = stage ? sequence : prior;
      const n = route.length - 1;
      const progress = stage
        ? steps * ramp(t, 4.75, 9.18)
        : n * ramp(t, 0.22, 2.35);
      const j = Math.min(n - 1, Math.floor(progress));
      const ratio = ease(ramp(progress - j, 0.05, 0.93));
      const now = place(route[j]),
        next = place(route[j + 1]);
      const pos = point(now, next, ratio);
      const visited = Math.floor(progress);
      const eaten = found && stage && visited === steps;
      const needName = need ? "star fruit" : "berry";
      for (let i = 0; i < 25; i++) {
        const [px, py] = place(i);
        const match =
          stage === 1 && origin !== first && (i === origin || i === first);
        drawLeaf(c, px, py, pad / 74, leaves[i], match, t);
      }
      const points = [...route.slice(0, j + 1).map(place), pos];
      trail(c, points, "#07382e94", 8, []);
      trail(c, points, stage ? "#fff8b8" : "#e9ffedcf", 4, [3, 7]);
      for (const [k, id] of targets.entries()) {
        if (k === need && eaten) continue;
        const [fx, fy] = place(id);
        if (stage && k === need) {
          halo(c, fx, fy, 0.73 * pad, "255,234,139", 0.73);
          dot(
            c,
            fx,
            fy,
            pad * (0.402 + 0.027 * Math.sin(t * 4)),
            null,
            "#ffec9c",
            2.6,
          );
        }
        berry(c, fx, fy, 0.285 * pad, k, t);
      }
      if (stage === 1 && origin !== first) {
        const p = place(origin),
          q = place(first);
        trail(
          c,
          [
            p,
            [p[0] - pad * 0.43, p[1] + pad * 0.54],
            [q[0] - pad * 0.46, q[1] - pad * 0.54],
            q,
          ],
          "#ffebb5",
          3,
          [4, 6],
        );
        tag(c, p[0], p[1] - pad * 0.61, "Same feel", "#ffe7a3", "#473507", 18);
      }
      const r = pad * 0.398;
      sprig(
        c,
        ...pos,
        r,
        Math.sign(next[0] - now[0]),
        t,
        Math.sin(Math.PI * ratio),
        eaten,
      );
      const sideX = w * 0.841,
        mid = h / 2,
        sm = w < 600;
      const tw = w * 0.267;
      c.beginPath();
      c.roundRect(sideX - tw * 0.5, mid - 143, tw, 286, 18);
      c.fillStyle = "#092f2beb";
      c.fill();
      c.strokeStyle = "#b3f2c45e";
      c.lineWidth = 1.4;
      c.stroke();
      const phrase = stage ? (eaten ? "Found it!" : "Needs") : "Sprig";
      label(c, sideX, mid - 113, phrase, "#feffe4", sm ? 21 : 20, 700);
      if (stage) berry(c, sideX, mid - 52, 32, need, t);
      else sprig(c, sideX, mid - 50, 37, 0, t, 0, false);
      label(
        c,
        sideX,
        mid + 3,
        stage ? foods[need] : "Both full",
        "#fff2a2",
        sm ? 22 : 23,
        735,
      );
      trail(
        c,
        [
          [sideX - tw * 0.37, mid + 34],
          [sideX + tw * 0.37, mid + 34],
        ],
        "#9ac2a99c",
        1.35,
        [],
      );
      label(
        c,
        sideX,
        mid + 67,
        stage ? "Moves" : "Exploring",
        "#dbf2df",
        sm ? 19 : 18,
      );
      if (stage) {
        for (let i = 0; i < 6; i++)
          dot(
            c,
            sideX + (i - 2.5) * (tw * 0.123),
            mid + 104,
            tw * 0.04,
            i < visited ? "#ffed9b" : "#517b69",
          );
      } else
        label(
          c,
          sideX,
          mid + 104,
          188 + visited + " / 192",
          "#ffed9b",
          sm ? 21 : 23,
        );
      if (stage === 0)
        return [
          "A full stomach.",
          "These are the last four hops of a longer walk. Sprig learns which pads each hop leads to, even when there’s no need to find food.",
        ];
      if (stage === 1)
        return [
          mode === "same"
            ? "Two pads feel identical."
            : "Time to find a " + needName + ".",
          mode === "same"
            ? "Sprig mistakes this pad for one visited earlier, up and to the left. Can that memory still lead to the berry?"
            : mode === "short"
              ? "This time Sprig can check only what happens one move ahead. The berry lies farther away than that."
              : "We empty the " +
                needName +
                " store. Sprig has six hops to fill it. We can see both foods, but Sprig has to use memories.",
        ];
      if (stage === 2)
        return [
          mode === "same" || mode === "short"
            ? "A detour."
            : "Following a memory.",
          mode === "same"
            ? "Only four patterns cover the whole pond. A familiar surface can now call up a memory of a different place."
            : mode === "short"
              ? "No neighboring pad has the missing food. When the choices look equally good, the next hop is random."
              : "Sprig checks the routes it learned while exploring. The yellow dots show the path it actually takes.",
        ];
      if (mode === "same")
        return [
          "Still missing the berry.",
          "Sprig went over a star fruit and ended up back at the start. The food stayed in the same places. This time several pads felt alike.",
        ];
      if (mode === "short")
        return [
          "Six hops, no berry.",
          "With the same memories but only one step of foresight, Sprig missed the berry. It did find a star fruit, the food it didn’t need.",
        ];
      return [
        need ? "Two hops to the star." : "Three hops to the berry.",
        need
          ? "We changed only which food was missing. Sprig took a different first hop from the very same pad."
          : "The berry refilled the empty store. Try the star fruit instead. Will Sprig choose a different path from the very same pad?",
      ];
    },
  });
  RouteLab.ready
    .then((source) => {
      const state = RouteLab.current();
      for (let k in options) journeys[k] = replay(source, k);
      const key = Object.keys(options).find((k) =>
        Object.entries(options[k]).every(([name, v]) => state[name] === v),
      );
      story.start(
        state.world === 9 && state.body === "plane" && key ? key : "berry",
      );
    })
    .catch(() =>
      story.error(
        "The archived journeys couldn’t load. Reload the page to try again.",
      ),
    );
})();

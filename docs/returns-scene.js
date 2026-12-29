// Two recorded branches of the same journey. This view stops at the first
// physical crossing and uses the same reconstruction as the measurements.
"use strict";
const ReturnScene = (() => {
  const { mount, ramp, mix, point, swimmer, berry, trail, halo, dot, tag } =
    Encounter;
  const options = {
    straight: ["forward", "intact"],
    turn: ["side", "intact"],
    blind: ["side", "hide"],
    swap: ["side", "exchange"],
  };
  let record, change, paths;
  function fruit(c, i, x, y, r) {
    if (i === 1) berry(c, x, y, r, 1);
    else {
      c.save();
      c.translate(x, y);
      c.scale(r / 17, r / 17);
      PondArt.apple(c, 0.1);
      c.restore();
    }
  }
  function pose(points, v) {
    const i = Math.min(points.length - 2, Math.floor(v));
    const a = points[i],
      b = points[i + 1];
    const phi = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const prev = points[Math.max(0, i - 1)];
    const angle = i ? Math.atan2(a[1] - prev[1], a[0] - prev[0]) : phi;
    const turn = phi - angle;
    return [
      ...point(a, b, v - i),
      angle + Math.atan2(Math.sin(turn), Math.cos(turn)) * ramp(v - i, 0, 0.33),
    ];
  }
  function panel({ c, w, h, t, mode, stage }, path, i) {
    const unit = w * 0.151,
      cy = h * (i ? 0.75 : 0.25),
      cx = w * 0.546;
    const map = ([x, y]) => [cx + unit * x, cy + unit * y];
    const r = unit * 0.21,
      font = w < 600 ? 19 : 16;
    const next = stage >= 2,
      side = mode !== "straight";
    const entry = path.approach.slice(-2).map(map),
      pts = path.points.map(map);
    const elapsed = 3.32 * ramp(t, 4.15, 7.65),
      v = Math.min(path.hit, elapsed);
    const guide = ramp(t, 1.55, 3.06);
    const [x, y, a] = next ? pose(pts, v) : pose(entry, guide);
    const reached = next && elapsed >= path.hit;
    const good = path.site === path.target;
    const hue = i ? "#ffda92" : "#cfff91";
    const goal = mode === "blind" ? "Hidden" : i ? "Star" : "Fruit";
    // A need shown at left belongs to the viewer. It is never in the eye.
    const mx = w * 0.104;
    dot(c, mx, cy, w * 0.073, "#092e2bd1", "#a5cfb564");
    fruit(c, i, mx, cy, r * 1.37);
    tag(c, mx, cy - w * 0.083, "Needs", "#0e3835ed", "#fff8e4", font, false);
    tag(
      c,
      mx,
      cy + w * 0.087,
      goal,
      mode === "blind" ? "#f5ecda" : hue,
      "#203c33",
      font,
      false,
    );
    const sites = path.sites.map(map);
    sites.forEach(([a, b], j) => {
      const entered = reached && path.site === j;
      const tone = j ? "#ffda92" : "#d4f9a5",
        col = entered ? (good ? "#e4ffab" : "#ffb79e") : tone;
      if (entered)
        halo(c, a, b, unit * 0.8, good ? "210,255,137" : "255,136,105");
      c.save();
      if (!entered) c.setLineDash([4, 6]);
      dot(
        c,
        a,
        b,
        unit * 0.5,
        entered ? "#04292377" : "#07292561",
        col,
        entered ? 3.3 : 2,
      );
      c.setLineDash([]);
      c.globalAlpha = stage === 0 ? 1 : 0.31;
      fruit(c, j, a, b, r * 1.16);
      c.restore();
      if (entered)
        tag(
          c,
          a,
          b + unit * 0.76,
          good ? "Right place" : "Wrong place",
          col,
          "#153633",
          font,
          false,
        );
    });
    if (!next) trail(c, entry, "#fffcdec7", 2.3, [3, 6]);
    if (next && v > 0) {
      trail(c, [...pts.slice(0, Math.floor(v) + 1), [x, y]], hue, 3.4, []);
      dot(c, ...pts[0], 4, "#fffad9");
    }
    if (stage < 2) {
      const angle = side ? -Math.PI / 2 : Math.PI,
        d = unit * 0.42;
      const u = x + d * Math.cos(angle),
        l = y + d * Math.sin(angle);
      c.save();
      c.translate(u, l);
      c.rotate(angle);
      trail(
        c,
        [
          [-6, -7],
          [2, 0],
          [-6, 7],
        ],
        "#fffbdf",
        3.5,
        [],
      );
      c.restore();
    }
    const face = next && v < 0.001 ? pose(entry, 1)[2] : a;
    swimmer(c, 1, x, y, face, w * 0.035, t, {
      effort: reached ? 0.12 : 0.75,
      stroke: t * (reached ? 4 : 7),
    });
  }
  const lesson = mount({
    choices: [
      ["straight", "Swim in facing left"],
      ["turn", "Start facing up"],
      ["blind", "Hide hunger"],
      ["swap", "Swap memories"],
    ],
    question: "Change the starting conditions",
    steps: [
      [0, "Earlier meals"],
      [1.65, "Arrival"],
      [4.13, "Free choice"],
      [7.65, "First place reached"],
    ],
    more: "Inspect the movements",
    explain:
      '<strong>Can Fern see the food?</strong> No. The rings mark two empty places for you. The two copies feel their own movements and hunger. Five of eleven brains always went straight with a site ahead. All five showed a preference for the food they needed when arriving from the side. <a href="https://github.com/26medias/artificial-life/blob/main/research/heading.md">See what happened when we changed one sense in 24 new brains ↗</a>',
    select(mode, user) {
      const [route, intervention] = options[mode],
        project = record.project(0);
      paths = [0, 1].map((need) => {
        const p = record.trace(0, route, "fixed." + intervention, 0, need);
        for (const key of ["sites", "points", "approach"])
          p[key] = p[key].map(project);
        if (p.hit === null || p.hit > 3.32)
          throw new Error("Unexpected return recording");
        return p;
      });
      if (user) change(route, intervention);
    },
    render(frame) {
      const { c, w, h, mode, stage } = frame;
      c.fillStyle = "#00323140";
      c.fillRect(0, h * 0.5, w, h * 0.5);
      trail(
        c,
        [
          [0, h * 0.5],
          [w, h * 0.5],
        ],
        "#ddedcf8e",
        2,
        [],
      );
      paths.forEach((p, i) => panel(frame, p, i));
      if (!stage)
        return [
          "One past, two needs.",
          "Imagine Fern ate fruit on the left and a star on the right. Now the top copy needs fruit. The bottom one needs a star.",
        ];
      if (stage === 1)
        return [
          mode === "straight"
            ? "Both arrive facing left."
            : "Both arrive facing up.",
          mode === "blind"
            ? "Both brains receive the same hunger readings. The bodies still need different foods."
            : mode === "swap"
              ? "We swapped the two remembered directions. Hunger and the real places stayed the same."
              : "We guide both copies to the center. The food has gone. The rings show where it used to be. Will the copies split up?",
        ];
      if (stage === 2)
        return [
          "Fern takes control.",
          "The trails show the routes after release. We stop each copy at the first ring it enters. Watch where the lower one goes.",
        ];
      if (paths.every((p) => p.target === p.site))
        return [
          "Both chose correctly.",
          "The two copies split up. Try hiding their hunger readings. They can still remember where they ate.",
        ];
      if (paths.every((p) => p.target !== p.site))
        return [
          "Both turned the wrong way.",
          "Each copy followed the exchanged memory. The places changed in the brain, while the real locations stayed put.",
        ];
      return mode === "straight"
        ? [
            "Both went left.",
            "The bottom copy needed a star but kept going straight. Try starting both copies facing up. Will they still agree?",
          ]
        : [
            "One choice for both.",
            "With no way to tell which food they needed, both went left. The body that needed a star missed its place.",
          ];
    },
  });
  async function start(promise, callback, route, edit) {
    change = callback;
    try {
      record = await promise;
    } catch {
      lesson.error(
        "Couldn’t retrieve Fern’s recorded journey. Check the connection and reload.",
      );
      return;
    }
    const matching = Object.keys(options).find(
      (k) => options[k][0] === route && options[k][1] === edit,
    );
    lesson.start(matching || "straight");
  }
  return { start };
})();

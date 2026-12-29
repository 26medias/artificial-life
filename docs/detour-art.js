// Display geometry only. The physical contacts in detour-world.js determine
// where a feeler lights up. Labels, legs and texture never feed the network.
"use strict";
const DetourArt = (() => {
  const D = DetourWorld,
    { PI, cos, sin } = Math,
    tau = 2 * PI;
  const dark = "#11272c",
    ivory = "#fffce7",
    gold = "#ffe27a",
    blue = "#a0f4ff";
  const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
  const lerp = (a, b, w) => a + (b - a) * w;
  function sized(canvas) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    if (
      canvas.width !== Math.round(w * ratio) ||
      canvas.height !== Math.round(h * ratio)
    ) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const c = canvas.getContext("2d");
    c.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    c.clearRect(0, 0, w, h);
    c.lineCap = "round";
    c.lineJoin = "round";
    return { w, h, c };
  }
  function oval(c, x, y, r, s, fill, stroke = null, width = 1, phi = 0) {
    c.beginPath();
    c.ellipse(x, y, r, s, phi, 0, tau);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (stroke) {
      c.strokeStyle = stroke;
      c.lineWidth = width;
      c.stroke();
    }
  }
  function path(c, points, color, width) {
    c.beginPath();
    c.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) c.lineTo(...points[i]);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }
  function glow(c, x, y, r, color) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(1, color.slice(0, 7) + "00");
    oval(c, x, y, r, r, g);
  }
  function berry(c, x, y, u) {
    c.save();
    c.translate(x, y);
    c.scale(u / 100, u / 100);
    glow(c, 0, 0, 36, "#ffe773aa");
    oval(c, 1, 5, 20, 14, "#001c1488");
    for (let k = 0; k < 4; k++) {
      const a = -2.65 + k * 0.71,
        x = 15 * cos(a),
        y = 16 * sin(a);
      oval(c, x, y, 11, 4.7, k % 2 ? "#aade58" : "#68ba67", "#18472a", 1.3, a);
      path(
        c,
        [
          [x, y],
          [0, 0],
        ],
        "#ecf69c",
        0.95,
      );
    }
    const g = c.createRadialGradient(-4, -6, 3, 2, 1, 17);
    g.addColorStop(0, "#ffaf79");
    g.addColorStop(0.36, "#ff715f");
    g.addColorStop(0.8, "#c62643");
    g.addColorStop(1, "#8f1746");
    oval(c, 0, 1, 15, 14.9, g, "#ffe2a4", 1.7);
    oval(c, -5, -6, 5, 2.9, "#fff1bf", null, 1, -0.47);
    oval(c, 5, 8, 2, 1.8, "#fb6852");
    for (const [a, b] of [
      [7, -7],
      [-9, 4],
      [-5, 10],
      [9, 2],
    ]) {
      oval(c, a, b, 1.2, 1.9, "#ffb594");
    }
    c.restore();
  }
  function log(c, box, u, X, Y) {
    const [cx, cy, w, h] = box;
    if (cx > 60) return;
    c.save();
    c.translate(X(cx), Y(cy));
    const upright = h > w;
    if (upright) c.rotate(PI * 0.5);
    const a = Math.max(w, h) * u,
      b = Math.min(w, h) * u;
    c.beginPath();
    c.roundRect(-a, -b, 2 * a, 2 * b, [b * 0.13]);
    const g = c.createLinearGradient(0, -b, 0, b);
    for (const [t, hue] of [
      [0, "#fff1b6"],
      [0.08, "#dfaa62"],
      [0.24, "#ce8d50"],
      [0.47, "#ad643d"],
      [0.72, "#925034"],
      [0.94, "#693a2b"],
      [1, "#411f21"],
    ])
      g.addColorStop(t, hue);
    c.shadowColor = "#041d14cc";
    c.shadowBlur = 6;
    c.shadowOffsetY = 5;
    c.fillStyle = g;
    c.fill();
    c.shadowBlur = c.shadowOffsetY = 0;
    c.lineWidth = 1.1;
    c.strokeStyle = "#502c20";
    c.stroke();
    c.save();
    c.clip();
    for (let i = 0; i < 14; i++) {
      let t = i * 2.013,
        y = (i / 7 - 1) * b;
      c.beginPath();
      c.moveTo(-a, y);
      for (let x = -a; x <= a + 7; x += 6) {
        c.lineTo(
          x,
          y + b * (0.09 * sin(0.053 * x + t) + 0.06 * sin(0.021 * x - 2 * t)),
        );
      }
      c.strokeStyle = i % 3 ? "#54221465" : "#ffe29283";
      c.lineWidth = (0.039 + 0.035 * (i % 3)) * b;
      c.stroke();
    }
    for (let x = -a + u * 0.26; x < a - u * 0.32; x += 1.13 * u) {
      const base = 0.28 * b * Math.sin((6 * x) / u + 4);
      for (let k = 0; k < 3; k++)
        oval(
          c,
          x,
          base,
          (k * 0.43 + 0.24) * b,
          (0.105 + 0.16 * k) * b,
          k ? null : "#59372999",
          k % 2 ? "#703820b2" : "#ffe4a878",
          1,
        );
    }
    for (let q = 0; q < 14; q++) {
      const x = a * (((17 * q + 2) % 23) / 11 - 1),
        y = b * (q % 2 ? -0.79 : 0.8);
      path(
        c,
        [
          [x, y],
          [x + 0.21 * b, y * 0.57],
          [x + 0.53 * b, y * 0.73],
        ],
        "#4024157a",
        0.097 * b,
      );
    }
    c.restore();
    // A few moss flecks sit on the cut surface.
    for (const sign of [-1, 1]) {
      const x = (a - 0.12 * b) * sign;
      path(
        c,
        [
          [x, -b * 0.85],
          [x, b * 0.84],
        ],
        "#ffe3a677",
        b * 0.15,
      );
    }
    for (let j = 1; j < 14; j++) {
      const x = a * 0.83 - 0.14 * b * j,
        y = -b * 0.85 + sin(j * 1.71) * 0.16 * b;
      const r = b * (0.12 + ((j + 2) % 3) * 0.085);
      oval(c, x, y, r, r, j % 2 ? "#739552" : "#b1bb5c", "#44552d", 0.65);
    }
    c.restore();
  }
  function beetle(c, x, y, phi, u, color, phase = 0, rest = false) {
    c.save();
    c.translate(x, y);
    c.rotate(phi);
    c.scale(u / 100, u / 100);
    const amber = color !== "blue",
      shell = amber ? "#ffa223" : "#35cabe",
      rim = amber ? "#ffe7a2" : "#a1f6ef";
    oval(c, 0, 2, 19, 13, "#00130bbb");
    for (let side of [-1, 1]) {
      for (let j = 0; j < 3; j++) {
        const shift = rest
          ? 0
          : 2.55 * sin(phase + (side === 1 ? PI : 0) + j * PI);
        const a = (j - 1) * 8;
        const p = [
          [a, side * 6],
          [a + 1.9 * (j - 1), side * 12],
          [a + 3.1 * (j - 1) + shift, side * (17 - Math.abs(shift) * 0.45)],
          [
            a + 3.1 * (j - 1) + shift + 1.7,
            side * (17.3 - Math.abs(shift) * 0.45),
          ],
        ];
        path(c, p, "#122825", 2.9);
        path(c, p, amber ? "#ffe4a0" : "#aff8da", 1.22);
      }
    }
    oval(c, 8, 0, 10, 9.4, "#142c35", rim, 1.15);
    const g = c.createRadialGradient(-4, -3, 2, -2, 0, 16);
    g.addColorStop(0, rim);
    g.addColorStop(0.34, shell);
    g.addColorStop(0.78, amber ? "#e05b14" : "#19929a");
    g.addColorStop(1, amber ? "#7d2a06" : "#153c5d");
    oval(c, -4, 0, 13.4, 11.9, g, ivory, 1.22);
    path(
      c,
      [
        [-16.8, 0],
        [8.5, 0],
      ],
      "#482918ac",
      1.2,
    );
    for (const v of [1, -1]) {
      for (const [a, b, s] of [
        [-9.3, 4.7, 2.9],
        [-2.3, 7.5, 2.3],
        [3.3, 3.45, 2.55],
      ])
        oval(c, a, b * v, s, s, dark);
      oval(c, 12.7, 4.9 * v, 4.5, 4.2, "#fffbed", dark, 0.7);
      oval(c, 14, 4.8 * v, 2.76, 2.7, "#102435");
      oval(c, 14.5, 4.8 * v - 0.9, 0.94, 0.94, "white");
    }
    oval(c, -6.6, -7.8, 4.1, 1.52, "#fffee5ce", null, 1, -0.35);
    c.restore();
  }
  function walker(c, world, s, u, X, Y, color, phase = 0, rest = false) {
    const x = X(s.x),
      y = Y(s.y);
    for (const [dx, dy] of D.tips(s)) {
      const t = D.contact(s.x, s.y, dx, dy, world.wood);
      const hit = t <= 1,
        f = hit ? t : 1;
      const a = x + u * dx * f,
        b = y + u * dy * f;
      if (hit) glow(c, a, b, u * 0.18, "#ffce58da");
      path(
        c,
        [
          [x, y],
          [a, b],
        ],
        "#18311f",
        Math.max(1.6, 0.037 * u),
      );
      path(
        c,
        [
          [x, y],
          [a, b],
        ],
        hit ? "#ffde72" : ivory,
        Math.max(0.9, 0.018 * u),
      );
      oval(
        c,
        a,
        b,
        (hit ? 0.045 : 0.029) * u,
        (hit ? 0.045 : 0.029) * u,
        hit ? "#ffc44a" : ivory,
        "#152625",
        0.012 * u,
      );
      if (hit)
        oval(
          c,
          a,
          b,
          0.076 * u,
          0.076 * u,
          null,
          "#fff4a9",
          Math.max(1, 0.012 * u),
        );
    }
    beetle(c, x, y, s.phi, u, color, phase, rest);
  }
  function pose(run, clock) {
    const i = clamp(Math.floor(clock), 0, run.rows.length - 1);
    const row = run.rows[i],
      p = clamp(clock - i);
    const values = { ...row.before };
    for (const key of ["x", "y", "phi"])
      values[key] = lerp(row.before[key], row.after[key], p);
    return values;
  }
  function tag(c, w, h, text, x, y, bg, fg) {
    const large = w >= 560;
    c.font = "750 " + (large ? 14 : 12) + "px 'DM Sans', sans-serif";
    const width = c.measureText(text).width + 17,
      height = large ? 27 : 23;
    const a = clamp(x - width / 2, 6, w - width - 6),
      b = clamp(y - height, 5, h - height - 5);
    c.fillStyle = bg;
    c.beginPath();
    c.roundRect(a, b, width, height, height / 2);
    c.fill();
    c.fillStyle = fg;
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(text, a + width / 2, b + height / 2 + 0.3);
  }
  function trail(c, run, now, X, Y, color, width, mark = false) {
    const s = pose(run, now);
    const points = run.rows
      .slice(0, Math.ceil(now))
      .map((r) => [X(r.before.x), Y(r.before.y)]);
    points.push([X(s.x), Y(s.y)]);
    if (points.length < 2) return;
    if (mark) c.setLineDash([5, 6]);
    path(c, points, "#002b22b0", width + 2);
    path(c, points, color, width);
    c.setLineDash([]);
    oval(c, points[0][0], points[0][1], width, width, dark, color, 1.75);
  }
  function frame(w, h, world, s, past, other) {
    // Widen the view as a body leaves the opening. Keep the start and meal
    // visible even when the animal does not come back.
    const all = [s, ...past.map((row) => row.before)];
    if (other) all.push(other.last, ...other.rows.map((row) => row.before));
    const xmin = Math.min(-2.07, ...all.map((q) => q.x - 0.65));
    const xmax = Math.max(
      4.45,
      world.meals[0][0] + 0.55,
      ...all.map((q) => q.x + 0.65),
    );
    const ymin = Math.min(
      -2.16,
      world.meals[0][1] - 0.73,
      ...all.map((q) => q.y - 0.7),
    );
    const ymax = Math.max(
      2.16,
      world.meals[0][1] + 0.68,
      ...all.map((q) => q.y + 0.7),
    );
    const u = Math.min(w / (xmax - xmin), h / (ymax - ymin));
    const x = (xmin + xmax) / 2,
      y = (ymin + ymax) / 2;
    return {
      X: (a) => w / 2 + (a - x) * u,
      Y: (b) => h / 2 + (b - y) * u,
      u,
      px: (a, b) => [x + (a - w / 2) / u, y + (b - h / 2) / u],
    };
  }
  function display(
    canvas,
    run,
    clock,
    {
      name = "Bean",
      color = "gold",
      scent = true,
      small = false,
      other = null,
      companion = other,
    } = {},
  ) {
    const pen = sized(canvas);
    if (!pen) return;
    const { w, h, c } = pen,
      s = pose(run, clock),
      world = run.world;
    const camera = frame(
      w,
      h,
      world,
      s,
      run.rows.slice(0, Math.ceil(clock)),
      companion,
    );
    const { X, Y, u } = camera;
    c.fillStyle = "#04211820";
    c.fillRect(0, 0, w, h);
    const [a, b] = world.meals[0],
      fx = X(a),
      fy = Y(b);
    if (scent) {
      const g = c.createRadialGradient(fx, fy, 0, fx, fy, u * 4.2);
      for (let k = 0; k <= 20; k++)
        g.addColorStop(
          k / 20,
          "rgba(255,163,64," +
            (0.5 / (1 + (0.21 * k) ** 2)) * (1 - k / 20) +
            ")",
        );
      c.fillStyle = g;
      c.fillRect(0, 0, w, h);
      for (const r of [0.55, 1.2, 2.25, 3.6]) {
        c.setLineDash([2, 6]);
        oval(c, fx, fy, r * u, r * u, null, "#f9df974d", 1.3);
        c.setLineDash([]);
      }
    }
    const line = clamp(u * 0.036, 1.8, 4.5);
    if (other)
      trail(c, other, other.rows.length, X, Y, "#e7f9f5b0", line, true);
    trail(c, run, clock, X, Y, color === "blue" ? blue : gold, line);
    for (const k of [1, 2, 0])
      if (world.wood[k]) log(c, world.wood[k], u, X, Y);
    for (const block of world.wood.slice(3)) log(c, block, u, X, Y);
    const fed = run.arrived && clock >= run.arrived;
    if (!fed) berry(c, fx, fy, Math.max(u, small ? 32 : 63));
    else {
      glow(c, fx, fy, 0.53 * u, "#f7cf6799");
      oval(c, fx, fy, 0.29 * u, 0.29 * u, null, "#fff0acb0", 1.8);
    }
    walker(c, world, s, u, X, Y, color, clock * 1.6, clock >= run.rows.length);
    if (!small) {
      const atEnd = clock >= run.rows.length;
      if (!fed && Math.hypot(s.x - a, s.y - b) * u > 64) {
        tag(
          c,
          w,
          h,
          "Berry",
          fx,
          fy - 0.235 * Math.max(u, 65),
          "#f9ddba",
          dark,
        );
      }
      if (clock < 7 || atEnd) {
        const label = atEnd ? (fed ? "Found it!" : "Out of energy") : name;
        const above = s.y < -0.5 ? Y(s.y) + 0.32 * u + 25 : Y(s.y) - 0.29 * u;
        tag(
          c,
          w,
          h,
          label,
          X(s.x),
          above,
          atEnd && !fed ? "#ffccad" : ivory,
          dark,
        );
      }
    }
    return camera;
  }
  function portrait(canvas, color) {
    const pen = sized(canvas);
    if (!pen) return;
    const { w, h, c } = pen;
    glow(c, w * 0.5, h * 0.53, w * 0.5, "#36847f72");
    c.save();
    c.translate(w * 0.47, h * 0.58);
    c.rotate(-0.78);
    for (const a of [-1, 1]) {
      path(
        c,
        [
          [0, 0],
          [w * 0.39, a * h * 0.195],
        ],
        "#29473c",
        1.6,
      );
      oval(c, w * 0.39, a * h * 0.195, 2.3, 2.3, "#173e34");
    }
    beetle(c, 0, 0, 0, w * 1.66, color, 0, true);
    c.restore();
  }
  function closeup(canvas, run, t, color, intervention) {
    const pen = sized(canvas);
    if (!pen) return;
    const { w, h, c } = pen;
    const r = run.rows[t],
      s = r.before;
    const u = Math.min(w / 1.55, h / 1.38);
    const X = (a) => w / 2 + (a - s.x) * u,
      Y = (b) => h / 2 + (b - s.y) * u;
    for (const block of run.world.wood) log(c, block, u, X, Y);
    const arrow = (drive, shade, ghost) => {
      c.save();
      c.translate(X(s.x), Y(s.y));
      c.rotate(s.phi + drive * D.anatomy.turn);
      const end = 0.575 * u;
      if (ghost) c.setLineDash([4, 5]);
      path(
        c,
        [
          [0.19 * u, 0],
          [end, 0],
        ],
        shade,
        3.2,
      );
      c.setLineDash([]);
      path(
        c,
        [
          [end - 10, -6],
          [end, 0],
          [end - 10, 6],
        ],
        shade,
        3.2,
      );
      c.restore();
    };
    arrow(intervention.decision.turn, "#a6eeff", true);
    arrow(r.decision.turn, "#ffda64", false);
    walker(c, run.world, s, u, X, Y, color, 0, true);
  }
  return { display, portrait, closeup, pose, log, walker };
})();

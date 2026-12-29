// One engine transition at a time. The camera, annotation and interpolated
// poses belong to the reader. The paired inputs and outcomes come from Python.
"use strict";
const AnatomyArt = (() => {
  const { PI, sin, cos, min, max } = Math;
  const gold = "#ffe180",
    ice = "#a8eeff",
    pale = "#fffdf0",
    ink = "#10362e";
  function size(canvas) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const d = min(devicePixelRatio || 1, 2.5);
    if (
      canvas.width !== Math.round(w * d) ||
      canvas.height !== Math.round(h * d)
    ) {
      canvas.width = Math.round(w * d);
      canvas.height = Math.round(h * d);
    }
    const c = canvas.getContext("2d");
    c.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    c.clearRect(0, 0, w, h);
    c.lineCap = c.lineJoin = "round";
    return { w, h, c };
  }
  function oval(c, x, y, w, h, color, edge = null, l = 1, phi = 0) {
    c.beginPath();
    c.ellipse(x, y, w, h, phi, 0, PI * 2);
    if (color) {
      c.fillStyle = color;
      c.fill();
    }
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = l;
      c.stroke();
    }
  }
  function line(c, points, color, width = 2) {
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.lineWidth = width;
    c.strokeStyle = color;
    c.stroke();
  }
  function arrow(c, x, y, u, v, color, dotted = false, width = 3.6) {
    c.save();
    c.translate(x, y);
    c.rotate(Math.atan2(v - y, u - x));
    const d = Math.hypot(u - x, v - y);
    if (dotted) c.setLineDash([4, 6]);
    line(
      c,
      [
        [0, 0],
        [d - 2, 0],
      ],
      color,
      width,
    );
    c.setLineDash([]);
    line(
      c,
      [
        [d - 10, -7],
        [d, 0],
        [d - 10, 7],
      ],
      color,
      width,
    );
    c.restore();
  }
  function label({ c, w, h }, word, x, y, color = pale, target) {
    const font = w < 365 ? 11.8 : w < 480 ? 13.2 : 15.5;
    c.save();
    c.font = "730 " + font + "px 'DM Sans', sans-serif";
    const a = c.measureText(word).width + font * 1.3,
      b = font * 1.9;
    x = min(max(a / 2 + 8, x), w - a / 2 - 8);
    y = min(max(b / 2 + 8, y), h - b / 2 - 8);
    if (target) {
      const [tx, ty] = target;
      line(
        c,
        [
          [x, y],
          [x * 0.6 + tx * 0.4, y],
          [tx, ty],
        ],
        "#0a231ea8",
        4,
      );
      line(
        c,
        [
          [x, y],
          [x * 0.6 + tx * 0.4, y],
          [tx, ty],
        ],
        color,
        1.55,
      );
      oval(c, tx, ty, 3.4, 3.4, color, ink, 1);
    }
    c.beginPath();
    c.roundRect(x - a / 2, y - b / 2, a, b, b / 2);
    c.fillStyle = color;
    c.fill();
    c.fillStyle = ink;
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(word, x, y + 0.55);
    c.restore();
  }
  function ground({ c, w, h }, sea) {
    const fill = c.createRadialGradient(
      0.4 * w,
      0.4 * h,
      12,
      0.5 * w,
      0.4 * h,
      w * 0.7,
    );
    fill.addColorStop(0, sea ? "#1c5863" : "#246754");
    fill.addColorStop(1, sea ? "#082b3b" : "#0b302d");
    c.fillStyle = fill;
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < 100; i++) {
      const r = 0.4 + (1.5 * ((i * 29) % 41)) / 41;
      oval(
        c,
        (w * ((i * 71) % 103)) / 103,
        (h * ((i * 37) % 101)) / 101,
        r,
        r,
        "#a9ffe523",
      );
    }
  }
  function skip(c, x, y, scale, leap = 0) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    c.rotate(-0.17 * leap);
    const edge = "#452934";
    for (const [u, d] of [
      [-12, -24],
      [5, 4],
      [16, 26],
    ]) {
      line(
        c,
        [
          [u, -16],
          [d, 1 - 5 * leap],
          [d - 5, 2 - 6 * leap],
        ],
        edge,
        3.9,
      );
    }
    for (const f of [-1, 1]) {
      c.beginPath();
      c.moveTo(-12, -29);
      c.quadraticCurveTo(-12 + 5 * f, -51, -12 + 23 * f, -57 + 3 * f);
      c.strokeStyle = edge;
      c.lineWidth = 2.5;
      c.stroke();
      oval(c, -12 + 23 * f, -57 + 3 * f, 4.7, 4.7, "#ffd467", edge, 2.4);
    }
    const shell = c.createLinearGradient(0, -43, 0, -4);
    shell.addColorStop(0, "#ffe089");
    shell.addColorStop(1, "#ec7347");
    oval(c, 0, -22, 28, 21, shell, edge, 2.65, 0.25);
    oval(c, -9, -13, 15, 6, "#ffdc92");
    oval(c, 15, -32, 7, 2.5, "#fff4bc", null, 1, 0.8);
    for (const u of [-18, 2]) {
      oval(c, u, -24, 5.8, 7.9, edge);
      oval(c, u - 1, -26, 2.2, 2.6, "white");
    }
    oval(c, -9, -16.5, 1.8, 1.3, edge);
    c.restore();
  }
  function pad(c, x, y, r, lit) {
    c.save();
    c.translate(x, y);
    oval(c, 0, 10, r * 1.13, r * 0.56, null, "#8ad7b86b", 1.75);
    c.scale(r / 46, r / 46);
    oval(c, 0, 3, 45, 21, lit ? "#91af52" : "#5f9745");
    const leaf = c.createLinearGradient(0, -25, 0, 21);
    leaf.addColorStop(0, lit ? "#fff3a4" : "#d8ef82");
    leaf.addColorStop(1, lit ? "#efce61" : "#8bc457");
    c.beginPath();
    c.ellipse(0, -2, 45, 21, 0, PI * 0.85, PI * 2.72);
    c.lineTo(-6, 0);
    c.closePath();
    c.fillStyle = leaf;
    c.fill();
    for (const point of [
      [25, -12],
      [-16, -12],
      [17, 9],
    ])
      line(c, [[0, -2], point], lit ? "#cfab55" : "#7fb75d", 2);
    c.restore();
  }
  function hopper(pen, data, trial, stage, f, changed) {
    const { c, w, h } = pen;
    ground(pen, false);
    const prev = trial.before,
      next = trial.after;
    const gap = w * 0.181,
      base = 0.61 * h,
      r = min(gap * 0.455, h * 0.155);
    const x = (i) => 0.5 * w + (i - 2) * gap;
    const port = prev.intents.port;
    const shade = changed ? ice : gold;
    const showMove = stage >= 2;
    const where = data.sites.indexOf(prev.body.node);
    const end = data.sites.indexOf(next.body.node);
    const food = prev.observations["local.samples"].flat();
    const reading = stage === 1 ? prev.actions.ports : food;
    for (let i = 0; i < 5; i++) {
      const xx = x(i);
      pad(c, xx, base, r, stage > 0 && port === i);
      c.font = "660 " + (w > 460 ? 14 : 12) + "px 'DM Sans', sans-serif";
      c.fillStyle = "#d0ecdf";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText(data.sites[i], xx, base + r * 0.76 + 11);
      const len = stage === 1 ? reading[i] * 0.95 : reading[i] * 4.8;
      const width = gap * 0.76;
      c.fillStyle = "#aadaa62d";
      c.beginPath();
      c.roundRect(xx - width / 2, h * 0.84, width, 7, 4);
      c.fill();
      c.fillStyle = i === port ? shade : "#bbea9e";
      c.beginPath();
      c.roundRect(xx - width / 2, h * 0.84, width * len, 7, 4);
      c.fill();
      c.font =
        "720 " + min(17, max(10.7, w * 0.034)) + "px 'DM Sans',sans-serif";
      c.fillText(
        stage === 1
          ? (100 * reading[i]).toFixed(1) + "%"
          : reading[i].toFixed(3),
        xx,
        h * 0.92,
      );
    }
    if (stage > 0 && end !== where) {
      const a = x(where),
        b = x(end);
      c.setLineDash([4, 6]);
      c.beginPath();
      c.moveTo(a, base - r);
      c.quadraticCurveTo(b, base - 3.2 * r, b, base - r * 0.67);
      c.lineWidth = 2.3;
      c.strokeStyle = shade;
      c.stroke();
      c.setLineDash([]);
      line(
        c,
        [
          [b - 6, base - r * 0.67 - 6],
          [b, base - r * 0.67],
          [b + 6, base - r * 0.67 - 6],
        ],
        shade,
        2.4,
      );
    }
    const t = showMove ? f : 0;
    const leap = end === where ? 0 : sin(PI * t);
    const xx = x(where) + (x(end) - x(where)) * t;
    oval(c, xx, base + 3, r * 0.55, r * 0.114, "#395b4477");
    skip(c, xx, base - leap * r * 1.2, r * 0.022, leap);
    const title = [
      "Food within reach",
      "Preference for each hop",
      end === where ? "Same pad" : "One pad left",
      "Landed on pad " + next.body.node,
    ];
    label(pen, title[stage], w * 0.5, h * 0.136, stage ? shade : pale);
  }
  function draw(canvas, kind) {
    if (kind === "beetle") return DetourArt.portrait(canvas, "gold");
    const pen = size(canvas);
    if (!pen) return;
    const { c, w, h } = pen;
    if (kind === "hopper") skip(c, w * 0.54, h * 0.91, min(w / 72, h / 70));
    else {
      c.translate(w * 0.5, h * 0.5);
      const r = min(w, h) / 252;
      c.scale(r, r);
      FeederArt.body(c, { angle: 0.36, opening: 0, energy: 8, labels: false });
    }
  }

  function feeder(pen, data, trial, stage, f, changed) {
    const { c, w, h } = pen;
    ground(pen, true);
    const prev = trial.before,
      next = trial.after;
    const food = prev.actions.intake;
    const [dx, dy] = prev.intents.sample_delta;
    const [vx, vy] = prev.intents.velocity;
    const a = Math.atan2(dy, dx);
    const orientation = a - ((food - 1) * PI) / 2;
    const shade = changed ? ice : gold;
    const scale = min(w / 345, h / 371);
    const x = w * 0.478,
      y = h * 0.59;
    const toPixels = (92 * scale) / Math.hypot(dx, dy);
    const u = x + dx * toPixels,
      v = y + dy * toPixels;
    const moving = stage >= 2;
    const amount = moving ? f : 0;
    const X = x + vx * amount * toPixels,
      Y = y + vy * amount * toPixels;
    const px = x + vx * toPixels,
      py = y + vy * toPixels;
    for (let i = 0; i < 4; i++) {
      const phi = orientation + (i * PI) / 2;
      const ax = x + cos(phi) * scale * 92,
        ay = y + sin(phi) * scale * 92;
      oval(
        c,
        ax,
        ay,
        41 * scale,
        40 * scale,
        i + 1 === food && stage > 0 ? "#f7e16b37" : "#a6dbc30e",
        "#8edec351",
        1.2,
      );
    }
    if (changed && moving) {
      c.setLineDash([4, 5]);
      oval(c, x, y, 31 * scale, 31 * scale, "#ffffff16", "#ceedf4", 1.6);
      c.setLineDash([]);
    }
    c.save();
    c.translate(X, Y);
    c.scale(scale, scale);
    FeederArt.body(c, {
      angle: orientation,
      energy: moving ? next.body.energy : prev.body.energy,
      opening: stage ? food : 0,
      time: amount * 0.65,
      labels: true,
      base: "#48b8a9",
    });
    c.restore();
    if (moving && changed) {
      const xx = cos(a + PI * 0.5) * 42 * scale,
        yy = sin(a + PI * 0.5) * 42 * scale;
      arrow(c, x + xx, y + yy, px + xx, py + yy, ice, true, 2.7);
    }
    if (stage === 0) {
      label(pen, "Surface", w * 0.17, h * 0.16, pale, [
        u - 24 * scale,
        v - 22 * scale,
      ]);
      label(pen, "Arm 1", w * 0.82, h * 0.88, pale, [
        x + cos(orientation) * 94 * scale,
        y + sin(orientation) * 94 * scale + 17 * scale,
      ]);
    } else if (stage === 1) {
      label(pen, "Open arm " + food, w * 0.24, h * 0.17, gold, [
        u - 18 * scale,
        v,
      ]);
    } else {
      label(
        pen,
        changed ? "Pull forward" : "Stay rooted",
        w * 0.226,
        h * 0.13,
        shade,
        [X - 21 * scale, Y],
      );
      label(
        pen,
        stage === 2 ? "Meal" : "Food +" + prev.events.received,
        w * 0.83,
        h * 0.67,
        gold,
        [u + 26 * scale, v + 13 * scale],
      );
    }
  }
  function beetle(pen, data, trial, stage, f, changed) {
    const { c, w, h } = pen;
    const prev = trial.before,
      next = trial.after;
    const a = prev.body,
      b = next.body;
    const shade = changed ? ice : gold;
    const scale = min(w / 1.46, h / 1.12);
    const X = (x) => w * 0.38 + (x - a.x) * scale;
    const Y = (y) => h * 0.534 + (y - a.y) * scale;
    const wall = data.world.wood[0];
    for (const box of data.world.wood) DetourArt.log(c, box, scale, X, Y);
    const close = X(wall[0] - wall[2]);
    const far = X(wall[0] + wall[2]);
    const amount = stage >= 2 ? f : 0;
    const rot = min(1, amount * 2);
    const walk = max(0, amount * 2 - 1);
    const s = {
      ...a,
      x: a.x + walk * (b.x - a.x),
      y: a.y + walk * (b.y - a.y),
      phi: a.phi + rot * (b.phi - a.phi),
    };
    if (stage > 0) {
      for (const d of [data.original, data.changed]) {
        const phi = d.before.intents.phi;
        const r = scale * 0.55;
        const selected = d === trial;
        arrow(
          c,
          X(a.x) + cos(phi) * scale * 0.16,
          Y(a.y) + sin(phi) * scale * 0.16,
          X(a.x) + cos(phi) * r,
          Y(a.y) + sin(phi) * r,
          selected ? shade : "#e2f5e8bf",
          !selected,
          selected ? 4 : 2.1,
        );
      }
    }
    DetourArt.walker(
      c,
      data.world,
      s,
      scale,
      X,
      Y,
      "gold",
      amount * 5,
      amount === 0 || amount === 1,
    );
    if (stage === 0) {
      const k = DetourWorld.tips(a)[0];
      const hit = DetourWorld.contact(a.x, a.y, ...k, data.world.wood);
      label(
        pen,
        changed ? "Hidden touch" : "Touch",
        w * 0.24,
        h * 0.13,
        shade,
        [X(a.x + k[0] * hit) - 6, Y(a.y + k[1] * hit)],
      );
      label(pen, "Log", w * 0.87, h * 0.86, pale, [
        0.5 * (close + far),
        h * 0.705,
      ]);
      label(pen, "Feelers", w * 0.225, h * 0.867, pale, [
        X(a.x + 0.172),
        Y(a.y + 0.093),
      ]);
    } else {
      const diff = ((b.phi - a.phi) * 180) / PI;
      const q = diff < 0 ? "left" : "right";
      label(
        pen,
        Math.abs(diff).toFixed(1) + "° " + q,
        w * 0.228,
        h * 0.136,
        shade,
      );
      if (stage === 1)
        label(pen, "Steering", w * 0.21, h * 0.86, pale, [
          X(s.x) - 0.06 * scale,
          Y(s.y) + 0.07 * scale,
        ]);
      else
        label(pen, "One step", w * 0.25, h * 0.86, pale, [
          X(s.x),
          Y(s.y) + 0.09 * scale,
        ]);
    }
  }
  function paint(canvas, kind, data, changed, stage, progress = 1) {
    const pen = size(canvas);
    if (!pen) return;
    const trial = changed ? data.changed : data.original;
    ({ beetle, feeder, hopper })[kind](
      pen,
      data,
      trial,
      stage,
      progress,
      changed,
    );
  }
  return { draw, paint };
})();

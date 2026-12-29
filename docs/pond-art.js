// All marks here are for the observer. The world runs in Node with this
// file absent. Between decisions we interpolate positions and articulate
// the swimming stroke, gills and wake from the body's actual motion.
"use strict";
const PondArt = (() => {
  const pi = Math.PI,
    tau = pi * 2;
  const sin = Math.sin,
    cos = Math.cos;
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const palettes = [
    // belly, mid tone, shade, crest, tip, outline
    ["#fffdea", "#ffe1b3", "#de906d", "#ffbaa4", "#f56269", "#8c3948"],
    ["#edffef", "#aaead0", "#66bbaa", "#b4eef6", "#51a5e0", "#24567e"],
    ["#fff2fa", "#edccff", "#bb8ddd", "#f7c4e7", "#d461c7", "#793d92"],
    ["#fff9d7", "#ffdf79", "#e59b46", "#ffb57d", "#f07836", "#8e472c"],
    ["#e9ffff", "#b9e3ff", "#7da3e3", "#e0e4ff", "#917fe3", "#403987"],
    ["#fcffe6", "#d4f583", "#74bb85", "#94f1b4", "#17b8a1", "#187566"],
  ];
  const palette = (id) => palettes[(id - 1) % palettes.length];
  const cache = new Map();
  function paint(c, fill, line, width = 1, p) {
    if (fill) {
      c.fillStyle = fill;
      if (p) c.fill(p);
      else c.fill();
    }
    if (line) {
      c.strokeStyle = line;
      c.lineWidth = width;
      if (p) c.stroke(p);
      else c.stroke();
    }
  }
  function shape(c, d, fill, line, width = 1) {
    let path = cache.get(d);
    if (!path) {
      path = new Path2D(d);
      cache.set(d, path);
    }
    paint(c, fill, line, width, path);
  }
  function oval(c, x, y, rx, ry, fill, line, width = 1, angle = 0) {
    c.beginPath();
    c.ellipse(x, y, Math.max(0.001, rx), Math.max(0.001, ry), angle, 0, tau);
    paint(c, fill, line, width);
  }
  function dot(c, x, y, r, col) {
    oval(c, x, y, r, r, col);
  }
  function gradient(c, x0, y0, x1, y1, ...colors) {
    const g = c.createLinearGradient(x0, y0, x1, y1);
    for (let i = 0; i < colors.length; i++)
      g.addColorStop(i / (colors.length - 1), colors[i]);
    return g;
  }
  function round(c, x, y, r, ...colors) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    for (let i = 0; i < colors.length; i++)
      g.addColorStop(i / (colors.length - 1), colors[i]);
    return g;
  }
  function halo(c, x, y, r, col) {
    dot(c, x, y, r, round(c, x, y, r, col, col.slice(0, 7) + "00"));
  }
  function sparkle(c, x, y, r, col) {
    c.save();
    c.translate(x, y);
    c.scale(r, r);
    shape(
      c,
      "M0 -1.32 Q.07 -.15 1 0 Q.08 .11 0 1.32 Q-.1 .12 -1 0 Q-.09 -.16 0 -1.32",
      col,
    );
    c.restore();
  }
  // A strip of muscle and a translucent fin follow the same sinuous spine.
  // The wave travels away from the head and grows towards the free end.
  function tail(c, t, f, p) {
    const sway = 0.27 + 0.73 * f;
    const n = 16,
      knots = [];
    let x = -11,
      y = 0;
    for (let i = 0; i <= n; i++) {
      const u = i / n,
        a = sway * (0.35 + u * 0.92) * sin(t - u * 4.9);
      knots.push({ x, y, tx: sin(a), ty: cos(a), u });
      x -= 3.15 * cos(a);
      y += 3.15 * sin(a);
    }
    function ribbon(width, fill, line, lw = 1) {
      c.beginPath();
      for (let i = 0; i <= n; i++) {
        const { x, y, tx, ty, u } = knots[i],
          w = width(u);
        c.lineTo(x + tx * w, y + ty * w);
      }
      for (let i = n; i >= 0; i--) {
        const { x, y, tx, ty, u } = knots[i],
          w = width(u);
        c.lineTo(x - tx * w, y - ty * w);
      }
      c.closePath();
      paint(c, fill, line, lw);
    }
    ribbon(
      (u) => (11.5 + 5 * Math.sin(1.25 * pi * u)) * Math.sqrt(1 - u),
      gradient(c, 0, 0, -58, 0, p[2], p[3], p[4] + "bb"),
      p[3] + "db",
      1.5,
    );
    ribbon(
      (u) => 11 * Math.pow(1 - u, 1.55),
      gradient(c, -7, 0, -57, 0, p[2], p[1], p[0]),
      p[2] + "60",
    );
    for (const k of [6, 9, 12]) {
      const q = knots[k];
      dot(c, q.x, q.y, 2.13 - k / 10, p[0]);
    }
  }
  function crest(c, t, s, p) {
    c.save();
    c.scale(1, s);
    c.rotate(-0.09 + 0.105 * sin(t * 0.92));
    for (const j of [-1, 0, 1]) {
      c.save();
      c.translate(-4, 18);
      c.rotate(0.54 + j * 0.58 + 0.08 * sin(t + j));
      c.scale(j ? 0.89 : 1, j ? 0.84 : 1);
      shape(
        c,
        "M 0 0 Q -12 9 -5 18 Q 0 25 5 18 Q 11 11 0 0",
        gradient(c, 0, 0, 1, 20, p[2], p[4], p[3]),
        p[5],
        1.15,
      );
      shape(c, "M -2 3 Q -6 11 -2 18", null, "#fff8ed9c", 1.4);
      dot(c, 1, 17, 1.55, p[0] + "a9");
      c.restore();
    }
    c.restore();
  }
  function eye(c, x, y, blink, hurt) {
    c.save();
    c.translate(x, y);
    if (blink || hurt) {
      shape(
        c,
        hurt ? "M-5 -2 L3 0 L-5 3" : "M-5 1 Q0 -4 5 1",
        null,
        "#3e2a39",
        2.85,
      );
    } else {
      oval(c, 0, 0.5, 6.9, 6.45, "#ffffffbe");
      oval(
        c,
        0.65,
        -0.1,
        5.7,
        5.85,
        gradient(c, 0, -4, 0, 6, "#201a2a", "#2d1e2e", "#71414a"),
        "#311c2e",
        0.9,
      );
      dot(c, 1.85, -2.45, 2.14, "#fff");
      dot(c, -1.75, 2.38, 0.99, "#ffedd9");
    }
    c.restore();
  }
  function swimmer(
    c,
    id,
    phi,
    time,
    stroke,
    effort = 0,
    eating = false,
    hurt = false,
    blink = false,
  ) {
    const p = palette(id),
      f = clamp(effort);
    c.save();
    c.lineJoin = "round";
    c.lineCap = "round";
    c.rotate(phi);
    tail(c, stroke, f, p);
    for (const s of [-1, 1]) {
      c.save();
      c.scale(1, s);
      c.translate(-18, 9);
      c.rotate(0.41 + (0.22 + 0.39 * f) * sin(stroke + 0.5));
      oval(
        c,
        0,
        6,
        5.2,
        11,
        gradient(c, 0, 0, 0, 17, p[2], p[1], p[0]),
        p[5] + "92",
        1.3,
      );
      c.restore();
    }
    oval(
      c,
      -10,
      0,
      19,
      16,
      gradient(c, -27, 0, 8, 0, p[1], p[2], p[0]),
      p[5] + "8a",
      1.25,
    );
    for (const s of [-1, 1]) crest(c, stroke, s, p);
    const pulse = eating ? 0.05 * sin(time * 20) : 0.017 * sin(time * 3 + id);
    c.scale(1 + pulse, 1 - pulse);
    const skin = round(c, 6, -6, 34, p[0], p[0], p[1], p[2]);
    shape(
      c,
      "M 26 0 C 26 -20 16 -26 -1 -25 C -16 -24 -21 -13 -21 0 C -21 13 -16 24 -1 25 C 16 26 26 20 26 0 Z",
      skin,
      p[5] + "c0",
      1.3,
    );
    shape(c, "M -13 -16 Q -5 -26 9 -22", null, "#ffffffbf", 2.15);
    for (let j = -1; j < 2; j++)
      dot(c, -9 - Math.abs(j) * 3, j * 6, j ? 1.52 : 2.08, p[2] + "ad");
    for (const s of [-1, 1]) {
      oval(c, 5, s * 17, 3.3, 4.9, p[4] + "91", null, 0, s * 0.48);
      c.save();
      c.scale(1, s);
      eye(c, 10, 10.6, blink || eating, hurt);
      c.restore();
    }
    if (hurt) oval(c, 18, 0, 3, 2.8, "#613042");
    else if (eating) oval(c, 17, 0, 2.2 + 1.8 * sin(time * 18), 3.7, "#853945");
    else shape(c, "M15 -3.3 Q20 0 15 3.3", null, "#622d37", 1.95);
    if (hurt && Math.round(time * 10) % 2) oval(c, 1, 0, 23, 24, "#ff463365");
    c.restore();
  }
  function apple(c, t) {
    c.save();
    c.rotate(0.13 * sin(t * 2.1));
    c.translate(0, 1.45 * sin(t * 3));
    c.lineCap = "round";
    const skin = round(
      c,
      -7,
      -6,
      24,
      "#ffffb8",
      "#d4f451",
      "#85cd30",
      "#33984b",
    );
    shape(
      c,
      "M 0 -10 C -12 -20 -24 -6 -14 10 Q -7 21 0 17 Q 10 20 15 6 C 24 -14 6 -16 0 -10 Z",
      skin,
      "#d4ff9c",
      1.8,
    );
    shape(c, "M-1 -8 Q 1 -17 7 -21", null, "#765228", 3.2);
    shape(
      c,
      "M2 -15 Q0 -27 -14 -23 Q-9 -12 2 -15",
      gradient(c, -5, -15, -8, -23, "#419530", "#c1fa65"),
      "#dafc97",
      1.15,
    );
    shape(c, "M-12 0 Q-12 -6 -7 -6", null, "#ffffee", 3.4);
    dot(c, 7, 7, 2, "#f6fe79");
    dot(c, 4, 11, 1.1, "#f5ff75");
    c.restore();
  }
  function biter(c, phi, t, rush = 0) {
    c.save();
    c.rotate(phi);
    c.lineJoin = "round";
    c.lineCap = "round";
    const wave = sin(t * (rush ? 12 : 7));
    c.save();
    c.translate(-20, 0);
    c.rotate(wave * (rush ? 0.6 : 0.27));
    shape(
      c,
      "M0 6 L-34 17 L-25 2 L-41 -3 L-27 -7 L-31 -20 L3 -9",
      gradient(c, -35, 0, -3, 0, "#ff573c", "#b43247", "#621d47"),
      "#ff8972",
      1.45,
    );
    c.restore();
    for (const j of [-1, 1]) {
      c.save();
      c.scale(1, j);
      c.rotate(0.1 * wave);
      shape(
        c,
        "M-6 17 L-23 38 L-28 25 L-43 25 L-29 10 Z",
        gradient(c, -36, 34, -12, 17, "#ff8d50", "#f52f40", "#862343"),
        "#ff8562",
        1.35,
      );
      shape(
        c,
        "M-11 20 L-6 37 L11 23",
        gradient(c, -5, 37, -5, 20, "#ffb04b", "#e1293f"),
        "#ffc87f",
        1.3,
      );
      c.restore();
    }
    const skin = round(
      c,
      6,
      -12,
      46,
      "#ff6c36",
      "#f43a30",
      "#b81942",
      "#551b46",
    );
    shape(
      c,
      "M28 0 Q29 -32 -8 -26 L-7 -32 Q-38 -21 -34 0 Q-38 23 -7 32 L-8 26 Q29 31 28 0",
      skin,
      "#ff8662",
      1.95,
    );
    shape(c, "M-31 -3 L-14 -13 L-18 0 L-14 12 L-31 4 L-21 0 Z", "#81203b");
    shape(c, "M-16 -6 L-3 -12 L-8 0 L-3 12 L-16 6 L-12 0 Z", "#a21939");
    for (const j of [-1, 1]) {
      c.save();
      c.scale(1, j);
      shape(c, "M5 2 Q-6 10 1 21 Q17 25 15 10 Z", "#5c172e");
      shape(c, "M6 5 Q2 16 6 19 Q15 19 14 11 Z", "#ffeb7a");
      oval(c, 10, 13, 3, 2.05, "#4c1c30");
      shape(c, "M-2 0 L-6 11 L12 4", null, "#fb4c3e", 2);
      shape(c, "M3 2 Q8 8 21 16", null, "#581522", 2.4);
      c.restore();
    }
    c.save();
    c.translate(23, 0);
    c.scale(rush ? 1.28 : 1, 1);
    shape(
      c,
      "M0 -20 Q-12 -4 -4 12 L-5 20 Q15 9 12 0 Q11 -14 0 -20",
      "#481129",
      "#7f1831",
      1.75,
    );
    shape(
      c,
      "M-2 -16 L9 -12 L-4 -8 L5 -4 L-6 1 L5 5 L-3 9 L9 12 L-3 16 Q-11 -2 -2 -16",
      "#fff2d8",
    );
    c.restore();
    c.restore();
  }
  function firefly(c, phi, t, blue = false) {
    c.save();
    c.rotate(phi);
    for (const j of [-1, 1]) {
      c.save();
      c.scale(1, j);
      oval(
        c,
        -5,
        11,
        13,
        6 + 2 * sin(t * 20),
        "#dfffffea",
        "#ffffff",
        1.2,
        -0.7,
      );
      c.restore();
    }
    oval(c, 4, 0, 12, 8, "#593452", "#ffca80", 1.7);
    dot(c, 7, -3, 1.7, "#fff");
    dot(c, 7, 3, 1.7, "#fff");
    halo(c, -9, 0, 26, blue ? "#58c3ff" : "#ffc712ff");
    dot(
      c,
      -9,
      0,
      10,
      round(
        c,
        -10,
        0,
        10,
        "#fff",
        blue ? "#b4f6ff" : "#fff692",
        blue ? "#4698ff" : "#ffcf22",
      ),
    );
    c.restore();
  }
  function paintIcon(canvas, kind, id = 1) {
    if (!canvas) return;
    const size = 176;
    canvas.width = canvas.height = size;
    const c = canvas.getContext("2d");
    c.translate(size / 2, size / 2);
    const scale =
      size /
      (kind === "apple" || kind === "light" ? 49 : kind === "hatch" ? 91 : 94);
    c.scale(scale, scale);
    if (kind === "apple") {
      c.translate(0, 3);
      apple(c, 0.95);
    } else if (kind === "hunter") {
      c.translate(-4, 0);
      biter(c, pi * 0.9, 0.4);
    } else if (kind === "light") firefly(c, -pi * 0.33, 0.85);
    else if (kind === "hatch") {
      c.translate(5, -3);
      swimmer(c, id, -0.68, 0.4, -0.5, 0.2);
    } else {
      c.translate(0, -6);
      c.scale(1.3, 1.3);
      swimmer(c, id, pi * 0.5, 0.1, 0.5, 0);
    }
  }

  // Other experiments share the characters without loading the pond simulator.
  const art = { paintIcon, swimmer, apple, biter, firefly, palette };
  if (typeof PondWorld === "undefined") return art;
  const W = PondWorld,
    scale = 125,
    fw = W.width * scale,
    fh = W.height * scale;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const spot = (p) => ({ x: p.x * scale, y: p.y * scale });
  function view(canvas, camera) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return null;
    const ratio = Math.min(2.5, devicePixelRatio || 1),
      k = Math.min(w / fw, h / fh) * (camera?.zoom ?? 1);
    const pw = Math.round(w * ratio),
      ph = Math.round(h * ratio);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const x = camera ? -camera.x * scale : (w / k - fw) * 0.5,
      y = camera ? -camera.y * scale : (h / k - fh) * 0.5;
    if (camera) {
      canvas.style.backgroundSize = k * fw + "px " + k * fh + "px";
      canvas.style.backgroundPosition = k * x + "px " + k * y + "px";
    } else if (canvas.dataset.zoomed) {
      canvas.style.backgroundSize = "";
      canvas.style.backgroundPosition = "";
      delete canvas.dataset.zoomed;
    }
    if (camera) canvas.dataset.zoomed = "1";
    const c = canvas.getContext("2d");
    c.setTransform(k * ratio, 0, 0, k * ratio, k * ratio * x, k * ratio * y);
    c.clearRect(-x - 2, -y - 2, w / k + 4, h / k + 4);
    c.lineCap = "round";
    c.lineJoin = "round";
    return {
      c,
      w,
      h,
      k,
      x,
      y,
      right: camera ? w / k - x : fw + x,
      bottom: camera ? h / k - y : fh + y,
      ui: clamp(1 / k, 0.96, 2.9),
      zoom: clamp(0.94 + 0.22 / k, 1.1, 1.67),
    };
  }
  function pick(canvas, px, py) {
    const rect = canvas.getBoundingClientRect();
    const scale = Math.min(rect.width / W.width, rect.height / W.height);
    return {
      x: (px - rect.left - rect.width / 2) / scale + W.width / 2,
      y: (py - rect.top - rect.height / 2) / scale + W.height / 2,
    };
  }
  function place(canvas, p) {
    const rect = canvas.getBoundingClientRect();
    const k = Math.min(rect.width / W.width, rect.height / W.height);
    return {
      x: rect.width / 2 + (p.x - W.width / 2) * k,
      y: rect.height / 2 + (p.y - W.height / 2) * k,
    };
  }
  function record(s, last = null) {
    const sprite = (p) =>
      p && { id: p.id, x: p.x, y: p.y, vx: p.vx, vy: p.vy, r: p.r, phi: p.phi };
    const h = s.hunter;
    return {
      tick: s.tick,
      bodies: s.bodies.map((b) => {
        const prev = last?.bodies.find((q) => q.id === b.id);
        const d = prev && prev.age < b.age ? W.distance(prev, b) : 0;
        const v = (prev?.effort ?? 0) * 0.65 + d * W.hz * 0.35;
        return {
          ...sprite(b),
          age: b.age,
          energy: b.energy,
          health: b.health,
          parent: b.parent,
          hurt: b.hurt,
          rest: b.rest,
          meals: b.meals,
          wounds: b.wounds,
          stroke:
            (prev?.stroke ?? b.id * 0.27) +
            (prev?.age === b.age ? 0 : W.dt * 3 + d * 8.2),
          effort: v,
        };
      }),
      fruit: s.fruit.map((p) => ({
        ...sprite(p),
        born: p.born,
        source: p.source,
      })),
      hunter: h && {
        ...sprite(h),
        age: h.age,
        state: h.state,
        left: h.left,
        target: h.target,
      },
      light: s.light && {
        ...sprite(s.light),
        sting: s.light.sting,
        recolored: s.light.recolored,
      },
      events: s.events
        .filter((e) => s.tick - e.tick < 3 * W.hz)
        .map((e) => ({ ...e })),
    };
  }
  function lerp(a, b, f) {
    if (!a || !b || a.id !== b.id) return b;
    return {
      ...b,
      x: a.x + (b.x - a.x) * f,
      y: a.y + (b.y - a.y) * f,
      phi: a.phi + W.turn(a.phi, b.phi) * f,
      stroke: a.stroke + (b.stroke - a.stroke) * f,
    };
  }
  function sun({ c, x, y, right, bottom }, t, night) {
    if (night > 0) {
      c.fillStyle = "rgba(7,17,58," + night * 0.47 + ")";
      c.fillRect(-x, -y, right + x, bottom + y);
    }
    c.save();
    for (let i = 1; i < 89; i++) {
      const a = i * 27.31;
      const u = (((i * 173.591 + 9 * sin(t * 0.37 + a)) % fw) + fw) % fw;
      const v = (((i * 67.97 - 18 * sin(t * 0.15 + a)) % fh) + fh) % fh;
      const pulse = 0.55 + 0.45 * sin(a + 1.25 * t);
      const r = 1.4 + sin(a * 9);
      c.globalAlpha = (0.13 + 0.41 * pulse) * (0.8 + night * 0.3);
      if (i % 9 === 0) {
        sparkle(c, u, v, 3.7 * pulse, "#faffdf");
      } else if (i % 6 === 0) {
        oval(c, u, v, 1.9 * r, 1.9 * r, null, "#ccfff2a3", 1.4);
        dot(c, u - r, v - r, 0.71, "#fff");
      } else dot(c, u, v, r * 0.73, i % 2 ? "#fffbc0" : "#b4faff");
    }
    for (const [a, b, n] of [
      [82, 111, 1],
      [878, 493, 4],
      [721, 14, 2],
      [484, 555, 7],
    ]) {
      const phase = (t * 0.24 + 0.27 * n) % 1;
      c.globalAlpha = 0.19 * sin(phase * pi);
      oval(c, a, b, phase * 46, phase * 33, null, "#bafff0", 1.4);
      oval(c, a, b, phase * 59, phase * 43, null, "#cbfff8", 1);
    }
    c.restore();
  }
  function wake(c, frames, body, tint = "#c2fffe", long = false) {
    const list = [];
    for (
      let i = frames.length - 1;
      i >= Math.max(0, frames.length - (long ? 64 : 16));
      i--
    ) {
      const p = frames[i].bodies.find((q) => q.id === body.id);
      if (!p) break;
      list.push(p);
    }
    if (list.length < 2) return;
    c.save();
    for (let j = 1; j < list.length; j++) {
      const p = spot(list[j]),
        q = spot(list[j - 1]),
        v = 1 - j / list.length;
      if (long) {
        c.globalAlpha = 0.3 + 0.53 * v;
        c.beginPath();
        c.moveTo(q.x, q.y);
        c.lineTo(p.x, p.y);
        paint(c, null, tint, 3.8);
      } else if (list[j].effort > 0.18) {
        // A pair of bow waves follows the previous turns of the body.
        const a = list[j].phi,
          width = 22 + 1.7 * j,
          side = j % 2 ? 1 : -1,
          off = side * (width + 3.5 * sin(list[j].stroke));
        c.globalAlpha = v * 0.48 * clamp(list[j].effort);
        dot(c, p.x - sin(a) * off, p.y + cos(a) * off, 1.8 + sin(j * 15), tint);
        if (list[j].age % 5 === 0) {
          c.globalAlpha *= 0.73;
          for (const k of [-1, 1]) {
            const mid = a + k * 1.81 + 0.13 * sin(list[j].stroke);
            c.beginPath();
            c.arc(p.x, p.y, width + 11, mid - 0.42, mid + 0.42);
            paint(c, null, tint, 1.6);
          }
        }
      }
    }
    c.restore();
  }
  function tag(
    v,
    p,
    text,
    col,
    ink,
    above = true,
    offset = 51,
    triangle = true,
    small = false,
  ) {
    if (!text) return;
    const { c, x, y, ui, zoom } = v;
    c.save();
    const size = ui * (small ? 0.86 : 1);
    c.font = "650 14px system-ui, sans-serif";
    c.textAlign = "center";
    c.textBaseline = "middle";
    const w = Math.ceil(c.measureText(text).width) + 23,
      h = 28;
    const minY = -y + size * 21,
      maxY = v.bottom - size * 21;
    const d = offset * zoom + size * 14;
    if (p.y - d < minY) above = false;
    else if (p.y + d > maxY) above = true;
    const cx = clamp(
      p.x,
      -x + size * (5 + w / 2),
      v.right - size * (5 + w / 2),
    );
    const cy = clamp(p.y + (above ? -d : d), minY, maxY);
    c.translate(cx, cy);
    c.scale(size, size);
    c.beginPath();
    c.roundRect(-w / 2, -h / 2 + 2, w, h, 14);
    paint(c, "#001c2c3d");
    if (triangle) {
      c.save();
      c.scale(1, above ? 1 : -1);
      c.translate(clamp((p.x - cx) / size, -w / 2 + 12, w / 2 - 12), 0);
      shape(c, "M-6 13 L0 20 L6 13", col);
      c.restore();
    }
    c.beginPath();
    c.roundRect(-w / 2, -h / 2, w, h, 14);
    paint(c, col);
    c.fillStyle = ink;
    c.fillText(text, 0, 0.55);
    c.restore();
    return { x: cx, y: cy, w: w * size, h: h * size };
  }
  function drops(c, p, t, colors, n = 9) {
    if (t < 0 || t >= 1) return;
    c.save();
    c.globalAlpha = 1 - t * t;
    for (let i = 0; i < n; i++) {
      const a = i * 2.39996,
        r = (19 + 64 * Math.pow(t, 0.76)) * (0.87 + 0.24 * sin(i * 96));
      const x = p.x + r * cos(a),
        y = p.y + r * sin(a) + t * t * 27;
      const s = (4 + sin(a * 13) * 1.5) * (1 - t);
      if (i % 3 === 2) sparkle(c, x, y, s * 1.8, colors[i % colors.length]);
      else dot(c, x, y, s, colors[i % colors.length]);
    }
    c.restore();
  }
  function feedback(v, event, time, focus, names) {
    const { c, zoom } = v;
    const age = time - event.tick / W.hz;
    if (age < 0 || age >= 2.1) return;
    const p = spot(event),
      own = event.body === focus;
    const hit = event.type === "bite" || event.type === "sting",
      meal = ["eat", "gift"].includes(event.type),
      birth = event.type === "hatch",
      death = event.type === "death";
    if (event.tick === 0) return;
    if (hit || meal || birth || death) {
      const stroke = hit ? "#ff655b" : meal ? "#d8ff71" : "#ffeca8";
      c.save();
      if (!still) {
        drops(
          c,
          p,
          age * 1.32,
          [stroke, "#fffcef", hit ? "#ff995d" : meal ? "#7bdf43" : "#ffb985"],
          15,
        );
        c.globalAlpha = clamp(0.7 - age * 0.74);
        oval(c, p.x, p.y, 18 + age * 90, 18 + age * 88, null, stroke, 3);
      }
      if (age < 1.88 && (own || birth || death)) {
        c.globalAlpha = clamp((1.88 - age) * 2.05);
        const text = hit
          ? event.type === "sting"
            ? "Stung!"
            : "Ouch!"
          : meal
            ? "Energy +" + Math.round(event.energy * 100) + "%"
            : birth
              ? names(event.body) + " hatched"
              : names(event.body) + " died";
        tag(
          v,
          p,
          text,
          hit ? "#ffb4a0" : meal ? "#dbff96" : "#fff5d7",
          hit ? "#511827" : "#153a29",
          p.y > 123,
          53 + Math.min(age, 1) * 26,
          false,
        );
      }
      c.restore();
    } else if (
      (event.type === "fruit" ||
        event.type === "arrive" ||
        event.type === "shine") &&
      age < 0.92
    ) {
      c.save();
      c.globalAlpha = clamp(0.84 - age);
      for (const f of [1, 0.76]) {
        oval(
          c,
          p.x,
          p.y,
          (19 + age * 64) * f,
          (18 + age * 53) * f,
          null,
          event.type === "arrive" ? "#ff7b69" : "#d4fef5",
          1.6 * zoom,
        );
      }
      c.restore();
    }
  }

  function render(canvas, frames, opt = {}) {
    const v = view(canvas, opt.camera),
      s = frames.at(-1);
    if (!v || !s) return;
    const { c, zoom } = v;
    const {
      fraction = 1,
      focus = 1,
      names = (id) => "Pip",
      labels = true,
      trace = false,
    } = opt;
    const last = frames.at(-2),
      f = still ? 1 : clamp(fraction);
    const time = last
      ? (last.tick + (s.tick - last.tick) * f) / W.hz
      : s.tick / W.hz;
    const t = still ? 1 : time;
    const night = clamp(-cos((time * pi) / 65) * 1.55 - 0.46);
    sun(v, t, night);
    const bodies = s.bodies.map((b) =>
      lerp(
        last?.bodies.find((a) => a.id === b.id),
        b,
        f,
      ),
    );
    const chosen = bodies.find((b) => b.id === focus);
    const h = lerp(last?.hunter, s.hunter, f),
      l = lerp(last?.light, s.light, f);
    for (const b of bodies)
      wake(
        c,
        frames,
        b,
        palette(b.id)[0],
        trace && (b.id === focus || !!opt.pair),
      );
    for (const fruit of s.fruit) {
      const p = spot(fruit),
        age = time - fruit.born / W.hz;
      const q =
        (fruit.born === 0 || still ? 1 : 0.35 + 0.65 * clamp(age * 3.5)) * zoom;
      c.save();
      c.translate(p.x, p.y);
      c.scale(q, q);
      halo(c, 0, 2, 77, "#a5ff3968");
      oval(c, 3, 8, 20, 17, "#00222a6b");
      apple(c, t + fruit.id);
      sparkle(c, -23, -15, 2.9 + sin(t * 3 + fruit.id) * 2.2, "#fffddb");
      sparkle(c, 18, 14, 1.95 + sin(t * 4) * 1.1, "#fffbd4");
      c.restore();
      if (
        labels &&
        s.fruit.length <= 2 &&
        (!chosen || W.distance(chosen, fruit) > 1.04 * zoom) &&
        !h
      )
        tag(v, p, "Food", "#dfff9f", "#193d24", false, 31, true, true);
    }
    if (l) {
      const p = spot(l);
      c.save();
      c.translate(p.x, p.y);
      c.scale(zoom, zoom);
      halo(
        c,
        0,
        0,
        67,
        l.sting ? "#ff544bc2" : l.recolored ? "#4cb6ff9e" : "#fad84595",
      );
      if (l.sting) {
        // Observer warning. The retinal material stays unchanged.
        c.save();
        c.rotate(0.2 * t);
        for (let k = 0; k < 9; k++) {
          c.rotate(tau / 9);
          shape(c, "M22 -4 L35 0 L22 4Z", "#ff6e59", "#ffdcac", 1.15);
        }
        c.restore();
      }
      firefly(c, l.phi, t, l.recolored);
      c.restore();
      if (!chosen || W.distance(chosen, l) > 1.1 * zoom)
        tag(
          v,
          p,
          l.sting ? "You · sting" : "You",
          l.sting ? "#ffab94" : l.recolored ? "#90deff" : "#ffe48a",
          "#362a1d",
          false,
          l.sting ? 42 : 31,
          true,
          true,
        );
    }
    if (h) {
      const p = spot(h),
        angle = h.phi;
      if (trace) {
        const start = frames.find((f) => f.hunter?.id === h.id)?.hunter;
        if (start) {
          c.save();
          c.setLineDash([9, 10]);
          c.beginPath();
          c.moveTo(start.x * scale, start.y * scale);
          c.lineTo(p.x, p.y);
          paint(c, null, "#ffaf88d1", 3 * zoom);
          c.restore();
        }
      }
      c.save();
      c.translate(p.x, p.y);
      c.rotate(angle);
      if (h.state === "ready") {
        const mark = bodies.find((b) => b.id === h.target);
        const d = mark ? W.distance(mark, h) * scale : 215;
        c.save();
        c.globalAlpha = clamp(h.age / 6);
        c.setLineDash([8, 10]);
        c.beginPath();
        c.moveTo(43, 0);
        c.lineTo(Math.max(50, d - 44), 0);
        paint(c, null, "#ffaf8eab", 2.5 * zoom);
        c.restore();
      }
      if (h.state === "rush") {
        if (opt.chargeLine && !opt.escaped) {
          c.save();
          c.setLineDash([10, 10]);
          c.beginPath();
          c.moveTo(40, 0);
          // A bearing cue, independent of the eventual contact point.
          c.lineTo((chosen ? W.distance(chosen, h) + 0.6 : 2.5) * scale, 0);
          paint(c, null, "#ffaf8ebd", 3 * zoom);
          c.restore();
        }
        const g = gradient(c, -170, 0, 0, 0, "#eb363000", "#f9684380");
        shape(c, "M8 -24 L-170 -9 L-117 0 L-180 14 L6 24", g);
      }
      c.scale(zoom, zoom);
      if (h.state === "leaving") c.globalAlpha = clamp(1 - h.left / 9);
      if (opt.escaped) c.globalAlpha *= 0.32;
      halo(c, 0, 0, 92, "#ff392a99");
      biter(c, 0, t, h.state === "rush");
      c.restore();
      if (labels && h.state === "ready")
        tag(v, p, "Biter", "#ff9889", "#441e23", true, 54, true, true);
    }
    for (const b of bodies.sort(
      (a, b) => Number(a.id === focus) - Number(b.id === focus),
    )) {
      const p = spot(b),
        size = (b.r / 0.2) * zoom;
      c.save();
      c.translate(p.x, p.y);
      c.scale(size, size);
      halo(
        c,
        0,
        2,
        b.id === focus ? 78 : 56,
        b.id === focus ? "#ffd38c60" : "#fce8c724",
      );
      oval(c, 0, 11, 31, 25, "#061b3255");
      const a = still ? 0.4 : b.stroke;
      swimmer(
        c,
        b.id,
        b.phi,
        t,
        a,
        b.effort,
        b.rest > 0,
        b.hurt > W.hz * 0.32,
        !still && (t + b.id * 0.44) % 3.49 < 0.128,
      );
      c.restore();
      // In the family replay, follow one newborn through a crowd. In the
      // two-swimmer experiment, keep both names visible when bodies meet.
      if (opt.pair) {
        const { hidden, bitten, child, parent } = opt.pair;
        const caught = b.id === bitten;
        if (child && b.id !== child && !caught) continue;
        const other = child
          ? bodies.find((o) => o.id === (b.id === child ? parent : child))
          : bodies.find((o) => o.id !== b.id);
        const unseen = hidden && b.id === 2;
        if (caught || unseen) {
          c.save();
          if (unseen && !caught) c.setLineDash([7, 7]);
          dot(c, p.x, p.y, 38 * zoom, caught ? "#ff705736" : "#5eddf01a");
          oval(
            c,
            p.x,
            p.y,
            38 * zoom,
            38 * zoom,
            null,
            caught ? "#ff9773" : "#9be4fe",
            3.2 * zoom,
          );
          c.restore();
        }
        if (child && b.id !== child) continue;
        tag(
          v,
          p,
          names(b.id),
          caught
            ? "#ffac95"
            : child
              ? palette(b.id)[1]
              : b.id === 1
                ? "#ffefca"
                : "#abe8ff",
          caught ? "#561a19" : "#103540",
          !other || b.y < other.y || (b.y === other.y && b.id === (child ?? 1)),
          34,
          true,
          v.k < 0.4,
        );
        continue;
      }
      const feedback = s.events.some(
        (e) =>
          e.body === b.id &&
          e.tick > 0 &&
          time - e.tick / W.hz < 1.9 &&
          ["bite", "eat", "gift", "sting", "hatch"].includes(e.type),
      );
      if ((labels || bodies.length > 1) && b.id === focus && !feedback) {
        const near = h && W.distance(b, h) < 1.15 * zoom;
        if (!near || h.state !== "ready")
          tag(v, p, names(focus), "#fff9e6", "#183932", true, (48 * b.r) / 0.2);
      }
    }
    if (opt.pair) return;
    if (opt.escaped && chosen) {
      const point = spot(chosen);
      tag(v, point, "Safe", "#defa97", "#20412c", point.y > 123, 53, false);
    }
    for (const e of s.events) feedback(v, e, time, focus, names);
    if (opt.pointer) {
      const { x, y } = spot(opt.pointer);
      const color = opt.pointer.color ?? "#fffaef";
      c.save();
      c.globalAlpha = 0.79;
      c.setLineDash([5, 6]);
      oval(c, x, y, 23 * zoom, 23 * zoom, null, color, 1.8 * zoom);
      dot(c, x, y, 2.1 * zoom, color);
      c.restore();
    }
    if (opt.vignette) {
      const g = round(
        c,
        fw * 0.5,
        fh * 0.5,
        fw * 0.66,
        "#03251f00",
        "#03251f00",
        "#03251f55",
      );
      c.fillStyle = g;
      c.fillRect(0, 0, fw, fh);
    }
  }
  return {
    record,
    render,
    pick,
    place,
    ...art,
  };
})();

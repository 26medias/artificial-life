// Observer-only layers. Screen motion interpolates past positions. The
// controller always senses the physical scene on its own fixed clock.
"use strict";
const VivariumArt = (() => {
  const W = LivingWorld,
    tau = 2 * Math.PI;
  const colors = [
    "#ffc273",
    "#8edffe",
    "#df9bff",
    "#96ec9b",
    "#ffd772",
    "#ff8995",
    "#7cf2ce",
    "#c2b0ff",
    "#f4af69",
    "#96bffd",
    "#f782b6",
    "#d2e887",
  ];
  const names = [
    "Type A",
    "Type B",
    "Type C",
    "Type D",
    "Gold visitor",
    "Violet visitor",
  ];
  function pigment(i, safe) {
    if (i < 0) return "#a0aba6";
    if (i >= 4) return i === 4 ? "#e4a12b" : "#b57de4";
    return (
      safe
        ? ["#d5f85c", "#9bfb83", "#8ee994", "#c5fb89"]
        : ["#ff6958", "#ff9052", "#ff857e", "#ff666b"]
    )[i];
  }
  const family = (n) => colors[(n - 1) % colors.length];
  const tint = (c, a) =>
    c +
    Math.max(0, Math.min(255, Math.round(a * 255)))
      .toString(16)
      .padStart(2, "0");
  const scenes = new WeakMap();
  const textures = new Map();
  const seeds = new Map();
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  function prepare(canvas) {
    const d = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const w = Math.round(rect.width * d),
      h = Math.round(rect.height * d);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const c = canvas.getContext("2d", { alpha: false });
    c.setTransform(d, 0, 0, d, 0, 0);
    return { c, w: w / d, h: h / d };
  }
  function dot(c, x, y, r, fill, edge = null, lw = 1) {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = lw;
      c.stroke();
    }
  }
  function glow(c, x, y, r, col, intensity = 0.3) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, tint(col, intensity));
    g.addColorStop(0.42, tint(col, intensity * 0.42));
    g.addColorStop(1, tint(col, 0));
    c.fillStyle = g;
    c.fillRect(x - r, y - r, r * 2, r * 2);
  }
  function random(seed) {
    let s = seed >>> 0 || 1;
    return () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  function background(seed) {
    if (seeds.has(seed)) return seeds.get(seed);
    const pad = document.createElement("canvas"),
      n = 1100;
    pad.width = pad.height = n;
    const c = pad.getContext("2d"),
      u = random(seed);
    const base = c.createLinearGradient(0, 0, n, n);
    base.addColorStop(0, "#143c40");
    base.addColorStop(0.48, "#0b343a");
    base.addColorStop(1, "#071f30");
    c.fillStyle = base;
    c.fillRect(0, 0, n, n);
    for (let i = 0; i < 26; i++)
      glow(
        c,
        u() * n,
        u() * n,
        140 + u() * 430,
        i % 2 ? "#078774" : "#035483",
        0.03 + u() * 0.13,
      );
    for (let i = 0; i < 120; i++) {
      const x = u() * n,
        y = u() * n,
        a = u() * tau,
        length = 15 + 120 * u();
      c.save();
      c.translate(x, y);
      c.rotate(a);
      c.beginPath();
      c.moveTo(0, 0);
      c.quadraticCurveTo(length * 0.5, u() * 28, length, 0);
      c.strokeStyle = tint("#8ae4c2", 0.01 + u() * 0.04);
      c.lineWidth = u() * 1.8 + 0.3;
      c.stroke();
      c.restore();
    }
    for (let i = 0; i < 3200; i++) {
      const r = u() ** 5;
      dot(c, u() * n, u() * n, 0.3 + 2 * r, tint("#8fdbcf", u() * 0.21));
    }
    const v = c.createRadialGradient(
      n * 0.48,
      n * 0.47,
      n * 0.24,
      n * 0.45,
      n * 0.45,
      n * 0.76,
    );
    v.addColorStop(0, "#03162700");
    v.addColorStop(1, "#010f1ec4");
    c.fillStyle = v;
    c.fillRect(0, 0, n, n);
    const pixels = c.getImageData(0, 0, n, n);
    for (let i = 0; i < pixels.data.length; i += 4) {
      const a = (u() - 0.5) * 6;
      for (let j = 0; j < 3; j++) pixels.data[i + j] += a;
    }
    c.putImageData(pixels, 0, 0);
    if (seeds.size >= 3) seeds.clear();
    seeds.set(seed, pad);
    return pad;
  }
  // A spectator sees the cost of contact. Changing the cost changes the
  // drawing immediately, even in just one branch. The optical image is
  // unchanged and an old memory continues to show the outcome at the time.
  function texture(i, safe) {
    const id = i + (safe ? 0 : 4);
    if (textures.has(id)) return textures.get(id);
    const pad = document.createElement("canvas");
    pad.width = pad.height = 144;
    const c = pad.getContext("2d"),
      color = pigment(i, safe);
    c.translate(72, 72);
    c.scale(32, 32);
    glow(c, 0, 0, 1.66, color, 0.21);
    if (safe) {
      dot(c, 0, 0.085, 0.55, "#479843");
      dot(c, 0, 0.04, 0.508, color);
      dot(c, -0.16, -0.12, 0.135, "#ffffd6");
      c.beginPath();
      c.ellipse(0.185, -0.61, 0.31, 0.14, -0.48, 0, tau);
      c.fillStyle = color;
      c.fill();
    } else {
      c.beginPath();
      const points = 6 + i;
      for (let k = 0; k < 2 * points; k++) {
        const d = k % 2 ? 0.38 : 0.78;
        c.lineTo(
          d * Math.cos((k * Math.PI) / points),
          d * Math.sin((k * Math.PI) / points),
        );
      }
      c.closePath();
      c.fillStyle = "#cf323e";
      c.strokeStyle = color;
      c.lineWidth = 0.086;
      c.fill();
      c.stroke();
      dot(c, 0, 0, 0.25, "#601a2b");
    }
    for (let k = 0; k < i; k++)
      dot(
        c,
        (k - (i - 1) * 0.5) * 0.2,
        0.16,
        0.07,
        safe ? "#326936" : "#fff2d4",
      );
    textures.set(id, pad);
    return pad;
  }
  function key(canvas, i, safe) {
    const frame = prepare(canvas);
    if (!frame) return;
    const { c, w, h } = frame;
    c.fillStyle = "#10383c";
    c.fillRect(0, 0, w, h);
    c.drawImage(texture(i, safe), -w * 0.6, -h * 0.6, 2.2 * w, 2.2 * h);
  }

  // One soft-bodied form. The visible nucleus and cilia are illustrative.
  function creature(
    c,
    b,
    r,
    angle,
    time,
    col,
    selected = false,
    portrait = false,
  ) {
    c.save();
    // A family portrait identifies the descendants in the illustrated example.
    // These animals have exactly the same circular body as the other lineages.
    if (portrait) {
      const [meal, pain] = b.feedback;
      glow(c, 0, 0, 3.2 * r, "#ffd56e", 0.56);
      if (meal || pain)
        dot(c, 0, 0, 1.7 * r, null, pain ? "#ff866f" : "#c7f8a2", 1.3);
      c.scale(r / 21, r / 21);
      PondArt.swimmer(
        c,
        1,
        angle,
        time,
        b.id + time * 4.8,
        0.4,
        Boolean(meal),
        Boolean(pain),
        (time + b.id * 0.47) % 3.53 < 0.085,
      );
      c.restore();
      return;
    }
    c.rotate(angle);
    c.scale(r, r);
    const phase = b.id * 1.4 + time * 2.8,
      sway = Math.sin(phase);
    c.lineCap = "round";
    c.lineJoin = "round";
    glow(c, 0, 0, 2.85, col, selected ? 0.48 : 0.24);
    // Flagella bend behind the current orientation.
    for (let i = -1; i <= 1; i++) {
      c.beginPath();
      c.moveTo(-0.67, 0.28 * i);
      c.bezierCurveTo(
        -1.34,
        0.35 * i - 0.16 * sway,
        -1.76,
        0.52 * i + 0.52 * sway,
        -2.38 + 0.3 * Math.abs(i),
        0.45 * i + 0.42 * Math.cos(phase),
      );
      c.strokeStyle = tint(col, i ? 0.57 : 0.92);
      c.lineWidth = i ? 0.075 : 0.112;
      c.stroke();
    }
    c.beginPath();
    for (let k = 0; k <= 40; k++) {
      const a = (tau * k) / 40,
        d =
          1 +
          0.05 * Math.sin(3 * a + phase) +
          0.034 * Math.cos(5 * a - phase * 0.85);
      const x = 1.13 * d * Math.cos(a),
        y = 0.85 * d * Math.sin(a) * (1 + 0.18 * Math.cos(a));
      if (!k) c.moveTo(x, y);
      else c.lineTo(x, y);
    }
    c.closePath();
    const tissue = c.createRadialGradient(-0.21, 0.06, 0.18, -0.12, 0.1, 1.22);
    tissue.addColorStop(0, "#1d5e64");
    tissue.addColorStop(0.64, "#215360");
    tissue.addColorStop(0.85, col);
    tissue.addColorStop(1, "#fbffee");
    c.fillStyle = tissue;
    c.fill();
    c.strokeStyle = "#072d36c4";
    c.lineWidth = 0.24;
    c.stroke();
    c.strokeStyle = "#e4ffe9";
    c.lineWidth = 0.096;
    c.stroke();
    for (let j = 0; j < 20; j++) {
      const a = (j * tau) / 20,
        extension = 0.13 + 0.07 * Math.sin(phase * 2 + a * 4);
      c.beginPath();
      c.moveTo(1.1 * Math.cos(a), 0.83 * Math.sin(a));
      c.lineTo(
        (1.15 + extension) * Math.cos(a + 0.08),
        (0.88 + extension) * Math.sin(a + 0.08),
      );
      c.strokeStyle = tint(col, 0.78);
      c.lineWidth = 0.039;
      c.stroke();
    }
    dot(c, -0.2, 0.03, 0.45, tint(col, 0.92), tint("#edffe6", 0.85), 0.055);
    dot(c, -0.23, 0.02, 0.25, "#244455b0");
    dot(c, -0.27, -0.07, 0.092, "#ffffffbd");
    dot(c, 0.53, -0.12, 0.22, "#052f3e", "#bcecd3", 0.037);
    dot(c, 0.58, -0.16, 0.081, "#fff8ba");
    for (let k = 0; k < 7; k++) {
      const a = 2.4 * k + b.id;
      dot(
        c,
        -0.07 + 0.68 * Math.cos(a),
        0.5 * Math.sin(a),
        0.06 + 0.025 * Math.sin(k + time),
        tint(col, 0.87),
      );
    }
    if (b.feedback?.[0] || b.feedback?.[1]) {
      dot(c, 0, 0, 1.44, null, b.feedback[1] ? "#ff866f" : "#c7f8a2", 0.125);
    }
    c.restore();
  }
  function visitor(c, v, r, t) {
    c.save();
    const color = v.appearance ? "#ce97ff" : "#ffcf57";
    glow(c, 0, 0, 3 * r, color, 0.46);
    c.strokeStyle = tint(color, 0.84);
    c.lineWidth = 1.5;
    c.setLineDash([3, 4]);
    dot(c, 0, 0, r * (1.45 + 0.065 * Math.sin(t * 4)), null, color, 1.5);
    c.setLineDash([]);
    c.rotate(Math.PI / 4);
    const w = r * 0.84;
    c.fillStyle = "#172d35";
    c.fillRect(-w, -w, w * 2, w * 2);
    c.strokeStyle = color;
    c.lineWidth = 2.2;
    c.strokeRect(-w, -w, w * 2, w * 2);
    c.rotate(-Math.PI / 4);
    dot(c, 0, 0, r * 0.55, color);
    c.strokeStyle = "#2a3032";
    c.lineWidth = 1.7;
    c.lineCap = "round";
    if (v.mode === "pass") dot(c, 0, 0, r * 0.21, null, "#243233", 1.3);
    else {
      c.beginPath();
      c.moveTo(-r * 0.28, 0);
      c.lineTo(r * 0.28, 0);
      if (v.mode === "meal") {
        c.moveTo(0, -r * 0.28);
        c.lineTo(0, r * 0.28);
      }
      c.stroke();
    }
    c.restore();
  }

  function interpolate(b, old, t) {
    if (!old || t >= 1) return b;
    return {
      ...b,
      x: W.wrap(old.x + W.delta(b.x - old.x) * t),
      y: W.wrap(old.y + W.delta(b.y - old.y) * t),
    };
  }
  function scene(canvas, s, prev, opts) {
    const frame = prepare(canvas);
    if (!frame || !s) return;
    const { c, w } = frame;
    const t = reduced || opts.paused ? s.tick * 0.18 : opts.time / 1000;
    const f = reduced ? 1 : opts.fraction;
    const past = new Map(prev?.bodies.map((b) => [b.id, b]));
    const bodies = s.bodies.map((b) => interpolate(b, past.get(b.id), f));
    const b = bodies.find((x) => x.id === opts.id);
    const zoom = opts.zoom && b ? 2.25 : 1;
    const scale = (w / W.side) * zoom,
      center = zoom > 1 ? b : { x: W.side / 2, y: W.side / 2 };
    const size = scale * W.side;
    const x = (p) => w / 2 + W.delta(p.x - center.x) * scale;
    const y = (p) => w / 2 + W.delta(p.y - center.y) * scale;
    const camera = scenes.get(canvas) ?? { headings: new Map() };
    camera.center = center;
    camera.scale = scale;
    camera.w = w;
    scenes.set(canvas, camera);
    const pad = background(s.seed);
    for (let i = -1; i < 2; i++)
      for (let j = -1; j < 2; j++) {
        const px = w / 2 - center.x * scale + size * i,
          py = w / 2 - center.y * scale + size * j;
        if (px < w && py < w && px + size > 0 && py + size > 0)
          c.drawImage(pad, px, py, size + 0.4, size + 0.4);
      }
    // Draw nearby periodic copies, too, when a silhouette crosses the boundary.
    function place(obj, margin, draw) {
      const px = x(obj),
        py = y(obj);
      const cols =
        px < margin
          ? [px, px + size]
          : px > w - margin
            ? [px, px - size]
            : [px];
      const rows =
        py < margin
          ? [py, py + size]
          : py > w - margin
            ? [py, py - size]
            : [py];
      for (const left of cols)
        for (const top of rows) {
          if (
            left < -margin ||
            left > w + margin ||
            top < -margin ||
            top > w + margin
          )
            continue;
          c.save();
          c.translate(left, top);
          draw();
          c.restore();
        }
    }
    c.globalAlpha = opts.layer === "habitat" ? 1 : 0.34;
    const prior = new Map(prev?.field.map((p) => [p.i, p]));
    const disc = 0.115 * scale;
    for (const a of s.field) {
      const p = interpolate(a, prior.get(a.i), f);
      place(p, 2.2 * disc, () => {
        c.rotate(0.24 * Math.sin(a.i + t * 0.44));
        const d = 4.3 * disc;
        c.drawImage(texture(p.kind, s.safe[p.kind]), -d / 2, -d / 2, d, d);
      });
    }
    c.globalAlpha = 1;
    const radius = 0.085 * scale;
    if (opts.layer === "attention" && b) {
      // Attention belongs to the most recent decision, made before motion.
      const latest = s.bodies.find((q) => q.id === b.id);
      const origin = { x: W.wrap(latest.x - b.vx), y: W.wrap(latest.y - b.vy) };
      const peak = Math.max(...b.attention, 0.001);
      place(origin, scale * 2.2, () => {
        for (let i = 0; i < 64; i++) {
          const amt = b.attention[i] / peak;
          const r = scale * b.depths[i];
          if (!r || !amt) continue;
          const angle = (tau * i) / 64,
            half = (tau * 0.48) / 64;
          c.fillStyle = tint("#a8ffe7", 0.045 + 0.48 * amt);
          c.beginPath();
          c.moveTo(0, 0);
          c.arc(0, 0, r, angle - half, angle + half);
          c.closePath();
          c.fill();
          dot(
            c,
            r * Math.cos(angle),
            r * Math.sin(angle),
            0.9 + 1.6 * amt,
            tint("#d6ffe7", 0.28 + 0.72 * amt),
          );
        }
      });
    }
    const headings = new Map();
    for (const agent of bodies) {
      const a = camera.headings.get(agent.id) ?? agent.id * 2.4;
      const wanted = agent.vx || agent.vy ? Math.atan2(agent.vy, agent.vx) : a;
      const angle =
        reduced || opts.paused
          ? wanted
          : a + Math.atan2(Math.sin(wanted - a), Math.cos(wanted - a)) * 0.26;
      headings.set(agent.id, angle);
      const selected = agent.id === opts.id;
      const col = opts.layer === "lineage" ? family(agent.family) : "#b2ffdf";
      place(agent, radius * 3.6, () => {
        if (opts.layer === "lineage")
          dot(c, 0, 0, radius * 1.72, tint(col, 0.28), col, 1.8);
        const portrait =
          opts.highlight === agent.family && opts.layer !== "lineage";
        creature(
          c,
          agent,
          portrait && w < 300 ? Math.max(radius, 4.2) : radius,
          angle,
          t,
          col,
          selected,
          portrait,
        );
      });
    }
    camera.headings = headings;
    if (b) {
      const px = x(b),
        py = y(b),
        r = radius * 2.06;
      dot(c, px, py, r, null, "#faffedca", 1.15);
      for (let i = 0; i < 4; i++) {
        c.beginPath();
        c.arc(px, py, r, (i * Math.PI) / 2 - 0.17, (i * Math.PI) / 2 + 0.17);
        c.strokeStyle = "#fffdea";
        c.lineWidth = 2.6;
        c.stroke();
      }
      if (w > 300) {
        c.font = "bold 11px monospace";
        c.textAlign = "center";
        const label = opts.highlight && b.id === 1 ? "Mica" : "#" + b.id,
          lw = c.measureText(label).width + 12;
        const cx = Math.max(lw / 2 + 4, Math.min(w - lw / 2 - 4, px)),
          cy = py - r < 23 ? py + r + 14 : py - r - 13;
        c.fillStyle = "#e5f4de";
        c.beginPath();
        c.roundRect(cx - lw / 2, cy - 9, lw, 18, 5);
        c.fill();
        c.fillStyle = "#143638";
        c.fillText(label, cx, cy + 4);
      }
    }
    if (s.visitor.active) {
      const v = interpolate(
        s.visitor,
        prev?.visitor.active ? prev.visitor : null,
        f,
      );
      if (v.to) {
        c.save();
        c.strokeStyle = "#fff1c899";
        c.setLineDash([4, 5]);
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(x(v), y(v));
        c.lineTo(
          x(v) + W.delta(v.to.x - v.x) * scale,
          y(v) + W.delta(v.to.y - v.y) * scale,
        );
        c.stroke();
        c.restore();
        dot(c, x(v.to), y(v.to), 6, null, "#fff1c8", 1);
      }
      place(v, disc * 2, () => visitor(c, v, disc, t));
    }
  }
  function worldPoint(canvas, ev) {
    const rect = canvas.getBoundingClientRect(),
      a = scenes.get(canvas);
    if (!a) return null;
    const dx = (((ev.clientX - rect.left) / rect.width - 0.5) * a.w) / a.scale;
    const dy = (((ev.clientY - rect.top) / rect.height - 0.5) * a.w) / a.scale;
    return { x: W.wrap(a.center.x + dx), y: W.wrap(a.center.y + dy) };
  }

  function detail(canvas, b, portrait = false) {
    const frame = prepare(canvas);
    if (!frame || !b) return;
    const { c, w, h } = frame;
    c.fillStyle = "#0a3033";
    c.fillRect(0, 0, w, h);
    c.save();
    c.translate(w / 2, h / 2);
    const peak = Math.max(0.001, ...b.attention);
    for (let j = 0; j < 64; j++) {
      const a = (j * tau) / 64,
        amt = b.attention[j] / peak;
      c.beginPath();
      c.moveTo(0.45 * w * Math.cos(a), 0.45 * w * Math.sin(a));
      c.lineTo(
        (0.425 - 0.1 * amt) * w * Math.cos(a),
        (0.425 - 0.1 * amt) * w * Math.sin(a),
      );
      c.strokeStyle = tint("#d3ffdf", 0.34 + 0.66 * amt);
      c.lineWidth = 1.5;
      c.stroke();
    }
    c.translate(0.045 * w, 0);
    creature(
      c,
      b,
      w * (portrait ? 0.186 : 0.232),
      -0.55,
      0.12 * b.age,
      "#b2ffdf",
      false,
      portrait,
    );
    c.restore();
  }
  function history(canvas, s) {
    const frame = prepare(canvas);
    if (!frame) return;
    const { c, w, h } = frame;
    c.fillStyle = "#e3eae1";
    c.fillRect(0, 0, w, h);
    const rows = s.history.slice(-100);
    if (rows.at(-1)?.tick !== s.now.tick) rows.push(s.now);
    else rows[rows.length - 1] = s.now;
    const start = rows[0].tick;
    const x = (t) => (w * (t - start)) / Math.max(1, s.tick - start);
    const position = (i) =>
      i < 0
        ? 0
        : i >= rows.length - 1
          ? w
          : x((rows[i].tick + rows[i + 1].tick) / 2);
    for (let i = 0; i < rows.length; i++) {
      const d = rows[i];
      let y = h;
      const left = Math.floor(position(i - 1)),
        right = Math.ceil(position(i));
      for (const [id, count] of Object.entries(d.families)) {
        const total = (h * count) / W.slots;
        c.fillStyle = family(Number(id));
        c.fillRect(left, y - total, right - left, total + 0.5);
        y -= total;
      }
    }
    c.beginPath();
    for (let i = 0; i < rows.length; i++) {
      const y = Math.max(1, h - (h * rows[i].living) / W.slots);
      c.lineTo(position(i - 1), y);
      c.lineTo(position(i), y);
    }
    c.lineWidth = 1.8;
    c.strokeStyle = "#104539";
    c.stroke();
  }
  return { scene, worldPoint, detail, history, key, pigment, names, family };
})();

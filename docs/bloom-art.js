// The drawing is an observer. Position, resource levels and the opening are
// from the host. Between samples we animate a reach and a camera following it.
"use strict";
const BloomArt = (() => {
  const tau = 2 * Math.PI,
    unit = 92 / 1.2;
  const sin = Math.sin,
    cos = Math.cos;
  const bound = (x) => Math.max(0, Math.min(1, x));
  const smooth = (x) => {
    const t = bound(x);
    return t * t * (3 - 2 * t);
  };
  const delta = (a, b) => ((a - b + 12) % 8) - 4;
  function circle(c, x, y, r, color, stroke, line = 1) {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    if (color) {
      c.fillStyle = color;
      c.fill();
    }
    if (stroke) {
      c.lineWidth = line;
      c.strokeStyle = stroke;
      c.stroke();
    }
  }
  function fan(c, x, y, a, color, size) {
    c.save();
    c.translate(x, y);
    c.rotate(a);
    c.scale(size, size);
    c.fillStyle = color;
    for (let k = -3; k <= 3; k++) {
      c.save();
      c.rotate(0.39 * k);
      c.scale(1, 0.92 - 0.06 * Math.abs(k));
      c.beginPath();
      c.moveTo(0, 0);
      c.bezierCurveTo(5, -13, -10, -20, 5, -33);
      c.bezierCurveTo(5, -25, 10, -10, 0, 0);
      c.fill();
      c.restore();
    }
    c.restore();
  }
  function seabed(world) {
    // Give each repeating square of material a related hue. No mark indicates
    // which meals hurt. Each shore has its own material-to-effect mapping.
    const bed = document.createElement("canvas");
    bed.width = bed.height = 1280;
    const c = bed.getContext("2d");
    c.scale(1.6, 1.6);
    c.fillStyle = "#0d3345";
    c.fillRect(0, 0, 800, 800);
    let seed = world.index + 19;
    const rnd = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const textures = [];
    for (let i = 0; i < 64; i++) {
      const x = 100 * (i >> 3),
        y = 100 * (i % 8);
      const key = world.texture.slice(i * 6, i * 6 + 6).join("/");
      if (!textures.includes(key)) textures.push(key);
      const kind = textures.indexOf(key) % 6;
      const [a, b] = [
        ["#175e70", "#59e3e9"],
        ["#154654", "#61eabb"],
        ["#154f62", "#9ef7d2"],
        ["#204063", "#baa6fa"],
        ["#194c66", "#6aa7dd"],
        ["#1b575e", "#91ebd2"],
      ][kind];
      c.beginPath();
      c.roundRect(x + 0.2, y + 0.2, 99.6, 99.6, 6);
      c.fillStyle = a;
      c.fill();
      c.save();
      c.clip();
      for (let k = 0; k < 16; k++) {
        c.save();
        c.translate(x + 100 * rnd(), y + 100 * rnd());
        c.rotate(rnd() * tau);
        c.beginPath();
        c.ellipse(0, 0, 5 + 26 * rnd(), 4 + 12 * rnd(), 0, 0, tau);
        c.fillStyle = rnd() > 0.6 ? b + "0c" : "#0023381c";
        c.fill();
        c.lineWidth = 0.9;
        c.strokeStyle = b + "13";
        c.stroke();
        c.restore();
      }
      for (let j = 0; j < 3; j++)
        fan(
          c,
          x + 100 * rnd(),
          y + 100 * rnd(),
          rnd() * tau,
          b + "39",
          0.8 + rnd(),
        );
      for (let j = 0; j < 30; j++) {
        const u = x + rnd() * 100,
          v = y + rnd() * 100;
        circle(c, u, v, 0.6 + 2 * rnd(), b + "49");
        if (j % 9 === 0) circle(c, u, v, 3 + 4 * rnd(), null, b + "2a");
      }
      c.restore();
    }
    return bed;
  }
  function paintBed(c, bed, px, py, wx, wy) {
    const size = 8 * unit;
    const left = -px * unit,
      top = -py * unit;
    for (
      let i = Math.floor((-wx / 2 - left) / size);
      left + i * size < wx / 2;
      i++
    )
      for (
        let j = Math.floor((-wy / 2 - top) / size);
        top + j * size < wy / 2;
        j++
      )
        c.drawImage(
          bed,
          left + size * i,
          top + size * j,
          size + 0.3,
          size + 0.3,
        );
    const g = c.createRadialGradient(0, 0, 0, 0, 0, 0.55 * Math.hypot(wx, wy));
    g.addColorStop(0, "#052f41bd");
    g.addColorStop(0.55, "#0528396b");
    g.addColorStop(1, "#0728378a");
    c.fillStyle = g;
    c.fillRect(-wx / 2, -wy / 2, wx, wy);
  }
  function wake(c, rows, t, px, py, move) {
    c.save();
    c.setLineDash([2, 7]);
    c.lineCap = "round";
    c.lineWidth = 4;
    for (let k = Math.max(0, t - 7); k <= t; k++) {
      const row = rows[k];
      if (!row.walk || !row.action) continue;
      const [x, y] = row.before.position;
      const [u, v] = row.contact;
      const x1 = delta(x, px) * unit,
        y1 = delta(y, py) * unit;
      const d = k === t ? move : 1;
      const x2 = x1 + delta(u, x) * unit * d,
        y2 = y1 + delta(v, y) * unit * d;
      c.strokeStyle = "#9efbce";
      c.globalAlpha = 0.12 + 0.56 * (1 - (t - k) / 8);
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
      c.save();
      c.setLineDash([]);
      circle(c, x1, y1, 14, "#142f44", "#a6eddb", 2);
      circle(c, x1, y1, 6, "#a6eddb");
      c.restore();
    }
    c.restore();
  }
  function rooted(c, a) {
    for (let j = 0; j < 4; j++) {
      c.save();
      c.rotate(a + ((j + 0.5) * tau) / 4);
      for (let n = -2; n <= 2; n++) {
        c.save();
        c.rotate(0.095 * n);
        c.beginPath();
        c.moveTo(10, 0);
        c.bezierCurveTo(44, 8 * n, 49, -5 * n, 68 - 7 * Math.abs(n), 6 * n);
        c.strokeStyle = "#142e46";
        c.lineWidth = 7;
        c.stroke();
        c.strokeStyle = "#89cfac";
        c.lineWidth = 3.2;
        c.stroke();
        circle(c, 68 - 7 * Math.abs(n), 6 * n, 4, "#424865", "#a8dbb7", 1.6);
        c.restore();
      }
      c.restore();
    }
  }
  function draw(canvas, bed, world, rows, index, phase, time) {
    const c = canvas.getContext("2d"),
      ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    if (
      canvas.width !== Math.round(w * ratio) ||
      canvas.height !== Math.round(h * ratio)
    ) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    c.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    c.save();
    const t = Math.min(index, rows.length - 1),
      r = rows[t];
    const p = index === t ? phase : 1;
    const dead = !r.alive && p > 0.73;
    const take = smooth((p - 0.16) / 0.3);
    const move = smooth((p - 0.36) / 0.46);
    const [x, y] = r.before.position;
    const [u, v] = r.next.position;
    const dx = delta(u, x),
      dy = delta(v, y);
    const arm = (i) => {
      const [x, y] = world.offsets[i];
      return { angle: Math.atan2(y, x), radius: Math.hypot(x, y) * unit };
    };
    const radius = arm(0).radius;
    const arms = world.slots?.map((slot, i) => ({
      ...arm(i),
      label: String.fromCharCode(65 + slot),
      size: Math.min(1.05, radius / 103),
      color: slot % 2 ? "#e6a862" : "#48b8a9",
    }));
    const span = arms ? radius * 2 + 154 : 362;
    const scale = Math.min(w / span, h / (span + 12));
    // Keep the frame still for a short stride when there is room. On narrow
    // screens the camera catches up sooner. The field wraps at both edges.
    const origin = world.position;
    const offset = (x, axis, space) =>
      space * Math.tanh((delta(x, origin[axis]) * unit) / space);
    const displace = (x, y, axis, span) => {
      const space = Math.max(8, span / scale / 2 - radius - 65);
      return (
        (1 - move) * offset(x, axis, space) + move * offset(y, axis, space)
      );
    };
    const sx = displace(x, u, 0, w),
      sy = displace(y, v, 1, h);
    const wx = x + dx * move - sx / unit,
      wy = y + dy * move - sy / unit;
    const a = Math.atan2(world.offsets[0][1], world.offsets[0][0]);
    c.translate(w / 2, h / 2);
    c.scale(scale, scale);
    paintBed(c, bed, wx, wy, w / scale, h / scale);
    for (let j = 0; j < 48; j++) {
      const x =
        (w / scale) * (((j * 67) % 103) / 103 - 0.5) + 6 * sin(0.37 * time + j);
      const y =
        (h / scale) * (0.5 - ((((j * 29) % 97) / 97 + 0.015 * time) % 1));
      circle(c, x, y, 0.5 + (1.95 * (j % 5)) / 5, "#b4f5e74a");
    }
    if (r.walk) wake(c, rows, t, wx, wy, move);
    c.save();
    c.translate(sx, sy);
    if (!r.walk) {
      c.save();
      if (arms) c.scale(Math.min(1, radius / 130), Math.min(1, radius / 130));
      rooted(c, a);
      c.restore();
    }
    if (r.action && p > 0.15 && p < 0.96) {
      const burst = bound((p - 0.15) / 0.81),
        color = r.damage ? "#ff847f" : "#ffdc79";
      const { angle, radius } = arm(r.action - 1);
      const ox = radius * cos(angle) * (r.walk ? 1 - move : 1),
        oy = radius * sin(angle) * (r.walk ? 1 - move : 1);
      c.save();
      c.globalAlpha = 1 - burst;
      circle(c, ox, oy, 31 + 64 * burst, null, color, 3 * (1 - burst));
      for (let k = 0; k < 14; k++) {
        const rad = 30 + burst * (22 + (k % 5) * 7);
        circle(
          c,
          ox + rad * cos((k * tau) / 14),
          oy + rad * sin((k * tau) / 14),
          1.2 + 1.7 * (k % 3),
          color,
        );
      }
      c.restore();
    }
    // Transfer the meal, then reveal the replenished ground at the
    // new contact points. Stock is never passed into the neural controller.
    const settle = smooth((p - 0.74) / 0.26);
    const old = BloomWorld.tips(world, r.before.position);
    const food = BloomWorld.tips(world, r.next.position).map((point, i) => {
      const emptied =
        r.action &&
        BloomWorld.address(old[i]) === BloomWorld.address(r.contact);
      const initial = emptied ? r.food[i] * (1 - take) : r.food[i];
      const left = initial * (1 - (r.walk && r.action ? move : 0));
      return (
        left * (1 - settle) + r.next.stock[BloomWorld.address(point)] * settle
      );
    });
    FeederArt.body(c, {
      angle: a,
      arms,
      compact: !!arms,
      core: arms ? Math.min(1, radius / 82) : 1,
      opening: r.action,
      energy: r.before.stores[0] + take * (r.after[0] - r.before.stores[0]),
      food,
      time: dead ? 0 : time,
      dead,
    });
    if (r.action && take > 0 && take < 1) {
      for (let k = 0; k < r.received; k++) {
        const b = arm(r.action - 1).angle;
        const phi = b + (k - 2) * (arms ? 0.125 : 0.29) * (1 - take);
        const rad = (1 - take) * (radius + 48) + take * 15;
        circle(
          c,
          rad * cos(phi),
          rad * sin(phi),
          7.5 * Math.sqrt(Math.min(r.received - k, 1)),
          r.damage ? "#ff9282" : "#ffdc79",
          "#fff4c4",
          1,
        );
      }
    }
    if (dead) {
      c.font = "bold 28px 'DM Sans',sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.beginPath();
      c.roundRect(-132, -29, 264, 58, 29);
      c.fillStyle = "#0b2632f2";
      c.fill();
      c.fillStyle = "#ffecd1";
      c.fillText(r.after[0] ? "Too injured" : "Out of energy", 0, 0);
    }
    c.restore();
    c.restore();
    const fade = c.createLinearGradient(0, 0, 0, h);
    fade.addColorStop(0, "#0b3240");
    fade.addColorStop(0.085, "#0b324000");
    fade.addColorStop(0.9, "#0b324000");
    fade.addColorStop(1, "#0b3240");
    c.fillStyle = fade;
    c.fillRect(0, 0, w, h);
  }
  return { seabed, draw };
})();

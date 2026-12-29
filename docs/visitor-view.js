// The two early experiments use the same 32-step arena. This view draws one
// fixed scale for both visits. It holds the first touch so a missed escape
// can't turn into an apparent escape a second later.
"use strict";
const VisitorView = (() => {
  const { dot, halo, tag, trail, point, swimmer, bite, berry, clamp } =
    Encounter;
  function visitor(c, x, y, phi, r, coral, t, biting) {
    const outline = coral ? "#872843" : "#244484",
      main = coral ? "#fa6557" : "#5194fa",
      light = coral ? "#ffb18d" : "#96d7ff";
    c.save();
    c.translate(x, y);
    c.scale(r / 25, r / 25);
    dot(c, 0, 6, 26, "#032d374f");
    c.rotate(phi);
    c.save();
    c.translate(-12, 0);
    c.rotate(0.26 * Math.sin(t * 7));
    c.beginPath();
    c.moveTo(0, -6);
    c.quadraticCurveTo(-18, -21, -33, -17);
    c.quadraticCurveTo(-30, -7, -23, 0);
    c.quadraticCurveTo(-34, 10, -31, 18);
    c.quadraticCurveTo(-20, 20, 0, 5);
    c.closePath();
    c.fillStyle = main;
    c.fill();
    c.strokeStyle = light;
    c.lineWidth = 1.7;
    c.stroke();
    c.restore();
    for (const sign of [-1, 1]) {
      c.save();
      c.scale(1, sign);
      c.rotate(0.14 * Math.sin(8 * t));
      c.beginPath();
      c.moveTo(-14, 7);
      c.quadraticCurveTo(-30, 12, -29, 30);
      c.quadraticCurveTo(-7, 37, 7, 14);
      c.fillStyle = light;
      c.fill();
      c.strokeStyle = outline;
      c.lineWidth = 1.8;
      c.stroke();
      c.restore();
    }
    const body = c.createRadialGradient(8, -6, 1, 4, 0, 30);
    body.addColorStop(0, light);
    body.addColorStop(0.58, main);
    body.addColorStop(1, outline);
    dot(c, 0, 0, 25, body, light, 1.7);
    for (const k of [-1, 1]) {
      dot(c, 10, k * 12, 8.4, "#fff9ef", outline);
      dot(c, 12, k * 12, 5.9, "#262337");
      dot(c, 14, k * 12 - 2, 2.2, "#fff");
    }
    // Color is the policy's only identity cue. The observer also gets a
    // marking and text so the two visitors are readable without color.
    if (coral) {
      dot(c, -9, 0, 6, light);
      dot(c, -11, 12, 3.1, light);
      dot(c, -11, -12, 3.1, light);
    } else {
      for (const j of [0, 8])
        trail(
          c,
          [
            [-6 - j, -9],
            [-2 - j, 0],
            [-6 - j, 9],
          ],
          light,
          3.7,
          [],
        );
    }
    if (biting) {
      dot(c, 23, 0, 10, "#651934", light);
      for (const k of [-1, 1]) {
        c.beginPath();
        c.moveTo(18, k * 7);
        c.lineTo(26, k * 7);
        c.lineTo(23, k * 1);
        c.closePath();
        c.fillStyle = "#fff";
        c.fill();
      }
    } else {
      trail(
        c,
        [
          [19, -3],
          [21, 0],
          [19, 3],
        ],
        outline,
        2.1,
        [],
      );
    }
    c.restore();
  }
  function holdAt(frames) {
    const contact = frames.findIndex((f) => f.contact);
    return contact < 0 ? frames.length - 1 : contact;
  }
  function draw(
    { c, w, h, t },
    frames,
    progress,
    chapter,
    recall,
    ending = "",
  ) {
    const scale = Math.min((h - 136) / 0.68, (w - 116) / 1.4);
    const center = w / 2 - 0.13 * scale;
    // Rotate the arena as a whole to keep the chase in frame on small screens.
    const cos = Math.cos(0.78),
      sin = Math.sin(0.78);
    const xy = ([x, y]) => [
      center + scale * (cos * x + sin * y),
      h - 58 + scale * (-sin * x + cos * y),
    ];
    const tick = clamp(progress) * holdAt(frames);
    const i = Math.floor(tick),
      f = frames[i],
      next = frames[Math.min(i + 1, frames.length - 1)];
    const interpolate = (k) => xy(point(f[k], next[k], tick - i));
    const heading = (k) => {
      const [x, y] = xy(next[k]),
        [x0, y0] = xy(frames[Math.max(i - 2, 0)][k]);
      return Math.atan2(y - y0, x - x0);
    };
    const [x, y] = interpolate("pos"),
      [u, v] = interpolate("other"),
      [bx, by] = xy(f.target);
    const coral = f.hue > 0,
      tint = coral ? "#ffa393" : "#a1d6ff",
      name = coral ? "Coral" : "Blue";
    const body = 0.055 * scale,
      visitorRadius = 0.06 * scale;
    halo(c, bx, by, scale * 0.24, "180,255,124", 0.43);
    for (const k of ["pos", "other"]) {
      const arr = frames.slice(0, i + 1).map((s) => xy(s[k]));
      trail(
        c,
        [...arr, interpolate(k)],
        k === "pos" ? "#e1ff93" : tint,
        2.5,
        [2.5, 6.9],
      );
    }
    berry(c, bx, by, scale * 0.068, 2, t);
    if (f.hit) halo(c, x, y, 82, "255,94,59", 0.85);
    visitor(c, u, v, heading("other"), visitorRadius, coral, t, f.injury);
    swimmer(c, 6, x, y, heading("pos"), body, t, {
      hurt: f.injury,
      eating: f.food > 0.65 && !f.injury,
      effort: f.food > 0.84 ? 0.12 : 0.67,
    });
    if (f.injury) bite(c, x, y, t, body + 9);
    if (f.contact) {
      tag(
        c,
        (x + u) / 2,
        Math.min(y, v) - body - 42,
        f.hit ? "Bitten!" : "A harmless touch",
        f.hit ? "#ffdbb3" : "#e2ffd6",
        f.hit ? "#7f2518" : "#195239",
        19,
      );
    } else if (tick < 6) {
      tag(c, x - body - 61, y, "Clover", "#e5ffa6", "#204633", 17, false);
      tag(
        c,
        u,
        v - visitorRadius - 28,
        name,
        coral ? "#ffded4" : "#d1eeff",
        "#302941",
        17,
      );
      if (tick < 3) tag(c, bx, by - body - 32, "Food");
    } else if (tick < 11) {
      tag(
        c,
        u + 14,
        v - visitorRadius - 24,
        name,
        coral ? "#ffded4" : "#d1eeff",
        "#302941",
        16,
      );
    } else if (ending) {
      tag(c, x, y + body + 30, ending, "#e5ffa6", "#204633", 18, false);
    }
    c.font = "700 17px 'DM Sans', sans-serif";
    tag(
      c,
      c.measureText(chapter).width / 2 + 28,
      31,
      chapter,
      "#fbf8e8",
      "#132e24",
      17,
      false,
    );
    tag(
      c,
      w - c.measureText(recall).width / 2 - 28,
      31,
      recall,
      "#102d2dfa",
      "#fffded",
      17,
      false,
    );
  }
  return { draw, holdAt, visitor };
})();

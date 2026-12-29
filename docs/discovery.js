"use strict";
// Small, decorative illustrations of questions. Only the scenes with playback
// or an active brain show measured paths.
(() => {
  const A = PondArt;
  function composed(canvas) {
    const c = canvas.getContext("2d");
    canvas.width = 960;
    canvas.height = 398;
    c.scale(2, 2);
    c.lineJoin = "round";
    c.lineCap = "round";
    function visitor(x, y, id, theta, size, hurt = false) {
      c.save();
      c.translate(x, y);
      c.scale(size, size);
      A.swimmer(c, id, theta, 0.5, 1.17 * id, 0.8, false, hurt);
      c.restore();
    }
    function line(x, y, u, v, col) {
      c.beginPath();
      c.setLineDash([4, 10]);
      c.lineWidth = 3;
      c.strokeStyle = col;
      c.moveTo(x, y);
      c.lineTo(u, v);
      c.stroke();
      c.setLineDash([]);
    }
    const { dot, trail, halo } = Encounter;
    if (canvas.dataset.still === "brain") {
      // A decorative receptor fan and the two possible directions of travel.
      const cx = 164,
        cy = 97;
      for (let k = 0; k < 40; k++) {
        const a = (k * Math.PI) / 20,
          color = Math.abs(Math.sin(a)) < 0.22 && Math.cos(a) > 0;
        const p = (r) => [cx + Math.cos(a) * r, cy + Math.sin(a) * r];
        trail(
          c,
          [p(66), p(color ? 91 : 75)],
          color ? "#ff9671" : "#c1ffdaab",
          color ? 6 : 3,
          [],
        );
        if (color) trail(c, [p(97), p(178)], "#ffbc8e9c", 2.1, []);
      }
      halo(c, cx, cy, 85, "184,250,217");
      visitor(cx, cy, 1, 0.19, 1.49);
      c.save();
      c.translate(366, 95);
      c.scale(1.35, 1.35);
      A.biter(c, Math.PI, 1, 0.6);
      c.restore();
    } else if (canvas.dataset.still === "lineage") {
      for (const h of [56, 143]) {
        c.beginPath();
        c.moveTo(154, 105);
        c.bezierCurveTo(230, 105, 198, h, 292, h);
        c.strokeStyle = "#c0edafd9";
        c.lineWidth = 3;
        c.stroke();
      }
      for (const [x, y, deg, size] of [
        [112, 139, 90, 0.95],
        [338, 56, 180, 0.64],
        [338, 152, 90, 0.56],
      ]) {
        const a = (deg * Math.PI) / 360;
        halo(c, x, y, size * 102, "142,241,206");
        c.save();
        c.translate(x, y);
        c.scale(size, size);
        FeederArt.body(c, {
          energy: 10,
          opening: deg === 180 ? 1 : 0,
          labels: false,
          arms: [-1, 1].map((i) => ({
            angle: -Math.PI / 2 + i * a,
            radius: 91,
            size: 1.04,
            color: deg === 180 ? "#ebae52" : "#67d9be",
          })),
          base: deg === 180 ? "#e5a74d" : "#45b8a1",
        });
        c.restore();
      }
    } else if (canvas.dataset.still === "bloom") {
      for (const x of [123, 357]) {
        halo(c, x, 100, 109, "130,232,213");
        c.save();
        c.translate(x, 100);
        c.scale(0.72, 0.72);
        if (x === 123) {
          for (let i = 0; i < 4; i++) {
            c.rotate(Math.PI / 2);
            line(0, 0, 0, 49, "#d0e5ad");
            dot(c, 0, 49, 6, "#d0e5ad");
          }
        }
        FeederArt.body(c, {
          angle: -Math.PI * 0.77,
          energy: x === 123 ? 2 : 10,
          opening: x === 123 ? 4 : 2,
          food: x === 123 ? [5, 5, 5, 1.25] : [5, 4, 5, 2],
        });
        c.restore();
      }
      line(227, 98, 250, 98, "#d5ead4");
      trail(
        c,
        [
          [239, 88],
          [250, 98],
          [239, 108],
        ],
        "#d5ead4",
        3,
        [],
      );
    } else if (canvas.dataset.still === "eye") {
      for (const [cx, cy, r] of [
        [269, 44, 28],
        [391, 137, 56],
      ]) {
        for (const dy of [-r, r]) line(86, 103, cx, cy + dy, "#fff4c4b3");
        MotionView.float(c, cx, cy, r, 0.5);
      }
      MotionView.observer(c, 89, 98, 54, 0.35);
    } else if (canvas.dataset.still === "switch") {
      for (const sign of [-1, 1]) {
        const x = 239 + sign * 158;
        line(x, 99, 239, 99, "#ffd9a9ab");
        VisitorView.visitor(
          c,
          x,
          99,
          sign < 0 ? 0 : Math.PI,
          42,
          sign < 0,
          0.05,
          sign > 0,
        );
      }
      visitor(225, 99, 1, -Math.PI + 0.16, 1.36);
    } else if (canvas.dataset.still === "warning") {
      line(128, 97, 352, 118, "#fffcdcc2");
      visitor(103, 87, 1, 0.29, 1.48);
      halo(c, 214, 126, 58, "251,248,175");
      visitor(214, 126, 1, -0.27, 0.93);
      for (const [x, y, coral] of [
        [323, 56, true],
        [386, 147, false],
      ]) {
        if (coral) dot(c, x, y, 47, "#ff795849", "#ffb58dca", 2.5);
        VisitorView.visitor(
          c,
          x,
          y,
          coral ? 2.76 : 3.32,
          29,
          coral,
          0.15,
          coral,
        );
      }
    } else if (canvas.dataset.still === "kin") {
      const family = [
        [77, 100, 1.1],
        [214, 50, 0.84],
        [214, 150, 0.84],
        [368, 41, 0.66],
        [368, 103, 0.66],
        [368, 165, 0.66],
      ];
      for (const [p, q] of [
        [0, 1],
        [0, 2],
        [1, 3],
        [1, 4],
        [2, 5],
      ]) {
        const [x, y] = family[p],
          [u, v] = family[q];
        c.beginPath();
        c.moveTo(x, y);
        c.bezierCurveTo((x + u) / 2, y, (x + u) / 2, v, u, v);
        c.strokeStyle = "#d0efbce0";
        c.lineWidth = 4;
        c.stroke();
      }
      for (const [x, y, size] of family) {
        halo(c, x, y, size * 70, "242,244,179");
        dot(c, x, y, 47 * size, "#10443d", "#edffcb", 2);
        visitor(x + size * 8, y, 1, (y - 85) / 290, size);
      }
    } else if (canvas.dataset.still === "observe") {
      line(89, 138, 307, 110, "#f8ffebb8");
      visitor(89, 136, 2, -0.18, 1.29);
      visitor(281, 101, 1, 0.28, 1.23, true);
      Encounter.berry(c, 353, 91, 27, 0);
      c.beginPath();
      c.strokeStyle = "#ffac76";
      c.lineWidth = 5;
      for (let i = -1; i <= 1; i++) {
        c.moveTo(311 + 14 * i, 53 + 3 * i * i);
        c.lineTo(311 + 23 * i, 37 + 7 * i * i);
      }
      c.stroke();
    } else if (canvas.dataset.still === "return") {
      line(72, 100, 408, 100, "#fffbde9c");
      for (const i of [-1, 1]) {
        const x = 240 + i * 166;
        c.beginPath();
        c.arc(x, 100, 43, 0, 2 * Math.PI);
        c.strokeStyle = i === -1 ? "#bcf279" : "#fac780";
        c.lineWidth = 2.6;
        c.stroke();
        c.fillStyle = "#052e2999";
        c.fill();
        c.save();
        c.translate(x, 104);
        if (i === -1) {
          c.scale(1.5, 1.5);
          A.apple(c, 0.15);
        } else Encounter.berry(c, 0, 0, 26, 1);
        c.restore();
      }
      visitor(217, 91, 1, Math.PI - 0.31, 1.32);
    } else {
      for (const [i, [x, y]] of [
        [82, 110],
        [168, 76],
        [160, 147],
        [244, 112],
        [250, 43],
        [332, 60],
        [320, 146],
        [409, 94],
      ].entries()) {
        visitor(
          x,
          y,
          (i % 2) + 1,
          -0.11 + 0.15 * Math.sin(i * 9),
          0.83 + i * 0.014,
        );
      }
    }
  }
  document.querySelectorAll("[data-still]").forEach(composed);
})();

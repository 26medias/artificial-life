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
    function animal(x, y, theta) {
      c.save();
      c.translate(x, y);
      c.scale(1.19, 1.19);
      A.biter(c, theta, 0.43, 1);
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
    if (canvas.dataset.still === "observe") {
      line(89, 138, 307, 110, "#f8ffebb8");
      visitor(89, 136, 2, -0.18, 1.29);
      visitor(281, 101, 1, 0.28, 1.23, true);
      animal(344, 89, 3.1);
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
        c.fillStyle = "#fffad9";
        c.textAlign = "center";
        c.font = "600 40px Georgia";
        c.fillText(i === -1 ? "A" : "B", x, 113);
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

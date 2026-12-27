// Pure helpers shared by the inspector and the Node tests.
const Recording = (() => {
  const numeric = (v) => Number.isFinite(v) && Math.abs(v) <= 1e9;
  const label = (s) => typeof s === "string" && s.length <= 1024;
  function check(ok) {
    if (!ok)
      throw Error(
        "Expected a paired alife.xy.v1 recording with two synchronized timelines.",
      );
  }
  function validate(data) {
    check(
      data?.format === "alife.xy.v1" && label(data.name) && label(data.note),
    );
    check(
      Array.isArray(data.extent) &&
        data.extent.length === 2 &&
        data.extent.every((x) => numeric(x) && x > 1e-8),
    );
    check(
      typeof data.periodic === "boolean" &&
        Array.isArray(data.metrics) &&
        data.metrics.length > 0 &&
        data.metrics.length <= 12 &&
        data.metrics.every(label),
    );
    check(
      Array.isArray(data.properties) &&
        data.properties.length <= 16 &&
        data.properties.every(label),
    );
    check(Array.isArray(data.panels) && data.panels.length === 2);
    const ticks = [];
    for (const [side, panel] of data.panels.entries()) {
      check(panel && label(panel.title) && Array.isArray(panel.frames));
      check(panel.frames.length > 0 && panel.frames.length <= 50000);
      if (side) check(panel.frames.length === ticks.length);
      for (const [index, row] of panel.frames.entries()) {
        check(Array.isArray(row) && row.length === 4);
        const [tick, metrics, bodies, markers] = row;
        check(Number.isSafeInteger(tick) && tick >= 0);
        if (side) check(tick === ticks[index]);
        else {
          check(!index || tick > ticks[index - 1]);
          ticks.push(tick);
        }
        check(
          Array.isArray(metrics) &&
            metrics.length === data.metrics.length &&
            metrics.every(numeric),
        );
        check(Array.isArray(bodies) && bodies.length <= 3000);
        const ids = new Set();
        for (const body of bodies) {
          check(
            Array.isArray(body) &&
              body.length === 5 + data.properties.length &&
              Number.isSafeInteger(body[0]) &&
              body[0] >= 0 &&
              !ids.has(body[0]) &&
              body[3] >= 0 &&
              body.every(numeric),
          );
          ids.add(body[0]);
        }
        check(
          Array.isArray(markers) &&
            markers.length <= 500 &&
            markers.every(
              (p) =>
                Array.isArray(p) &&
                p.length === 4 &&
                p[2] >= 0 &&
                p.every(numeric),
            ),
        );
      }
    }
    if (data.guide !== undefined)
      check(
        Array.isArray(data.guide) &&
          data.guide.length <= 12 &&
          data.guide.every(label),
      );
    if (data.restProperty !== undefined)
      check(
        Number.isInteger(data.restProperty) &&
          data.restProperty >= 0 &&
          data.restProperty < data.properties.length,
      );
    if (data.landmarks !== undefined)
      check(
        Array.isArray(data.landmarks) &&
          data.landmarks.length <= 16 &&
          data.landmarks.every(
            (p) =>
              Array.isArray(p) &&
              p.length === 2 &&
              ticks.includes(p[0]) &&
              label(p[1]),
          ),
      );
    return data;
  }
  function viewport(width, height, extent) {
    const [x, y] = extent;
    const scale = Math.min(width / x, height / y);
    return {
      scale,
      left: (width - scale * x) / 2,
      top: (height - scale * y) / 2,
      w: scale * x,
      h: scale * y,
    };
  }
  function delta(dx, length, wrap) {
    return wrap ? dx - length * Math.round(dx / length) : dx;
  }
  function closest(frame, point, extent, wrap) {
    let best,
      distance = Infinity;
    for (const [id, x, y] of frame[2]) {
      const d =
        delta(x - point[0], extent[0], wrap) ** 2 +
        delta(y - point[1], extent[1], wrap) ** 2;
      if (d < distance) {
        best = id;
        distance = d;
      }
    }
    return best;
  }
  return { validate, viewport, delta, closest };
})();
if (typeof module !== "undefined") module.exports = Recording;

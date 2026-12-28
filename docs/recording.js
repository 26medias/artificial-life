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
  function pixels(field, encoded) {
    const n = field.cells[0] * field.cells[1];
    check(
      typeof encoded === "string" &&
        encoded.length === 4 * Math.ceil(n / 3) &&
        /^[A-Za-z0-9+/]+={0,2}$/.test(encoded),
    );
    const row = atob(encoded);
    check(row.length === n);
    return row;
  }
  function layer(field, pair, count) {
    check(Array.isArray(pair) && pair.length === 2);
    pixels(field, pair[0]);
    const samples = pair[1];
    check(
      Array.isArray(samples) &&
        samples.length === (field.tips ? count : 0) &&
        samples.every(
          (a) =>
            Array.isArray(a) &&
            a.length === Number(field.center ?? true) + field.tips &&
            a.every(numeric),
        ),
    );
  }
  function families(frames, property) {
    const index = new Map();
    for (const [t, row] of frames.entries()) {
      for (const body of row[2]) {
        const id = body[0],
          parent = body[5 + property];
        check(Number.isSafeInteger(parent) && parent >= -1 && parent !== id);
        const current = index.get(id);
        if (current) {
          check(parent === current.parent);
          current.last = t;
        } else {
          index.set(id, { id, parent, first: t, last: t, children: [] });
        }
      }
    }
    for (const person of index.values()) {
      const ancestor = index.get(person.parent);
      if (ancestor) {
        check(ancestor.first <= person.first);
        ancestor.children.push(person.id);
      }
    }
    // A clip can start after a birth. Check ancestry even if several
    // generations first appear on the same frame.
    const done = new Set();
    for (const person of index.values()) {
      const path = new Set();
      let cursor = person;
      while (cursor && !done.has(cursor.id)) {
        check(!path.has(cursor.id));
        path.add(cursor.id);
        cursor = index.get(cursor.parent);
      }
      for (const id of path) done.add(id);
    }
    return index;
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
    if (data.markerShape !== undefined)
      check(data.markerShape === "disk" || data.markerShape === "diamond");
    if (data.initialField !== undefined)
      check(
        typeof data.initialField === "boolean" &&
          (!data.initialField || data.field),
      );
    const names = data.populations;
    if (names !== undefined)
      check(
        Array.isArray(names) &&
          names.length >= 1 &&
          names.length <= 32 &&
          names.every((x) => label(x) && x.length >= 1 && x.length <= 100) &&
          names.length === new Set(names).size,
      );
    const rings = data.rings;
    if (rings !== undefined) {
      check(Array.isArray(rings) && rings.length > 0 && rings.length <= 16);
      for (const r of rings)
        check(
          r &&
            label(r.name) &&
            r.name.length &&
            typeof r.center === "boolean" &&
            (r.relative === undefined || typeof r.relative === "boolean") &&
            Number.isInteger(r.tips) &&
            r.tips > 0 &&
            r.tips <= 64 &&
            Array.isArray(r.range) &&
            r.range.length === 2 &&
            r.range.every(numeric) &&
            r.range[0] < r.range[1],
        );
      check(new Set(rings.map((r) => r.name)).size === rings.length);
    }
    const optics = data.optics;
    if (optics !== undefined)
      check(
        optics &&
          rings &&
          Number.isInteger(optics.reach) &&
          optics.reach >= 0 &&
          optics.reach < data.properties.length &&
          [optics.proximity, optics.present].every(
            (i) => Number.isInteger(i) && i >= 0 && i < rings.length,
          ) &&
          optics.proximity !== optics.present &&
          (optics.relative === undefined ||
            typeof optics.relative === "boolean") &&
          rings.every(
            (r) =>
              !r.center &&
              r.tips === rings[0].tips &&
              (!r.relative || optics.relative !== false),
          ),
      );
    const f = data.field;
    if (f !== undefined) {
      check(
        f &&
          label(f.name) &&
          f.name.length &&
          Array.isArray(f.cells) &&
          f.cells.length === 2 &&
          f.cells.every((x) => Number.isInteger(x) && x >= 1 && x <= 512) &&
          Array.isArray(f.range) &&
          f.range.length === 2 &&
          f.range.every(numeric) &&
          f.range[0] < f.range[1],
      );
      if (
        f.tips !== undefined ||
        f.span !== undefined ||
        f.center !== undefined ||
        f.relative !== undefined
      )
        check(
          (f.relative === undefined || typeof f.relative === "boolean") &&
            (f.center === undefined || typeof f.center === "boolean") &&
            Number.isInteger(f.tips) &&
            f.tips > 0 &&
            f.tips <= 64 &&
            numeric(f.span) &&
            f.span > 0,
        );
    }
    const ticks = [];
    for (const [side, panel] of data.panels.entries()) {
      check(panel && label(panel.title) && Array.isArray(panel.frames));
      check(panel.frames.length > 0 && panel.frames.length <= 50000);
      check(
        rings
          ? Array.isArray(panel.rings) &&
              panel.rings.length === panel.frames.length
          : panel.rings === undefined,
      );
      check(
        f
          ? Array.isArray(panel.layers) &&
              panel.layers.length === panel.frames.length
          : panel.layers === undefined,
      );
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
        if (f) layer(f, panel.layers[index], bodies.length);
        if (rings) {
          const values = panel.rings[index];
          check(Array.isArray(values) && values.length === rings.length);
          for (const [i, r] of rings.entries()) {
            const rows = values[i];
            check(
              Array.isArray(rows) &&
                rows.length === bodies.length &&
                rows.every(
                  (a) =>
                    Array.isArray(a) &&
                    a.length === r.tips + Number(r.center) &&
                    a.every(numeric),
                ),
            );
          }
        }
        const ids = new Set();
        for (const [slot, body] of bodies.entries()) {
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
          if (optics) {
            const reach = body[5 + optics.reach],
              values = panel.rings[index],
              present = values[optics.present][slot],
              near = values[optics.proximity][slot];
            check(
              reach > 0 &&
                reach <= Math.min(...data.extent) &&
                present.every(
                  (p, i) =>
                    (p === 0 || p === 1) && near[i] >= 0 && near[i] <= p,
                ),
            );
          }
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
    if (data.startTick !== undefined) check(ticks.includes(data.startTick));
    for (const key of ["focusBody", "metricBody"])
      if (data[key] !== undefined)
        check(
          data.panels.some((panel) =>
            panel.frames.some((row) => row[2].some((b) => b[0] === data[key])),
          ),
        );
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
    if (data.parentProperty !== undefined) {
      check(
        Number.isInteger(data.parentProperty) &&
          data.parentProperty >= 0 &&
          data.parentProperty < data.properties.length,
      );
      for (const panel of data.panels)
        families(panel.frames, data.parentProperty);
    }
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
  // Number bearings clockwise in screen coordinates. The center has no bearing.
  function probeAt(dx, dy, ringRadius, spec) {
    const d = Math.hypot(dx, dy) / ringRadius;
    if (d < 0.44 && (spec.center ?? true)) return -1;
    if (!(d >= 0.56 && d <= 1.44)) return null;
    const index = Math.round((Math.atan2(dy, dx) * spec.tips) / (2 * Math.PI));
    return (index + spec.tips) % spec.tips;
  }
  function identity(names, id) {
    return names
      ? names[id % names.length] + " #" + Math.floor(id / names.length)
      : "Body " + id;
  }
  // Use the actual return mask. A hidden surface can block a ray without
  // returning a measurement. Recasting against displayed bodies loses this.
  function rays(optics, body, readings, slot) {
    const reach = body[5 + optics.reach],
      near = readings[optics.proximity][slot];
    return readings[optics.present][slot].map((hit, i) => {
      const length = reach * (1 - near[i]);
      const angle =
        (optics.relative === false ? 0 : body[4]) +
        (i * 2 * Math.PI) / near.length;
      return {
        hit: Boolean(hit),
        dx: Math.cos(angle) * length,
        dy: Math.sin(angle) * length,
      };
    });
  }
  return {
    validate,
    viewport,
    delta,
    closest,
    families,
    pixels,
    probeAt,
    identity,
    rays,
  };
})();
if (typeof module !== "undefined") module.exports = Recording;

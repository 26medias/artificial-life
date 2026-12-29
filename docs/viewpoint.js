"use strict";
const activeEyeModel = (() => {
  const el = (id) => document.getElementById(id);
  const angle = (k) => (k ? (k - 1) * 45 + "°" : "Center");
  const labels = ["Center", "E", "NE", "N", "NW", "W", "SW", "S", "SE"];
  const percent = (x) => (x * 100).toFixed(1) + "%";
  const amount = (x) => x.toFixed(3).replace("-", "−");
  const bands = (frame) => frame.map((v) => v.bands);
  const make = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  function paint(canvas, model, object, action, rays) {
    const pen = canvas.getContext("2d");
    const scale = 110,
      pos = Viewpoint.position(model.eye, action).map(
        (x) => x * model.eye.radius,
      );
    const at = ([x, y]) => [180 + x * scale, 154 - y * scale];
    pen.setTransform(2, 0, 0, 2, 0, 0);
    pen.fillStyle = "#102e2a";
    pen.fillRect(0, 0, 360, 308);
    function circle(point, r, fill, stroke, width = 1) {
      pen.beginPath();
      pen.arc(...at(point), r, 0, Eye.tau);
      if (fill) {
        pen.fillStyle = fill;
        pen.fill();
      }
      if (stroke) {
        pen.strokeStyle = stroke;
        pen.lineWidth = width;
        pen.stroke();
      }
    }
    function line(a, b, color, width = 1) {
      pen.beginPath();
      pen.moveTo(...at(a));
      pen.lineTo(...at(b));
      pen.strokeStyle = color;
      pen.lineWidth = width;
      pen.stroke();
    }
    for (const radius of [0.25, 0.5, 0.75, 1, 1.25])
      circle([0, 0], radius * scale, null, "#27443e", 0.9);
    for (let i = 0; i < 8; i++)
      line(
        [0, 0],
        Eye.xy((i * Eye.tau) / 8).map((x) => 1.25 * x),
        "#29473f",
      );
    pen.font = "11px monospace";
    pen.textAlign = "center";
    pen.fillStyle = "#93b1a6";
    pen.fillText("N", 180, 12);
    pen.fillText("E", 333, 158);
    pen.fillText("W", 27, 158);
    pen.fillText("S", 180, 303);
    const past = Eye.at(object, 5);
    pen.setLineDash([4, 4]);
    line(object.p, past, "#db975e", 1.6);
    pen.setLineDash([]);
    for (let t = 1; t <= 5; t++) circle(Eye.at(object, t), 1.8, "#ce996f");
    rays.forEach((r, j) => {
      const dir = Eye.xy((j * Eye.tau) / model.camera.rays);
      const bright = r.which >= 0;
      const length = bright ? r.length : Math.min(0.43, r.length);
      line(
        pos,
        dir.map((v, i) => pos[i] + length * v),
        bright ? "#ffca79" : "#47766a",
        bright ? 1.45 : 0.62,
      );
    });
    circle(object.p, scale * object.r, "#da793c", "#ffb271", 1.4);
    circle([0, 0], scale * model.camera.radius, "#0c8577", "#98cec1", 1.8);
    circle(pos, 3.7, "#ffe7a2", "#10352f", 1.3);
    const hit = rays.filter((r) => r.which >= 0).length;
    canvas.setAttribute(
      "aria-label",
      `Overhead view. Eye position ${angle(action)}, ${hit} rays reach the surface.`,
    );
  }

  function forecasts(prefix, prior, post) {
    const node = el(prefix + "-bars");
    node.replaceChildren();
    for (const [caption, p] of [
      ["Centered eye", prior],
      ["Selected view", post],
    ]) {
      const row = make("div"),
        track = make("div"),
        bar = make("i");
      bar.style.width = percent(p);
      track.append(bar);
      row.append(make("span", caption), make("strong", percent(p)), track);
      node.append(row);
    }
    node.setAttribute("aria-label", "Chance of contact within five ticks");
  }

  function strips(before, near, far) {
    const element = el("strips");
    element.replaceChildren();
    const changed = near.map((ray, i) => ray.which !== far[i].which);
    for (const [title, frame] of [
      ["Centered", before],
      ["Near", near],
      ["Far", far],
    ]) {
      const strip = make("div");
      strip.className = "strip";
      strip.setAttribute("role", "img");
      strip.setAttribute(
        "aria-label",
        title +
          " view with " +
          frame.filter((x) => x.which >= 0).length +
          " rays on the surface",
      );
      frame.forEach((pixel, i) => {
        const part = make("i");
        part.style.background = pixel.which < 0 ? "#dce6df" : "#d87831";
        if (title !== "Centered" && changed[i]) part.className = "changed";
        part.title =
          ((360 * i) / frame.length).toFixed(1) +
          "° · " +
          (pixel.which < 0
            ? "Blank"
            : pixel.bands.map((x) => x.toFixed(2)).join(", "));
        strip.append(part);
      });
      element.append(make("span", title), strip);
    }
    const axis = make("div");
    axis.className = "axis";
    for (const x of ["E", "N", "W", "S", "E"]) axis.append(make("span", x));
    element.append(axis);
    const n = changed.filter(Boolean).length;
    el("effect").textContent = n
      ? (n === 1 ? "1 ray differs" : n + " rays differ") +
        " between the selected views. The green outlines mark the differences."
      : "The two selected views still match on all 64 rays. Try a different position.";
  }

  function start(model) {
    const controls = [...document.querySelectorAll("[data-mode]")];
    let mode = "enriched",
      manual = null,
      prepared;
    const buttons = new Map();
    for (const k of [4, 3, 2, 5, 0, 1, 6, 7, 8]) {
      const button = make("button");
      button.dataset.action = k;
      button.append(
        make("strong", k ? labels[k] + " · " + angle(k) : "Center"),
        make("span"),
      );
      button.onclick = () => {
        manual = k;
        render();
      };
      el("directions").append(button);
      buttons.set(k, button);
    }
    function compute() {
      const heading = el("angle").valueAsNumber;
      const objects = ["small", "large"].map((path) =>
        Eye.scene(model.camera, { path, angle: heading }),
      );
      const history = Eye.camera(model.camera, objects[0]);
      const images = history.map(bands);
      const plan = Viewpoint.plan(model, images, mode);
      // The two scales have exactly the same centered views. One plan serves both.
      prepared = { objects, images, plan, heading, history };
      render();
    }
    function render() {
      const { objects, images, plan, heading, history } = prepared;
      const cost = el("price").valueAsNumber;
      const choice = Viewpoint.decide(plan.values, cost);
      const action = manual ?? choice;
      el("degrees").textContent = heading + "°";
      el("amount").textContent = cost.toFixed(2);
      for (const c of controls)
        c.setAttribute("aria-pressed", String(c.dataset.mode === mode));
      el("auto").setAttribute("aria-pressed", String(manual === null));
      for (const [k, b] of buttons) {
        b.setAttribute("aria-pressed", String(k === action));
        b.lastChild.textContent = k ? amount(plan.values[k - 1]) : "Free";
      }
      const best = Math.max(...plan.values);
      const reason = choice
        ? `The controller chooses ${angle(choice)}. Estimated benefit ${amount(best)} exceeds the cost.`
        : `The controller stays at the center. Best estimated benefit ${amount(best)}.`;
      el("decision").textContent =
        (manual === null ? "" : `Manual view at ${angle(action)}. `) + reason;
      const readings = objects.map((scene, i) => {
        const prefix = i ? "far" : "near";
        const extra = Viewpoint.read(model, scene, action);
        const post = Viewpoint.predict(
          model,
          images,
          bands(extra),
          action,
          mode,
        );
        paint(el(prefix), model, scene[0], action, extra);
        forecasts(prefix, plan.probability, post);
        const touch = Eye.touch(model.camera, scene);
        el(prefix + "-time").textContent = touch.time.toFixed(2) + " ticks";
        return extra;
      });
      strips(history.at(-1), ...readings);
    }
    for (const b of controls)
      b.onclick = () => {
        mode = b.dataset.mode;
        manual = null;
        compute();
      };
    el("auto").onclick = () => {
      manual = null;
      render();
    };
    el("price").oninput = render;
    el("angle").oninput = compute;
    el("reset").onclick = () => {
      el("angle").value = 74;
      el("price").value = 0.03;
      mode = "enriched";
      manual = null;
      compute();
    };
    compute();
    el("bench").hidden = false;
    el("loading").hidden = true;
  }

  const weights = fetch("active-eyes.json").then((r) => {
    if (!r.ok) throw new Error("Missing model");
    return r.json();
  });
  weights.then(start).catch((error) => {
    console.error(error);
    el("loading").textContent =
      "Unable to load the trained controllers. Reload the page to try again.";
  });
  return weights;
})();

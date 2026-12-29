// View a copy of the next decision. The overlay annotates measurements
// from the simulator. No annotation or pointer event reaches the live pond.
"use strict";
const SightView = (() => {
  const S = PondSight,
    W = PondWorld;
  const el = (k) => document.getElementById("eye-" + k);
  const dialog = document.getElementById("pd-eye"),
    canvas = el("canvas"),
    slider = el("slide");
  const choices = [...dialog.querySelectorAll("[data-eye]")];
  const set = (id, text) => {
    const e = el(id);
    if (e.textContent !== text) e.textContent = text;
  };
  const pi = Math.PI,
    clamp = (n, a, b) => Math.min(b, Math.max(n, a));
  const pc = (v) => (v > 0 && v < 0.005 ? "< 1%" : Math.round(v * 100) + "%");
  const deg = (r) => Math.round((Math.abs(r) * 180) / pi) + "°";
  const time = (t) =>
    Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  let scene,
    live,
    names,
    brain,
    reference,
    who,
    mode,
    offset,
    world,
    result,
    key,
    missing = false,
    drag = false;
  const label = (row) =>
    row.kind === "body"
      ? names(row.p.id)
      : row.kind === "fruit"
        ? "Fruit"
        : row.kind === "hunter"
          ? "Biter"
          : "Firefly";
  const noun = (row) =>
    row.kind === "body" ? label(row) : "the " + label(row).toLowerCase();
  function paint() {
    if (!dialog.open || mode === "chase" || !result) return;
    const push = (missing ? result.without : result.view).command;
    const legend = dialog.querySelector(".eye-key i");
    legend.hidden = push.strength <= 0.025;
    legend.style.transform = "rotate(" + push.angle + "rad)";
    SightArt.paint(canvas, world, result, {
      scene: mode === "demo" ? scene : null,
      offset,
      missing,
      names,
      label,
    });
  }
  function chooseTarget() {
    const list = el("object");
    list.replaceChildren();
    const counts = {};
    for (const item of result.surfaces) {
      const text = label(item),
        n = (counts[text] = (counts[text] || 0) + 1);
      const entry = new Option(
        text + (n > 1 ? " " + n : "") + " · " + item.indices.length + " / 64",
        item.key,
      );
      entry.selected = result.item === item;
      list.append(entry);
    }
  }
  function detail() {
    const { body: b, view, item, angle, change } = result;
    const name = names(b.id),
      demo = mode === "demo";
    const row = missing ? result.without : view;
    const turn = W.turn(b.phi, row.heading);
    const lit = row.rays.filter((t) => t.lit);
    const total = lit.length;
    const sample = lit.find((t) => t.source === item?.p) ?? lit[0];
    const values = sample
      ? Array.from(
          row.obs.spectrum.slice(6 * sample.index, 6 * sample.index + 6),
          (x) => x.toFixed(2),
        ).join(", ")
      : "";
    set(
      "raw",
      sample
        ? "One of the " + total + " lit directions reads " + values + "."
        : "All 64 directions are dark to the network.",
    );
    set(
      "net",
      "The eye compares four pictures. The steering network asks for " +
        pc(row.command.strength) +
        " of a full push." +
        (world.recall ? "" : " Memory lookup is off."),
    );
    set(
      "body",
      Math.abs(turn) < 0.001
        ? name + " keeps the same heading on this stroke."
        : name +
            " turns " +
            deg(turn) +
            (turn > 0 ? " right" : " left") +
            " this stroke. Its body can turn at most " +
            deg(0.44 * b.genes[1]) +
            " at once.",
    );
    set(
      "note",
      demo
        ? "This is one selected decision in pond 87. Pip already saw the biter aiming. We put Moss in the scene for this decision only. The experiment below tests the first sight on return in other ponds."
        : "This is a copy just before the next decision, including any new arrivals. Seeing a shape, steering and making contact are three different things.",
    );
    set(
      "legend",
      row.command.strength > 0.025 ? name + "’s next push" : "No strong push",
    );
    const main = el("take");
    main.hidden = el("counts").hidden = el("effect").hidden = !item;
    if (!item) {
      set("event", "Open water.");
      set(
        "detail",
        name +
          " has no other surface in view. Try the biter example, or drop a fruit into your pond and look again.",
      );
      canvas.setAttribute("aria-label", name + " in empty water");
      return;
    }
    const target = noun(item),
      hits = item.indices.length,
      weight = pc(item.weight);
    const small = angle === null || angle < Math.PI / 360,
      close = change < 0.0001;
    set("light-label", "Eye directions lit by " + target);
    set("light", missing ? "0 of 64" : hits + " of 64");
    set("score", missing ? "0%" : weight);
    set(
      "take",
      missing ? "Bring " + target + " back" : "Take " + target + " away",
    );
    main.setAttribute("aria-pressed", String(missing));
    let title, text;
    if (demo) {
      if (!hits) {
        title = "Moss blocks the view.";
        text =
          "The biter is right there. No light from it reaches Pip. Move Moss a little aside and watch the gold arrow.";
      } else if (result.toward > 0.025) {
        title = "Pip sees the jaws.";
        text =
          "Look at the red lines. Pip can see the biter and still asks to swim toward it. Move Moss farther aside.";
      } else if (result.toward < -0.025) {
        title = "Now Pip pushes away.";
        text =
          offset === 12
            ? "The very same three directions still see the biter. Only Moss moved. Switch back to “A little aside” to see the gold arrow reverse."
            : "The biter stayed put. Moving Moss changed the scene around it. Try “A little aside” and compare the red marks and the arrow.";
      } else {
        title = "A turn across the path.";
        text =
          "Pip has a view of the biter. The request barely points toward it or away from it. Move Moss to change the scene.";
      }
    } else if (!hits) {
      title = item.raw ? "The signal has faded." : "Out of sight.";
      text = item.raw
        ? "After repeated harmless contact, the body filters a familiar pattern out of this view. It can still block things behind it."
        : "No direction carries light from " +
          target +
          " to " +
          name +
          ". A nearer body may be in the way.";
    } else {
      title = name + " can see " + target + ".";
      text =
        row.command.strength <= 0.025
          ? "The brain makes no strong request to move."
          : result.toward > 0.025
            ? "The next push points toward " +
              target +
              ". A swimmer still has to turn before it can travel that way."
            : result.toward < -0.025
              ? "The next push points away from " +
                target +
                ". The swimmer’s nose can take several strokes to catch up."
              : "The next push carries the swimmer mostly sideways relative to " +
                target +
                ".";
    }
    if (missing) {
      title = result.sameImage
        ? "Same picture. Same push."
        : close
          ? "Nearly the same push."
          : small
            ? "The strength changes."
            : "The arrow turns " + deg(angle) + ".";
      text = result.sameImage
        ? name +
          " gets exactly the same light with or without " +
          target +
          " in this scene."
        : "We took " +
          target +
          " out of just this picture. Everything the brain saw before is still there.";
    }
    set("event", title);
    set("detail", text);
    set(
      "effect",
      result.sameImage
        ? "Taking " + target + " away changes no reading in this view."
        : close
          ? "The two views produce almost the same request."
          : small
            ? "Push strength goes from " +
              pc(view.command.strength) +
              " to " +
              pc(result.without.command.strength) +
              " when we remove " +
              target +
              "."
            : "With and without " +
              target +
              ", the two requests point " +
              deg(angle) +
              " apart.",
    );
    canvas.setAttribute("aria-label", name + "’s eye. " + title + " " + text);
  }
  function show() {
    const demo = mode === "demo",
      chase = mode === "chase";
    el("layout").hidden = el("how").hidden = chase;
    document.getElementById("chase").hidden = !chase;
    el("chase").setAttribute("aria-pressed", String(chase));
    dialog.dataset.demo = String(demo);
    el("now").setAttribute("aria-pressed", String(mode === "live"));
    el("demo").setAttribute("aria-pressed", String(demo));
    el("arc").hidden = !demo;
    el("link").hidden = mode === "live";
    if (chase) return;
    if (demo) {
      world = S.place(scene, offset);
      result = S.inspect(world, 1, reference, scene.key);
      for (const b of choices)
        b.setAttribute(
          "aria-pressed",
          String(Number(b.dataset.eye) === offset),
        );
      slider.value = offset;
      slider.setAttribute(
        "aria-valuetext",
        (offset * 5.625).toFixed(1) + " degrees aside",
      );
      set("title", "Can Pip see the biter?");
      set("where", "Pond 87 · Just before the charge");
      set(
        "next",
        offset < 4
          ? "Move Moss a little →"
          : offset < 12
            ? "Move Moss farther →"
            : "Run the chase →",
      );
      set(
        "tip",
        "Drag the blue swimmer or use the buttons. This is a frozen copy of the chase.",
      );
      el("link").href = "vivarium.html?eye=" + offset;
    } else {
      world = live;
      result = S.inspect(world, who, brain, key);
      set("title", "What can " + names(who) + " see?");
      set("where", "Your pond · Paused at " + time((live.tick - 1) / W.hz));
      set("next", "Try hiding a biter →");
      set(
        "tip",
        result.item
          ? "Tap a surface to test it. Your pond stays paused."
          : "The plants around the edge are decoration.",
      );
      chooseTarget();
    }
    el("pick").hidden = demo || !result.item;
    detail();
    paint();
  }
  function select(next, move = 0, params = null) {
    if (mode === "chase") ChaseView.stop();
    if (mode !== next) dialog.scrollTop = 0;
    mode = next;
    missing = false;
    key = null;
    if (mode !== "live" && !scene) scene = S.encounter(reference);
    offset = move;
    show();
    if (mode === "chase") ChaseView.open(reference, scene, offset, params);
  }
  function open(network, s, id, display, at, chase, standard = network) {
    names = display;
    // Examples always use the original Pip, even after loading another family.
    reference = standard;
    brain = network;
    who = id;
    live = S.upcoming(s, brain);
    scene = null;
    el("how").open = false;
    dialog.scrollTop = 0;
    select(chase ? "chase" : at === null ? "live" : "demo", at ?? 0, chase);
  }
  el("now").onclick = () => select("live");
  el("demo").onclick = () =>
    select("demo", mode === "chase" ? ChaseView.position() : 0);
  el("chase").onclick = () => {
    if (mode !== "chase") select("chase", mode === "demo" ? offset : 12);
    else ChaseView.retry();
  };
  slider.oninput = () => select("demo", Number(slider.value));
  for (const b of choices)
    b.onclick = () => select("demo", Number(b.dataset.eye));
  el("next").onclick = () => {
    if (mode === "demo" && offset === 12) {
      select("chase", offset);
      el("chase").focus({ preventScroll: true });
    } else select("demo", mode === "live" ? 0 : offset < 4 ? 4 : 12);
  };
  el("take").onclick = () => {
    missing = !missing;
    detail();
    paint();
  };
  el("object").onchange = () => {
    missing = false;
    key = el("object").value;
    show();
  };
  function point(e) {
    const rect = canvas.getBoundingClientRect();
    const k = rect.width / W.width;
    return { x: (e.clientX - rect.left) / k, y: (e.clientY - rect.top) / k };
  }
  function move(e) {
    const a = W.angle(scene.start.bodies[0], point(e));
    const n = clamp((W.turn(scene.bearing, a) * 32) / pi, 0, 12);
    select("demo", Math.round(n * 8) / 8);
  }
  canvas.onpointerdown = (e) => {
    if (mode !== "demo") return;
    canvas.setPointerCapture(e.pointerId);
    drag = true;
    move(e);
  };
  canvas.onpointermove = (e) => {
    if (drag && mode === "demo") move(e);
  };
  canvas.onlostpointercapture = canvas.onpointercancel = () => (drag = false);
  canvas.onclick = (e) => {
    if (mode !== "live" || !result.item) return;
    const p = point(e),
      t = W.nearest(
        result.surfaces.map((r) => r.p),
        p,
      );
    if (W.distance(p, t) < 0.57) {
      key = result.surfaces.find((x) => x.p === t).key;
      missing = false;
      show();
    }
  };
  new ResizeObserver(paint).observe(canvas);
  return { open };
})();

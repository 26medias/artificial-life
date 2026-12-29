"use strict";
(() => {
  const D = DetourWorld,
    Art = DetourArt,
    $ = (id) => document.getElementById(id),
    list = (s) => [...document.querySelectorAll(s)];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const options = new URLSearchParams(location.search);
  const keys = {
    pocket: "Two short sides",
    lower: "Long top",
    upper: "Long bottom",
    wall: "One wall",
    open: "Open field",
    deep: "Deep pocket",
    corner: "A corner",
    neither: "Two long sides",
  };
  const modes = {
    intact: "All senses",
    no_touch: "No touch",
    no_whiskers: "No feelers",
    no_bump: "No bump feedback",
    no_smell: "No smell",
    swap_smell: "Swap scent tips",
    swap_whiskers: "Swap touch tips",
    no_recurrence: "Hide past values",
  };
  const bean = 350102,
    fig = 350101;
  const names = (n) =>
    n === bean ? "Bean" : n === fig ? "Fig" : "Beetle " + (n - 351000);
  const color = (n) => (n === fig ? "blue" : "gold");
  const fill = (node, rows) =>
    node.replaceChildren(...rows.map(([k, n]) => new Option(n, k)));
  const set = (node, s) => {
    if (node.textContent !== s) node.textContent = s;
  };
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const fmt = (x) => (+x.toFixed(2)).toString().replace("-", "−");
  const preset = (key, object, defaultValue) =>
    Object.hasOwn(object, options.get(key)) ? options.get(key) : defaultValue;
  const param = (key, defaultValue, lo, hi) => {
    const x = Number(options.get(key));
    return options.has(key) && Number.isInteger(x) && x >= lo && x <= hi
      ? x
      : defaultValue;
  };
  const pose = () => Art.pose(trip, t);
  const name = () => names(id);
  let data,
    id = bean,
    place = 18,
    world = "pocket",
    mode = "intact",
    training = "mixed",
    pinned = null,
    logs = [],
    undo = [];
  let brain,
    field,
    trip,
    model,
    view,
    t = 0,
    playing = false,
    loop,
    last = 0,
    startTime = 0;
  let first = 0,
    custom = false,
    drawing = false,
    drag = null,
    mouse = null,
    point = null;
  const stage = $("stage");
  const standard = () =>
    !custom &&
    mode === "intact" &&
    training === "mixed" &&
    [bean, fig].includes(id);
  const messages = {
    no_touch:
      "The legs still hit the wood. None of those contacts reach the brain.",
    no_bump:
      "The feelers still work, but the brain doesn’t receive the result of a blocked step.",
    no_whiskers:
      "The beetle can still smell. It gets a touch signal only when its body tries to move through wood.",
    no_smell:
      "All three scent readings are zero. The wood still feels the same.",
    swap_smell:
      "The left and right scent contrasts trade places before the brain reads them.",
    swap_whiskers:
      "The left and right feeler contacts trade places. The scent readings stay the same.",
    no_recurrence:
      "The four neurons always start from zero, as if this were the first step.",
  };
  const defaultHint =
    "Tap the ground to move the berry. The dotted rings show scent. A bright tip means a feeler touched wood.";
  function note(s) {
    $("notice").hidden = !s;
    set($("notice"), s || "");
  }
  function goal() {
    return D.validate(structuredClone(data.fields[world][place]));
  }
  function occupied(p, blocks, r = D.anatomy.radius) {
    return D.contact(p[0], p[1], 0, 0, blocks, r) <= 1;
  }
  function isValidPoint(p) {
    return (
      p &&
      p.length === 2 &&
      p.every(Number.isFinite) &&
      p[0] >= -1.78 &&
      p[0] <= 4.1 &&
      Math.abs(p[1]) <= 1.82
    );
  }
  function validLog(box, scene) {
    return (
      box.length === 4 &&
      box.every(Number.isFinite) &&
      Math.abs(box[0]) < 5 &&
      Math.abs(box[1]) < 2.6 &&
      box[2] >= 0.08 &&
      box[3] >= 0.08 &&
      box[2] <= 3.4 &&
      box[3] <= 2.3 &&
      !occupied(scene.start, [box]) &&
      !occupied(scene.meals[0], [box], 0.17)
    );
  }
  function assemble() {
    const source = goal();
    if (pinned) {
      source.meals = [pinned];
      source.air = [[...pinned, 1]];
    }
    source.wood.push(...logs);
    return source;
  }
  function remember() {
    if (undo.length > 32) undo.shift();
    undo.push({ logs: logs.slice(), pinned });
  }
  function clearEdits() {
    pinned = null;
    logs = [];
    undo = [];
    point = null;
    tool(false);
  }
  function tool(active) {
    drawing = active;
    stage.classList.toggle("drawing", active);
    $("draw").setAttribute("aria-pressed", active);
    drag = null;
    mouse = null;
    set(
      $("guide"),
      active
        ? "Drag across the ground to add wood. Keep the start and berry clear."
        : defaultHint,
    );
  }
  function read() {
    id = data.brains.includes(+options.get("brain"))
      ? +options.get("brain")
      : options.get("brain") === "Fig"
        ? fig
        : bean;
    place = param("field", 19, 1, data.fields.pocket.length) - 1;
    world = preset("layout", keys, "pocket");
    mode = preset("sense", modes, "intact");
    training = options.get("training") === "open" ? "open" : "mixed";
    if (options.has("berry")) {
      const p = options.get("berry").split(",").map(Number);
      if (
        isValidPoint(p) &&
        Math.hypot(...p) > 0.38 &&
        !occupied(p, goal().wood, 0.17)
      )
        pinned = p;
    }
    if (options.has("wood")) {
      for (const coords of options.get("wood").split("~").slice(0, 12)) {
        const box = coords.split(",").map(Number);
        if (validLog(box, assemble())) logs.push(box);
      }
    }
    if (pinned || logs.length) undo.push({ logs: [], pinned: null });
  }
  function link() {
    const q = new URLSearchParams({
      brain: id,
      layout: world,
      field: place + 1,
      sense: mode,
      training,
      step: Math.round(t),
    });
    if (logs.length) q.set("wood", logs.map((x) => x.join(",")).join("~"));
    if (pinned) q.set("berry", pinned.join(","));
    const url = new URL(location.href);
    url.search = q;
    url.hash = "clearing";
    return url.href;
  }
  function paint() {
    if (!trip) return;
    view = Art.display(stage, trip, t, {
      name: name(),
      color: color(id),
      scent: $("scent").checked,
    });
    if (!view) return;
    if ((drag && mouse) || point) {
      const { X, Y, u } = view,
        c = stage.getContext("2d");
      if (drag && mouse) {
        const [x, y, a, b] = block(drag, mouse);
        c.fillStyle = "#ffda8eaa";
        c.fillRect(X(x - a), Y(y - b), 2 * a * u, 2 * b * u);
      }
      if (point) {
        c.beginPath();
        c.arc(X(point[0]), Y(point[1]), 0.18 * u, 0, 2 * Math.PI);
        c.strokeStyle = "white";
        c.lineWidth = 2;
        c.stroke();
      }
    }
  }
  function phase() {
    const end = t >= trip.rows.length;
    if (end) return "end";
    if (first && t < first - 1) return "begin";
    if (first && t < first + 10) return "touch";
    const p = pose();
    if (world !== "open" && p.x >= field.wood[0][0]) return "finish";
    if (first && p.x < 0 && field.meals[0][0] > 0) return "back";
    if (first && t >= first) return "wood";
    return "begin";
  }
  let lastPhase = "";
  function tell() {
    const p = phase();
    if (p === lastPhase) return;
    lastPhase = p;
    const end = p === "end";
    const chosen = name();
    const direction = trip.side === 1 ? "top" : "bottom";
    const extended = world === "lower" || world === "upper";
    let title, body;
    if (end) {
      title = trip.arrived
        ? chosen + " found it."
        : chosen + " ran out of energy.";
      if (trip.arrived) {
        body =
          chosen +
          " reached the berry in " +
          trip.arrived +
          " steps." +
          (trip.away
            ? " On " + trip.away + " of them the berry got farther away."
            : " Every step brought it closer or held it still.");
        if (standard() && world === "pocket")
          body += " Try lengthening the " + direction + " log.";
      } else if (extended && standard()) {
        body =
          "The shorter route was open. " +
          chosen +
          " followed the long log. Would a different brain make the same mistake?";
      } else if (world === "neither")
        body =
          "Both routes are longer than 120 steps, even on the shortest possible trip around the wood.";
      else if (training === "open")
        body =
          "This brain was selected on empty ground. A wall was never part of its training.";
      else
        body =
          "The berry was still out of reach after 120 steps. The wood blocked " +
          trip.blocked +
          " steps.";
    } else if (mode !== "intact") {
      title = modes[mode] + ".";
      body = messages[mode];
    } else if (training === "open") {
      title = "Only open ground.";
      body =
        "This version trained without wood. It can feel the logs. Does it know what to do with that signal?";
    } else if (p === "touch") {
      title = "First touch.";
      body =
        "A tip lights up against wood. The brain gets a touch signal before the body bumps into the log.";
    } else if (p === "wood") {
      title = "Along the wood.";
      body =
        "Watch the tips flicker as the feelers brush the wood. A blocked step still costs energy.";
    } else if (p === "finish") {
      title = "Past the wall.";
      body =
        chosen +
        " crossed the line of the front log. The scent grows stronger near the berry.";
    } else if (p === "back") {
      title = "Out the back.";
      body =
        "The scent is faint here. To get back to the berry the beetle has to go around the end of the log.";
    } else {
      title = chosen + " is hungry.";
      body = extended
        ? "One log is too long to follow in 120 steps. The beetle can only feel wood within reach. Which side will it try?"
        : world === "open"
          ? "With no wood in the way, can the beetle use the smell alone?"
          : "Watch the two feelers. The beetle can smell the berry, but it can only feel nearby wood.";
    }
    set(
      $("topic"),
      custom ? "Your clearing" : end ? "After the walk" : "On the ground",
    );
    set($("event"), title);
    set($("tell"), body);
    let next, call;
    if (custom) {
      next = "Restore the ground";
      call = () => {
        clearEdits();
        restart();
      };
    } else if (mode !== "intact") {
      next = "Restore senses";
      call = () => {
        mode = "intact";
        restart();
      };
    } else if (training === "open") {
      next = "Train with wood";
      call = () => {
        training = "mixed";
        restart();
      };
    } else if (extended) {
      const partner =
        id === bean ? fig : id === fig ? bean : id === 351001 ? 351002 : 351001;
      next = "Try " + names(partner) + " instead";
      call = () => {
        id = partner;
        restart();
      };
    } else if (world === "pocket" && trip.side) {
      next = end ? "Lengthen the " + direction + " log" : "Make one log longer";
      call = () => {
        world = trip.side === 1 ? "lower" : "upper";
        restart();
      };
    } else {
      next = "Try two short sides";
      call = () => {
        world = "pocket";
        restart();
      };
    }
    set($("challenge"), next);
    $("challenge").onclick = call;
  }
  function sync() {
    const count = trip.rows.length,
      q = clamp(Math.round(t), 0, count);
    $("time").value = q;
    set($("clock"), "Step " + q + " / 120");
    const bar = $("budget").firstElementChild.firstElementChild;
    bar.style.width = 100 * (1 - t / 120) + "%";
    bar.style.backgroundColor = t > 95 ? "#ff9871" : "#d8f676";
    $("prev").disabled = t <= 0;
    $("next").disabled = t >= count;
    set($("play"), playing ? "Pause" : t >= count ? "Replay" : "Play");
    tell();
    const when =
      t === count
        ? trip.arrived
          ? "Reached the berry"
          : "Out of energy"
        : "In motion";
    stage.setAttribute(
      "aria-label",
      chosenLabel() +
        " Step " +
        q +
        ". " +
        when +
        ". Use the arrows and Enter to move the berry.",
    );
  }
  function chosenLabel() {
    return name() + ". " + keys[world] + ". " + modes[mode] + ".";
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(loop);
    last = 0;
    if (trip) {
      sync();
      paint();
    }
  }
  function jump(to) {
    t = clamp(to, 0, trip.rows.length);
    pause();
  }
  function animate(now) {
    if (!playing) return;
    const dt = last && !document.hidden ? Math.min(80, now - last) : 0;
    last = now;
    if (now - startTime >= 540) t = Math.min(t + dt * 0.0104, trip.rows.length);
    if (t >= trip.rows.length) {
      pause();
      return;
    }
    sync();
    paint();
    loop = requestAnimationFrame(animate);
  }
  function play() {
    stopTraining();
    if (playing) return pause();
    if (t >= trip.rows.length) t = 0;
    playing = true;
    last = 0;
    startTime = performance.now() - (t > 0 ? 550 : 0);
    sync();
    loop = requestAnimationFrame(animate);
  }
  function roll(initial = false) {
    pause();
    field = assemble();
    custom = !!pinned || logs.length > 0;
    model = data.controllers[id];
    brain = D.compile(model[training]);
    trip = D.run(field, brain, mode);
    first =
      trip.rows.findIndex((r) => {
        const readings = D.sense(field, r.before);
        return readings[3] || readings[4];
      }) + 1;
    lastPhase = "";
    $("time").max = trip.rows.length;
    $("sense").value = mode;
    $("world").value = world;
    $("place").value = place + 1;
    $("brain").value = id;
    $("ground").value = training;
    $("undo").disabled = !undo.length;
    list("#animals button").forEach((b) =>
      b.setAttribute("aria-pressed", +b.dataset.brain === id),
    );
    list("#choose button").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.layout === world),
    );
    $("guide").textContent = drawing
      ? "Drag across the ground to add wood. Keep the start and berry clear."
      : custom
        ? "Your edited clearing. Change it again or undo a move. The same brain chooses a fresh path."
        : defaultHint;
    const q = initial && options.has("step");
    t = q ? param("step", 0, 0, 120) : reduced.matches ? trip.rows.length : 0;
    t = Math.min(t, trip.rows.length);
    sync();
    paint();
    inspect(Math.max(0, first - 1));
    if (
      !q &&
      !reduced.matches &&
      (!initial || !location.hash || location.hash === "#clearing")
    )
      play();
  }
  function center() {
    const r = stage.getBoundingClientRect();
    if (r.top < 0 || r.bottom > innerHeight)
      $("clearing").scrollIntoView({ block: "start" });
  }
  function restart() {
    note("");
    roll();
    center();
  }
  function block(a, b) {
    const x = Math.abs(a[0] - b[0]),
      y = Math.abs(a[1] - b[1]);
    return x >= y
      ? [(a[0] + b[0]) / 2, a[1], Math.max(0.14, x / 2), 0.12]
      : [a[0], (a[1] + b[1]) / 2, 0.12, Math.max(0.14, y / 2)];
  }
  function locationOf(e) {
    const rect = stage.getBoundingClientRect();
    return view.px(e.clientX - rect.left, e.clientY - rect.top);
  }
  function berry(p) {
    if (
      !isValidPoint(p) ||
      Math.hypot(...p) <= 0.38 ||
      occupied(p, field.wood, 0.17)
    ) {
      set(
        $("guide"),
        "Try a patch of moss near the center, clear of the logs and the beetle’s starting spot.",
      );
      return;
    }
    remember();
    pinned = p;
    point = null;
    restart();
  }
  function gestures() {
    stage.onpointerdown = (e) => {
      if (!e.isPrimary || e.button !== 0) return;
      if (drawing) {
        pause();
        stage.setPointerCapture(e.pointerId);
        point = null;
        drag = locationOf(e);
        mouse = drag;
        paint();
      }
    };
    stage.onpointermove = (e) => {
      if (drag && e.isPrimary) {
        mouse = locationOf(e);
        paint();
      }
    };
    stage.onpointercancel = () => {
      drag = mouse = null;
      paint();
    };
    stage.onpointerup = (e) => {
      if (!e.isPrimary || e.button !== 0) return;
      if (drawing && drag) {
        const box = block(drag, locationOf(e));
        drag = mouse = null;
        if (logs.length >= 12 || !validLog(box, field)) {
          set(
            $("guide"),
            logs.length >= 12
              ? "The clearing holds up to 12 extra logs. Undo one first."
              : "Try a shorter log, clear of the berry and starting point.",
          );
          paint();
          return;
        }
        remember();
        logs.push(box);
        tool(false);
        restart();
      } else if (!drawing) berry(locationOf(e));
    };
    stage.onkeydown = (e) => {
      if (e.key === "Escape") {
        point = null;
        tool(false);
        paint();
        return;
      }
      if (
        ![
          "ArrowLeft",
          "ArrowRight",
          "ArrowUp",
          "ArrowDown",
          "Enter",
          " ",
        ].includes(e.key)
      )
        return;
      e.preventDefault();
      if (e.key === " ") {
        play();
        return;
      }
      if (e.key === "Enter" && point) {
        berry(point);
        return;
      }
      pause();
      tool(false);
      if (!point) point = field.meals[0].slice();
      point[0] = clamp(
        point[0] + 0.17 * ((e.key === "ArrowRight") - (e.key === "ArrowLeft")),
        -1.78,
        4.1,
      );
      point[1] = clamp(
        point[1] + 0.17 * ((e.key === "ArrowDown") - (e.key === "ArrowUp")),
        -1.82,
        1.82,
      );
      paint();
    };
  }

  let focus = 0,
    which = 0;
  const namesIn = [
    "Body scent",
    "Left scent",
    "Right scent",
    "Left touch",
    "Right touch",
    "Blocked",
  ];
  const inputs = ["C", "L", "R", "TL", "TR", "B", "1", "2", "3", "4", "Bias"];
  const degrees = (x) => (x * D.anatomy.turn * 180) / Math.PI;
  const direction = (x) => {
    const a = Math.round(degrees(x));
    return a === 0
      ? "Straight"
      : Math.abs(a) + "° " + (a < 0 ? "left" : "right");
  };
  function signals(title, x, q, touch = false, scale = 1, both = true) {
    const pos = (v) => 100 * clamp(both ? 0.5 + (0.5 * v) / scale : v / scale);
    const a = pos(x),
      zero = pos(0);
    const shifted = Math.abs(x - q) > 1e-5;
    const value = touch ? (x ? "Yes" : "No") : fmt(x);
    return (
      '<div class="signal"><span>' +
      title +
      '</span><div class="bar ' +
      (both ? "signed " : "") +
      (x < 0 ? "negative" : "positive") +
      '"><i style="left:' +
      Math.min(a, zero) +
      "%;width:" +
      Math.abs(a - zero) +
      '%"></i>' +
      (shifted
        ? '<u style="left:' +
          pos(q) +
          '%" title="Changed to ' +
          fmt(q) +
          '"></u>'
        : "") +
      '</div><b class="' +
      (shifted ? "changed" : "") +
      '">' +
      value +
      "</b></div>"
    );
  }
  function wires() {
    const parent = $("matrix");
    if (!parent.childElementCount) {
      const heading = document.createElement("span");
      parent.append(heading);
      for (const x of inputs) {
        const span = document.createElement("span");
        span.textContent = x;
        parent.append(span);
      }
      for (let j = 0; j <= 4; j++) {
        const span = document.createElement("span");
        span.textContent = j === 4 ? "Steer" : "Unit " + (j + 1);
        parent.append(span);
        for (let i = 0; i < 11; i++) {
          if (j === 4 && i < 6) {
            parent.append(document.createElement("div"));
            continue;
          }
          const b = document.createElement("button");
          b.onclick = () => {
            which = j === 4 ? 44 + i - 6 : j * 11 + i;
            wires();
          };
          parent.append(b);
        }
      }
    }
    const row = trip.rows[focus];
    const memory = mode === "no_recurrence" ? [0, 0, 0, 0] : row.before.hidden;
    list("#matrix button").forEach((b, i) => {
      const j = Math.floor(i / 11),
        k = j === 4 ? 6 + i - 44 : i % 11;
      const weight = brain.weights[i];
      const v =
        j === 4
          ? [...row.decision.hidden, 1][k - 6]
          : [...row.readings, ...memory, 1][k];
      const source =
        k < 6
          ? namesIn[k]
          : k === 10
            ? "Bias"
            : (j === 4 ? "New" : "Previous") + " unit " + (k - 5);
      const sink = j === 4 ? "steering" : "unit " + (j + 1);
      const label = source + " → " + sink;
      b.title = label + " · " + weight.toFixed(4);
      b.setAttribute("aria-label", b.title);
      b.setAttribute("aria-pressed", which === i);
      b.style.background =
        "rgba(" +
        (weight < 0 ? "208,114,74," : "67,168,145,") +
        (0.08 + Math.min(0.33, Math.abs(weight) * 0.12)) +
        ")";
      set(b, fmt(weight));
      if (i === which) {
        set(
          $("equation"),
          label +
            ". " +
            v.toFixed(3) +
            " × " +
            weight.toFixed(3) +
            " = " +
            (v * weight).toFixed(3) +
            " before adding the other inputs.",
        );
      }
    });
  }
  function inspect(step) {
    focus = clamp(step, 0, trip.rows.length - 1);
    const actual = trip.rows[focus],
      mask = $("mask");
    if (mask.value === mode)
      mask.value = mode === "intact" ? "no_touch" : "intact";
    for (const opt of mask.options) opt.disabled = opt.value === mode;
    $("choice").max = trip.rows.length;
    $("choice").value = focus + 1;
    $("atContact").disabled = first === 0;
    set($("stepLabel"), "Step " + (focus + 1));
    const other = D.step(field, actual.before, brain, mask.value);
    Art.closeup($("closeup"), trip, focus, color(id), other);
    const turn = actual.decision.turn,
      alternate = other.decision.turn;
    set($("actual"), direction(turn));
    set($("branch"), direction(alternate));
    const o = actual.readings,
      touch = o[3] + o[4];
    const words =
      touch === 2
        ? "Both feelers report wood."
        : touch
          ? (o[3] ? "The left" : "The right") + " feeler reports wood."
          : "Neither feeler reports wood.";
    set(
      $("decision"),
      "Step " +
        (focus + 1) +
        " of " +
        name() +
        "’s walk. " +
        words +
        " Gold shows the actual turn. The dashed blue arrow shows what the same brain would do if we changed one signal or set of signals now.",
    );
    $("readings").innerHTML = o
      .map((n, i) =>
        signals(
          namesIn[i],
          n,
          other.readings[i],
          i > 2,
          i === 1 || i === 2 ? 1.4 : 1,
          i === 1 || i === 2,
        ),
      )
      .join("");
    $("units").innerHTML = actual.decision.hidden
      .map((n, i) => signals("Neuron " + (i + 1), n, other.decision.hidden[i]))
      .join("");
    const diff = Math.abs(degrees(turn - alternate));
    const result =
      diff < 0.5
        ? "The turn changes by less than half a degree."
        : "The turn changes by " + diff.toFixed(1) + "°.";
    set(
      $("effect"),
      result +
        " The bars show the current readings. Blue marks show the alternative. The earlier steps are identical.",
    );
    wires();
  }
  let trainingSeed = bean,
    trainingFrame = null,
    trainingInterval = null;
  function drawRound() {
    const { before, after } = trainingFrame;
    Art.display($("early"), before, before.rows.length, {
      scent: false,
      small: true,
      color: color(trainingSeed),
    });
    Art.display($("later"), after, after.rows.length, {
      scent: false,
      small: true,
      color: color(trainingSeed),
    });
  }
  function round(t) {
    const all = data.controllers[trainingSeed].centers;
    const batch = data.fields.pocket;
    const brain = D.compile(all[t]);
    const before = D.run(batch[18], D.compile(all[0]));
    const runs = batch.map((w) => D.run(w, brain));
    const after = runs[18];
    trainingFrame = { before, after };
    $("round").value = t;
    set($("epoch"), "Round " + t);
    set($("roundCaption"), names(trainingSeed) + " · Round " + t);
    set($("earlyText"), "Walks straight. No meal.");
    set(
      $("laterText"),
      after.arrived
        ? "Gets the berry in " + after.arrived + " steps."
        : "No meal in 120 steps.",
    );
    set(
      $("explain"),
      "In 24 test clearings with two short logs, this version reaches " +
        runs.filter((r) => r.arrived).length +
        " of 24 berries.",
    );
    drawRound();
  }
  function stopTraining() {
    clearInterval(trainingInterval);
    trainingInterval = null;
    set($("learn"), "Watch training");
  }
  function startTraining() {
    if (trainingInterval) return stopTraining();
    pause();
    let i = +$("round").value;
    if (i === 100) i = 0;
    round(i);
    set($("learn"), "Pause training");
    trainingInterval = setInterval(() => {
      if (document.hidden) return;
      i++;
      round(i);
      if (i === 100) stopTraining();
    }, 115);
  }
  function setTrainee(seed) {
    stopTraining();
    trainingSeed = seed;
    list("[data-fit]").forEach((b) =>
      b.setAttribute("aria-pressed", +b.dataset.fit === seed),
    );
    round(+$("round").value);
  }
  function evidence() {
    const s = data.summary,
      tests = s.measurements.mixed;
    const rows = [
      ["Both short", tests.pocket.meals],
      ["Favorite short", s.preferred_short],
      ["Other side short", s.other_short],
      ["No touch", tests.no_touch.meals],
      ["Swap touch tips", tests.swap_whiskers.meals],
    ];
    const box = $("evidenceBars");
    for (const [name, n] of rows) {
      const row = document.createElement("div");
      row.className = "rate";
      row.innerHTML =
        name +
        "<span><i style='width:" +
        (100 * n) / tests.pocket.cases +
        "%'></i></span><b>" +
        n.toLocaleString("en-US") +
        "</b>";
      box.append(row);
    }
  }
  function paintStatic() {
    for (const b of list("#animals button"))
      Art.portrait(b.querySelector("canvas"), color(+b.dataset.brain));
    if (trainingFrame) drawRound();
    if (trip) {
      paint();
      inspect(focus);
    }
  }
  function initialize(raw) {
    data = raw;
    read();
    fill($("sense"), Object.entries(modes));
    fill(
      $("mask"),
      Object.entries({
        intact: "Restore all senses",
        no_touch: "Hide all touch",
        no_whiskers: "Hide feeler contact",
        no_bump: "Hide the last bump",
        no_smell: "Hide smell",
        swap_smell: "Swap the scent tips",
        swap_whiskers: "Swap the touch tips",
        no_recurrence: "Hide previous values",
      }),
    );
    $("mask").value = "no_touch";
    fill($("world"), Object.entries(keys));
    fill(
      $("place"),
      data.fields.pocket.map((_, i) => [i + 1, "Clearing " + (i + 1)]),
    );
    fill(
      $("brain"),
      [bean, fig, ...data.brains.slice(2)].map((v) => [
        v,
        names(v) + " · " + v,
      ]),
    );
    list("#choose button").forEach((btn) => {
      const k = btn.dataset.layout;
      btn.innerHTML =
        '<svg viewBox="0 0 62 34" aria-hidden="true" fill="none" stroke="#865330" stroke-width="5.5" stroke-linecap="round"><path d="M' +
        (k === "lower" ? 4 : 21) +
        " 5H54V29H" +
        (k === "upper" ? 4 : 21) +
        '"/><circle cx="34" cy="17" r="4" fill="#eb992e" stroke="#795123" stroke-width="1.5"/></svg>' +
        btn.textContent;
      btn.onclick = () => {
        clearEdits();
        world = k;
        restart();
      };
    });
    list("#animals button").forEach(
      (btn) =>
        (btn.onclick = () => {
          id = +btn.dataset.brain;
          restart();
        }),
    );
    list("[data-fit]").forEach(
      (btn) => (btn.onclick = () => setTrainee(+btn.dataset.fit)),
    );
    $("play").onclick = play;
    $("time").oninput = (e) => jump(+e.target.value);
    $("prev").onclick = () => jump(Math.ceil(t) - 1);
    $("next").onclick = () => jump(Math.floor(t) + 1);
    $("scent").onchange = paint;
    $("world").onchange = (e) => {
      clearEdits();
      world = e.target.value;
      restart();
    };
    $("sense").onchange = (e) => {
      mode = e.target.value;
      restart();
    };
    $("brain").onchange = (e) => {
      id = +e.target.value;
      restart();
    };
    $("ground").onchange = (e) => {
      training = e.target.value;
      restart();
    };
    $("place").onchange = (e) => {
      place = +e.target.value - 1;
      clearEdits();
      restart();
    };
    $("undo").onclick = () => {
      const prev = undo.pop();
      if (!prev) return;
      logs = prev.logs;
      pinned = prev.pinned;
      tool(false);
      restart();
    };
    $("draw").onclick = () => {
      pause();
      tool(!drawing);
      if (drawing) center();
    };
    $("reset").onclick = () => {
      clearEdits();
      place = 18;
      mode = "intact";
      training = "mixed";
      world = "pocket";
      id = bean;
      $("scent").checked = true;
      $("mask").value = "no_touch";
      restart();
    };
    $("copy").onclick = async () => {
      jump(Math.round(t));
      const url = link();
      try {
        await navigator.clipboard.writeText(url);
        set($("copy"), "Copied");
        setTimeout(() => set($("copy"), "Copy link"), 1700);
      } catch {
        note(url);
      }
    };
    $("choice").oninput = (e) => inspect(+e.target.value - 1);
    $("atContact").onclick = () => inspect(Math.max(0, first - 1));
    $("atTime").onclick = () => {
      pause();
      inspect(Math.max(0, Math.round(t) - 1));
    };
    $("mask").onchange = () => inspect(focus);
    $("whole").onclick = () => {
      mode = $("mask").value;
      restart();
    };
    $("round").oninput = (e) => {
      stopTraining();
      round(+e.target.value);
    };
    $("learn").onclick = startTraining;
    document.querySelector("#evidence a[href='#adjust']").onclick = () => {
      $("adjust").open = true;
    };
    $("loading").hidden = true;
    $("app").hidden = false;
    gestures();
    evidence();
    roll(true);
    setTrainee(bean);
    paintStatic();
    const observer = new ResizeObserver(paintStatic);
    observer.observe(stage);
    observer.observe($("closeup"));
    document.fonts.ready.then(paintStatic);
    const visibility = new IntersectionObserver((entries) => {
      for (const row of entries)
        if (!row.isIntersecting) {
          if (row.target === stage) pause();
          else stopTraining();
        }
    });
    visibility.observe(stage);
    visibility.observe($("training"));
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        pause();
        stopTraining();
      }
    });
    if (location.hash.length > 1) {
      const node = $(location.hash.slice(1));
      if (node) {
        if (node.tagName === "DETAILS") node.open = true;
        node.scrollIntoView({ block: "start" });
      }
    }
  }
  fetch("detours.json")
    .then((r) => {
      if (!r.ok) throw Error("Network weights are missing");
      return r.json();
    })
    .then(initialize)
    .catch((e) => {
      $("loading").hidden = false;
      set(
        $("loading"),
        "Couldn’t load the clearing. Please reload. " + e.message,
      );
      console.error(e);
    });
})();

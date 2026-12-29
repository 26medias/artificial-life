"use strict";
(() => {
  const W = LivingWorld,
    A = VivariumArt,
    $ = (id) => document.getElementById(id),
    all = (q) => Array.from(document.querySelectorAll(q));
  const worker = new Worker("vivarium-worker.js");
  const board = $("habitat"),
    main = $("main");
  const tools = {
    inspect:
      "Select a creature to see what it senses. Choose Visit to enter its world.",
    visit:
      "Steer the diamond by tapping, dragging or using the arrow keys. Touch a creature to interact.",
    plant:
      "Tap the habitat to add a safe meal. It can drift away before anyone reaches it.",
    introduce:
      "Tap to add a new founder with empty memories. At most sixteen residents can live here.",
  };
  const source = new URLSearchParams(location.search);
  const positive = (x) => /^\d+$/.test(x) && +x <= 0xffffffff;
  const family = ["leave", "swap", "rich", "stop"].includes(
    source.get("family"),
  )
    ? source.get("family")
    : null;
  const seed =
    !family && positive(source.get("seed")) ? +source.get("seed") : 31415;
  const policy =
    !family && W.policies.includes(+source.get("brain"))
      ? +source.get("brain")
      : W.policies[0];
  let visible = false,
    playing = !family && source.get("paused") !== "1",
    rate = family ? 4 : 1,
    focus = 1,
    tool = "inspect",
    tab = "memory",
    layer = "habitat",
    zoom = false;
  let current = null,
    control = null,
    origin = null,
    old = null,
    previousControl = null;
  let pending = false,
    loading = true,
    at = 0,
    due = 0,
    updated = 0,
    lastRendered = 0,
    dirty = true,
    wasPlaying = false;
  let timer = null,
    filter = false,
    moving = false,
    drag = 0;
  const interval = () => 300 / rate;
  const selected = () => current?.bodies.find((b) => b.id === focus);
  const el = (tag, value, css) => {
    const e = document.createElement(tag);
    if (value !== undefined) e.textContent = value;
    if (css) e.className = css;
    return e;
  };
  function set(id, value) {
    const e = $(id);
    if (e.textContent !== String(value)) e.textContent = value;
  }
  function pressed(e, value) {
    e.setAttribute("aria-pressed", String(value));
  }
  function selectButtons(group, value) {
    for (const b of all("[data-" + group + "]"))
      pressed(b, b.dataset[group] === String(value));
  }
  function toast(message) {
    clearTimeout(timer);
    set("toast", message);
    $("toast").hidden = false;
    timer = setTimeout(() => ($("toast").hidden = true), 2900);
  }
  function send(op, rest = {}) {
    if (loading && op !== "new" && op !== "load") return;
    worker.postMessage({ op, ...rest });
  }
  function edit(type, rest = {}) {
    send("edit", { action: { type, ...rest } });
  }
  function busy(flag) {
    loading = flag;
    main.inert = flag;
    main.setAttribute("aria-busy", String(flag));
    $("waiting").hidden = !flag;
    for (const id of ["new", "save", "open"]) $(id).disabled = flag;
  }
  function transport() {
    $("pauseIcon").setAttribute("href", playing ? "#i-pause" : "#i-play");
    $("pause").querySelector("span").textContent = playing ? "Pause" : "Play";
    set("status", playing ? "Live" : "Paused");
    $("status").classList.toggle("paused", !playing);
    selectButtons("rate", rate);
  }
  function play(value) {
    playing = value;
    due = performance.now() + interval();
    at = 0;
    dirty = true;
    transport();
  }
  function step() {
    if (loading || pending) return;
    pending = true;
    send("step");
  }
  function fresh(op, data) {
    busy(true);
    send(op, data);
  }
  function viewMode() {
    board.classList.toggle("visiting", tool === "visit");
    $("guest").hidden = tool !== "visit";
    set("hint", tools[tool]);
    selectButtons("tool", tool);
    pressed($("zoom"), zoom);
    selectButtons("layer", layer);
    $("layerHelp").hidden = layer === "habitat";
    set(
      "layerHelp",
      layer === "lineage"
        ? "Colors follow founding families. The creatures cannot see these marks."
        : "Brighter rays carried more weight in the last movement decision. Each dot marks the first surface seen before it moved.",
    );
    selectButtons("tab", tab);
    for (const k of ["memory", "family", "signals"]) $(k).hidden = tab !== k;
    dirty = true;
  }
  function chooseTool(k) {
    const crossing = (k === "visit") !== (tool === "visit");
    tool = k;
    if (crossing) edit("visitor", { on: k === "visit" });
    if (k === "visit") {
      zoom = false;
      board.focus({ preventScroll: true });
    }
    viewMode();
  }

  function pick(id) {
    focus = id;
    dirty = true;
    $("picker").hidden = true;
    $("identity").hidden = false;
    profile();
    updated = 0;
  }
  function cycle(by) {
    if (!current.bodies.length) return;
    const i = current.bodies.findIndex((b) => b.id === focus);
    pick(
      current.bodies[(i + by + current.bodies.length) % current.bodies.length]
        .id,
    );
  }
  function chip(index, safe = true) {
    const s = el("i", undefined, "symbol");
    s.style.setProperty("--dot", A.pigment(index, safe));
    return s;
  }
  function profile() {
    const b = selected();
    $("nobody").hidden = !!b;
    $("profile").hidden = !b;
    $("prev").disabled = $("next").disabled = !b;
    if (!b) return;
    set("identity", "Creature #" + b.id);
    const marker = chip(-1);
    marker.style.setProperty("--dot", A.family(b.family));
    $("kin").replaceChildren(
      marker,
      " Family " + b.family + " · Gen " + b.generation,
    );
    set(
      "age",
      b.age +
        " steps · " +
        b.children +
        (b.children === 1 ? " child" : " children"),
    );
    for (const [id, v, max] of [
      ["energy", b.energy, 24],
      ["health", b.integrity, 28],
    ]) {
      $(id).value = v;
      set(id + "Text", v + "/" + max);
    }
    A.detail($("detail"), b, micaWorld() && b.family === 1);
    if (tab === "memory") {
      const rows = b.book.slice(0, 4).map(({ index, effect }) => {
        const row = el("div", undefined, "memoryRow");
        const desc = effect[1]
          ? effect[0]
            ? "Meal + injury"
            : "Injury"
          : "Meal";
        row.append(
          chip(index, !effect[1]),
          el("span", A.names[index] ?? "Mixed touch"),
          el("span", desc, effect[1] ? "hurt" : ""),
        );
        return row;
      });
      $("records").replaceChildren(...rows);
      set(
        "memoryHelp",
        !b.book.length
          ? "No contact recorded yet. A newborn starts with an empty memory."
          : (b.book.length > 4
              ? "Four newest of " + b.book.length + " associations. "
              : "Newest association first. ") +
              (current.recall
                ? "A similar touch can overwrite an old one."
                : "Recall is off. New touches are still recorded."),
      );
    } else if (tab === "family") {
      set(
        "parent",
        b.parent
          ? "Parent #" +
              b.parent +
              " · " +
              b.changes +
              " connections changed at birth."
          : "Founder · no parent in this world.",
      );
      $("matrix").replaceChildren(
        ...b.connections.map((v, i) => {
          const s = el("span", v === 0 ? "0" : v.toFixed(2));
          s.style.backgroundColor = v
            ? (v < 0 ? "rgba(210,103,50," : "rgba(34,152,126,") +
              Math.min(0.6, 0.12 + Math.abs(v)) +
              ")"
            : "#dfe7dc";
          s.title =
            "Input " +
            ((i % 6) + 1) +
            " → channel " +
            (1 + Math.floor(i / 6)) +
            " · " +
            v.toFixed(4);
          return s;
        }),
      );
      set(
        "heritage",
        "Each of six light readings can affect three memory inputs. Newborns inherit these weights.",
      );
    } else {
      $("levels").replaceChildren(
        ...b.pool.map((v, i) => {
          const row = el("div"),
            bar = el("i");
          bar.style.height = v * 30 + 1 + "px";
          row.append((v * 100).toFixed(0) + "%", bar);
          row.title = "Signal " + (i + 1);
          return row;
        }),
      );
    }
  }

  function legend() {
    $("legend").replaceChildren(
      ...current.safe.map((safe, i) => {
        const label = el("div"),
          icon = el("canvas");
        icon.setAttribute("aria-label", A.names[i]);
        label.append(icon, A.names[i]);
        return label;
      }),
    );
    all("#legend canvas").forEach((c, i) => A.key(c, i, current.safe[i]));
    A.key($("safeIcon"), 0, true);
    A.key($("riskIcon"), 0, false);
  }
  function compare() {
    main.classList.toggle("branched", !!control);
    for (const id of [
      "branchTip",
      "branchButtons",
      "reference",
      "editedLabel",
      "compare",
    ])
      $(id).hidden = !control;
    $("fork").hidden = !!control;
    $("zoom").disabled = !!control;
    if (!control) return;
    set(
      "branchTip",
      "Forked at step " +
        origin.tick +
        ". Both copies use the same random draws. Your changes affect the right side.",
    );
    set("referenceCount", control.now.living + " alive");
    set("editedCount", current.now.living + " alive");
    $("differences").replaceChildren(
      ...[control, current].map((s, i) => {
        const row = el("tr"),
          n = s.now;
        for (const v of [
          i ? "Yours" : "Unchanged",
          n.living,
          n.births - origin.births,
          n.deaths - origin.deaths,
          n.injuries - origin.injuries,
          Object.keys(n.families).length,
        ])
          row.append(el("td", v));
        return row;
      }),
    );
  }
  function journal() {
    const entries = current.log
      .filter((x) => !filter || x.kind === "visitor")
      .slice(0, 5);
    $("log").replaceChildren(
      ...entries.map((row) => {
        const li = el("li");
        li.dataset.kind = row.kind;
        li.append(el("span", "Step " + row.tick), row.message);
        return li;
      }),
    );
    if (!entries.length) $("log").append(el("li", "No recent visitor events."));
  }
  const micaWorld = () => current.seed === 31415 && current.policy === 197011;
  function update() {
    if (!current) return;
    compare();
    const n = current.now;
    const following = micaWorld();
    $("familyCount").hidden = !following;
    if (following) {
      const count = n.families[1] ?? 0;
      const comparison = control
        ? "Unchanged " + (control.now.families[1] ?? 0) + " · Yours " + count
        : count + " alive";
      set(
        "familyCount",
        (layer === "lineage"
          ? "Mica’s family · "
          : "Mica’s family (peach faces) · ") +
          comparison +
          (family && control && !playing && n.tick === 32
            ? " · Press Play to run both ponds to step 160."
            : family && control && !playing && n.tick === 160
              ? " · Press Play to continue or Retry to try a different change."
              : ""),
      );
    }
    set("tick", "Step " + n.tick.toLocaleString("en-US"));
    set("count", n.living);
    set("families", Object.keys(n.families).length);
    set("generation", n.generation);
    $("empty").hidden = !!n.living;
    $("supply").value = current.supply;
    set("supplyValue", ["Off", "Sparse", "Standard", "Rich"][current.supply]);
    for (const id of ["mutation", "recall", "reversed"])
      $(id).checked = current[id];
    selectButtons("mode", current.visitor.mode);
    selectButtons("coat", current.visitor.appearance);
    set(
      "contact",
      !current.visitor.ready
        ? "Move clear to make another contact."
        : n.guestMeals + " fed · " + n.guestInjuries + " stung",
    );
    set(
      "provenance",
      "Seed " +
        current.seed +
        " · Brain " +
        current.policy +
        " · " +
        n.births +
        " births · " +
        n.deaths +
        " deaths",
    );
    set(
      "fromStep",
      "Step " + current.history[Math.max(0, current.history.length - 100)].tick,
    );
    A.history($("history"), current);
    journal();
    profile();
    updated = performance.now();
  }

  function download(data) {
    const url = URL.createObjectURL(
      new Blob([data.file], { type: "application/json" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = data.name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  let snapshot = null,
    sequence = 0;
  const headings = [
    "Stay",
    "Right",
    "Down right",
    "Down",
    "Down left",
    "Left",
    "Up left",
    "Up",
    "Up right",
  ];
  const arrows = ["•", "→", "↘", "↓", "↙", "←", "↖", "↑", "↗"];
  const percent = (p, digits = 1) => {
    const x = 100 * p,
      n = 10 ** -digits;
    if (x === 0 || x === 100) return x + "%";
    if (x < n) return "<" + n + "%";
    if (x > 100 - n) return ">" + (100 - n) + "%";
    return x.toFixed(digits) + "%";
  };
  function compass(id, result) {
    const { probabilities, action } = result;
    const items = [6, 7, 8, 5, 0, 1, 4, 3, 2].map((i) => {
      const cell = el("div", undefined, i === action ? "chosen" : "");
      const p = probabilities[i];
      cell.style.setProperty("--mass", String(0.55 * Math.sqrt(p)));
      const label =
        headings[i] + ", " + percent(p, 3) + (action === i ? ", chosen" : "");
      cell.title = label;
      cell.setAttribute("aria-label", label);
      cell.setAttribute("role", "img");
      cell.append(el("b", arrows[i]), el("span", percent(p, 0)));
      return cell;
    });
    $(id + "Moves").replaceChildren(...items);
    set(id + "Move", arrows[action] + " " + headings[action]);
  }
  const changes = {
    scene: [
      "Hide the visitor",
      "Remove the visitor from this image and reveal any surfaces behind it. Earlier views and contacts stay the same.",
    ],
    repaint: [
      "Switch the visitor’s color",
      "Show the other coating from the exact same position. Keep the creature’s history and the visitor’s last effect.",
    ],
    recall: [
      "Block recall",
      "Keep all the memories. Stop reading their effects for this choice, including any new contact.",
    ],
    inherited: [
      "Silence inherited weights",
      "Set all 18 inherited optical weights to zero. Keep the creature’s own experiences.",
    ],
    full: [
      "Refill both reserves",
      "Make energy and integrity read full this step. Earlier injuries and meals still count in memory.",
    ],
    signals: [
      "Reset internal signals",
      "Set the four regulatory concentrations to newborn levels before the brain updates them. Keep its recent history.",
    ],
    still: [
      "Hold the scene still",
      "Replace the three previous images with the current view. Everything else in memory stays the same.",
    ],
  };
  function displayMove() {
    const key = $("change").value;
    const { record, result } = snapshot;
    const changed = result.tests[key];
    set(
      "changeHelp",
      key === "recall" && record.options.blockRecall
        ? "Let the creature read its stored associations for this decision. The world still has recall switched off."
        : changes[key][1],
    );
    compass("altered", changed);
    const same = result.factual.action === changed.action;
    const message =
      changed.variation === 0
        ? "All nine probabilities are unchanged."
        : (same ? "Same move this time. " : "Different move this time. ") +
          "The choices differ on " +
          percent(changed.changed) +
          " of shared draws.";
    const evidence =
      changed.rays === undefined
        ? ""
        : changed.rays === 0
          ? "The visitor is out of sight. "
          : changed.rays + " of 64 rays changed. ";
    set("moveEffect", evidence + message);
  }
  function showMove(data) {
    if (!$("probeDialog").open || sequence !== data.sequence) return;
    snapshot = data;
    const { record, result } = data;
    set(
      "probeStatus",
      "Creature #" +
        data.id +
        " · Step " +
        data.tick +
        " → " +
        (data.tick + 1) +
        (control ? " · Your branch" : ""),
    );
    const active = Object.keys(changes).filter((k) => result.tests[k]);
    $("change").replaceChildren(
      ...active.map(
        (k) =>
          new Option(
            k === "recall" && record.options.blockRecall
              ? "Restore recall"
              : changes[k][0],
            k,
          ),
      ),
    );
    // Lead with the visitor when present. Otherwise choose the widest
    // distribution change at this moment and leave every control available.
    $("change").value = result.tests.scene
      ? "scene"
      : active.reduce((a, b) =>
          result.tests[b].variation > result.tests[a].variation ? b : a,
        );
    compass("real", result.factual);
    displayMove();
    $("probeBody").hidden = false;
  }
  $("probe").onclick = () => {
    if (!selected()) return;
    play(false);
    wasPlaying = false;
    snapshot = null;
    $("probeBody").hidden = true;
    set("probeStatus", "Reading the creature’s senses…");
    set("probeSaved", "");
    $("probeDialog").showModal();
    send("probe", { id: focus, sequence: ++sequence });
  };
  $("change").onchange = displayMove;
  $("exportDecision").onclick = () => {
    download({
      file: JSON.stringify(snapshot.record),
      name:
        "decision-" + snapshot.record.policy + "-" + snapshot.tick + ".json",
    });
    const kit = el("a", "creature kit");
    kit.href = "https://26medias.github.io/artificial-life/creature-kit.zip";
    $("probeSaved").replaceChildren(
      "Decision saved. Use the ",
      kit,
      " to replay it offline.",
    );
  };
  $("takeStep").onclick = () => {
    $("probeDialog").close("confirmed");
    step();
  };
  function error(message) {
    busy(false);
    play(false);
    pending = false;
    if (current) {
      toast(message);
      update();
    } else {
      set("waiting", message);
      $("waiting").hidden = false;
      for (const name of ["save", "pause", "step", "fork"])
        $(name).disabled = true;
    }
  }
  worker.onerror = () =>
    error(
      "Could not start the simulator. Open this page through a web server.",
    );
  worker.onmessage = ({ data }) => {
    const { op } = data;
    if (op === "save") {
      download(data);
      toast(control ? "Saved both worlds and the fork." : "World saved.");
      return;
    }
    if (op === "probe") {
      showMove(data);
      return;
    }
    if (op === "error") {
      if (data.request === "probe") {
        set("probeStatus", data.message);
        return;
      }
      if (data.request === "edit") {
        toast(data.message);
        return;
      }
      error(data.message);
      return;
    }
    if (op === "step") pending = false;
    if (loading && op !== "new" && op !== "load") return;
    const prior = current,
      was = selected();
    if (op === "step") {
      at = performance.now();
      old = current;
      previousControl = control;
    } else if (op !== "edit") {
      old = null;
      previousControl = null;
      at = 0;
    }
    current = data.current;
    control = data.control;
    origin = data.origin;
    if (
      op === "step" &&
      family &&
      micaWorld() &&
      origin?.tick === 32 &&
      current.tick === 160
    )
      play(false);
    if (op === "new" || op === "load" || op === "finish") {
      busy(false);
      pending = false;
      for (const name of ["save", "pause", "step", "fork"])
        $(name).disabled = false;
      if (op !== "finish") {
        focus = current.bodies[0]?.id ?? null;
        zoom = false;
        layer = "habitat";
        tab = "memory";
        filter = false;
        pressed($("filter"), false);
      }
      tool = current.visitor.active ? "visit" : "inspect";
      $("picker").hidden = true;
      $("identity").hidden = false;
      play(
        op === "new"
          ? !prior
            ? playing
            : true
          : op === "finish"
            ? playing
            : false,
      );
      if (op === "load")
        toast("Restored at step " + current.tick + ". Press Play to continue.");
      if (op !== "finish") {
        const url = new URL(location.href);
        url.searchParams.set("seed", current.seed);
        url.searchParams.set("brain", current.policy);
        url.searchParams.delete("paused");
        if (prior || op !== "new") url.searchParams.delete("family");
        history.replaceState(null, "", url);
      }
      viewMode();
    }
    if (control || !current.bodies.length) zoom = false;
    pressed($("zoom"), zoom);
    if (!selected()) {
      const next =
        current.bodies.find((b) => b.parent === focus) ??
        current.bodies.find((b) => b.family === was?.family) ??
        current.bodies[0];
      focus = next?.id ?? null;
      if (!focus) zoom = false;
      if (was && focus && op === "step" && zoom)
        toast("#" + was.id + " died. Following #" + focus + ".");
    }
    if (op === "edit" && current.now.introduced > prior.now.introduced)
      focus = Math.max(...current.bodies.map((b) => b.id));
    if (
      op === "step" &&
      current.visitor.active &&
      (current.now.guestInjuries !== prior.now.guestInjuries ||
        current.now.guestMeals !== prior.now.guestMeals)
    ) {
      const touch = current.log.find((e) => e.kind === "visitor");
      if (touch) toast(touch.message);
    }
    if (op === "fork") {
      play(false);
      viewMode();
      toast("Edit your copy, then press Play.");
    }
    if (op === "edit" && current.reversed !== prior.reversed)
      toast(
        current.reversed
          ? "The spikes changed. The creatures see the same light."
          : "Original food effects restored.",
      );
    if (
      !prior ||
      prior.reversed !== current.reversed ||
      prior.seed !== current.seed ||
      op === "load"
    )
      legend();
    if (op !== "step" || !playing || performance.now() - updated > 100)
      update();
    dirty = true;
  };

  function draw(now) {
    if (!document.hidden && visible && current && !loading) {
      if (playing && !pending && now >= due) {
        due = now + interval();
        step();
      }
      if (dirty || (playing && now - lastRendered >= 22)) {
        const fraction =
          playing && at ? Math.min(1, (now - at) / interval()) : 1;
        const opts = {
          highlight: micaWorld() ? 1 : null,
          time: now,
          fraction: Math.max(0, fraction),
          id: focus,
          layer,
          zoom,
          paused: !playing,
        };
        A.scene(board, current, old, opts);
        if (control)
          A.scene($("control"), control, previousControl, {
            ...opts,
            id: null,
            layer: layer === "attention" ? "habitat" : layer,
            zoom: false,
          });
        lastRendered = now;
        dirty = false;
      }
    }
    requestAnimationFrame(draw);
  }
  function locate(ev) {
    const where = A.worldPoint(board, ev);
    if (!where || !current) return;
    if (tool === "visit") {
      edit("target", where);
      return;
    }
    if (tool !== "inspect") {
      edit(tool, where);
      return;
    }
    if (!current.bodies.length) return;
    const distance = (b) =>
      W.delta(b.x - where.x) ** 2 + W.delta(b.y - where.y) ** 2;
    const near = current.bodies.reduce((a, b) =>
      distance(a) < distance(b) ? a : b,
    );
    pick(near.id);
  }
  board.addEventListener("pointerdown", (ev) => {
    if (!ev.isPrimary || ev.button !== 0 || !current) return;
    if (tool === "visit") {
      moving = true;
      board.setPointerCapture(ev.pointerId);
      locate(ev);
    }
  });
  board.addEventListener("pointermove", (ev) => {
    if (
      moving &&
      tool === "visit" &&
      ev.isPrimary &&
      performance.now() - drag > 40
    ) {
      drag = performance.now();
      locate(ev);
    }
  });
  board.addEventListener("pointerup", (ev) => {
    if (moving) {
      moving = false;
      locate(ev);
    }
  });
  board.addEventListener("pointercancel", () => {
    moving = false;
  });
  board.addEventListener("click", (ev) => {
    if (tool !== "visit") locate(ev);
  });
  board.addEventListener("keydown", (ev) => {
    const d = {
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      w: [0, -1],
      s: [0, 1],
      a: [-1, 0],
      d: [1, 0],
    }[ev.key];
    if (d) {
      ev.preventDefault();
      if (tool === "visit") {
        const p = current.visitor.to ?? current.visitor;
        edit("target", {
          x: W.wrap(p.x + d[0] * 0.28),
          y: W.wrap(p.y + d[1] * 0.28),
        });
      } else cycle(d[0] + d[1]);
    }
    if (ev.key === " ") {
      ev.preventDefault();
      play(!playing);
    }
    if (ev.key === "Escape") chooseTool("inspect");
  });
  $("pause").onclick = () => {
    play(!playing);
    update();
  };
  $("step").onclick = () => {
    play(false);
    step();
  };
  for (const b of all("[data-rate]"))
    b.onclick = () => {
      rate = Number(b.dataset.rate);
      transport();
      due = 0;
    };
  for (const b of all("[data-tool]"))
    b.onclick = () => chooseTool(b.dataset.tool);
  for (const b of all("[data-coat]"))
    b.onclick = () => edit("appearance", { index: Number(b.dataset.coat) });
  for (const b of all("[data-mode]"))
    b.onclick = () => edit("mode", { mode: b.dataset.mode });
  for (const id of ["mutation", "recall", "reversed"])
    $(id).onchange = () => edit(id, { on: $(id).checked });
  $("supply").oninput = () =>
    edit("supply", { level: Number($("supply").value) });
  for (const b of all("[data-layer]"))
    b.onclick = () => {
      layer = b.dataset.layer;
      viewMode();
      update();
    };
  for (const b of all("[data-tab]"))
    b.onclick = () => {
      tab = b.dataset.tab;
      viewMode();
      profile();
    };
  $("zoom").onclick = () => {
    if (selected()) {
      zoom = !zoom;
      viewMode();
    }
  };
  $("prev").onclick = () => cycle(-1);
  $("next").onclick = () => cycle(1);
  $("identity").onclick = () => {
    const picker = $("picker");
    picker.replaceChildren(
      ...current.bodies.map(
        (b) => new Option("Creature #" + b.id, b.id, false, b.id === focus),
      ),
    );
    $("identity").hidden = true;
    picker.hidden = false;
    picker.focus();
    try {
      picker.showPicker();
    } catch {
      /* Native select remains available. */
    }
  };
  $("picker").onchange = () => pick(Number($("picker").value));
  $("picker").onblur = () => {
    $("picker").hidden = true;
    $("identity").hidden = false;
  };
  $("filter").onclick = () => {
    filter = !filter;
    pressed($("filter"), filter);
    journal();
  };
  $("fork").onclick = () => {
    play(false);
    send("fork");
  };
  function dialog(id) {
    wasPlaying = playing;
    play(false);
    $(id).showModal();
  }
  for (const e of all("dialog"))
    e.addEventListener("close", () => {
      if (e.returnValue !== "confirmed") play(wasPlaying);
      e.returnValue = "";
    });
  $("choose").onclick = () => dialog("keepDialog");
  for (const b of all("[data-finish]"))
    b.onclick = () => {
      if ($("keepDialog").open) $("keepDialog").close("confirmed");
      play(false);
      send("finish", { choice: b.dataset.finish });
    };
  $("help").onclick = () => dialog("guideDialog");
  for (const b of all(".close")) b.onclick = () => b.closest("dialog").close();
  for (const id of W.policies)
    $("newPolicy").append(
      new Option(String(id) + (id === 197011 ? " · development" : ""), id),
    );
  $("new").onclick = () => {
    $("newSeed").value = Math.floor(Math.random() * 1e7);
    $("newPolicy").value = current?.policy ?? policy;
    dialog("newDialog");
  };
  $("newForm").onsubmit = (ev) => {
    ev.preventDefault();
    $("newDialog").close("confirmed");
    fresh("new", {
      policy: Number($("newPolicy").value),
      seed: Number($("newSeed").value),
    });
  };
  $("save").onclick = () => send("save");
  $("open").onclick = () => $("file").click();
  $("file").onchange = async () => {
    const file = $("file").files[0];
    $("file").value = "";
    if (!file) return;
    if (file.size > 8000000) {
      toast("Choose a vivarium save smaller than 8 MB.");
      return;
    }
    try {
      play(false);
      fresh("load", { file: await file.text() });
    } catch {
      error("Could not read this world.");
    }
  };
  new ResizeObserver(() => {
    dirty = true;
    if (current) {
      update();
      legend();
    }
  }).observe(board);
  document.addEventListener("visibilitychange", () => {
    due = 0;
    dirty = true;
  });
  viewMode();
  transport();
  // Keep a fresh population at step zero while a visitor watches the tree.
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    due = 0;
    dirty = true;
  }).observe(board);
  if (!location.hash && (source.has("seed") || source.has("brain") || family))
    main.scrollIntoView();
  fresh("new", { seed, policy, family });
  requestAnimationFrame(draw);
})();

"use strict";
(() => {
  const F = FlockWorld,
    V = FlockView;
  const $ = (id) => document.getElementById(id);
  const all = (q) => [...document.querySelectorAll(q)];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const params = new URLSearchParams(location.search);
  const settings = { seed: 1, brain: 175104, vision: "see", pressure: "both" };
  const info = {
    both: "We selected brains that survived hunger and pursuit. There was no reward for flocking.",
    starve:
      "We selected brains for avoiding starvation. Swimmers can expose food by passing over it. Look for tight clusters.",
    capture:
      "We selected brains for avoiding capture. Watch the trails. They can run parallel even when the swimmers spread out.",
  };
  const names = {
    both: "Hunger and pursuit",
    starve: "Hunger",
    capture: "Pursuit",
  };
  const update = (node, text) => {
    if (node.textContent !== text) node.textContent = text;
  };
  const write = (id, text) => update($(id), text);
  const announce = (text) => write("notice", text);
  let data,
    s,
    history = [],
    running = false,
    frame,
    elapsed = 0,
    last,
    rate = 11;
  let focused = false,
    pointer = null;
  let comparison,
    playing = false,
    position = 0;
  let message = null,
    stable = "";
  const live = () => !$("test").open && !$("settings").open;
  function resetDraw() {
    history = [V.capture(s)];
    elapsed = 0;
    last = null;
    report(true);
    draw();
  }
  function tell(title, body, steps = 30) {
    message = { title, body, until: s.tick + steps };
    announce(title + " " + body);
  }
  function status() {
    const current = s.latest;
    if (message && message.until > s.tick) return [message.title, message.body];
    if (focused)
      return [
        "Through one pair of eyes",
        "The center swimmer has 24 lines of sight. Yellow shows other swimmers. Orange shows the hunter. Try hiding the neighbors.",
      ];
    if (s.vision === "mask")
      return [
        "Neighbors are invisible",
        "The swimmers still bump into each other and feel the surface. Show neighbors again and see if they regroup.",
      ];
    if (s.vision === "scramble")
      return [
        "The motion is misleading",
        "The swimmers are still visible, but their eyes report random directions of travel. Try restoring their vision.",
      ];
    if (s.tick < 15)
      return [
        "Finding each other",
        "Watch the pale trails. When many bend the same way, the group is beginning to turn together.",
      ];
    const recently = s.history.slice(-11);
    const score = recently.filter(Boolean).length;
    if (score >= 6)
      return [
        "Moving as a flock",
        "They’re staying close and swimming steadily in the same direction. Hide neighbors and watch what changes.",
      ];
    if (current.close && !current.aligned)
      return [
        "Close, but turning apart",
        "A tight group can circle in place. Look for swimmers next to each other facing different ways.",
      ];
    if (current.aligned && !current.close)
      return [
        "In step, far apart",
        "Many trails run in the same direction. There’s still too much space between neighbors to count as a flock.",
      ];
    if (current.aligned && current.close)
      return [
        "Coming together",
        "They’re close and pointing the same way. Can they keep it up long enough to travel as a group?",
      ];
    return [
      "Going separate ways",
      "The group is spread out. Look for smaller bands of swimmers heading the same way. Try scattering them again.",
    ];
  }
  function report(force = false) {
    for (const key of ["close", "aligned", "moving"]) {
      const el = $(key);
      if (el.hasAttribute("data-met") !== s.latest[key] || force) {
        el.toggleAttribute("data-met", s.latest[key]);
        el.setAttribute(
          "aria-label",
          el.textContent + (s.latest[key] ? " yes" : " no"),
        );
      }
    }
    if (!force && s.tick % 8 !== 0) return;
    const [title, body] = status();
    if (force || stable === title || (message && message.until > s.tick)) {
      write("result", title);
      write("meaning", body);
    }
    stable = title;
    write(
      "activity",
      "14 swimmers" +
        (s.hunter ? " · " + s.catches + " tags" : " · " + names[s.pressure]),
    );
    $("school").setAttribute(
      "aria-label",
      "Fourteen swimmers. " + title + ". " + body,
    );
  }
  function controls() {
    $("recall").hidden = !s.hunter;
    update(
      $("hint").querySelector("span"),
      s.hunter
        ? "Tap to move the hunter. Tags are harmless."
        : "Tap the water to send in a hunter.",
    );
    $("hide").setAttribute("aria-pressed", s.vision !== "see");
    update(
      $("hide").querySelector("span"),
      s.vision === "see"
        ? "Hide neighbors"
        : s.vision === "mask"
          ? "Show neighbors"
          : "Restore sight",
    );
    $("eye").setAttribute("aria-pressed", focused);
    write("eye", focused ? "See the whole group" : "One swimmer’s view");
    for (const button of all("[data-policy]"))
      button.setAttribute("aria-pressed", button.dataset.policy === s.pressure);
    write("learned", info[s.pressure]);
    update($("play").querySelector("span"), running ? "Pause" : "Play");
    $("play")
      .querySelector("use")
      .setAttribute("href", running ? "#icon-pause" : "#icon-play");
  }
  function draw() {
    if (!s || !live()) return;
    // Fix the eye to the latest sensory sample so rays and surfaces coincide.
    const eye = focused
      ? { ...F.sense(s, s.animals[0], true), reach: s.asset.arena.reach }
      : null;
    const at = history.length - 1;
    V.paint(
      $("school"),
      history,
      at && running && !focused ? at - 1 + elapsed : at,
      { eye, pointer },
    );
  }
  function tick() {
    F.step(s);
    history.push(V.capture(s));
    if (history.length > 17) history.shift();
    report();
  }
  function play(on) {
    running = on;
    last = null;
    if (!on) {
      elapsed = 0;
      report(true);
    }
    controls();
    draw();
    schedule();
  }
  function start() {
    s = F.create(data, settings);
    focused = false;
    pointer = null;
    message = null;
    stable = "";
    controls();
    resetDraw();
    schedule();
    const values = new URLSearchParams();
    for (const [key, value] of Object.entries(settings)) values.set(key, value);
    if (!running) values.set("paused", "1");
    const url = new URL(location.href);
    url.search = values.toString();
    historyReplace(url);
  }
  function historyReplace(url) {
    window.history.replaceState(null, "", url);
  }
  function frameLoop(now) {
    const dt = last ? Math.min(0.11, (now - last) / 1000) : 0;
    last = now;
    if (live() && running) {
      elapsed += dt * rate;
      while (elapsed >= 1) {
        tick();
        elapsed--;
      }
      draw();
    } else if ($("test").open && playing) {
      position = Math.min(192, position + dt * 18);
      if (position >= 192) playing = false;
      showPair();
    }
    if (live() ? running : $("test").open && playing)
      frame = requestAnimationFrame(frameLoop);
  }
  function schedule() {
    cancelAnimationFrame(frame);
    last = null;
    if (s && !document.hidden && (live() ? running : $("test").open && playing))
      frame = requestAnimationFrame(frameLoop);
  }
  function release(point) {
    const size = s.asset.arena.side,
      k = focused ? 1.32 : 1;
    const anchor = focused ? s.animals[0] : { x: size / 2, y: size / 2 };
    const [x, y] = point.map((v) => ((v - 0.5) * size) / k);
    F.release(s, anchor.x + x, anchor.y + y);
    tell(
      "A hunter has arrived",
      "It has a brain and eyes of its own. A red flash means a tag. Watch how the swimmers turn near it.",
    );
    controls();
    resetDraw();
  }
  function compare() {
    // Intervene on only the visual channel, from the current living state.
    const branches = ["see", "mask"].map((vision) => F.fork(s, { vision }));
    comparison = branches.map((copy) => {
      const book = [V.capture(copy)];
      for (let i = 0; i < 192; i++) {
        F.step(copy);
        book.push(V.capture(copy));
      }
      return book;
    });
    position = reduced.matches ? 192 : 0;
    playing = !reduced.matches;
    $("test").showModal();
    showPair();
    schedule();
  }
  function showPair() {
    if (!comparison) return;
    const t = Math.floor(position),
      scored = Math.max(0, t - 96);
    const totals = comparison.map((book, i) => {
      V.paint(i ? $("without") : $("with"), book, position, { compact: true });
      const count = book
        .slice(97, t + 1)
        .filter((f) => f.latest.together).length;
      write(
        "count" + i,
        scored
          ? count + " of " + scored + " together"
          : book[t].latest.together
            ? "Flocking now"
            : "Not flocking",
      );
      return count;
    });
    $("moment").value = t;
    write("step", t + " / 192");
    write("run", playing ? "Pause" : t === 192 ? "Replay" : "Play");
    const lead = totals[0] - totals[1];
    write(
      "conclusion",
      t === 192
        ? lead === 0
          ? "Both groups spent the same amount of time flocking on this run."
          : (lead > 0
              ? "The group with sight"
              : "The group with neighbors hidden") +
            " flocked for " +
            Math.abs(lead) +
            " more steps in the second half. Try changing how the brains were trained."
        : scored
          ? "Counting how often the whole group travels together in the last 96 steps."
          : "Watch the pale trails. We give both groups 96 steps to adjust before counting.",
    );
  }
  function openConfiguration() {
    $("brain").value = s.brain;
    $("world").value = s.seed;
    $("vision").value = s.vision;
    $("speed").value = rate;
    $("settings").showModal();
    schedule();
  }
  $("configure").onsubmit = (e) => {
    e.preventDefault();
    settings.brain = +$("brain").value;
    settings.seed = $("world").valueAsNumber;
    settings.vision = $("vision").value;
    rate = +$("speed").value;
    $("settings").close();
    start();
  };
  $("more").onclick = openConfiguration;
  $("compare").onclick = compare;
  $("run").onclick = () => {
    if (position === 192) position = 0;
    playing = !playing;
    showPair();
    schedule();
  };
  $("moment").oninput = () => {
    playing = false;
    position = $("moment").valueAsNumber;
    showPair();
    schedule();
  };
  for (const d of all("dialog")) {
    d.querySelector(".close").onclick = () => d.close();
    d.addEventListener("close", () => {
      playing = false;
      comparison = null;
      draw();
      schedule();
    });
  }
  $("play").onclick = () => play(!running);
  $("restart").onclick = start;
  for (const button of all("[data-policy]"))
    button.onclick = () => {
      settings.pressure = button.dataset.policy;
      start();
      announce("Same starting conditions. " + info[settings.pressure]);
    };
  $("hide").onclick = () => {
    s.vision = s.vision === "see" ? "mask" : "see";
    if (s.vision === "see")
      tell(
        "They can see again",
        "We restored vision without resetting their positions. Watch for short trails merging into a common direction.",
      );
    else
      tell(
        "Neighbors are invisible",
        "The swimmers still sense the surface and any hunter. They can also bump into each other.",
      );
    controls();
    report(true);
    draw();
  };
  $("scatter").onclick = () => {
    F.scatter(s);
    tell(
      "Every swimmer turned",
      "They’re in the same places, pointing in random directions. See whether their next turns bring them back together.",
    );
    resetDraw();
  };
  $("eye").onclick = () => {
    focused = !focused;
    message = null;
    pointer = null;
    report(true);
    controls();
    draw();
  };
  $("recall").onclick = () => {
    s.hunter = null;
    message = null;
    controls();
    resetDraw();
  };
  $("school").onclick = (e) => {
    const r = $("school").getBoundingClientRect();
    pointer = null;
    release([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
  };
  $("school").onkeydown = (e) => {
    const path = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (!Object.hasOwn(path, e.key) && e.key !== "Enter" && e.key !== " ")
      return;
    e.preventDefault();
    pointer ??= [0.5, 0.5];
    if (e.key === "Enter" || e.key === " ") release(pointer);
    else
      pointer = pointer.map((x, i) =>
        Math.max(0.02, Math.min(0.98, x + 0.04 * path[e.key][i])),
      );
    draw();
  };
  $("school").onblur = () => {
    pointer = null;
    draw();
  };
  document.addEventListener("visibilitychange", schedule);
  reduced.addEventListener("change", () => {
    if (s && running && reduced.matches) play(false);
  });
  const observer = new ResizeObserver(() => {
    draw();
    if ($("test").open) showPair();
  });
  observer.observe($("school"));
  observer.observe($("with"));
  async function load() {
    const r = await fetch("flock-weights.json");
    if (!r.ok) throw Error("Network unavailable");
    data = await r.json();
    for (const name of Object.keys(data.brains))
      $("brain").add(
        new Option(
          name +
            (name === "175101"
              ? " · Pilot"
              : name === "175104"
                ? " · Opening"
                : ""),
          name,
        ),
      );
    if (Object.hasOwn(data.brains, params.get("brain")))
      settings.brain = Number(params.get("brain"));
    if (Object.hasOwn(info, params.get("pressure")))
      settings.pressure = params.get("pressure");
    if (["see", "mask", "scramble"].includes(params.get("vision")))
      settings.vision = params.get("vision");
    const seed = Number(params.get("seed"));
    if (Number.isInteger(seed) && seed >= 1 && seed <= 999999)
      settings.seed = seed;
    running = !(reduced.matches || params.get("paused") === "1");
    $("experiment").hidden = false;
    PondArt.paintIcon($("tooth"), "hunter");
    start();
    $("loading").hidden = true;
    $("play").disabled = $("restart").disabled = false;
  }
  load().catch((error) => {
    console.error(error);
    $("experiment").hidden = true;
    write(
      "loading",
      "The brains could not load. Check the connection and reload this page.",
    );
  });
})();

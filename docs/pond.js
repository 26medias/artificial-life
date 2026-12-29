"use strict";
(() => {
  const W = PondWorld,
    A = PondArt,
    L = PondLab;
  const $ = (id) => document.getElementById("pd-" + id);
  const all = (q) => [...document.querySelectorAll(".pond-app " + q)];
  const canvas = $("stage");
  const params = new URLSearchParams(location.search);
  const reduced = matchMedia("(prefers-reduced-motion:reduce)").matches;
  const titles =
    "Pip Moss Dew Fern Bee Miso Reed Dot Kiko Twig Rue Bud Luma Clover Oat Kiwi Maple Rain Sprig Teo Wren Ash Taro Plum Remi".split(
      " ",
    );
  function names(id) {
    const cycle = Math.floor((id - 1) / titles.length);
    return (
      (titles[(id - 1) % titles.length] ?? "Pip") +
      (cycle > 0 ? " " + (cycle + 1) : "")
    );
  }
  const stamp = (tick) =>
    Math.floor(tick / (60 * W.hz)) +
    ":" +
    String(Math.floor(tick / W.hz) % 60).padStart(2, "0");
  const pct = (n) => Math.round(n * 100) + "%";
  const set = (id, v) => {
    const el = $(id);
    if (el.textContent !== v) el.textContent = v;
  };
  const use = (id, glyph) =>
    $(id)
      .querySelector("use")
      .setAttribute("href", "#pd-" + glyph);
  function el(tag, t) {
    const e = document.createElement(tag);
    if (t !== undefined) e.textContent = t;
    return e;
  }
  function button(id, label, glyph) {
    const b = $(id);
    b.querySelector("span").textContent = label;
    b.setAttribute("aria-label", label);
    b.title = label;
    use(id, glyph);
  }
  function icon(kind, id) {
    const c = el("canvas");
    c.setAttribute("aria-hidden", "true");
    A.paintIcon(c, kind, id);
    return c;
  }
  let brain,
    life,
    world,
    frames = [],
    focus = 1,
    tool = "fruit",
    automatic = !reduced && !params.has("still"),
    playing = false;
  let trace = false,
    volume = false,
    sound,
    speed = 1,
    hover = null,
    pressed = false,
    keys = false,
    active = true;
  let previous = 0,
    bank = 0,
    hold = 0,
    draw = true,
    priorFocus = null,
    contactKey = "",
    gone = null;
  let sting = false;
  let chosenCase = null,
    trial = null,
    computing = 0,
    toastTimer,
    restoring = false;
  const selected = () => L.get(world, focus);
  const openModal = () => all("dialog[open]").length > 0;
  const hints = {
    fruit: "Tap the water to drop fruit. Tap a swimmer to follow it.",
    hunter:
      "Tap to send a biter. It aims once, then lunges in a straight line.",
    light: "Touch a swimmer to feed it. Try both compares a meal with a sting.",
    hatch: "Tap the pond to hatch a swimmer with no memories.",
  };
  function toast(text) {
    set("message", text);
    $("message").hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => ($("message").hidden = true), 2400);
  }
  function play(on) {
    playing = !!on;
    previous = performance.now();
    bank = 0;
    draw = true;
    button("toggle", playing ? "Pause" : "Play", playing ? "pause" : "play");
    $("clock").classList.toggle("is-paused", !playing);
    $("clock").querySelector("span").textContent = playing
      ? speed === 1
        ? "Live"
        : speed + "×"
      : "Paused";
  }
  // Short original water and impact sounds, always opt-in.
  function plop(type) {
    if (!volume || !sound || sound.state !== "running" || speed > 2) return;
    const events = {
      bite: [156, 58, 0.31, 0.107],
      sting: [156, 58, 0.31, 0.107],
      eat: [480, 865, 0.15, 0.053],
      gift: [590, 1095, 0.2, 0.059],
      hatch: [395, 945, 0.32, 0.048],
      fruit: [284, 530, 0.13, 0.04],
      arrive: [235, 92, 0.37, 0.047],
      miss: [432, 721, 0.185, 0.048],
    };
    const v = events[type];
    if (!v) return;
    const [start, end, duration, level] = v;
    const osc = sound.createOscillator(),
      amp = sound.createGain(),
      t = sound.currentTime;
    osc.frequency.setValueAtTime(start, t);
    osc.frequency.exponentialRampToValueAtTime(end, t + duration * 0.72);
    amp.gain.setValueAtTime(0.00001, t);
    amp.gain.exponentialRampToValueAtTime(level, t + 0.013);
    amp.gain.exponentialRampToValueAtTime(0.00001, t + duration);
    osc.connect(amp);
    amp.connect(sound.destination);
    osc.start(t);
    osc.stop(t + duration);
  }
  $("audio").onclick = async () => {
    try {
      sound ??= new AudioContext();
      if (!volume) await sound.resume();
      volume = !volume;
      use("audio", volume ? "sound" : "muted");
      const label = volume ? "Mute pond sounds" : "Turn on pond sounds";
      $("audio").title = label;
      $("audio").setAttribute("aria-label", label);
      $("audio").setAttribute("aria-pressed", String(volume));
      if (volume) plop("fruit");
    } catch {
      toast("Audio is unavailable here.");
    }
  };
  function stage(chapter, title, body, beat = 3) {
    set("scene", chapter);
    set("event", title);
    set("storyText", body);
    all(".pd-beats b").forEach((e, j) => e.classList.toggle("on", j < beat));
    document.querySelector(".pd-beats").hidden = beat === 0;
  }
  function tell(b) {
    const s = world,
      t = s.tick,
      h = s.hunter,
      n = names(focus);
    const recent = (filter, seconds) =>
      s.events.findLast((e) => filter(e) && t - e.tick < seconds * W.hz);
    const ours = (kind) => (e) => e.body === focus && e.type === kind;
    const changed = life.forBody(focus);
    const first = focus === 1 && b?.age < 24 * W.hz;
    const paired = changed ?? life.encounters.at(-1);
    $("test").hidden = !paired || !s.recall;
    $("recallOn").hidden = s.recall;
    if (paired) {
      const label =
        paired.target === focus
          ? "Test the memory"
          : "Test " + names(paired.target) + "’s memory";
      const node = $("test").lastChild;
      if (node.textContent.trim() !== label) node.textContent = label;
    }
    if (!b)
      return stage(
        "End of a life",
        "The pond is empty.",
        "Hatch a swimmer to continue in this pond, or restart to meet Pip again.",
        0,
      );
    const known = W.known(b, { material: s.coats.hunter })?.[1];
    const raid = h && h.state !== "leaving" && h.target === focus;
    if (raid) {
      if (!s.recall)
        return stage(
          "Memory is off",
          "A biter is coming.",
          n + " can see it but can’t look up what it did.",
          0,
        );
      if (known)
        return stage(
          "The return",
          "It’s back.",
          n + " has been bitten before. Watch which way " + n + " turns.",
        );
      return stage(
        "First encounter",
        "Here comes a biter.",
        n + " has no memory of those red jaws. Will the biter catch up?",
        2,
      );
    }
    if (gone && t - gone.tick < 4 * W.hz) {
      return stage(
        "A life ended",
        names(gone.body) + " died.",
        cause(gone) + " You’re following " + n + " now.",
        0,
      );
    }
    const visitor = recent(
      (e) => e.type === "gift" || e.type === "sting",
      4.75,
    );
    if (tool === "light" && s.light) {
      if (s.light.sting)
        return stage(
          "Sting once",
          "Your next touch hurts.",
          "The red spikes warn you. A swimmer sees the same glow as before. Change back to Give food to cancel.",
          0,
        );
      const harmful = W.known(b, s.light)?.[1];
      return stage(
        "Your firefly",
        "You’re the light.",
        !s.recall
          ? "Memory is off. Turn it on to let swimmers recall past visits."
          : harmful
            ? n +
              " remembers being stung. Will it keep its distance when you return?"
            : b.help
              ? "Move your light farther away. Will " + n + " follow the glow?"
              : "Drag the glow to give a swimmer food. Try both lets you test two histories.",
        0,
      );
    }
    if (visitor && (tool === "light" || visitor.body === focus)) {
      const v = names(visitor.body),
        bad = visitor.type === "sting";
      return stage(
        "Your firefly",
        bad ? "You stung " + v + "." : "You fed " + v + ".",
        bad
          ? "Your next touch gives food again. Come back and watch how the swimmer responds."
          : s.recall
            ? "Place your light again. Will " + v + " swim toward it?"
            : "The light is gone. Turn memory back on for the next visit.",
        0,
      );
    }
    const bite = recent(ours("bite"), 4.2),
      miss = recent(ours("miss"), 5.25);
    if (bite && (!miss || miss.tick < bite.tick)) {
      if (!s.recall)
        return stage(
          "Memory is off",
          n + " got bitten.",
          "Health dropped. New contacts are still stored, but the swimmers can’t use them.",
          0,
        );
      if (!bite.familiar)
        return stage(
          "First bite",
          "That hurt.",
          n +
            " lost health. Now the biter’s appearance is linked to pain. What will happen next time?",
          2,
        );
      return stage(
        "Bitten again",
        "The biter caught " + n + ".",
        "Remembering a bite doesn’t guarantee an escape. Replay this attack to see if the memory changed the path.",
        3,
      );
    }
    if (miss) {
      if (paired?.result.id === miss.id)
        return stage(
          "The return",
          n + " got away.",
          "Did remembering the bite help? Replay this attack with two copies of " +
            n +
            ". Only one will remember.",
        );
      return stage(
        "A close call",
        "The biter missed.",
        known
          ? "A miss alone can’t tell us if remembering helped."
          : "Even a swimmer with no memory of a bite can escape.",
        0,
      );
    }
    const birth = recent((e) => e.type === "hatch" && e.parent === focus, 6.3);
    if (birth)
      return stage(
        "A new generation",
        "Meet " + names(birth.body) + ".",
        n +
          " spent energy to have a baby. The little one inherits swimming traits and starts with empty memories.",
        0,
      );
    const ate = recent(ours("eat"), 3.15);
    if (ate && b.meals === 1)
      return stage(
        "First meal",
        n + " found food.",
        s.recall
          ? "The fruit gave " + n + " energy. Its color is now in memory."
          : "Fruit supplies energy. Memories are switched off.",
        1,
      );
    if (first && known && s.recall && !changed && s.weather && s.attacks === 1)
      return stage(
        "After the bite",
        "One new memory.",
        "The same biter will return. Look for a change in which way Pip swims.",
        2,
      );
    if (ate)
      return stage(
        ate.source === "hand" ? "Your fruit" : "Feeding",
        ate.source === "hand" ? n + " ate your fruit." : n + " had a meal.",
        b.energy > 0.8
          ? "Energy is high. Well-fed adults can have young."
          : n +
              " has eaten " +
              b.meals +
              " times. A meal supplies energy and repairs a little damage.",
        0,
      );
    if (b.age < 6 * W.hz && !b.meals && b.id === 1)
      return stage(
        "First meal",
        "Pip is hungry.",
        "The green fruit can fill Pip up. Will Pip swim straight to it?",
        1,
      );
    if (s.fruit.length) {
      const p = W.nearest(s.fruit, b),
        dp = (p.x - b.x) * b.vx + (p.y - b.y) * b.vy;
      if (dp > 0.012 && W.distance(p, b) > 0.38)
        return stage(
          "Out for food",
          n + " is getting closer.",
          s.bodies.length > 1
            ? "Other swimmers can reach the fruit first. Only one gets to eat."
            : "The fruit is within sight. Watch for a short pause to eat when they touch.",
          0,
        );
    }
    if (b.age < 6 * W.hz && b.parent)
      return stage(
        "A new generation",
        n + " just hatched.",
        names(b.parent) +
          " passed on swimming traits. This baby has to learn about bites for itself.",
        0,
      );
    if (!s.recall)
      return stage(
        "Memory is off",
        n + " can still see.",
        "Swimmers keep recording what touches them. They can’t use those memories to steer until you turn recall back on.",
        0,
      );
    if (b.energy < 0.235)
      return stage(
        "Low energy",
        n + " is hungry.",
        "Try dropping fruit nearby. If the energy bar empties, " +
          n +
          " won’t survive.",
        0,
      );
    if (b.health < 0.365)
      return stage(
        "Recovering",
        n + " is hurt.",
        "Fruit helps a swimmer heal. Another bite could end this life.",
        0,
      );
    if (s.bodies.length > 1)
      return stage(
        "Sharing the pond",
        s.bodies.length + " swimmers now.",
        "Tap another swimmer to see its own memories. Even a parent and child can react differently.",
        0,
      );
    if (paired)
      return stage(
        "Your turn",
        "Change the encounter.",
        "Try the same attack without a bite memory, or send a biter from somewhere new.",
        0,
      );
    if (known)
      return stage(
        "Your turn",
        "Try another encounter.",
        "Send a biter to see how " + n + " reacts after an injury.",
        0,
      );
    return stage(
      "Your turn",
      "Change the pond.",
      "Drop fruit or send a biter. The next contact could change what " +
        n +
        " does.",
      0,
    );
  }

  function cause(e) {
    return e.cause === "age"
      ? "This swimmer reached old age."
      : e.cause === "hunger"
        ? "There was no energy left."
        : e.cause === "sting"
          ? "Your sting took the last of its health."
          : "The bite took the last of its health.";
  }
  function contacts(b) {
    const kinds = [
      ["fruit", "apple", "Fruit"],
      ["hunter", "hunter", "Biter"],
      ["light", "light", "Your firefly"],
    ];
    const rows = kinds.map(([k, icon, label]) => ({
      icon,
      label,
      e: b && W.known(b, { material: world.coats[k] }),
    }));
    const key =
      focus + "-" + JSON.stringify(rows.map((r) => r.e)) + "-" + !!world.light;
    if (key === contactKey) return;
    contactKey = key;
    $("contacts").replaceChildren(
      ...rows
        .filter((r) => r.icon !== "light" || world.light || r.e)
        .map((r) => {
          const row = el("div"),
            result = el(
              "span",
              !r.e ? "Unknown" : r.e[1] ? "Hurts" : "Gives energy",
            );
          if (r.e) result.className = r.e[1] ? "loss" : "gain";
          row.append(icon(r.icon), r.label, result);
          return row;
        }),
    );
  }
  function refresh() {
    const b = selected(),
      s = world,
      n = names(focus);
    if (priorFocus !== focus) {
      A.paintIcon($("avatar"), "face", focus);
      $("avatar").parentElement.style.background = A.palette(focus)[1] + "ac";
      priorFocus = focus;
    }
    $("look").disabled = !b;
    $("look").hidden = !b;
    set("viewName", n + "’s view");
    $("choose").hidden = s.bodies.length < 2;
    set("name", n);
    set(
      "family",
      !b
        ? "No longer alive"
        : b.parent
          ? "Child of " + names(b.parent)
          : b.children
            ? b.children === 1
              ? "One child"
              : b.children + " children"
            : b.id === 1
              ? "First swimmer"
              : "New arrival",
    );
    for (const k of ["energy", "health"]) {
      const value = b?.[k] ?? 0;
      $(k + "Bar").value = value;
      $(k + "Bar").setAttribute("aria-valuetext", pct(value));
      set(k + "Pct", pct(value));
    }
    set(
      "remembers",
      s.recall ? "What " + n + " remembers" : "Memories are switched off",
    );
    contacts(b);
    tell(b);
    $("clock").querySelector("time").textContent = stamp(s.tick);
    $("end").hidden = !!s.bodies.length;
    if (!s.bodies.length) {
      const e = s.events.findLast((r) => r.type === "death");
      if (e) set("ending", names(e.body) + " died. " + cause(e));
      if (playing) play(false);
    }
    $("toggle").disabled = !s.bodies.length;
    const input = all("[data-do]");
    for (const item of input) {
      const k = item.dataset.do;
      item.disabled =
        k === "hatch"
          ? s.bodies.length >= W.cap
          : k === "hunter"
            ? !!(s.hunter && s.hunter.state !== "leaving") || !b
            : !b;
    }
    draw = true;
  }
  function follow(id) {
    if (!L.get(world, id)) return;
    gone = null;
    focus = id;
    refresh();
  }
  function chooseTouch(on) {
    sting = on;
    $("give").setAttribute("aria-pressed", String(!on));
    $("sting").setAttribute("aria-pressed", String(on));
    if (tool === "light")
      set(
        "hint",
        on
          ? "Your next touch hurts. Swimmers see the same light."
          : hints.light,
      );
  }
  function setTouch(on) {
    if (!world || tool !== "light") return;
    chooseTouch(on);
    if (world.light) {
      const { x, y } = world.light.to;
      intervene({ type: "light", x, y, sting });
    }
    refresh();
  }
  $("give").onclick = () => setTouch(false);
  $("sting").onclick = () => setTouch(true);
  $("compareLight").onclick = () => {
    if (!world || restoring) return;
    show("lights");
    FireflyView.open(standard, world.seed, reduced);
  };
  function choose(k) {
    if (!world) return;
    if (tool === "light" && k !== "light" && world.light) {
      life.intervene({ type: "dark" });
      updateFrame(true);
    }
    nextLight = null;
    tool = k;
    $("lightTools").hidden = k !== "light";
    canvas.style.touchAction = k === "light" ? "none" : "manipulation";
    set("hint", hints[k]);
    chooseTouch(k === "light" && !!world.light?.sting);
    for (const e of all("[data-do]"))
      e.setAttribute("aria-pressed", String(e.dataset.do === k));
    hover = null;
    keys = false;
    draw = true;
    refresh();
  }
  for (const e of all("[data-do]")) e.onclick = () => choose(e.dataset.do);
  function updateFrame(replace = false) {
    const pose = A.record(world, frames.at(-1));
    if (replace && frames.length) frames[frames.length - 1] = pose;
    else frames.push(pose);
    if (frames.length > 70) frames.shift();
    draw = true;
  }
  function intervene(action) {
    const i = world.seq;
    if (!life.intervene(action)) {
      if (action.type === "hunter") toast("Wait for this biter to leave.");
      else if (action.type === "hatch") toast("All six swimmers have a place.");
      return;
    }
    for (const e of world.events) if (e.id >= i) plop(e.type);
    updateFrame(true);
    if (action.type === "hatch") {
      focus = world.bodies.at(-1).id;
      gone = null;
      if (world.bodies.length === 1) play(true);
      choose("fruit");
    }
    if (action.type === "hunter") choose("fruit");
    if (!playing && ["fruit", "light", "hunter"].includes(action.type))
      toast("Press Play to see what happens.");
    refresh();
  }
  function inputAt(p) {
    if (!world || !p || restoring) return;
    const q = W.nearest(world.bodies, p);
    if (
      q &&
      tool === "fruit" &&
      W.distance(q, p) < Math.max(0.29, 113 / canvas.clientWidth)
    ) {
      follow(q.id);
      return;
    }
    intervene({
      type: tool,
      x: p.x,
      y: p.y,
      ...(tool === "light" ? { sting } : {}),
    });
  }
  function pointer(e) {
    return A.pick(e.currentTarget, e.clientX, e.clientY);
  }
  let down = null,
    nextLight = null;
  canvas.onpointerdown = (e) => {
    if (!world || e.button !== 0) return;
    hover = null;
    keys = false;
    pressed = true;
    down = pointer(e);
    if (tool === "light") {
      canvas.setPointerCapture(e.pointerId);
      inputAt(down);
    }
  };
  canvas.onpointerup = (e) => {
    const p = pointer(e);
    if (pressed && tool !== "light" && W.distance(p, down) < 0.34) inputAt(p);
    pressed = false;
    down = null;
    hover = null;
    draw = true;
  };
  canvas.onpointercancel = () => {
    pressed = false;
    down = null;
    hover = null;
    draw = true;
  };
  canvas.onpointermove = (e) => {
    if (!world || (e.pointerType === "touch" && !pressed)) return;
    const p = pointer(e);
    keys = false;
    if (pressed && tool === "light") {
      nextLight = W.point(p);
    }
    const q = W.nearest(world.bodies, p);
    canvas.style.cursor =
      q && tool === "fruit" && W.distance(q, p) < 0.29
        ? "pointer"
        : "crosshair";
    hover = p;
    draw = true;
  };
  canvas.onpointerleave = () => {
    if (!keys) hover = null;
    draw = true;
  };
  canvas.onblur = () => {
    hover = null;
    keys = false;
    draw = true;
  };
  canvas.onkeydown = (e) => {
    if (!world) return;
    const k = e.key;
    if (k === " " || k === "Enter") {
      e.preventDefault();
      inputAt(hover ?? { x: W.width / 2, y: W.height / 2 });
    } else if (k.startsWith("Arrow")) {
      e.preventDefault();
      keys = true;
      const p = hover ?? { x: W.width / 2, y: W.height / 2 };
      hover = W.point(
        {
          x: p.x + 0.22 * ((k === "ArrowRight") - (k === "ArrowLeft")),
          y: p.y + 0.22 * ((k === "ArrowDown") - (k === "ArrowUp")),
        },
        0.28,
      );
      draw = true;
    }
  };
  function step() {
    if (nextLight && tool === "light") {
      const { x, y } = nextLight;
      nextLight = null;
      intervene({ type: "light", x, y, sting });
    }
    const i = world.seq;
    life.step();
    for (const e of world.events)
      if (e.id >= i) {
        if (e.type === "sting" || e.type === "gift") {
          // Holding the pointer cannot trigger a second contact.
          nextLight = null;
          pressed = false;
          chooseTouch(false);
        }
        if (e.type === "death" && e.body === focus) {
          gone = e;
          focus =
            (world.bodies.find((b) => b.parent === focus) ?? world.bodies[0])
              ?.id ?? focus;
        }
        plop(e.type);
      }
    updateFrame();
    refresh();
  }
  function begin(next, playNow = true) {
    life = next;
    brain = life.brain;
    world = life.world;
    gone = null;
    priorFocus = null;
    contactKey = "";
    frames = [];
    focus = world.bodies[0]?.id ?? world.next - 1;
    nextLight = null;
    down = null;
    pressed = false;
    $("message").hidden = true;
    $("weather").checked = world.weather;
    $("recall").checked = world.recall;
    updateFrame();
    choose(world.light ? "light" : "fruit");
    play(playNow && !!world.bodies.length);
    hold = playNow && world.tick === 0 ? 750 : 0;
    $("progress").hidden = true;
  }
  function newPond(seed = 87) {
    if (!brain || restoring) return;
    speed = 1;
    $("speed").value = "1";
    trace = false;
    $("trace").checked = false;
    begin(new L.Life(brain, seed), !reduced);
  }
  $("toggle").onclick = () => {
    if (world) {
      hold = 0;
      play(!playing);
    }
  };
  $("reset").onclick = () => newPond();
  $("reload").onclick = () => location.reload();
  $("choose").onclick = () => {
    const i = world.bodies.indexOf(selected());
    follow(world.bodies[(i + 1) % world.bodies.length].id);
  };
  $("begin").onclick = () =>
    intervene({ type: "hatch", x: W.width / 2, y: W.height / 2 });
  $("recallOn").onclick = () => {
    intervene({ type: "recall", on: true });
    $("recall").checked = true;
  };
  function show(id) {
    if (!world) return;
    hover = null;
    draw = true;
    $(id).showModal();
  }
  for (const e of all("dialog")) {
    e.addEventListener("close", () => {
      previous = performance.now();
      draw = true;
      if (e === $("trial")) {
        trial = null;
        computing++;
      }
    });
    e.addEventListener("click", (ev) => {
      if (ev.target === e && !restoring) {
        const r = e.getBoundingClientRect();
        if (
          ev.clientX < r.left ||
          ev.clientX > r.right ||
          ev.clientY < r.top ||
          ev.clientY > r.bottom
        )
          e.close();
      }
    });
    e.addEventListener("cancel", (ev) => {
      if (restoring) ev.preventDefault();
    });
  }
  for (const e of all(".pd-close"))
    e.onclick = () => {
      if (!restoring) e.closest("dialog").close();
    };
  function inspectSight(offset = null, chase = null) {
    if (!brain || !world || !selected()) return;
    show("eye");
    SightView.open(brain, world, focus, names, offset, chase, standard);
  }
  $("look").onclick = () => inspectSight();
  $("about").onclick = $("explain").onclick = () => show("guide");
  $("settings").onclick = () => {
    if (!world) return;
    const s = world;
    set(
      "seed",
      "Pond " +
        s.seed +
        " · Brain " +
        L.policyName(s.policy) +
        " · " +
        stamp(s.tick) +
        " elapsed. Choose a new pond for a different set of encounters.",
    );
    set("fileStatus", "");
    show("menu");
  };
  $("speed").onchange = () => {
    speed = Number($("speed").value);
    play(playing);
  };
  $("weather").onchange = () =>
    intervene({ type: "weather", on: $("weather").checked });
  $("recall").onchange = () =>
    intervene({ type: "recall", on: $("recall").checked });
  $("trace").onchange = () => {
    trace = $("trace").checked;
    draw = true;
  };
  $("new").onclick = () => {
    if (restoring) return;
    const seed = crypto.getRandomValues(new Uint32Array(1))[0];
    newPond(seed);
    $("menu").close();
  };

  function eventText(e) {
    const n = names(e.body);
    switch (e.type) {
      case "hatch":
        return e.parent
          ? names(e.parent) + " had a baby named " + n + "."
          : n + " hatched with no memories.";
      case "death":
        return n + " died. " + cause(e);
      case "eat":
        return n + " ate " + (e.source === "hand" ? "your" : "a") + " fruit.";
      case "gift":
        return "Your firefly fed " + n + ".";
      case "sting":
        return "Your firefly stung " + n + ".";
      case "bite":
        return "A biter hurt " + n + ".";
      case "miss":
        return "The biter missed " + n + ".";
      case "arrive":
        return "A biter approached " + n + ".";
      default:
        return "";
    }
  }
  $("history").onclick = () => {
    if (!world) return;
    const events = world.events.filter(eventText).reverse();
    $("timeline").replaceChildren(
      ...events.map((e) => {
        const li = el("li");
        li.append(el("time", stamp(e.tick)), eventText(e));
        return li;
      }),
    );
    show("journal");
    PondFamily.open(life, focus, {
      names,
      stamp,
      cause,
      follow,
      test: birthTrial,
    });
  };
  $("save").onclick = () => {
    if (!life || restoring) return;
    const file = new Blob([JSON.stringify(life.tape())], {
      type: "application/json",
    });
    const a = el("a");
    a.href = URL.createObjectURL(file);
    a.download = "pond-" + world.seed + "-" + world.tick + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
    set("fileStatus", "Saved the starting pond and your actions.");
  };
  const yieldFrame = () =>
    new Promise((resolve) => requestAnimationFrame(resolve));
  async function batch(it, tell) {
    while (true) {
      const until = performance.now() + 14;
      let next;
      do {
        next = it.next();
        if (next.done) return next.value;
      } while (performance.now() < until);
      if (!tell(next.value)) return null;
      await yieldFrame();
    }
  }
  $("open").onclick = () => {
    if (!restoring) $("file").click();
  };
  $("file").onchange = async () => {
    const file = $("file").files[0];
    if (!file || restoring) return;
    restoring = true;
    const locked = all("#pd-menu button,#pd-menu input,#pd-menu select");
    for (const item of locked) item.disabled = true;
    try {
      if (file.size > 12000000) throw Error("Choose a pond save under 12 MB.");
      const tape = JSON.parse(await file.text());
      if (tape?.current?.format)
        throw Error("For that earlier save, open the population lab below.");
      if (tape?.format !== L.tapeFormat || !L.policyName(tape.policy))
        throw Error("Choose a pond recording made by this version.");
      const savedBrain = await model(tape.policy);
      const next = await batch(L.restoreSteps(savedBrain, tape), (t) => {
        set(
          "fileStatus",
          "Replaying your pond… " + Math.floor((100 * t) / tape.tick) + "%",
        );
        return true;
      });
      begin(next, false);
      $("menu").close();
      toast("Pond restored. Press Play to continue.");
    } catch (e) {
      set(
        "fileStatus",
        e instanceof SyntaxError ? "Choose a pond JSON file." : e.message,
      );
    } finally {
      restoring = false;
      $("file").value = "";
      for (const item of locked) item.disabled = false;
    }
  };

  function trialPlay(on) {
    if (!trial) return;
    trial.on = on;
    trial.last = performance.now();
    button(
      "start",
      on ? "Pause" : trial.at >= trial.end ? "Replay" : "Play",
      on ? "pause" : trial.at >= trial.end ? "restart" : "play",
    );
  }
  function result(e, record) {
    if (!e) return "No contact";
    if (e.type === "miss") return "Escaped";
    return e.body === record.target ? "Bitten" : names(e.body) + " bitten";
  }
  function conclude(record, pair) {
    const [a, b] = pair.map((row) => result(row.result, record));
    const n = names(record.target);
    if (record.birth) return PondFamily.conclusion(record, pair, names);
    if (a === b)
      return a === "Bitten"
        ? "Both were bitten. The memory couldn’t prevent this attack."
        : a === "Escaped"
          ? "Both escaped. The memory wasn’t needed to dodge this strike."
          : "Both ended the same way. Another swimmer changed the encounter.";
    if (a === "Escaped" && b === "Bitten")
      return (
        "Only the swimmer that remembered escaped. That one bite memory changed the outcome for " +
        n +
        "."
      );
    if (b === "Escaped" && a === "Bitten")
      return "Only the swimmer that forgot escaped. In this attack the memory made things worse.";
    return "The two attacks ended differently. A second swimmer got in the way.";
  }
  function trialPaint() {
    if (!trial) return;
    const { pair, at, end } = trial;
    const i = Math.min(end, Math.ceil(at));
    const label = names(chosenCase.target);
    for (const [k, row] of pair.entries()) {
      // Hold the bite in view while the other attack finishes.
      const stop = chosenCase.birth
        ? row.frames.length - 1
        : row.result?.type === "bite"
          ? row.result.tick - row.frames[0].tick + 2
          : end;
      const frames = row.frames.slice(0, Math.min(i, stop) + 1);
      A.render(k ? $("without") : $("with"), frames, {
        fraction: i > stop ? 1 : at - (i - 1),
        focus: chosenCase.target,
        names,
        labels: false,
        trace: true,
        ...(chosenCase.birth && {
          camera: at >= trial.lead ? trial.camera : null,
          chargeLine: true,
          escaped: i >= stop && row.result?.type === "miss",
          pair: {
            child: chosenCase.target,
            parent: chosenCase.parent,
            bitten:
              i >= stop && row.result?.type === "bite" ? row.result.body : null,
          },
        }),
      });
      const output = $(k ? "b" : "a");
      const event = row.result;
      const text = chosenCase.birth
        ? at >= stop
          ? PondFamily.outcome(row, names)
          : row.start === null || at < row.start
            ? "Before attack"
            : "Chasing"
        : event && event.tick <= row.frames[0].tick + Math.floor(at) - 1
          ? result(event, chosenCase)
          : at >= end
            ? result(event, chosenCase)
            : "";
      output.textContent = text;
      output.classList.toggle(
        "bitten",
        chosenCase.birth
          ? at >= stop &&
              (event?.type === "bite" ||
                row.world.bodies.length !== chosenCase.before.bodies.length)
          : text === "Bitten",
      );
    }
    $("scrub").value = String(Math.round(at));
    if (chosenCase.birth) {
      set("original", at < trial.lead ? "To attack" : "From birth");
      $("scrub").setAttribute(
        "aria-valuetext",
        "Stroke " + Math.round(at) + " of " + end + " after birth",
      );
    }
    set(
      "conclusion",
      at >= end
        ? conclude(chosenCase, pair)
        : chosenCase.birth
          ? at < trial.lead
            ? "Watch from birth, or jump to the attack."
            : "Watch " + label + ". Who gets caught in each pond?"
          : "Watch the two paths. Does " + label + " turn the same way?",
    );
  }
  function configureTrial(birth) {
    $("trial").classList.toggle("pd-from-birth", birth);
    set("question", birth ? "Would a warning help?" : "Did the memory help?");
    set("left", birth ? "Empty memory" : "Remembers the bite");
    set("right", birth ? "With warning" : "Forgets the bite");
    set(
      "advice",
      birth ? "Your pond is unchanged." : "Tap either pond to move the biter.",
    );
    set("resume", birth ? "Back to family" : "Resume");
    $("original").hidden = birth;
    $("original").title = birth
      ? "Jump between birth and the attack"
      : "Restore the original attack";
    if (!birth) set("original", "Original attack");
    $("scrub").removeAttribute("aria-valuetext");
    for (const [i, el] of [$("with"), $("without")].entries()) {
      el.setAttribute(
        "aria-label",
        birth
          ? (i ? "With a copied warning." : "With empty memory.") +
              " Tap to play or pause."
          : (i
              ? "Same creature without the bite memory."
              : "Creature with its memory.") + " Tap to move the biter.",
      );
    }
  }
  async function birthTrial(record) {
    const index = ++computing;
    trial = null;
    const { before, target } = record;
    const parent = L.get(before, target).parent;
    chosenCase = { ...record, parent, birth: true };
    configureTrial(true);
    set("when", names(target) + "’s birth · " + stamp(before.tick));
    set("method", "Running the pond twice from birth…");
    for (const id of ["a", "b", "conclusion"]) set(id, "");
    $("start").disabled = $("scrub").disabled = true;
    show("trial");
    // Show the identical starting point while the two futures are computing.
    const start = [A.record(before)];
    for (const canvas of [$("with"), $("without")])
      A.render(canvas, start, {
        focus: target,
        names,
        pair: { child: target, parent },
        labels: false,
      });
    $("scrub").value = "0";
    button("start", "Play", "play");
    try {
      const pair = await batch(
        L.birthSteps(record, brain, A.record),
        () => index === computing,
      );
      if (!pair || index !== computing) return;
      const end = Math.max(...pair.map((r) => r.frames.length - 1));
      const lead = Math.min(...pair.map((r) => r.start ?? 0));
      const child = names(target);
      const note =
        lead > 0
          ? "Watch from the next attack, or rewind to birth."
          : "The biter is already here.";
      set(
        "method",
        child +
          " hatches with no memories. In one pond we copy " +
          names(parent) +
          "’s bite memory to the baby. " +
          note,
      );
      trial = {
        pair,
        on: false,
        at: lead,
        camera: PondFamily.frameChase(pair),
        lead,
        end,
        last: performance.now(),
        hold: 550,
      };
      $("start").disabled = $("scrub").disabled = false;
      $("original").hidden = !lead;
      $("original").disabled = false;
      $("scrub").max = String(end);
      trialPlay(!reduced);
      trialPaint();
    } catch (err) {
      if (index === computing) set("method", err.message);
    }
  }
  async function calculate(where = null) {
    const index = ++computing;
    trial = null;
    const e = chosenCase;
    const n = names(e.target);
    set("when", where ? "New attack" : "Replay · " + stamp(e.before.tick));
    set(
      "method",
      "Both copies of " +
        n +
        " start in the same spot with the same health and hunger. Only one still remembers the bite.",
    );
    set("a", "");
    set("b", "");
    set("conclusion", "Running both encounters…");
    $("start").disabled = $("scrub").disabled = true;
    $("original").disabled = !where;
    try {
      const pair = await batch(
        L.compareSteps(e, brain, A.record, where),
        () => index === computing,
      );
      if (!pair || index !== computing) return;
      trial = {
        pair,
        on: false,
        at: 0,
        end: pair[0].frames.length - 1,
        last: performance.now(),
        hold: 450,
      };
      $("start").disabled = $("scrub").disabled = false;
      $("scrub").max = String(trial.end);
      trialPlay(!reduced);
      trialPaint();
    } catch (err) {
      if (index === computing) set("conclusion", err.message);
    }
  }
  $("test").onclick = () => {
    chosenCase = life.forBody(focus) ?? life.encounters.at(-1);
    if (!chosenCase) return;
    configureTrial(false);
    show("trial");
    calculate();
  };
  $("start").onclick = () => {
    if (!trial) return;
    if (trial.at >= trial.end) trial.at = trial.lead ?? 0;
    trial.hold = 0;
    trialPlay(!trial.on);
    trialPaint();
  };
  $("scrub").oninput = () => {
    if (trial) {
      trial.at = $("scrub").valueAsNumber;
      trialPlay(false);
      trialPaint();
    }
  };
  $("original").onclick = () => {
    if (!chosenCase.birth) return calculate();
    if (!trial) return;
    trial.at = trial.at < trial.lead ? trial.lead : 0;
    trialPlay(false);
    trialPaint();
  };
  for (const e of [$("with"), $("without")]) {
    e.onclick = (ev) =>
      chosenCase.birth ? $("start").click() : calculate(pointer(ev));
    e.onkeydown = (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        $("start").click();
      }
      if (!ev.key.startsWith("Arrow")) return;
      ev.preventDefault();
      if (chosenCase.birth) {
        if (!trial) return;
        trial.at = Math.max(
          0,
          Math.min(
            trial.end,
            Math.floor(trial.at) +
              (["ArrowRight", "ArrowUp"].includes(ev.key) ? 1 : -1),
          ),
        );
        trialPlay(false);
        trialPaint();
        return;
      }
      const p = trial?.pair[0].frames[0].hunter ?? chosenCase.before.hunter;
      calculate({
        x: p.x + 0.48 * ((ev.key === "ArrowRight") - (ev.key === "ArrowLeft")),
        y: p.y + 0.48 * ((ev.key === "ArrowDown") - (ev.key === "ArrowUp")),
      });
    };
  }
  function loop(now) {
    const elapsed = Math.max(0, Math.min(140, now - previous));
    previous = now;
    const live = world && active && !document.hidden && !openModal();
    if (live && playing) {
      if (hold > 0) hold -= elapsed;
      else {
        bank += elapsed * 0.001 * speed * W.hz;
        const limit = performance.now() + 19;
        while (playing && bank >= 1) {
          step();
          bank -= 1;
          if (performance.now() > limit) {
            bank = Math.min(1, bank);
            break;
          }
        }
      }
    }
    if (trial?.on && $("trial").open) {
      const dt = Math.max(0, Math.min(100, now - trial.last));
      trial.last = now;
      if (trial.hold > 0) trial.hold -= dt;
      else {
        const pace = chosenCase.birth
          ? trial.at < trial.lead
            ? 3
            : 0.48
          : 0.65;
        trial.at = Math.min(trial.end, trial.at + dt * 0.001 * W.hz * pace);
        if (trial.at >= trial.end) trialPlay(false);
        trialPaint();
      }
    }
    if (world && active && ((live && playing) || draw)) {
      A.render(canvas, frames, {
        fraction: playing ? bank : 1,
        focus,
        names,
        trace,
        pointer: hover,
      });
      draw = false;
    }
    requestAnimationFrame(loop);
  }
  new ResizeObserver(() => {
    draw = true;
    if (trial) trialPaint();
  }).observe(canvas);
  new IntersectionObserver((entries) => {
    active = entries[0].isIntersecting;
    draw = true;
    previous = performance.now();
  }).observe(canvas);
  document.addEventListener("visibilitychange", () => {
    previous = performance.now();
    draw = true;
  });
  const brains = new Map();
  let fast, standard;
  async function model(seed) {
    if (!L.policyName(seed)) throw Error("Unknown swimmer network.");
    if (!brains.has(seed)) {
      const res = await fetch("brains/" + seed + ".json");
      if (!res.ok) throw Error("Could not download the brain.");
      const network = CreatureBrain.compile(await res.json(), await fast);
      if (network.seed !== seed) throw Error("Incorrect swimmer network.");
      brains.set(seed, network);
    }
    return brains.get(seed);
  }
  async function load() {
    for (const e of all("[data-icon]"))
      A.paintIcon(e, e.dataset.icon, e.dataset.icon === "hatch" ? 2 : 1);
    fast = fetch("vision.wasm")
      .then((r) => r.arrayBuffer())
      .then((b) => WebAssembly.compile(b))
      .catch(() => null);
    standard = await model(L.policies.Pip);
    const requested = ["Moss", "Dew"].indexOf(params.get("family"));
    const net = params.get("net");
    brain =
      requested >= 0 && Object.hasOwn(L.policies, net)
        ? await model(L.policies[net])
        : standard;
    const seed = Number(params.get("pond"));
    const initial = new L.Life(
      brain,
      params.has("pond") &&
        Number.isInteger(seed) &&
        seed >= 0 &&
        seed <= 0xffffffff
        ? seed
        : 87,
    );
    if (requested >= 0) {
      const progress = $("progress").querySelector("span");
      const id = requested + 2;
      function* grow() {
        const s = initial.world;
        while (
          !initial.history.has(id) &&
          s.bodies.length &&
          s.tick < 120 * W.hz
        ) {
          initial.step();
          yield s.tick;
        }
      }
      await batch(grow(), (t) => {
        progress.textContent = "Growing a family… " + stamp(t);
        return true;
      });
      begin(initial, false);
      if (initial.history.has(id)) follow(id);
      $("history").click();
      requestAnimationFrame(loop);
      return;
    }
    begin(initial, automatic);
    if (params.has("firefly")) {
      choose("light");
      show("lights");
      FireflyView.open(standard, world.seed, reduced, params);
    } else if (params.has("chase")) {
      const n = Number(params.get("chase"));
      inspectSight(Math.abs(n) <= 12 ? n : 12, params);
    } else if (params.has("eye")) {
      const n = Number(params.get("eye"));
      inspectSight(n >= 0 && n <= 12 ? n : 0);
    }
    requestAnimationFrame(loop);
  }
  load().catch((error) => {
    console.error(error);
    $("progress").querySelector("span").textContent =
      location.protocol === "file:"
        ? "Open the pond from a local web server so your browser can load the brain."
        : "The pond couldn’t start. Check your connection and try again.";
    $("reload").hidden = false;
  });
})();

// Compare two controlled histories. This dialog never holds the live world.
"use strict";
const FireflyView = (() => {
  const W = PondWorld,
    F = FireflyWorld,
    A = PondArt;
  const id = (k) => document.getElementById("pd-" + k);
  const dialog = id("lights"),
    scrub = id("lightTime"),
    toggle = id("lightPlay");
  const fields = ["fed", "stung"].map((k) => ({
    canvas: id(k),
    label: id(k + "Result"),
  }));
  const energy = id("lightEnergy"),
    material = id("lightAppearance");
  const pick = id("lightBrain");
  const runs = {
    Pip: 197011,
    A: 197017,
    B: 197029,
    C: 197037,
    D: 197049,
    E: 197061,
    F: 197071,
    G: 197079,
  };
  const models = new Map();
  let pond,
    version = 0;
  let brain,
    stories,
    results,
    where,
    animation = 0,
    time = 0,
    prior = 0,
    limit = F.duration,
    reduced = false;
  const label = (e, s) => {
    if (e.textContent !== s) e.textContent = s;
  };
  function answer() {
    const [fed, stung] = results;
    if (time < limit) {
      if (material.value === "hidden")
        return "Both swimmers still have their records. Neither can read them during this visit.";
      if (material.value === "new")
        return "Both see a light with an unfamiliar color. Does either one come closer?";
      return +energy.value < 40
        ? "Both swimmers have little energy. Will even the one you stung come closer?"
        : "Watch which way each swimmer turns. Does a sting change the next visit?";
    }
    if (W.distance(F.center, where) <= 0.45)
      return "You placed your light right beside them. Try farther away to give each swimmer time to turn.";
    const next =
      material.value !== "same"
        ? "Return to Same light to compare."
        : +energy.value === 65
          ? "Try 22% energy."
          : +energy.value === 22
            ? "Try a new color."
            : "Move your light to try another direction.";
    const gap = (Math.abs(fed.steps - stung.steps) / W.hz).toFixed(2);
    if (fed.contact && stung.contact)
      return (
        "Both reached you. " +
        (fed.steps < stung.steps
          ? "The swimmer you fed arrived " + gap + " s earlier. "
          : fed.steps > stung.steps
            ? "The swimmer you stung arrived " + gap + " s earlier. "
            : "They arrived on the same step. ") +
        next
      );
    if (fed.contact)
      return (
        "Only the swimmer you fed reached you. " +
        (stung.distance > W.distance(F.center, where) + 0.3
          ? "The other moved away. "
          : "The other never made contact. ") +
        next
      );
    if (stung.contact) return "Only the swimmer you stung reached you. " + next;
    return (
      (fed.distance > W.distance(F.center, where) &&
      stung.distance > W.distance(F.center, where)
        ? "Both ended farther away from you. "
        : "Neither reached you in four seconds. ") + next
    );
  }
  function draw() {
    if (!results || !dialog.open) return;
    for (let i = 0; i < 2; i++) {
      const { canvas, label: node } = fields[i],
        row = results[i];
      const at = Math.min(time, row.steps),
        n = Math.ceil(at);
      const met = at === row.steps && row.contact;
      const frames = row.frames.slice(0, n + 1);
      A.render(canvas, frames, {
        focus: 1,
        trace: true,
        labels: false,
        fraction: n ? at - n + 1 : 1,
      });
      if (met) {
        const c = canvas.getContext("2d"),
          p = A.place(canvas, where),
          k = canvas.width / canvas.clientWidth;
        c.save();
        c.setTransform(k, 0, 0, k, 0, 0);
        c.translate(p.x, p.y);
        c.lineWidth = 2;
        c.strokeStyle = material.value === "new" ? "#8ddfff" : "#ffed80";
        c.beginPath();
        c.arc(0, 0, 16, 0, 2 * Math.PI);
        c.stroke();
        c.scale(0.53, 0.53);
        A.firefly(c, 0, 1, material.value === "new");
        c.restore();
      }
      label(
        node,
        met
          ? "Met at " + (row.steps / W.hz).toFixed(2) + " s"
          : time === limit
            ? "No contact"
            : (at / W.hz).toFixed(1) + " s",
      );
      node.classList.toggle("apart", time === limit && !row.contact);
    }
    scrub.value = Math.floor(time);
    label(id("lightOutcome"), answer());
  }
  function stop() {
    cancelAnimationFrame(animation);
    animation = 0;
    label(toggle, time >= limit ? "Replay" : "Play");
  }
  function tick(now) {
    if (!dialog.open) return stop();
    time = Math.min(
      limit,
      time + (document.hidden ? 0 : Math.min(100, now - prior) * 0.001 * W.hz),
    );
    prior = now;
    draw();
    if (time >= limit) stop();
    else animation = requestAnimationFrame(tick);
  }
  function play() {
    stop();
    if (time >= limit) time = 0;
    prior = performance.now();
    label(toggle, "Pause");
    animation = requestAnimationFrame(tick);
    draw();
  }
  function simulate() {
    if (!stories) return;
    stop();
    results = stories.map((s) =>
      F.run(
        s,
        brain,
        { energy: +energy.value, mode: material.value, where },
        A.record,
      ),
    );
    limit = Math.max(...results.map((r) => r.steps));
    scrub.max = limit;
    time = reduced ? limit : 0;
    if (reduced) {
      stop();
      draw();
    } else play();
  }
  function reset() {
    where = F.at(0);
    energy.value = "65";
    material.value = "same";
    pick.value = "Pip";
    selectBrain();
  }
  for (const { canvas } of fields) {
    canvas.onclick = (e) => {
      where = W.point(A.pick(canvas, e.clientX, e.clientY), 0.24);
      simulate();
    };
    canvas.onkeydown = (e) => {
      if (e.key === " " || e.key === "Enter") {
        e.preventDefault();
        toggle.click();
        return;
      }
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      where = W.point(
        {
          x:
            where.x +
            0.55 * ((e.key === "ArrowRight") - (e.key === "ArrowLeft")),
          y: where.y + 0.55 * ((e.key === "ArrowDown") - (e.key === "ArrowUp")),
        },
        0.24,
      );
      simulate();
    };
  }
  async function selectBrain() {
    const n = ++version,
      name = pick.value,
      fit = runs[name];
    stop();
    stories = null;
    results = null;
    label(id("lightOutcome"), "Loading another trained brain…");
    toggle.disabled = scrub.disabled = true;
    try {
      if (!models.has(name)) {
        const response = await fetch("brains/" + fit + ".json");
        if (!response.ok) throw Error("Could not load this brain.");
        const model = CreatureBrain.compile(await response.json());
        if (model.seed !== fit) throw Error("Incorrect brain.");
        models.set(name, model);
      }
      if (version !== n) return;
      brain = models.get(name);
      stories = ["food", "sting"].map((history) =>
        F.prepare(brain, pond, history),
      );
      label(
        id("lightTitle"),
        name === "Pip"
          ? "Would Pip come back to you?"
          : "Would another swimmer come back?",
      );
      toggle.disabled = scrub.disabled = false;
      simulate();
    } catch (e) {
      if (version !== n) return;
      label(
        id("lightOutcome"),
        "This brain could not load. Choose Pip to return to the original.",
      );
    }
  }
  function open(model, seed, still, params = null) {
    models.set("Pip", model);
    pond = seed;
    reduced = still;
    where = F.at(0);
    const name = params?.get("firefly"),
      level = Number(params?.get("energy")),
      mode = params?.get("light");
    energy.value = F.levels.includes(level) ? String(level) : "65";
    material.value = F.modes.includes(mode) ? mode : "same";
    pick.value = Object.hasOwn(runs, name) ? name : "Pip";
    selectBrain();
  }
  pick.onchange = selectBrain;
  energy.onchange = material.onchange = simulate;
  toggle.onclick = () => (animation ? stop() : play());
  scrub.oninput = () => {
    time = +scrub.value;
    stop();
    draw();
  };
  id("lightReset").onclick = reset;
  dialog.addEventListener("close", () => {
    ++version;
    stop();
    results = null;
    stories = null;
  });
  new ResizeObserver(draw).observe(dialog);
  return { open };
})();

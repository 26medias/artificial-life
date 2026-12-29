// Re-run the return with one archived network at a time. The stage,
// trajectory, drawn markers and counts never reach the controller.
"use strict";
const SwimmingView = (() => {
  const el = (key) => document.getElementById("sw-" + key);
  const stage = el("stage"),
    policy = el("policy"),
    pond = el("seed"),
    time = el("time"),
    next = el("next"),
    play = el("play");
  const presets = Array.from(document.querySelectorAll("[data-stage]"));
  const params = new URLSearchParams(location.search);
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  function integer(key, fallback, max) {
    const s = params.get(key);
    return s && /^\d+$/.test(s) && +s <= max ? +s : fallback;
  }
  const requestedMove = integer("move", null, 39);
  const initial = integer("updates", 0, 1200);
  stage.value = initial % 100 ? 0 : initial;
  pond.value = integer("test", 87, 4294967295);
  const net = params.get("network");
  if (Array.from(policy.options).some((o) => o.value === net))
    policy.value = net;
  const numeral = (n) => n.toLocaleString("en-US");
  const num = (key) => Number(el(key).value);
  const profiles = new Map();
  let rows,
    stats,
    current,
    version = 0,
    running = false,
    visible = false,
    pos = 0,
    end = 0,
    frame,
    previous,
    wasm;
  function render() {
    if (!rows) return;
    rows.forEach(({ samples, step, outcome }, i) => {
      const real = Math.min(step, pos),
        n = Math.ceil(real);
      PondArt.render(el("water" + i), samples.slice(0, n + 1), {
        fraction: real - n + 1,
        labels: false,
        trace: true,
        chargeLine: SignalView.active,
        escaped: real >= step && outcome === "miss",
      });
      const out = el("out" + i);
      const finished = real >= step;
      const label = finished
        ? outcome === "bite"
          ? "Bitten"
          : "Escaped"
        : pos === 0
          ? "Ready"
          : pos < 13
            ? "Aiming"
            : "Charging";
      if (label !== out.textContent) {
        out.textContent = label;
        out.dataset.outcome = finished ? outcome : "";
      }
    });
    const i = Math.floor(pos);
    time.value = i;
    el("move").textContent = i ? "Move " + i + " of " + end : "At the start";
    const finished = pos >= end;
    play.textContent = running ? "Pause" : finished ? "Replay" : "Play";
    play.setAttribute("aria-label", play.textContent + " the return");
    if (SignalView.active) return SignalView.show(i, finished, say);
    if (!finished) {
      say(
        "Will either one get away?",
        "The biter aims for a second and then charges straight. Look for the pale trail behind each swimmer.",
      );
    } else {
      const [keep, erase] = rows.map((r) => r.outcome === "miss");
      if (keep && !erase)
        say(
          "Only the one that remembers escapes.",
          "The bite record changes the outcome. Both swimmers start with the same injury and the same view.",
        );
      else if (keep)
        say(
          "Both get away.",
          "The warning can change a stroke, but this time the swimmer can escape without it. Compare their first pushes.",
        );
      else if (erase)
        say(
          "Forgetting saves this swimmer.",
          "This time the one with the warning gets caught. A different pond or stage of training can change the result.",
        );
      else if (num("stage") === 0)
        say(
          "Both get bitten.",
          "The eye is trained. The rest of the network starts with random connections. It can store a warning before it can make good use of it.",
        );
      else
        say(
          "Neither escapes.",
          "Removing a warning can change the path without changing the ending. Look at the first pushes or try another pond.",
        );
    }
  }
  function say(title, why) {
    if (el("result").textContent === title && el("why").textContent === why)
      return;
    el("result").textContent = title;
    el("why").textContent = why;
  }
  function updateMotion() {
    cancelAnimationFrame(frame);
    previous = null;
    if (visible && running && rows && !document.hidden)
      frame = requestAnimationFrame(step);
  }
  function step(now) {
    pos = Math.min(
      end,
      pos + (previous === null ? 0 : Math.min(90, now - previous) * 0.008),
    );
    previous = now;
    if (pos >= end) running = false;
    render();
    if (running) frame = requestAnimationFrame(step);
  }
  function setPlayback(at, active) {
    pos = at;
    running = active;
    // Preserve the exact stroke in links made while paused.
    const share = el("share"),
      url = new URL(share.href);
    const paused = !running && pos < end;
    if (paused) url.searchParams.set("move", Math.floor(pos));
    else url.searchParams.delete("move");
    share.href = url.href;
    share.textContent = paused ? "Link to this move" : "Link to this test";
    render();
    updateMotion();
  }
  const read = async (url) => {
    const r = await fetch(url);
    if (!r.ok) throw Error("Could not load " + url);
    return r.json();
  };
  function load(seed) {
    if (!profiles.has(seed))
      profiles.set(
        seed,
        Promise.all([
          seed === current.seed ? current : read("brains/" + seed + ".json"),
          read("brains/swimming/" + seed + ".json"),
        ]).catch((e) => {
          profiles.delete(seed);
          throw e;
        }),
      );
    return profiles.get(seed);
  }
  function report(seed, n) {
    if (!stats || SignalView.active) return;
    const entries = stats[seed][n];
    for (const [i, key] of ["only", "erased", "both", "none"].entries()) {
      el(key).textContent = entries[i];
      el(key).parentElement.style.setProperty(
        "--sw-p",
        (entries[i] * 100) / 256 + "%",
      );
    }
    el("scope").textContent =
      "We tested " +
      policy.selectedOptions[0].textContent +
      " at " +
      numeral(n) +
      " updates in 256 ponds.";
  }
  function describe(archive, n) {
    const t = archive.training;
    el("count").textContent = numeral(n) + " of 1,200";
    const alive = t.alive[n / t.interval - 1];
    el("life").textContent = n
      ? numeral(n * t.worlds) +
        " practice lives. Average survival in the last " +
        t.interval +
        " updates was " +
        alive.toFixed(1) +
        " of " +
        t.steps +
        " steps."
      : "No swimming practice yet. The eye has already seen " +
        numeral(t.clips) +
        " short scenes.";
    const nextPreset = presets.find((x) => +x.dataset.stage > n) || presets[0];
    next.textContent =
      +nextPreset.dataset.stage === 0
        ? "Start again →"
        : "Try “" + nextPreset.textContent + "” →";
    next.dataset.to = nextPreset.dataset.stage;
    report(archive.seed, n);
    const url = new URL(location.href);
    url.search = "";
    for (const [key, v] of [
      ["updates", n],
      ["network", archive.seed],
      ["test", num("seed")],
    ])
      url.searchParams.set(key, v);
    url.hash = "training";
    el("share").href = url.href;
  }
  async function run() {
    const id = ++version,
      n = num("stage"),
      seed = num("policy");
    cancelAnimationFrame(frame);
    running = false;
    presets.forEach((b) =>
      b.setAttribute("aria-pressed", String(+b.dataset.stage === n)),
    );
    play.disabled = next.disabled = time.disabled = true;
    try {
      const [model, archive] = await load(seed);
      if (version !== id) return;
      const signals = SignalView.active;
      const brain = Swimming.compile(model, archive, signals ? 1200 : n, wasm);
      rows = signals
        ? SignalView.prepare(brain, num("seed"))
        : Swimming.pair(brain, num("seed"), { snapshot: PondArt.record });
      end = Math.max(...rows.map((x) => x.step));
      time.max = end;
      if (!signals)
        for (const [i, row] of rows.entries()) {
          const p = row.samples[0],
            angle = PondWorld.angle(p.hunter, p.bodies[0]);
          const push =
            Math.cos(angle) * row.first.x + Math.sin(angle) * row.first.y;
          const magnitude = Math.abs(push);
          const d = magnitude < 0.005 ? "< 0.01" : magnitude.toFixed(2);
          el("motion" + i).textContent = d + (push < 0 ? " toward" : " away");
        }
      if (!signals) describe(archive, n);
      play.disabled = next.disabled = time.disabled = false;
      if (id === 1 && requestedMove !== null)
        setPlayback(Math.min(requestedMove, end), false);
      else setPlayback(motion.matches ? end : 0, !motion.matches);
    } catch (e) {
      rows = null;
      console.error(e);
      say(
        "This training stage couldn’t load.",
        "Choose another brain, or try reloading the page.",
      );
    }
  }
  function start(model, module) {
    current = model;
    wasm = module;
    SignalView.start({ run, read, pause: setPlayback });
    presets.forEach(
      (b) =>
        (b.onclick = () => {
          stage.value = b.dataset.stage;
          run();
        }),
    );
    stage.oninput = run;
    policy.onchange = run;
    next.onclick = () => {
      if (SignalView.active) SignalView.next();
      else stage.value = next.dataset.to;
      run();
    };
    pond.onchange = () => {
      if (!pond.checkValidity()) pond.value = 87;
      run();
    };
    el("other").onclick = () => {
      pond.value = (num("seed") + 1) % 4294967296;
      run();
    };
    play.onclick = () => setPlayback(pos >= end ? 0 : pos, !running);
    time.oninput = () => setPlayback(+time.value, false);
    motion.addEventListener("change", () => {
      if (motion.matches && rows) setPlayback(end, false);
    });
    new ResizeObserver(render).observe(el("water0"));
    new IntersectionObserver(
      ([entry]) => {
        visible = entry.isIntersecting;
        updateMotion();
      },
      { threshold: 0.24 },
    ).observe(document.querySelector(".sw-screen"));
    document.addEventListener("visibilitychange", updateMotion);
    read("swimming-results.json")
      .then((data) => {
        stats = data;
        report(num("policy"), num("stage"));
      })
      .catch(() => {
        el("scope").textContent =
          "The counts couldn't load. You can still try the chase.";
        el("totals").hidden = true;
      });
    run();
  }
  return { start };
})();

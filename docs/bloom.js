"use strict";
(async () => {
  const id = (name) => document.getElementById(name);
  const sim = BloomWorld,
    $ = (selector) => Array.from(document.querySelectorAll(selector));
  const url = new URL(location.href);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const num = (n) => String(+n.toFixed(2));
  const signed = (n) => (n > 0 ? "+" : n < 0 ? "−" : "") + num(Math.abs(n));
  const pct = (n) => (n > 0 && n < 0.00005 ? "<0.01%" : num(n * 100) + "%");
  const text = (node, value) => {
    if (node.textContent !== value) node.textContent = value;
  };
  const html = (node, value) => {
    if (node.innerHTML !== value) node.innerHTML = value;
  };
  const params = url.searchParams;
  const modes = {
    ordinary: {
      recall: true,
      growth: 0.25,
      help: "A quarter of the missing food grows back after each step. The beads settle over the new patches after each move.",
    },
    blocked: {
      recall: false,
      growth: 0.25,
      help: "Both still store new memories, but we hide all past meals from the part of the brain choosing an arm. A quarter of the missing food grows back.",
    },
    full: {
      recall: true,
      growth: 1,
      help: "Every patch fills to five right after each step. Both copies can remember earlier meals.",
    },
  };
  async function fetchData(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(path + " failed to load");
    return res.json();
  }
  const [data, weights] = await Promise.all([
    fetchData("bloom-data.json"),
    fetchData("feeding-brain.json"),
  ]);
  const brain = FeedingBrain.compile(weights);
  let mode = Object.hasOwn(modes, params.get("mode"))
    ? params.get("mode")
    : "ordinary";
  let index = Number(params.get("shore")) - 1;
  if (!Number.isInteger(index) || !data.worlds[index]) index = data.example;
  for (let i = 0; i < data.worlds.length; i++)
    id("shore").add(
      new Option(
        i === 2 ? "3 · First meal" : i === 1 ? "2 · A reversal" : String(i + 1),
        String(i + 1),
      ),
    );
  const figures = ["root", "stride"].map((name) => {
    const root = id(name),
      canvas = root.querySelector("canvas"),
      receipt = root.querySelector(".receipt");
    const gauges = ["Energy", "Health"].map((label) => {
      const g = document.createElement("div");
      g.className = label.toLowerCase();
      g.innerHTML = label + ' <b></b><span class="meter"><i></i></span>';
      root.querySelector(".gauges").append(g);
      return { value: g.querySelector("b"), fill: g.querySelector("i") };
    });
    return { canvas, receipt, gauges };
  });
  let world,
    bed,
    paths,
    first,
    limit,
    frame = 0,
    phase = 1,
    playing = false,
    last = 0,
    clock = 0,
    stopAt = 0,
    animation = 0,
    visible = true;
  const rowAt = (path, t) => path[Math.min(path.length - 1, t)];
  function summarize(r) {
    const n = r.action;
    if (!n)
      return (
        "<b>Waited</b> · " + signed(r.after[0] - r.before.stores[0]) + " energy"
      );
    const food = num(r.received) + " food";
    const outcome = r.damage
      ? '<span class="ouch">' + num(r.damage) + " harm</span>"
      : r.after[0] === r.before.stores[0]
        ? "energy steady"
        : signed(r.after[0] - r.before.stores[0]) + " energy";
    return "<b>Arm " + n + " · " + food + "</b> " + outcome;
  }
  function commentary() {
    const a = rowAt(paths[0], frame),
      b = rowAt(paths[1], frame);
    const chosen = index === data.example;
    if (frame === limit - 1) {
      const deaths = paths.filter((p) => !p.at(-1).alive);
      if (!deaths.length)
        return (
          "Both made it through all 48 steps. " +
          (chosen && mode !== "ordinary"
            ? "Choose Original to see what happened on the same shore."
            : "Try shore 2 or 3 to see a different ending.")
        );
      if (deaths.length === 2)
        return "Neither made it through 48 steps. A life ends when energy or health hits zero. Try a new shore or change how quickly the food grows back.";
      const rooted = a.alive;
      return (
        "Only the " +
        (rooted ? "rooted copy" : "walker") +
        " made it through all 48 steps. " +
        (rooted
          ? "Walking can carry the same brain into trouble. Compare shore 3."
          : "Try hiding past meal memories. How long can the rooted one survive?")
      );
    }
    if (frame < first)
      return "Both copies are waiting. Each step uses two energy and restores one health. Waiting too long can be as dangerous as eating a harmful meal.";
    if (frame === first)
      return a.damage
        ? "Both tried arm " +
            a.action +
            ". That meal supplied energy but hurt them. The walker has pulled itself onto the patch, putting different food within reach."
        : "Both ate from arm " +
            a.action +
            ". Only the walker moved. Each gold bead is one food. They spend two per step. Watch what grows back at that same arm.";
    if (chosen && mode === "ordinary") {
      if (frame >= 13)
        return "The rooted Nori ran out of energy at step 14 with full health. Try Hide memories to give the same brain another chance on this shore.";
      if (frame === 4)
        return "Arm 4 gave the rooted copy only 1.25 food this time. The walker found five at arm 3, but that meal hurt. Nori can feel a patch’s surface, never how much food is left.";
      if (frame >= 11)
        return "The walker alternates between two patches. Each now has time to grow back 2.19 food. That covers a step. The rooted copy gets only 1.25.";
      return "The rooted copy keeps opening arm 4. A harmless meal feels familiar, even when only 1.25 food has grown back. It spends two and loses 0.75 energy each time.";
    }
    if (chosen && mode === "blocked" && frame === 4)
      return "Without the memory, the rooted copy switches to arm 2. It gets five food. With the memory it tried arm 4 again and got only 1.25.";
    if (chosen && mode === "full" && frame >= 4 && frame <= 13)
      return "The rooted copy goes back to arm 4. This time the whole meal has grown back. The same preference now pays for itself.";
    if (!a.alive || !b.alive)
      return (
        (a.alive ? "The walker" : "The rooted copy") +
        " ran out of " +
        ((a.alive ? b : a).after[0] ? "health" : "energy") +
        ". Continue to see how far the other copy makes it."
      );
    if (a.damage || b.damage)
      return "A bad meal still gives energy. It also takes health. Each step repairs one unit of damage, even if Nori waits.";
    if (a.action && a.received < 2)
      return (
        "There was less than two food at arm " +
        a.action +
        " on the left. The rooted copy spent more than it ate. Can it make up the loss?"
      );
    return "The number on the glowing arm shows where Nori ate. The two brains started with the same weights, but now they have different experiences to remember.";
  }
  function inspect(t, side) {
    const path = paths[side];
    const step = Math.min(t, path.length - 1);
    const r = path[step],
      a = r.action;
    id("which").value = String(side);
    id("decisionStep").value = String(step + 1);
    id("decisionStep").max = String(path.length);
    text(
      id("when"),
      "Shore " +
        (index + 1) +
        " · " +
        (side ? "Walking" : "Rooted") +
        " · Step " +
        (step + 1),
    );
    text(
      id("decision"),
      !a
        ? "Why wait?"
        : r.recall[a - 1][2] > 0.5
          ? "Why go back for more?"
          : "What could Nori sense?",
    );
    const altered = sim.branch(world, brain, path, step);
    const change = altered[step];
    fork(path, altered, step);
    const food = r.food;
    const lines = r.probabilities.map((p, i) => {
      const chosen = a === i;
      const band = i ? r.sites[i - 1] : null;
      const chips = band
        ? '<div class="chips" role="img" aria-label="Six readings ' +
          band.map(num).join(", ") +
          '">' +
          band
            .map(
              (x) =>
                '<i style="background:hsl(' +
                (x > 0 ? 168 : 250) +
                " 36% " +
                (84 - 57 * Math.min(1, Math.abs(x))) +
                '%)"></i>',
            )
            .join("") +
          "</div>"
        : "—";
      const [good, bad, match] = i ? r.recall[i - 1] : [0, 0, 0];
      const label = !i
        ? "—"
        : !r.canRecall
          ? "Hidden"
          : match < 0.01
            ? "No match"
            : (good > bad ? "Safe " : "Harm ") + Math.round(match * 100) + "%";
      return (
        '<tr class="' +
        (chosen ? "selected" : "") +
        '"><th scope="row">' +
        (i ? "Arm " + i : "Wait") +
        (chosen ? ' <span aria-label="chosen">✓</span>' : "") +
        "</th><td>" +
        chips +
        "</td><td>" +
        label +
        '</td><td><span class="likelihood" style="--p:' +
        100 * p +
        '%">' +
        pct(p) +
        "</span></td><td>" +
        (i ? num(food[i - 1]) : "—") +
        "</td></tr>"
      );
    });
    html(id("readings"), lines.join(""));
    text(
      id("why"),
      a
        ? "Arm " + a + " gave " + num(r.received) + " food."
        : "Nori waited for a step.",
    );
    const energy = r.before.stores[0] + r.received - 2;
    text(
      id("calculation"),
      "Nori started with " +
        num(r.before.stores[0]) +
        " energy, " +
        (a ? "ate " + num(r.received) : "ate nothing") +
        " and spent two. " +
        (energy > 12
          ? "Energy stops at 12. "
          : energy <= 0
            ? "That used the last of its energy. "
            : "It finished with " + num(r.after[0]) + ". ") +
        (r.damage
          ? "The meal also did " +
            num(r.damage) +
            " damage. After healing one, health fell to " +
            num(r.after[1]) +
            "."
          : "Health " +
            (r.after[1] === r.before.stores[1]
              ? "stayed at 12."
              : "rose to " + num(r.after[1]) + ".")),
    );
    const from = pct(r.probabilities[a]),
      to = pct(change.probabilities[a]);
    const act = (n) => (n ? "arm " + n : "waiting");
    const diff = change.action !== a;
    const context = r.canRecall
      ? "Hide past meals for just this choice."
      : "Restore memory for just this choice.";
    text(
      id("thought"),
      context +
        " The chance of " +
        act(a) +
        (from === to
          ? " stays at " + from
          : " goes from " + from + " to " + to) +
        ". With the same random draw, Nori " +
        (diff ? "switches to " + act(change.action) : "makes the same choice") +
        ".",
    );
    const share = new URL(location.href);
    share.search = "";
    share.hash = "choice";
    share.searchParams.set("shore", index + 1);
    share.searchParams.set("step", step + 1);
    if (mode !== "ordinary") share.searchParams.set("mode", mode);
    if (side) share.searchParams.set("body", "walk");
    id("linkDecision").href = share.href;
  }
  function fork(original, changed, t) {
    const a = original[t],
      b = changed[t];
    const body = a.walk ? "walking" : "rooted";
    const mode = a.canRecall ? "Hide" : "Restore";
    id("forkStep").max = original.length;
    id("forkStep").value = t + 1;
    text(id("at"), "Step " + (t + 1));
    id("earlier").disabled = t === 0;
    id("later").disabled = t === original.length - 1;
    text(id("future"), mode + " memories on step " + (t + 1) + ".");
    const acts = (r) => (r.action ? "opens arm " + r.action : "waits");
    const action =
      a.action === b.action
        ? "Both copies " + (a.action ? "open arm " + a.action : "wait") + "."
        : "One " + acts(a) + ". The other " + acts(b) + ".";
    text(
      id("branchText"),
      "Take two copies of the " +
        body +
        " body. Change access to memory for one step in one copy. " +
        action +
        " From the next step on, both have the same abilities again.",
    );
    const outcome = (path) =>
      path.at(-1).alive
        ? "alive at 48"
        : (path.at(-1).after[0]
            ? "injured beyond recovery at "
            : "starved at ") + path.length;
    text(id("original"), "Unchanged · " + outcome(original));
    text(id("altered"), "Changed once · " + outcome(changed));
    const difference = changed.length - original.length;
    const consequence =
      difference === 0
        ? changed.every((r, i) => r.action === original[i].action)
          ? "Every choice stayed the same."
          : "The paths differ, but both lasted the same number of steps."
        : "The second copy lasted " +
          Math.abs(difference) +
          " step" +
          (Math.abs(difference) === 1 ? "" : "s") +
          (difference < 0 ? " less." : " longer.");
    text(
      id("forkCaption"),
      consequence +
        (t < original.length - 1
          ? " Try one step later."
          : " Try an earlier step."),
    );
    const svg = id("energy");
    svg.setAttribute(
      "aria-label",
      "Energy by step. " +
        id("original").textContent +
        ". " +
        id("altered").textContent +
        ".",
    );
    const x = (n) => 32 + 9 * n,
      y = (energy) => 124 - 8 * energy;
    const lines = (path, color, dash) => {
      const d = [
        "M",
        x(0),
        y(path[0].before.stores[0]),
        ...path.flatMap((r) => ["L", x(r.next.t), y(r.after[0])]),
      ].join(" ");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${dash ? 3 : 4}" stroke-dasharray="${dash ? "6 5" : "none"}" stroke-linejoin="round"/><circle cx="${x(path.length)}" cy="${y(path.at(-1).after[0])}" r="4.25" fill="${color}"/>`;
    };
    const grid = [0, 6, 12]
      .map(
        (n) =>
          `<path stroke="#c2d3c7" d="M32 ${y(n)}H464"/><text x="22" y="${y(n) + 5}" text-anchor="end">${n}</text>`,
      )
      .join("");
    const ticks = [0, 12, 24, 36, 48]
      .map(
        (n) =>
          `<text x="${x(n)}" y="147" text-anchor="middle">${n === 24 ? "Step 24" : n}</text>`,
      )
      .join("");
    svg.innerHTML = `<g font-size="14" fill="#425e54"><text x="32" y="16">Energy</text>${grid}${ticks}</g><rect x="${x(t) - 1}" y="24" width="11" height="103" fill="#edba52" opacity=".56"/>${lines(original, "#13614c", false)}${lines(changed, "#a44332", true)}`;
  }
  function meters(done) {
    for (let i = 0; i < 2; i++) {
      const path = paths[i],
        r = rowAt(path, frame),
        ended = frame >= path.length;
      const info = figures[i],
        stores = done || ended ? r.after : r.before.stores;
      info.gauges.forEach(({ value, fill }, j) => {
        text(value, num(stores[j]));
        fill.style.width = (100 * stores[j]) / 12 + "%";
      });
      const endedText =
        "<b>" +
        (r.after[0] ? "Too injured" : "Starved") +
        "</b> on step " +
        path.length;
      html(info.receipt, ended ? endedText : summarize(r));
      const summary =
        (i ? "Walking" : "Rooted") +
        " at step " +
        Math.min(frame + 1, path.length) +
        ". " +
        info.receipt.textContent +
        ". Energy " +
        num(stores[0]) +
        ", health " +
        num(stores[1]) +
        ".";
      info.canvas.setAttribute("aria-label", summary);
    }
  }
  function show(t, ph = 1) {
    frame = Math.max(0, Math.min(limit - 1, t));
    phase = ph;
    id("step").value = String(frame + 1);
    text(id("stepName"), "Step " + (frame + 1));
    id("back").disabled = frame === 0;
    id("forward").disabled = frame === limit - 1;
    meters(phase >= 0.45);
    text(id("story"), commentary());
    const explore =
      index === data.example && mode === "ordinary" && frame >= 13;
    text(id("peek"), explore ? "Change step 5 ↓" : "Inside this choice ↓");
    id("peek").href = explore ? "#fork" : "#choice";
    inspect(frame, +id("which").value);
    draw();
  }
  function draw() {
    figures.forEach(({ canvas }, i) =>
      BloomArt.draw(canvas, bed, world, paths[i], frame, phase, clock),
    );
  }
  function pause(finish = true) {
    playing = false;
    if (finish) {
      phase = 1;
      meters(true);
      draw();
    }
    text(
      id("play"),
      frame === limit - 1
        ? "Replay"
        : frame === stopAt - 1
          ? "Continue"
          : "Play",
    );
  }
  function play(start) {
    if (frame === limit - 1 && !start) start = true;
    playing = true;
    if (start) show(0, 0);
    else if (phase === 1) show(frame + 1, 0);
    text(id("play"), "Pause");
    last = performance.now();
    schedule();
  }
  function schedule() {
    if (
      !animation &&
      visible &&
      !document.hidden &&
      (playing || !reduced.matches)
    )
      animation = requestAnimationFrame(animate);
  }
  function animate(now) {
    animation = 0;
    if (!visible || document.hidden) return;
    const dt = Math.max(0, Math.min(0.12, (now - last) / 1000));
    if (!playing && dt < 0.04) {
      schedule();
      return;
    }
    last = now;
    if (!reduced.matches) clock += dt;
    if (playing) {
      const duration =
        frame < first
          ? 0.57
          : frame === first || frame === first + 1
            ? 1.94
            : frame === stopAt - 1
              ? 1.48
              : frame > 15
                ? 0.57
                : 1.05;
      const old = phase;
      phase = Math.min(1, phase + dt / duration);
      if (old < 0.45 && phase >= 0.45) meters(true);
      if (phase >= 1) {
        if (frame === limit - 1 || frame === stopAt - 1) pause();
        else show(frame + 1, 0);
      }
    }
    draw();
    schedule();
  }
  function loadExperiment(auto = false, init = null) {
    world = sim.load(data, index);
    bed = BloomArt.seabed(world);
    paths = [false, true].map((walk) =>
      sim.run(world, brain, { walk, ...modes[mode] }),
    );
    limit = Math.max(...paths.map((r) => r.length));
    stopAt = Math.min(...paths.map((r) => r.length));
    first = paths[0].findIndex((r) => r.action);
    if (first < 0) first = 0;
    id("step").max = String(limit);
    id("shore").value = String(index + 1);
    $("[data-mode]").forEach((b) =>
      b.setAttribute("aria-pressed", String(mode === b.dataset.mode)),
    );
    text(
      id("intervention"),
      "Each gold bead is one food. Each step costs two. " +
        modes[mode].help +
        " Nori feels the surface under each tip but can’t sense what’s left.",
    );
    show(init ?? first, auto ? 0 : 1);
    pause(!auto);
    if (auto) play(false);
  }
  id("play").disabled = false;
  id("play").onclick = () => (playing ? pause() : play(false));
  id("restart").onclick = () => {
    show(0);
    pause();
    if (!reduced.matches) play(true);
  };
  function seek(t) {
    show(t);
    pause();
  }
  id("step").oninput = () => seek(+id("step").value - 1);
  id("back").onclick = () => seek(frame - 1);
  id("forward").onclick = () => seek(frame + 1);
  function reload() {
    const u = new URL(location.href);
    u.search = "";
    u.searchParams.set("shore", index + 1);
    if (mode !== "ordinary") u.searchParams.set("mode", mode);
    u.hash = "watch";
    history.replaceState(null, "", u);
    loadExperiment(!reduced.matches);
    id("arena").scrollIntoView({
      block: "nearest",
      behavior: reduced.matches ? "instant" : "smooth",
    });
  }
  id("shore").onchange = () => {
    index = Number(id("shore").value) - 1;
    reload();
  };
  $("[data-mode]").forEach(
    (b) =>
      (b.onclick = () => {
        mode = b.dataset.mode;
        reload();
      }),
  );
  id("which").value = params.get("body") === "walk" ? "1" : "0";
  id("which").onchange = () => seek(frame);
  id("forkStep").oninput = () => seek(+id("forkStep").value - 1);
  id("earlier").onclick = () => seek(+id("forkStep").value - 2);
  id("later").onclick = () => seek(+id("forkStep").value);
  id("decisionStep").onchange = () => {
    const n = Number.parseInt(id("decisionStep").value, 10);
    seek(
      Number.isFinite(n)
        ? Math.min(n, paths[+id("which").value].length) - 1
        : frame,
    );
  };
  id("sample").onclick = () => {
    const path = paths[+id("which").value];
    const repeat = path.findIndex(
      (r, t) =>
        r.action &&
        path
          .slice(0, t)
          .some(
            (p) =>
              p.action && sim.address(p.contact) === sim.address(r.contact),
          ),
    );
    seek(repeat < 0 ? Math.min(first + 1, path.length - 1) : repeat);
  };
  id("peek").onclick = () => {
    if (id("peek").hash === "#fork") {
      id("which").value = "0";
      seek(4);
      location.hash = "fork";
      return false;
    }
    pause();
  };
  id("jump").onclick = () => seek(+id("decisionStep").value - 1);
  $(".ec-hero a,nav [href='#choice']").forEach(
    (a) => (a.onclick = () => seek(Math.min(first + 1, limit - 1))),
  );
  id("choice").onfocusin = () => {
    if (playing) pause();
  };
  const step = Number(params.get("step"));
  const specified = Number.isInteger(step) && step > 0;
  const details = location.hash === "#choice" || location.hash === "#fork";
  loadExperiment(
    !specified && !details && !reduced.matches,
    specified ? step - 1 : null,
  );
  if (details && !specified) seek(first + 1);
  if (details) id(location.hash.slice(1)).scrollIntoView();
  new ResizeObserver(() => draw()).observe(id("arena"));
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible) schedule();
  }).observe(id("arena"));
  document.addEventListener("visibilitychange", schedule);
  reduced.addEventListener("change", () => {
    if (reduced.matches) pause();
    schedule();
  });
  schedule();
})().catch((error) => {
  document.getElementById("story").textContent =
    "The brain could not load. Reload this page to try again, or read the study below.";
  console.error(error);
});

"use strict";
(() => {
  const $ = (id) => document.getElementById(id),
    all = (selector) => [...document.querySelectorAll(selector)];
  const M = TripMemory,
    D = DetourWorld,
    A = DetourArt;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const opt = new URLSearchParams(location.search),
    max = 12,
    pilot = 360101;
  const floor = (x, a, b) => Math.min(b, Math.max(a, Math.round(x)));
  const nParam = (name, standard, lo, hi) => {
    const i = Number(opt.get(name));
    return opt.has(name) && Number.isSafeInteger(i) && i >= lo && i <= hi
      ? i
      : standard;
  };
  const set = (el, word) => {
    if (el.textContent !== word) el.textContent = word;
  };
  const cue = (key, word) => set($(key), word);
  const spread = (x) => Array.from({ length: max }, (_, i) => x(i));
  const choice = (k, v) => new Option(v, k);
  const flip = (s) => (s === "upper" ? "lower" : "upper");
  const deck = {
    once: [5],
    same: [],
    false_meal: [5],
    three: [3, 6, 9],
    erase: [5],
  };
  const reports = ["real", "meal", "miss", "erase"];
  const colors = { changing: "gold", steady: "blue" };
  let raw,
    catalog,
    brain,
    history,
    field,
    pair,
    method,
    paths,
    signals,
    page,
    step,
    playing = false,
    cycle = false,
    frame,
    tick = 0,
    rest = 0;
  let branch,
    branches,
    cut = 0,
    branchFrame,
    branchTick = 0,
    racing = false;
  const walk = () => history[page - 1].trip;
  const item = (i = page) => history[i - 1];
  const had = (i) => !!item(i).trip.arrived;
  const short = (i) => (paths[i - 1] === "lower" ? "bottom" : "top");
  const changed = (i) => i > 1 && paths[i - 2] !== paths[i - 1];
  const isHazel = () => pair === pilot && method === "changing";
  const name = () =>
    isHazel()
      ? "Hazel"
      : pair === pilot
        ? "Cedar"
        : pair < 361000
          ? "Pilot " + (pair - 360100)
          : "Beetle " + (pair - 361000);
  const fillSchedules = (label) => {
    let initial = "lower";
    paths = spread((i) => {
      if (deck[label].includes(i + 1)) initial = flip(initial);
      return initial;
    });
    signals = spread((i) =>
      label === "erase"
        ? "erase"
        : label === "false_meal" && i === 4
          ? "meal"
          : "real",
    );
  };
  function reset() {
    page = 4;
    field = 1;
    pair = pilot;
    method = "changing";
    fillSchedules("once");
  }
  function read() {
    reset();
    page = nParam("trip", 4, 1, max);
    field = nParam("field", 2, 1, raw.fields.length) - 1;
    if (raw.seeds.includes(+opt.get("pair"))) pair = +opt.get("pair");
    if (opt.get("training") === "steady") method = "steady";
    if (Object.hasOwn(deck, opt.get("run"))) fillSchedules(opt.get("run"));
    if (/^[bt]{12}$/.test(opt.get("short")))
      paths = [...opt.get("short")].map((x) => (x === "t" ? "upper" : "lower"));
    if (/^[0-3]{11}$/.test(opt.get("signals")))
      signals = [...[...opt.get("signals")].map((x) => reports[+x]), "real"];
  }
  function plan() {
    for (const [k, v] of Object.entries(deck)) {
      let side = "lower";
      if (
        paths.every((s, i) => {
          if (v.includes(i + 1)) side = flip(side);
          const c =
            k === "erase"
              ? "erase"
              : k === "false_meal" && i === 4
                ? "meal"
                : "real";
          return side === s && (i === max - 1 || signals[i] === c);
        })
      )
        return k;
    }
    return "custom";
  }
  function url() {
    const q = new URLSearchParams({
      trip: page,
      field: field + 1,
      pair,
      training: method,
      step: Math.round(step),
    });
    if (plan() === "custom") {
      q.set("short", paths.map((x) => (x === "lower" ? "b" : "t")).join(""));
      q.set(
        "signals",
        signals
          .slice(0, -1)
          .map((x) => reports.indexOf(x))
          .join(""),
      );
    } else q.set("run", plan());
    q.set("compare", branch);
    if ($("scenario").value !== "once") q.set("test", $("scenario").value);
    const link = new URL(location.href);
    link.search = q;
    link.hash = "walk";
    return link.href;
  }
  function run() {
    brain = M.compile(raw.controllers[pair][method]);
    catalog = raw.fields[field];
    let state = M.initial();
    history = paths.map((s, i) => {
      const row = M.visit(brain, catalog[s], state, { report: signals[i] });
      state = row.next;
      return row;
    });
    A.portrait($("face"), colors[method]);
    cue("trail", method === "changing" ? "Gold" : "Blue");
    $("title").classList.toggle("blue", method === "steady");
    cue(
      "twin",
      method === "steady" ? "Try training with changes" : "Try steady training",
    );
    $("field").value = field + 1;
    $("pair").value = pair;
    $("method").value = method;
    $("schedule").value = plan();
  }
  function label(i) {
    return (
      "Trip " +
      i +
      ". " +
      (changed(i) ? "Logs swapped. " : "") +
      "Short route at the " +
      short(i) +
      ". " +
      (i <= page && !(i === page && step < walk().rows.length)
        ? had(i)
          ? "Meal."
          : "No meal."
        : "")
    );
  }
  function mark() {
    all("#history button").forEach((b, j) => {
      const num = j + 1,
        seen = num < page || (num === page && step >= walk().rows.length);
      b.classList.toggle("ate", seen && had(num));
      b.classList.toggle("miss", seen && !had(num));
      b.classList.toggle("change", changed(num));
      b.setAttribute("aria-label", label(num));
      if (num === page) b.setAttribute("aria-current", "step");
      else b.removeAttribute("aria-current");
      b.title = label(num);
    });
  }
  function tell() {
    const n = name(),
      t = page,
      end = step >= walk().rows.length;
    const old = t > 1 ? signals[t - 2] : "real";
    const expected = isHazel() && field === 1;
    const type = plan(),
      guided = expected && ["once", "false_meal"].includes(type);
    const meal = walk().arrived;
    let h,
      b,
      button = t < max ? "Try trip " + (t + 1) : "Start over",
      action = () => (t < max ? advance(t + 1) : $("reset").click());
    if (guided && t === 4) {
      h = "The usual route";
      b = end
        ? "Four trips, four meals. Hazel took the bottom path each time. What if the bottom log suddenly gets too long?"
        : "Hazel went around the bottom for three meals. Watch the route to the fourth, then swap the long and short logs.";
      button = "Swap the logs";
    } else if (guided && t === 5) {
      h = end ? "Dinner missed" : "The way gets longer";
      b = end
        ? "Hazel followed the old route and ran out of energy. With another 120 steps from the same start, will Hazel try the top?"
        : "The short way is now at the top. Hazel can feel wood only within reach. Watch which log the beetle follows.";
      button =
        type === "once" ? "Give Hazel another try" : "Report a meal and retry";
    } else if (guided && t === 6 && type === "once") {
      h = end ? "A change of route" : "After a miss";
      b = end
        ? "Hazel goes around the top and eats on step " +
          meal +
          ". Did the miss change the choice? Replay this trip with one false signal."
        : "Same ground, fresh energy. Only three numbers from past trips stay with Hazel. Will this walk end differently?";
      button = "Report a meal after trip 5";
      action = () => {
        signals[4] = "meal";
        advance(6, true);
      };
    } else if (guided && t === 6 && type === "false_meal") {
      h = end ? "Fooled by one signal" : "A false meal";
      b = end
        ? "Hazel followed the long log again. The only edit was the message after trip 5. Now let the brain hear that trip 6 really did fail."
        : "Trip 5 still failed. We told the brain it had eaten. Watch the same starting pose, the same wood and a different walk.";
      button = "Give the real result and retry";
    } else if (guided && t === 7) {
      h = end ? "Back to the berry" : "One more visit";
      b = end
        ? "The top path works again. You can change the logs on any trip or compare both versions of trip 6 below."
        : "The report from trip 6 matches what happened. Which path will Hazel take now?";
      button = "Change the logs yourself";
      action = () => {
        $("custom").open = true;
        $("custom").scrollIntoView({ block: "center" });
      };
    } else {
      h = end
        ? meal
          ? "A meal in " + meal + " steps"
          : "Out of energy"
        : changed(t)
          ? "The logs switched"
          : "A fresh start";
      const heard =
        old === "erase"
          ? "The three values were cleared. "
          : t === 1
            ? "The three values start at zero. "
            : old === "real"
              ? "The last trip ended " +
                (had(t - 1) ? "in a meal. " : "without a meal. ")
              : "The brain heard “" +
                (old === "meal" ? "meal" : "no meal") +
                "” after trip " +
                (t - 1) +
                ". ";
      b =
        heard +
        (end && meal
          ? n + " took the " + (walk().side === 1 ? "top" : "bottom") + " path."
          : "This time the " + short(t) + " path is shorter.");
      if (t < max && changed(t + 1))
        button = "Swap the logs for trip " + (t + 1);
    }
    cue("name", n);
    cue(
      "identity",
      method === "changing"
        ? "Trained with changing routes"
        : "Trained on steady ground",
    );
    cue("headline", h);
    cue("question", b);
    cue("go", button);
    $("go").onclick = action;
  }
  function clearFrame() {
    cancelAnimationFrame(frame);
    playing = false;
    cycle = false;
    rest = 0;
    tick = 0;
    cue("watch", "Play from trip 1");
  }
  function draw() {
    if (!history) return;
    const t = walk(),
      len = t.rows.length,
      atEnd = step >= len;
    let render = t;
    if (rest > 0 && step === 0 && changed(page) && !reduced.matches) {
      // Show the terrain edit while the beetle is still at the starting pose.
      const a = 1 - Math.min(1, rest / 720),
        f = a * a * (3 - 2 * a);
      const prior = item(page - 1).trip.world;
      const wood = t.world.wood.map((box, i) =>
        box.map((x, j) => prior.wood[i][j] * (1 - f) + x * f),
      );
      render = { ...t, world: { ...t.world, wood } };
    }
    A.display($("clearing"), render, step, {
      name: name(),
      color: colors[method],
      scent: true,
    });
    const left = Math.max(0, 120 - Math.round(step));
    cue("left", left + "");
    cue("title", "Trip " + page + " of 12");
    $("reserve").querySelector("b").style.cssText =
      "width:" +
      (100 * left) / 120 +
      "%;background:" +
      (left < 24 ? "#f3926d" : "#d5f47e");
    $("time").value = Math.round(step);
    cue("count", "Step " + Math.round(step));
    cue("play", playing ? "Pause" : atEnd ? "Replay" : "Play");
    $("clearing").setAttribute(
      "aria-label",
      label(page) +
        "Step " +
        Math.round(step) +
        ". Space plays or pauses. Arrows move one step.",
    );
  }
  function redraw() {
    draw();
    mark();
    tell();
  }
  function animate(now) {
    if (!playing) return;
    const dt = tick ? Math.min(80, now - tick) : 0;
    tick = now;
    if (rest > 0) {
      rest -= dt;
      if (rest <= 0 && step === walk().rows.length) {
        advance(page + 1, false, true);
        return;
      }
    } else
      step = Math.min(walk().rows.length, step + dt * (cycle ? 0.028 : 0.017));
    if (step === walk().rows.length && rest <= 0) {
      if (cycle && page < max) rest = 1020;
      else clearFrame();
      redraw();
    } else draw();
    if (playing) frame = requestAnimationFrame(animate);
  }
  function halt(to = step) {
    clearFrame();
    step = Math.max(0, Math.min(to, walk().rows.length));
    redraw();
  }
  function play(seq = false) {
    if (playing) return halt();
    stopRace();
    if (step >= walk().rows.length) step = 0;
    playing = true;
    cycle = seq;
    if (seq) cue("watch", "Pause series");
    tick = 0;
    rest = step === 0 ? (changed(page) ? 720 : 430) : 0;
    redraw();
    frame = requestAnimationFrame(animate);
  }
  function center() {
    const box = $("clearing").getBoundingClientRect();
    if (box.top < 0 || box.bottom > innerHeight)
      $("walk").scrollIntoView({ block: "start" });
  }
  function advance(t, rebuild = false, seq = false, initial = false) {
    clearFrame();
    stopRace();
    page = floor(t, 1, max);
    if (rebuild) run();
    const len = walk().rows.length;
    $("time").max = len;
    $("path").value = paths[page - 1];
    $("message").value = page > 1 ? signals[page - 2] : "real";

    $("message").disabled = page === 1;
    $("forget").disabled = page === 1;
    cue(
      "forget",
      page === 1
        ? "No memory yet"
        : signals[page - 2] === "erase"
          ? "Restore feedback"
          : "Clear memory before trip " + page,
    );
    cue("swap", "Swap the logs on trip " + page);
    cue("placeLabel", "Short route on trip " + page);
    cue(
      "messageLabel",
      page === 1 ? "No previous result" : "Report after trip " + (page - 1),
    );
    const seek = initial && opt.has("step");
    const below =
      initial && location.hash && !["#walk", "#app"].includes(location.hash);
    step = seek
      ? nParam("step", len, 0, len)
      : !seq && (reduced.matches || below)
        ? len
        : 0;
    const guided =
      isHazel() && field === 1 && ["once", "false_meal"].includes(plan());
    const defaultBranch =
      guided && page >= 4 && page <= 7 ? 6 : Math.max(2, page);
    const compare = initial
      ? nParam("compare", defaultBranch, 2, max)
      : defaultBranch;
    inspect(compare);
    if (!initial && !seq) center();
    if (!seek && !below && (!reduced.matches || seq)) play(seq);
    else redraw();
  }

  const fmt = (x) => x.toFixed(2).replace("-", "−");
  const angle = (trip) =>
    (trip.rows[0].decision.turn * D.anatomy.turn * 180) / Math.PI;
  const turn = (trip) => {
    const v = angle(trip);
    return Math.abs(v) < 0.05
      ? "straight"
      : Math.abs(v).toFixed(1) + "° " + (v < 0 ? "left" : "right");
  };
  function inspect(t) {
    stopRace();
    branch = floor(t, 2, max);
    const previous = item(branch - 1);
    const success = !!previous.trip.arrived;
    const scene = catalog[paths[branch - 1]];
    branches = [success, !success].map((report, i) => {
      const memory = brain.update(previous.before, report);
      const v = M.visit(brain, scene, memory);
      const trip = v.trip;
      const panel = i ? $("opposite") : $("real");
      const word = report ? "Meal" : "No meal";
      set(panel.querySelector("span"), "Told “" + word.toLowerCase() + "”");
      panel.querySelector("span").classList.toggle("miss", !report);
      set(
        panel.querySelector("b"),
        trip.arrived ? "Ate on step " + trip.arrived : "No meal in 120 steps",
      );
      set(
        panel.querySelector(".readout p"),
        trip.arrived
          ? "Took the " + (trip.side === 1 ? "top" : "bottom") + " path."
          : "The berry was still out of reach.",
      );
      panel.querySelector("button").onclick = () => {
        signals[branch - 2] = i ? (report ? "meal" : "miss") : "real";
        advance(branch, true);
      };
      panel
        .querySelector("canvas")
        .setAttribute(
          "aria-label",
          panel.querySelector("h3").textContent +
            ". " +
            panel.querySelector("b").textContent +
            ".",
        );
      const unit = all(".neural")[i];
      unit.innerHTML =
        "<h3>" +
        (i ? "False" : "Real") +
        " · " +
        word.toLowerCase() +
        "</h3><div>" +
        memory
          .map(
            (x) =>
              "<strong class='" +
              (x >= 0 ? "pos" : "neg") +
              "'>" +
              fmt(x) +
              "</strong>",
          )
          .join("") +
        "</div><small>Added to the four starting sums</small><b>" +
        brain.biases(memory).map(fmt).join(" · ") +
        "</b>";
      return trip;
    });
    cue("prior", previous.before.map(fmt).join("   ·   "));
    cue(
      "branchTitle",
      "After trip " + (branch - 1) + " · replay trip " + branch,
    );
    cue("pairedTrip", "Trip " + branch);
    cue(
      "fork",
      name() +
        (success ? " reached the berry" : " ran out of energy") +
        " on trip " +
        (branch - 1) +
        ". Give one copy that result. Give the other the opposite message. Both face the same logs on trip " +
        branch +
        ".",
    );
    const [a, b] = branches;
    const outcome =
      a.arrived && b.arrived
        ? "Both copies eat."
        : !a.arrived && !b.arrived
          ? "Both copies miss the meal."
          : a.arrived
            ? "Only the copy with the real result eats."
            : "Only the copy with the false result eats.";
    cue(
      "why",
      outcome +
        " The previous walk, the new ground and the trained connections are identical. Only the message entering memory changes.",
    );
    cue(
      "effect",
      "The first turn after the real result is " +
        turn(a) +
        ". After the false result it’s " +
        turn(b) +
        ". The beetles have the same six readings when they make that decision.",
    );
    $("earlier").disabled = branch === 2;
    $("later").disabled = branch === max;
    cut = Math.max(...branches.map((t) => t.rows.length));
    $("both").max = cut;
    paintPair();
  }
  function paintPair() {
    if (!branches) return;
    branches.forEach((r, i) => {
      const canvas = $(i ? "opposite" : "real").querySelector(".road");
      const x = branches[1 - i],
        p = Math.min(cut, x.rows.length);
      const companion = {
        last: A.pose(x, p),
        rows: x.rows.slice(0, Math.ceil(p)),
      };
      A.display(canvas, r, Math.min(cut, r.rows.length), {
        color: i ? "blue" : "gold",
        companion,
        small: true,
      });
    });
    $("both").value = Math.round(cut);
    cue("moment", "Step " + Math.round(cut));
    cue(
      "pairPlay",
      racing ? "Pause" : cut >= +$("both").max ? "Watch both" : "Continue",
    );
  }
  function stopRace() {
    racing = false;
    cancelAnimationFrame(branchFrame);
    branchTick = 0;
    if (branches) paintPair();
  }
  function race(now) {
    if (!racing) return;
    const dt = branchTick ? Math.min(80, now - branchTick) : 0;
    branchTick = now;
    cut = Math.min(+$("both").max, cut + dt * 0.016);
    if (cut >= +$("both").max) {
      stopRace();
      return;
    }
    paintPair();
    branchFrame = requestAnimationFrame(race);
  }
  function compare() {
    if (racing) return stopRace();
    halt();
    racing = true;
    branchTick = 0;
    if (cut >= +$("both").max) cut = 0;
    paintPair();
    branchFrame = requestAnimationFrame(race);
  }
  function summary() {
    const result = raw.summary;
    if (!result) return;
    $("results").hidden = false;
    const group = result.timelines;
    const n = result.pairs * result.starts;
    const rate = (x) => ((100 * x) / n).toFixed(1) + "%";
    const condition = $("scenario").value;
    const swaps = deck[condition];
    const list = spread((j) => {
      const b = document.createElement("button");
      const amounts = [
        group.changing[condition][j],
        group.steady[condition][j],
      ];
      b.classList.toggle("changed", swaps.includes(j + 1));
      b.innerHTML =
        amounts
          .map((x) => "<i style='height:" + (100 * x) / n + "%'></i>")
          .join("") +
        "<b>" +
        (j + 1) +
        "</b>";
      b.title =
        "Trip " +
        (j + 1) +
        ", changes " +
        rate(amounts[0]) +
        ", steady " +
        rate(amounts[1]);
      b.setAttribute("aria-label", b.title);
      b.onclick = () => {
        list.forEach((k, i) => k.setAttribute("aria-pressed", j === i));
        cue(
          "signalTitle",
          "Trip " +
            (j + 1) +
            (!swaps.length
              ? " · Same route"
              : swaps.includes(j + 1)
                ? " · The logs switch"
                : j + 1 < swaps[0]
                  ? " · Before the swap"
                  : " · After a swap"),
        );
        $("rate").innerHTML =
          "<b>" +
          rate(amounts[0]) +
          " with changes</b><b>" +
          rate(amounts[1]) +
          " steady</b>";
      };
      return b;
    });
    $("plot").replaceChildren(...list);
    list[5].click();
    const p = result.primary,
      a = result.means.changing,
      b = result.means.steady;
    const sentence = {
      once:
        "Across trips 6 to 8, the group trained with changes reached " +
        a.recovery.toFixed(1) +
        "% of meals. The group trained on steady ground reached " +
        b.recovery.toFixed(1) +
        "%. Training with changes did better in " +
        p.positive +
        " of 24 pairs.",
      same:
        "On trips 6 to 8, the group trained on steady ground reached " +
        b.same.toFixed(1) +
        "% of meals. The group trained with changes reached " +
        a.same.toFixed(1) +
        "%.",
      false_meal:
        "For the group trained with changes, success on trip 6 fell from " +
        a.true_sixth.toFixed(1) +
        "% with accurate feedback to " +
        a.false_sixth.toFixed(1) +
        "% when every brain heard “meal.”",
      erase:
        "Without the three values, the group trained with changes reached " +
        a.erased.toFixed(1) +
        "% of meals on trips 6 to 8. With memory they reached " +
        a.recovery.toFixed(1) +
        "%.",
      three:
        "On the first retries after each swap, trips 4, 7 and 10, the group trained with changes reached " +
        a.repeated.toFixed(1) +
        "% of meals. The group trained on steady ground reached " +
        b.repeated.toFixed(1) +
        "%.",
    };
    const explanation = {
      once: "What did flexibility cost? Choose Never swap to see which group does better on familiar ground.",
      same: "The advantage reverses when we swap the logs. A reliable first habit can be expensive to break.",
      false_meal:
        "No meal was added to the score. Only the report after trip 5 changed. Compare the next few trips with Swap before trip 5.",
      erase:
        "For the group trained on steady ground, forgetting helped. Success rose from " +
        b.recovery.toFixed(1) +
        "% to " +
        b.erased.toFixed(1) +
        "% over the same trips.",
      three:
        "Training ended after six trips. Watch what happens after the third swap, three trips past that horizon.",
    };
    cue("evidence", sentence[condition]);
    cue("limit", explanation[condition]);
    cue(
      "legend",
      "Select a trip. Each rate covers 24 brains on 512 starts each. " +
        (!swaps.length
          ? "Both logs stay put."
          : swaps.length === 3
            ? "The bars follow swaps before trips 3, 6 and 9."
            : "The gold line marks the swap before trip 5."),
    );
    $("walkTest").onclick = () => {
      reset();
      fillSchedules(condition);
      advance(condition === "three" ? 3 : condition === "once" ? 5 : 6, true);
    };
  }
  function profiles() {
    const samples = raw.summary?.individuals;
    if (!samples) {
      $("exceptions").hidden = true;
      return;
    }
    const count = samples.filter((p) => p.changed === 0).length;
    cue(
      "untouched",
      "For " +
        count +
        " of the " +
        samples.length +
        " beetles trained with changes, erasing memory didn’t change a single meal or miss in the test with one swap. Each still beat its partner. Look for the stars.",
    );
    $("roster").replaceChildren(
      ...samples.map((row, i) => {
        const b = document.createElement("button");
        b.innerHTML =
          "<strong>" +
          (i + 1) +
          (row.changed ? "" : " ★") +
          "</strong>" +
          [row.steady, row.changing, row.erased]
            .map((x) => "<span>" + x.toFixed(1) + "%</span>")
            .join("");
        b.title =
          "Try beetle " + (i + 1) + " trained with changes · run " + row.seed;
        b.setAttribute(
          "aria-label",
          b.title +
            ". Steady " +
            row.steady.toFixed(1) +
            " percent. Changing " +
            row.changing.toFixed(1) +
            " percent. Erased " +
            row.erased.toFixed(1) +
            " percent." +
            (row.changed ? "" : " No meals changed."),
        );
        b.classList.toggle("fixed", !row.changed);
        b.onclick = () => {
          reset();
          pair = row.seed;
          $("scenario").value = "once";
          summary();
          $("custom").open = true;
          advance(6, true);
        };
        return b;
      }),
    );
  }
  function initialize(data) {
    raw = data;
    read();
    $("pair").replaceChildren(
      ...raw.seeds.map((seed) =>
        choice(
          seed,
          (seed < 361000 ? "Pilot " : "Test ") + (seed % 100) + " · " + seed,
        ),
      ),
    );
    $("field").replaceChildren(
      ...raw.fields.map((_, i) => choice(i + 1, "Clearing " + (i + 1))),
    );
    $("history").replaceChildren(
      ...spread((i) => {
        const b = document.createElement("button");
        b.textContent = i + 1;
        b.onclick = () => advance(i + 1);
        return b;
      }),
    );
    $("play").onclick = () => play();
    $("time").oninput = (e) => halt(+e.target.value);
    $("clearing").onkeydown = (e) => {
      if (e.key === " ") {
        e.preventDefault();
        play();
      }
      if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
        e.preventDefault();
        halt(Math.round(step) + (e.key === "ArrowLeft" ? -1 : 1));
      }
    };
    $("reset").onclick = () => {
      reset();
      $("notice").hidden = true;
      $("custom").open = false;
      $("scenario").value = "once";
      summary();
      advance(page, true);
      inspect(6);
    };
    $("share").onclick = async () => {
      halt(Math.round(step));
      const share = url();
      try {
        await navigator.clipboard.writeText(share);
        cue("share", "Copied");
        setTimeout(() => cue("share", "Copy link"), 1750);
      } catch {
        $("notice").hidden = false;
        cue("notice", share);
      }
    };
    $("swap").onclick = () => {
      paths[page - 1] = flip(paths[page - 1]);
      advance(page, true);
    };
    $("forget").onclick = () => {
      if (page === 1) return;
      signals[page - 2] = signals[page - 2] === "erase" ? "real" : "erase";
      advance(page, true);
    };
    $("twin").onclick = () => {
      method = method === "changing" ? "steady" : "changing";
      advance(page, true);
    };
    $("path").onchange = (e) => {
      paths[page - 1] = e.target.value;
      advance(page, true);
    };
    $("message").onchange = (e) => {
      if (page < 2) return;
      signals[page - 2] = e.target.value;
      advance(page, true);
    };
    $("schedule").onchange = (e) => {
      const v = e.target.value;
      fillSchedules(v);
      advance(v === "false_meal" ? 6 : v === "three" ? 3 : 5, true);
    };
    $("pair").onchange = (e) => {
      pair = +e.target.value;
      advance(page, true);
    };
    $("method").onchange = (e) => {
      method = e.target.value;
      advance(page, true);
    };
    $("field").onchange = (e) => {
      field = +e.target.value - 1;
      advance(page, true);
    };
    $("watch").onclick = () => {
      if (cycle) halt();
      else {
        center();
        advance(1, false, true);
      }
    };
    $("back").onclick = center;
    $("examine").onclick = () => {
      halt();
      if (
        isHazel() &&
        field === 1 &&
        page <= 5 &&
        ["once", "false_meal"].includes(plan())
      )
        inspect(6);
    };
    $("try").onclick = () => {
      $("custom").open = true;
    };
    $("pairPlay").onclick = compare;
    $("both").oninput = (e) => {
      cut = +e.target.value;
      stopRace();
    };
    $("earlier").onclick = () => inspect(branch - 1);
    $("later").onclick = () => inspect(branch + 1);
    $("loading").hidden = true;
    $("app").hidden = false;
    advance(page, true, false, true);
    $("scenario").onchange = summary;
    if (Object.hasOwn(deck, opt.get("test")))
      $("scenario").value = opt.get("test");
    summary();
    profiles();
    const render = () => {
      A.portrait($("face"), colors[method]);
      draw();
      paintPair();
    };
    const resize = new ResizeObserver(render);
    resize.observe($("clearing"));
    resize.observe($("real").querySelector(".road"));
    document.fonts.ready.then(render);
    const observer = new IntersectionObserver((entries) => {
      for (const r of entries)
        if (!r.isIntersecting) {
          if (r.target === $("clearing")) {
            if (playing) halt();
          } else if (racing) stopRace();
        }
    });
    observer.observe($("clearing"));
    observer.observe($("memory"));
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        halt();
        stopRace();
      }
    });
    const section = location.hash.length > 1 ? $(location.hash.slice(1)) : null;
    if (section) {
      if (section.tagName === "DETAILS") section.open = true;
      section.scrollIntoView({ block: "start" });
    }
  }
  fetch("return-trips.json")
    .then((r) => {
      if (!r.ok) throw Error("Missing training data");
      return r.json();
    })
    .then(initialize)
    .catch((e) => {
      $("loading").hidden = false;
      cue("loading", "Couldn’t start the walk. Please reload. " + e.message);
      console.error(e);
    });
})();

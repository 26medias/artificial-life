// The diagram is a reader of the real controller's decisions. The chase
// carries consequences forward. The microscope freezes a single input.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const D = PondDecision,
    W = PondWorld;
  const { swimmer, dot, tag, trail, halo, mix, ramp, tau } = Encounter;
  const pi = Math.PI;
  const terms = ["eye", "book", "pool", "motor", "body"];
  const cards = [...document.querySelectorAll("[data-part]")];
  const phases = [
    [0, "The return", 0],
    [2.7, "Aiming", 3],
    [5.5, "The charge", 12],
    [8.4, "Closing in", 22],
    [10, "Passing", 27],
    [13.6, "Outcome", 39],
  ];
  const schedules = [
    ["never", "Never use it"],
    ["aim", "Only as the biter aims"],
    ["rush", "Only when it charges"],
    ["gap", "Hide it for the first second of the charge"],
    ["first", "Only on the first move"],
  ];
  const choices = new Map(schedules);
  const params = new URLSearchParams(location.search);
  let brain,
    clips,
    reference,
    read = params.get("warning") !== "off";
  let part = terms.includes(params.get("part")) ? params.get("part") : "motor";
  const clampMoment = (x) =>
    Number.isInteger(+x) && +x >= 1 && +x <= D.end ? +x : 13;
  let moment = clampMoment(params.get("step"));
  const dir = (a) =>
    [
      "right",
      "down right",
      "down",
      "down left",
      "left",
      "up left",
      "up",
      "up right",
    ][((Math.round((4 * a) / pi) % 8) + 8) % 8];
  const degrees = (a) => (180 * a) / pi;
  const angleBetween = (a, b) => Math.abs(degrees(W.turn(a, b)));
  const pc = (x) => Math.round(x * 100) + "%";
  const decimals = (x, d = 2) => Number(x).toFixed(d);
  const radial = (center, angle, dist) => [
    center[0] + dist * Math.cos(angle),
    center[1] + dist * Math.sin(angle),
  ];
  function line(c, a, b, col, width = 3) {
    trail(c, [a, b], col, width, []);
  }
  function arrow(c, x, y, angle, start, length, color, width = 4) {
    if (length < 2) return;
    const head = radial([x, y], angle, start + length);
    line(c, radial([x, y], angle, start), head, color, width);
    const tip = Math.min(length * 0.52, width * 2.5);
    for (const side of [-0.61, 0.61])
      line(c, head, radial(head, angle + pi + side, tip), color, width);
  }
  function jaws(c, x, y, r, phi, t, rush = false) {
    c.save();
    c.translate(x, y);
    c.scale(r / 25, r / 25);
    PondArt.biter(c, phi, t, rush);
    c.restore();
  }
  function swim(c, x, y, r, phi, t, power = 0.25, hurt = false) {
    swimmer(c, 1, x, y, phi, r, t, { hurt, effort: power, blink: false });
  }
  function scene({ c, w, h, t }, record, lower, clock) {
    const last = record.step;
    const n = Math.min(last, Math.floor(clock) + 1),
      frame = record.frames[n - 1];
    const f = Math.min(1, clock - (n - 1));
    const finished = clock >= last;
    const bitten = finished && record.outcome === "bite";
    const scale = Math.min(w / 6.8, (h / 2 - 63) / 1.53);
    const xy = (p) => [
      w / 2 + (p.x - 3.05) * scale,
      h / 4 + 8 + (p.y - 2.34) * scale,
    ];
    const at = (k) => {
      const a = frame.before[k],
        b = frame.after[k];
      return [
        ...xy({ x: mix(a.x, b.x, f), y: mix(a.y, b.y, f) }),
        a.phi + f * W.turn(a.phi, b.phi),
      ];
    };
    c.save();
    if (lower) c.translate(0, h / 2);
    c.beginPath();
    c.rect(0, 0, w, h / 2);
    c.clip();
    const [x, y, phi] = at("pip"),
      [hx, hy, ha] = at("hunter");
    const size = w < 600 ? 19 : 17;
    const path = record.frames.slice(0, n).map((frame) => xy(frame.before.pip));
    trail(c, [...path, [x, y]], "#fdf7c3", 3.4, [4, 7]);
    if (n <= 12)
      trail(
        c,
        [
          [hx, hy],
          [x, y],
        ],
        "#fe9191ac",
        2,
        [4, 9],
      );
    else {
      const start = xy(record.frames[12].before.hunter);
      trail(c, [start, [hx, hy]], "#ff9b89", 2.5, [4, 7]);
    }
    const r = scale * 0.227;
    halo(c, x, y, 2.8 * r, bitten ? "255,130,103" : "243,246,169", 0.52);
    jaws(c, hx, hy, 1.19 * r, ha, t, n > 12);
    swim(c, x, y, r, phi, t, frame.target.length, bitten);
    if (bitten) Encounter.bite(c, x, y, t, r * 1.3);
    if (!finished)
      arrow(
        c,
        x,
        y,
        frame.target.direction,
        1.25 * r,
        65 * frame.target.length,
        "#fff494",
        4,
      );
    const title = lower ? "Your copy" : "Pip";
    const note = frame.read ? "warning on" : "warning off";
    tag(
      c,
      w * 0.223,
      25,
      title + " · " + note,
      frame.read ? "#dcffd6" : "#fff1c9",
      "#18392d",
      size,
      false,
    );
    if (finished)
      tag(
        c,
        w * 0.79,
        25,
        bitten ? "Bitten · " + n : "Escaped",
        bitten ? "#ffdbce" : "#d9ffd0",
        bitten ? "#8a2619" : "#1e5229",
        size,
        false,
      );
    else tag(c, w * 0.824, 25, "Move " + n, "#0d3936", "#fffae9", size, false);
    c.restore();
  }
  function script(mode, stage) {
    const early = mode === "aim" || mode === "gap";
    const rescued = mode === "rush";
    if (!stage)
      return early || mode === "first"
        ? [
            "They start together.",
            "Both copies can read the bite warning on their first move. The yellow arrow shows where the brain asks the body to go.",
          ]
        : [
            "Both aim left.",
            "They see the same biter. The first difference is how hard each one pushes. The longer yellow arrow shows a stronger request.",
          ];
    if (stage === 1)
      return early
        ? [
            "Two identical paths.",
            "The biter spends a second aiming. Both swimmers can still use the warning. Watch what happens when the biter starts moving.",
          ]
        : [
            "One turns back.",
            "The bottom swimmer turns toward the biter. Its eyes work normally, but the old bite can’t influence its steering right now.",
          ];
    if (stage === 2)
      return rescued
        ? [
            "The warning returns.",
            "The biter is moving. The bottom swimmer suddenly asks for a sharp turn. Its body needs several strokes to catch up.",
          ]
        : early
          ? [
              "Now the warning is gone.",
              "As the biter charges, your copy loses access to the record of the bite. The yellow arrows begin to point in different directions.",
            ]
          : [
              "The biter lunges.",
              "The biter has picked a direction. It can no longer turn. Each copy of Pip can still change course.",
            ];
    if (stage === 3)
      return rescued
        ? [
            "Turning just in time.",
            "The bottom swimmer has turned back away from the biter. Watch whether the jaws touch it.",
          ]
        : early
          ? [
              mode === "gap"
                ? "Two moves left in the gap."
                : "The jaws close in.",
              mode === "gap"
                ? "The warning will return on move 25. Can the body turn fast enough?"
                : "Your copy still can’t read the warning. It’s losing the lead it had.",
            ]
          : [
              "Bitten on move 22.",
              "The bottom pond freezes at the bite. The top swimmer is still moving. Look at the growing space between the two trails.",
            ];
    if (stage === 4)
      return rescued
        ? [
            "Both are still moving.",
            "The second swimmer took a different route. The biter continues straight along its chosen path.",
          ]
        : [
            "Only Pip is still swimming.",
            mode === "gap"
              ? "Your copy got its warning back on move 25. Two moves later it was bitten."
              : "Your copy’s pond stopped at the bite. Pip is still steering out of reach.",
          ];
    return {
      never: [
        "The warning helped.",
        "Pip escaped. The other swimmer got bitten on move 22. Try letting it use the warning only once the biter charges.",
      ],
      first: [
        "One move wasn’t enough.",
        "Your swimmer got the same first move as Pip. Both initially swam left, but it turned back and got bitten on move 22.",
      ],
      aim: [
        "A good start, then a bite.",
        "Your copy kept up while the biter aimed. It lost the warning on move 13 and got bitten on move 27.",
      ],
      rush: [
        "Both got away.",
        "Your copy managed to escape even though it only got the warning back as the biter began to charge. Try hiding it during the charge instead.",
      ],
      gap: [
        "A late warning.",
        "The warning came back on move 25. The biter caught your copy on move 27. Here it mattered more to have the warning during the charge.",
      ],
    }[mode];
  }
  let counts;
  function evidence(mode) {
    if (!counts) return;
    const pip = counts.networks["197011"];
    for (const [suffix, key] of [
      ["fixed", "full"],
      ["var", mode],
    ]) {
      const rates = [
        ["pip", (100 * pip.escapes[key]) / pip.eligible],
        ["all", counts.meanEscapePercent[key]],
      ];
      for (const [row, rate] of rates) {
        const el = $(row + "-" + suffix);
        el.style.setProperty("--rate", rate + "%");
        el.textContent = rate.toFixed(1) + "%";
      }
    }
    $("chosen-time").textContent = "Your timing · " + choices.get(mode);
  }
  const player = Encounter.mount({
    steps: phases,
    choices: schedules,
    select: evidence,
    initial: choices.has(params.get("use")) ? params.get("use") : "never",
    question: "When can your copy use the warning?",
    render(sceneData) {
      const { mode, stage, amount, c, w, h } = sceneData;
      const time = mix(
        phases[stage][2],
        phases[stage + 1]?.[2] ?? D.end,
        amount,
      );
      scene(sceneData, reference, false, time);
      scene(sceneData, clips.get(mode), true, time);
      line(c, [0, h / 2], [w, h / 2], "#fcfed780", 2);
      return script(mode, stage);
    },
    explain:
      "<strong>Watch the yellow arrows.</strong> They show the direction and strength of each steering request. A white trail shows where the body actually went. These 39 moves take 3¼ seconds in <a href='vivarium.html'>Pip’s pond</a>. We’ve slowed them down here. The biter aims for one second before charging in a straight line.",
    more: "Trace a single decision",
  });
  fetch("timing.json")
    .then((r) => r.json())
    .then((data) => {
      counts = data;
      evidence(player.choice);
    })
    .catch(() => {
      $("chosen-time").textContent =
        "The study has the escape rates for all six choices.";
    });

  // One actual, fixed history. The first diagram always shows the very same
  // light in both readings. The change below is local to a single stroke.
  function prepare(canvas, w, h) {
    if (canvas.width !== w * 2 || canvas.height !== h * 2) {
      canvas.width = w * 2;
      canvas.height = h * 2;
    }
    const c = canvas.getContext("2d");
    c.setTransform(2, 0, 0, 2, 0, 0);
    c.clearRect(0, 0, w, h);
    c.lineCap = "round";
    c.lineJoin = "round";
    return c;
  }
  function label(
    c,
    x,
    y,
    text,
    color = "#fffce7",
    size = 19,
    align = "center",
  ) {
    c.font = "650 " + size + "px 'DM Sans', sans-serif";
    c.textAlign = align;
    c.textBaseline = "middle";
    c.fillStyle = color;
    c.fillText(text, x, y);
  }
  function box(c, x, y, w, h, r, fill) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
  }
  function bands(c, x, y, w, h, a) {
    for (let i = 0; i < 6; i++) {
      const v = a[i],
        ht = Math.max(2, (Math.abs(v) * h) / 2);
      box(
        c,
        x + (i * w) / 6,
        y + h / 2 - (v > 0 ? ht : 0),
        w / 6 - 3,
        ht,
        2,
        v > 0 ? "#c9ff9a" : "#ffad9e",
      );
    }
    line(c, [x - 2, y + h / 2], [x + w - 3, y + h / 2], "#d6f0d283", 1.2);
  }
  function rays(c, x, y, r, seen, small = false) {
    for (let i = 0; i < 64; i++) {
      const a = (i * tau) / 64;
      const on = seen.includes(i);
      const color = on
        ? small
          ? "#9d4b1b"
          : "#ffdc65"
        : small
          ? "#3e786c9e"
          : "#e4fff16c";
      line(
        c,
        radial([x, y], a, r * (on ? 0.53 : 0.77)),
        radial([x, y], a, r),
        color,
        on ? (small ? 2.5 : 5) : small ? 1.2 : 2.5,
      );
    }
  }
  const tones = ["#fdc26d", "#9decc1", "#c1c1ff", "#fc9f99"];
  function bars(c, x, y, w, h, data, small = false, previous = null) {
    for (let i = 0; i < 4; i++) {
      const bar = x + ((i + 0.5) * w) / 4,
        span = small ? 19 : 51;
      box(c, bar - span / 2, y, span, h, 7, small ? "#e4e9df" : "#133631");
      const amt = data[i] * h;
      if (amt > 0) box(c, bar - span / 2, y + h - amt, span, amt, 6, tones[i]);
      if (!small) {
        const from = y + (1 - previous[i]) * h;
        line(
          c,
          [bar - span / 2 - 5, from],
          [bar + span / 2 + 5, from],
          "#fff9dd",
          2.6,
        );
        label(c, bar, y - 23, pc(data[i]), tones[i], 24);
        label(c, bar, y + h + 26, "Signal " + (i + 1), "#f9fee8", 18);
      }
    }
  }
  const dial = (c, x, y, r, col) => {
    dot(c, x, y, r, null, col, 1.15);
    for (let i = 0; i < 8; i++)
      line(
        c,
        radial([x, y], (i * pi) / 4, r * 0.86),
        radial([x, y], (i * pi) / 4, r),
        col,
        1.9,
      );
  };
  function brief(type, canvas, context) {
    const { seen, selected, frame } = context;
    const c = prepare(canvas, 162, 82);
    const { target, reply, body } = selected;
    const a = target.direction;
    if (type === "eye") {
      rays(c, 81, 41, 38, seen, true);
      swim(c, 81, 41, 16, frame.before.pip.phi, 1.3);
      return seen.length + " lit directions";
    }
    if (type === "book") {
      jaws(c, 63, 41, 22, -pi * 0.93, 1.2);
      const col = read ? "#a43a32" : "#647b74";
      dot(c, 106, 42, 18, read ? "#ffdfcd" : "#e1ece4", col, 2);
      label(c, 106, 43, read ? "!" : "×", col, 25);
      return read ? "Bite recalled" : "Bite hidden";
    }
    if (type === "pool") {
      bars(c, 24, 9, 114, 64, reply.state.pool, true);
      return "4 levels";
    }
    if (type === "motor") {
      dial(c, 81, 41, 37, "#94b195");
      dot(c, 81, 41, 3, "#135b49");
      arrow(c, 81, 41, a, 2, 36 * target.length, "#135b49", 4.8);
      return pc(target.length) + " " + dir(a);
    }
    halo(c, 81, 41, 43, "211,228,114", 0.5);
    swim(c, 81, 41, 24, body.phi, 1.17, body.effort);
    return "Facing " + dir(body.phi);
  }
  function eyeView(c, { seen, frame, ray }) {
    const a = frame.before.pip.phi;
    rays(c, 161, 154, 120, seen);
    swim(c, 161, 154, 44, a, 1.3);
    label(c, 421, 54, "Light at ray " + (ray + 1));
    bands(c, 329, 81, 188, 140, frame.obs.spectrum.slice(6 * ray, 6 * ray + 6));
    label(c, 421, 239, "6 measurements", "#f9fde2", 17);
  }
  function memoryView(c, { frame, ray }) {
    const row = frame.state.book.find((r) => r.effect[1] > 0);
    for (const [x, hdr, a] of [
      [143, "Seen now", frame.obs.spectrum.slice(6 * ray, 6 * ray + 6)],
      [405, "Earlier bite", row.key],
    ]) {
      label(c, x, 51, hdr);
      bands(c, x - 87, 70, 174, 140, a);
    }
    tag(
      c,
      275,
      244,
      read ? "This pattern matches a bite" : "The record is still stored",
      "#fff1cd",
      "#483213",
      19,
      false,
    );
    if (read) arrow(c, 243, 140, 0, 0, 56, "#ffdc65", 4);
    else {
      line(c, [257, 123], [291, 157], "#ffa990", 5);
      line(c, [257, 157], [291, 123], "#ffa990", 5);
    }
  }
  function motorView(c, { selected, alternate }) {
    const x = 160,
      y = 151;
    const p = selected.reply.probabilities;
    for (let i = 1; i < 9; i++) {
      const a = ((i - 1) * pi) / 4;
      line(c, radial([x, y], a, 18), radial([x, y], a, 91), "#fbffe657", 2);
      line(
        c,
        radial([x, y], a, 18),
        radial([x, y], a, 18 + p[i] * 73),
        "#a4eac5",
        9,
      );
      label(c, ...radial([x, y], a, 118), pc(p[i]), "#e5fff2", 18);
    }
    dot(c, x, y, 17, "#294b46");
    label(c, x, y, pc(p[0]), "#e6fff9", 14);
    label(c, 410, 42, "Combined push");
    dial(c, 410, 159, 87, "#e7ffe779");
    for (const r of [alternate, selected]) {
      const own = r === selected;
      arrow(
        c,
        410,
        159,
        r.target.direction,
        3,
        87 * r.target.length,
        own ? "#ffe570" : "#dddcd2aa",
        own ? 5.3 : 3.4,
      );
    }
    dot(c, 410, 159, 4, "#fffce8");
    label(
      c,
      410,
      276,
      pc(selected.target.length) + " " + dir(selected.target.direction),
      "#ffe570",
      20,
    );
  }
  function bodyView(c, { frame, selected }) {
    const b = frame.before.pip;
    for (const [x, name, phi, speed] of [
      [152, "Before", b.phi, b.speed],
      [397, "After one stroke", selected.body.phi, selected.body.speed],
    ]) {
      label(c, x, 36, name);
      dial(c, x, 150, 80, "#dcffe871");
      arrow(
        c,
        x,
        150,
        selected.target.direction,
        51,
        50 * selected.target.length,
        "#ffdc65",
        5,
      );
      swim(c, x, 150, 33, phi, 1.3, speed);
      label(c, x, 267, decimals(speed) + " units/s", "#d6ffdf", 18);
    }
  }
  function active(frame) {
    const on = D.probe(brain, frame, true),
      off = D.probe(brain, frame, false);
    const seen = [];
    for (let i = 0; i < 64; i++) {
      if (frame.obs.spectrum.subarray(i * 6, i * 6 + 6).some((x) => x !== 0))
        seen.push(i);
    }
    if (!seen.length) throw Error("No surface in view.");
    const ray = seen.reduce((a, b) =>
      on.reply.attention[a] >= on.reply.attention[b] ? a : b,
    );
    return {
      frame,
      seen,
      ray,
      on,
      off,
      selected: read ? on : off,
      alternate: read ? off : on,
    };
  }

  const stationNames = ["Eye", "Memory", "Slow signals", "Steering", "Body"];
  function describe({ frame, seen, ray, selected, on, off }) {
    const gap = angleBetween(on.target.direction, off.target.direction);
    const d = angleBetween(on.body.phi, off.body.phi);
    const peak = Math.max(
      ...on.reply.state.pool.map((x, i) =>
        Math.abs(x - off.reply.state.pool[i]),
      ),
    );
    const recall = selected.reply.records[3 * ray + 1];
    const grade = (n) => (n < 1 ? "less than 1°" : Math.round(n) + "°");
    const turn = angleBetween(frame.before.pip.phi, selected.body.phi);
    const results = {
      eye: [
        seen.length + " directions pick up light.",
        "Each spoke is one direction around Pip. Only the gold ones see the biter. Each reports six numbers. Pip’s visual network compares this view with the last three to detect motion.",
        "Hiding the warning leaves all four views exactly the same. Pip gets no label saying which object can bite.",
        "Gold spokes carry a signal. The bars show one spoke’s six readings.",
      ],
      book: [
        read ? "A familiar pattern." : "A warning out of reach.",
        "After a touch, Pip keeps a pattern of light with the food or injury it received. This pattern matches the earlier bite. We can block that one lookup while keeping the fruit memory.",
        "The injury signal from this direction is " +
          decimals(recall) +
          " on a scale from 0 to 1. " +
          (read
            ? "Try hiding the warning and watch steering."
            : "The old record stays in memory. Let Pip read it again."),
        "Green bars are positive and coral bars are negative. Pip matches the whole pattern.",
      ],
      pool: [
        "Four signals linger.",
        "A small neural network reads recent sights, contact memories, energy and health. It adjusts four signals that build up and fade like hormones. Their roles were learned. We haven’t named any one of them fear.",
        "Hiding this memory for one decision changes these levels by " +
          (peak < 0.0005
            ? "less than 0.001"
            : "up to about " + decimals(peak, 3)) +
          " on a scale from 0 to 1. Memory also reaches steering directly.",
        "White marks show the previous levels. The colored bars show the new ones.",
      ],
      motor: [
        gap < 5
          ? "Nearly the same direction."
          : "A " + Math.round(gap) + "° change in aim.",
        "The network gives a weight to eight directions and to resting. The body combines them into one request. Opposing directions cancel. The percentage under the arrow shows how strong the combined push is.",
        "With the warning, the request is " +
          pc(on.target.length) +
          " " +
          dir(on.target.direction) +
          ". Without it, " +
          pc(off.target.length) +
          " " +
          dir(off.target.direction) +
          ". " +
          (moment === 1
            ? "Compare that with move 13."
            : "Try the first move for comparison."),
        "Left shows all nine weights, with rest in the center. The gold arrow is your choice. Gray shows the other setting.",
      ],
      body: [
        "A turn takes time.",
        "Pip can turn about 25° per stroke at most. Aiming far away from its current direction slows it down. This time the body turns " +
          grade(turn) +
          " and moves at " +
          decimals(selected.body.speed) +
          " units per second.",
        "The two requests differ by " +
          grade(gap) +
          ". After one stroke the actual headings differ by " +
          grade(d) +
          ". The new position changes what Pip sees next.",
        "The yellow arrow shows the request. Pip’s nose shows the actual heading.",
      ],
    };
    return results[part];
  }
  function raw({ on, off, frame, ray, seen }) {
    const fixed = (a) => Array.from(a, (v) => decimals(v, 3)).join(", ");
    const group = (name, rows) =>
      "<table><caption>" +
      name +
      "</caption><thead><tr><th scope='col'>Measurement</th><th scope='col'>With warning</th><th scope='col'>Hidden</th></tr></thead><tbody>" +
      rows
        .map(
          ([name, fn]) =>
            "<tr><th scope='row'>" +
            name +
            "</th><td>" +
            fn(on) +
            "</td><td>" +
            fn(off) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>";
    const vec = (a) => "(" + decimals(a.x, 3) + ", " + decimals(a.y, 3) + ")";
    const recordings = frame.state.panoramas.concat(...frame.obs.spectrum);
    const row = ray * 6;
    const rawFrames = Array.from(
      { length: 4 },
      (_, i) =>
        "<li><code>" +
        fixed(recordings.slice(i * 384 + row, i * 384 + row + 6)) +
        "</code></li>",
    ).join("");
    $("raw-content").innerHTML =
      "<p><b>Ray " +
      (ray + 1) +
      " on decision " +
      moment +
      ".</b> Of the " +
      seen.length +
      " lit directions, this one carried the most steering weight with the warning available. The same ray is used for both columns. We count clockwise from the right.</p>" +
      "<p>Six light measurements per frame, oldest first</p><ol class='values'>" +
      rawFrames +
      "</ol>" +
      "<p>The visual encoder turned the four frames and their surroundings into sixteen features for this ray. Both copies get exactly these values before the steering network combines them with memory.</p><p class='values'><code>" +
      fixed(on.reply.encoded.slice(16 * ray, 16 * ray + 16)) +
      "</code></p>" +
      group("Sight and memory", [
        ["Food recalled", (x) => decimals(x.reply.records[3 * ray], 3)],
        ["Injury recalled", (x) => decimals(x.reply.records[3 * ray + 1], 3)],
        ["Weight in the regulator", (x) => pc(x.reply.glandAttention[ray])],
        ["Weight in steering", (x) => pc(x.reply.attention[ray])],
      ]) +
      group(
        "Slow signals after the update",
        tones.map((_, i) => [
          "Signal " + (i + 1),
          (x) => decimals(x.reply.state.pool[i], 4),
        ]),
      ) +
      group(
        "Movement weights",
        [
          "Rest",
          "Right",
          "Down right",
          "Down",
          "Down left",
          "Left",
          "Up left",
          "Up",
          "Up right",
        ].map((name, i) => [
          name,
          (x) => decimals(100 * x.reply.probabilities[i], 2) + "%",
        ]),
      ) +
      group("The next stroke", [
        ["Requested push", (x) => vec(x.target)],
        ["Strength", (x) => decimals(x.target.length, 3)],
        [
          "Change in heading",
          (x) =>
            decimals(degrees(W.turn(frame.before.pip.phi, x.body.phi)), 2) +
            "°",
        ],
        ["Body speed", (x) => decimals(x.body.speed, 3)],
      ]) +
      "<p>Positive x points right. Positive y points down. Positive angles turn clockwise. Speed is in pond units per second. The pond is 7.6 units wide.</p>";
  }

  function refresh() {
    if (!reference) return;
    const index = terms.indexOf(part);
    const frame = reference.frames[moment - 1];
    const ctx = active(frame);
    $("brain-step").value = moment;
    $("at").textContent = moment;
    $("with").setAttribute("aria-pressed", read);
    $("without").setAttribute("aria-pressed", !read);
    for (const card of cards) {
      const name = card.dataset.part;
      card.setAttribute("aria-pressed", part === name);
      card.querySelector("strong").textContent = brief(
        name,
        card.querySelector("canvas"),
        ctx,
      );
    }
    const view = prepare($("inside-view"), 550, 300);
    if (part === "eye") eyeView(view, ctx);
    if (part === "book") memoryView(view, ctx);
    if (part === "pool")
      bars(
        view,
        54,
        69,
        442,
        165,
        ctx.selected.reply.state.pool,
        false,
        frame.state.pool,
      );
    if (part === "motor") motorView(view, ctx);
    if (part === "body") bodyView(view, ctx);
    const [title, body, diff, key] = describe(ctx);
    $("station").textContent = stationNames[index] + " · Move " + moment;
    $("part-name").textContent = title;
    $("inside-view").setAttribute("aria-label", title);
    $("explanation").textContent = body;
    $("difference").textContent = diff;
    $("detail-key").textContent = key;
    $("next-part").textContent =
      index === 4
        ? "Back to the eye ↗"
        : "Next · " + stationNames[index + 1] + " →";
    if (document.querySelector(".raw").open) raw(ctx);
  }
  const step = (n) => {
    moment = clampMoment(n);
    refresh();
  };
  $("brain-step").oninput = (e) => step(e.target.valueAsNumber);
  for (const e of document.querySelectorAll("[data-tick]"))
    e.onclick = () => step(e.dataset.tick);
  for (const card of cards)
    card.onclick = () => {
      part = card.dataset.part;
      refresh();
    };
  $("next-part").onclick = () => {
    part = terms[(terms.indexOf(part) + 1) % terms.length];
    refresh();
  };
  $("with").onclick = () => {
    read = true;
    refresh();
  };
  $("without").onclick = () => {
    read = false;
    refresh();
  };
  document.querySelector(".raw").ontoggle = refresh;
  async function initialize() {
    let wasm = null;
    try {
      const result = await fetch("vision.wasm");
      if (result.ok)
        wasm = await WebAssembly.compile(await result.arrayBuffer());
    } catch {
      /* The same brain has a JavaScript path. */
    }
    const data = await (await fetch("brains/197011.json")).json();
    brain = CreatureBrain.compile(data, wasm);
    SwimmingView.start(data, wasm);
    const before = D.opening(brain);
    clips = new Map();
    reference = D.run(before, brain, "full", { details: true });
    for (const [mode] of schedules)
      clips.set(mode, D.run(before, brain, mode, { details: true }));
    player.start();
    refresh();
    document.fonts.ready.then(refresh);
  }
  initialize().catch((error) => {
    console.error(error);
    const why =
      "Pip’s brain couldn’t load. Refresh the page or try another browser.";
    player.error(why);
    $("part-name").textContent = why;
  });
})();

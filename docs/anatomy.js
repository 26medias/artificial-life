"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const all = (s) => [...document.querySelectorAll(s)];
  const changedStyle = "updated",
    focus = "focus";
  const source = "https://github.com/26medias/artificial-life/blob/main/";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const types = ["beetle", "feeder", "hopper"];
  const phases = ["sensor", "controller", "body", "habitat"];
  const words = ["Senses", "Brain", "Body", "World"];
  const cmd = (id, f) => ($(id).onclick = f);
  const text = (id, s) => ($(id).textContent = s);
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const dec = (x, n = 2) => x.toFixed(n).replace("-", "−");
  const vector = (a, d = 2) => a.map((n) => dec(n, d)).join("  ·  ");
  const examples = {
    beetle: {
      name: "Bean",
      type: "Beetle",
      change: "Hide touch",
      reset: "Restore touch",
      changed: "Touch hidden",
      tiles: ["Feelers", "Steer", "Legs", "Log and berry"],
      more: ["Move the logs and run a whole walk →", "detour.html"],
      code: [
        "Antennae takes a pose from the body. It samples the scent field and tests both feeler segments for contact with solid wood. Hiding touch replaces the last three signals with zero.",
        "Turning combines the six observations with the four previous values. It returns the new four values as private memory and a turn request between −1 and 1.",
        "Legs limits the turn to about 27.5° and converts the new heading into a proposed change in x and y.",
        "Clearing tests the path of the body against the wood. It spends one unit of energy and checks whether the mouth has reached food.",
      ],
    },
    feeder: {
      name: "Nori",
      type: "Feeder",
      change: "Let Nori move",
      reset: "Root Nori again",
      changed: "Can move",
      tiles: ["Arm tips", "Pick a meal", "Feeding arms", "Regrowing food"],
      more: ["Give Nori a different body →", "build.html"],
      code: [
        "MountedTips samples six features of the surface at each attached arm. It adds measurement noise and passes along body readings and the previous contact.",
        "Appraisal is a trained network. It gives each arm and the option to wait a probability. The same random draw is used for both choices.",
        "Reach asks for food at the active tip. In the moving version, velocity is set to the same displacement as the tip. The rooted version requests no movement.",
        "Meadow settles the move, shares the available food between any competing mouths and updates the body's reserves. The surface under each arm may change at the next reading.",
      ],
    },
    hopper: {
      name: "Hopper",
      type: "Hopper",
      change: "Empty pad 10",
      reset: "Refill pad 10",
      changed: "Pad 10 empty",
      tiles: ["Food levels", "Rank food", "Choose a hop", "Linked pads"],
      more: ["Build the hopper in Python ↗", source + "BUILD_A_CREATURE.md"],
      code: [
        "SensorArray combines PortReceptors for the five connected sites with an Internal sensor for body energy. The site numbers shown in the picture never reach the controller.",
        "LocalResponse subtracts the mean of the readings, multiplies by 30 and applies softmax to give the largest reading more weight. The intake command is separate.",
        "Hopper picks the largest weight. Python counts from zero. Port 1 means the second path, one pad to the left. Port 2 leads back to the same pad.",
        "Network looks up which pad the chosen path leads to. It divides food among requests at that pad, then updates the supply for the next step.",
      ],
    },
  };
  function beetle(data, trial, edit) {
    const a = trial.before,
      b = trial.after;
    const [smell, l, r, lt, rt] = a.observations.readings;
    const angle = (a.actions.turn * data.turn * 180) / Math.PI;
    const turn =
      Math.abs(angle).toFixed(1) + "° " + (angle < 0 ? "left" : "right");
    const sides = lt + rt;
    const hue = edit ? changedStyle : focus;
    const right = b.observations.readings[4];
    const left = b.observations.readings[3];
    return [
      [
        sides + " touches reported",
        edit ? "The feelers still touch" : "A log in the way",
        "Bean smells a berry beyond the log. The smell is stronger at the right tip. Both feelers touch wood before the body reaches it.",
        [
          ["Body scent", dec(smell)],
          ["Left touch", lt ? "Yes" : "No", hue],
          ["Right touch", rt ? "Yes" : "No", hue],
        ],
        edit
          ? "The physical contact is still there. We silenced just the touch readings for this decision. What does the brain do with the same smell?"
          : "The brain receives six numbers. Three describe scent, two report touch and one says whether the last step was blocked.",
        "Gold rings show touch. Smell travels through the log.",
      ],
      [
        "Turn " + (angle < 0 ? "left" : "right"),
        edit ? "A small turn to the right" : "A sharp turn to the left",
        "Four neurons combine those readings with four values saved from the last step. A fifth neuron asks the legs to turn.",
        [
          ["Left scent change", dec(l)],
          ["Right scent change", dec(r)],
          ["Turn request", dec(a.actions.turn, 3), hue],
        ],
        edit
          ? "The right tip smells more berry. With touch hidden the turn goes toward that side. The four old values are identical in both copies."
          : "The request is nearly −1, the sharpest left turn the body allows. Hide the touch readings to see whether that changes.",
        "The solid arrow shows the chosen direction. The dotted arrow shows the alternative.",
      ],
      [
        turn,
        turn + " in one step",
        "The brain can ask for a turn. The body sets the limit. The legs turn first, then try to advance a fixed distance.",
        [
          ["Maximum turn", dec((data.turn * 180) / Math.PI, 1) + "°"],
          ["Actual turn", turn, hue],
          ["Stride", dec(data.pace)],
        ],
        "The legs can still be stopped. The world checks the whole step to decide whether the body runs into the log.",
        "The turn is drawn to scale. The arrows are longer than the actual step.",
      ],
      [
        a.events.blocked ? "Stopped" : "Step allowed",
        "The step fits",
        "A feeler can brush the wood while the body still fits. Neither version collides on this step. Both pay one unit of energy.",
        [
          ["Energy left", b.body.energy],
          ["Next left touch", left ? "Yes" : "No", hue],
          ["Next right touch", right ? "Yes" : "No"],
        ],
        edit
          ? "Now both feelers touch. The next decision can feel the log again. Bean also carries four different numbers in memory."
          : "Only the right feeler touches on the next step. The new position and four private numbers become the starting point for another decision.",
        "One decision changes both the next view and the beetle’s private memory.",
      ],
    ];
  }
  function feeder(data, trial, edit) {
    const a = trial.before,
      b = trial.after;
    const arm = a.actions.intake;
    const [energy, health] = a.observations.internal;
    const distance = Math.hypot(...a.intents.velocity);
    const hue = edit ? changedStyle : focus;
    return [
      [
        "Four arm tips",
        "Feel the surface",
        "Nori has four mouths. Each tip measures the surface underneath it. The brain knows how hungry or injured the body is. It can’t sense how much food is left in a patch.",
        [
          ["Values per tip", a.observations.sites[0].length],
          ["Energy", pct(energy)],
          ["Health", pct(health)],
        ],
        "Both bodies start on exactly the same patches. Whether the arms can move Nori makes no difference to these first readings.",
        "The circles on the ground mark the four starting patches. Each numbered tip is a sensor and a mouth.",
      ],
      [
        "Open arm " + arm,
        "Which arm opens?",
        "The network can open one mouth or wait. It gives each option a chance. A draw picks the fourth arm, even though another arm has a slightly higher chance.",
        [
          ["Arm 2", pct(a.signals.probability[2])],
          ["Arm 4", pct(a.signals.probability[4]), focus],
          ["Wait", pct(a.signals.probability[0])],
        ],
        "We used the same draw for both copies. The readings, brain and chosen mouth are identical. Can a different body change what happens next?",
        "The glow marks the selected arm. The first bite is a draw from the brain’s probabilities.",
      ],
      [
        edit ? "Pull forward" : "Stay rooted",
        edit ? "A bite pulls Nori forward" : "A bite without a step",
        "Both mouths ask for food at the same spot. The rooted body stays in place. The mobile one pulls its center to the open tip.",
        [
          ["Arm", arm],
          ["Food requested", a.intents.demand],
          ["Distance", dec(distance, 1), hue],
        ],
        edit
          ? "Nori now sits where the mouth used to be. Even the unopened tips have moved."
          : "The same action can be a meal in one body and a meal plus a step in another. Try letting Nori move.",
        edit
          ? "The dotted circle shows the original center. The arrow marks the pull of the feeding arm."
          : "Rooted Nori can reach with its arms. The center stays put.",
      ],
      [
        "Ate " + a.events.received + " units",
        "Same meal, new ground?",
        "Nori starts with two energy, eats five and spends two. The patch needs time to refill. On the next decision the difference between the two bodies finally reaches the brain.",
        [
          ["Food eaten", a.events.received],
          ["Energy left", b.body.energy],
          ["Distance", dec(distance, 1), hue],
        ],
        edit
          ? "The moving body feels new ground. Read the next tip measurements below to see how they changed."
          : "Nori’s tips are still on the same patches. With the mobile body, the next measurements come from new places.",
        "The first bite has the same value for both animals. Only their positions differ.",
      ],
    ];
  }

  function hopper(data, trial, edit) {
    const a = trial.before,
      b = trial.after;
    const samples = a.observations["local.samples"].flat();
    const site = b.body.node;
    const hue = edit ? changedStyle : focus;
    const which = a.intents.port;
    return [
      [
        "Five readings",
        "See what’s in reach",
        "The hopper lives on 43 linked pads. It can sample food on five, including its own. It knows how much energy it has. The numbers under the pads are for us.",
        [
          ["Food at 10", dec(samples[1], 4), hue],
          ["Food at 11", dec(samples[2], 4)],
          ["Energy", pct(a.body.energy)],
        ],
        edit
          ? "The richest reachable place is now right underfoot. Nothing about the animal changed."
          : "Pad 10 has the most food. What happens if we empty it just before the hopper looks?",
        "Each bar shows food on one reachable pad. The hopper starts on pad 11.",
      ],
      [
        "Favors pad " + site,
        "Follow the strongest signal",
        "We wrote this rule. It amplifies the differences between the five readings and gives more weight to richer pads. Energy determines how wide to open the mouth.",
        [
          ["Weight for 10", pct(a.actions.ports[1])],
          ["Weight for 11", pct(a.actions.ports[2])],
          ["Mouth open", pct(a.actions.open), hue],
        ],
        "These weights are preferences. This body always follows the strongest one. Another body could combine them into a push.",
        "The bars show the five weights. The largest one wins.",
      ],
      [
        edit ? "Stay here" : "One hop left",
        edit ? "The best hop is no hop" : "One hop to the left",
        "The legs choose the strongest of five commands. Here the middle one means staying put. The mouth requests the same amount of food either way.",
        [
          ["Choice of five", which + 1, hue],
          ["Pad", site, hue],
          ["Food requested", dec(a.intents.demand, 4)],
        ],
        "The brain can’t see the layout beyond those five readings. The world has to work out where each hop leads.",
        edit
          ? "The hopper picked the connection that returns to its current pad."
          : "The arc illustrates the jump. This world only simulates which pads are connected.",
      ],
      [
        "Energy " + dec(b.body.energy, 4),
        "Same meal, different place",
        "The world checks how much food is left at the chosen pad. Both have enough to fill the mouth. The body pays the same cost even when it selects the path back to its own pad.",
        [
          ["Pad", site, hue],
          ["Food eaten", dec(a.events.received, 4)],
          ["Energy left", dec(b.body.energy, 4)],
        ],
        "The next decision starts with different food nearby. This rule carries no private memory. The change came from the ground.",
        "The bars show food before the hop. The hopper is shown at the end of the step.",
      ],
    ];
  }
  const query = new URLSearchParams(location.search);
  let kind = types.includes(query.get("animal"))
    ? query.get("animal")
    : "beetle";
  let stage = Math.max(0, phases.indexOf(query.get("part")));
  let changed = query.get("edit") === "1",
    snapshots,
    frame,
    seen;
  const details = [
    ["Senses", "before", "observations"],
    ["Brain", "before", "actions"],
    ["Body", "before", "intents"],
    ["World", "before", "events"],
    ["Old memory", "before", "memory"],
    ["New memory", "after", "memory"],
    ["Next body", "after", "body"],
    ["Next senses", "after", "observations"],
  ];
  let reading = stage;
  const toggle = (el, yes) => el.setAttribute("aria-pressed", yes);
  function present(data) {
    const clean = (v) =>
      typeof v === "number"
        ? String(+v.toFixed(5))
        : Array.isArray(v)
          ? "[" + v.map(clean).join(", ") + "]"
          : String(v);
    return (
      Object.entries(data)
        .map(([k, v]) => k + "\n" + clean(v))
        .join("\n\n") || "No private memory"
    );
  }
  function updateRecord() {
    const desc = examples[kind];
    const set = snapshots[kind];
    const origin=[0,1,2,3,1,1,3,0][reading];
    const info = set.parts[phases[origin]];
    text("openRecord", "See the Python record for " + desc.name);
    text("className", info.class);
    const about=[
      ...desc.code,
      kind==="hopper"?"The hopper uses a rule with no memory. It can read energy through an internal sensor.":"The controller receives these private values from the previous step, along with the current observations.",
      kind==="hopper"?"The controller leaves no memory for the next decision.":"The controller saves this new pattern for the next step. The engine keeps it separate for each individual.",
      "The world has settled the proposed move. These body values are used at the start of the next decision.",
      "The same sensors now read the world again. They may see different things after different movements, even if both creatures ate the same meal."
    ];
    text("codeNote",about[reading]);
    $("sourceLink").href = source + info.file;
    const [, section, key] = details[reading];
    all("#fields button").forEach((b, i) => toggle(b, i === reading));
    text("first", present(set.original[section][key]));
    text("second", present(set.changed[section][key]));
    text("changedTitle", desc.changed);
    if(reading>=4) text("className",details[reading][0]+" · "+info.class);
    $("first").scrollTop = $("second").scrollTop = 0;
  }
  function table() {
    const parts = [];
    function cell(title, role, id, n) {
      const b = document.createElement(id ? "button" : "div");
      b.textContent = title;
      b.className = role;
      if (id) {
        b.dataset.pick = id;
        b.dataset.index = n;
        b.setAttribute(
          "aria-label",
          examples[id].type +
            " · " +
            (n < 0 ? "Start at the senses" : words[n] + " · " + title),
        );
        b.onclick = () => {
          kind = id;
          stage = Math.max(0, n);
          changed = false;
          apply();
          $("atlas").scrollIntoView({ block: "start" });
          all("#chain button")[stage].focus({ preventScroll: true });
        };
      }
      parts.push(b);
    }
    cell("Part", "stage");
    for (const id of types) cell(examples[id].type, "species", id, -1);
    words.forEach((word, n) => {
      cell(word, "stage");
      for (const id of types) cell(examples[id].tiles[n], "component", id, n);
    });
    $("parts").replaceChildren(...parts);
    $("fields").replaceChildren(
      ...details.map(([title], n) => {
        const el = document.createElement("button");
        el.textContent = title;
        el.onclick = () => {
          reading = n;
          updateRecord();
        };
        return el;
      }),
    );
  }
  function render(animate = false) {
    cancelAnimationFrame(frame);
    const draw = (p) =>
      AnatomyArt.paint($("scene"), kind, snapshots[kind], changed, stage, p);
    if (!animate || reduced.matches || stage !== 2) {
      draw(1);
      return;
    }
    let origin;
    function run(ms) {
      if (origin == null) origin = ms;
      const t = Math.max(0, Math.min(1, (ms - origin - 150) / 1050));
      draw(t * t * (3 - 2 * t));
      if (t < 1) frame = requestAnimationFrame(run);
    }
    frame = requestAnimationFrame(run);
  }
  function apply(animate = true) {
    const name = examples[kind],
      data = snapshots[kind];
    const chosen = changed ? data.changed : data.original;
    const rows = { beetle, feeder, hopper }[kind](data, chosen, changed);
    const [, title, message, values, effect, key] = rows[stage];
    all("[data-animal]").forEach((b) => toggle(b, b.dataset.animal === kind));
    all("#chain button").forEach((b, i) => {
      toggle(b, i === stage);
      b.querySelector("span").textContent = rows[i][0];
      b.setAttribute("aria-label", words[i] + ". " + rows[i][0]);
    });
    all("[data-pick]").forEach((b) =>
      toggle(
        b,
        b.dataset.pick === kind &&
          (+b.dataset.index === stage || +b.dataset.index === -1),
      ),
    );
    text(
      "where",
      name.name + " · Step " + (chosen.before.tick + 1) + " · " + words[stage],
    );
    text("label", title);
    text("explain", message);
    text("result", effect);
    text("picture", key);
    $("values").replaceChildren(
      ...values.map(([heading, value, style]) => {
        const v = document.createElement("div");
        if (style) v.className = style;
        const label = document.createElement("span");
        label.textContent = heading;
        const datum = document.createElement("strong");
        datum.textContent = value;
        v.append(label, datum);
        return v;
      }),
    );
    text("change", changed ? name.reset : name.change);
    toggle($("change"), changed);
    text(
      "next",
      stage === 3
        ? "Back to senses ↺"
        : "Next · " + words[stage + 1].toLowerCase() + " →",
    );
    text("further", name.more[0]);
    $("further").href = name.more[1];
    $("scene").dataset.kind = kind;
    $("scene").setAttribute(
      "aria-label",
      title + ". " + name.name + " · " + (changed ? name.changed : "Original"),
    );
    $("notice").hidden = true;
    reading = stage;
    updateRecord();
    render(animate);
  }
  function center() {
    const view = $("scene").getBoundingClientRect();
    if (view.bottom > innerHeight || view.top < 0)
      $("atlas").scrollIntoView({ block: "start" });
  }
  function start(data) {
    snapshots = data;
    table();
    $("atlas").hidden = false;
    $("loading").hidden = true;
    const refresh = () => {
      all("[data-animal]").forEach((b) =>
        AnatomyArt.draw(b.querySelector("canvas"), b.dataset.animal),
      );
      render();
    };
    all("[data-animal]").forEach(
      (b) =>
        (b.onclick = () => {
          kind = b.dataset.animal;
          stage = 0;
          changed = false;
          apply();
        }),
    );
    all("#chain button").forEach(
      (b, i) =>
        (b.onclick = () => {
          stage = i;
          apply();
        }),
    );
    cmd("change", () => {
      changed = !changed;
      if (kind === "feeder" && stage < 2) stage = 2;
      apply();
      center();
    });
    cmd("next", () => {
      stage = (stage + 1) % 4;
      apply();
      center();
    });
    cmd("restore", () => {
      changed = false;
      stage = 0;
      apply();
      center();
    });
    cmd("copy", async () => {
      const u = new URL(location.href);
      u.search = new URLSearchParams({
        animal: kind,
        part: phases[stage],
        edit: changed ? 1 : 0,
      });
      u.hash = "atlas";
      try {
        await navigator.clipboard.writeText(u.href);
        text("copy", "Copied");
        clearTimeout(seen);
        seen = setTimeout(() => text("copy", "Copy link"), 1700);
      } catch {
        $("notice").hidden = false;
        text("notice", u.href);
      }
    });
    $("inside").addEventListener("toggle", () => {
      if ($("inside").open) updateRecord();
    });
    apply(false);
    new ResizeObserver(refresh).observe($("scene"));
    document.fonts.ready.then(refresh);
    const target = location.hash.slice(1);
    if (["atlas", "build", "inside"].includes(target)) {
      if (target === "inside") $("inside").open = true;
      $(target).scrollIntoView({ block: "start" });
    }
  }
  fetch("anatomy.json")
    .then((r) => {
      if (!r.ok) throw Error("The step records are unavailable.");
      return r.json();
    })
    .then(start)
    .catch((e) => {
      $("loading").hidden = false;
      text("loading", "Couldn’t load the records. Please reload this page.");
      console.error(e);
    });
})();

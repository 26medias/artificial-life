// Life story is an observer. It never adds a warning to the live animals.
"use strict";
const PondFamily = (() => {
  const $ = (key) => document.getElementById("pd-" + key);
  const text = (key, value) => {
    $(key).textContent = value;
  };
  const make = (tag, label = "") => {
    const node = document.createElement(tag);
    node.textContent = label;
    return node;
  };
  const factor = (k) => (k * 100).toFixed(1) + "%";
  function face(id) {
    const c = make("canvas");
    c.setAttribute("aria-hidden", "true");
    PondArt.paintIcon(c, "face", id);
    c.style.backgroundColor = PondArt.palette(id)[1] + "99";
    return c;
  }
  function compare(row, names, stamp) {
    const table = $("traits");
    const parent = row.parent;
    const n = names(row.id);
    table.hidden = $("limits").hidden = !parent;
    $("founders").hidden = !!parent;
    text(
      "born",
      "Born at " + stamp(row.born) + " · Generation " + (row.generation + 1),
    );
    if (!parent) {
      text("inherit", n + " started a family line.");
      $("founders").replaceChildren(
        face(row.id),
        make(
          "p",
          n +
            " hatched without a parent or any memories. A well-fed adult can spend energy to have a baby.",
        ),
      );
      return;
    }
    text("inherit", "What did " + n + " inherit?");
    const header = make("tr");
    header.append(make("th", "At birth"));
    for (const b of [parent, row]) {
      const col = make("th");
      col.scope = "col";
      col.append(face(b.id), names(b.id));
      header.append(col);
    }
    table.replaceChildren(header);
    for (const [label, value] of [
      ["Speed", (b) => factor(b.genes[0])],
      ["Turning", (b) => factor(b.genes[1])],
      ["Memories", (b) => b.contacts],
      ["Bite memory", (b) => (b.warning ? "Yes" : "None")],
    ]) {
      const tr = make("tr");
      const title = make("th", label);
      title.scope = "row";
      tr.append(title, make("td", value(parent)), make("td", value(row)));
      table.append(tr);
    }
  }
  function events(row, names, stamp, cause) {
    const n = names(row.id);
    const meal =
      row.firstMeal !== null ? "First meal at " + stamp(row.firstMeal) : "";
    const bite =
      row.firstBite !== null ? "First bite at " + stamp(row.firstBite) : "";
    const stats = [meal, bite].filter(Boolean).join(" · ");
    const note = row.death
      ? n + " died at " + stamp(row.death.tick) + ". " + cause(row.death)
      : row.meals +
        " meal" +
        (row.meals === 1 ? "" : "s") +
        " and " +
        row.bites +
        " bite" +
        (row.bites === 1 ? "" : "s") +
        " so far.";
    const moments = $("moments");
    moments.replaceChildren();
    if (stats) moments.append(make("b", stats), make("br"));
    if (stats || row.death || !row.parent) moments.append(note);
    moments.hidden = !moments.childNodes.length;
  }
  function open(life, focus, { names, stamp, cause, follow, test }) {
    const s = life.world,
      rows = life.history;
    text(
      "census",
      stamp(s.tick) +
        " · " +
        s.bodies.length +
        " alive · " +
        s.births +
        (s.births === 1 ? " birth" : " births") +
        (s.deaths ? " · " + s.deaths + " died" : ""),
    );
    text(
      "which",
      "Pond " + s.seed + " · Brain " + PondLab.policyName(s.policy),
    );
    $("cases").hidden = !s.births;
    const children = new Map();
    const buttons = new Map();
    for (const row of rows.values()) {
      const parent = row.parent?.id ?? 0;
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(row.id);
    }
    function select(id) {
      const row = rows.get(id);
      const n = names(id);
      for (const [key, btn] of buttons)
        btn.setAttribute("aria-pressed", String(id === key));
      compare(row, names, stamp);
      events(row, names, stamp, cause);
      const record = life.birthChases.get(id);
      $("warn").hidden = !record;
      $("warn").onclick = () => test(record);
      $("follow").hidden = !!row.death;
      text("follow", "Follow " + n);
      $("follow").onclick = () => {
        follow(id);
        $("journal").close();
      };
      $("example").hidden = !!s.births;
      const biter = record?.before.hunter;
      const ongoing = biter && biter.state !== "leaving";
      let note = "";
      if (record) {
        const who = names(row.parent.id);
        note = ongoing
          ? "A biter was already after " +
            names(biter.target) +
            " when " +
            n +
            " hatched. Would " +
            who +
            "’s bite memory help the baby?"
          : who +
            " had a memory of being bitten. Would giving it to " +
            n +
            " change the next attack?";
      } else if (row.parent) {
        note =
          names(row.parent.id) +
          " passed on both swimming traits with small changes. " +
          n +
          " started with an empty memory.";
      } else if (!s.births)
        note =
          "Want to see three generations? Open a second pond at the moment Pip becomes a grandparent.";
      text("risk", note);
      $("risk").hidden = !note;
    }
    const list = $("list");
    list.replaceChildren();
    // Parents before their children. Limit indentation on deep family trees.
    const stack = [...children.get(0)].reverse();
    while (stack.length) {
      const id = stack.pop(),
        row = rows.get(id);
      const branch = children.get(id);
      if (branch) stack.push(...branch.slice().reverse());
      const button = make("button");
      const title = make("span");
      title.append(
        make("b", names(id)),
        make(
          "small",
          row.parent ? "Child of " + names(row.parent.id) : "Founder",
        ),
      );
      const status = make(
        "span",
        row.death ? "Died " + stamp(row.death.tick) : stamp(row.born),
      );
      button.dataset.swimmer = id;
      button.style.setProperty("--depth", Math.min(4, row.generation));
      if (row.parent) button.classList.add("pd-child");
      if (row.death) button.classList.add("pd-deceased");
      button.append(face(id), title, status);
      button.onclick = () => {
        select(id);
        if (matchMedia("(max-width: 735px)").matches) {
          $("journal").scrollTop = 0;
          $("inherit").focus({ preventScroll: true });
        }
      };
      buttons.set(id, button);
      list.append(button);
    }
    const row = rows.get(focus);
    const id = row?.parent ? focus : (children.get(focus)?.at(-1) ?? focus);
    select(id);
    const btn = buttons.get(id);
    list.scrollTop = btn.offsetTop - list.clientHeight * 0.45;
    $("recent").open = false;
    $("journal").scrollTop = 0;
  }
  function outcome(row, names) {
    if (row.result?.type === "bite") return names(row.result.body) + " bitten";
    if (!row.world.bodies.length) return "No survivors";
    if (!row.result) return "No bite";
    return "Biter missed";
  }
  function conclusion(record, pair, names) {
    const [a, b] = pair;
    const all = record.before.bodies;
    const child = names(record.target);
    const bitten = (r) => (r.result?.type === "bite" ? r.result.body : null);
    const lost = pair.map((r) =>
      all.filter((b) => !PondLab.get(r.world, b.id)),
    );
    if (lost[0].length || lost[1].length) {
      const status = (i) =>
        lost[i].length
          ? lost[i].map((b) => names(b.id)).join(" and ") + " died."
          : "All survived.";
      return "Empty memory — " + status(0) + " With the warning — " + status(1);
    }
    const time = (row) =>
      Number(((row.frames.length - 1) / PondWorld.hz).toFixed(1));
    const copy = (r) => names(bitten(r));
    if (bitten(a) === bitten(b))
      return bitten(a)
        ? copy(a) +
            " gets bitten either way. The warning didn’t prevent this bite."
        : "Everyone escapes both times. The warning wasn’t needed here.";
    if (!bitten(b)) {
      const age = time(a);
      const when = age + (age === 1 ? " second" : " seconds");
      return (
        (bitten(a) === record.target
          ? child + " is only " + when + " old at the first bite."
          : copy(a) +
            " gets bitten " +
            when +
            " after " +
            child +
            " hatches.") + " With the warning everyone escapes."
      );
    }
    if (!bitten(a))
      return (
        "Everyone escapes without the warning. With it, " +
        copy(b) +
        " gets bitten."
      );
    return (
      "The bite switches from " +
      copy(a) +
      " to " +
      copy(b) +
      ". The warning changes who gets hurt."
    );
  }
  // Frame both attacks together. The two views keep exactly the same scale,
  // include every swimmer, and stay still while the animals move.
  function frameChase(pair) {
    const { width, height } = PondWorld;
    let left = width,
      top = height,
      right = 0,
      bottom = 0;
    for (const row of pair) {
      if (row.start === null) return;
      for (const f of row.frames.slice(row.start)) {
        for (const p of [...f.bodies, f.hunter]) {
          if (!p) continue;
          left = Math.min(left, p.x);
          top = Math.min(top, p.y);
          right = Math.max(right, p.x);
          bottom = Math.max(bottom, p.y);
        }
      }
    }
    const zoom = Math.min(
      2,
      width / (right - left + 1.14),
      height / (bottom - top + 1.14),
    );
    if (zoom < 1.08) return;
    const origin = (center, extent) =>
      Math.min(
        extent - extent / zoom,
        Math.max(0, center - extent / (zoom * 2)),
      );
    return {
      zoom,
      x: origin((left + right) / 2, width),
      y: origin((top + bottom) / 2, height),
    };
  }
  return { open, outcome, conclusion, frameChase };
})();

// Read actual pre- and post-decision levels. Each displayed speed is the
// speed the body reached after the indicated movement, in world units / s.
"use strict";
const SignalView = (() => {
  const id = (k) => document.getElementById(k),
    el = (k) => id("sc-" + k),
    sw = (k) => id("sw-" + k);
  const query = new URLSearchParams(location.search);
  let active = location.hash === "#signals",
    delay = query.get("wait") === "after" ? "after" : "before",
    restore = query.get("restore") === "4",
    counts,
    history = null;
  const stages = { training: "197011", signals: "197017" };
  const selection = () => (active ? "signals" : "training");
  if (
    Array.from(sw("policy").options).some(
      (o) => o.value === query.get("network"),
    )
  )
    stages[selection()] = query.get("network");
  const swimmer = () => sw("policy").selectedOptions[0].textContent;
  const set = (target, text) => {
    if (target.textContent !== text) target.textContent = text;
  };

  function card(i) {
    const elCard = el("read" + i);
    elCard.innerHTML =
      '<div class="sc-card-title"><b></b><span></span></div>' +
      "<ul>" +
      Array.from(
        { length: 4 },
        (_, j) => "<li>Signal " + (j + 1) + "<b></b></li>",
      ).join("") +
      "</ul>" +
      "<dl><dt>Signal 4 carried over from the last move</dt><dd></dd><dt>New amount added by the regulator</dt><dd></dd><dt>Signal 4 after the update</dt><dd></dd><dt>Speed after this stroke (units/s)</dt><dd></dd></dl>";
    return {
      pace: el("pace" + i),
      value: el("pace" + i).querySelector("b"),
      heading: elCard.querySelector(".sc-card-title b"),
      at: elCard.querySelector(".sc-card-title span"),
      bars: Array.from(elCard.querySelectorAll("li")),
      readings: Array.from(elCard.querySelectorAll("dd")),
    };
  }
  const cards = [0, 1].map(card);
  function chooseView() {
    id("training").classList.toggle("is-wait", active);
    id("training").setAttribute(
      "aria-labelledby",
      active ? "sc-title" : "sw-title",
    );
    sw("rewind").setAttribute("aria-current", String(!active));
    sw("wait").setAttribute("aria-current", String(active));
    sw("policy").value = stages[selection()];
    if (!active) {
      for (const [i, text] of ["Remembers", "Forgets"].entries()) {
        sw("label" + i).textContent = text;
        sw("quantity" + i).textContent = "First push";
        sw("water" + i).setAttribute(
          "aria-label",
          i
            ? "Swimmer that forgets the bite"
            : "Swimmer that remembers the bite",
        );
      }
    }
  }
  function report() {
    if (!counts || !active) return;
    const results = counts[sw("policy").value];
    set(
      el("scope"),
      "Escapes in 256 new ponds for " +
        swimmer() +
        ". Every animal had the same energy and health at the start.",
    );
    set(
      el("long-name"),
      delay === "before" ? "Wait before the bite" : "Wait after the bite",
    );
    for (const [key, num] of [
      ["short", results.short],
      ["long", results[delay]],
      ["fixed", results[delay + "Restored"]],
    ]) {
      set(el(key), num + " / 256");
      el(key).parentElement.style.setProperty(
        "--sw-p",
        (100 * num) / 256 + "%",
      );
    }
  }
  function link() {
    const url = new URL(location.href);
    url.search = "";
    url.searchParams.set("network", sw("policy").value);
    url.searchParams.set("test", sw("seed").value);
    url.searchParams.set("wait", delay);
    if (restore) url.searchParams.set("restore", "4");
    url.hash = "signals";
    sw("share").href = url.href;
  }
  function start({ run, read, pause }) {
    chooseView();
    window.addEventListener("hashchange", () => {
      if (!["#training", "#signals"].includes(location.hash)) return;
      const show = location.hash === "#signals";
      if (active === show) return;
      stages[selection()] = sw("policy").value;
      active = show;
      chooseView();
      run();
    });
    el("charge").onclick = () => pause(13, false);
    el("reset").onclick = () => {
      restore = !restore;
      run();
    };
    for (const option of ["before", "after"])
      el(option).onclick = () => {
        delay = option;
        restore = false;
        run();
      };
    el("counter").onclick = () => {
      sw("policy").value =
        sw("policy").value === "197017" ? "197011" : "197017";
      run();
      document.querySelector(".sw-screen").scrollIntoView({ block: "center" });
    };
    read("quiet-returns.json")
      .then((data) => {
        counts = data;
        report();
      })
      .catch(() => {
        el("totals").hidden = true;
        set(
          el("scope"),
          "Counts unavailable. You can still play both histories.",
        );
      });
  }
  function next() {
    if (!restore) restore = true;
    else {
      restore = false;
      delay = delay === "before" ? "after" : "before";
    }
  }
  function prepare(brain, seed) {
    history = SecondChances.compare(brain, seed, delay, restore, {
      details: true,
      snapshot: PondArt.record,
    });
    const when = delay === "before" ? "before" : "after";
    set(
      el("intro"),
      restore
        ? "Both swimmers wait four seconds " +
            when +
            " the bite. Both remember it. Just before the biter returns, we give one swimmer the fourth signal from a life without the wait."
        : "Both swimmers remember a bite. One gets four extra seconds of quiet " +
            when +
            " the bite. Its brain keeps updating four internal signals. Both start the chase equally hungry and healthy.",
    );
    el("before").setAttribute("aria-pressed", String(when === "before"));
    el("after").setAttribute("aria-pressed", String(when === "after"));
    el("reset").setAttribute("aria-pressed", String(restore));
    set(el("reset"), restore ? "Undo the change" : "Restore signal 4");
    set(
      sw("next"),
      restore
        ? when === "before"
          ? "Wait after instead →"
          : "Wait before instead →"
        : "Restore just signal 4 →",
    );
    set(el("counter"), brain.seed === 197017 ? "Try Pip" : "Try brain A");
    document.querySelector(".sc-cards").dataset.restore = String(restore);
    const labels = restore ? ["Waited", "Restored"] : ["Quick start", "Waited"];
    for (const [i, row] of history.entries()) {
      sw("water" + i).setAttribute(
        "aria-label",
        labels[i] + ". Signal four starts at " + row.start[3].toFixed(3),
      );
      set(sw("label" + i), labels[i]);
      set(sw("quantity" + i), "Signal 4 at start");
      set(sw("motion" + i), row.start[3].toFixed(3));
      set(cards[i].heading, labels[i]);
    }
    set(
      el("note"),
      "The bars show the levels going into this decision. Signal 4 keeps 96% of its previous level. The regulator can fill up to 19% of the space left. Each number is rounded separately.",
    );
    link();
    report();
    return history;
  }
  function show(pos, finished, say) {
    if (!history) return;
    const n = Math.round(pos);
    const speed = [];
    for (const [i, row] of history.entries()) {
      const at = Math.min(row.step, Math.max(1, n)),
        f = row.frames[at - 1],
        c = cards[i];
      set(
        c.at,
        n === 0
          ? "Next · move 1"
          : n > row.step
            ? "Stopped on move " + at
            : "Move " + at,
      );
      f.state.pool.forEach((v, j) => {
        const cell = c.bars[j];
        const next = v.toFixed(3);
        if (cell.lastChild.textContent !== next) {
          set(cell.lastChild, next);
          cell.style.setProperty("--sc-p", v * 100 + "%");
        }
      });
      const keep = f.state.pool[3] * 0.96,
        total = f.reply.state.pool[3];
      const value = f.after.pip.speed;
      [keep, total - keep, total, value].forEach((x, j) =>
        set(c.readings[j], x.toFixed(j === 3 ? 2 : 3)),
      );
      const current = n === 0 ? f.before.pip.speed : value;
      set(c.value, current.toFixed(2) + " units/s");
      c.pace.style.setProperty("--sc-p", (100 * current) / 1.5 + "%");
      speed.push(value.toFixed(2));
    }
    set(
      el("speed"),
      n === 0
        ? "Both at rest"
        : n > Math.min(...history.map((r) => r.step))
          ? "Moves " +
            history.map((r) => Math.min(n, r.step)).join(" / ") +
            " · " +
            speed.join(" vs ") +
            " units/s"
          : "Move " + n + " · " + speed.join(" vs ") + " units/s",
    );
    if (!finished) {
      if (n === 13)
        say(
          "The charge begins.",
          "Compare speeds after the thirteenth stroke. Both animals saw the same biter return.",
        );
      else
        say(
          "Can both clear the jaws?",
          "Watch the pale trails. The biter can still change its aim during the first twelve moves.",
        );
      return;
    }
    const [left, right] = history.map((r) => r.outcome === "miss");
    if (restore) {
      if (!left && right)
        say(
          "One change saves the swimmer.",
          "Both started with the same warning and first three signals. We changed signal 4 just once. Pause at the charge to see the difference in speed.",
        );
      else if (left && !right)
        say(
          "This change costs an escape.",
          "The swimmer that kept all four signals gets away. The other one is caught.",
        );
      else
        say(
          left ? "Both get away." : "Both get bitten.",
          "Changing one signal leaves the outcome the same here. Pause at the charge to compare their speeds.",
        );
    } else {
      if (left && !right)
        say(
          "Only the swimmer that skipped the wait escapes.",
          delay === "before"
            ? "Both injuries are equally recent. The wait came before the bite. Try replacing one signal to see whether it made a difference."
            : "The second swimmer had longer to wait after the bite. Try the same wait before the injury, or change one signal.",
        );
      else if (!left && right)
        say(
          "Waiting helps this swimmer.",
          "Both remember the bite. With extra quiet time the second swimmer gets away.",
        );
      else
        say(
          left ? "Both escape." : "Neither escapes.",
          "This time the wait changes no outcomes. Check their speeds at the charge, or try another brain.",
        );
    }
  }
  return {
    start,
    prepare,
    show,
    next,
    get active() {
      return active;
    },
  };
})();

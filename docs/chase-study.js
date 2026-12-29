// Readers can pick any kind of outcome. The index selects an initial
// condition only. A fresh simulation must reproduce the archived pair.
"use strict";
const ChaseStudy = (() => {
  const el = (k) => document.getElementById("chase-" + k);
  const choose = [...document.querySelectorAll(".chase-cases button")];
  const bands = [...document.querySelectorAll("#chase-rates i")];
  const model = el("brain"),
    pos = el("start"),
    visibility = el("vision");
  const networks = new Map();
  let index, pending, showExample, lists, last, wasm;
  async function data() {
    if (index) return index;
    if (!pending)
      pending = fetch("two-swimmers.json").then((r) => {
        if (!r.ok) throw Error("Could not load the results.");
        return r.json();
      });
    try {
      index = await pending;
      return index;
    } finally {
      pending = null;
    }
  }
  function reveal() {
    el("loading").textContent = "Reading the results…";
    data()
      .then(() => {
        el("data").hidden = false;
        el("loading").hidden = true;
        tally();
      })
      .catch(() => {
        el("loading").textContent =
          "The study did not load. Close and reopen this section to retry.";
      });
  }
  function category(code) {
    const a = Math.floor(code / 3),
      b = code % 3;
    if (a === b) return 3;
    if (b === 2) return 0;
    if (a === 2) return 1;
    return 2;
  }
  function tally() {
    if (!index) return;
    const outcomes = index.brains[model.value][visibility.value][pos.value];
    lists = [[], [], [], []];
    for (const [i, code] of Array.from(outcomes).entries())
      lists[category(+code)].push(index.first + i);
    for (const [i, button] of choose.entries()) {
      const n = lists[i].length;
      bands[i].style.width = (100 * n) / outcomes.length + "%";
      button.querySelector("b").textContent = n;
      button.disabled = n === 0;
    }
    const [saved, hurt] = lists.map((x) => x.length);
    el("counts").textContent =
      "Across " +
      outcomes.length +
      " ponds, the warning prevented " +
      saved +
      " bite" +
      (saved === 1 ? "" : "s") +
      " and caused " +
      hurt +
      " new " +
      (hurt === 1 ? "one." : "ones.");
  }
  function show(settings, open) {
    showExample = open;
    last = settings.seed;
    model.value = settings.net;
    pos.value = String(
      TwoSwimmers.offsets.includes(settings.angle) ? settings.angle : 12,
    );
    visibility.value = settings.hidden ? "hidden" : "visible";
    tally();
  }
  for (const [i, b] of choose.entries())
    b.onclick = () => {
      const seeds = lists[i];
      const seed = seeds[(seeds.indexOf(last) + 1) % seeds.length];
      showExample({
        seed,
        net: model.value,
        angle: +pos.value,
        hidden: visibility.value === "hidden",
      });
    };
  for (const field of [model, pos, visibility]) field.onchange = tally;
  el("swap").onclick = () =>
    showExample({ seed: 46002, net: "B", angle: 0, hidden: false });
  el("more").ontoggle = () => {
    if (el("more").open) reveal();
  };
  function parse(params, offset) {
    const seed = Number(params?.get("case"));
    const net = params?.get("net");
    const trial = Number.isInteger(seed) && seed >= 46001 && seed <= 46256;
    return {
      seed: trial ? seed : 87,
      net: trial && /^[A-G]$/.test(net) ? net : "Pip",
      angle: trial
        ? TwoSwimmers.offsets.includes(offset)
          ? offset
          : 4
        : Math.abs(offset),
      hidden: params?.get("hidden") === "1",
    };
  }
  async function network(key, base) {
    const records = await data();
    if (key === "Pip") return base;
    if (!networks.has(key)) {
      const seed = records.brains[key].network;
      if (!wasm)
        wasm = fetch("vision.wasm")
          .then((r) => r.arrayBuffer())
          .then((b) => WebAssembly.compile(b))
          .catch(() => null);
      const response = await fetch("brains/" + seed + ".json");
      if (!response.ok) throw Error("Could not load the brain.");
      const brain = CreatureBrain.compile(await response.json(), await wasm);
      if (brain.seed !== seed) throw Error("Wrong brain.");
      networks.set(key, brain);
    }
    return networks.get(key);
  }
  function matches(runs, { seed, net, angle, hidden }) {
    if (!index || seed === 87) return true;
    const row = index.brains[net][hidden ? "hidden" : "visible"][angle];
    const [a, b] = runs.map((r) => index.outcomes.indexOf(r.outcome));
    return +row[seed - index.first] === a * 3 + b;
  }
  return { show, parse, network, matches };
})();

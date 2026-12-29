// Reflow the figures after capturing their wide versions. Keep the original
// measurements, neural connections and illustrations, including the canvases.
(() => {
  const $ = (selector) => document.querySelector(selector);
  const all = (selector) => [...document.querySelectorAll(selector)];
  const box = (kind, ...items) => {
    const node = document.createElement("div");
    node.className = kind;
    node.append(...items);
    return node;
  };
  function flow(id) {
    const root = $("#" + id);
    root.classList.add("stack");
    for (const el of root.children) el.removeAttribute("style");
    return root;
  }
  function caption(label) {
    return box("caption", label);
  }
  const down = () => box("next");
  const creature = flow("organism");
  const [sense, brain, body, history, genes] = all("#organism .node");
  const world = $("#habitat");
  const scene = $("#scene");
  scene.remove();
  world.replaceChildren(scene, box("effect", ...world.children));
  const step = box("first", sense, $("#portrait"));
  creature.replaceChildren(
    caption("One organism"),
    step,
    down(),
    box("linked", brain, history),
    down(),
    box("linked", body, genes),
    down(),
    caption("Shared environment"),
    world,
    box("cycle", "Back to the senses for the next decision"),
  );
  const control = flow("brain");
  const [
    sight,
    touch,
    need,
    encoder,
    memory,
    recent,
    attention,
    hormones,
    motion,
  ] = all("#brain .node");
  need.querySelector("p").textContent = "Energy and health.";
  touch.querySelector("p").textContent = "Color and effect of a touch.";
  memory.querySelector("p").textContent =
    "Match visible colors to past touches and their effects.";
  attention.querySelector("h2").textContent = "Attention";
  attention.querySelector("p").textContent =
    "Combine what Pip sees and recalls. Use the old signals to weigh each direction.";
  hormones.querySelector("p").textContent =
    "Use three recent views, touches and body readings to adjust four fading signals.";
  control.replaceChildren(
    caption("What reaches Pip"),
    box("linked", sight, encoder),
    box("linked", touch, memory),
    box("linked", need, recent),
    down(),
    attention,
    down(),
    hormones,
    down(),
    box("steer", motion, $("#heading")),
  );
  const engine = flow("engine");
  const headers = all("#engine .header"),
    rows = all("#engine .row");
  const cards = [];
  for (let a = 1; a < 4; a++) {
    cards.push(headers[a]);
    for (let k = 0; k < 4; k++) {
      const name = rows[4 * k].querySelector("b").textContent;
      cards.push(box("part", box("role", name), rows[4 * k + a]));
    }
  }
  engine.replaceChildren(
    caption("Engine.step · One decision per animal"),
    ...cards,
    $("#engine .bottom"),
  );
  const map = flow("code-map");
  const mapped = [];
  const parts = all("#code-map article"),
    titles = all("#code-map .head");
  const labels = all("#code-map .label b");
  for (const [i, title] of titles.entries()) {
    mapped.push(title);
    labels.forEach((label, j) => {
      const item = parts[i + 2 * j];
      item.prepend(caption(label.textContent));
      mapped.push(item);
    });
  }
  map.replaceChildren(...mapped, $("#code-map footer"));
  flow("hopper");
  for (const el of all("#hopper aside br,#endocrine .node br"))
    el.replaceWith(" ");
  const family = flow("family");
  const familyRows = [...family.children];
  family.replaceChildren();
  for (let i = 0; i < familyRows.length; i += 3) {
    const [left, link, right] = familyRows.slice(i, i + 3);
    const title = i
      ? link.firstChild.textContent.trim()
      : [...link.childNodes]
          .map((n) => n.textContent.trim())
          .filter(Boolean)
          .join(" · ");
    family.append(caption(title), box("paths", left, right));
  }
  const detour = flow("detour");
  const net = $("#detour svg");
  net.setAttribute("viewBox", "250 80 500 341");
  net.setAttribute("width", "500");
  net.setAttribute("height", "341");
  const paths = net.querySelectorAll(":scope > path");
  // Route the memory and action arrows around the original weight diagram.
  paths[0].setAttribute("d", "M612 82V109 M604 101L612 109L620 101");
  paths[1].setAttribute(
    "d",
    "M743 245V372Q743 390 725 390H518Q500 390 500 408V418 M492 410L500 418L508 410",
  );
  const leg = box("command", $("#detour .motor"));
  const key = $("#detour .key");
  key.replaceChildren(
    ...key.querySelectorAll("b"),
    box("legend", "Thicker lines mean stronger connections."),
  );
  detour.replaceChildren(
    $("#detour h1"),
    $("#detour .total"),
    $("#detour .scene"),
    caption("Six readings update four neurons"),
    $("#detour .prior"),
    box("circuit-wrap", net, $("#detour .circuit")),
    leg,
    key,
    $("#detour .alternate"),
  );
  for (const id of [
    "sight",
    "swim",
    "endocrine",
    "inheritance",
    "hazel",
    "bodies",
  ])
    flow(id);
  const feedback = $("#endocrine > p");
  feedback.className = "cycle";
  feedback.textContent = "Feed the four signals back into the next update";
  $("#endocrine").prepend($("#endocrine .cap"));
  for (const el of all(
    "#swim .graph,#endocrine .node:not(.gold),#bodies > .node:not(.gold),#inheritance .top:not(.gold)",
  ))
    el.after(down());
  const heredity = $("#inheritance");
  heredity.append(
    $("#inheritance .bottom.mauve"),
    $("#inheritance .bottom:not(.mauve)"),
    box("cycle", "Repeat in the next generation"),
  );
  $("#detour .alternate span").textContent =
    "Same history and scent. Hide touch for this step.";
})();

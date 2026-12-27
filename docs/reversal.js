const $ = (id) => document.getElementById(id);
const variants = {
  slot: ["Last bite", "#198468"],
  gru: ["GRU · continuous", "#d45f35"],
  binary: ["GRU · thresholded", "#5c65b4"],
  frozen: ["Frozen at pair 4", "#aa6d18"],
  blocked: ["No recall", "#58686c"],
};
const pct = (x) => (100 * x).toFixed(2) + "%";
const hidden = new Set();
for (const name of Object.keys(reversalData.policies))
  $("model").add(new Option(name.replace("-seed", " · seed "), name));
for (const [key, [label, tint]] of Object.entries(variants)) {
  const button = document.createElement("button");
  button.textContent = label;
  button.style.setProperty("--k", tint);
  button.setAttribute("aria-pressed", true);
  button.onclick = () => {
    if (hidden.has(key)) hidden.delete(key);
    else if (hidden.size < 4) hidden.add(key);
    button.setAttribute("aria-pressed", !hidden.has(key));
    update();
  };
  $("keys").append(button);
}
function update() {
  const mode = $("model").value,
    when = $("regime").value,
    metric = $("metric").value,
    i = +$("pair").value - 1;
  const policies =
    mode === "mean"
      ? Object.values(reversalData.policies)
      : [reversalData.policies[mode]];
  const x = (i) => 58 + 83 * i,
    y = (v) => 305 - 260 * v;
  $("selected").textContent = "Encounter pair " + (i + 1) + " of 8";
  $("metricName").textContent = $("metric").selectedOptions[0].text;
  $("phase").textContent =
    "Pair " +
    (i + 1) +
    " · " +
    (when === "stable"
      ? "no change"
      : i < 4
        ? "before switch"
        : "after switch");
  let svg = '<g font-size="15" font-family="Arial" fill="#516963">';
  if (when === "flip")
    svg +=
      '<rect fill="#f8eee4" x="348.5" y="38" width="309" height="267" rx="6"/><text x="360" y="25">Danger reversed</text>';
  for (let j = 0; j <= 4; j++)
    svg +=
      '<path stroke="#d7ded9" d="M58 ' +
      y(j / 4) +
      ' H655"/><text text-anchor="end" x="50" y="' +
      (y(j / 4) + 5) +
      '">' +
      25 * j +
      "%</text>";
  for (let j = 0; j < 8; j++)
    svg +=
      '<text text-anchor="middle" x="' +
      x(j) +
      '" y="331">' +
      (j + 1) +
      "</text>";
  svg +=
    '<path stroke="#476b5e" stroke-dasharray="4 4" d="M' + x(i) + ' 38 V305"/>';
  $("numbers").replaceChildren();
  for (const [key, [label, tint]] of Object.entries(variants)) {
    const series = Array.from(
      { length: 8 },
      (_, j) =>
        policies.reduce((s, p) => s + p[when][key][j][metric], 0) /
        policies.length,
    );
    const row = document.createElement("div");
    row.className = "row";
    row.style.color = tint;
    row.innerHTML =
      "<span>" + label + "</span><strong>" + pct(series[i]) + "</strong>";
    $("numbers").append(row);
    if (hidden.has(key)) continue;
    const dashed = key === "binary" || key === "blocked";
    svg +=
      '<polyline points="' +
      series.map((v, j) => x(j) + "," + y(v)).join(" ") +
      '" fill="none" stroke="' +
      tint +
      '" stroke-width="' +
      (dashed ? 2.5 : 4) +
      '" stroke-dasharray="' +
      (dashed ? "6 6" : "none") +
      '"/>';
    series.forEach(
      (v, j) =>
        (svg +=
          '<circle fill="' +
          tint +
          '" cx="' +
          x(j) +
          '" cy="' +
          y(v) +
          '" r="' +
          ((i === j ? 7 : 4) - (dashed ? 1.8 : 0)) +
          '"><title>' +
          label +
          " · " +
          pct(v) +
          "</title></circle>"),
    );
  }
  $("curve").innerHTML = svg + "</g>";
}
for (const el of ["model", "metric", "regime", "pair"]) $(el).oninput = update;
let state = null,
  events = [];
$("examples").onclick = (e) => {
  if (e.target.id === "clear") {
    state = null;
    events = [];
  } else if (e.target.dataset.h) {
    const h = +e.target.dataset.h,
      bite = !!e.target.dataset.hurt;
    state = contactUpdate(contactWeights, state?.hidden, h, bite);
    events.push(e.target.textContent);
  }
  show();
};
function show() {
  const [b, c] = state?.risk ?? [0.5, 0.5];
  $("coral").style.width = (100 * c) / (c + b) + "%";
  $("blue").style.width = (100 * b) / (c + b) + "%";
  $("coral").textContent = c > 0.25 ? "Coral " + pct(c) : "";
  $("blue").textContent = b > 0.25 ? "Blue " + pct(b) : "";
  $("sequence").textContent = state
    ? "Coral " +
      pct(c) +
      " · Blue " +
      pct(b) +
      " · " +
      events.slice(-6).join(" → ")
    : "No observations. The bars show an even prior. Movement starts without a recalled cue.";
}
update();
show();
document.querySelector("main").inert = false;

const fs = require("node:fs");
const study = require("../results/reversal.json");
const values = JSON.stringify(study, (k, v) =>
  typeof v === "number" ? +v.toFixed(6) : v,
);
fs.writeFileSync(
  "docs/reversal-data.js",
  "const reversalData = " + values + ";\n",
);

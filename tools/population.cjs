const { eco, run } = require("./ecosystem.cjs");
const fs = require("node:fs");
const rows = ["seed,mode,tick,count,energy,speed,biomass,bites,births,deaths"];
for (const mode of ["slot", "blocked", "binary", "gru"]) {
  for (const seed of [1, 2, 3, 4, 31, 45]) {
    const s = eco.create(seed);
    s.mode = mode;
    run(s, 9000, 4200);
    for (const row of s.history)
      if (row.tick % 300 === 0)
        rows.push([seed, mode, ...Object.values(row)].join(","));
    console.log(mode, seed, s.agents.length, s.generation);
  }
}
fs.writeFileSync("results/population.csv", rows.join("\n") + "\n");

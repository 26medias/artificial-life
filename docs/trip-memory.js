// One recurrent steering network per individual. A second, slower network
// hears only the outcome of the previous walk. No map or trial counter.
"use strict";
const TripMemory = ((D) => {
  const size = 3;
  function check(a, n) {
    if (
      !Array.isArray(a) ||
      a.length !== n ||
      !Array.from(a).every(Number.isFinite)
    )
      throw TypeError("Expected " + n + " finite values");
  }
  function initial() {
    return [0, 0, 0];
  }
  function compile(row) {
    check(row, 85);
    const w = Object.freeze(row.slice());
    // Each unit reads the old state. Updating one at a time in place would
    // let earlier units influence later ones during the same transition.
    function update(last, meal) {
      check(last, size);
      if (typeof meal !== "boolean")
        throw TypeError("Report whether a meal occurred");
      const sign = meal ? 1 : -1;
      return last.map((_, i) => {
        const k = 49 + i * 8;
        let base = 0,
          gain = 0;
        for (let j = 0; j < size; j++) {
          base += w[k + j] * last[j];
          gain += w[k + 5 + j] * last[j];
        }
        return Math.tanh(base + w[k + 4] + sign * (gain + w[k + 3]));
      });
    }
    function biases(last) {
      check(last, size);
      const b = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++)
        for (let j = 0; j < size; j++) b[i] += w[73 + 3 * i + j] * last[j];
      return b;
    }
    function motor(last) {
      const b = biases(last);
      const v = w.slice(0, 49);
      for (let i = 0; i < 4; i++) v[i * 11 + 10] += b[i];
      return D.compile(v);
    }
    return { weights: w, update, biases, motor };
  }
  function feedback(brain, last, success, report = "real") {
    switch (report) {
      case "erase":
        return initial();
      case "real":
        return brain.update(last, success);
      case "miss":
        return brain.update(last, false);
      case "meal":
        return brain.update(last, true);
      default:
        throw RangeError("Unknown feedback");
    }
  }
  function visit(brain, world, last, { report = "real", record = true } = {}) {
    const net = brain.motor(last);
    const trip = D.run(world, net, "intact", { record });
    const next = feedback(brain, last, !!trip.arrived, report);
    return { trip, before: last.slice(), next, report };
  }
  return { initial, compile, feedback, visit };
})(typeof module !== "undefined" ? require("./detour-world.js") : DetourWorld);
if (typeof module !== "undefined") module.exports = TripMemory;

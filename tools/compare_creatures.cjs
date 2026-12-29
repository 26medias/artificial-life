// Read a sensory history on stdin. Compare scalar and SIMD on the same stream.
const { readFileSync } = require("node:fs");
const { deepStrictEqual } = require("node:assert/strict");
const { resolve } = require("node:path");
const { compile } = require("../docs/creature-brain.js");
const request = JSON.parse(readFileSync(0, "utf8"));
const source = resolve(__dirname, "../docs");
const data = JSON.parse(
  readFileSync(resolve(source, "brains", request.seed + ".json"), "utf8"),
);
const scalar = compile(data);
const simd = compile(
  data,
  new WebAssembly.Module(readFileSync(resolve(source, "vision.wasm"))),
);
let state = scalar.initial();
const rows = request.frames.map(({ obs, options }) => {
  const expected = scalar.step(state, obs, options);
  const fast = simd.step(state, obs, options);
  deepStrictEqual(fast, expected);
  state = simd.validate(fast.state);
  const {
    state: { panoramas, ...rest },
    ...signals
  } = fast;
  return { ...rest, ...signals };
});
process.stdout.write(JSON.stringify(rows));

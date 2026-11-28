/* Verify the visualiser's JavaScript forward pass against the exported Q values.
 *
 *   node tools/verify_visualizer.js visualize.html
 *
 * The page is evaluated with a minimal DOM stub, then window.__policyCheck
 * (filled in by the page's own self-test) is printed.
 */

const fs = require("fs");
const vm = require("vm");

const file = process.argv[2] || "index.html";
const html = fs.readFileSync(file, "utf8");

const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
if (!scriptMatch) {
  console.error("no <script> block found");
  process.exit(2);
}
const code = scriptMatch[1];

function ctxProxy() {
  const store = {};
  return new Proxy(store, {
    get(target, key) {
      if (key in target) return target[key];
      return () => {};
    },
    set(target, key, value) {
      target[key] = value;
      return true;
    },
  });
}

function element() {
  return {
    textContent: "",
    className: "",
    style: {},
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {} },
    addEventListener() {},
    querySelector() { return element(); },
    clientWidth: 1120,
    width: 1120,
    height: 360,
    getContext() { return ctxProxy(); },
  };
}

const canvas = element();
const sandbox = {
  console,
  document: {
    getElementById: (id) => (id === "cv" ? canvas : element()),
    querySelector: () => element(),
    querySelectorAll: () => [],
  },
  window: { addEventListener() {}, devicePixelRatio: 1 },
  requestAnimationFrame: () => 0,
  Math,
  Array,
  Object,
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "visualize.html" });

const result = sandbox.window.__policyCheck;
if (!result) {
  console.error("FAIL: the page did not run its self-test");
  process.exit(1);
}
console.log(
  `policy check: ${result.cases} cases, worst |ΔQ| = ${result.worstAbsError.toExponential(2)} ` +
  `(relative ${result.worstRelError.toExponential(2)}), argmax mismatches = ${result.mismatched}`
);
process.exit(result.mismatched === 0 && result.worstRelError < 1e-4 ? 0 : 1);

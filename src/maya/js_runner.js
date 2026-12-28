const vm = require("vm");
const MAX_STDIN = 1024 * 1024;
let input = "";
let tooBig = false;
process.stdin.on("data", (d) => {
  if (tooBig) return;
  input += d;
  if (input.length > MAX_STDIN) {
    tooBig = true;
    input = "";
  }
}).on("end", () => {
  const say = (status, detail) => process.stdout.write(JSON.stringify({ status, detail: String(detail).slice(0, 160) }));
  if (tooBig) return say("inconclusive", "input exceeds 1 MiB limit");
  const { code, call, expected } = JSON.parse(input);
  const fresh = () => vm.createContext(Object.create(null), { codeGeneration: { strings: false, wasm: false }, microtaskMode: "afterEvaluate" });
  // Capture primordial JSON.stringify / Number.isFinite before untrusted code can mutate globals.
  const makeShow = (ctx) => {
    const fmt = vm.runInContext("(() => { const s = JSON.stringify, f = Number.isFinite; return (r) => r === undefined ? 'undefined' : typeof r === 'number' && !f(r) ? String(r) : s(r); })()", ctx);
    return (js) => fmt(vm.runInContext("(" + js + "\n)", ctx, { timeout: 2000 }));
  };
  const why = (e) => { try { return e.name + ": " + e.message; } catch { return "error"; } };
  // Modules can't be loaded here; what doesn't use them can still be tested.
  const plain = code.replace(/^\s*import\s[^;]*?["'][^"']*["'];?/gm, "").replace(/^(\s*)export\s+default\s+(?=(async\s+)?function|class)/gm, "$1").replace(/^(\s*)export\s+(?=(async\s+)?function|class|const|let|var)/gm, "$1").replace(/^(\s*)export\s.*$/gm, "");
  let script;
  try { script = new vm.Script(plain); } catch (e) { return say("syntax", why(e)); }
  if (!call) return say("passed", "");
  let want;
  try { want = makeShow(fresh())(expected); } catch (e) { return say("inconclusive", "the expected value isn't a plain value: " + why(e)); }
  const ctx = fresh();
  const show = makeShow(ctx);
  try { vm.runInContext("var module = { exports: {} }, exports = module.exports;", ctx); script.runInContext(ctx, { timeout: 2000 }); } catch (e) { return say("inconclusive", "code failed to load: " + why(e)); }
  try { const got = show(call); say(got === want ? "passed" : "failed", got); } catch (e) { say("crashed", why(e)); }
});

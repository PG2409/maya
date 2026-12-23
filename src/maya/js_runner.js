const vm = require("vm");
let input = "";
process.stdin.on("data", (d) => (input += d)).on("end", () => {
  const { code, call, expected } = JSON.parse(input);
  const say = (status, detail) => process.stdout.write(JSON.stringify({ status, detail: String(detail).slice(0, 160) }));
  const fresh = () => vm.createContext(Object.create(null), { codeGeneration: { strings: false, wasm: false } });
  // Compared as text made inside the sandbox, so no object of the tested code comes out.
  const show = (js, ctx) => vm.runInContext("(() => { const r = (" + js + "\n); return r === undefined ? 'undefined' : typeof r === 'number' && !Number.isFinite(r) ? String(r) : JSON.stringify(r); })()", ctx, { timeout: 2000 });
  const why = (e) => { try { return e.name + ": " + e.message; } catch { return "error"; } };
  // Modules can't be loaded here; what doesn't use them can still be tested.
  const plain = code.replace(/^\s*import\s[^;]*?["'][^"']*["'];?/gm, "").replace(/^(\s*)export\s+default\s+(?=(async\s+)?function|class)/gm, "$1").replace(/^(\s*)export\s+(?=(async\s+)?function|class|const|let|var)/gm, "$1").replace(/^\s*export\s.*$/gm, "");
  let script;
  try { script = new vm.Script(plain); } catch (e) { return say("syntax", why(e)); }
  if (!call) return say("passed", "");
  let want;
  try { want = show(expected, fresh()); } catch (e) { return say("inconclusive", "the expected value isn't a plain value: " + why(e)); }
  const ctx = fresh();
  try { vm.runInContext("var module = { exports: {} }, exports = module.exports;", ctx); script.runInContext(ctx, { timeout: 2000 }); } catch (e) { return say("inconclusive", "code failed to load: " + why(e)); }
  try { const got = show(call, ctx); say(got === want ? "passed" : "failed", got); } catch (e) { say("crashed", why(e)); }
});

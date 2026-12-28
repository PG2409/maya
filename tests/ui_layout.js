// Layout checks in a real headless Edge, against the real app on a temporary account folder:
//   node tests/ui_layout.js            (needs target/release/sri.exe or target/debug/sri.exe, and Edge)
// Nothing under %LOCALAPPDATA%\Maya is touched: the app gets its own LOCALAPPDATA. Exit code 1 on any failure.
const assert = require("assert"), fs = require("fs"), os = require("os"), path = require("path"), http = require("http");
const { spawn } = require("child_process");

const ROOT = path.join(__dirname, "..");
// `cargo test` passes the binary it just built, so the page embedded in it is the one in the tree.
const EXE = process.env.SRI_EXE || ["target/release/sri.exe", "target/debug/sri.exe"].map((p) => path.join(ROOT, p)).find((p) => fs.existsSync(p));
const EDGE = ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe"].find((p) => fs.existsSync(p));
if (!EXE || !EDGE) { console.log("skipped: needs a built sri.exe and Edge or Chrome"); process.exit(0); }
const PORT = 18770 + (process.pid % 20), DEBUG = 19330 + (process.pid % 20);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "maya_layout_"));
let failed = 0;
const check = (ok, what) => { console.log((ok ? "ok   " : "FAIL ") + what); if (!ok) failed++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const req = (method, url, body, token) => new Promise((resolve, reject) => {
  const data = body === undefined ? "" : typeof body === "string" ? body : JSON.stringify(body);
  const r = http.request(url, { method, headers: Object.assign({ "Content-Type": "application/json", "Content-Length": Buffer.byteLength(data) }, token ? { Authorization: "Bearer " + token } : {}) }, (res) => {
    let s = ""; res.on("data", (d) => (s += d)); res.on("end", () => resolve({ status: res.statusCode, body: s }));
  });
  r.on("error", reject); r.end(data);
});

// WCAG contrast of two #rrggbb colours.
const lum = (h) => { const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
const contrast = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

const VIEWPORTS = [
  { name: "1280x720", width: 1280, height: 720, scale: 1 },
  { name: "1920x1080", width: 1920, height: 1080, scale: 1 },
  { name: "440x620", width: 440, height: 620, scale: 1 },
  { name: "200% zoom", width: 640, height: 360, scale: 2 },
];
const LONG = "A very long name without any break so that it must be cut or wrapped and never push the page sideways ".repeat(3).trim().replace(/ /g, "_");

async function main() {
  // Palette first: it needs no browser.
  const css = fs.readFileSync(path.join(ROOT, "ui/app.css"), "utf8");
  const v = (n) => (css.match(new RegExp("--" + n + ":\\s*(#[0-9A-Fa-f]{6})")) || [])[1];
  assert.deepStrictEqual([v("canvas"), v("panel"), v("ink"), v("accent")].map((x) => x.toUpperCase()), ["#000000", "#0D1117", "#E6EDF3", "#58A6FF"]);
  for (const [fg, bg] of [["ink", "canvas"], ["ink", "panel"], ["accent", "canvas"], ["accent", "panel"], ["muted", "canvas"], ["muted", "panel"], ["ok", "canvas"], ["warn", "canvas"], ["bad", "canvas"]]) {
    const r = contrast(v(fg), v(bg));
    check(r >= 4.5, `contrast ${fg} on ${bg} is ${r.toFixed(1)}:1 (needs 4.5)`);
  }
  check(contrast(v("on-accent"), v("accent")) >= 4.5, "text on an accent button is readable");
  check(contrast(v("edge"), v("canvas")) >= 3, `the resting edge of an input reads at ${contrast(v("edge"), v("canvas")).toFixed(2)}:1 (needs 3)`);
  check(contrast(v("edge-hover"), v("canvas")) >= 3, "the hover edge reads at 3:1 or more");

  const app = spawn(EXE, ["serve", "--ui", "--port", String(PORT)], { env: Object.assign({}, process.env, { LOCALAPPDATA: tmp }), stdio: "ignore" });
  const edge = spawn(EDGE, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${DEBUG}`, `--user-data-dir=${path.join(tmp, "edge")}`, "about:blank"], { stdio: "ignore" });
  const stop = () => { app.kill(); edge.kill(); try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (_) {} };
  process.on("exit", stop);
  try {
    for (let i = 0; i < 60; i++) { try { if ((await req("GET", `http://127.0.0.1:${PORT}/api/setup`)).status === 200) break; } catch (_) {} await sleep(250); }
    const made = await req("POST", `http://127.0.0.1:${PORT}/api/setup`, { name: "layout", password: "layout test password 123", kind: "office" });
    const token = JSON.parse(made.body).token;
    assert(token, "setup gave a token: " + made.status + " " + made.body);
    // A file with a very long name, so the Drive list has one.
    await req("POST", `http://127.0.0.1:${PORT}/api/drive/upload?area=team&name=${encodeURIComponent(LONG + ".md")}`, "# long", token);

    let tab = null;
    for (let i = 0; i < 60 && !tab; i++) { try { tab = JSON.parse((await req("GET", `http://127.0.0.1:${DEBUG}/json`)).body).find((t) => t.type === "page"); } catch (_) {} if (!tab) await sleep(250); }
    assert(tab, "Edge started");
    const ws = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((r) => (ws.onopen = r));
    let id = 0; const waiting = new Map();
    ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); } };
    const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
    const run = async (expression) => {
      const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
      if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 400));
      return r.result.result.value;
    };
    await send("Page.enable");
    const open = async (vp) => {
      await send("Emulation.setDeviceMetricsOverride", { width: vp.width, height: vp.height, deviceScaleFactor: vp.scale, mobile: false });
      await send("Page.navigate", { url: `http://127.0.0.1:${PORT}/` });
      await sleep(600);
      await run(`sessionStorage.setItem("maya_token", ${JSON.stringify(token)}); localStorage.removeItem("maya_rail")`);
      await send("Page.navigate", { url: `http://127.0.0.1:${PORT}/` });
      for (let i = 0; i < 40; i++) { if (await run(`!!document.querySelector("#nav button")`)) break; await sleep(250); }
    };
    // What a person would call a broken page: the page itself scrolls, or something sticks out of its pane.
    const PROBE = `(() => {
      const d = document.documentElement, clipped = (e) => { for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) { const s = getComputedStyle(p); if (s.overflowX !== "visible" || s.overflowY !== "visible") return true; } return false; };
      const out = [...document.querySelectorAll("body *")].filter((e) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.position !== "fixed" && !e.classList.contains("skip") && !e.closest("[hidden],dialog:not([open])") && e.offsetParent !== null && (r.right > innerWidth + 1 || r.left < -1) && !clipped(e); });
      const tall = [...document.querySelectorAll("body *")].filter((e) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.height > 0 && s.visibility !== "hidden" && !e.classList.contains("skip") && e.offsetParent !== null && r.bottom > innerHeight + 1 && !clipped(e); });
      const moved = [...document.querySelectorAll("*")].filter((e) => e.scrollTop > 0 && e.tagName !== "MAIN").slice(0, 3).map((e) => e.tagName + "#" + e.id + "." + e.className + " top=" + e.scrollTop);
      const big = [...document.querySelectorAll("body > *, .shell > *, .stage > *")].map((e) => e.tagName + "#" + e.id + "." + e.className + " h=" + Math.round(e.getBoundingClientRect().height) + " sh=" + e.scrollHeight).slice(0, 8);
      const abs = [...document.querySelectorAll("body *")].filter((e) => { const s = getComputedStyle(e), r = e.getBoundingClientRect(); return (s.position === "absolute" || s.position === "fixed") && r.bottom > innerHeight + 1 && r.height > 0; }).slice(0, 4).map((e) => e.tagName + "#" + e.id + "." + String(e.className).slice(0, 40) + " b=" + Math.round(e.getBoundingClientRect().bottom) + " vis=" + getComputedStyle(e).visibility + " op=" + getComputedStyle(e).opacity);
      return { abs, moved, big, root: d.scrollHeight + "/" + innerHeight + " body " + document.body.scrollHeight, tall: tall.slice(0, 3).map((e) => e.tagName + "#" + e.id + "." + e.className + " " + Math.round(e.getBoundingClientRect().bottom)), vertical: Math.max(d.scrollHeight, document.body.scrollHeight) - innerHeight, horizontal: Math.max(d.scrollWidth, document.body.scrollWidth) - innerWidth, out: out.slice(0, 4).map((e) => e.tagName + "#" + e.id + "." + e.className) };
    })()`;
    const go = (f) => run(`document.querySelector('#nav button[data-feature="' + ${JSON.stringify(f)} + '"]').click()`);
    const features = await (async () => { await open(VIEWPORTS[0]); return run(`[...document.querySelectorAll("#nav button")].map((b) => b.dataset.feature)`); })();
    check(features.length >= 4, "the sidebar lists the pages: " + features.join(", "));

    for (const vp of VIEWPORTS) {
      await open(vp);
      for (const f of features) {
        await go(f);
        await sleep(250);
        const p = await run(PROBE);
        check(p.vertical <= 1 && p.horizontal <= 1 && p.out.length === 0, `${vp.name}, ${f}: no page scroll, nothing sticks out ${JSON.stringify(p)}`);
      }
      // The Drive list with the long name: it is cut inside its pane.
      await go("drive"); await sleep(600);
      const drive = await run(PROBE);
      check(drive.vertical <= 1 && drive.horizontal <= 1 && drive.out.length === 0, `${vp.name}: a ${LONG.length}-character file name does not widen the page ${JSON.stringify(drive)}`);

      // A 12-step agent trace, with long names: no two step cards overlap, and the page stays still.
      const goalFeature = features.find((f) => f === "agents") || features.find((f) => f === "goals");
      if (goalFeature) {
        await go(goalFeature);
        await sleep(300);
        const trace = await run(`(async () => {
          const real = window.fetch, json = (o) => new Response(JSON.stringify(o), { status: 200, headers: { "content-type": "application/json" } });
          const steps = Array.from({ length: 12 }, (_, i) => ({ id: i < 3 ? "part" + i : "s" + i, agent: "Agent number " + i + " ${LONG}", status: ["verified", "pending", "verified"][i % 3], place: "this computer", after: i < 3 ? [] : [i < 6 ? "part0" : "s" + (i - 3)], problem: i === 5 ? "The check found a problem in ${LONG}" : "", goal: "Do part " + i + " ${LONG}" }));
          const goal = { id: "g1", text: "A long goal ${LONG}", state: "done", group: "here", mine: true, places: [], steps, held: [], all_tokens: 0, all_notes: 0 };
          window.fetch = async (url, o) => (String(url).split("?")[0] === "/api/goals" ? json({ goals: [goal], plans: [] }) : String(url).startsWith("/api/goals/g1") ? json(goal) : real(url, o));
          const away = document.querySelector('#nav button[data-feature="chat"]');
          away.click();
          document.querySelector('#nav button[data-feature="${goalFeature}"]').click();
          const found = () => [...document.querySelectorAll("button")].filter((x) => x.textContent.includes("A long goal"));
          const buttons = found();
          for (let i = 0; i < 30 && !buttons.length; i++) { await new Promise((r) => setTimeout(r, 100)); buttons.push(...found()); }
          buttons[0]?.click();
          await new Promise((r) => setTimeout(r, 600));
          window.fetch = real;
          const r = [...document.querySelectorAll("#goal-steps .step")].map((e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; });
          let clash = 0;
          for (let i = 0; i < r.length; i++) for (let j = i + 1; j < r.length; j++) { const a = r[i], c = r[j]; if (a[0] < c[2] - 1 && c[0] < a[2] - 1 && a[1] < c[3] - 1 && c[1] < a[3] - 1) clash++; }
          const done = [...document.querySelectorAll("#goal-steps .step.done")], hidden = done.filter((e) => getComputedStyle(e.querySelector(".step-body")).display === "none").length;
          let opened = false;
          if (done[0]) { done[0].querySelector(".step-toggle").click(); opened = getComputedStyle(done[0].querySelector(".step-body")).display !== "none"; }
          return { cards: r.length, clash, buttons: buttons.length, done: done.length, hidden, opened };
        })()`);
        const p = await run(PROBE);
        check(trace.cards === 12 && trace.clash === 0, `${vp.name}: 12 step cards with long names, ${trace.clash} overlapping ${JSON.stringify(trace)}`);
        check(p.vertical <= 1 && p.horizontal <= 1, `${vp.name}: the page stays still with 12 steps ${JSON.stringify(p)}`);
        check(trace.done > 0 && trace.hidden === trace.done && trace.opened, `${vp.name}: finished steps are one line and open on their arrow ${JSON.stringify(trace)}`);
      }
    }

    // A 4,000-word answer arrives in pieces and is whole at the end; only the chat pane scrolls; the prompt marks jump.
    await open(VIEWPORTS[0]);
    await go("chat");
    const words = Array.from({ length: 4000 }, (_, i) => "word" + i).join(" ");
    const got = await run(`(async () => {
      const real = window.fetch;
      window.fetch = async (url, o) => {
        if (String(url).includes("/api/dispatch")) return new Response("{}", { status: 400, headers: { "content-type": "application/json" } });
        if (!String(url).includes("/api/chat")) return real(url, o);
        const enc = new TextEncoder(), all = ${JSON.stringify(words)}.split(" ");
        return new Response(new ReadableStream({ async start(c) {
          for (let i = 0; i < all.length; i += 500) { c.enqueue(enc.encode("data: " + JSON.stringify({ delta: all.slice(i, i + 500).join(" ") + " " }) + "\\n\\n")); await new Promise((r) => setTimeout(r, 5)); }
          c.enqueue(enc.encode("data: " + JSON.stringify({ done: true, text: all.join(" "), truncated: false, tok_per_sec: 1 }) + "\\n\\n")); c.close();
        } }), { status: 200, headers: { "content-type": "text/event-stream" } });
      };
      document.getElementById("chat-input").value = "write a long answer";
      document.getElementById("chat-form").requestSubmit();
      await new Promise((r) => setTimeout(r, 1500));
      window.fetch = real;
      const bots = document.querySelectorAll("#chat-log .msg.bot"), last = bots[bots.length - 1];
      return { words: last.textContent.trim().split(/\\s+/).filter((w) => w.startsWith("word")).length, ticks: document.querySelectorAll(".prompt-tick, .tick").length };
    })()`);
    check(got.words === 4000, `a 4,000-word answer is whole (${got.words} words)`);
    const p = await run(PROBE);
    check(p.vertical <= 1 && p.horizontal <= 1, "a 4,000-word answer scrolls inside the chat pane only " + JSON.stringify(p));
    const pane = await run(`(() => { const l = document.getElementById("chat-log"); return { inner: l.scrollHeight > l.clientHeight, page: document.documentElement.scrollHeight - innerHeight }; })()`);
    check(pane.inner && pane.page <= 1, "the chat pane scrolls and the page does not " + JSON.stringify(pane));

    // A second question makes the right-edge marks appear; a mark takes the reader back to its question.
    const jump = await run(`(async () => {
      const real = window.fetch;
      window.fetch = async (url, o) => {
        if (String(url).includes("/api/dispatch")) return new Response("{}", { status: 400, headers: { "content-type": "application/json" } });
        if (!String(url).includes("/api/chat")) return real(url, o);
        return new Response('data: {"delta":"ok"}\\n\\ndata: {"done":true,"text":"ok","truncated":false,"tok_per_sec":1}\\n\\n', { status: 200, headers: { "content-type": "text/event-stream" } });
      };
      document.getElementById("chat-input").value = "and a short one";
      document.getElementById("chat-form").requestSubmit();
      await new Promise((r) => setTimeout(r, 600));
      window.fetch = real;
      const log = document.getElementById("chat-log"), nav = document.getElementById("prompt-nav"), marks = nav.querySelectorAll("button");
      log.scrollTop = log.scrollHeight;
      marks[0].click();
      // A smooth scroll over a long answer takes a while.
      const seen = () => { const f = log.querySelector(".msg.user").getBoundingClientRect(), box = log.getBoundingClientRect(); return f.top >= box.top - 1 && f.bottom <= box.bottom + 1; };
      for (let i = 0; i < 40 && !seen(); i++) await new Promise((r) => setTimeout(r, 100));
      return { marks: marks.length, shown: !nav.hidden, inView: seen(), top: log.scrollTop };
    })()`);
    check(jump.marks === 2 && jump.shown && jump.inView, "the prompt marks appear and jump back to their question " + JSON.stringify(jump));

    // The sidebar choice is remembered.
    const before = await run(`document.getElementById("rail-toggle").getAttribute("aria-expanded")`);
    await run(`document.getElementById("rail-toggle").click()`);
    await sleep(300);
    const stored = await run(`localStorage.getItem("maya_rail")`);
    await send("Page.navigate", { url: `http://127.0.0.1:${PORT}/` });
    for (let i = 0; i < 40; i++) { if (await run(`!!document.querySelector("#nav button")`)) break; await sleep(250); }
    const after = await run(`document.getElementById("rail-toggle").getAttribute("aria-expanded")`);
    check(before === "true" && stored === "closed" && after === "false", `the sidebar stays collapsed after a reload (${before} -> ${stored} -> ${after})`);


    // ---- Phase 3: sidebar, drawer, focus, edges, motion, the small window, and pictures of what was checked.
    const shots = path.join(ROOT, "target", "ui-shots");
    fs.mkdirSync(shots, { recursive: true });
    const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "png" }); fs.writeFileSync(path.join(shots, name + ".png"), Buffer.from(r.result.data, "base64")); };
    const COLOR = `const rgb = (s) => (s.match(/[\\d.]+/g) || []).slice(0, 3).map(Number), L = (c) => { const k = c.map((x) => x / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)); return 0.2126 * k[0] + 0.7152 * k[1] + 0.0722 * k[2]; }, CR = (a, b) => { const [x, y] = [L(a), L(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };`;
    for (const vp of VIEWPORTS) {
      await open(vp);
      await go("chat"); await sleep(300);
      await shot("chat-" + vp.name.replace(/\W+/g, "-"));
    }
    // Desktop: the sidebar pushes the content (no overlap, no animation), and below 960px it is a drawer.
    await open(VIEWPORTS[0]);
    const push = await run(`(() => {
      const r = (s) => document.querySelector(s).getBoundingClientRect(), rail = r("#rail"), stage = r(".stage"), cs = getComputedStyle(document.querySelector(".shell"));
      return { railRight: rail.right, stageLeft: stage.left, duration: cs.transitionDuration, position: getComputedStyle(document.querySelector("#rail")).position };
    })()`);
    check(push.railRight <= push.stageLeft + 1 && push.duration === "0s" && push.position !== "fixed", `1280x720: the sidebar pushes the page and does not cover it, with no transition ${JSON.stringify(push)}`);
    await run(`document.getElementById("rail-toggle").click()`); await sleep(100);
    const closed = await run(`document.querySelector(".stage").getBoundingClientRect().left`);
    check(closed <= 1, `1280x720: closing the sidebar gives the page its room at once (${closed})`);
    await run(`document.getElementById("rail-open").click()`); await sleep(100);
    await open(VIEWPORTS[2]);
    await run(`document.getElementById("rail-open").click()`); await sleep(400);
    const drawer = await run(`(() => { const e = document.querySelector("#rail"), s = getComputedStyle(e); return { position: s.position, animation: s.animationName, z: s.zIndex }; })()`);
    check(drawer.position === "fixed" && drawer.animation === "drawer-in" && Number(drawer.z) >= 40, `440x620: the sidebar is a transform drawer ${JSON.stringify(drawer)}`);
    await shot("drawer-440x620");
    await run(`document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))`);

    // Edges of inputs (3:1 against their own surface), on the Settings-like pages.
    await open(VIEWPORTS[0]);
    let weak = [];
    for (const f of features) {
      await go(f); await sleep(200);
      weak = weak.concat(await run(`(() => { ${COLOR}
        return [...document.querySelectorAll("input:not([type=checkbox]):not([type=radio]):not([type=file]), textarea, select")].filter((e) => e.getBoundingClientRect().width > 0 && getComputedStyle(e).visibility !== "hidden").map((e) => { const s = getComputedStyle(e); return { id: e.id || e.name || e.tagName, ratio: CR(rgb(s.borderTopColor), rgb(s.backgroundColor)) }; }).filter((x) => x.ratio < 3);
      })()`));
    }
    check(weak.length === 0, "every visible input edge reads at 3:1 against its own surface " + JSON.stringify(weak.slice(0, 4)));

    // Keyboard: every element reached by Tab shows a ring (or the border the composer turns into).
    await go("chat"); await sleep(300);
    const key = (k) => send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code: k }).then(() => send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code: k }));
    await run(`document.body.focus()`);
    const seen = [];
    for (let i = 0; i < 14; i++) {
      await key("Tab"); await sleep(40);
      seen.push(await run(`(() => { const e = document.activeElement, s = getComputedStyle(e); const box = e.closest(".prompt-bar"); return { tag: e.tagName + "#" + e.id, ring: s.outlineStyle !== "none" && parseFloat(s.outlineWidth) >= 2, border: box ? getComputedStyle(box).borderTopColor : "", visible: e.getBoundingClientRect().width > 0 }; })()`));
    }
    const noRing = seen.filter((x) => x.visible && x.tag !== "BODY#" && !x.ring && !x.border.startsWith("rgb(88, 166, 255)"));
    check(seen.filter((x) => x.visible).length >= 5 && noRing.length === 0, "keyboard focus is visible on every element Tab reaches " + JSON.stringify(noRing.slice(0, 3)));

    // Reduced motion: nothing animates or transitions.
    await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
    const calm = await run(`(() => { const out = []; for (const e of document.querySelectorAll(".orb, .shell, #rail, button, .step")) { const s = getComputedStyle(e); if (s.animationName !== "none" || s.transitionDuration.split(",").some((d) => parseFloat(d) > 0)) out.push(e.tagName + "." + e.className); } return out.slice(0, 5); })()`);
    check(calm.length === 0, "with reduced motion nothing animates or transitions " + JSON.stringify(calm));
    await send("Emulation.setEmulatedMedia", { features: [] });

    // Ask Maya (440x620): a real header, no page scroll, Offline Lock and the composer inside the window.
    await send("Emulation.setDeviceMetricsOverride", { width: 440, height: 620, deviceScaleFactor: 1, mobile: false });
    await send("Page.navigate", { url: `http://127.0.0.1:${PORT}/?quick=1` });
    await sleep(600);
    await run(`sessionStorage.setItem("maya_token", ${JSON.stringify(token)})`);
    await send("Page.navigate", { url: `http://127.0.0.1:${PORT}/?quick=1` });
    await sleep(1500);
    const quick = await run(`(() => { const vis = (s) => { const e = document.querySelector(s); if (!e) return false; const r = e.getBoundingClientRect(), c = getComputedStyle(e); return r.width > 0 && r.height > 0 && c.display !== "none" && r.right <= innerWidth + 1 && r.bottom <= innerHeight + 1; };
      return { quick: document.documentElement.classList.contains("quick"), emblem: vis(".emblem"), word: vis(".wordmark"), lock: vis("#offline-switch"), composer: vis(".prompt-bar"), page: document.documentElement.scrollHeight - innerHeight, wide: document.documentElement.scrollWidth - innerWidth }; })()`);
    check(quick.quick && quick.emblem && quick.word && quick.lock && quick.composer && quick.page <= 1 && quick.wide <= 1, "Ask Maya has its own header with the emblem and Offline Lock, the composer fits, and the page does not scroll " + JSON.stringify(quick));
    await shot("ask-maya-440x620");

    // Models page: live capacity headroom meters, warnings, tiers, and model Fit badges.
    await open(VIEWPORTS[0]);
    const capMock = await run(`(async () => {
      const real = window.fetch, G = 2 ** 30;
      const json = (o) => new Response(JSON.stringify(o), { status: 200, headers: { "content-type": "application/json" } });
      window.fetch = async (url, o) => {
        if (String(url) === "/api/models/capacity") return json({
          gpu: "NVIDIA GeForce RTX 5060 Laptop GPU",
          vram: { total: 8 * G, free: 6.4 * G, usable: 6.5 * G, headroom: 5.5 * G },
          ram: { total: 16 * G, free: 4.1 * G, usable: 10.5 * G, headroom: 2.2 * G },
          cores: 28,
          disk_free: 118.8e9,
          warnings: ["Only 4.1 GB of memory is free. Close other big apps for faster answers."],
          fast_gpu_only: { max_bytes: 5.9e9, recommended: "9B Q4_K_M text @ 16K", max_context: 16384, speed: "About 40 tokens a second" },
          hybrid_gpu_ram: { max_bytes: 17.1e9, recommended: "24B Q4_K_M text @ 8K", max_context: 8192, speed: "10 to 25 tokens a second" },
          ssd_stream_offline: { max_bytes: 68.8e9, recommended: "Large offline MoE pack", max_context: 4096, speed: "Under 1 token a second" },
        });
        if (String(url) === "/api/models") return json({
          can_change: true, can_download: true, idle_minutes: 0, address: "http://127.0.0.1:11435/v1",
          models: [
            { id: "qwen3.5-9b-gguf", bytes: 6.6e9, in_use: true, loaded: true, fits: "fits_gpu", runs_from: "card", speed: 41.2, note: "Only 28 of 33 layers are on the card." },
            { id: "qwen3_30b_tefq", bytes: 18.6e9, fits: "spills_ram", runs_from: "memory", speed: 17.8 },
            { id: "deepseek-v4.1-flash", bytes: 182.7e9, fits: "ssd_slow", runs_from: "disk" },
            { id: "huge-model", bytes: 420e9, fits: "too_large", runs_from: "disk" },
          ],
        });
        return real(url, o);
      };
      document.querySelector('#nav button[data-feature="models"]').click();
      await new Promise((r) => setTimeout(r, 400));
      window.fetch = real;
      return {
        meters: document.querySelectorAll(".capacity-meter").length,
        tiers: document.querySelectorAll(".capacity-tier").length,
        chips: document.querySelectorAll("#view-models .chip").length,
        warns: document.querySelectorAll("#capacity-warnings li").length,
      };
    })()`);
    check(capMock.meters === 2 && capMock.tiers === 3 && capMock.chips >= 7 && capMock.warns === 1, "Models capacity renders meters, tiers, warnings, and badges " + JSON.stringify(capMock));
    await shot("models-capacity-1280x720");

    // SkyDive desktop control card (paused after takeover) at desktop and narrow sizes.
    for (const vp of [VIEWPORTS[0], VIEWPORTS[2]]) {
      await open(vp);
      await go("chat");
      const ctrl = await run(`(async () => {
        const real = window.fetch;
        window.__realFetch = real;
        const json = (o) => new Response(JSON.stringify(o), { status: 200, headers: { "content-type": "application/json" } });
        const png = "data:image/svg+xml;utf8," + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180"><rect width="320" height="180" fill="#161b22"/><rect x="16" y="16" width="288" height="28" rx="6" fill="#0d1117" stroke="#586069"/><text x="28" y="35" fill="#e6edf3" font-size="12" font-family="sans-serif">Edge - New Tab</text></svg>');
        window.fetch = async (url, o) => {
          if (String(url) === "/api/dispatch") return json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "sky1", summary: "Use your computer to open YouTube in Edge", expires_in: 60 } });
          if (String(url) === "/api/desktop/decide") return json({ status: "allowed", control: true, message: "Working" });
          if (String(url) === "/api/control") {
            const enc = new TextEncoder();
            const lines = [
              { step: 1, thought: "Bring the open browser forward first.", did: "Switched to Edge" },
              { check: 1, ok: true, seen: "Edge is in front." },
              { step: 2, thought: "Open a new tab instead of spawning another browser.", did: "Pressed ctrl+t" },
              { check: 2, ok: true, seen: "New tab opened.", shot: png },
              { done: true, status: "paused", text: "You used the mouse or keyboard, so Maya paused. Resume when you are ready, say what to do differently, or stop the task.", can_continue: true },
            ];
            return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode("data: " + JSON.stringify(l) + "\\n\\n")); c.close(); } }), { status: 200, headers: { "content-type": "text/event-stream" } });
          }
          return real(url, o);
        };
        document.getElementById("chat-input").value = "use my computer to open YouTube in Edge";
        document.getElementById("chat-form").requestSubmit();
        for (let i = 0; i < 30; i++) {
          const allow = [...document.querySelectorAll("#chat-log button")].find((b) => b.textContent === "Allow once");
          if (allow) {
            const b = allow.getBoundingClientRect();
            return { clickAt: [b.left + b.width / 2, b.top + b.height / 2] };
          }
          await new Promise((r) => setTimeout(r, 40));
        }
        return { clickAt: null };
      })()`);
      if (ctrl && ctrl.clickAt) {
        const [x, y] = ctrl.clickAt;
        await send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
        await send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
        await sleep(450);
      }
      const state = await run(`(() => {
        const card = document.querySelector(".control-card");
        const r = card ? card.getBoundingClientRect() : null;
        const shotBtn = document.querySelector(".step-shot-btn");
        return {
          hasCard: !!card,
          state: card ? card.dataset.state : "",
          fits: !!r && r.right <= innerWidth + 1 && r.left >= -1,
          counter: (document.querySelector(".control-counter") || {}).textContent || "",
          shotBtn: !!shotBtn,
          resume: !![...document.querySelectorAll(".control-card button.primary")].find((b) => b.textContent === "Resume"),
          steer: !![...document.querySelectorAll(".control-card button")].find((b) => b.textContent === "Steer"),
          stopTask: !![...document.querySelectorAll(".control-card button")].find((b) => b.textContent === "Stop task"),
        };
      })()`);
      await run(`window.__realFetch && (window.fetch = window.__realFetch)`);
      check(state.hasCard && state.state === "paused" && state.fits && state.counter === "Step 2 of 15" && state.shotBtn && state.resume && state.steer && state.stopTask, `${vp.name}: SkyDive control card renders paused takeover cleanly ${JSON.stringify(state)}`);
      const p = await run(PROBE);
      check(p.vertical <= 1 && p.horizontal <= 1, `${vp.name}: chat view stays within viewport with SkyDive card ${JSON.stringify(p)}`);
      await shot("skydive-" + vp.name.replace(/\W+/g, "-"));
    }


    // ---- every rendered text node reads at 4.5:1 against what is really behind it (ancestor fills and opacity blended).
    const TEXT_AUDIT = `(() => {
      const parse = (s) => { let m = s.match(/^rgba?\\(([^)]+)\\)$/); if (m) { const p = m[1].split(/[ ,\\/]+/).filter(Boolean).map(Number); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; }
        m = s.match(/^color\\(srgb ([^)]+)\\)$/); if (m) { const p = m[1].split(/[ \\/]+/).filter(Boolean).map(Number); return [p[0] * 255, p[1] * 255, p[2] * 255, p.length > 3 ? p[3] : 1]; } return [0, 0, 0, 1]; };
      const over = (top, under) => { const a = top[3]; return [top[0] * a + under[0] * (1 - a), top[1] * a + under[1] * (1 - a), top[2] * a + under[2] * (1 - a), 1]; };
      const L = (c) => { const k = c.slice(0, 3).map((x) => x / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)); return 0.2126 * k[0] + 0.7152 * k[1] + 0.0722 * k[2]; };
      const CR = (a, b) => { const [x, y] = [L(a), L(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };
      const back = (e) => { const chain = []; for (let p = e; p; p = p.parentElement) chain.push(p); let bg = [0, 0, 0, 1]; for (const p of chain.reverse()) { const c = parse(getComputedStyle(p).backgroundColor); if (c[3] > 0) bg = over(c, bg); } return bg; };
      const bad = [], seen = new Set(); let n = 0;
      for (const e of document.querySelectorAll("body *")) {
        if (!([...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()))) continue;
        const r = e.getBoundingClientRect(), s = getComputedStyle(e);
        if (r.width < 2 || r.height < 2 || s.visibility === "hidden" || s.display === "none" || e.matches(".sr-only, .skip, [disabled], [disabled] *, script, style, option")) continue;
        let o = 1, off = false; for (let p = e; p; p = p.parentElement) { const ps = getComputedStyle(p); o *= Number(ps.opacity); if (ps.visibility === "hidden" || ps.display === "none") off = true; }
        if (off || o === 0 || r.right < 0 || r.bottom < 0 || r.left > innerWidth || r.top > innerHeight) continue;
        n++;
        const bg = back(e), fg = parse(s.color); fg[3] *= o;
        const ratio = CR(over(fg, bg), bg);
        const key = e.tagName + "." + e.className + "#" + e.id;
        if (ratio < 4.5 && !seen.has(key)) { seen.add(key); bad.push({ at: key, text: e.textContent.trim().slice(0, 30), ratio: Math.round(ratio * 100) / 100 }); }
      }
      return { bad, n };
    })()`;
    {
      await open(VIEWPORTS[0]);
      let weakText = [], scanned = 0;
      let nodes = 0;
      for (const f of features) { await go(f); await sleep(250); const r = await run(TEXT_AUDIT); nodes += r.n; weakText = weakText.concat(r.bad.map((b) => ({ page: f, ...b }))); scanned++; }
      check(weakText.length === 0 && nodes > 100, `every one of ${nodes} text elements on ${scanned} pages reads at 4.5:1 against what is behind it ` + JSON.stringify(weakText.slice(0, 6)));
      // The audit must be able to fail: a grey word on the page is caught.
      await run(`(() => { const e = document.createElement("p"); e.id = "probe-low"; e.textContent = "low contrast"; e.style.color = "#3a3f45"; document.querySelector("main").prepend(e); })()`);
      const caught = (await run(TEXT_AUDIT)).bad.some((b) => b.at.endsWith("#probe-low"));
      await run(`document.getElementById("probe-low").remove()`);
      check(caught, "the text audit catches a low-contrast word (control)");
    }

    // ---- rapid sign-out and sign-in in the real page: five rounds, no stacked listeners, no errors.
    {
      await open(VIEWPORTS[0]);
      await send("Runtime.enable");
      const errors = [];
      const prev = ws.onmessage;
      ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.method === "Runtime.exceptionThrown") errors.push(JSON.stringify(d.params.exceptionDetails).slice(0, 200)); prev(m); };
      const navCount = await run(`document.querySelectorAll("#nav button").length`);
      for (let round = 0; round < 5; round++) {
        await run(`document.getElementById("logout").click()`);
        for (let i = 0; i < 40; i++) { if (await run(`!document.getElementById("login").hidden && document.getElementById("shell").hidden`)) break; await sleep(100); }
        const out = await run(`({ login: !document.getElementById("login").hidden, shell: document.getElementById("shell").hidden, log: document.getElementById("chat-log").children.length })`);
        check(out.login && out.shell && out.log === 0, `sign-out ${round + 1}: the sign-in page is back and nothing of the last person is left ${JSON.stringify(out)}`);
        await run(`(() => { document.getElementById("login-name").value = "layout"; document.getElementById("login-pass").value = "layout test password 123"; document.getElementById("login-form").requestSubmit(); })()`);
        for (let i = 0; i < 60; i++) { if (await run(`document.getElementById("shell").hidden === false && !!document.querySelector("#nav button")`)) break; await sleep(100); }
      }
      const again = await run(`document.querySelectorAll("#nav button").length`);
      await run(`document.getElementById("rail-toggle").click()`); await sleep(80);
      const flipped = await run(`document.getElementById("rail-toggle").getAttribute("aria-expanded")`);
      await run(`document.getElementById("rail-open").click()`); await sleep(80);
      const back = await run(`document.getElementById("rail-toggle").getAttribute("aria-expanded")`);
      check(again === navCount && flipped === "false" && back === "true", `after 5 quick sign-outs and sign-ins the page has one set of buttons and one listener each ${JSON.stringify({ navCount, again, flipped, back })}`);
      check(errors.length === 0, "no script error during rapid sign-out and sign-in " + JSON.stringify(errors.slice(0, 2)));
      ws.onmessage = prev;
    }

    // No placeholder or demo data, and no internal names, on any page.
    let text = "";
    for (const f of features) { await go(f); await sleep(250); text += (await run(`document.body.innerText`)) + "\n"; }
    check(!/lorem ipsum|john doe|jane doe|example\.com|placeholder|TODO|demo data/i.test(text), "no placeholder or demo text on any page");
    check(!/\b(Bhav|Neel|Vak|Neelvak|Shree|Graph1)\b/.test(text), "no internal names on any page");
  } finally {
    stop();
  }
  console.log(failed ? `${failed} layout checks FAILED` : "all layout checks passed");
  process.exit(failed ? 1 : 0);
}
main().catch((e) => { console.error("FAIL", e); process.exit(1); });

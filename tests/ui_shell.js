// Loads the real ui/app.js against a small fake page and drives it: node tests/ui_shell.js (also run by tests/ui.rs).
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const ui = (f) => fs.readFileSync(path.join(__dirname, "../ui", f), "utf8");
const src = ui("app.js");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function world(meExtra = {}) {
  const els = new Map(), docL = {}, log = { fetches: [], chats: [], openMics: 0 };
  let voiceReply = null, chatReply = null, workletPort = null;
  function mk(id) {
    const L = {};
    const base = {
      id, L, hidden: false, value: "", textContent: "", innerHTML: "x", checked: false, disabled: false, title: "", href: "",
      children: [], dataset: {}, style: {}, scrollHeight: 0, scrollTop: 0, clientHeight: 0, width: 40, height: 40,
      classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
      addEventListener(t, f) { (L[t] = L[t] || []).push(f); }, removeEventListener() {},
      querySelectorAll: () => [], querySelector: () => null, contains: () => false,
      setAttribute(k, v) { base["@" + k] = v; }, getAttribute(k) { return base["@" + k] || null; }, removeAttribute() {},
      append(...c) { base.children.push(...c); }, prepend(...c) { base.children.unshift(...c); }, replaceChildren(...c) { base.children = c; },
      remove() {}, focus() {}, select() {}, click() {}, close() {}, scrollIntoView() {}, requestSubmit() {},
      getContext: () => new Proxy({}, { get: () => () => {}, set: () => true }),
      parentElement: { title: "" }, options: [], firstChild: { remove() {} },
    };
    return base;
  }
  // Shell elements are rebuilt when innerHTML is assigned, as in a browser.
  const outside = new Set(["shell", "login", "who", "login-error", "login-form", "setup-form", "otp-form"]);
  const get = (id) => { if (!els.has(id)) els.set(id, mk(id)); return els.get(id); };
  const shell = get("shell");
  let html = "x";
  Object.defineProperty(shell, "innerHTML", { get: () => html, set(v) { html = v; for (const k of [...els.keys()]) if (!outside.has(k)) els.delete(k); } });
  const document = {
    getElementById: get, createElement: mk, querySelectorAll: () => [], querySelector: () => null, activeElement: null,
    documentElement: mk("html"), body: mk("body"), title: "", addEventListener(t, f, o) { (docL[t] = docL[t] || []).push((e) => { if (!(o && o.signal && o.signal.aborted)) f(e); }); },
  };
  const store = { maya_token: "t1" };
  const storage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; }, removeItem: (k) => { delete store[k]; } };
  const json = (o, status = 200) => ({ ok: status < 400, status, json: async () => o, headers: { get: () => "application/json" }, statusText: "" });
  const me = { name: "a", kind: "personal", features: ["chat"], models: [], voice: true, pictures: false, flagged: null, ...meExtra };
  const ctx = {
    console: { log: console.log, assert() {}, error() {}, warn() {} }, document, sessionStorage: storage, localStorage: storage,
    location: { search: "", hostname: "127.0.0.1", port: "1", origin: "http://127.0.0.1:1" }, URLSearchParams, URL, TextDecoder, AbortController, Blob,
    setTimeout, clearTimeout, setInterval, clearInterval, requestAnimationFrame() {}, Float32Array, Uint8Array, ArrayBuffer, DataView, Promise,
    BroadcastChannel: class { postMessage() {} }, addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }),
    speechSynthesis: { cancel() {}, speak() {}, getVoices: () => [], speaking: false }, SpeechSynthesisUtterance: class {},
    navigator: { mediaDevices: { getUserMedia: async () => { await sleep(ctx.micDelay || 0); log.openMics++; let on = true; return { getTracks: () => [{ stop() { if (on) { on = false; log.openMics--; } } }] }; } } },
    AudioContext: class { constructor() { this.state = "running"; this.sampleRate = 48000; this.audioWorklet = { addModule: async () => {} }; } createMediaStreamSource() { return { connect() {}, disconnect() {} }; } createAnalyser() { return { getByteTimeDomainData() {} }; } close() {} },
    AudioWorkletNode: class { constructor() { this.port = { onmessage: null }; workletPort = this.port; } connect() {} disconnect() {} },
    fetch: async (url, o) => {
      log.fetches.push(url);
      if (url === "/api/me") return json(me);
      if (url === "/api/jobs") return json({ jobs: [] });
      if (url === "/api/chats") return json({ chats: [] });
      if (url === "/api/setup") return json({});
      if (url === "/api/hub/channels") return json({ channels: ["general"], latest: {} });
      if (url.startsWith("/api/hub/messages")) return json({ messages: [] });
      if (url === "/api/profile") return json({ learning: { pace: "fast", depth: "intuition", max_session_minutes: 60, avoid: [], formats: [] }, coding: null });
      if (url === "/api/login") return json({ token: "t2" });
      if (url === "/api/dispatch") return json({ jobs: [], chat: [JSON.parse(o.body).text], problems: [] });
      if (url === "/api/chat") { const c = { ...JSON.parse(o.body), signal: o.signal }; log.chats.push(c); return chatReply(c); }
      if (url === "/api/voice") return voiceReply();
      return json({});
    },
  };
  ctx.window = ctx; ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(src, ctx, { filename: "app.js" });
  return {
    ctx, log, get, setVoiceReply: (f) => { voiceReply = f; }, setChatReply: (f) => { chatReply = f; }, json,
    key: (e) => { for (const f of docL.keydown || []) f(Object.assign({ preventDefault() {}, stopPropagation() {}, key: "", ctrlKey: false, altKey: false }, e)); },
    talk: () => { const loud = () => workletPort && workletPort.onmessage && workletPort.onmessage({ data: new Float32Array(4096).fill(0.3) }); loud(); loud(); loud(); },
  };
}


const sse = (events, end) => {
  const q = events.map((e) => new TextEncoder().encode("data: " + JSON.stringify(e) + "\n\n"));
  return { ok: true, status: 200, headers: { get: () => "text/event-stream" }, body: { getReader: () => ({ read: async () => (q.length ? { value: q.shift(), done: false } : (await end, { done: true })) }) } };
};
// An answer that runs until it is stopped.
const endless = (c) => new Promise((_, no) => c.signal.addEventListener("abort", () => no(Object.assign(new Error("stopped"), { name: "AbortError" }))));
const all = (e) => [e, ...(e.children || []).flatMap(all)];
const open = async (meExtra) => { const w = world(meExtra); await sleep(50); return w; };
const mic = async (w) => { w.key({ key: "m", ctrlKey: true }); await sleep(50); };

const tests = {
  async "Esc closes the microphone"() {
    const w = await open();
    await mic(w);
    assert.equal(w.log.openMics, 1);
    w.key({ key: "Escape" });
    assert.equal(w.log.openMics, 0);
  },
  async "Esc and the shortcuts work after signing in again"() {
    const w = await open();
    w.get("logout").L.click[0](); await sleep(50);
    w.get("login-form").L.submit[0]({ preventDefault() {} }); await sleep(80);
    await mic(w);
    assert.equal(w.log.openMics, 1);
    w.key({ key: "Escape" });
    assert.equal(w.log.openMics, 0);
  },
  async "Esc while speech is being written down sends nothing"() {
    const w = await open();
    w.setVoiceReply(async () => { await sleep(80); return w.json({ text: "open whatsapp" }); });
    await mic(w); w.talk();
    w.key({ key: "m", ctrlKey: true }); await sleep(10);
    w.key({ key: "Escape" }); await sleep(150);
    assert.ok(!w.log.fetches.includes("/api/dispatch"));
    assert.equal(w.ctx.document.body.dataset.voice, "idle");
  },
  async "Esc while the microphone opens leaves it closed"() {
    const w = await open(); w.ctx.micDelay = 80;
    w.key({ key: "m", ctrlKey: true }); await sleep(20);
    w.key({ key: "Escape" }); await sleep(150);
    assert.equal(w.log.openMics, 0);
  },
  async "signing out while the microphone opens leaves it closed"() {
    const w = await open(); w.ctx.micDelay = 120;
    w.key({ key: "m", ctrlKey: true }); await sleep(20);
    w.get("logout").L.click[0](); await sleep(200);
    assert.equal(w.log.openMics, 0);
  },
  async "a lost connection during voice input says so"() {
    const w = await open();
    w.setVoiceReply(async () => { throw new TypeError("Failed to fetch"); });
    await mic(w); w.talk();
    await mic(w);
    assert.equal(w.ctx.document.body.dataset.voice, "idle");
    assert.match(w.get("voice-state").textContent, /reach Maya/);
  },
  async "an ended session during voice input asks for sign-in"() {
    const w = await open();
    w.setVoiceReply(async () => w.json({ error: "x" }, 401));
    await mic(w); w.talk();
    await mic(w);
    assert.equal(w.get("login").hidden, false);
  },
  async "Stop still works for a second message sent during the first"() {
    const w = await open();
    w.setVoiceReply(async () => w.json({ text: "hello" }));
    let endFirst;
    const first = new Promise((r) => { endFirst = r; });
    w.setChatReply((c) => (w.log.chats.length === 1 ? sse([{ delta: "a" }], Promise.race([first, endless(c)])) : endless(c)));
    for (let i = 0; i < 2; i++) { await mic(w); w.talk(); await mic(w); }
    assert.equal(w.log.chats.length, 2);
    endFirst(); await sleep(30);
    w.key({ key: "Escape" });
    assert.ok(w.log.chats[1].signal.aborted, "Esc did not stop the second answer");
    assert.ok(w.log.chats[0].signal.aborted, "the first answer keeps running with nothing to stop it");
  },
  async "Try again sends the pictures again"() {
    const w = await open();
    vm.runInContext("me.pictures = true", w.ctx);
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    w.get("chat-pic-file").L.change[0]({ target: { files: [{ type: "image/png" }] } }); await sleep(30);
    w.setChatReply(async () => { throw new TypeError("Failed to fetch"); });
    w.get("chat-input").value = "what is this?";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.equal(w.log.chats[0].images.length, 1);
    all(w.get("chat-log")).find((e) => e.textContent === "Try again").L.click[0](); await sleep(30);
    assert.equal(w.log.chats.length, 2);
    assert.deepEqual(w.log.chats[1].images, w.log.chats[0].images);
  },
  async "a missing graphics card is explained and can be tried again"() {
    const w = await open({ gpu_error: "Windows doesn't see the graphics card right now." });
    assert.equal(w.get("gpu-banner").hidden, false);
    assert.match(w.get("gpu-reason").textContent, /processor.*doesn't see the graphics card/);
    w.get("gpu-retry").L.click[0](); await sleep(30);
    assert.ok(w.log.fetches.includes("/api/engine/retry-gpu"));
    assert.equal(w.get("gpu-banner").hidden, true, "the banner stays after the card came back");
    const cpu = await open({ gpu_error: "Maya was started with --cpu, so it uses the processor only." });
    assert.equal(cpu.get("gpu-retry").hidden, true, "--cpu is a choice, there is nothing to retry");
  },
  async "a model can be chosen or added from Settings"() {
    const w = await open();
    const sent = [];
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models") return w.json({ can_change: true, models: [{ id: "olmoe", bytes: 4.2e9, fit: "Fits", in_use: true }, { id: "mine", bytes: 2e9, fit: "Slow", added: true }] });
      if (url.startsWith("/api/models/")) { sent.push([url, JSON.parse(o.body)]); return w.json({ error: "No model was found there." }, 400); }
      return plain(url, o);
    };
    w.get("models-path").value = "C:\\models\\x";
    w.get("models-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[0])), ["/api/models/add", { path: "C:\\models\\x" }]);
    assert.equal(w.get("models-status").textContent, "No model was found there.");
    const rows = w.get("models-list").children;
    assert.equal(rows.length, 2);
    rows[1].children[1].L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[1])), ["/api/models/use", { id: "mine" }]);
  },
  async "the size is shown before a download"() {
    const w = await open();
    const sent = [];
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url.startsWith("/api/models/download/")) sent.push([url, o.body && JSON.parse(o.body)]);
      if (url === "/api/models/download/check") return w.json({ bytes: 2.5e9, free_bytes: 9e10, checkable: true, token: "tk" });
      return plain(url, o);
    };
    w.get("dl-start").hidden = true;
    assert.match(ui("index.html"), /id="dl-start"[^>]*hidden/);
    w.get("dl-repo").value = "org/m";
    w.get("dl-file").value = "m.gguf";
    w.get("dl-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.equal(sent.length, 1, "checking must not start anything");
    assert.match(w.get("dl-status").textContent, /2\.5 GB/);
    assert.equal(w.get("dl-start").hidden, false);
    w.get("dl-start").L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[1])), ["/api/models/download/start", { token: "tk", unchecked_ok: false }]);
  },
  async "where AI runs is chosen in Settings and the key leaves the box at once"() {
    const w = await open({ run_mode: "offline", cloud: null });
    const sent = [];
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/keys") { sent.push(JSON.parse(o.body)); return w.json({ id: "1" }); }
      return plain(url, o);
    };
    assert.equal(w.get("chat-cloud-wrap").hidden, true, "offline offers no online switch");
    w.get("key-value").value = "test-key-000000000000";
    w.get("key-form").L.submit[0]({ preventDefault() {} });
    assert.equal(w.get("key-value").value, "");
    await sleep(30);
    assert.equal(sent[0].key, "test-key-000000000000");
  },
  async "a project fix is shown before and after, and changes the file only on Apply"() {
    const w = await open();
    const plain = w.ctx.fetch;
    const sent = [];
    const goal = (applied) => ({ id: "g4", text: "fix it", state: "done", note: "", notes: 3, answer: "new", tests_passed: 1, steps: [], places: [],
      change: { path: "cart.js", old: "old code", new: "new code", applied } });
    w.ctx.fetch = async (url, o) => {
      if (!url.startsWith("/api/goals")) return plain(url, o);
      if (o.method === "POST") sent.push([url, o.body && JSON.parse(o.body)]);
      if (url.endsWith("suggest-tests")) return w.json({ tests: "total(10) == 12" });
      if (o.method === "GET") return w.json({ goals: [] });
      return w.json(goal(url.endsWith("/apply")));
    };
    w.get("goal-tests").value = "";
    w.get("goal-root").value = " C:\\my-site ";
    w.get("goal-suggest").L.click[0]();
    await sleep(30);
    assert.equal(w.get("goal-tests").value, "total(10) == 12");
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.equal(sent[1][1].root, "C:\\my-site");
    assert.deepEqual([w.get("goal-old").textContent, w.get("goal-new").textContent, w.get("goal-answer").hidden], ["old code", "new code", true]);
    assert.ok(!sent.some(([u]) => u.endsWith("/apply")), "nothing is applied by itself");
    w.get("goal-apply").L.click[0]();
    await sleep(30);
    assert.deepEqual([w.get("goal-apply").hidden, w.get("goal-undo").hidden], [true, false]);
    w.get("goal-undo").L.click[0]();
    await sleep(30);
    assert.equal(sent.at(-1)[0], "/api/goals/g4/undo");
    assert.equal(w.get("goal-apply").hidden, false);
  },
  async "an answer nobody could check says so and offers no second start"() {
    const w = await open();
    const plain = w.ctx.fetch;
    const goal = { id: "g3", text: "do it", state: "not checked", note: "", notes: 0, answer: "Maybe.", steps: [], places: [] };
    w.ctx.fetch = async (url, o) => (url === "/api/goals" && o.method === "POST" ? w.json(goal) : plain(url, o));
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.match(w.get("goal-weak").textContent, /^Not checked\..*bigger model/);
    assert.deepEqual([w.get("goal-weak").hidden, w.get("goal-start").hidden], [false, true]);
  },
  async "a goal shows its plan first and starts only when asked"() {
    const w = await open();
    const sent = [];
    const plain = w.ctx.fetch;
    const goal = { id: "g1", text: "do it", state: "planned", note: "", notes: 0, answer: null,
      steps: [{ id: "write", agent: "Doc", status: "pending", place: "this computer", read: 0, left_computer: false }] };
    w.ctx.fetch = async (url, o) => {
      if (url.startsWith("/api/goals")) sent.push([url, o.method]);
      if (url === "/api/goals" && o.method === "POST") return w.json(goal);
      if (url === "/api/goals/g1") return w.json({ ...goal, state: "done", answer: "All good.", steps: [{ ...goal.steps[0], status: "verified", left_computer: true }] });
      return plain(url, o);
    };
    w.get("goal-text").value = "do it";
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.ok(!sent.some(([u]) => u.endsWith("/start")), "planning must not start anything");
    assert.equal(w.get("goal-start").hidden, false);
    assert.equal(w.get("goal-steps").children.length, 1);
    w.get("goal-start").L.click[0]();
    await sleep(30);
    assert.ok(sent.some(([u]) => u === "/api/goals/g1/start"));
    assert.equal(w.get("goal-answer").textContent, "All good.");
    assert.equal(w.get("goal-steps").children[0].children[1].textContent, "What was sent");
  },
  async "a model chosen for a step is sent with Start, and the most it could cost is shown"() {
    const w = await open();
    let body = null;
    const plain = w.ctx.fetch;
    const goal = { id: "g2", text: "do it", state: "planned", note: "", notes: 0, answer: null, estimate_cents: 2.5,
      places: [{ id: "here", name: "this computer" }, { id: "k1", name: "online: Mine" }],
      steps: [{ id: "write", agent: "Doc", status: "pending", place: "this computer", read: 0, left_computer: false }] };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") return w.json(goal);
      if (url === "/api/goals/g2/start") body = JSON.parse(o.body);
      if (url === "/api/goals/g2") return w.json(goal);
      return plain(url, o);
    };
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.match(w.get("goal-cost").textContent, /2\.5 cents/);
    const select = w.get("goal-steps").children[0].children[1];
    select.value = "k1";
    select.L.change[0]();
    w.get("goal-start").L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(body)), { placements: { write: "k1" } });
  },
  async "a learning plan asked for in chat shows real videos and links only to YouTube"() {
    const w = await open();
    const plan = { minutes: 33, budget: 60, note: "", items: [
      { topic: "Basics", minutes: 18, title: "Real video", channel: "Teacher", url: "https://www.youtube.com/watch?v=aaaaaaaaaaa" },
      { topic: "Bad", minutes: 15, url: "javascript:alert(1)" }] };
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], chat: [], problems: [], goals: [{ id: "g7", title: "rust" }] });
      if (url === "/api/goals/g7") return w.json({ id: "g7", kind: "learn", state: "done", answer: "x", plan, steps: [] });
      return plain(url, o);
    };
    w.get("chat-input").value = "teach me rust in 1 hour";
    w.get("chat-form").L.submit[0]({ preventDefault() {} });
    await sleep(50);
    const button = w.get("chat-log").children.flatMap(all).find((e) => e.textContent === "Open the plan");
    button.L.click[0]();
    const links = w.get("playlist").children.map((li) => li.children[2]);
    assert.deepEqual(links.map((a) => [a.textContent, a.href]), [["Watch", "https://www.youtube.com/watch?v=aaaaaaaaaaa"], ["Search YouTube", ""]]);
    assert.match(w.get("learn-status").textContent, /33 of 60 minutes/);
  },
  async "meeting notes are posted only when the user presses Post"() {
    const w = await open({ kind: "office", features: ["hub"] });
    const sent = [], plain = w.ctx.fetch;
    const g = { id: "g8", kind: "meeting", state: "not checked", answer: "Actions: none", steps: [], posted_to: null };
    w.ctx.fetch = async (url, o) => {
      if (url.startsWith("/api/goals")) sent.push(url);
      if (url === "/api/goals" || url === "/api/goals/g8") return w.json(g);
      if (url === "/api/goals/g8/post") return w.json({ ...g, posted_to: JSON.parse(o.body).channel });
      return plain(url, o);
    };
    w.get("digest-form").L.submit[0]({ preventDefault() {} });
    await sleep(50);
    assert.equal(w.get("digest-answer").textContent, "Actions: none");
    assert.match(w.get("digest-trust").textContent, /found in the transcript.*rest is not checked/);
    assert.ok(!sent.some((u) => u.endsWith("/post")));
    await w.get("digest-post").onclick();
    assert.equal(w.get("digest-status").textContent, "Posted to #general.");
    assert.equal(w.get("digest-post").hidden, true);
    w.get("logout").L.click[0]();
  },
  async "an agent runs by saying its words to Maya, so actions still ask first"() {
    const w = await open();
    const said = [], plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/agents") return w.json({ agents: [{ id: "a1", name: "News", text: "read me the news", at: 480, due: true }] });
      if (url === "/api/dispatch") {
        const text = JSON.parse(o.body).text;
        said.push(text);
        if (text === "run my news agent") return w.json({ jobs: [], goals: [], chat: [], problems: [], agent: { run: { name: "News", text: "read me the news" } } });
        return w.json({ jobs: [], goals: [], chat: [], problems: ["x"].map(() => ({ status: "stop" })) });
      }
      return plain(url, o);
    };
    w.get("chat-input").value = "run my news agent";
    w.get("chat-form").L.submit[0]({ preventDefault() {} });
    await sleep(80);
    assert.deepEqual(said, ["run my news agent", "read me the news"]);
    assert.equal(w.get("agents-due").children[0].children[0].textContent, "Run “News” now");
    w.get("logout").L.click[0]();
  },
  async "the page follows its own security policy, and Ask Maya is black"() {
    assert.ok(!/\sstyle="/.test(ui("index.html")), "inline styles are blocked by the page's policy");
    assert.match(ui("app.css"), /html\.quick body \{ background: #000000; \}/);
  },
};

(async () => {
  const lost = [];
  process.on("unhandledRejection", (e) => lost.push(e));
  const results = await Promise.all(Object.entries(tests).map(([name, f]) => f().then(() => [name], (e) => [name, e])));
  for (const [name, e] of results) console.log(e ? "FAIL " + name + "\n     " + e.message : "ok   " + name);
  for (const e of lost) console.log("FAIL unhandled: " + (e && e.message));
  process.exit(lost.length || results.some(([, e]) => e) ? 1 : 0);
})();

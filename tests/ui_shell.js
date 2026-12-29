// Loads the real page script (ui/parts/*.part, joined as the server serves them) against a small fake page and drives it: node tests/ui_shell.js (also run by tests/ui.rs).
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const ui = (f) => fs.readFileSync(path.join(__dirname, "../ui", f), "utf8");
const PARTS = ["state", "shell", "chat", "code", "drive", "models", "agents", "setup", "voice", "hud", "start"];
// The server joins the same parts, in the same order, into the one /app.js it serves.
assert.deepStrictEqual(fs.readdirSync(path.join(__dirname, "../ui/parts")).map((f) => f.replace(/\.part$/, "")).sort(), [...PARTS].sort(), "ui/parts holds exactly the listed parts");
const served = [...fs.readFileSync(path.join(__dirname, "../src/maya/app.rs"), "utf8").matchAll(/ui\/parts\/(\w+)\.part/g)].map((m) => m[1]);
assert.deepStrictEqual(served, PARTS, "src/maya/app.rs serves the parts in this order");
let src = PARTS.map((p) => ui("parts/" + p + ".part")).join("");
// The page may never run text as code.
assert(!/\beval\(|new Function/.test(src), "app.js contains eval or new Function");
new vm.Script(src, { filename: "app.js" });
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
// On a busy computer the time can be up before the page had its turn, so it always gets some turns.
const sleep = async (ms) => { await pause(ms); for (let i = 0; i < 10; i++) await pause(0); };

function world(meExtra = {}, search = "") {
  const els = new Map(), docL = {}, winL = {}, log = { fetches: [], chats: [], openMics: 0, mic: [] };
  let voiceReply = null, chatReply = null, workletPort = null;
  function mk(id) {
    const L = {};
    const base = {
      id, L, hidden: false, value: "", textContent: "", innerHTML: "x", checked: false, disabled: false, title: "", href: "",
      children: [], dataset: {}, style: {}, scrollHeight: 0, scrollTop: 0, clientHeight: 0, width: 40, height: 40,
      classList: {
        add(...cs) { const s = new Set((base.className || "").split(/\s+/).filter(Boolean)); cs.forEach((c) => s.add(c)); base.className = [...s].join(" "); },
        remove(...cs) { const s = new Set((base.className || "").split(/\s+/).filter(Boolean)); cs.forEach((c) => s.delete(c)); base.className = [...s].join(" "); },
        toggle(c, force) { const has = base.classList.contains(c); const on = force === undefined ? !has : !!force; if (on) base.classList.add(c); else base.classList.remove(c); return on; },
        contains(c) { return (base.className || "").split(/\s+/).includes(c); },
      },
      addEventListener(t, f) { (L[t] = L[t] || []).push(f); }, removeEventListener() {},
      querySelectorAll: () => [], querySelector: () => null, contains: () => false,
      setAttribute(k, v) { base["@" + k] = v; }, getAttribute(k) { return base["@" + k] || null; }, removeAttribute() {},
      append(...c) { base.children.push(...c); }, prepend(...c) { base.children.unshift(...c); }, replaceChildren(...c) { base.children = c; },
      remove() {}, focus() {}, select() {}, click() {}, close() {}, scrollIntoView() {}, getBoundingClientRect: () => ({ top: 0 }), requestSubmit() {}, showModal() {},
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
    createTextNode: (t) => ({ textContent: t }), createElementNS: (_, t) => mk(t), documentElement: mk("html"), body: mk("body"), title: "", addEventListener(t, f, o) { (docL[t] = docL[t] || []).push((e) => { if (!(o && o.signal && o.signal.aborted)) f(e); }); },
  };
  const store = { maya_token: "t1" };
  const storage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; }, removeItem: (k) => { delete store[k]; } };
  const json = (o, status = 200) => ({ ok: status < 400, status, json: async () => o, headers: { get: () => "application/json" }, statusText: "" });
  const me = { name: "a", kind: "personal", features: ["chat"], models: [], voice: true, pictures: false, flagged: null, ...meExtra };
  const ctx = {
    console: { log: console.log, assert() {}, error() {}, warn() {} }, document, sessionStorage: storage, localStorage: storage,
    location: { search, hostname: "127.0.0.1", port: "1", origin: "http://127.0.0.1:1" }, URLSearchParams, URL, TextDecoder, AbortController, Blob,
    setTimeout, clearTimeout, setInterval, clearInterval, requestAnimationFrame() {}, Float32Array, Uint8Array, ArrayBuffer, DataView, Promise,
    BroadcastChannel: class { postMessage() {} }, addEventListener(t, f, o) { (winL[t] = winL[t] || []).push((e) => { if (!(o && o.signal && o.signal.aborted)) f(e); }); }, matchMedia: () => ({ matches: false, addEventListener() {} }),
    speechSynthesis: { cancel() {}, speak() {}, getVoices: () => [], speaking: false }, SpeechSynthesisUtterance: class {},
    navigator: { mediaDevices: { getUserMedia: async () => { await pause(ctx.micDelay || 0); log.openMics++; let on = true; return { getTracks: () => [{ stop() { if (on) { on = false; log.openMics--; } } }] }; } } },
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
      if (url === "/api/voice") { log.voiceSignal = o.signal; return voiceReply(o); }
      if (url.startsWith("/api/mic/live")) return { ok: true, status: 200, headers: { get: () => "text/event-stream" }, body: { getReader: () => ({ read: () => new Promise((r) => { ctx.live = (e) => r({ value: new TextEncoder().encode("data: " + JSON.stringify(e) + "\n\n"), done: false }); }) }) } };
      if (url === "/api/offline") { const on = JSON.parse(o.body).on; log.offline = (log.offline || []).concat(on); if (me.offline_refuse && !on) return json({ error: "Only the person who switched Offline Lock on, or an administrator, can switch it off" }, 403); me.offline = { on, by_me: on, may_unlock: true }; return json(me.offline); }
      if (url === "/api/mic") { const b = JSON.parse(o.body); log.mic.push(b); if (typeof b.on === "boolean") me.mic = b.on; return json({}); }
      return json({});
    },
  };
  ctx.window = ctx; ctx.globalThis = ctx;
  vm.createContext(ctx);
  // A way in for tests: the page itself keeps everything private.
  const open = src.replace("const confirmModal =", "let confirmModal =").replace("  shellEnter = enter;", "  shellEnter = enter; globalThis.inside = (code) => eval(code);");
  vm.runInContext(open, ctx, { filename: "app.js" });
  return {
    ctx, log, get, setVoiceReply: (f) => { voiceReply = f; }, setChatReply: (f) => { chatReply = f; }, json,
    run: (code) => ctx.inside(code),
    win: (type, e) => { for (const f of winL[type] || []) f(e); },
    doc: (type, e) => { for (const f of docL[type] || []) f(e); },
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

// What this window tells the floating sign.
const hudOf = (w) => {
  const sent = [], plain = w.ctx.fetch;
  w.ctx.fetch = async (url, o) => { if (url !== "/api/hud") return plain(url, o); sent.push(JSON.parse(o.body)); return w.json({ stop: 0, decide: [] }); };
  return sent;
};

const tests = {
  async "signing out leaves nothing of the last person"() {
    const w = await open();
    w.setChatReply(() => sse([{ delta: "reply for ravi" }, { done: true, text: "reply for ravi" }]));
    w.get("chat-input").value = "my private question";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    assert.ok(all(w.get("chat-log")).some((e) => /private question/.test(e.textContent)), "the question was shown");
    w.get("logout").L.click[0](); await sleep(60);
    assert.equal(w.ctx.inside("token"), null);
    assert.equal(w.ctx.inside("me"), null);
    assert.equal(w.ctx.sessionStorage.getItem("maya_token"), null);
    assert.equal(w.ctx.inside("pendingUnsent"), null);
    // The next person gets a fresh page: nothing of the first one's chat is in it, and the old shell's keys are gone.
    w.get("login-form").L.submit[0]({ preventDefault() {} }); await sleep(80);
    assert.ok(!all(w.get("chat-log")).some((e) => /private question|reply for ravi/.test(e.textContent)), "the first person's chat is gone");
    assert.equal(w.get("chat-input").value, "");
    await mic(w);
    assert.equal(w.log.openMics, 1, "one listener, not two");
  },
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
  async "the plus button is there even when the model reads only text, and a picture alone is sent with a question"() {
    const w = await open({ pictures: false });
    assert.equal(w.get("chat-pic").hidden, false);
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    let stopped = false;
    w.get("chat-input").L.paste[0]({ clipboardData: { files: [{ type: "image/png", name: "shot.png", size: 340000 }] }, preventDefault() { stopped = true; } });
    await sleep(30);
    assert.ok(stopped, "paste was taken");
    assert.equal(w.get("chat-pics").hidden, false);
    assert.match(all(w.get("chat-pics")).map((e) => e.title || "").join(" "), /shot\.png · 332 KB/);
    w.setChatReply(() => sse([{ delta: "a cat" }, { done: true, text: "a cat" }]));
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    assert.equal(w.log.chats[0].message, "What is in this picture?");
    assert.equal(w.log.chats[0].images.length, 1);
  },
  async "a file Maya can't use says which one and why, and a third picture is left out"() {
    const w = await open({ pictures: false });
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    const png = (n) => ({ type: "image/png", name: n, size: 10 });
    w.get("chat-pic-file").L.change[0]({ target: { files: [png("a.png"), png("b.png"), png("c.png"), { type: "application/zip", name: "x.zip", size: 5 }, { type: "video/mp4", name: "huge.mp4", size: 30 * 1048576 }] } });
    await sleep(60);
    const note = w.get("chat-pic-note");
    assert.equal(note.hidden, false);
    assert.match(note.textContent, /c\.png was left out/);
    assert.match(note.textContent, /x\.zip is not a PNG/);
    assert.match(note.textContent, /huge\.mp4 is bigger than 25 MB/);
    assert.equal(all(w.get("chat-pics")).filter((e) => e.className === "pic-thumb").length, 2);
  },
  async "when no model can look, the words and the picture go back into the box"() {
    const w = await open({ pictures: false });
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    w.get("chat-pic-file").L.change[0]({ target: { files: [{ type: "image/png", name: "a.png", size: 10 }] } }); await sleep(30);
    w.setChatReply(() => sse([{ error: "No model on this computer can see pictures." }]));
    w.get("chat-input").value = "what is this?";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    assert.equal(w.get("chat-input").value, "what is this?");
    assert.equal(w.get("chat-pics").hidden, false);
    assert.equal(w.ctx.inside("chatPics.length"), 1);
  },
  async "an online answer can't take pictures, and one press asks the model on this computer instead"() {
    const w = await open({ run_mode: "hybrid", cloud: "Mine" });
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    w.get("chat-pic-file").L.change[0]({ target: { files: [{ type: "image/png", name: "a.png", size: 10 }] } }); await sleep(30);
    w.get("chat-cloud").checked = true;
    w.setChatReply((c) => (c.cloud ? sse([{ error: "Pictures, videos and sound clips stay on this laptop. Switch to the model on this computer to ask about them." }]) : sse([{ delta: "a cat" }, { done: true, text: "a cat" }])));
    w.get("chat-input").value = "what is this?";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    const press = all(w.get("chat-log")).find((e) => e.textContent === "Use the model on this computer");
    assert.ok(press, "the button is offered");
    press.L.click[0](); await sleep(40);
    assert.equal(w.log.chats.length, 2);
    assert.equal(w.log.chats[1].cloud, false);
    assert.equal(w.log.chats[1].images.length, 1);
  },
  async "media goes online only after the one-use button, which the lock removes"() {
    const w = await open({ run_mode: "hybrid", cloud: "Mine", pictures: false });
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 1); } };
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    w.get("chat-pic-file").L.change[0]({ target: { files: [{ type: "image/png", name: "a.png", size: 10 }] } }); await sleep(30);
    const offer = { to: "Mine", key: "mk", what: "1 picture" };
    w.setChatReply((c) => (c.media_online ? sse([{ delta: "online answer" }, { done: true, text: "online answer" }])
      : sse([{ error: "No model on this computer can see pictures.", media_online: offer }])));
    w.get("chat-input").value = "what is this?";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    const find = (name) => all(w.get("chat-log")).find((e) => e.textContent === name && e.L && e.L.click);
    assert.equal(w.log.chats[0].media_online, undefined, "nothing is sent online by asking");
    assert.ok(find("Send this media online once"));
    assert.match(all(w.get("chat-log")).map((e) => e.textContent).join(" "), /1 picture go to Mine\. Maya can't hide names or passwords/);
    find("Send this media online once").L.click[0](); await sleep(40);
    assert.equal(w.log.chats[1].media_online, "mk");
    assert.equal(w.log.chats[1].images.length, 1, "the same picture, once");
    assert.equal(w.ctx.inside("mediaButtons.length"), 0, "one press, one button");
    // A button already on the page goes when the lock goes on.
    w.setChatReply(() => sse([{ error: "No model on this computer can see pictures.", media_online: offer }]));
    w.ctx.inside("chatPics = [\"data:image/jpeg;base64,AA\"]");
    w.get("chat-input").value = "again?";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    assert.equal(w.ctx.inside("mediaButtons.length"), 1);
    w.ctx.inside("setOffline(true)");
    assert.equal(w.ctx.inside("mediaButtons.length"), 0, "the lock removes it");
  },
  async "the page colours are the four chosen ones as variables, and every text colour reads at 4.5 to 1"() {
    const css = require("fs").readFileSync(require("path").join(__dirname, "..", "ui", "app.css"), "utf8");
    const root = css.slice(css.indexOf(":root"), css.indexOf("}", css.indexOf(":root")));
    const v = (name) => (root.match(new RegExp("--" + name + ":\\s*(#[0-9A-Fa-f]{6})")) || [])[1];
    assert.deepEqual([v("canvas"), v("panel"), v("ink"), v("accent")].map((s) => s.toUpperCase()), ["#000000", "#0D1117", "#E6EDF3", "#58A6FF"]);
    const lum = (hex) => { const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
    const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };
    for (const [fg, bg] of [["ink", "canvas"], ["ink", "panel"], ["ink", "hover"], ["muted", "canvas"], ["muted", "panel"], ["accent", "canvas"], ["accent", "panel"], ["on-accent", "accent"], ["ok", "canvas"], ["warn", "canvas"], ["bad", "canvas"]]) {
      assert.ok(ratio(v(fg), v(bg)) >= 4.5, fg + " on " + bg + " is " + ratio(v(fg), v(bg)).toFixed(2));
    }
    assert.ok(ratio(v("edge"), v("canvas")) >= 3, "the edge of an input reads at 3 to 1: " + ratio(v("edge"), v("canvas")).toFixed(2));
  },
  async "a fix can be taken part by part: applying part 2 of 3 changes only that part"() {
    const w = await open({ features: ["chat", "code"] });
    const old = "a\nb\nc\nd\ne\nf\ng\n", fixed = "a\nB\nc\nD\ne\nF\ng\n";
    const info = w.ctx.inside(`ide.fix = { tab: null, original: ${JSON.stringify(old)} }; JSON.stringify(renderDiff(${JSON.stringify(old)}, ${JSON.stringify(fixed)}))`);
    assert.equal(JSON.parse(info).parts, 3);
    const text = (chosen) => w.ctx.inside(`composeParts(ide.fix.rows, ${JSON.stringify(chosen)})`);
    assert.equal(text([true, true, true]), fixed, "all parts is the whole fix");
    assert.equal(text([false, false, false]), old, "no part is the person's own code");
    assert.equal(text([false, true, false]), "a\nb\nc\nD\ne\nf\ng\n", "only the second part changed");
    const bars = all(w.get("code-diff")).filter((e) => e.className === "hunk-bar");
    assert.equal(bars.length, 3);
  },
  async "a message with a password waits for Send Redacted or Cancel"() {
    const w = await open();
    const redact = { redact: { preview: "my password=SECRET_1", key: "k1", to: "Mine", kinds: ["password"] } };
    w.setChatReply((c) => (c.send_redacted ? sse([{ delta: "ok" }, { done: true, text: "ok" }]) : sse([redact])));
    const send = async () => { w.get("chat-input").value = "my password=hunter2"; w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40); };
    const button = (name) => all(w.get("chat-log")).find((e) => e.textContent === name && e.L && e.L.click);
    await send();
    const previews = all(w.get("chat-log")).filter((e) => e.className === "redact-preview");
    assert.equal(previews.length, 1);
    assert.equal(previews[0].textContent, "my password=SECRET_1");
    assert.ok(!all(w.get("chat-log")).some((e) => /hunter2/.test(e.textContent || "") && e.className !== "msg user"), "the card never shows the password");
    assert.equal(w.log.chats.length, 1);
    // Cancel: the words come back, nothing else was sent.
    button("Cancel").L.click[0](); await sleep(20);
    assert.equal(w.get("chat-input").value, "my password=hunter2");
    assert.equal(w.log.chats.length, 1);
    // Send Redacted: the same text goes again with the preview's key, once, and no second bubble.
    await send();
    button("Send Redacted").L.click[0](); await sleep(40);
    assert.equal(w.log.chats.length, 3);
    assert.equal(w.log.chats[2].send_redacted, "k1");
    assert.equal(w.log.chats[2].message, "my password=hunter2");
  },
  async "Escape on the card is Cancel"() {
    const w = await open();
    w.setChatReply(() => sse([{ redact: { preview: "token=SECRET_1", key: "k", to: "Mine", kinds: ["token"] } }]));
    w.get("chat-input").value = "token=abc123";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    const card = all(w.get("chat-log")).find((e) => e.className === "redact-card");
    assert.ok(card);
    card.L.keydown[0]({ key: "Escape", stopPropagation() {} }); await sleep(20);
    assert.equal(w.get("chat-input").value, "token=abc123");
  },
  async "the Offline Lock switch shows the state, follows the live feed, and says why it was refused"() {
    const w = await open({ offline: { on: false, by_me: false, may_unlock: true } });
    const sw = w.get("offline-switch");
    assert.equal(sw.textContent, "Offline Lock: off");
    sw.L.click[0](); await sleep(20);
    assert.equal(sw.textContent, "Offline Lock: on");
    assert.deepEqual(w.log.offline, [true]);
    // The other window switches it off: this one follows within the feed.
    w.ctx.live({ offline: false, on: true, state: "idle", window: "x", halts: 0 }); await sleep(20);
    assert.equal(sw.textContent, "Offline Lock: off");
    w.ctx.live({ offline: true, on: true, state: "idle", window: "x", halts: 0 }); await sleep(20);
    assert.equal(sw.textContent, "Offline Lock: on");
    vm.runInContext("me.offline_refuse = true", w.ctx);
    sw.L.click[0](); await sleep(20);
    assert.match(w.get("offline-note").textContent, /administrator, can switch it off/);
    assert.equal(sw.textContent, "Offline Lock: on", "it stays on");
  },
  async "taking a file out while it is being prepared drops it"() {
    const w = await open();
    w.ctx.URL = { createObjectURL: () => "blob:", revokeObjectURL() {} };
    w.ctx.Image = class { constructor() { this.naturalWidth = this.naturalHeight = 10; } set src(_) { setTimeout(() => this.onload(), 300); } };
    const make = w.ctx.document.createElement;
    w.ctx.document.createElement = (t) => Object.assign(make(t), { toDataURL: () => "data:image/jpeg;base64,AA" });
    w.get("chat-pic-file").L.change[0]({ target: { files: [{ type: "image/png", name: "slow.png", size: 10 }] } }); await sleep(5);
    const chip = all(w.get("chat-pics")).find((e) => /Preparing slow\.png/.test(e.textContent || ""));
    assert.ok(chip, "a chip says it is being prepared");
    all(chip).find((e) => e.className === "pic-x").L.click[0](); await sleep(400);
    assert.equal(w.ctx.inside("chatPics.length"), 0);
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
  async "the Models page lists, frees, uses and deletes models"() {
    const w = await open({ features: ["chat", "models"] });
    const sent = [];
    const plain = w.ctx.fetch;
    let list = {
      can_change: true, can_download: true, idle_minutes: 5, address: "http://127.0.0.1:1/v1",
      models: [
        { id: "olmoe", bytes: 4.2e9, fit: "Fits", in_use: true, loaded: true, runs_from: "card", speed: 81.24 },
        { id: "mine", bytes: 2e9, fit: "Slow", added: true, runs_from: "memory", speed: null },
        { id: "deep", bytes: 72e9, fit: "Slow", downloaded: true, runs_from: "disk", speed: 1.2 },
      ],
    };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models") return w.json(list);
      if (url === "/api/models/add") { sent.push([url, JSON.parse(o.body)]); return w.json({ error: "No model was found there." }, 400); }
      if (url.startsWith("/api/models/") && o.method === "POST") { sent.push([url, JSON.parse(o.body)]); return w.json({ ok: true }); }
      return plain(url, o);
    };
    const last = () => JSON.parse(JSON.stringify(sent[sent.length - 1]));
    const button = (li, text) => all(li).find((e) => e.tag === "button" && e.textContent === text) || all(li).find((e) => e.textContent === text && e.L && e.L.click);
    w.get("nav").children[1].L.click[0]();
    await sleep(30);
    const [now, others] = [w.get("models-current").children, w.get("models-list").children];
    assert.deepEqual([now.length, others.length], [1, 2]);
    assert.equal(now[0].children[0].textContent, "olmoe · 4.2 GB · Runs on the graphics card · Last answer here: 81.2 tokens a second");
    assert.equal(others[0].children[0].textContent, "mine · 2.0 GB · Uses the card and memory", "no number for a model that never ran");
    assert.match(others[1].children[0].textContent, /expect minutes, not seconds · Last answer here: 1\.2 tokens/);
    assert.ok(!button(others[0], "Delete") && !button(now[0], "Delete"), "only what Maya downloaded, and not the one in use");
    assert.equal(w.get("api-address").textContent, "http://127.0.0.1:1/v1");
    button(now[0], "Free the memory").L.click[0](); await sleep(30);
    assert.deepEqual(last(), ["/api/models/unload", {}]);
    button(others[0], "Use").L.click[0](); await sleep(30);
    assert.deepEqual(last(), ["/api/models/use", { id: "mine" }]);
    const before = sent.length;
    button(others[1], "Delete").L.click[0](); await sleep(10);
    assert.equal(sent.length, before, "nothing is deleted before the name is typed");
    w.get("modal-input").value = "deep";
    w.get("modal-form").L.submit.at(-1)({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(last(), ["/api/models/delete", { id: "deep", name_again: "deep" }]);
    w.get("idle-minutes").value = "10";
    w.get("idle-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(last(), ["/api/models/idle", { minutes: 10 }]);
    w.get("models-path").value = "C:\\models\\x";
    w.get("models-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(last(), ["/api/models/add", { path: "C:\\models\\x" }]);
    assert.equal(w.get("models-status").textContent, "No model was found there.");

    // Office staff who are not administrators see the list, and nothing to press.
    list = { ...list, can_change: false };
    w.get("nav").children[1].L.click[0](); await sleep(30);
    assert.equal(w.get("models-list").children.length, 2);
    for (const id of ["models-current", "models-list"]) for (const li of w.get(id).children) assert.ok(!all(li).some((e) => e.L && e.L.click));
    for (const id of ["models-form", "convert-form", "idle-form", "dl-card"]) assert.equal(w.get(id).hidden, true, id);
  },
  async "the Models page shows what this computer can run, and how each model fits"() {
    const w = await open({ features: ["chat", "models"] });
    const plain = w.ctx.fetch, room = (total, free, usable, headroom) => ({ total, free, usable, headroom });
    const G = 2 ** 30;
    let asked = 0, cap = {
      gpu: "RTX 5060", vram: room(8 * G, 7 * G, 6.5 * G, 5.5 * G), ram: room(16 * G, 4 * G, 10.5 * G, 0), cores: 20, disk_free: 118.8e9, warnings: ["Only 4.0 GB of memory is free."],
      fast_gpu_only: { max_bytes: 5.9e9, recommended: "9B Q4_K_M text @ 16K", max_context: 16384, speed: "About 40 tokens a second" },
      hybrid_gpu_ram: { max_bytes: 17.1e9, recommended: "24B Q4_K_M text @ 8K", max_context: 8192, speed: "slower" },
      ssd_stream_offline: { max_bytes: 0, recommended: "Not enough free disk space", max_context: 0, speed: "Under 1 token a second" },
    };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models/capacity") { asked++; return cap ? w.json(cap) : w.json({ error: "x" }, 500); }
      if (url === "/api/models") return w.json({ models: [
        { id: "a", bytes: 4e9, in_use: true, loaded: true, fits: "fits_gpu", runs_from: "card", note: "Only 24 of 33 layers are on the card." },
        { id: "b", bytes: 6e9, fits: "spills_ram", runs_from: "card" }, { id: "c", bytes: 72e9, fits: "ssd_slow", runs_from: "disk" }, { id: "d", bytes: 400e9, fits: "too_large", runs_from: "disk" }] });
      return plain(url, o);
    };
    w.get("nav").children[1].L.click[0](); await sleep(40);
    const words = (id) => all(w.get(id)).map((e) => e.textContent).join(" | ");
    assert.equal(asked, 1);
    assert.match(words("capacity-now"), /RTX 5060/);
    assert.match(words("capacity-now"), /5\.5 GB of 6\.5 GB/, "free for models now, of what they may use");
    assert.match(words("capacity-tiers"), /up to 5\.9 GB/i);
    assert.match(words("capacity-tiers"), /9B Q4_K_M text @ 16K/);
    assert.match(words("capacity-tiers"), /Under 1 token a second/);
    assert.doesNotMatch(words("capacity-tiers"), /up to 0\.0 GB/i);
    assert.match(words("capacity-warnings"), /Only 4\.0 GB/);
    assert.match(words("models-current"), /Only 24 of 33 layers/);
    assert.match(words("models-current"), /Fits the graphics card/);
    for (const badge of ["Needs memory too", "Slow: reads from disk", "Too large"]) assert.ok(words("models-list").includes(badge), badge);
    assert.doesNotMatch(words("models-list"), /Runs on the graphics card/, "one row never says two different things");
    w.get("capacity-refresh").L.click[0](); await sleep(30);
    assert.equal(asked, 2);
    // It failed: the old numbers are not shown as if they were new.
    cap = null;
    w.get("capacity-refresh").L.click[0](); await sleep(30);
    assert.match(w.get("capacity-status").textContent, /Could not/);
    assert.equal(w.get("capacity-tiers").children.length, 0);
    assert.equal(w.get("capacity-refresh").disabled, false);
  },
  async "a computer task the user took over offers Resume, Steer and Stop"() {
    const w = await open();
    const plain = w.ctx.fetch, asked = [];
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") { asked.push(JSON.parse(o.body).text); return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p" + asked.length, summary: "Use your mouse", expires_in: 60 } }); }
      if (url === "/api/desktop/decide") return w.json({ status: "allowed", control: true, message: "Working" });
      if (url === "/api/control") return sse([{ done: true, status: "paused", text: "Maya paused.", can_continue: true }]);
      if (url === "/api/control/forget") { asked.push("forget"); return w.json({ ok: true }); }
      return plain(url, o);
    };
    const button = (name) => all(w.get("chat-log")).filter((e) => e.textContent === name && e.L && e.L.click).at(-1);
    const run = async () => {
      w.get("chat-input").value = "use my computer to tidy up";
      w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
      button("Allow once").L.click[0]({ isTrusted: true }); await sleep(80);
    };
    await run();
    button("Steer").L.click[0]();
    assert.equal(w.get("chat-input").value, "Continue, but ", "the person finishes the sentence");
    button("Stop task").L.click[0](); await sleep(30);
    assert.equal(asked.at(-1), "forget");
    await run();
    button("Resume").L.click[0](); await sleep(60);
    assert.equal(asked.at(-1), "continue");
  },
  async "holding F8 never leaves the microphone open"() {
    // The window loses the keyboard while F8 is down, so its release is never heard here.
    const w = await open();
    w.doc("keydown", { key: "F8", repeat: false }); await sleep(60);
    assert.equal(w.log.openMics, 1);
    w.win("blur", {}); await sleep(60);
    assert.equal(w.log.openMics, 0, "leaving the window lets go of the key");
    assert.equal(w.run("f8Held"), false);
    // Without a speech model there is nothing to talk to.
    const deaf = await open({ voice: false });
    deaf.doc("keydown", { key: "F8", repeat: false }); await sleep(60);
    assert.equal(deaf.log.openMics, 0);
    deaf.doc("keyup", { key: "F8" });
    // Muted in the middle of holding: closed at once, and the release sends nothing.
    const mid = await open();
    mid.doc("keydown", { key: "F8", repeat: false }); await sleep(60);
    mid.get("mic-switch").L.click[0](); await sleep(20);
    assert.equal(mid.log.openMics, 0);
    mid.doc("keyup", { key: "F8" }); await sleep(40);
    assert.equal(mid.log.chats.length, 0);
  },
  async "a hardware check that ends after signing out changes nothing"() {
    const w = await open();
    const plain = w.ctx.fetch;
    let answer;
    w.ctx.fetch = (url, o) => url === "/api/doctor" ? new Promise((r) => { answer = () => r(w.json({ mode: "local", advice: [] })); }) : plain(url, o);
    const check = w.run("loadDoctor()");
    await sleep(10);
    w.run("me = null");
    answer();
    await check;
  },
  async "the SkyDive control card shows live progress, inline Stop, screenshot toggle, and safe Pause recovery"() {
    const w = await open();
    const plain = w.ctx.fetch;
    let forgetFail = true, stopCtrl = null, sentHud = [];
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p1", summary: "Use your mouse", expires_in: 60 } });
      if (url === "/api/desktop/decide") return w.json({ status: "allowed", control: true, message: "Working" });
      if (url === "/api/hud") { sentHud.push(JSON.parse(o.body)); return w.json({ stop: 0, decide: [] }); }
      if (url === "/api/control/forget") return forgetFail ? w.json({ error: "busy" }, 500) : w.json({ ok: true });
      if (url === "/api/control") {
        stopCtrl = o.signal;
        return sse([
          { step: 1, thought: "Focus browser", did: "Switched to Edge" },
          { check: 1, ok: true, seen: "Edge is in front", shot: "data:image/jpeg;base64,AA==" },
          { done: true, status: "paused", text: "You took over.", can_continue: true },
        ]);
      }
      return plain(url, o);
    };
    const btn = (name) => all(w.get("chat-log")).filter((e) => e.textContent === name && e.L && e.L.click).at(-1);
    w.get("chat-input").value = "use my computer to check Edge";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    btn("Allow once").L.click[0]({ isTrusted: true }); await sleep(80);
    const bot = w.get("chat-log").children.at(-1);
    assert.ok(/control-card/.test(bot.className || ""), "desktop task renders a control-card");
    assert.equal(bot.dataset.state, "paused");
    const counter = all(bot).find((e) => /control-counter/.test(e.className || ""));
    assert.ok(counter && /Step 1 of 40/.test(counter.textContent), "shows step counter");
    const shotBtn = all(bot).find((e) => /step-shot-btn/.test(e.className || ""));
    assert.ok(shotBtn && shotBtn.getAttribute("aria-expanded") === "false", "screenshot starts collapsed");
    shotBtn.L.click[0]();
    assert.equal(shotBtn.getAttribute("aria-expanded"), "true", "screenshot toggles open");
    assert.ok(/primary/.test(btn("Resume").className || ""), "Resume is the single primary action");
    assert.ok(w.ctx.inside("pausedHud") === true, "pausedHud holds the floating pill on paused");
    await w.run("hudSync()");
    assert.equal(sentHud.at(-1).phase, "paused", "hudSync keeps paused phase until resumed or stopped");
    // Stop task failure keeps the buttons and shows an inline error.
    btn("Stop task").L.click[0](); await sleep(40);
    assert.ok(btn("Resume") && btn("Stop task"), "failed stop keeps actions available");
    assert.match(all(bot).map((e) => e.textContent).join(" "), /Could not stop/);
    // Stop task success settles the card and clears pausedHud.
    forgetFail = false;
    btn("Stop task").L.click[0](); await sleep(40);
    assert.equal(bot.dataset.state, "stopped");
    assert.equal(w.ctx.inside("pausedHud"), false);
  },
  async "Models Refresh syncs capacity and model badges and ignores late results after sign-out"() {
    const w = await open({ features: ["chat", "models"] });
    const plain = w.ctx.fetch;
    let modelCalls = 0, capResolve = null;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models") { modelCalls++; return w.json({ models: [] }); }
      if (url === "/api/models/capacity") return new Promise((r) => { capResolve = () => r(w.json({ gpu: "RTX", vram: { total: 8e9, free: 6e9, usable: 6.5e9, headroom: 5e9 }, ram: { total: 16e9, free: 8e9, usable: 10.5e9, headroom: 6e9 }, cores: 16, disk_free: 100e9, warnings: ["Low free memory"], fast_gpu_only: { max_bytes: 5e9, recommended: "7B", max_context: 16384, speed: "fast" }, hybrid_gpu_ram: { max_bytes: 12e9, recommended: "14B", max_context: 8192, speed: "mixed" }, ssd_stream_offline: { max_bytes: 50e9, recommended: "MoE", max_context: 4096, speed: "slow" } })); });
      return plain(url, o);
    };
    const p = w.run("loadCapacity()");
    assert.match(w.get("capacity-status").textContent, /Checking/);
    capResolve();
    await p;
    assert.ok(all(w.get("capacity-now")).some((e) => /capacity-meter/.test(e.className || "")), "shows live headroom bars");
    assert.ok(all(w.get("capacity-warnings")).some((e) => /^!\s+Low free memory/.test(e.textContent)), "warning has non-color prefix");
    const mBefore = modelCalls;
    const p2 = w.run("loadCapacity()");
    w.run("me = null");
    capResolve();
    await p2;
    assert.equal(modelCalls, mBefore, "no extra work after sign-out");
    w.run('me = { name: "a", kind: "personal", features: ["chat", "models"] };');
    const click = w.get("capacity-refresh").L.click[0]();
    await sleep(10);
    capResolve();
    await click;
    await sleep(20);
    assert.equal(modelCalls, mBefore + 1, "Refresh also updates model Fit badges");
  },
  async "the size is shown before a download"() {
    const w = await open();
    const sent = [];
    const plain = w.ctx.fetch;
    let state = {};
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models/download") return w.json(state);
      if (url.startsWith("/api/models/download/")) sent.push([url, o.body && JSON.parse(o.body)]);
      if (url === "/api/models/download/check") {
        if (!JSON.parse(o.body).variant) return w.json({ variants: [{ name: "m-Q4", bytes: 2.5e9, runs_from: "card" }, { name: "m-F16", bytes: 72e9, runs_from: "disk" }] });
        return w.json({ bytes: 2.5e9, needed: 1e9, free_bytes: 9e10, checkable: true, runs_from: "card", token: "tk" });
      }
      return plain(url, o);
    };
    w.get("dl-start").hidden = true;
    assert.match(ui("index.html"), /id="dl-start"[^>]*hidden/);
    w.get("dl-repo").value = "org/m";
    w.get("dl-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    const rows = w.get("dl-variants").children;
    assert.deepEqual([...rows].map((r) => r.children[0].textContent), ["m-Q4 · 2.5 GB · Runs on the graphics card", "m-F16 · 72.0 GB · Reads from the disk while it answers: expect minutes, not seconds"]);
    assert.equal(w.get("dl-start").hidden, true);
    rows[0].children[1].L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), [["/api/models/download/check", { repo: "org/m" }], ["/api/models/download/check", { repo: "org/m", variant: "m-Q4" }]], "checking must not start anything");
    assert.match(w.get("dl-status").textContent, /2\.5 GB.*1\.0 GB of it is still to come/);
    assert.equal(w.get("dl-start").hidden, false);
    state = { running: true, total: 2e9, done: 5e8, message: "Downloading m-Q4" };
    w.get("dl-start").L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[2])), ["/api/models/download/start", { token: "tk", unchecked_ok: false }]);
    assert.match(w.get("dl-status").textContent, /25% of 2\.0 GB/);
    assert.equal(w.get("dl-stop").hidden, false);
    state = {};
    w.get("dl-stop").L.click[0]();
    await sleep(10);
    assert.equal(sent[3][0], "/api/models/download/stop");
  },
  async "a goal can be left with a bigger model, and says when it is ready"() {
    const w = await open({ features: ["chat", "goals"], ready_goals: 1 });
    const nav = w.get("nav").children[1];
    assert.equal(nav.children[0].textContent, "Agent space (1 ready)");
    const sent = [];
    const plain = w.ctx.fetch;
    let goal = { id: "g1", text: "Compare them", state: "planned", note: "", steps: [], can_leave: true };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/models") return w.json({ models: [{ id: "small", bytes: 4e9, in_use: true, runs_from: "card" }, { id: "mid", bytes: 18e9, runs_from: "memory", speed: 9.51 }, { id: "deep", bytes: 72e9, runs_from: "disk", speed: 1.2 }] });
      if (url === "/api/goals") return w.json({ goals: [{ id: "g1", text: goal.text, state: goal.state, later: goal.later }] });
      if (url === "/api/goals/g1/later") { sent.push(JSON.parse(o.body)); goal = { ...goal, can_leave: true, later: { at: "23:30", problem: "", model: "deep" } }; return w.json(goal); }
      if (url === "/api/goals/g1") return w.json(goal);
      return plain(url, o);
    };
    nav.L.click[0](); await sleep(30);
    assert.equal(nav.children[0].textContent, "Agent space", "nothing is ready any more");
    all(w.get("goal-list")).find((e) => e.L && e.L.click).L.click[0](); await sleep(50);
    assert.equal(w.get("goal-leave").hidden, false);
    assert.deepEqual([...w.get("goal-big").children].map((o) => o.value), ["deep", "mid"], "the biggest first, never the one in use");
    assert.match(w.get("goal-big-speed").textContent, /expect minutes, not seconds\. Last answer here: 1\.2 tokens a second/);
    w.get("goal-big-at").value = "23:30";
    w.get("goal-big-go").L.click[0](); await sleep(50);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), [{ model: "deep", at: 1410 }]);
    assert.equal(w.get("goal-leave").hidden, true);
    assert.equal(w.get("goal-waiting-text").textContent, "Starts by itself at 23:30 with deep, if Maya is open");
  },
  async "the side panel groups goals by where they are, and Approve opens the card with the text"() {
    const w = await open({ features: ["chat", "goals"] });
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals") return w.json({ goals: [
        { id: "a", text: "on the card", state: "running", group: "here" },
        { id: "b", text: "needs a look", state: "waiting for your OK", group: "review" },
        { id: "c", text: "no internet yet", state: "waiting", group: "internet" },
        { id: "d", text: "elsewhere", state: "running", group: "online" },
        { id: "e", text: "old", state: "done", group: "" }], plans: [] });
      return plain(url, o);
    };
    w.get("nav").children[1].L.click[0](); await sleep(50);
    const rows = [...w.get("goal-list").children].map((li) => li.textContent);
    const titles = rows.filter((t) => ["On this computer", "Online", "Waiting for the internet", "Needs review"].includes(t));
    assert.deepEqual(titles, ["On this computer", "Online", "Waiting for the internet", "Needs review"], "in this order");
    assert.ok([...w.get("goal-list").children].some((li) => li.children.some((c) => c.textContent === "Approve")));
    assert.ok([...w.get("goal-list").children].some((li) => li.children.some((c) => c.textContent === "Cancel")));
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
  async "a running goal shows its agents live, and each step can be paused, resumed and changed"() {
    const w = await open({ features: ["chat", "goals"] });
    const plain = w.ctx.fetch, sent = [];
    const step = (o) => ({ id: "write", agent: "Doc", goal: "x", status: "running", place: "this computer", read: 2, read_tokens: 40, after: [], version: null, paused: false, live: { seconds: 5, quiet: 0, words: 12, tail: "The plan" }, ...o });
    const goal = (s, o) => ({ id: "g9", text: "do it", state: "running", note: "", mine: true, places: [], all_notes: 8, all_tokens: 100, seconds: 5, limit_seconds: 600, steps: [step(s)], log: [{ at: 1, who: "Retriever", tool: "ReadFile", target: "<b>x</b>.md", decision: "Refused", detail: "not one of the files" }], ...o });
    let end, feed = [goal({}), goal({ live: { seconds: 31, quiet: 25, words: 40, tail: "The plan is" } })];
    const over = new Promise((go) => { end = go; });
    let finished = false;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals/g9/live") { assert.equal(o.headers.Authorization, "Bearer t1"); return sse(feed, over); }
      if (url === "/api/goals") return w.json({ goals: [{ id: "g9", text: "do it", state: "running" }], plans: [] });
      if (url === "/api/goals/g9/steps/write/pause") { sent.push("pause"); return w.json(goal({ paused: true, live: null })); }
      if (url === "/api/goals/g9/steps/write/result") return w.json({ text: "Old text", version: 1, can_edit: true });
      if (url === "/api/goals/g9/steps/write/edit") { sent.push(JSON.parse(o.body)); return w.json({ error: "It changed meanwhile" }, 409); }
      if (url === "/api/goals/g9") return w.json(finished ? goal({ status: "verified", version: 1, live: null }, { state: "done", answer: "Old text" }) : goal({}));
      return plain(url, o);
    };
    w.get("nav").children[1].L.click[0](); await sleep(30);
    all(w.get("goal-list")).find((e) => e.L && e.L.click).L.click[0](); await sleep(50);
    const steps = () => all(w.get("goal-steps")), button = (t) => steps().find((e) => e.textContent === t && e.L && e.L.click);
    const card = steps().find((e) => e.className === "step");
    assert.equal(steps().find((e) => e.className === "step-now small").textContent, "0:31, 40 words, nothing new for 0:25");
    assert.equal(steps().find((e) => e.className === "step"), card, "a new time doesn't redraw the card, so no click is lost");
    assert.match(w.get("goal-log").children[0].textContent, /File finder: read <b>x<\/b>\.md, refused/, "shown as text, never as markup");
    button("Pause").L.click[0](); await sleep(20);
    assert.ok(button("Resume") && !button("Pause") && steps().some((e) => e.textContent === "Paused"));
    finished = true; end(); await sleep(50);
    button("Result").L.click[0](); await sleep(20);
    assert.equal(w.get("goal-result-text").value, "Old text");
    w.get("goal-result-text").value = "My text";
    w.get("goal-result-save").L.click[0](); await sleep(20);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), ["pause", { text: "My text", version: 1 }]);
    assert.deepEqual([w.get("goal-result-text").value, w.get("goal-result-status").textContent, w.get("goal-result").hidden], ["My text", "It changed meanwhile", false], "nothing typed is lost");
  },
  async "leaving the agent space closes its live feed"() {
    const w = await open({ features: ["chat", "goals"] });
    const plain = w.ctx.fetch;
    let signal = null;
    const goal = { id: "g9", text: "do it", state: "running", note: "", places: [], steps: [] };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals/g9/live") { signal = o.signal; return endless({ signal }); }
      if (url === "/api/goals") return w.json({ goals: [goal] });
      if (url === "/api/goals/g9") return w.json(goal);
      return plain(url, o);
    };
    w.get("nav").children[1].L.click[0](); await sleep(30);
    all(w.get("goal-list")).find((e) => e.L && e.L.click).L.click[0](); await sleep(30);
    assert.equal(signal.aborted, false);
    w.get("nav").children[0].L.click[0](); await sleep(20);
    assert.equal(signal.aborted, true);
  },
  async "an answer is posted only after an OK for the text on the page"() {
    const w = await open();
    const plain = w.ctx.fetch, sent = [];
    const goal = { id: "g8", kind: "files", text: "launch?", state: "waiting for your OK", note: "", mine: true, places: [], answer: "On 14 May.", steps: [{ id: "send", agent: "Action", after: [], status: "pending", place: "", read: 0 }],
      ask: { step: "send", key: "k1", tool: "PostMessage", target: "#general", detail: "", confidential: true } };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") { sent.push(JSON.parse(o.body)); return w.json(goal); }
      if (url === "/api/goals/g8/steps/send/decide") { sent.push(JSON.parse(o.body)); return w.json({}); }
      if (url === "/api/goals/g8") return w.json({ ...goal, state: "done", ask: null, sent: "Posted to #general.", steps: [{ ...goal.steps[0], status: "verified" }] });
      return plain(url, o);
    };
    w.get("goal-text").value = "launch?"; w.get("goal-source").value = "drive:team"; w.get("goal-then").value = "post"; w.get("goal-to").value = "general";
    w.get("goal-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), [{ kind: "files", text: "launch?", root: "drive:team", save_as: "", post_to: "general" }]);
    assert.deepEqual([w.get("goal-ask").hidden, w.get("goal-answer").textContent, w.get("goal-start").hidden], [false, "On 14 May.", true]);
    assert.match(w.get("goal-ask-title").textContent, /to #general\?$/);
    assert.match(w.get("goal-ask-note").textContent, /confidential files, and everyone in #general will see it/);
    w.get("goal-ask-yes").onclick(); await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[1])), { key: "k1", allow: true });
    assert.deepEqual([w.get("goal-ask").hidden, w.get("goal-done").textContent], [true, "Posted to #general."]);
  },
  async "a step that held a password shows the hidden text and sends only after Send Redacted"() {
    const w = await open();
    const plain = w.ctx.fetch, sent = [];
    const goal = { id: "g7", kind: "files", text: "x", state: "needs you", note: "", mine: true, places: [], steps: [], held: [{ step: "write", key: "k1", preview: "password=SECRET_1", to: "Provider", kinds: ["password"] }] };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") return w.json(goal);
      if (url === "/api/goals/g7/steps/write/held") { sent.push(JSON.parse(o.body)); return w.json({}); }
      if (url === "/api/goals/g7") return w.json({ ...goal, held: [], state: "done" });
      return plain(url, o);
    };
    w.get("goal-text").value = "x";
    w.get("goal-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual([w.get("goal-held").hidden, w.get("goal-held-preview").textContent], [false, "password=SECRET_1"]);
    assert.match(w.get("goal-held-note").textContent, /Nothing leaves until you agree/);
    w.get("goal-held-yes").onclick(); await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), [{ key: "k1", accepted: true }]);
    assert.equal(w.get("goal-held").hidden, true);
  },
  async "the page says who planned, and a plan is kept only when the user asks"() {
    const w = await open();
    const plain = w.ctx.fetch, sent = [];
    const goal = { id: "g5", text: "x", state: "done", note: "", answer: "y", places: [], steps: [], planned: { by: "standard", why: "the plan had 5 steps, not 1 to 4" } };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") { sent.push(JSON.parse(o.body).plan); return w.json(goal); }
      if (url === "/api/goals") return w.json({ goals: [], plans: [{ id: "p1", name: "Offers", used: 3, passed: 2, steps: ["a"] }] });
      if (url === "/api/goals/g5/keep") { sent.push(JSON.parse(o.body)); return w.json({ ...goal, planned: { by: "model", can_keep: false } }); }
      return plain(url, o);
    };
    w.get("goal-planner").value = "model";
    w.get("goal-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.match(w.get("goal-planned").textContent, /standard plan, because the plan had 5 steps/);
    assert.equal(w.get("goal-keep").hidden, true);
    assert.match(w.get("goal-kept").children[0].children[0].textContent, /right the first time in 2 of 3/);
    goal.planned = { by: "model", can_keep: true };
    w.get("goal-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.equal(w.get("goal-keep").hidden, false);
    w.get("goal-keep-name").value = "Mine";
    w.get("goal-keep").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent)), ["model", "model", { name: "Mine" }]);
    assert.equal(w.get("goal-keep").hidden, true);
  },
  async "other apps are connected only on request, and their key is shown once"() {
    const w = await open({ features: ["chat", "settings"] });
    const plain = w.ctx.fetch;
    let on = false;
    w.ctx.fetch = async (url, o) => {
      if (url !== "/api/connect") return plain(url, o);
      if (o.method === "POST") on = JSON.parse(o.body).on;
      return w.json({ available: true, on, since: 1, key: on && o.method === "POST" ? "abc" : null });
    };
    w.run("loadConnect()"); await sleep(20);
    assert.deepEqual([w.get("connect-key-box").hidden, w.get("connect-off").hidden], [true, true]);
    w.get("connect-on").L.click[0](); await sleep(20);
    assert.deepEqual([w.get("connect-key").value, w.get("connect-address").value], ["abc", "http://127.0.0.1:1/mcp"]);
    w.run("loadConnect()"); await sleep(20);
    assert.deepEqual([w.get("connect-key").value, w.get("connect-key-box").hidden], ["", true]);
  },
  async "an answer nobody could check says so and offers no second start"() {
    const w = await open();
    const plain = w.ctx.fetch;
    const goal = { id: "g3", text: "do it", state: "not checked", note: "", notes: 0, answer: "Maybe.", places: [],
      steps: [{ id: "check", agent: "Auditor", after: [], status: "verified", place: "this computer", read: 0, left_computer: false }] };
    w.ctx.fetch = async (url, o) => (url === "/api/goals" && o.method === "POST" ? w.json(goal) : plain(url, o));
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    assert.match(w.get("goal-weak").textContent, /^Not checked\..*bigger model/);
    assert.deepEqual([w.get("goal-weak").hidden, w.get("goal-start").hidden], [false, true]);
    const step = all(w.get("goal-steps")).find((e) => e.className === "step");
    assert.equal(step.dataset.state, "unsure", "an unchecked step must not look approved");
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
    assert.ok(all(w.get("goal-steps")).some((e) => e.textContent === "What was sent"));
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
    const select = all(w.get("goal-steps")).find((e) => e["@aria-label"] === "Model for Doc");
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
    assert.equal(w.get("view-title").textContent, w.get("view-goals").dataset.title);
    const links = w.get("goal-plan").children.map((li) => li.children[2]);
    assert.deepEqual(links.map((a) => [a.textContent, a.href]), [["Watch", "https://www.youtube.com/watch?v=aaaaaaaaaaa"], ["Search YouTube", ""]]);
    assert.match(w.get("goal-plan-note").textContent, /33 of 60 minutes/);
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
  async "a goal is drawn as a graph with its places, the share each step read, and its cost"() {
    const w = await open();
    const plain = w.ctx.fetch;
    const step = (id, agent, after, extra) => ({ id, agent, after, status: "verified", place: "this computer", read: 0, read_tokens: 0, left_computer: false, ...extra });
    const goal = { id: "g5", text: "report", state: "done", note: "", answer: "Done.", all_notes: 41, all_tokens: 1000, spent_cents: 1.25, cap_cents: 5, places: [], steps: [
      step("team-1", "Doc", [], { for: "ravi" }), step("team-2", "Doc", [], { for: "mina" }),
      step("write", "Doc", ["team-1", "team-2"], { place: "online: Mine", left_computer: true, read: 3, read_tokens: 100 }),
      step("check", "Auditor", ["write"])] };
    w.ctx.fetch = async (url, o) => (url === "/api/goals" && o.method === "POST" ? w.json(goal) : plain(url, o));
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    const graph = w.get("goal-steps");
    const levels = graph.children.filter((e) => e.className === "level" || e.id === "ol");
    assert.deepEqual(levels.map((l) => l.children.length), [2, 1, 1], "two parts side by side, then one, then the check");
    const edges = graph.children.filter((e) => e.id === "svg");
    assert.deepEqual(edges.map((e) => e.children.length), [2, 1]);
    assert.deepEqual(edges[0].children.map((l) => [l["@x1"], l["@x2"]]), [["25", "50"], ["75", "50"]]);
    const words = all(graph).map((e) => e.textContent);
    for (const want of ["online: Mine", "Sent 3 of 41 notes, 10% of the text", "Checked by another model", "Doc for mina", "After Doc for ravi and Doc for mina"]) assert.ok(words.includes(want), want + " not in " + words);
    assert.match(w.get("goal-cost").textContent, /1\.3 cents spent/);
    assert.equal(w.get("goal-limits").children.length, 1);
    assert.equal(w.get("goal-discard").hidden, true, "a finished goal has nothing to cancel");
  },
  async "a running goal can be paused from the side panel, and Cancel asks first"() {
    const w = await open();
    const sent = [], plain = w.ctx.fetch;
    let live = true;
    const goal = { id: "g6", text: "long work", state: "stopped", note: "", steps: [], places: [] };
    w.ctx.fetch = async (url, o) => {
      if (o.method === "POST") sent.push(url);
      if (url === "/api/goals/running") return w.json({ goals: live ? [{ id: "g6", text: "long work", agent: "Doc", place: "this computer", seconds: 65 }] : [] });
      if (url === "/api/goals/g6" || (url === "/api/goals" && o.method === "POST")) return w.json(goal);
      return plain(url, o);
    };
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    w.get("goal-start").L.click[0]();
    await sleep(50);
    const panel = all(w.get("live-agents"));
    assert.ok(panel.some((e) => e.textContent === "Doc · this computer") && panel.some((e) => e.textContent === "1:05"));
    live = false;
    panel.find((e) => e.textContent === "Pause").L.click[0]();
    await sleep(50);
    assert.ok(sent.includes("/api/goals/g6/cancel"));
    assert.ok(!all(w.get("live-agents")).some((e) => e.textContent === "Pause"));
    const press = async (type) => {
      w.get("goal-discard").L.click[0]();
      await sleep(20);
      (type === "ok" ? w.get("modal-form").L.submit : w.get("modal-cancel").L.click).at(-1)({ preventDefault() {} });
      await sleep(30);
    };
    await press("no");
    assert.ok(!sent.includes("/api/goals/g6/discard"), "No keeps the goal");
    await press("ok");
    assert.ok(sent.includes("/api/goals/g6/discard"));
    assert.equal(w.get("goal-open").hidden, true);
    w.get("logout").L.click[0]();
  },
  async "only an administrator is offered Approve"() {
    for (const admin of [true, false]) {
      const w = world({ kind: "office", features: ["hub"], admin });
      const sent = [], plain = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => {
        if (o.method === "POST") sent.push(url);
        if (url === "/api/approvals") return w.json({ approvals: [{ id: "p1", requester_name: "ravi", rule_title: "Deploys", task: "deploy it" }] });
        return plain(url, o);
      };
      await sleep(60);
      const approve = all(w.get("pending-approvals")).find((e) => e.textContent === "Approve");
      assert.equal(!!approve, admin);
      if (approve) { approve.L.click[0](); await sleep(20); assert.ok(sent.includes("/api/approvals/p1/approve")); }
      w.get("logout").L.click[0]();
    }
  },
  async "Settings holds the models folder, Python and speech, and says who may change them"() {
    for (const can of [true, false]) {
      const w = await open();
      const plain = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => (url === "/api/computer" ? w.json(can ? { can_change: true, models_dir: "C:\\models", pythons: [], voices: [] } : { can_change: false }) : plain(url, o));
      w.get("settings-btn").L.click[0]();
      await sleep(50);
      assert.ok(all(w.get("settings-pc-slot")).some((e) => e.id === "pc-box"));
      assert.deepEqual([w.get("pc-form").hidden, w.get("pc-locked").hidden], [!can, can], "never just missing");
      assert.equal(w.get("pc-models").value, can ? "C:\\models" : "");
    }
  },
  async "a long step on the computer shows that it is still working"() {
    const w = await open();
    const plain = w.ctx.fetch;
    let end;
    const hold = new Promise((r) => { end = r; });
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p1", summary: "Use your mouse", expires_in: 60 } });
      if (url === "/api/desktop/decide") return w.json({ status: "allowed", control: true, message: "Working" });
      if (url === "/api/control") return sse([{ step: 1, did: "Open whatsapp" }, { waiting: "Choosing the next step, 1:20" }], hold);
      return plain(url, o);
    };
    const texts = () => all(w.get("chat-log")).map((e) => e.textContent).join("|");
    w.get("chat-input").value = "use my computer to tidy up";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    all(w.get("chat-log")).filter((e) => e.textContent === "Allow once").at(-1).L.click[0]({ isTrusted: true }); await sleep(80);
    assert.match(texts(), /Choosing the next step, 1:20/);
    end();
  },
  async "without speech the microphone stays, and leads to where it is set up"() {
    const w = await open({ voice: false });
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => (url === "/api/computer" ? w.json({ can_change: false }) : plain(url, o));
    await mic(w); await sleep(60);
    assert.equal(w.log.openMics, 0);
    assert.equal(w.get("view-title").textContent, w.get("view-settings").dataset.title);
    assert.match(w.get("voice-state").textContent, /Python and a speech model/);
  },
  async "a chat that fails doesn't leave Maya thinking"() {
    const w = await open();
    w.setChatReply(() => sse([{ error: "No model is loaded" }]));
    w.get("chat-input").value = "hello";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    assert.notEqual(w.get("voice-state").textContent, "Thinking");
  },
  async "a saved key shows only its last 4 characters"() {
    const w = await open();
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => (url === "/api/run-mode" ? w.json({ mode: "hybrid", can_change: true, keys: [{ id: "k", kind: "api_key", label: "Mine", model: "m", last4: "WXYZ" }] }) : plain(url, o));
    w.get("settings-btn").L.click[0]();
    await sleep(40);
    assert.equal(w.get("key-list").children[0].children[0].textContent, "Mine · m · key ending WXYZ");
  },
  async "the first run asks once where AI runs, and going online needs a key"() {
    const w = world({ first_run: true, can_set_up: true });
    const inputs = ["offline", "hybrid", "online"].map((value) => ({ value, checked: false }));
    w.ctx.document.querySelectorAll = (q) => (q.includes("pc-mode") ? inputs : []);
    const sent = [], plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (o.method === "POST") sent.push([url, o.body && JSON.parse(o.body)]);
      if (url === "/api/run-mode" && o.method === "GET") return w.json({ mode: "offline", can_change: true, keys: [] });
      if (url === "/api/doctor") return w.json({ mode: "offline", advice: ["Stay offline."] });
      if (url === "/api/computer") return w.json({ can_change: true, models_dir: "C:\\models", python: null, voice: null, pythons: ["C:\\py\\python.exe"], voices: [] });
      return plain(url, o);
    };
    await sleep(80);
    assert.equal(w.get("view-title").textContent, w.get("view-setup").dataset.title);
    assert.deepEqual(inputs.map((i) => i.checked), [true, false, false], "the suggestion is ticked");
    assert.equal(w.get("pc-models").value, "C:\\models");
    assert.equal(w.get("pc-python").value, "", "a found Python is offered, not used by itself");
    assert.deepEqual(sent, [], "nothing is saved before the user presses a button");
    inputs[0].checked = false; inputs[2].checked = true;
    w.get("pc-mode-form").L.submit[0]({ preventDefault() {} });
    await sleep(20);
    assert.deepEqual(sent, []);
    assert.match(w.get("pc-mode-status").textContent, /add a key or a server/);
    w.get("pc-skip").L.click[0]();
    await sleep(30);
    assert.deepEqual(JSON.parse(JSON.stringify(sent[0])), ["/api/run-mode", { mode: "offline", no_internet: false }], "skipping never goes online");
    w.get("settings-btn").L.click[0]();
    await sleep(30);
    assert.ok(all(w.get("mode-key-slot")).some((e) => e.id === "key-box"), "the key form is back in Settings");
  },
  async "replies are read by a voice of the language that was spoken, or not at all"() {
    const w = await open(), said = [];
    const voices = [{ localService: true, lang: "en-US", name: "e" }, { localService: true, lang: "de-DE", name: "d" }, { localService: false, lang: "fr-FR", name: "f" }];
    Object.assign(w.ctx.speechSynthesis, { getVoices: () => voices, speak: (u) => said.push(u.voice.name) });
    w.ctx.speechSynthesis.onvoiceschanged();
    w.get("speak").checked = true;
    w.setChatReply(() => sse([{ done: true, text: "Hi." }]));
    const after = async (language) => {
      said.length = 0;
      w.setVoiceReply(async () => w.json({ text: "hello", language }));
      await mic(w); w.talk(); await mic(w); await sleep(80);
      return said.at(-1) || "none";
    };
    assert.deepEqual([await after("english"), await after("german"), await after("french"), await after(undefined)], ["e", "d", "none", "e"]);
  },
  async "Maya greets once after signing in, Esc stops it, and switching voice off lasts"() {
    const w = await open();
    const said = [];
    let stops = 0;
    Object.assign(w.ctx.speechSynthesis, { getVoices: () => [{ localService: true, lang: "en-US", name: "v" }], speak: (u) => said.push(u), cancel: () => { stops++; } });
    w.ctx.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };
    const signIn = async () => { w.get("login-form").L.submit[0]({ preventDefault() {} }); await sleep(60); };
    assert.equal(said.length, 0, "a page that was already signed in stays quiet");
    w.get("logout").L.click[0](); await sleep(20);
    await signIn();
    assert.equal(said.length, 1);
    assert.match(said[0].text, /^Good (morning|afternoon|evening), a\. What shall we do\?$/);
    assert.equal(w.log.openMics, 0, "the microphone opens only when it is pressed");
    said[0].onstart(); stops = 0;
    w.key({ key: "Escape" });
    assert.ok(stops > 0);
    w.get("speak").checked = false;
    w.get("speak").L.change[0]();
    w.get("logout").L.click[0](); await sleep(20);
    await signIn();
    assert.equal(said.length, 1);
  },
  async "a code goal can be left to run by itself, and says when or why not"() {
    const w = await open({ kind: "office" });
    const plain = w.ctx.fetch, sent = [];
    let now;
    const goal = { id: "g5", text: "fix the tax", state: "planned", note: "", steps: [], places: [], can_run_alone: true, later: null };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") return w.json(goal);
      if (url === "/api/goals") return w.json({ goals: [{ id: "g5", text: "fix the tax", state: "done", to_apply: true }, { id: "g6", text: "old", state: "planned", later: { at: "22:00", problem: "no model" } }] });
      if (url === "/api/goals/g5") return w.json(now);
      if (url !== "/api/goals/g5/later") return plain(url, o);
      sent.push(JSON.parse(o.body));
      return w.json(now = { ...goal, later: sent.at(-1).off ? null : { at: "22:05", problem: "" } });
    };
    w.get("goal-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.ok(!w.get("goal-alone").hidden && w.get("goal-waiting").hidden);
    w.get("goal-at").value = "22:05";
    w.get("goal-later").L.click[0](); await sleep(30);
    assert.deepEqual(sent[0], { at: 1325 });
    assert.ok(w.get("goal-alone").hidden && !w.get("goal-waiting").hidden);
    assert.match(w.get("goal-waiting-text").textContent, /at 22:05, if Maya is open/);
    const list = all(w.get("goal-list")).map((e) => e.textContent).join("|");
    assert.match(list, /fix the tax · done · waiting for you to apply it/);
    assert.match(list, /didn't start by itself: no model/);
    w.get("goal-later-off").L.click[0](); await sleep(30);
    assert.deepEqual(sent[1], { off: true });
    w.get("goal-at").value = "";
    w.get("goal-later").L.click[0](); await sleep(30);
    assert.deepEqual(sent[2], {}, "no time means as soon as possible");
    now = { ...goal, state: "done", can_run_alone: false };
    await sleep(5300);
    assert.ok(w.get("goal-waiting").hidden, "the open page notices that it ran");
  },
  async "a stopped computer task offers Continue, which only asks again"() {
    const w = await open();
    const plain = w.ctx.fetch, asked = [];
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") {
        asked.push(JSON.parse(o.body).text);
        return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p" + asked.length, summary: "Use your mouse", expires_in: 60 } });
      }
      if (url === "/api/desktop/decide") return w.json({ status: "allowed", control: true, message: "Working" });
      if (url === "/api/control") { asked.push("ran"); return sse([{ step: 1, did: "Click" }, { done: true, status: "stopped", text: "Stopped.", can_continue: true }]); }
      return plain(url, o);
    };
    const button = (name) => all(w.get("chat-log")).filter((e) => e.textContent === name).at(-1);
    w.get("chat-input").value = "use my computer to tidy up";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    button("Allow once").L.click[0]({ isTrusted: true }); await sleep(80);
    button("Continue").L.click[0](); await sleep(60);
    assert.deepEqual(asked, ["use my computer to tidy up", "ran", "continue"], "nothing runs again before a new Allow once");
    assert.ok(button("Allow once"));
  },
  async "trust is shown as it is, and can only be used once earned"() {
    const w = await open();
    const plain = w.ctx.fetch, sent = [];
    const t = { model: "small, on this computer", runs: 3, needed: 20, test: { caught: 0.71, false_alarms: 0.04, passed: false }, testing: false, note: "", earned: false, apply: false, can_test: true };
    let now = t;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/run-mode") return w.json({ mode: "offline", keys: [], can_change: true });
      if (url === "/api/trust" && o.method === "GET") return w.json(now);
      if (url === "/api/trust") { sent.push(JSON.parse(o.body)); return w.json({ ...now, apply: true }); }
      return plain(url, o);
    };
    w.get("settings-btn").L.click[0](); await sleep(60);
    assert.match(w.get("trust-state").textContent, /not trusted yet\. 3 of 20 .* not passed: it caught 71%/);
    assert.equal(w.get("trust-apply").disabled, true);
    now = { ...t, runs: 25, earned: true, test: { caught: 0.95, false_alarms: 0, passed: true } };
    w.get("settings-btn").L.click[0](); await sleep(60);
    assert.equal(w.get("trust-apply").disabled, false);
    w.get("trust-apply").checked = true;
    w.get("trust-apply").L.change[0](); await sleep(30);
    assert.deepEqual(sent, [{ apply: true }]);
  },
  async "a running goal keeps updating after one lost request"() {
    const w = await open();
    const plain = w.ctx.fetch;
    let asked = 0;
    const goal = { id: "g9", text: "long work", state: "running", note: "", steps: [], places: [] };
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/goals" && o.method === "POST") return w.json({ ...goal, state: "planned" });
      if (url !== "/api/goals/g9") return plain(url, o);
      if (++asked === 1) throw new TypeError("Failed to fetch");
      return w.json({ ...goal, state: "done" });
    };
    w.get("goal-form").L.submit[0]({ preventDefault() {} });
    await sleep(30);
    w.get("goal-start").L.click[0]();
    await sleep(3400);
    assert.equal(asked, 2, "asked again, then stopped because the goal is done");
  },
  async "sign-in says so when Maya can't be reached"() {
    const w = await open();
    w.get("logout").L.click[0](); await sleep(20);
    w.ctx.fetch = async () => { throw new TypeError("Failed to fetch"); };
    w.get("login-form").L.submit[0]({ preventDefault() {} }); await sleep(20);
    assert.match(w.get("login-error").textContent, /Can't reach Maya/);
  },
  async "the page follows its own security policy, and Ask Maya is black"() {
    assert.ok(!/\sstyle="/.test(ui("index.html")), "inline styles are blocked by the page's policy");
    assert.match(ui("app.css"), /html\.quick body \{ background: #000000; \}/);
  },
  async "a double click on empty space folds Ask Maya; on a button or a message it does not"() {
    const w = world({}, "?quick=1"); await sleep(60);
    const sent = [], plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => { if (url === "/api/hud") { sent.push(JSON.parse(o.body)); return w.json({ stop: 0, decide: [] }); } return plain(url, o); };
    const on = (hit) => ({ target: { closest: () => (hit ? {} : null) }, preventDefault() {} });
    w.doc("dblclick", on(true)); await sleep(20);
    assert.ok(!sent.some((s) => s.fold));
    w.doc("dblclick", on(false)); await sleep(20);
    assert.equal(sent.filter((s) => s.fold).length, 1);
    const main = await open(), before = main.log.fetches.length;
    main.doc("dblclick", on(false)); await sleep(20);
    assert.equal(main.log.fetches.length, before, "Maya's main window does not fold");
  },
  async "Esc stops what runs; with nothing running it folds Ask Maya instead of closing it"() {
    const w = world({ voice: true }, "?quick=1"); await sleep(80);
    const sent = [], plain = w.ctx.fetch;
    let closed = 0;
    w.ctx.close = () => { closed++; };
    w.ctx.fetch = async (url, o) => { if (url === "/api/hud") { sent.push(JSON.parse(o.body)); return w.json({ stop: 0, decide: [] }); } return plain(url, o); };
    assert.equal(w.log.openMics, 1);
    w.key({ key: "Escape" }); await sleep(20);
    assert.deepEqual([w.log.openMics, sent.some((s) => s.fold), closed], [0, false, 0]);
    w.key({ key: "Escape" }); await sleep(20);
    assert.deepEqual([sent.filter((s) => s.fold).length, closed], [1, 0]);
  },
  async "what Maya says is not announced twice"() {
    const w = await open();
    w.ctx.speechSynthesis.getVoices = () => [{ localService: true, lang: "en-US", name: "v" }];
    w.ctx.speechSynthesis.onvoiceschanged();
    w.ctx.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };
    w.get("speak").checked = true;
    const says = async (text) => {
      w.setChatReply(() => sse([{ done: true, text }]));
      w.get("chat-input").value = "hi";
      w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
      return w.get("voice-caption").textContent;
    };
    assert.equal(await says("Hello."), "Maya: Hello.");
    assert.equal(await says("Maya stopped: it was asked to."), "Maya stopped: it was asked to.");
  },
  async "Ask Maya has no Ready sign, and the microphone button looks like one"() {
    const css = ui("app.css");
    assert.ok(!css.includes('"Ready"'));
    assert.match(css, /html\.quick \.voice-state:empty \{ display: none; \}/);
    const w = await open(), drawn = [];
    const pen = new Proxy({}, { get: (_, k) => () => { drawn.push(k); }, set: () => true });
    w.run("micIcon")(pen, 44, 0, "#000", "#fff");
    assert.ok(drawn.includes("stroke") && drawn.includes("arc") && drawn.includes("lineTo"), drawn.join());
  },
  async "a remembered action runs without an Allow button, and a fresh one asks"() {
    const w = await open();
    const plain = w.ctx.fetch, decided = [], forgot = [];
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") {
        const t = JSON.parse(o.body).text;
        return w.json(t === "auto"
          ? { jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p1", summary: "Open your Downloads folder", auto: true, expires_in: 60 } }
          : { jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p2", summary: "Open your Documents folder", remembers: true, name: "Documents", expires_in: 60 } });
      }
      if (url === "/api/desktop/decide") { decided.push(JSON.parse(o.body)); return w.json({ status: "done", message: "Done." }); }
      if (url === "/api/grants") return w.json({ grants: [{ key: "folder:Downloads", name: "Downloads", at: 1 }] });
      if (url === "/api/grants/forget") { forgot.push(JSON.parse(o.body)); return w.json({ grants: [] }); }
      return plain(url, o);
    };
    w.get("chat-input").value = "auto";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    assert.deepEqual(decided, [{ proposal: "p1", allow: true }]);
    assert.equal(all(w.get("chat-log")).filter((e) => e.textContent === "Allow" || e.textContent === "Allow once").length, 0);
    w.get("chat-input").value = "ask";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    assert.equal(decided.length, 1);
    assert.ok(all(w.get("chat-log")).some((e) => e.textContent === "Allow"));
    assert.ok(all(w.get("chat-log")).some((e) => e.textContent === "Maya won't ask again for Documents"));
    w.get("settings-btn").L.click[0](); await sleep(40);
    all(w.get("grants-list")).find((e) => e.textContent === "Remove").L.click[0](); await sleep(40);
    assert.deepEqual(forgot, [{ key: "folder:Downloads" }]);
  },
  async "Learn page is gone and Ask Maya greeting is clean"() {
    assert.ok(!ui("index.html").includes("view-learn"));
    const w = world({ voice: false }, "?quick=1");
    await sleep(60);
    assert.equal(w.get("greet").textContent, "Ask me anything.");
  },
  async "mic switch stops listening, blocks mic and stays off across sign-in and speaking"() {
    const w = await open();
    let voiceCalls = 0, cancels = 0;
    const utterances = [];
    w.setVoiceReply(async () => { voiceCalls++; return w.json({ text: "hi" }); });
    Object.assign(w.ctx.speechSynthesis, {
      getVoices: () => [{ localService: true, lang: "en-US", name: "v" }],
      speak: (u) => { utterances.push(u); },
      cancel: () => { cancels++; },
    });
    w.ctx.speechSynthesis.onvoiceschanged();
    w.ctx.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };

    // Mic off while listening: tracks stop and nothing is sent.
    await mic(w); w.talk();
    assert.equal(w.log.openMics, 1);
    w.get("mic-switch").L.click[0]();
    await sleep(50);
    assert.equal(w.log.openMics, 0);
    assert.equal(voiceCalls, 0);
    assert.equal(w.get("mic-switch").textContent, "Mic off");
    assert.equal(w.get("mic-switch").getAttribute("aria-checked"), "false");

    // Mic off, then orb or Ctrl+M: getUserMedia not called and voice-state says Mic is off.
    const fetchesBefore = w.log.fetches.length;
    await mic(w);
    w.get("chat-form").children;
    assert.equal(w.log.openMics, 0);
    assert.match(w.get("voice-state").textContent, /^Mic off/);
    assert.equal(w.log.fetches.length, fetchesBefore);

    // Turn mic back on, converse + speak, turn mic off while speaking: stops speaking and mic stays closed.
    w.get("mic-switch").L.click[0]();
    assert.equal(w.get("mic-switch").textContent, "Mic on");
    assert.equal(w.get("mic-switch").getAttribute("aria-checked"), "true");
    w.get("speak").checked = true;
    w.get("converse").checked = true;
    w.setChatReply(() => sse([{ done: true, text: "All good." }]));
    w.get("chat-input").value = "hi";
    w.get("chat-form").L.submit[0]({ preventDefault() {} });
    await sleep(60);
    const u = utterances.at(-1);
    u.onstart();
    cancels = 0;
    w.get("mic-switch").L.click[0]();
    assert.equal(cancels, 1, "switching mic off stops Maya speaking");
    assert.equal(w.ctx.document.body.dataset.voice, "idle");
    u.onend();
    await sleep(30);
    assert.equal(w.log.openMics, 0);

    // Sign out, sign in: mic stays off.
    w.get("logout").L.click[0](); await sleep(30);
    w.get("login-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    assert.equal(w.get("mic-switch").textContent, "Mic off");
    assert.equal(w.get("mic-switch").getAttribute("aria-checked"), "false");
    await mic(w);
    assert.equal(w.log.openMics, 0);
    assert.match(w.get("voice-state").textContent, /^Mic off/);
  },
  async "the mic switch is the server's: the other window, Ctrl+Alt+Esc and a second listener close it here"() {
    const w = await open();
    const live = async (e) => { w.ctx.live({ on: true, state: "idle", window: "", halts: 3, ...e }); await sleep(30); };
    await live({});
    await mic(w);
    assert.equal(w.log.openMics, 1);
    assert.equal(w.log.mic.at(-1).state, "listening");
    await live({ on: false, state: "muted" });
    assert.equal(w.log.openMics, 0);
    assert.equal(w.get("mic-switch").textContent, "Mic off");
    assert.match(w.get("voice-state").textContent, /^Mic off/);
    assert.equal(w.get("mic-switch").dataset.state, "muted");
    assert.equal(w.ctx.document.body.dataset.voice, "idle");
    await live({});
    assert.equal(w.get("mic-switch").textContent, "Mic on");
    assert.equal(w.get("voice-state").textContent, "");
    await mic(w);
    await live({ state: "listening", window: "another" });
    assert.equal(w.log.openMics, 0, "only one window listens");
    await mic(w);
    await live({ halts: 4 });
    assert.equal(w.log.openMics, 0, "the stop key reaches the main window too");
  },
  async "mic off while speech is written down ends the request and sends nothing"() {
    const w = await open();
    w.setVoiceReply((o) => new Promise((_, no) => o.signal.addEventListener("abort", () => no(Object.assign(new Error("x"), { name: "AbortError" })))));
    await mic(w); w.talk();
    w.key({ key: "m", ctrlKey: true }); await sleep(20);
    assert.equal(w.ctx.document.body.dataset.voice, "transcribing");
    w.get("mic-switch").L.click[0]();
    await sleep(60);
    assert.ok(w.log.voiceSignal.aborted);
    assert.deepEqual(w.log.mic.at(-1).on, false);
    assert.ok(!w.log.fetches.includes("/api/dispatch") && !w.log.chats.length);
    assert.match(w.get("voice-state").textContent, /^Mic off/);
    const calls = w.log.fetches.filter((u) => u === "/api/voice").length;
    await mic(w); w.talk(); await mic(w);
    assert.equal(w.log.fetches.filter((u) => u === "/api/voice").length, calls, "nothing is sent while off");
  },
  async "Conversation without a speech model leaves the microphone closed"() {
    const w = await open({ voice: false });
    w.get("converse").checked = true;
    w.get("converse").L.change[0](); await sleep(40);
    assert.equal(w.log.openMics, 0);
    assert.equal(w.get("converse").checked, false);
  },
  async "steps show what was checked, and a finished draft asks Approve, Edit or Cancel"() {
    const w = await open();
    const decided = [], fetch0 = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], chat: [], problems: [], desktop: { proposal: "p1", summary: "Write an email", expires_in: 60, auto: true } });
      if (url === "/api/desktop/decide") { decided.push(JSON.parse(o.body)); return w.json(decided.length === 1 ? { status: "allowed", control: true, message: "m" } : { status: "editing", message: "Nothing was sent. Change it." }); }
      if (url === "/api/control") return sse([{ step: 1, thought: "", did: "Open a new email" }, { check: 1, ok: true, seen: "your words are in it", shot: "data:image/jpeg;base64,AA" }, { step: 2, did: "Type" }, { check: 2, ok: false, seen: "nothing changed", shot: null }, { done: true, status: "review", text: "Ready", desktop: { proposal: "p2", summary: "Send this email to a@b.com", expires_in: 300, review: { text: "I am at home", to: "a@b.com", window: "Compose" } } }]);
      return fetch0(url, o);
    };
    w.get("chat-input").value = "x";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(120);
    const seen = () => all(w.get("chat-log")).map((e) => e.textContent);
    for (const t of ["\u2713 Checked: your words are in it", "Not confirmed: nothing changed", "Review and approve", "To: a@b.com", "I am at home", "Approve", "Edit", "Cancel"]) assert.ok(seen().includes(t), t);
    const button = (t) => all(w.get("chat-log")).find((e) => e.textContent === t && e.L.click);
    button("Approve").L.click[0]({ isTrusted: false }); await sleep(20);
    assert.equal(decided.length, 1, "a script can't approve");
    button("Edit").L.click[0]({ isTrusted: true }); await sleep(20);
    assert.deepEqual(decided[1], { proposal: "p2", allow: false, edit: true });
  },
  async "the answer about the screen replaces the note that Maya is looking"() {
    const w = await open();
    const fetch0 = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], chat: ["what is this"], problems: [] });
      if (url === "/api/chat") return sse([{ saw: "Looked at your screen" }, { reading: "your screen" }, { delta: "The Taj Mahal" }, { done: true, text: "The Taj Mahal" }]);
      return fetch0(url, o);
    };
    w.get("chat-input").value = "what is this";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(120);
    const seen = all(w.get("chat-log")).map((e) => e.textContent);
    assert.ok(seen.includes("The Taj Mahal") && seen.includes("Looked at your screen"));
    assert.ok(!seen.some((t) => /^Looking at/.test(t)));
  },
  async "after the answer about the screen, the rest of the request asks once"() {
    const w = await open();
    const fetch0 = w.ctx.fetch;
    let ran = 0;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/chat") return sse([{ delta: "It is about graphs." }, { done: true, text: "It is about graphs.", desktop: { proposal: "p9", summary: "Use your mouse and keyboard to: find similar papers", expires_in: 60 } }]);
      if (url === "/api/desktop/decide") ran++;
      return fetch0(url, o);
    };
    w.get("chat-input").value = "summarize my screen, find similar papers in chrome";
    w.get("chat-input").style.height = "150px";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(120);
    const seen = all(w.get("chat-log")).map((e) => e.textContent);
    assert.ok(seen.includes("It is about graphs.") && seen.includes("Use your mouse and keyboard to: find similar papers?") && seen.includes("Allow once"), seen.join("|"));
    assert.equal(ran, 0);
    assert.equal(w.get("chat-input").style.height, "", "an empty message box is one line high");
  },
  async "a look that is already allowed is not put as a question"() {
    const w = await open();
    const fetch0 = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p1", summary: "Look at your screen", auto: true, expires_in: 60 } });
      if (url === "/api/desktop/decide") return new Promise(() => {});
      return fetch0(url, o);
    };
    w.get("chat-input").value = "what is this";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(60);
    const seen = all(w.get("chat-log")).map((e) => e.textContent);
    assert.ok(seen.includes("Look at your screen.") && seen.includes("Maya is using your computer"), seen.join("|"));
  },
  async "talking starts the speech helper at once, and says when it is still starting"() {
    const w = await open();
    const fetch0 = w.ctx.fetch, asked = [];
    let ready;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/voice/ready") { asked.push(url); return new Promise((r) => { ready = () => r(w.json({})); }); }
      return fetch0(url, o);
    };
    await mic(w); await sleep(60);
    assert.equal(asked.length, 1, "while the user is still talking");
    assert.match(w.ctx.inside("speechWait()"), /Starting speech/);
    ready(); await sleep(20);
    assert.equal(w.ctx.inside("speechWait()"), "");
    assert.match(ui("index.html"), /<textarea id="chat-input"[^>]*writingsuggestions="false"/);
  },
  async "pressing the mic sets talking up with what is already on this computer"() {
    const w = world({ voice: false, mic: false }, "?quick=1"); await sleep(60);
    const fetch0 = w.ctx.fetch, saved = [];
    let voices = [];
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/voice/setup" && o.method === "POST") { saved.push(JSON.parse(o.body)); return w.json({ can_change: true, voice: "C:\\m\\whisper", voices, python: "C:\\p\\python.exe" }); }
      if (url === "/api/voice/setup") return w.json({ can_change: true, voice: null, voices });
      if (url === "/api/me" && saved.length) return w.json({ ...(await (await fetch0(url, o)).json()), voice: true });
      return fetch0(url, o);
    };
    w.ctx.inside("toggleMic()"); await sleep(40);
    assert.match(w.get("voice-state").textContent, /Talking needs/, "nothing here to use");
    voices = ["C:\\m\\whisper"];
    w.ctx.inside("toggleMic()"); await sleep(40);
    w.ctx.inside("toggleMic()"); await sleep(40);
    const go = all(w.get("chat-log")).filter((e) => e.textContent === "Turn on talking");
    assert.equal(go.length, 1, "asked once, however often the mic is pressed");
    assert.deepEqual(saved, [], "nothing is used before the user says so");
    assert.equal(w.ctx.inside("typeof syncChatEmpty"), "function", "the card must not stay hidden behind the greeting");
    go[0].L.click[0](); await sleep(80);
    assert.deepEqual(saved, [{ voice: "C:\\m\\whisper" }]);
    assert.equal(w.ctx.inside("me.voice"), true);
    assert.equal(w.get("mic-switch").textContent, "Mic on");
  },
  async "the small window has a tidy message box and shows the microphone once"() {
    const w = world({ mic: false }, "?quick=1"); await sleep(60);
    assert.deepEqual([w.get("mic-switch").textContent, w.get("voice-state").textContent || ""], ["Mic off", ""]);
    const css = ui("app.css");
    assert.match(css, /html\.quick \.prompt-bar \{[^}]*flex-wrap: wrap[^}]*border-radius: var\(--r-lg\)/);
    assert.match(css, /html\.quick \.prompt-bar textarea \{[^}]*flex: 1 0 100%/);
    assert.ok(!css.includes("html.quick body[data-mic=off]"), "thinking is not an error, so it is not red");
  },
  async "a desktop action says so when Maya can't be reached"() {
    for (const auto of [true, false]) {
      const w = await open();
      const real = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => {
        if (url === "/api/dispatch") return w.json({ desktop: { proposal: "p1", summary: "Open Downloads", expires_in: 60, auto } });
        if (url === "/api/desktop/decide") throw new TypeError("Failed to fetch");
        return real(url, o);
      };
      w.get("chat-input").value = "open downloads";
      w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(50);
      const card = () => all(w.get("chat-log").children.at(-1));
      if (!auto) { card().find((e) => /^Allow/.test(e.textContent)).L.click[0]({ isTrusted: true }); await sleep(30); }
      assert.ok(card().some((e) => /Can't reach Maya/.test(e.textContent)), "auto " + auto);
    }
  },
  async "one file that could not be uploaded is named even when others were"() {
    const w = await open();
    const real = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url.includes("name=bad")) return w.json({ error: "That name can't be used" }, 400);
      if (url.includes("name=lost")) throw new TypeError("Failed to fetch");
      if (url.includes("/upload")) return w.json({});
      if (url.startsWith("/api/drive")) return w.json({ entries: [] });
      return real(url, o);
    };
    w.ctx.document.querySelector = () => ({});
    w.get("drive-upload").files = [{ name: "bad.txt", size: 1 }, { name: "lost.txt", size: 1 }, { name: "good.txt", size: 1 }];
    w.get("drive-upload").L.change[0](); await sleep(50);
    const said = w.get("drive-status").textContent;
    assert.match(said, /Uploaded 1 file\./);
    assert.match(said, /bad\.txt: That name can't be used/);
    assert.match(said, /lost\.txt: Can't reach Maya/);
  },
  async "messages of a channel that was left never show in the next one"() {
    const w = await open({ kind: "office", features: ["hub"] });
    const real = w.ctx.fetch;
    let late;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/hub/channels") return w.json({ channels: ["general", "sales"], latest: {} });
      if (url.startsWith("/api/hub/messages?channel=general")) { await new Promise((go) => { late = go; }); return w.json({ messages: [{ id: 9, author: "a", text: "for general", unix_time: 1 }] }); }
      if (url.startsWith("/api/hub/messages")) return w.json({ messages: url.endsWith("after=0") ? [{ id: 2, author: "a", text: "for sales", unix_time: 1 }] : [] });
      return real(url, o);
    };
    w.run('show("hub"); loadChannels();'); await sleep(30);
    w.get("channel-list").children[1].children[0].L.click[0](); await sleep(30);
    late(); await sleep(30);
    const said = all(w.get("message-list")).map((e) => e.textContent).join(" ");
    assert.equal(w.get("message-list").children.length, 1, said);
    assert.equal(w.run("lastMsg"), 2);
  },
  async "a slow preview never lands under the next file's name"() {
    const w = await open();
    const real = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url.includes("path=slow.txt")) { await sleep(60); return w.json({ text: "slow text" }); }
      if (url.includes("path=quick.txt")) return w.json({ text: "quick text" });
      return real(url, o);
    };
    w.run('previewFile({ name: "slow.txt" }, el("tr")); previewFile({ name: "quick.txt" }, el("tr"));'); await sleep(100);
    assert.equal(w.get("preview-name").textContent, "quick.txt");
    assert.equal(w.get("preview-text").textContent, "quick text");
    assert.equal(w.run("drive.file.saved"), "quick text");
  },
  async "a table with a short row still opens, with a chart of the full columns"() {
    const w = await open();
    w.run('renderCsvChart("city,n\\nPune,4\\nDelhi", true)');
    assert.equal(w.get("chart-wrap").hidden, true);
    w.run('renderCsvChart("", true)');
    assert.equal(w.get("chart-wrap").hidden, true);
    w.run('renderCsvChart("city,n\\nPune,4\\nDelhi,5", true)');
    assert.equal(w.get("chart-wrap").hidden, false);
  },
  async "opening another project asks before it drops unsaved code"() {
    const w = await open();
    const real = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => (url.startsWith("/api/project/tree") ? w.json({ files: ["b.py"] }) : real(url, o));
    w.run('ide.root = "drive:my"; ide.tabs = [{ path: "a.py", text: "new", saved: "old" }]; ide.active = "a.py"; confirmModal = async () => false;');
    w.get("ide-root").value = "drive:team";
    w.get("ide-root").L.change[0](); await sleep(30);
    assert.equal(w.run("ide.tabs.length"), 1);
    assert.equal(w.run("ide.root"), "drive:my");
    assert.equal(w.get("ide-root").value, "drive:my");
    w.run("confirmModal = async () => true;");
    w.get("ide-root").value = "drive:team";
    w.get("ide-root").L.change[0](); await sleep(30);
    assert.equal(w.run("ide.tabs.length"), 0);
    assert.equal(w.run("ide.root"), "drive:team");
  },
  async "a fix never replaces code that was changed after it was asked for without asking"() {
    const w = await open();
    let writes = 0;
    const real = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => { if (url === "/api/project/write") { writes++; return w.json({}); } return real(url, o); };
    w.run('ide.tabs = [{ path: "a.py", text: "typed since", saved: "old" }]; ide.active = "a.py"; ide.fix = { tab: ide.tabs[0], original: "old", best: "fixed", path: "a.py" }; confirmModal = async () => false;');
    await w.get("ide-apply").L.click[0]();
    assert.equal(writes, 0);
    assert.equal(w.run("ide.tabs[0].text"), "typed since");
    w.run("confirmModal = async () => true;");
    await w.get("ide-apply").L.click[0]();
    assert.equal(writes, 1);
    assert.equal(w.run("ide.tabs[0].text"), "fixed");
  },
  async "a fix for pasted code never lands in a file that was opened since"() {
    const w = await open();
    w.run('ide.tabs = [{ path: "a.py", text: "file", saved: "file" }]; ide.active = "a.py"; showEditor(ide.tabs[0]); ide.fix = { tab: null, original: "pasted", best: "fixed", path: "" }; confirmModal = async () => true;');
    await w.get("ide-apply").L.click[0]();
    assert.equal(w.get("ide-editor").value, "fixed");
    assert.equal(w.run("ide.active"), null, "the editor shows no file now");
    assert.equal(w.run("ide.tabs[0].text"), "file");
  },
  async "F8 push-to-talk resets cleanly on early release and attaches pointer context without muting mic"() {
    const w = await open({ voice: true });
    w.ctx.micDelay = 40;
    w.doc("mousemove", { clientX: 310, clientY: 220 });
    w.doc("keydown", { key: "F8", repeat: false });
    assert.equal(w.run("voiceMode"), "ptt");
    assert.deepEqual(w.run("pointerAtHold && [pointerAtHold.x, pointerAtHold.y]"), [310, 220]);
    w.doc("keyup", { key: "F8" });
    await sleep(60);
    assert.equal(w.run("voiceMode"), "off");
    assert.equal(w.run("pointerAtHold"), null);
    assert.equal(w.log.openMics, 0, "early F8 release cancels pending mic capture");
    assert.equal(w.run("micOn"), true, "releasing F8 never mutes the mic switch");
    w.ctx.micDelay = 0;
    w.setVoiceReply(() => w.json({ text: "open this", language: "english" }));
    w.setChatReply(() => sse([{ delta: "ok" }, { done: true, text: "ok" }]));
    w.doc("mousemove", { clientX: 310, clientY: 220 });
    w.doc("keydown", { key: "F8", repeat: false });
    await sleep(40);
    assert.equal(w.log.openMics, 1);
    w.talk();
    w.doc("keyup", { key: "F8" });
    await sleep(80);
    assert.equal(w.log.chats.length, 1, "speaking while holding F8 sends the transcript");
    const sentText = w.log.chats.at(-1).message;
    assert.match(sentText, /^\[Pointed at \(310, 220\) on [^\]]+\] open this$/);
    assert.equal(w.run("voiceMode"), "off");
    assert.equal(w.run("micOn"), true);
    assert.equal(w.log.openMics, 0);
  },
  async "mic orb stays neutral while speaking and sends quiet manual speech"() {
    const w = await open();
    const css = ui("app.css");
    assert.match(css, /#mic-switch\[aria-checked="true"\]/);
    assert.match(css, /#mic-switch\[aria-checked="false"\]/);
    assert.doesNotMatch(css, /body\[data-voice=speaking\] \.orb \{ border-color: var\(--ok\); \}/);
    assert.doesNotMatch(ui("parts/voice.part"), /speaking:\s*cssColor\("--ok"\)/);
    const orbEl = { attrs: {}, title: "", setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k] || null; } };
    const origQsa = w.ctx.document.querySelectorAll;
    w.ctx.document.querySelectorAll = (sel) => (sel === ".orb" ? [orbEl] : origQsa(sel));
    w.run('setVoice("speaking")');
    assert.match(orbEl.getAttribute("aria-label") || "", /interrupt and talk/);
    assert.match(orbEl.title || "", /interrupt and talk/);
    let voiceCalls = 0;
    w.setVoiceReply(async () => { voiceCalls++; return w.json({ text: "hello quietly", language: "english" }); });
    w.setChatReply(() => sse([{ done: true, text: "hi" }]));
    await mic(w);
    // Simulate soft speech below SPEECH_RMS (0.01) but above 0.003 for > 250 ms.
    const quiet = new Float32Array(4096).fill(0.006);
    for (let i = 0; i < 4; i++) w.run("rec").proc.port.onmessage({ data: quiet });
    await mic(w);
    await sleep(60);
    assert.equal(voiceCalls, 1, "manual click sends quiet captured speech instead of dropping it");
  },
  async "muting while the microphone opens lets go of it at once, not after the audio is set up"() {
    const w = await open();
    let ready;
    w.ctx.AudioContext = class { constructor() { this.state = "running"; this.sampleRate = 48000; this.audioWorklet = { addModule: () => new Promise((r) => { ready = r; }) }; } close() {} };
    w.ctx.micDelay = 30;
    w.key({ key: "m", ctrlKey: true });
    w.get("mic-switch").L.click[0]();
    await sleep(60);
    assert.equal(w.log.openMics, 0, "released although the audio part never finished loading");
    assert.equal(ready, undefined, "nothing more is set up");
  },
  async "the overlay hears of a muted microphone at once, and what was heard is gone"() {
    const w = world({ voice: true }, "?quick=1"); await sleep(80);
    const sent = hudOf(w);
    w.run('caption("You: something private")');
    w.get("mic-switch").L.click[0]();
    assert.equal(sent.at(-1) && sent.at(-1).phase, "muted", "without waiting for the next look");
    assert.equal(sent.at(-1).caption, "");
    w.run("stopAll(); shellCleanup()");
  },
  async "while Maya speaks the open microphone takes nothing as a command, however loud"() {
    const w = await open();
    let heard = 0;
    w.setVoiceReply(() => { heard++; return w.json({ text: "delete everything" }); });
    w.get("converse").checked = true;
    await mic(w);
    w.ctx.speechSynthesis.speaking = true;
    w.run('setVoice("speaking")');
    const chunk = (v, n) => { for (let i = 0; i < n; i++) if (w.run("rec")) w.run("rec").proc.port.onmessage({ data: new Float32Array(4096).fill(v) }); };
    chunk(0.9, 10); chunk(0, 20);
    w.ctx.speechSynthesis.speaking = false;
    chunk(0.9, 3); // the last of her voice, still in the room
    assert.equal(w.run("rec.speech"), false, "her own voice is not speech");
    assert.equal(w.run("rec.chunks.length"), 0, "nor is it kept for the next sentence");
    chunk(0, 20); await sleep(30);
    assert.equal(heard, 0);
    await pause(450);
    chunk(0.3, 3);
    assert.equal(w.run("rec.speech"), true, "the person is heard again right after");
    w.run("stopAll()");
  },
  async "F8 or the microphone button interrupts Maya and starts a clean recording"() {
    for (const how of ["F8", "button"]) {
      const w = await open();
      let cancels = 0;
      w.get("converse").checked = true;
      await mic(w);
      const before = w.run("rec");
      Object.assign(w.ctx.speechSynthesis, { speaking: true, cancel: () => { cancels++; w.ctx.speechSynthesis.speaking = false; } });
      w.run('setVoice("speaking")');
      before.proc.port.onmessage({ data: new Float32Array(4096).fill(0.9) });
      if (how === "F8") w.doc("keydown", { key: "F8", repeat: false }); else w.key({ key: "m", ctrlKey: true });
      await sleep(40);
      assert.ok(cancels >= 1, how + " silences her");
      assert.ok(w.run("rec") && w.run("rec") !== before, how + " starts a new recording");
      assert.equal(w.log.openMics, 1);
      w.talk();
      assert.equal(w.run("rec.speech"), true, how + ": the person is heard at once");
      w.run("stopAll()");
    }
  },
  async "Maya does not talk over the person"() {
    const w = await open();
    const said = [];
    Object.assign(w.ctx.speechSynthesis, { getVoices: () => [{ localService: true, lang: "en-US", name: "v" }], speak: (u) => said.push(u) });
    w.ctx.speechSynthesis.onvoiceschanged();
    w.get("speak").checked = true;
    await mic(w); w.talk();
    w.run('speak("The earlier answer")');
    assert.equal(said.length, 0);
    assert.match(w.get("voice-caption").textContent, /earlier answer/, "it can still be read");
  },
  async "every microphone state has its own words"() {
    const w = world({ voice: true }, "?quick=1"); await sleep(80);
    const sent = hudOf(w);
    const seen = [];
    for (const s of ["listening", "transcribing", "speaking"]) { w.run('setVoice("' + s + '")'); await w.run("hudSync()"); seen.push([w.get("voice-state").textContent.split(" ")[0], sent.at(-1).phase]); }
    assert.deepEqual(seen, [["Listening", "listening"], ["Transcribing", "transcribing"], ["Speaking", "speaking"]]);
    w.run("stopAll(); shellCleanup()");
  },
  async "a missing, busy or unplugged microphone says what to do, in both windows, until it works"() {
    const w = world({ voice: true }, "?quick=1"); await sleep(80);
    w.run("stopAll()");
    const sent = hudOf(w), good = w.ctx.navigator.mediaDevices.getUserMedia;
    for (const [name, words] of [["NotFoundError", /^No microphone found.*plug/i], ["NotReadableError", /^Another app is using the microphone.*close/i], ["AbortError", /try again/i]]) {
      w.ctx.navigator.mediaDevices.getUserMedia = async () => { throw Object.assign(new Error("x"), { name }); };
      await mic(w);
      assert.match(w.get("voice-state").textContent, words);
      assert.equal(w.ctx.document.body.dataset.voice, "error");
      assert.equal(w.log.mic.at(-1).state, "error", "the other window is told");
      assert.equal(sent.at(-1).phase, "mic_error");
      assert.match(sent.at(-1).caption, words);
    }
    w.run('setVoice("idle")');
    assert.match(w.get("voice-state").textContent, /try again/i, "it is not wiped by the next change");
    let track;
    w.ctx.navigator.mediaDevices.getUserMedia = async () => { const m = await good(); track = m.getTracks()[0]; return { getTracks: () => [track] }; };
    await mic(w);
    assert.equal(w.ctx.document.body.dataset.voice, "listening", "working again");
    track.onended();
    assert.equal(w.log.openMics, 0);
    assert.equal(w.ctx.document.body.dataset.voice, "error");
    assert.match(w.get("voice-state").textContent, /unplugged|disconnected/i);
    w.get("mic-switch").L.click[0]();
    assert.notEqual(w.ctx.document.body.dataset.voice, "error", "muted is muted, not broken");
    // The other window got the microphone to work: this one no longer says it is broken.
    w.run('micSet(true); micFailed("No microphone found")');
    w.ctx.live({ on: true, state: "listening", window: "another", halts: 0, hold: 0 }); await sleep(20);
    assert.notEqual(w.ctx.document.body.dataset.voice, "error");
    w.run("shellCleanup()");
  },
  async "holding F8 survives a pause for breath and keeps what was pointed at"() {
    const w = await open();
    let heard = 0;
    w.setVoiceReply(() => { heard++; return w.json({ text: "open this" }); });
    w.setChatReply(() => sse([{ done: true, text: "ok" }]));
    w.doc("mousemove", { clientX: 5, clientY: 6 });
    w.doc("keydown", { key: "F8", repeat: false }); await sleep(40);
    w.talk();
    for (let i = 0; i < 40; i++) if (w.run("rec")) w.run("rec").proc.port.onmessage({ data: new Float32Array(4096) });
    await sleep(20);
    assert.equal(heard, 0, "three silent seconds do not end it while the key is down");
    w.doc("keyup", { key: "F8" }); await sleep(80);
    assert.equal(heard, 1);
    assert.match(w.log.chats[0].message, /^\[Pointed at \(5, 6\) on /);
    // Held and let go without a word: nothing is sent.
    w.doc("keydown", { key: "F8", repeat: false }); await sleep(40);
    for (let i = 0; i < 6; i++) w.run("rec").proc.port.onmessage({ data: new Float32Array(4096) });
    w.doc("keyup", { key: "F8" }); await sleep(40);
    assert.equal(heard, 1);
    assert.equal(w.log.openMics, 0);
    assert.equal(w.ctx.document.body.dataset.voice, "idle");
  },
  async "F8 held in another app listens here with what it points at there"() {
    const w = await open();
    const live = async (e, ms = 30) => { w.ctx.live({ on: true, state: "idle", window: "", halts: 0, hold: 0, ...e }); await sleep(ms); };
    let point = { x: 900, y: 40, window: "Report] now.docx - Word", control: "" };
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/mic" && JSON.parse(o.body).point) { w.log.mic.push(JSON.parse(o.body)); const p = point; point = null; return w.json({ point: p }); }
      return plain(url, o);
    };
    w.setVoiceReply(() => w.json({ text: "read this" }));
    w.setChatReply(() => sse([{ done: true, text: "ok" }]));
    await live({});
    await live({ hold: 1 }, 200);
    assert.equal(w.log.openMics, 1);
    assert.ok(w.log.mic.some((m) => m.point && m.window));
    w.talk();
    await live({ hold: 1, state: "listening", window: w.run("WINDOW") });
    assert.equal(w.log.openMics, 1);
    await live({}, 100);
    assert.equal(w.log.openMics, 0, "letting go there ends it here");
    // A "]" in a window's title must not end the mark: the rest of the title would be read as the command.
    assert.match(w.log.chats[0].message, /^\[Pointed at \(900, 40\) on Report[^\]]*Word\] read this$/);
    await live({ hold: 2 }, 200);
    assert.equal(w.log.openMics, 0, "another window took it");
  },
  async "news that comes in while F8 is held in this window does not let go of it"() {
    const w = await open();
    w.ctx.live({ on: true, state: "idle", window: "", halts: 0, hold: 0 }); await sleep(20);
    w.doc("keydown", { key: "F8", repeat: false }); await sleep(40);
    w.ctx.live({ on: true, state: "listening", window: w.run("WINDOW"), halts: 0, hold: 0 }); await sleep(20);
    assert.equal(w.log.openMics, 1);
    assert.equal(w.run("f8Held"), true);
  },
  async "words after the wake word are sent once, like any spoken message"() {
    for (const search of ["?quick=1", ""]) {
      const w = world({ wake: true }, search); await sleep(50);
      assert.equal(w.log.openMics, 0, "the wake word listens instead of an open microphone");
      const hud = hudOf(w);
      let words = { text: "open calculator", language: "english", brake: null, desk: null }, asked = 0;
      const plain = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => {
        if (url === "/api/mic" && JSON.parse(o.body).wake) { asked++; assert.equal(JSON.parse(o.body).wake, 7); const h = words; words = null; return w.json({ heard: h }); }
        return plain(url, o);
      };
      w.setChatReply(() => sse([{ done: true, text: "ok" }]));
      const live = async (wake, ms = 30) => { w.ctx.live({ on: true, state: "idle", window: "", halts: 0, hold: 0, wake: { word: "maya", why: null, heard: 0, ...wake } }); await sleep(ms); };
      await live({ state: "ready" });
      assert.match(w.get("voice-state").textContent, /Say .maya/);
      await live({ state: "listening" });
      assert.equal(w.get("voice-state").textContent, "Listening");
      assert.equal(w.log.openMics, 0);
      await live({ state: "thinking", heard: 7 }, 500);
      await live({ state: "thinking", heard: 7 }, 50);
      assert.equal(asked, 1);
      assert.deepEqual(w.log.chats.map((c) => c.message), ["open calculator"]);
      assert.ok(hud.length > 0, "the floating sign hears of it, also from the main window");
      await live({ state: "ready", heard: 0 });
      await live({ state: "thinking", heard: 9 }, 0);
      w.ctx.live({ on: false, state: "muted", window: "", halts: 1, hold: 0 }); await sleep(30);
      assert.equal(w.log.chats.length, 1, "switched off: nothing more is sent");
      w.get("logout").L.click[0](); await sleep(20);
    }
  },
  async "words after the wake word that did not arrive are asked for once more, never sent twice"() {
    const cases = [
      { name: "the first try fails", replies: ["fail", { heard: { text: "open calculator" } }], chats: 1, note: null },
      { name: "the words are gone", replies: ["fail", { heard: null }], chats: 0, note: /say it again/ },
      { name: "Maya can't be reached", replies: ["fail", "fail"], chats: 0, note: /say it again/ },
      { name: "another window has them", replies: [{ heard: null }], chats: 0, note: null },
      { name: "stopped while they were fetched", replies: [{ heard: { text: "open calculator" }, stop: true }], chats: 0, note: null, sign: true },
    ];
    for (const c of cases) {
      const w = world({ wake: true }); await sleep(50);
      const hud = hudOf(w), plain = w.ctx.fetch, left = c.replies.slice();
      w.ctx.fetch = async (url, o) => {
        if (url !== "/api/mic" || !JSON.parse(o.body).wake) return plain(url, o);
        assert.ok(left.length, c.name + ": asked too often");
        const r = left.shift();
        if (r === "fail") throw new TypeError("network");
        if (r.stop) w.run("stopAll()");
        return w.json(r);
      };
      w.setChatReply(() => sse([{ done: true, text: "ok" }]));
      const live = (heard) => w.ctx.live({ on: true, state: "idle", window: "", halts: 0, hold: 0, wake: { state: "thinking", word: "maya", why: null, heard } });
      live(0); await sleep(30);
      live(7); await sleep(1100);
      assert.equal(w.log.chats.length, c.chats, c.name);
      assert.equal(left.length, 0, c.name);
      if (c.note) assert.match(w.get("voice-state").textContent, c.note, c.name);
      else assert.doesNotMatch(w.get("voice-state").textContent, /say it again/, c.name);
      // The sign must not stay on "Thinking"; and a window that got nothing must not talk over the one that did.
      if (!c.chats) assert.deepEqual(hud.map((h) => h.phase), c.sign ? ["ready"] : [], c.name);
    }
  },
  async "a card that a newer request replaced no longer keeps the wake word quiet"() {
    for (const wake of [true, false]) {
      const w = world({ wake }); await sleep(50);
      const declined = [], plain = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => { if (url === "/api/desktop/decide") { declined.push(JSON.parse(o.body)); return w.json({ status: "declined", message: "" }); } return plain(url, o); };
      w.run("pendingCards.add({ d: { proposal: 'p1', summary: 's' }, settle() { pendingCards.delete(this); } })");
      w.run("supersedeCards()"); await sleep(20);
      assert.deepEqual(declined, wake ? [{ proposal: "p1", allow: false }] : []);
    }
  },
  async "Maya tells the wake word when she speaks and when she is done"() {
    const w = world({ wake: true }); await sleep(50);
    const said = [];
    w.ctx.speechSynthesis.speak = (u) => said.push(u);
    w.ctx.SpeechSynthesisUtterance = class {};
    w.run("localVoice = { name: 'x', lang: 'en-US', localService: true }"); w.get("speak").checked = true;
    const told = () => w.log.mic.filter((m) => "speaking" in m).map((m) => m.speaking);
    w.run("speak('First answer.')"); w.run("speak('Second answer.')"); await sleep(10);
    said[0].onend(); await sleep(500);
    assert.ok(told().every((s) => s === true), "the first one was replaced: she still speaks");
    said[1].onend(); await sleep(500);
    assert.equal(told().at(-1), false);
  },
  async "the wake word is set in Settings and its problem is shown there"() {
    const w = await open(), sent = [], plain = w.ctx.fetch;
    let reply = { on: false, word: "maya", threshold: 0.5, model: null, state: "off", why: null };
    w.ctx.fetch = async (url, o) => {
      if (url !== "/api/wake") return plain(url, o);
      if (o.method === "POST") { sent.push(JSON.parse(o.body)); reply = { ...reply, ...sent.at(-1), state: "error", why: "The wake word needs openwakeword" }; }
      return w.json(reply);
    };
    await w.run("loadWake()");
    assert.equal(w.get("wake-form").hidden, false);
    assert.equal(w.get("wake-sensitivity").value, 50);
    w.get("wake-on").checked = true; w.get("wake-sensitivity").value = "70"; w.get("wake-model").value = "C:\\m\\maya.onnx";
    w.get("wake-form").L.submit[0]({ preventDefault() {} }); await sleep(30);
    assert.deepEqual(sent, [{ on: true, word: "maya", threshold: 0.3, model: "C:\\m\\maya.onnx" }]);
    assert.match(w.get("wake-status").textContent, /openwakeword/);
  },
  async "with an online model the name of the window pointed at stays here"() {
    const w = await open();
    w.get("chat-cloud").checked = true;
    w.setVoiceReply(() => w.json({ text: "explain this" }));
    w.setChatReply(() => sse([{ done: true, text: "ok" }]));
    w.doc("keydown", { key: "F8", repeat: false }); await sleep(40); w.talk();
    w.doc("keyup", { key: "F8" }); await sleep(60);
    assert.equal(w.log.chats[0].message, "explain this");
  },
  async "a spoken stop or pause goes to the brake, not to the model"() {
    const say = async (w, reply) => { w.setVoiceReply(() => w.json(reply)); await mic(w); w.talk(); await mic(w); await sleep(60); };
    const busy = async () => { const w = await open(); w.setChatReply((c) => endless(c)); w.get("chat-input").value = "long"; w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40); return w; };
    let w = await busy();
    await say(w, { text: "Stop.", brake: "stop", desk: false });
    assert.ok(w.log.chats[0].signal.aborted, "the running answer ends");
    assert.equal(w.log.chats.length, 1, "and the word is not a new question");
    // Pause: the task's own stream stays, because its card says what happens next.
    w = await busy();
    await say(w, { text: "Pause", brake: "pause", desk: true });
    assert.ok(!w.log.chats[0].signal.aborted);
    assert.equal(w.log.chats.length, 1);
    w.run("stopAll()");
    // The task runs in the other window.
    w = await open();
    await say(w, { text: "Stop", brake: "stop", desk: true });
    assert.equal(w.log.chats.length, 0);
    // A paused task is let go.
    w = await open(); w.run("pausedHud = true");
    await say(w, { text: "Cancel", brake: "stop", desk: false });
    assert.ok(w.log.fetches.includes("/api/control/forget"));
    assert.equal(w.run("pausedHud"), false);
    // With nothing running it is an ordinary word.
    w = await open(); w.setChatReply(() => sse([{ done: true, text: "ok" }]));
    await say(w, { text: "Stop", brake: "stop", desk: false });
    assert.equal(w.log.chats.length, 1);
  },
  async "Guide mode is switched here, follows the other window, and its card says nothing was pressed"() {
    const w = await open({ local_files: true });
    const b = w.get("guide-switch"), sent = [];
    const plain = w.ctx.fetch;
    let refuse = false;
    w.ctx.fetch = async (url, o) => {
      if (url !== "/api/desktop/mode") return plain(url, o);
      sent.push(JSON.parse(o.body));
      return refuse ? w.json({ error: "Not here" }, 403) : w.json(sent.at(-1));
    };
    assert.equal(b.hidden, false);
    await b.L.click[0]();
    assert.deepEqual(sent, [{ guide: true }]);
    assert.equal(b.getAttribute("aria-pressed"), "true");
    w.ctx.live({ on: true, state: "idle", window: "", halts: 0, hold: 0, guide: false }); await sleep(20);
    assert.equal(b.getAttribute("aria-pressed"), "false");
    refuse = true;
    await b.L.click[0]();
    assert.equal(b.getAttribute("aria-pressed"), "false", "a refused switch does not look switched");
    assert.match(w.run("CONTROL_STATE_LABEL.guide"), /nothing was (pressed|clicked)/i);
    assert.equal((await open()).get("guide-switch").hidden, true, "only on the laptop Maya runs on");
  },
  async "a task paused from the pill does not say the person took control"() {
    for (const [cause, title] of [["user_paused", "Paused"], ["user_takeover", "Paused \u00b7 You took control"]]) {
      const w = await open(), plain = w.ctx.fetch;
      w.ctx.fetch = async (url, o) => (url === "/api/control" ? sse([{ done: true, status: "paused", cause, text: "Paused.", can_continue: true }]) : plain(url, o));
      const bot = w.ctx.document.createElement("div");
      await w.run("runControl")(bot, "p");
      assert.equal(all(bot).find((e) => e.className === "control-title").textContent, title);
    }
  },
  async "SkyDive control card keeps continuous step numbering on resume"() {
    const w = await open({ features: ["chat"] });
    const plain = w.ctx.fetch;
    w.ctx.fetch = async (url, o) => {
      if (url === "/api/dispatch") return w.json({ jobs: [], goals: [], chat: [], problems: [], desktop: { proposal: "p2", summary: "Carry on from step 16", expires_in: 60 } });
      if (url === "/api/desktop/decide") return w.json({ status: "allowed", control: true, message: "Working" });
      if (url === "/api/control") {
        return sse([
          { step_offset: 15, max_steps: 55 },
          { step: 16, thought: "Keep going", did: "Clicked Search" },
          { done: true, status: "done", text: "Finished.", can_continue: false },
        ]);
      }
      return plain(url, o);
    };
    const btn = (name) => all(w.get("chat-log")).filter((e) => e.textContent === name && e.L && e.L.click).at(-1);
    w.get("chat-input").value = "continue";
    w.get("chat-form").L.submit[0]({ preventDefault() {} }); await sleep(40);
    btn("Allow once").L.click[0]({ isTrusted: true }); await sleep(80);
    const bot = w.get("chat-log").children.at(-1);
    const counter = all(bot).find((e) => /control-counter/.test(e.className || ""));
    assert.equal(counter.textContent, "Step 16 of 55");
  },
  async "the history says a file change is done, not that it was allowed"() {
    const w = await open(), plain = w.ctx.fetch;
    const actions = [{ unix_time: 1, proposal: "files", summary: "My files: added a.md", status: "done" }, { unix_time: 1, proposal: "p1", summary: "Open Notepad", status: "done" }];
    w.ctx.fetch = async (url, o) => (url === "/api/actions" ? w.json({ actions }) : plain(url, o));
    await w.run("loadActions")();
    actions.push({ unix_time: 1, proposal: "files", user: "ravi", summary: "Team files: added b.md", status: "done" }, { unix_time: 1, proposal: "files", user: "mina", summary: "Team files: added b.md", status: "done" }, { unix_time: 1, proposal: "files", summary: "Team files: marked b.md confidential", status: "failed" });
    await w.run("loadActions")();
    const [file, app, ravi, mina, failed] = w.get("actions-list").children.map((c) => c.textContent);
    assert(ravi.includes("Done · ravi · Team files: added b.md") && mina.includes("Done · mina · "), "whose change it was: " + ravi + " / " + mina);
    assert(failed.includes("Failed · Team files: marked"), failed);
    assert(file.includes("Done · My files: added a.md") && app.includes("Allowed · Open Notepad"), file + " / " + app);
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

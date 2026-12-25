"use strict";
// Maya App client. Model and user text is always inserted with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("maya_token");
// The small always-on-top "Ask Maya" window (Ctrl+Shift+Space): the same app, chat only. The
// desktop shell finds that window by this exact title.
const QUICK = new URLSearchParams(location.search).has("quick");
if (QUICK) { document.documentElement.classList.add("quick"); document.title = "Ask Maya"; }
// Esc stops whatever Maya is doing; rebuilt by each initShell so it sees the current state.
let stopAll = () => false;
// The desktop app's see-through status pill mirrors the "Ask Maya" window (rebuilt per initShell).
let hudSync = async () => {};
let hudTimer = null;
let me = null;
let pendingUnsent = null; // In-memory only: restores unsent chat input for the same user after 401 re-login.

const VIEWS = {
  chat: { label: "Chat", view: "chat" },
  goals: { label: "Agent space", view: "goals" },
  drive: { label: "Files", view: "drive" },
  code: { label: "Code", view: "code" },
  canvas: { label: "Canvas", view: "canvas" },
  ide: { label: "Code", view: "code" },
  hub: { label: "Team", view: "hub" },
  agents: { label: "Agent team", view: "agents" },
  models: { label: "Models", view: "models" },
  settings: { label: "Settings", view: "settings" },
  setup: { label: "Set up Maya", view: "setup" },
};

// ---------- helpers ----------

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function auth(extra) {
  return Object.assign({ Authorization: "Bearer " + token }, extra || {});
}

const UNREACHABLE = "Can't reach Maya. Check that it is still running, then try again.";
async function api(method, url, body) {
  const opts = { method, headers: auth({ "Content-Type": "application/json" }) };
  if (body !== undefined) opts.body = JSON.stringify(body);
  let res;
  // Never throws: a button must say what went wrong, not stay on "Opening…" for ever.
  try { res = await fetch(url, opts); } catch (_) { return { ok: false, status: 0, data: { error: UNREACHABLE } }; }
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && url !== "/api/login" && url !== "/api/setup") signedOut("Your session ended. Sign in again.");
  return { ok: res.ok, status: res.status, data };
}

// A request answered with server-sent events. Returns { completed, aborted, error }.
async function stream(url, body, onEvent, signal, method = "POST") {
  let completed = false;
  let streamError = null;
  try {
    const res = await fetch(url, {
      method,
      headers: auth({ "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (res.status === 401) { signedOut("Your session ended. Sign in again."); return { completed: false, aborted: false, error: "unauthorized" }; }
    if (!(res.headers.get("content-type") || "").includes("event-stream")) {
      const j = await res.json().catch(() => ({ error: res.statusText }));
      const msg = j.error || res.statusText || "Request failed";
      onEvent({ error: msg });
      return { completed: true, aborted: false, error: msg };
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i);
        buf = buf.slice(i + 2);
        if (chunk.startsWith("data: ")) {
          try {
            const ev = JSON.parse(chunk.slice(6));
            if (ev.done || ev.error) completed = true;
            if (ev.error) streamError = ev.error;
            // An answer is complete before the server has finished tidying up after it.
            if (onEvent(ev) === "end") {
              if (reader.cancel) reader.cancel().catch(() => {});
              return { completed, aborted: false, error: streamError };
            }
          } catch (_) { /* skip a malformed event */ }
        }
      }
    }
    return { completed, aborted: false, error: streamError };
  } catch (err) {
    if (err && err.name === "AbortError") {
      return { completed: false, aborted: true, error: null };
    }
    return { completed: false, aborted: false, error: (err && err.message) || "Connection lost" };
  }
}

function traceClass(line) {
  if (/anger|angry|disappoint|reject|dismissed/i.test(line)) return "anger";
  if (/apprecia|praise|innovative|well done/i.test(line)) return "praise";
  return "";
}

// Agents in `names`, the active one pulsing, finished ones ticked; an unknown active name is appended.
function renderAgentList(ul, names, active, done) {
  const all = active && !names.includes(active) ? [...names, active] : names;
  ul.replaceChildren(...all.map((n) => el("li", n, n === active ? "active" : done.has(n) ? "done" : "")));
}

// Team-log lines as the user sees them: internal scoring is dropped, rule codes become words.
function userLine(line) {
  if (/^\[(LEADERBOARD|RANKS)\b/.test(line)) return null;
  return line.replace(/\s*\(G-3( irreversible step)?\)/g, "").replace(/--approve not provided/g, "needs a person's approval");
}
function cleanEvent(ev) {
  if (ev.trace) { const t = userLine(ev.trace); if (t === null) delete ev.trace; else ev.trace = t; }
  return ev;
}
console.assert(userLine("[LEADERBOARD] a 3") === null && userLine("refused: --approve not provided (G-3)") === "refused: needs a person's approval", "userLine");

// What is worth saying aloud: the first one or two sentences, without code or markdown.
function brief(text) {
  const plain = String(text).replace(/```[\s\S]*?```/g, " ").replace(/^\s*([-*•]|\d+\.)\s+/gm, "").replace(/[#*_`>|]+/g, " ").replace(/\s+/g, " ").trim();
  const sentences = plain.match(/[^.!?]+[.!?]+/g) || [plain];
  return sentences.slice(0, 2).join("").trim().slice(0, 240);
}
console.assert(brief("Hi there. Second one! Third.") === "Hi there. Second one!", "brief");
console.assert(brief("- **Step** one\n```py\nx\n```\nDone.") === "Step one Done.", "brief markdown");

function showDialog({ title, message, showInput, initial, okLabel, showCancel }) {
  return new Promise((resolve) => {
    const dlg = $("modal-dialog");
    const prevFocus = document.activeElement;
    $("modal-title").textContent = title || "";
    $("modal-msg").textContent = message || "";
    $("modal-msg").hidden = !message;
    $("modal-input").hidden = !showInput;
    $("modal-input").value = initial || "";
    $("modal-ok").textContent = okLabel || "OK";
    $("modal-cancel").hidden = !showCancel;

    const cleanup = (val) => {
      dlg.removeEventListener("cancel", onCancel);
      dlg.removeEventListener("keydown", onKey);
      $("modal-form").removeEventListener("submit", onSubmit);
      $("modal-cancel").removeEventListener("click", onCancel);
      if (dlg.open) dlg.close();
      if (prevFocus && typeof prevFocus.focus === "function") prevFocus.focus({ preventScroll: true });
      resolve(val);
    };
    const onSubmit = (ev) => {
      ev.preventDefault();
      cleanup(showInput ? $("modal-input").value : true);
    };
    const onCancel = (ev) => {
      if (ev) ev.preventDefault();
      cleanup(showInput ? null : false);
    };
    const onKey = (ev) => {
      if (ev.key === "Escape") { ev.preventDefault(); onCancel(); return; }
      if (ev.key === "Tab") {
        const focusables = [...dlg.querySelectorAll("input:not([hidden]), button:not([hidden])")];
        if (!focusables.length) return;
        const idx = focusables.indexOf(document.activeElement);
        const next = ev.shiftKey ? (idx <= 0 ? focusables.length - 1 : idx - 1) : (idx === focusables.length - 1 ? 0 : idx + 1);
        ev.preventDefault();
        focusables[next].focus();
      }
    };
    $("modal-form").addEventListener("submit", onSubmit);
    $("modal-cancel").addEventListener("click", onCancel);
    dlg.addEventListener("cancel", onCancel);
    dlg.addEventListener("keydown", onKey);
    dlg.showModal();
    (showInput ? $("modal-input") : $("modal-ok")).focus();
  });
}
const askModal = (title, initial, message) => showDialog({ title, message, showInput: true, initial, okLabel: "OK", showCancel: true });
const confirmModal = (message, title) => showDialog({ title: title || "Confirm", message, showInput: false, okLabel: "OK", showCancel: true });
const alertModal = (message, title) => showDialog({ title: title || "Notice", message, showInput: false, okLabel: "OK", showCancel: false });

// ---------- sign in / out ----------

$("setup-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("setup-error").textContent = "";
  const r = await api("POST", "/api/setup", {
    name: $("setup-name").value,
    password: $("setup-pass").value,
    kind: $("setup-kind").value,
  });
  $("setup-pass").value = "";
  if (!r.ok) { $("setup-error").textContent = r.data.error || "Could not create account"; return; }
  $("setup-form").hidden = true;
  $("login-form").hidden = false;
  await signedIn(r.data);
});

$("login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("login-error").textContent = "";
  const r = await api("POST", "/api/login", { name: $("login-name").value, password: $("login-pass").value });
  $("login-pass").value = "";
  if (!r.ok) { $("login-error").textContent = r.data.error || "Sign-in failed"; return; }
  await signedIn(r.data);
});

// The password or passkey was accepted: either a session, or the emailed-code step first.
let otpTicket = null;
let resendTimer = null;
let freshSignIn = false; // the spoken greeting follows a sign-in, not a page reload
async function signedIn(data) {
  if (data.otp_required) { showOtp(data); return; }
  token = data.token;
  sessionStorage.setItem("maya_token", token);
  freshSignIn = true;
  $("otp-form").hidden = true;
  $("login-form").hidden = false;
  await enter();
}

function showOtp(data) {
  otpTicket = data.ticket;
  $("otp-to").textContent = data.to;
  $("otp-error").textContent = "";
  $("otp-code").value = "";
  $("login-form").hidden = true;
  $("otp-form").hidden = false;
  $("otp-code").focus();
  resendCooldown(60);
}

function resendCooldown(secs) {
  clearInterval(resendTimer);
  const b = $("otp-resend");
  const tick = () => {
    b.disabled = secs > 0;
    b.textContent = secs > 0 ? "Send a new code (" + secs + " s)" : "Send a new code";
    if (secs-- <= 0) clearInterval(resendTimer);
  };
  tick();
  resendTimer = setInterval(tick, 1000);
}

$("otp-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/login/otp", { ticket: otpTicket, code: $("otp-code").value.trim() });
  if (!r.ok) {
    $("otp-error").textContent = r.data.error || "That code did not work";
    $("otp-code").select();
    if (/expired|Sign in again/.test(r.data.error || "")) setTimeout(otpBack, 2500);
    return;
  }
  otpTicket = null;
  await signedIn(r.data);
});
$("otp-code").addEventListener("input", () => {
  const v = $("otp-code").value.replace(/\D/g, "").slice(0, 6);
  $("otp-code").value = v;
  if (v.length === 6) $("otp-form").requestSubmit();
});
$("otp-resend").addEventListener("click", async () => {
  const r = await api("POST", "/api/login/otp/resend", { ticket: otpTicket });
  $("otp-error").textContent = r.ok ? "A new code is on its way to " + r.data.to + "." : (r.data.error || "Could not send a new code");
  if (r.ok) resendCooldown(60);
});
function otpBack() {
  otpTicket = null;
  clearInterval(resendTimer);
  $("otp-form").hidden = true;
  $("login-form").hidden = false;
  $("login-pass").focus();
}
$("otp-back").addEventListener("click", otpBack);

const INITIAL_SHELL_HTML = $("shell").innerHTML;
let shellEnter = null;
let shellCleanup = null;

function signedOut(reason) {
  token = null;
  me = null;
  sessionStorage.removeItem("maya_token");
  if (shellCleanup) shellCleanup();
  $("shell").innerHTML = INITIAL_SHELL_HTML;
  initShell();
  $("shell").hidden = true;
  $("who").hidden = true;
  $("login").hidden = false;
  $("login-error").textContent = reason || "";
}

async function enter() {
  if (shellEnter) return shellEnter();
}

function initShell() {
  // Listeners on the page itself belong to this shell only; signing out removes them with it.
  const bound = new AbortController();
  $("logout").addEventListener("click", async () => {
    await api("POST", "/api/logout").catch(() => {});
    pendingUnsent = null;
    signedOut();
  });

  async function switchAccount() {
    await api("POST", "/api/logout").catch(() => {});
    pendingUnsent = null;
    signedOut("Sign in to another account.");
  }
  $("account-switch").addEventListener("click", switchAccount);
  $("settings-switch").addEventListener("click", switchAccount);
  $("settings-btn").addEventListener("click", () => show("settings"));

  function syncChatEmpty() {
    $("view-chat").classList.toggle("is-empty", $("chat-log").children.length === 0);
  }

  function showAbilities() {
    $("code-tests").disabled = !me.python;
    // The microphone stays visible without a speech model: pressing it says what is missing.
    document.querySelectorAll(".orb").forEach((o) => { o.title = me.voice ? "Talk (Ctrl+M)" : "Talking is not set up yet. Click to see how."; });
    $("converse-wrap").hidden = !me.voice;
    // Only Maya's own window has the shortcut, not a browser tab.
    $("ask-hint").hidden = QUICK || !(window.chrome && window.chrome.webview);
    drawOrbs();
  }

  async function enter() {
  const r = await api("GET", "/api/me");
  if (!r.ok) return;
  me = r.data;
  $("login").hidden = true;
  $("shell").hidden = false;
  $("who").hidden = false;
  $("who-name").textContent = me.name;
  $("account-switch").textContent = me.kind + " ▾";
  $("settings-who").textContent = me.name + " · " + (me.kind === "office" ? "Office" : "Personal") + (me.admin ? " (administrator)" : "");
  document.body.dataset.kind = me.kind;
  const hour = new Date().getHours();
  $("greet").textContent = (hour < 12 ? "Good morning, " : hour < 18 ? "Good afternoon, " : "Good evening, ") + me.name + ".";
  buildNav();
  document.querySelectorAll(".personal-only").forEach((e) => { e.hidden = me.kind !== "personal"; });
  $("chat-cloud-wrap").hidden = !(me.run_mode === "hybrid" && me.cloud);
  $("details-send").hidden = $("chat-cloud-wrap").hidden;
  showAbilities();
  $("people-form").hidden = !me.admin;
  $("chat-pic").hidden = !me.pictures;
  document.querySelectorAll(".office-only").forEach((e) => { e.hidden = me.kind !== "office"; });
  micOn = me.mic !== false;
  syncMicSwitch();
  micLive();
  $("see-screen").hidden = !(QUICK && me.local_files);
  setStatusLine();
  $("insp-route").replaceChildren(...me.models.map((m) => el("li", m)));
  setupPasskeyCard();
  $("style-folder").hidden = $("style-folder-label").hidden = !me.local_files;
  $("ide-root-folder").hidden = !me.local_files;
  setupVoices();
  showFlag(me.flagged);
  showGpu(me.gpu_error);
  syncChatEmpty();
  loadAgents();
  const first = !QUICK && me.first_run;
  show(QUICK ? "chat" : first ? "setup" : me.features[0]);
  if (freshSignIn && !QUICK && !first) greetAloud();
  freshSignIn = false;
  if (QUICK) {
    // Voice first, like a desktop companion: answers are spoken and Maya listens right away.
    $("greet").textContent = "Ask me anything.";
    $("chat-input").focus();
    clearInterval(hudTimer);
    hudTimer = setInterval(() => hudSync(), 600);
    if (me.voice) {
      if (!$("speak").disabled) $("speak").checked = true;
      $("converse").checked = true;
      startListening();
    }
  }
  if (pendingUnsent) {
    const saved = pendingUnsent;
    pendingUnsent = null;
    if (saved.user === me.name) {
      show("chat");
      const box = $("chat-input");
      box.value = saved.text;
      box.focus();
    }
  }
  loadChatHistory();
  refreshJobs();
}

// Status line: where the work runs and what it waits for. Never a model name or speed.
function setStatusLine(ahead) {
  $("route-pill").textContent = pendingCards.size ? "Waiting for your OK" : ahead ? "Waiting, " + ahead + " ahead" : "On this laptop";
}

function showFlag(reason) {
  $("flag").hidden = !reason;
  $("flag").textContent = reason ? "This session is flagged and can no longer send anything outside this laptop: " + reason : "";
}

async function recheckFlag() {
  const m = await api("GET", "/api/me");
  if (m.ok) showFlag(m.data.flagged);
}

// Answers on the processor are many times slower, so say why instead of looking broken.
function showGpu(reason) {
  $("gpu-banner").hidden = !reason;
  $("gpu-reason").textContent = reason ? "Answers come from the processor, so they are slow. " + reason : "";
  // --cpu was a choice, not a fault; in the office only an administrator may reload the model.
  $("gpu-retry").hidden = !reason || /--cpu/.test(reason) || (me && me.kind === "office" && !me.admin);
}

$("gpu-retry").addEventListener("click", async () => {
  const b = $("gpu-retry");
  b.disabled = true;
  b.textContent = "Loading the model on the graphics card…";
  const r = await api("POST", "/api/engine/retry-gpu").catch(() => ({ ok: false, data: {} }));
  b.disabled = false;
  b.textContent = "Try the graphics card again";
  if (r.ok) return showGpu(null);
  $("gpu-reason").textContent = "Still on the processor. " + (r.data.error || "Maya couldn't reach the graphics card.");
});

// ---------- navigation ----------

let current = null;
let goalsLabel = null;

// Goals that ran on a bigger model while nobody looked.
const markReady = (n) => { if (goalsLabel) goalsLabel.textContent = VIEWS.goals.label + (n ? " (" + n + " ready)" : ""); };

function buildNav() {
  const nav = $("nav");
  nav.replaceChildren(...me.features.map((f, i) => {
    const b = el("button");
    b.type = "button";
    b.dataset.feature = f;
    const label = el("span", VIEWS[f].label);
    if (f === "goals") goalsLabel = label;
    b.append(label);
    if (i < 9) b.title = VIEWS[f].label + " (Alt+" + (i + 1) + ")";
    b.addEventListener("click", () => show(f));
    return b;
  }));
  markReady(me.ready_goals);
}

function show(feature) {
  current = feature;
  const view = VIEWS[feature].view;
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== "view-" + view; });
  document.querySelectorAll("#nav button").forEach((b) => {
    const navMatch = b.dataset.feature === feature || (feature === "agents" && b.dataset.feature === "hub");
    if (navMatch) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  $("view-title").textContent = $("view-" + view).dataset.title;
  if (view === "code") ideInit();
  if (view === "drive") loadDrive();
  if (view === "goals") { loadGoals(); loadAgents(); if (goalId) openGoal(goalId); }
  else stopLive();
  if (view === "code" || (view === "settings" && me.kind === "personal")) loadProfile();
  if (view === "hub") {
    loadChannels();
    requestAnimationFrame(() => { const ml = $("message-list"); if (ml) ml.scrollTop = ml.scrollHeight; });
  }
  if (view === "settings" && me.kind === "office") loadOrg();
  if (view === "settings") { loadActions(); loadGrants(); loadConnect(); }
  if (view === "models") { loadModels(); watchDownload(); }
  if (view === "settings" || view === "setup") {
    $(view === "setup" ? "pc-key-slot" : "mode-key-slot").append($("key-box"));
    $(view === "setup" ? "pc-slot" : "settings-pc-slot").append($("pc-box"));
    loadComputer();
    loadRunMode();
  }
  if (view === "settings") loadHardware();
  if (view === "settings") loadTaste();
  if (view === "settings" && me.admin) loadPeople();
  if (document.documentElement.getAttribute("data-rail") === "overlay") {
    setRailMode("closed");
  }
  $("main").focus({ preventScroll: true });
}

document.addEventListener("keydown", (e) => {
  if (!me) return;
  if (e.altKey && /^[1-9]$/.test(e.key)) {
    const f = me.features[Number(e.key) - 1];
    if (f) { e.preventDefault(); show(f); }
  } else if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown") && current === "chat") {
    const ticks = [...$("prompt-nav").querySelectorAll("button")];
    if (!ticks.length) return;
    e.preventDefault();
    const at = ticks.findIndex((b) => b.getAttribute("aria-current") === "true");
    const up = e.key === "ArrowUp";
    const next = at < 0 ? (up ? ticks.length - 1 : 0) : Math.max(0, Math.min(ticks.length - 1, at + (up ? -1 : 1)));
    ticks[next].click();
  } else if (e.ctrlKey && e.key.toLowerCase() === "k") {
    e.preventDefault();
    newTask();
  } else if (e.ctrlKey && e.key.toLowerCase() === "m") {
    e.preventDefault();
    toggleMic();
  } else if (e.ctrlKey && e.key.toLowerCase() === "b") {
    e.preventDefault();
    toggleRail();
  } else if (e.ctrlKey && e.key.toLowerCase() === "i") {
    e.preventDefault();
    toggleInspector();
  } else if (e.key === "Escape") {
    // One Esc takes over: the reply, the voice and any computer action waiting for an OK all stop.
    // With nothing to stop, Esc folds the "Ask Maya" window (a dialog's own Esc does not).
    if (!stopAll() && QUICK && !e.defaultPrevented) hudSync(true);
  }
}, { signal: bound.signal });

async function newTask() {
  if (!me) return;
  if (chatAbort) { chatAbort.abort(); }
  const r = await api("POST", "/api/chat/reset").catch(() => ({ ok: false, data: { error: "Could not start a new chat" } }));
  if (!r.ok) {
    $("reset-error").textContent = (r.data && r.data.error) || "Could not start a new chat";
    $("reset-error").hidden = false;
    return;
  }
  $("reset-error").hidden = true;
  $("chat-log").replaceChildren();
  $("prompt-nav").replaceChildren();
  $("prompt-nav").hidden = true;
  syncChatEmpty();
  show("chat");
  $("chat-input").focus();
}
$("new-task").addEventListener("click", newTask);

// Enter sends, Shift+Enter adds a line; blocked while a reply is running.
document.querySelectorAll(".prompt-bar textarea").forEach((t) => {
  t.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (t.form && t.form.dataset.busy === "1") return;
      t.form.requestSubmit();
    }
  });
  t.addEventListener("input", () => { t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 200) + "px"; });
});

// ---------- rail and inspector ----------

function setRailMode(mode) {
  document.documentElement.setAttribute("data-rail", mode);
  const open = mode === "open" || mode === "overlay";
  $("shell").classList.toggle("collapsed", !open);
  $("rail-toggle").setAttribute("aria-expanded", String(open));
  $("rail-open").setAttribute("aria-expanded", String(open));
}

function toggleRail() {
  const narrow = window.matchMedia && window.matchMedia("(max-width: 860px)").matches;
  const cur = document.documentElement.getAttribute("data-rail") || (narrow ? "closed" : "open");
  let next;
  if (narrow) {
    next = cur === "overlay" ? "closed" : "overlay";
  } else {
    next = cur === "open" ? "closed" : "open";
    try { localStorage.setItem("maya_rail", next); } catch (_) {}
  }
  setRailMode(next);
  // Keep focus on a visible control: the hidden rail leaves the tab order.
  if (!$("shell").hidden) (next === "closed" ? $("rail-open") : $("rail-toggle")).focus({ preventScroll: true });
}
$("rail-toggle").addEventListener("click", toggleRail);
$("rail-open").addEventListener("click", toggleRail);
setRailMode(document.documentElement.getAttribute("data-rail") || "open");

function closeOverlayRail(returnFocus) {
  if (document.documentElement.getAttribute("data-rail") !== "overlay") return false;
  setRailMode("closed");
  if (returnFocus && !$("shell").hidden) $("rail-open").focus({ preventScroll: true });
  return true;
}

{
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && closeOverlayRail(true)) e.stopPropagation();
  }, { signal: bound.signal });
  document.addEventListener("click", (e) => {
    if (document.documentElement.getAttribute("data-rail") !== "overlay") return;
    const t = e.target;
    if ($("rail").contains(t) || $("rail-open").contains(t)) return;
    closeOverlayRail(true);
  }, { signal: bound.signal });
  if (window.matchMedia) {
    const mq = window.matchMedia("(max-width: 860px)");
    const syncRailToWidth = (e) => {
      if (e.matches) {
        setRailMode("closed");
      } else {
        let saved = null;
        try { saved = localStorage.getItem("maya_rail"); } catch (_) {}
        setRailMode(saved === "closed" || saved === "collapsed" ? "closed" : "open");
      }
    };
    mq.addEventListener("change", syncRailToWidth, { signal: bound.signal });
  }
}

function toggleInspector() {
  const open = $("inspector").hidden;
  $("inspector").hidden = !open;
  $("inspector-toggle").setAttribute("aria-expanded", String(open));
  if (open) { refreshScrub(); loadOrgSummary(); }
}
$("inspector-toggle").addEventListener("click", toggleInspector);

function inspLog(line) {
  const log = $("insp-log");
  log.append(el("li", line, traceClass(line)));
  while (log.children.length > 40) log.firstChild.remove();
  log.scrollTop = log.scrollHeight;
}

async function loadOrgSummary() {
  if (!me || me.kind !== "office") return;
  const [n, v] = await Promise.all([api("GET", "/api/team-status"), api("GET", "/api/rules")]);
  if (!n.ok || !v.ok) return;
  const tense = n.data.conflicts.length;
  $("insp-org").textContent = n.data.agents + " agents tracked, " + (tense ? tense + " in conflict" : "no conflicts") + " · " +
    v.data.rules.length + " company rules, " + v.data.decisions.length + " human approvals logged.";
}

// Shows, without sending anything, how the current message would look after scrubbing.
let scrubTimer = null;
function refreshScrub() {
  clearTimeout(scrubTimer);
  scrubTimer = setTimeout(async () => {
    if ($("inspector").hidden || !me) return;
    const text = $("chat-input").value;
    if (!text.trim()) { $("insp-scrub").textContent = ""; $("insp-scrub-count").textContent = "Type a message to preview it."; return; }
    const r = await api("POST", "/api/scrub", { text });
    if (!r.ok) return;
    $("insp-scrub").textContent = r.data.text;
    $("insp-scrub-count").textContent = r.data.replaced ? r.data.replaced + " private item(s) replaced: " + [...new Set(r.data.kinds)].join(", ") : "Nothing private found.";
  }, 400);
}
$("chat-input").addEventListener("input", refreshScrub);

// ---------- jobs (background agents) ----------

const watched = new Map();   // id -> { next, handlers }
const progress = new Map();  // id -> model calls so far
const liveAgent = new Map(); // id -> the agent working right now
let lastJobs = [];
let jobsTimer = null;

async function startJob(body, handlers) {
  let r = await api("POST", "/api/jobs", body);
  if (r.status === 409 && r.data.waiting_admin) {
    const msg = r.data.error || "Waiting for an administrator";
    handlers && handlers.onEvent && handlers.onEvent({ error: msg, waiting_admin: true });
    refreshJobs();
    return null;
  }
  if (r.status === 409 && r.data.approval_needed) {
    const rule = r.data.approval_needed.title || "a company rule";
    if (!(await confirmModal("Company rule: " + rule + "\n\nApprove this task as " + me.name + "?"))) {
      handlers.onEvent && handlers.onEvent({ error: "Not approved" });
      return null;
    }
    r = await api("POST", "/api/jobs", Object.assign({}, body, { approved: true }));
  }
  if (!r.ok) {
    handlers.onEvent && handlers.onEvent({ error: r.data.error || ("Request failed (" + r.status + ")") });
    return null;
  }
  watch(r.data.job, handlers);
  refreshJobs();
  return r.data.job;
}

function watch(id, handlers) {
  if (watched.has(id)) return;
  watched.set(id, { next: 0, handlers: handlers || {} });
  poll(id);
}

async function poll(id) {
  const w = watched.get(id);
  if (!w || !token) return;
  const r = await api("GET", "/api/jobs/" + id + "?after=" + w.next);
  if (!r.ok) {
    if (r.status === 401 || r.status === 404) { watched.delete(id); return; }
    w.tries = (w.tries || 0) + 1;
    $("conn-banner").hidden = false;
    setTimeout(() => poll(id), Math.min(16000, 1000 * Math.pow(2, Math.min(w.tries, 4))));
    return;
  }
  w.tries = 0;
  $("conn-banner").hidden = true;
  w.next = r.data.next;
  for (const ev of r.data.events.map(cleanEvent)) {
    if (ev.progress) progress.set(id, ev.progress);
    if (ev.agent) liveAgent.set(id, ev.agent);
    if (ev.trace) inspLog(ev.trace);
    if (w.handlers.onEvent) w.handlers.onEvent(ev);
  }
  renderWorkers();
  const finished = ["done", "failed", "cancelled"].includes(r.data.status);
  if (finished) {
    watched.delete(id);
    refreshJobs();
    if (w.handlers.onFinish) w.handlers.onFinish(r.data.status);
  } else {
    setTimeout(() => poll(id), 1000);
  }
}

let lastApprovals = [];
let lastGoals = [];
let jobsTries = 0;
async function refreshJobs() {
  clearTimeout(jobsTimer);
  const r = await api("GET", "/api/jobs");
  if (!r.ok) {
    if (r.status === 401) return;
    jobsTries += 1;
    $("conn-banner").hidden = false;
    jobsTimer = setTimeout(refreshJobs, Math.min(16000, 1000 * Math.pow(2, Math.min(jobsTries, 4))));
    return;
  }
  jobsTries = 0;
  $("conn-banner").hidden = true;
  lastJobs = r.data.jobs;
  if (me && me.kind === "office") {
    const ar = await api("GET", "/api/approvals").catch(() => ({ ok: false }));
    if (ar.ok) lastApprovals = ar.data.approvals || [];
  } else {
    lastApprovals = [];
  }
  const gr = await api("GET", "/api/goals/running").catch(() => ({ ok: false }));
  lastGoals = (gr.ok && gr.data.goals) || [];
  const active = lastJobs.filter((j) => j.status === "queued" || j.status === "running");
  const running = active.length + lastGoals.length;
  $("running").hidden = running === 0;
  $("stop-everything").hidden = running === 0;
  $("running").textContent = running + " working";
  $("jobs").hidden = active.length === 0;
  $("jobs").replaceChildren(...active.map(jobCard));
  renderWorkers();
  if (running || lastApprovals.length) jobsTimer = setTimeout(refreshJobs, 2000);
  else if (lastJobs.some((j) => j.status === "failed")) jobsTimer = setTimeout(refreshJobs, 60000); // let old failures age out
}

// Sidebar: which agent is working right now on what, plus pending admin approvals.
function renderWorkers() {
  const isLive = (j) => j.status === "queued" || j.status === "running";
  const live = lastJobs.filter(isLive);
  const recentFail = lastJobs.filter((j) => j.status === "failed" && Date.now() / 1000 - j.created < 15 * 60).slice(0, 3);
  const rows = live.map((j) => {
    const queued = j.status === "queued";
    const li = el("li", null, queued ? "queued" : "working");
    const dot = el("span", queued ? "○" : "●", "dot");
    dot.setAttribute("aria-label", queued ? "Queued" : "Working");
    const who = j.stopping ? "Stopping…" : queued ? "Queued" : liveAgent.get(j.id) || j.agent || "Starting";
    li.append(dot, el("span", who, "who"), el("span", j.title, "what"), el("span", elapsed(j.created), "time"));
    if (!j.stopping) {
      const stop = el("button", "Stop", "ghost small-btn");
      stop.type = "button";
      stop.setAttribute("aria-label", "Stop " + j.title);
      stop.addEventListener("click", () => { stop.disabled = true; stop.textContent = "Stopping…"; api("POST", "/api/jobs/" + j.id + "/cancel").then(refreshJobs); });
      li.append(stop);
    }
    li.title = (KIND_LABEL[j.kind] || j.kind) + ": " + j.title;
    return li;
  });
  for (const g of lastGoals) {
    const li = el("li", null, "working");
    const dot = el("span", "●", "dot");
    dot.setAttribute("aria-label", "Working");
    const open = el("button", g.text, "what link");
    open.type = "button";
    open.addEventListener("click", () => { show("goals"); openGoal(g.id); });
    const pause = el("button", "Pause", "ghost small-btn");
    pause.type = "button";
    pause.setAttribute("aria-label", "Pause " + g.text);
    pause.addEventListener("click", () => { pause.disabled = true; api("POST", "/api/goals/" + g.id + "/cancel").then(refreshJobs); });
    li.append(dot, el("span", (AGENT[g.agent] || g.agent || "Starting") + (g.place ? " · " + g.place : ""), "who"), open, el("span", clock(g.seconds), "time"), pause);
    rows.push(li);
  }
  for (const j of recentFail) {
    const li = el("li", null, "failed");
    li.append(el("span", "✕", "dot"), el("span", "Stopped", "who"), el("span", j.title, "what"), el("span", plainError(j.error), "why"));
    rows.push(li);
  }
  $("live-agents").replaceChildren(...(rows.length ? rows : [el("li", "Nothing running.", "idle")]));
  const appEl = $("pending-approvals");
  appEl.hidden = lastApprovals.length === 0;
  appEl.replaceChildren(...lastApprovals.map((a) => {
    const li = el("li");
    li.append(
      el("span", a.requester_name + " · " + a.rule_title, "who"),
      el("span", a.task || "Pending task", "what")
    );
    if (a.doc_preview) li.append(el("span", a.doc_preview, "muted small preview-line"));
    if (me && me.admin) {
      const row = el("div", null, "approval-actions");
      const okBtn = el("button", "Approve", "primary");
      const noBtn = el("button", "Deny", "ghost");
      okBtn.type = noBtn.type = "button";
      okBtn.addEventListener("click", async () => { await api("POST", "/api/approvals/" + encodeURIComponent(a.id) + "/approve"); refreshJobs(); });
      noBtn.addEventListener("click", async () => { await api("POST", "/api/approvals/" + encodeURIComponent(a.id) + "/deny"); refreshJobs(); });
      row.append(okBtn, noBtn);
      li.append(row);
    } else {
      li.append(el("span", "Waiting for an administrator", "muted small"));
    }
    return li;
  }));
}

function elapsed(created) {
  const s = Math.max(0, Math.floor(Date.now() / 1000 - created));
  return s < 60 ? s + " s" : Math.floor(s / 60) + " min " + (s % 60) + " s";
}
console.assert(elapsed(Date.now() / 1000 - 75) === "1 min 15 s", "elapsed");

// A failed job says why in words a non-programmer can act on.
function plainError(err) {
  const e = String(err || "");
  if (/out of memory|cuda|cublas/i.test(e)) return "The graphics card ran out of memory. Close other programs and try again.";
  if (/no model is loaded/i.test(e)) return "Maya was started without a model.";
  if (/cancel/i.test(e)) return "Stopped by you.";
  return e ? e.slice(0, 160) : "Something went wrong. Try again.";
}

const KIND_LABEL = { agents: "Agent team", code_fix: "Code fix", doc: "Document" };

function jobCard(j) {
  const card = el("article", null, "job " + j.status);
  card.append(el("span", KIND_LABEL[j.kind] || j.kind, "kind"), el("span", j.title, "title"), el("span", j.status, "state"));
  const actions = el("div", null, "actions");
  if (j.status === "queued" || j.status === "running") {
    const stop = el("button", "Stop");
    stop.type = "button";
    stop.addEventListener("click", () => api("POST", "/api/jobs/" + j.id + "/cancel").then(refreshJobs));
    actions.append(stop);
  }
  const open = el("button", "Show result");
  open.type = "button";
  open.addEventListener("click", () => showJob(j));
  actions.append(open);
  card.append(actions);
  return card;
}

// Re-reads a job's events into the matching view.
async function showJob(j) {
  const r = await api("GET", "/api/jobs/" + j.id + "?after=0");
  if (!r.ok) return;
  r.data.events.forEach(cleanEvent);
  if (j.kind === "code_fix") { show(me.kind === "office" ? "ide" : "code"); resetRun(); ide.fix = null; r.data.events.forEach(codeEvent); }
  else if (j.kind === "agents") {
    show("chat");
    const bot = el("div", null, "msg bot");
    const body = el("span", "");
    const meta = el("span", j.title, "meta");
    bot.append(body, meta);
    $("chat-log").append(bot);
    syncChatEmpty();
    r.data.events.forEach((ev) => {
      if (ev.answer) body.textContent = ev.answer;
      if (ev.error) body.textContent = ev.error;
    });
    if (!body.textContent) body.textContent = "Agent run: " + j.status;
  }
  else if (j.kind === "doc") { show("canvas"); r.data.events.forEach(canvasEvent); }
}

function statusText(ev, target) {
  if (ev.status) target.textContent = ev.status === "running" ? "Working…" : ev.status + "…";
  if (ev.progress) target.textContent = "Working… model call " + ev.progress;
  if (ev.error) target.textContent = "Error: " + ev.error;
  if (ev.done) target.textContent = "Done.";
}

// ---------- chat (merged home + chat + saved history) ----------

// A desktop action is a proposal: it runs only after the user allows exactly what is shown, at
// most once, before it expires. A newer request replaces it (the server enforces all of this too).
const pendingCards = new Set();
function desktopCard(parent, d, onAnswer) {
  const secs = d.expires_in || 60;
  const end = Date.now() + secs * 1000;
  parent.classList.add("action-card");
  if (d.review) {
    // Exactly what goes out, and from where.
    const text = el("p", d.review.text || "", "review-text");
    text.tabIndex = 0;
    if (d.review.to) parent.append(el("p", "To: " + d.review.to, "small"));
    parent.append(el("p", "In: " + d.review.window, "muted small"));
    if (d.review.text) parent.append(text);
  }
  parent.prepend(el("span", d.review ? "Review and approve" : d.auto ? "Maya is using your computer" : "Maya wants to use your computer", "action-head"));
  const finish = (note, r) => {
    note.textContent = r.ok ? r.data.message : r.data.error || "Could not do that";
    parent.classList.add("settled");
    parent.classList.toggle("ok", !!(r.ok && r.data.status === "done"));
    // "What's on my screen?": once allowed, ask the same question again so Maya answers from what she read.
    if (r.ok && r.data.answer && onAnswer) {
      // The answer says that Maya looked; a second card for it would only push it down.
      if (d.auto) parent.remove();
      onAnswer();
    }
    if (r.ok && r.data.control) runControl(parent, d.proposal);
    if (/flagged/.test(note.textContent)) recheckFlag();
  };
  if (d.auto) {
    const note = el("span", "One moment\u2026", "muted small");
    parent.append(note);
    api("POST", "/api/desktop/decide", { proposal: d.proposal, allow: true }).then((r) => finish(note, r));
    return;
  }
  const row = el("div", null, "confirm");
  const yes = el("button", d.review ? "Approve" : d.remembers ? "Allow" : "Allow once", "primary");
  const change = d.review && d.review.text ? el("button", "Edit", "ghost") : null;
  const no = el("button", "Cancel", "ghost");
  yes.type = no.type = "button";
  if (change) change.type = "button";
  const note = el("span", "Expires in " + secs + " s", "muted small");
  const hint = d.remembers ? el("p", "Maya won't ask again for " + (d.name || "this"), "muted small") : null;
  const bar = el("span", null, "action-bar");
  const fill = el("i");
  fill.style.animationDuration = secs + "s";
  bar.append(fill);
  const tick = setInterval(() => { note.textContent = "Expires in " + Math.max(0, Math.ceil((end - Date.now()) / 1000)) + " s"; }, 1000);
  const card = {
    d, end,
    settle(msg, ok) {
      yes.remove(); no.remove(); if (change) change.remove(); if (hint) hint.remove(); note.textContent = msg;
      parent.classList.add("settled");
      parent.classList.toggle("ok", !!ok);
      pendingCards.delete(card); clearTimeout(card.timer); clearInterval(tick);
      setStatusLine();
    },
  };
  const decide = async (allow, edit) => {
    yes.disabled = no.disabled = true;
    if (change) change.disabled = true;
    const r = await api("POST", "/api/desktop/decide", { proposal: d.proposal, allow, edit });
    card.settle(r.ok ? r.data.message : r.data.error || "Could not do that", r.ok && r.data.status === "done");
    if (r.ok && r.data.answer && onAnswer) onAnswer();
    if (r.ok && r.data.control) runControl(parent, d.proposal);
    if (/flagged/.test(note.textContent)) recheckFlag();
  };
  // Only a real click or key press on this laptop approves; a script-made click does nothing.
  yes.addEventListener("click", (e) => { if (e.isTrusted) decide(true); });
  no.addEventListener("click", () => decide(false));
  if (change) change.addEventListener("click", () => decide(false, true));
  card.cancel = () => { if (!no.disabled) decide(false); };
  // A click on the status pill's Confirm/Cancel: a real click in Maya's own window on this laptop.
  card.decide = (allow) => { if (!no.disabled) decide(allow); };
  card.timer = setTimeout(() => card.settle("Expired. Ask again if you still want it."), secs * 1000);
  pendingCards.add(card);
  setStatusLine();
  row.append(yes, ...(change ? [change] : []), no, note);
  // No auto-focus: an Enter meant for the next message must never approve an action.
  if (hint) parent.append(row, hint, bar); else parent.append(row, bar);
}
const asks = (d) => d.summary + (d.review || d.auto ? "." : "?");
// What comes next after an answer or a task, in a message of its own.
function offerCard(d) {
  const next = el("div", null, "msg bot");
  next.append(el("span", asks(d)));
  $("chat-log").append(next);
  desktopCard(next, d);
}
// Asks for the rest of a stopped task. Maya then shows it and waits for Allow once again.
function continueButton(bot) {
  const go = el("button", "Continue", "more");
  go.type = "button";
  go.addEventListener("click", () => { go.remove(); sendChat("continue"); });
  bot.append(go);
}

// "Use my computer to ...": after the one OK, Maya works step by step and shows each step here.
// Esc anywhere, the pill's Stop, or Stop in this window ends it at once.
async function runControl(bot, proposal) {
  const steps = el("ol", null, "control-steps");
  const status = el("span", "Starting\u2026 Press Esc to stop.", "meta");
  const log = $("chat-log");
  const rows = new Map();
  let shot = null;
  bot.append(steps, status);
  hudBody = status;
  const mine = chatAbort = new AbortController();
  setVoice("thinking");
  const res = await stream("/api/control", { proposal }, (e) => {
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    if (e.queue) status.textContent = "Waiting, " + e.queue + " ahead";
    if (e.step) {
      const li = el("li", e.did);
      // Show the model's reasoning for each step, so the user sees why Maya does it.
      if (e.thought) li.append(el("span", e.thought, "step-thought"));
      steps.append(li);
      rows.set(e.step, li);
      status.textContent = "Step " + e.step + ": " + e.did + " \u00b7 Esc to stop";
    }
    if (e.waiting) status.textContent = e.waiting;
    if (e.check && rows.has(e.check)) {
      rows.get(e.check).append(el("span", (e.ok ? "\u2713 Checked: " : "Not confirmed: ") + e.seen, "step-check " + (e.ok ? "ok" : "no")));
      // Only the newest picture stays, so a long task is still a list one can read.
      if (shot) shot.remove();
      if (e.shot) {
        shot = document.createElement("img");
        shot.src = e.shot;
        shot.alt = "The window after this step";
        shot.className = "step-shot";
        // It gets its height only now, after the log was scrolled.
        shot.addEventListener("load", () => { if (atBottom || pendingCards.size) log.scrollTop = log.scrollHeight; });
        rows.get(e.check).append(shot);
      }
    }
    if (e.done) {
      status.textContent = e.text;
      bot.classList.toggle("error", e.status === "blocked" || e.status === "failed");
      speak(e.text);
      if (e.can_continue) continueButton(bot);
      if (e.status === "blocked") recheckFlag();
      if (e.desktop) offerCard(e.desktop);
    }
    if (e.error) { status.textContent = e.error; bot.classList.add("error"); }
    // A card that waits for an answer is always brought into view.
    if (atBottom || e.desktop) log.scrollTop = log.scrollHeight;
  }, mine.signal);
  if (res.aborted) {
    status.textContent = "Stopped. You have the mouse and keyboard back.";
    continueButton(bot);
  }
  if (chatAbort !== mine) return; // a newer message has taken over
  chatAbort = null;
  if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
  setStatusLine();
}
function supersedeCards() {
  for (const c of [...pendingCards]) c.settle("Replaced by your newer request. Nothing was " + (c.d.review ? "sent." : "opened."));
}

function handlersFor(kind) {
  if (kind === "code_fix") return { onEvent: codeEvent };
  if (kind === "agents") return { onEvent: agentsEvent };
  return {};
}

// ---------- chat ----------

// Right-edge ticks, one per message the user sent; hover or focus shows it, click jumps back to it.
function addPromptTick(msg, text) {
  const nav = $("prompt-nav");
  const b = el("button");
  b.type = "button";
  b.title = text;
  b.append(el("span", text, "txt"), el("span", null, "tick"));
  b.setAttribute("aria-label", "Go to: " + text.slice(0, 80));
  b.addEventListener("click", () => {
    nav.querySelectorAll("button").forEach((o) => o.removeAttribute("aria-current"));
    b.setAttribute("aria-current", "true");
    msg.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    msg.classList.add("flash");
    setTimeout(() => msg.classList.remove("flash"), 1200);
  });
  nav.append(b);
  nav.hidden = nav.children.length < 2;
}

let chatAbort = null;
let hudBody = null; // the reply being written, for the status pill

// Pictures for the next chat message, as small JPEG data URLs (the model sees no more than this).
let chatPics = [];
const PIC_MAX_AREA = 1024 * 1024;
function shrinkPicture(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const k = Math.min(1, Math.sqrt(PIC_MAX_AREA / (img.naturalWidth * img.naturalHeight)));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(img.naturalWidth * k));
      c.height = Math.max(1, Math.round(img.naturalHeight * k));
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      resolve(c.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("not a picture")); };
    img.src = url;
  });
}
// A video becomes up to 8 small frames plus its sound; a sound file becomes a 16 kHz mono WAV.
// Both are made here in the browser, and the 1 MB request limit caps the sound at 20 s.
let chatVideo = null; // { frames: [dataURL], secs: [number] }
let chatClip = null; // { wav: dataURL, secs: number }
const FRAME_MAX_AREA = 256 * 256, MAX_FRAMES = 8, CLIP_MAX_SECS = 20;
async function toWav(file) {
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(await file.arrayBuffer());
  const n = Math.min(audio.length, CLIP_MAX_SECS * 16000);
  const mix = new Float32Array(n);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const d = audio.getChannelData(c);
    for (let i = 0; i < n; i++) mix[i] += d[i] / audio.numberOfChannels;
  }
  const v = new DataView(new ArrayBuffer(44 + n * 2));
  const tag = (o, t) => { for (let i = 0; i < 4; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  tag(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); tag(8, "WAVE"); tag(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 16000, true);
  v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); tag(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, mix[i])) * 32767, true);
  const wav = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(new Blob([v.buffer], { type: "audio/wav" })); });
  return { wav, secs: Math.round(n / 1600) / 10 };
}
async function videoFrames(file) {
  const url = URL.createObjectURL(file);
  const v = document.createElement("video");
  v.muted = true;
  v.preload = "auto";
  try {
    await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error("not a video")); v.src = url; });
    const dur = Number.isFinite(v.duration) ? v.duration : 0;
    const n = Math.max(1, Math.min(MAX_FRAMES, Math.ceil(dur / 2)));
    const k = Math.min(1, Math.sqrt(FRAME_MAX_AREA / (v.videoWidth * v.videoHeight)));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(v.videoWidth * k));
    c.height = Math.max(1, Math.round(v.videoHeight * k));
    const frames = [], secs = [];
    for (let i = 0; i < n; i++) {
      const t = dur * (i + 0.5) / n;
      await new Promise((ok) => { v.onseeked = ok; v.currentTime = t; });
      c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
      frames.push(c.toDataURL("image/jpeg", 0.8));
      secs.push(Math.round(t * 10) / 10);
    }
    return { frames, secs };
  } finally {
    URL.revokeObjectURL(url);
  }
}
function thumb(src, label, onRemove) {
  const wrap = el("span", null, "pic-thumb");
  const im = document.createElement("img");
  im.src = src;
  im.alt = label;
  const x = el("button", "×", "pic-x");
  x.type = "button";
  x.setAttribute("aria-label", "Remove " + label.toLowerCase());
  x.addEventListener("click", () => { onRemove(); drawPics(); });
  wrap.append(im, x);
  return wrap;
}
function drawPics() {
  const box = $("chat-pics");
  const items = chatPics.map((src, i) => thumb(src, "Picture " + (i + 1), () => chatPics.splice(i, 1)));
  if (chatVideo) {
    const t = thumb(chatVideo.frames[0], "Video", () => { chatVideo = null; });
    t.append(el("span", "\u25b6 " + chatVideo.frames.length, "pic-tag"));
    items.push(t);
  }
  if (chatClip) {
    const chip = el("span", "\u266a " + chatClip.secs + " s", "pic-thumb pic-clip");
    const x = el("button", "×", "pic-x");
    x.type = "button";
    x.setAttribute("aria-label", "Remove sound clip");
    x.addEventListener("click", () => { chatClip = null; drawPics(); });
    chip.append(x);
    items.push(chip);
  }
  box.replaceChildren(...items);
  box.hidden = !items.length;
}
async function addPictures(files) {
  if (!me || !me.pictures) return;
  for (const f of files) {
    try {
      if (/^image\/(png|jpeg|webp)$/.test(f.type) && chatPics.length < 2) {
        chatVideo = null; // a message carries pictures or one video
        chatPics.push(await shrinkPicture(f));
      } else if (f.type.startsWith("video/")) {
        chatPics = [];
        chatVideo = await videoFrames(f);
        chatClip = await toWav(f).catch(() => null); // a silent video has no sound track
      } else if (f.type.startsWith("audio/")) {
        chatClip = await toWav(f);
      }
    } catch { /* skipped: a file the browser cannot read */ }
  }
  drawPics();
}
$("chat-pic").addEventListener("click", () => $("chat-pic-file").click());
$("chat-pic-file").addEventListener("change", (ev) => { addPictures(ev.target.files); ev.target.value = ""; });
$("chat-input").addEventListener("paste", (ev) => {
  const files = [...(ev.clipboardData ? ev.clipboardData.files : [])].filter((f) => /^(image|audio|video)\//.test(f.type));
  if (files.length && me && me.pictures) { ev.preventDefault(); addPictures(files); }
});
$("chat-form").addEventListener("drop", (ev) => {
  const files = [...(ev.dataTransfer ? ev.dataTransfer.files : [])].filter((f) => /^(image|audio|video)\//.test(f.type));
  if (files.length && me && me.pictures) { ev.preventDefault(); addPictures(files); }
});
$("chat-form").addEventListener("dragover", (ev) => { if (me && me.pictures) ev.preventDefault(); });
$("chat-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  if (chatAbort) { chatAbort.abort(); return; }
  sendChat($("chat-input").value);
});

async function loadChatHistory() {
  const r = await api("GET", "/api/chats").catch(() => ({ ok: false }));
  if (!r.ok) return;
  const list = $("history-list");
  list.replaceChildren(...(r.data.chats || []).map((c) => {
    const li = el("li");
    const open = el("button", c.title, "hist-open");
    open.type = "button";
    open.title = c.title;
    open.addEventListener("click", () => openSavedChat(c.id));
    const ren = el("button", "✎", "hist-act");
    ren.type = "button";
    ren.title = "Rename chat";
    ren.setAttribute("aria-label", "Rename " + c.title);
    ren.addEventListener("click", async () => {
      const next = await askModal("Rename chat", c.title, "Enter a new title");
      if (!next || !next.trim()) return;
      const rr = await api("POST", "/api/chats/" + encodeURIComponent(c.id) + "/rename", { title: next.trim() });
      if (rr.ok) loadChatHistory();
    });
    const del = el("button", "✕", "hist-act");
    del.type = "button";
    del.title = "Delete chat";
    del.setAttribute("aria-label", "Delete " + c.title);
    del.addEventListener("click", async () => {
      if (!(await confirmModal("Delete “" + c.title + "” from this laptop?"))) return;
      const dr = await api("DELETE", "/api/chats/" + encodeURIComponent(c.id));
      if (dr.ok) {
        if ($("chat-log").dataset.chatId === c.id) {
          $("chat-log").replaceChildren();
          delete $("chat-log").dataset.chatId;
          $("prompt-nav").replaceChildren();
          $("prompt-nav").hidden = true;
          syncChatEmpty();
        }
        loadChatHistory();
      }
    });
    li.append(open, ren, del);
    return li;
  }));
}

async function openSavedChat(id) {
  const r = await api("GET", "/api/chats/" + encodeURIComponent(id));
  if (!r.ok) return;
  const log = $("chat-log");
  log.replaceChildren();
  log.dataset.chatId = r.data.id;
  $("prompt-nav").replaceChildren();
  $("prompt-nav").hidden = true;
  for (const m of r.data.messages || []) {
    const cls = m.role === "user" ? "msg user" : "msg bot";
    const div = el("div", m.role === "user" ? m.content : null, cls);
    if (m.role === "user") {
      log.append(div);
      addPromptTick(div, m.content);
    } else {
      div.append(el("span", m.content));
      log.append(div);
    }
  }
  syncChatEmpty();
  show("chat");
  log.scrollTop = log.scrollHeight;
}

// `again`: the same question re-asked after the user allowed a screen look; no second bubble.
// `kept`: the pictures, video and sound of a message that is sent once more.
async function sendChat(text, fromVoice, again, kept) {
  text = text.trim();
  if (!text) return;
  if (!fromVoice) heardLanguage = null;
  if (!again && !kept) { $("chat-input").value = ""; $("chat-input").style.height = ""; }
  supersedeCards();
  const btn = $("chat-send");
  btn.textContent = "■";
  btn.classList.add("stop");
  btn.title = "Stop";
  btn.setAttribute("aria-label", "Stop");
  $("chat-form").dataset.busy = "1";
  // Talking to Maya during an answer replaces that answer: Stop can only ever hold one.
  if (chatAbort) chatAbort.abort();
  const mine = chatAbort = new AbortController();

  const log = $("chat-log");
  const vid = again ? null : kept ? kept.vid : chatVideo;
  const clip = again ? null : kept ? kept.clip : chatClip;
  const pics = again ? [] : kept ? kept.pics : vid ? vid.frames : chatPics.splice(0);
  if (!again && !kept) { chatVideo = null; chatClip = null; }
  drawPics();
  if (!again) {
    const bubble = el("div", text, "msg user");
    if (clip) bubble.prepend(el("span", "\u266a Sound clip, " + clip.secs + " s", "msg-clip"));
    for (const src of vid ? pics.slice(0, 1) : pics) {
      const im = document.createElement("img");
      im.src = src;
      im.alt = vid ? "Your video" : "Your picture";
      im.className = "msg-pic";
      bubble.prepend(im);
    }
    log.append(bubble);
    addPromptTick(bubble, text);
  }
  syncChatEmpty();
  log.scrollTop = log.scrollHeight;
  const bot = el("div", null, "msg bot");
  const body = el("span", "…");
  hudBody = body;
  const meta = el("span", "", "meta");
  bot.append(body, meta);
  log.append(bot);
  let started = false;
  setVoice("thinking");

  let slowTimer = setTimeout(() => {
    if (!started) {
      meta.textContent = (meta.textContent ? meta.textContent + " · " : "") + "This is taking longer than usual. Another program may be using the GPU.";
    }
  }, 20000);
  const clearSlow = () => { if (slowTimer) { clearTimeout(slowTimer); slowTimer = null; } };

  const senderName = me ? me.name : null;
  try {
    let chatText = text;
    if (!$("chat-cloud").checked && !pics.length && !clip) {
      const d = await api("POST", "/api/dispatch", { text, over: QUICK, see: seeing }).catch(() => ({ ok: false }));
      if (d.ok && d.data) {
        if (d.data.desktop) {
          clearSlow();
          body.textContent = asks(d.data.desktop);
          desktopCard(bot, d.data.desktop, () => sendChat(text, fromVoice, true));
          log.scrollTop = log.scrollHeight;
          if (!d.data.desktop.auto) speak(asks(d.data.desktop));
          if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
          return;
        }
        if (d.data.agent) {
          clearSlow();
          const { made, run } = d.data.agent;
          body.textContent = made ? "Made the agent “" + made.name + "”. " + agentTime(made) : "Running “" + run.name + "”: " + run.text;
          loadAgents();
          if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
          // After this message has finished, as if the user typed the agent's words.
          if (run) setTimeout(() => sendChat(run.text, fromVoice), 0);
          else speak(body.textContent);
          return;
        }
        for (const j of d.data.jobs || []) watch(j.id, handlersFor(j.kind));
        for (const g of d.data.goals || []) learnFromChat(g.id, bot);
        const probs = (d.data.problems || []).map((p) => (p.detail && p.detail.error) || p.status);
        if ((d.data.jobs && d.data.jobs.length) || (d.data.problems && d.data.problems.some((p) => p.detail && p.detail.waiting_admin))) refreshJobs();
        if (!d.data.chat || !d.data.chat.length) {
          clearSlow();
          if (d.data.jobs && d.data.jobs.length) {
            body.textContent = "Started " + d.data.jobs.length + " agent(s). Watch them under Running now.";
            speak(d.data.jobs.length === 1 ? "On it." : "On it. " + d.data.jobs.length + " agents started.");
          } else if (d.data.goals && d.data.goals.length) {
            body.textContent = "Making your learning plan…";
            speak("On it.");
          } else if (probs.length) {
            body.textContent = probs.join("\n");
            bot.classList.add("error");
          }
          if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
          return;
        }
        chatText = d.data.chat.join("\n");
        if (probs.length) meta.textContent = probs.join(" · ");
      }
    }

    const res = await stream("/api/chat", { message: chatText, cloud: $("chat-cloud").checked, voice: !!fromVoice, images: pics, audio: clip ? [clip.wav] : [], video_secs: vid ? vid.secs : [] }, (e) => {
      // Follow the answer only while the user is at the bottom; never yank them back while they read.
      const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
      if (e.queue) { meta.textContent = "Waiting, " + e.queue + " ahead"; setStatusLine(e.queue); }
      if (e.saw) {
        const old = bot.querySelector(".saw");
        if (old) old.remove();
        bot.prepend(el("span", e.saw, "doc saw"));
      }
      if (e.doc) bot.prepend(el("span", e.readable ? "Read " + e.doc + " on this laptop" : "Could not read " + e.doc, "doc"));
      if (e.reading) { clearSlow(); if (meta.textContent.startsWith("Waiting, ")) meta.textContent = ""; meta.textContent = e.reading === "your screen" ? "Looking at your screen…" : "Reading " + e.reading + " in parts…"; }
      if (e.desktop && !e.done) desktopCard(bot, e.desktop, () => sendChat(text, fromVoice, true));
      if (e.delta) {
        clearSlow();
        setStatusLine();
        if (meta.textContent.startsWith("Waiting, ")) meta.textContent = "";
        if (!started) { body.textContent = ""; started = true; if (/^(Looking at|Reading) /.test(meta.textContent)) meta.textContent = ""; }
        // Blank lines a model puts before its answer would show as a gap.
        body.textContent = (body.textContent + e.delta).trimStart();
      }
      if (e.done) {
        clearSlow();
        if (meta.textContent.startsWith("Waiting, ")) meta.textContent = "";
        body.textContent = (e.text || "").trim();
        if (e.truncated) {
          const more = el("button", "Continue", "more");
          more.type = "button";
          more.addEventListener("click", () => { more.remove(); sendChat("Continue exactly where you stopped."); });
          bot.append(more);
        }
        speak(e.text);
        loadChatHistory();
        if (chatChannel) chatChannel.postMessage({ type: "sync", from: WINDOW });
        if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
        // The rest of a request that began with a look at the screen.
        if (e.desktop) offerCard(e.desktop);
      }
      if (e.error) {
        clearSlow();
        body.textContent = e.error;
        bot.classList.add("error");
        if (/flagged/.test(e.error)) recheckFlag();
      }
      // A card that waits for an answer is always brought into view.
      if (atBottom || (e.done && e.desktop)) log.scrollTop = log.scrollHeight;
      return e.done ? "end" : undefined;
    }, mine.signal);

    if (res && res.error === "unauthorized") {
      clearSlow();
      if (senderName) pendingUnsent = { user: senderName, view: "chat", text };
    } else if (res && res.aborted) {
      clearSlow();
      if (!started) body.textContent = "";
      meta.textContent = (meta.textContent ? meta.textContent + " · " : "") + "Stopped";
      if (voiceState === "thinking" && chatAbort === mine) setVoice(rec ? "listening" : "idle");
    } else if (res && !res.completed) {
      clearSlow();
      if (senderName) pendingUnsent = { user: senderName, view: "chat", text };
      if (!started) body.textContent = "";
      meta.textContent = "Connection lost. Your message is kept.";
      const retry = el("button", "Try again", "retry-btn");
      retry.type = "button";
      retry.addEventListener("click", () => { retry.remove(); sendChat(text, fromVoice, false, { vid, clip, pics }); });
      bot.append(retry);
      if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
    }
  } finally {
    clearSlow();
    if (chatAbort === mine) {
      chatAbort = null;
      // Also after an error, or the top bar would say "Thinking" for ever.
      if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
      setStatusLine();
      delete $("chat-form").dataset.busy;
      btn.textContent = "↑";
      btn.classList.remove("stop");
      btn.title = "Send (Enter)";
      btn.setAttribute("aria-label", "Send");
    }
  }
}

// ---------- code: agent-first IDE (explorer | editor | agent, changes below) ----------

const ide = { root: "drive:my", files: [], tabs: [], active: null, fix: null, opened: false, search: null, pending: null, outlineTimer: 0 };
const CODE_AGENTS = ["Indexer", "coder-1", "coder-2", "Inspector", "Leader"];
const PLAN = ["Find the file", "Read your code and style", "Coders write fixes", "Inspector reviews", "Leader picks the best", "Ready to apply"];
const codeDone = new Set();
let codeActive = null;

function ideInit() {
  if (!ide.opened) { ide.opened = true; openProject(); }
  if (!codeActive) renderAgentList($("ide-agents"), CODE_AGENTS, null, codeDone);
  if (!$("ide-plan").children.length) renderPlan(-1);
}

function renderPlan(step) {
  $("ide-plan").replaceChildren(...PLAN.map((p, i) => el("li", p, i < step ? "done" : i === step ? "doing" : "")));
}

$("ide-root").addEventListener("change", () => {
  const folder = $("ide-root").value === "folder";
  $("ide-folder").hidden = !folder;
  if (folder) $("ide-folder").focus(); else openProject();
});
$("ide-open").addEventListener("click", openProject);
$("ide-folder").addEventListener("keydown", (e) => { if (e.key === "Enter") openProject(); });

async function openProject() {
  const root = $("ide-root").value === "folder" ? $("ide-folder").value.trim() : $("ide-root").value;
  if (!root) return false;
  if (ide.tabs.some((t) => t.text !== t.saved) && !(await confirmModal("Open this project? Changes you have not saved are lost."))) {
    const inDrive = ide.root.startsWith("drive:");
    $("ide-root").value = inDrive ? ide.root : "folder";
    $("ide-folder").hidden = inDrive;
    if (!inDrive) $("ide-folder").value = ide.root;
    return false;
  }
  const r = await api("GET", "/api/project/tree?root=" + encodeURIComponent(root));
  if (!r.ok) { $("ide-project").textContent = r.data.error || "Could not open"; return false; }
  // A fix belongs to the project it was made in.
  Object.assign(ide, { root, files: r.data.files, tabs: [], active: null, search: null, fix: null, pending: null });
  $("ide-apply").hidden = $("ide-undo").hidden = $("plan-run").hidden = true;
  $("ide-search").value = "";
  countFiles();
  renderFiles();
  renderTabs();
  showEditor(null);
  return true;
}

function countFiles() {
  $("ide-project").textContent = ide.files.length + (ide.files.length === 1 ? " file" : " files");
}

function renderSearch() {
  const items = ide.search.hits.map((h) => {
    const li = el("li");
    const b = el("button");
    b.type = "button";
    b.title = h.path + ":" + h.line + "  " + h.text;
    b.append(el("span", h.path.split("/").pop() + ":" + h.line, "ln"), document.createTextNode(h.text));
    b.addEventListener("click", async () => { if (await openFile(h.path)) goToLine(h.line); });
    li.append(b);
    return li;
  });
  $("ide-files").replaceChildren(...(items.length ? items : [el("li", "No matches for “" + ide.search.q + "”.", "muted small")]));
}

$("ide-search").addEventListener("keydown", async (e) => {
  if (e.key !== "Enter") return;
  e.preventDefault();
  const q = $("ide-search").value.trim();
  if (!q) { ide.search = null; renderFiles(); return; }
  if (q.length < 2) return;
  const r = await api("GET", "/api/project/search?root=" + encodeURIComponent(ide.root) + "&q=" + encodeURIComponent(q));
  if (!r.ok) { $("code-status").textContent = r.data.error || "Search failed"; return; }
  ide.search = { q, hits: r.data.hits };
  renderSearch();
});
$("ide-search").addEventListener("input", () => { if (!$("ide-search").value && ide.search) { ide.search = null; renderFiles(); } });

// Selects line n (1-based) in the editor and scrolls it into view.
function goToLine(n) {
  const ed = $("ide-editor");
  const lines = ed.value.split("\n");
  n = Math.min(Math.max(1, n), lines.length);
  const start = lines.slice(0, n - 1).reduce((a, l) => a + l.length + 1, 0);
  ed.focus();
  ed.setSelectionRange(start, start + lines[n - 1].length);
  ed.scrollTop = Math.max(0, (n - 4) * (parseFloat(getComputedStyle(ed).lineHeight) || 18));
  updateGutter();
}

// Functions and types in the open file, found by per-language patterns (no parser, no model).
const NOT_NAMES = new Set(["if", "for", "while", "switch", "return", "else", "catch", "sizeof", "new", "delete"]);
const OUTLINE_RE = {
  py: /^\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)/,
  rs: /^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*(?:fn|struct|enum|trait|impl|mod)\s+([A-Za-z_][\w<>, :]*?)\s*(?:[({<;]|for\b|where\b|$)/,
  js: /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+([A-Za-z_$][\w$]*)|class\s+([A-Za-z_$][\w$]*)|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>)/,
  c: /^\s*(?:func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(|(?:class|struct|interface|enum)\s+([A-Za-z_]\w*)|[\w:<>,*&\s]+?[\s*&]([A-Za-z_]\w*(?:::~?\w+)?)\s*\([^;]*$)/,
};
const OUTLINE_LANG = { py: "py", rs: "rs", js: "js", mjs: "js", jsx: "js", ts: "js", tsx: "js", c: "c", h: "c", cc: "c", cpp: "c", cxx: "c", hpp: "c", java: "c", cs: "c", go: "c", php: "c" };
function outlineOf(text, ext) {
  const re = OUTLINE_RE[OUTLINE_LANG[ext]];
  if (!re) return [];
  const out = [];
  text.split("\n").forEach((l, i) => {
    const m = re.exec(l);
    const name = m && m.slice(1).find(Boolean);
    if (name && !NOT_NAMES.has(name.trim())) out.push({ name: name.trim(), line: i + 1 });
  });
  return out.slice(0, 300);
}
console.assert(JSON.stringify(outlineOf("class A:\n    def run(self):\n        pass", "py")) === '[{"name":"A","line":1},{"name":"run","line":2}]', "outline py");
console.assert(outlineOf("int main() {\n  if (x) {\n  return f(x);\n}", "cpp").map((o) => o.name).join() === "main", "outline c");
console.assert(outlineOf("pub struct Unit;\nimpl Foo for Bar {\nfn main() {", "rs").map((o) => o.name).join() === "Unit,Foo,main", "outline rs");
console.assert(outlineOf("export const add = (a, b) => a + b;\nfunction go() {}", "js").map((o) => o.name).join() === "add,go", "outline js");

function renderOutline() {
  const t = activeTab();
  const ext = t ? t.path.split(".").pop().toLowerCase() : "py";
  const items = outlineOf($("ide-editor").value, ext).map((o) => {
    const li = el("li");
    const b = el("button", o.name);
    b.type = "button";
    b.prepend(el("span", String(o.line), "ln"));
    b.addEventListener("click", () => goToLine(o.line));
    li.append(b);
    return li;
  });
  $("ide-outline").replaceChildren(...(items.length ? items : [el("li", "Nothing to outline.", "muted small")]));
}

const collapsedDirs = new Set();

function renderFiles(hits) {
  if (ide.search && !hits) { renderSearch(); return; }
  const f = $("ide-filter").value.toLowerCase();
  const hot = new Set(hits || []);
  const filtered = ide.files.filter((p) => p.toLowerCase().includes(f)).slice(0, 400);
  if (!filtered.length) {
    $("ide-files").replaceChildren(el("li", ide.root.startsWith("drive:") ? "No code here yet. Upload your project in Files, or open a folder." : "No code files found.", "muted small"));
    return;
  }
  const tree = { dirs: new Map(), files: [] };
  for (const p of filtered) {
    const parts = p.split("/");
    let node = tree;
    for (let i = 0; i < parts.length - 1; i++) {
      if (!node.dirs.has(parts[i])) node.dirs.set(parts[i], { dirs: new Map(), files: [] });
      node = node.dirs.get(parts[i]);
    }
    node.files.push({ name: parts[parts.length - 1], full: p });
  }
  function buildTree(node, prefix) {
    const out = [];
    for (const [dir, sub] of [...node.dirs.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const key = prefix ? prefix + "/" + dir : dir;
      const closed = collapsedDirs.has(key);
      const li = el("li");
      const btn = el("button", (closed ? "▸ " : "▾ ") + dir, "tree-dir");
      btn.type = "button";
      btn.setAttribute("aria-expanded", String(!closed));
      btn.addEventListener("click", () => {
        if (collapsedDirs.has(key)) collapsedDirs.delete(key); else collapsedDirs.add(key);
        renderFiles(hits);
      });
      li.append(btn);
      if (!closed) {
        const ul = el("ul", null, "tree-kids");
        ul.append(...buildTree(sub, key));
        li.append(ul);
      }
      out.push(li);
    }
    for (const file of node.files) {
      const li = el("li");
      const b = el("button", file.name, hot.has(file.full) ? "hit" : "");
      b.type = "button";
      b.title = file.full;
      if (ide.active === file.full) b.setAttribute("aria-current", "true");
      b.addEventListener("click", () => openFile(file.full));
      li.append(b);
      out.push(li);
    }
    return out;
  }
  $("ide-files").replaceChildren(...buildTree(tree, ""));
}
$("ide-filter").addEventListener("input", () => renderFiles());

function activeTab() { return ide.tabs.find((t) => t.path === ide.active) || null; }

async function openFile(path) {
  let tab = ide.tabs.find((t) => t.path === path);
  if (!tab) {
    const r = await api("GET", "/api/project/file?root=" + encodeURIComponent(ide.root) + "&path=" + encodeURIComponent(path));
    if (!r.ok || r.data.binary) { $("code-status").textContent = r.data.error || r.data.detail || "This file cannot be opened as text."; return null; }
    tab = { path, text: r.data.text, saved: r.data.text };
    ide.tabs.push(tab);
  }
  ide.active = path;
  renderTabs();
  renderFiles();
  showEditor(tab);
  return tab;
}

function renderTabs() {
  $("ide-tabs").replaceChildren(...ide.tabs.map((t) => {
    const b = el("button", t.path.split("/").pop() + (t.text !== t.saved ? " ●" : ""));
    b.type = "button";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(t.path === ide.active));
    b.title = t.path;
    b.addEventListener("click", () => { ide.active = t.path; renderTabs(); renderFiles(); showEditor(t); });
    const x = el("span", "✕", "x");
    x.setAttribute("aria-label", "Close " + t.path);
    x.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (t.text !== t.saved && !(await confirmModal("Close " + t.path + " without saving?"))) return;
      ide.tabs = ide.tabs.filter((o) => o !== t);
      if (ide.active === t.path) ide.active = ide.tabs.length ? ide.tabs[ide.tabs.length - 1].path : null;
      renderTabs();
      showEditor(activeTab());
    });
    b.append(x);
    return b;
  }));
}

const LANG = { cpp: "C++", cc: "C++", hpp: "C++", c: "C", h: "C", cs: "C#", rb: "Ruby", php: "PHP", py: "Python", js: "JavaScript", mjs: "JavaScript", jsx: "JavaScript", ts: "TypeScript", tsx: "TypeScript", rs: "Rust", html: "HTML", css: "CSS", json: "JSON", md: "Markdown", go: "Go", java: "Java" };

function showEditor(tab) {
  $("ide-editor").value = tab ? tab.text : "";
  $("ide-path").textContent = tab ? tab.path : "Scratch";
  const ext = tab ? tab.path.split(".").pop().toLowerCase() : "py";
  $("ide-lang").textContent = LANG[ext] || ext.toUpperCase();
  $("ide-save").disabled = tab ? tab.text === tab.saved : !$("ide-editor").value.trim();
  $("ide-run").hidden = ext !== "py";
  updateGutter();
  renderOutline();
}

function updateGutter() {
  const n = $("ide-editor").value.split("\n").length;
  $("ide-gutter").textContent = Array.from({ length: n }, (_, i) => i + 1).join("\n");
  $("ide-gutter").scrollTop = $("ide-editor").scrollTop;
}

$("ide-editor").addEventListener("input", () => {
  const t = activeTab();
  if (t) {
    const wasClean = t.text === t.saved;
    t.text = $("ide-editor").value;
    if (wasClean !== (t.text === t.saved)) renderTabs();
    $("ide-save").disabled = t.text === t.saved;
  } else {
    $("ide-save").disabled = !$("ide-editor").value.trim();
  }
  updateGutter();
  clearTimeout(ide.outlineTimer);
  ide.outlineTimer = setTimeout(renderOutline, 400);
});
$("ide-editor").addEventListener("scroll", () => { $("ide-gutter").scrollTop = $("ide-editor").scrollTop; });
$("ide-editor").addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key.toLowerCase() === "s") { e.preventDefault(); saveTab(); }
});
$("ide-save").addEventListener("click", saveTab);

async function askFileName(suggest) {
  const raw = await askModal("File name", suggest || "", "Path inside the project");
  const name = (raw || "").trim().replace(/^\/+/, "");
  if (!name) return null;
  if (!/^[\w .()\/-]+\.[A-Za-z0-9]+$/.test(name) || name.split("/").some((p) => !p || p === "..")) {
    await alertModal("Use a simple name with an extension, like app.py");
    return null;
  }
  return name;
}

// A new, empty file: it exists on disk after the first save or applied fix.
$("ide-new").addEventListener("click", async () => {
  const path = await askFileName();
  if (!path) return;
  if (ide.files.includes(path) || ide.tabs.some((t) => t.path === path)) { openFile(path); return; }
  const t = { path, text: "", saved: "", isNew: true };
  ide.tabs.push(t);
  ide.active = path;
  renderTabs();
  showEditor(t);
  $("code-task").focus();
});

async function saveScratchAs() {
  const text = $("ide-editor").value;
  if (!text.trim()) return;
  const path = await askFileName(ide.fix && ide.fix.path);
  if (!path) return;
  const t = { path, text, saved: "", isNew: true };
  if (!(await writeFile(t, text))) return;
  ide.tabs.push(t);
  ide.active = path;
  ide.files = [...new Set([...ide.files, path])].sort();
  renderTabs();
  renderFiles();
  showEditor(t);
  $("code-status").textContent = "Saved " + path + ".";
}

// "make bubble sort in C++": the coders write new code instead of hunting for a file to fix.
const CREATE_WORDS = /\b(write|make|create|build|generate|implement|new file|from scratch)\b/i;
function guessExt(task) {
  const t = " " + task.toLowerCase() + " ";
  const table = [[/c\+\+|\bcpp\b/, "cpp"], [/\brust\b/, "rs"], [/typescript|\bts\b/, "ts"], [/javascript|\bjs\b|node/, "js"], [/\bjava\b/, "java"],
    [/\bgo\b|golang/, "go"], [/c#|csharp/, "cs"], [/\bhtml\b/, "html"], [/\bcss\b/, "css"], [/\bphp\b/, "php"], [/\bruby\b/, "rb"], [/ in c\b| c code\b/, "c"]];
  const hit = table.find(([re]) => re.test(t));
  return hit ? hit[1] : "py";
}
console.assert(guessExt("make bubble sort in c++") === "cpp" && guessExt("write it in rust") === "rs" && guessExt("sort a list") === "py", "guessExt");

// Writes only if the file on disk still matches what was opened, so nothing is overwritten blindly.
async function writeFile(t, text) {
  const r = await api("POST", "/api/project/write", { root: ide.root, path: t.path, text, expect: t.saved });
  if (!r.ok) { $("code-status").textContent = r.data.error || "Could not save"; return false; }
  t.saved = text;
  t.text = text;
  if (t.isNew) {
    t.isNew = false;
    ide.files = [...new Set([...ide.files, t.path])].sort();
    renderFiles();
    countFiles();
  }
  return true;
}

async function saveTab() {
  const t = activeTab();
  if (!t) { saveScratchAs(); return; }
  if (t.text === t.saved) return;
  if (await writeFile(t, t.text)) { $("code-status").textContent = "Saved " + t.path + "."; renderTabs(); showEditor(t); }
}

document.querySelectorAll("#view-code .tab").forEach((t) => t.addEventListener("click", () => codePane(t.dataset.pane)));

function bottomPanel(open) {
  $("ide-bottom").classList.toggle("collapsed", !open);
  $("ide-panel").setAttribute("aria-expanded", String(open));
}
$("ide-panel").addEventListener("click", () => bottomPanel($("ide-bottom").classList.contains("collapsed")));

function codePane(name) {
  bottomPanel(true);
  document.querySelectorAll("#view-code .tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.pane === name)));
  $("code-diff").hidden = name !== "diff";
  $("code-tests-pane").hidden = name !== "tests";
  $("code-trace").hidden = name !== "trace";
  $("code-walk").hidden = name !== "walk";
  $("code-plan").hidden = name !== "plan";
  $("code-term").hidden = name !== "term";
}

function renderCodeTests(checksText, testsArr) {
  const pane = $("code-tests-pane");
  if (Array.isArray(testsArr) && testsArr.length) {
    const passed = testsArr.filter((t) => t.passed).length;
    const failed = testsArr.length - passed;
    const rows = [el("div", passed + " passed, " + failed + " failed", "muted small")];
    for (const t of testsArr) {
      rows.push(el("div", (t.passed ? "✓ " : "✗ ") + t.name, t.passed ? "test-pass" : "test-fail"));
    }
    pane.replaceChildren(...rows);
    return;
  }
  const text = (checksText || "").trim();
  if (!text) { pane.replaceChildren(el("div", "No tests run yet.", "muted small")); return; }
  const lines = text.split(/\r?\n/).filter(Boolean);
  const rows = lines.map((l) => {
    const pass = /\bpass(ed)?\b|\bok\b|✓/i.test(l) && !/\bfail(ed)?\b|✗/i.test(l);
    const fail = /\bfail(ed)?\b|✗|error/i.test(l);
    return el("div", (fail ? "✗ " : pass ? "✓ " : "") + l, fail ? "test-fail" : pass ? "test-pass" : "");
  });
  pane.replaceChildren(...rows);
}

// Proof of work after a run (plan, who did what, how it was checked, what changed), like a walkthrough.
const walk = {};
function renderWalk(update) {
  Object.assign(walk, update);
  const rows = Object.entries(walk).filter(([, v]) => v);
  $("code-walk").replaceChildren(...rows.flatMap(([k, v]) => [el("dt", k), el("dd", v)]));
}

function resetRun() {
  $("code-trace").replaceChildren();
  $("code-diff").replaceChildren();
  $("code-tests-pane").replaceChildren();
  for (const k of Object.keys(walk)) delete walk[k];
  renderWalk({});
  $("code-status").textContent = "";
  $("ide-apply").hidden = $("ide-undo").hidden = true;
  codeDone.clear();
  codeActive = null;
  renderAgentList($("ide-agents"), CODE_AGENTS, null, codeDone);
  renderPlan(-1);
  $("ide-idle").hidden = true;
  $("ide-run-view").hidden = false;
}

function setCodeAgent(name) {
  if (codeActive && codeActive !== name) codeDone.add(codeActive);
  codeActive = name;
  renderAgentList($("ide-agents"), CODE_AGENTS, name, codeDone);
  const step = name === "Indexer" ? 0 : /^coder/.test(name) ? 2 : name === "Inspector" ? 3 : name === "Leader" ? 4 : 1;
  renderPlan(step);
}

$("code-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const task = $("code-task").value.trim();
  if (!task) return;
  resetRun();
  codePane("trace");
  $("code-run").disabled = true;
  try {
    let tab = activeTab();
    const creating = (!tab && CREATE_WORDS.test(task)) || (tab && tab.isNew && !tab.text.trim());
    // No file open: the Indexer ranks the project's files against the description, on this laptop.
    if (!tab && !creating && ide.files.length) {
      setCodeAgent("Indexer");
      const r = await api("POST", "/api/project/locate", { root: ide.root, query: task });
      const matches = r.ok ? r.data.matches : [];
      renderFiles(matches.map((m) => m.path));
      if (!matches.length) { $("code-status").textContent = "I could not tell which file has the bug. Open it in the explorer and try again."; return; }
      $("code-trace").append(el("li", "Likely files: " + matches.map((m) => m.path).join(", ")));
      tab = await openFile(matches[0].path);
      if (!tab) return;
    }
    const code = creating ? (tab ? tab.text : "") : tab ? tab.text : $("ide-editor").value;
    if (!code.trim() && !creating) { $("code-status").textContent = "Open a file, paste code, or describe the new code to write."; return; }
    if (new Blob([code]).size > 8000) { $("code-status").textContent = "The model reads up to 8 KB at once. Open a smaller file, or paste just the part with the bug."; return; }
    codeDone.add("Indexer");
    renderPlan(1);
    const jobPath = tab ? tab.path : creating ? "untitled." + guessExt(task) : "";
    if ($("code-planfirst").checked) {
      // Plan first: the planner writes steps; the user edits or approves them before any code is written.
      ide.pending = { task, code, path: jobPath, tab, creating, run_tests: $("code-tests").checked };
      $("plan-empty").hidden = false;
      $("plan-empty").textContent = "The planner is writing the plan…";
      $("plan-text").hidden = $("plan-run").hidden = true;
      codePane("plan");
      await startJob({ kind: "code_fix", task, code, path: jobPath, plan_only: true }, { onEvent: planEvent });
      return;
    }
    ide.fix = { tab, original: code, best: null, path: jobPath };
    renderWalk({ Task: task, File: (jobPath || "Scratch") + (creating ? " (new code)" : ""), Plan: PLAN.join(" → ") });
    await startJob({ kind: "code_fix", task, code, path: jobPath, run_tests: $("code-tests").checked }, { onEvent: codeEvent });
  } finally {
    $("code-run").disabled = false;
  }
});

function planEvent(ev) {
  statusText(ev, $("code-status"));
  if (ev.error) { $("plan-empty").textContent = "No plan: " + ev.error; return; }
  if (!ev.done) return;
  $("plan-empty").textContent = "Review or edit the plan, then run it. The coders follow it.";
  $("plan-text").value = ev.plan || "";
  $("plan-text").hidden = $("plan-run").hidden = false;
  $("code-status").textContent = "Plan ready for your review.";
  $("plan-text").focus();
}

$("plan-run").addEventListener("click", async () => {
  const p = ide.pending;
  const plan = $("plan-text").value.trim();
  if (!p || !plan) return;
  const task = (p.task + "\n\nFollow this plan:\n" + plan).slice(0, 4000);
  resetRun();
  codePane("trace");
  renderPlan(1);
  $("plan-run").hidden = true;
  ide.fix = { tab: p.tab, original: p.code, best: null, path: p.path };
  renderWalk({ Task: p.task, File: (p.path || "Scratch") + (p.creating ? " (new code)" : ""), Plan: "Your reviewed plan (" + plan.split("\n").filter((l) => l.trim()).length + " steps)" });
  $("code-run").disabled = true;
  try {
    await startJob({ kind: "code_fix", task, code: p.code, path: p.path, run_tests: p.run_tests }, { onEvent: codeEvent });
  } finally {
    $("code-run").disabled = false;
  }
});

// Run: the user's own Python, in the same sandbox as the tests (no files, network or programs; 5 s).
$("ide-run").addEventListener("click", async () => {
  const t = activeTab();
  const code = $("ide-editor").value;
  if (!code.trim()) return;
  const name = t ? t.path : "scratch.py";
  if (!(await confirmModal("Run " + name + " in the Python sandbox?\n\nFiles, network and other programs are blocked, and it stops after 5 seconds."))) return;
  codePane("term");
  const term = $("code-term");
  term.append(el("div", "$ python " + name + "   (sandbox)", "note"));
  const r = await api("POST", "/api/project/run", { code });
  if (!r.ok) term.append(el("div", r.data.error || "Could not run", "err"));
  else {
    if (r.data.stdout) term.append(el("div", r.data.stdout));
    if (r.data.status !== "ok") term.append(el("div", r.data.error + (r.data.line ? " (line " + r.data.line + ")" : ""), "err"));
    term.append(el("div", r.data.status === "ok" ? "Finished." : r.data.status === "timeout" ? "Stopped after 5 s." : "Failed.", "note"));
    if (r.data.status === "error" && r.data.line) goToLine(r.data.line);
  }
  term.scrollTop = term.scrollHeight;
});

function codeEvent(ev) {
  statusText(ev, $("code-status"));
  if (ev.agent) setCodeAgent(ev.agent);
  if (ev.trace) $("code-trace").append(el("li", ev.trace, traceClass(ev.trace)));
  if (!ev.done) return;
  CODE_AGENTS.forEach((a) => codeDone.add(a));
  codeActive = null;
  renderAgentList($("ide-agents"), CODE_AGENTS, null, codeDone);
  const b = ev.best;
  if (!b) {
    renderPlan(4);
    renderCodeTests(ev.checks, ev.tests);
    renderWalk({ Checks: ev.checks, Result: "No fix passed review. Nothing was changed." });
    $("code-status").textContent = "No fix passed review. See the team log.";
    return;
  }
  renderPlan(5);
  const stats = renderDiff(ev.original || "", b.code);
  renderCodeTests(ev.checks, ev.tests);
  renderWalk({
    Agents: (ev.coders || 2) + " coders wrote versions; the Inspector reviewed them; the Leader picked " + b.coder,
    Checks: ev.checks,
    "Open issues": b.open_bugs.length ? b.open_bugs.join("; ") : "None found",
    Changes: "+" + stats.add + " / −" + stats.del + " lines",
    Status: "Ready. Not applied yet.",
  });
  codePane("diff");
  if (!ide.fix) ide.fix = { tab: null, original: ev.original || "" };
  // The model drops the file's final newline; keep it so Apply changes only what was fixed.
  ide.fix.best = ide.fix.original.endsWith("\n") && !b.code.endsWith("\n") ? b.code + "\n" : b.code;
  $("ide-apply").hidden = false;
  $("code-status").textContent = "Best fix by " + b.coder + (b.open_bugs.length ? ". Open issues: " + b.open_bugs.join("; ") : ". No open bugs") + (b.innovative ? ". Praised as innovative." : ".");
  const where = ide.fix.tab ? " for " + ide.fix.tab.path.split("/").pop() : "";
  speak("The fix is ready" + where + ".");
}

// Puts a fix, or the code before it, where it belongs. False when what is there now stays.
async function placeFix(f, text, was) {
  // The file may have been closed, or closed and opened again, since the fix was asked for.
  if (f.tab) f.tab = ide.tabs.find((t) => t.path === f.tab.path) || f.tab;
  const now = f.tab ? f.tab.text : ide.active ? was : $("ide-editor").value;
  if (now !== was && !(await confirmModal("This code was changed since. Replace it and lose those changes?"))) return false;
  if (f.tab) {
    if (!(await writeFile(f.tab, text))) return false;
    if (!ide.tabs.includes(f.tab)) ide.tabs.push(f.tab);
  }
  ide.active = f.tab ? f.tab.path : null;
  renderTabs();
  showEditor(f.tab);
  if (!f.tab) {
    $("ide-editor").value = text;
    $("ide-save").disabled = !text.trim();
    updateGutter();
  }
  return true;
}

$("ide-apply").addEventListener("click", async () => {
  const f = ide.fix;
  if (!f || !f.best) return;
  const before = f.original.split("\n").length, after = f.best.split("\n").length;
  // A small model can return only part of a file; never replace a file with a fragment silently.
  if (after < before * 0.6 && !(await confirmModal("The fix has " + after + " lines and your code has " + before + ". It may be only part of the file. Apply anyway?"))) return;
  if (!(await placeFix(f, f.best, f.original))) return;
  if (f.tab) {
    $("code-status").textContent = "Applied to " + f.tab.path + ". Undo puts your version back.";
    renderWalk({ Status: "Applied to " + f.tab.path + " and saved." });
  } else {
    $("code-status").textContent = "Applied to the editor. Save to keep it as a file.";
    renderWalk({ Status: "Applied to the editor (not saved yet)." });
  }
  $("ide-apply").hidden = true;
  $("ide-undo").hidden = false;
});

$("ide-undo").addEventListener("click", async () => {
  const f = ide.fix;
  if (!f || !(await placeFix(f, f.original, f.best))) return;
  $("code-status").textContent = "Your version is back.";
  renderWalk({ Status: "Undone. Your version is back." });
  $("ide-undo").hidden = true;
  $("ide-apply").hidden = false;
});

// Line diff (longest common subsequence); fine for files of a few hundred lines.
function renderDiff(a, b) {
  const x = a ? a.split("\n") : [];
  const y = b.split("\n");
  const n = x.length, m = y.length;
  const L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = x[i] === y[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const rows = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && x[i] === y[j]) { rows.push(["same", "  " + x[i]]); i++; j++; }
    else if (j < m && (i >= n || L[i][j + 1] >= L[i + 1][j])) { rows.push(["add", "+ " + y[j]]); j++; }
    else { rows.push(["del", "- " + x[i]]); i++; }
  }
  $("code-diff").replaceChildren(...rows.map(([cls, text]) => el("div", text, cls)));
  return { add: rows.filter((r) => r[0] === "add").length, del: rows.filter((r) => r[0] === "del").length };
}

// ---------- drive (files on this laptop, WorkDrive-style) ----------

const drive = { area: "my", path: "", file: null, previewUrl: null };
const MAX_UPLOAD = 1000000; // the local server accepts bodies up to 1 MiB

function revokePreviewMedia() {
  if (drive.previewUrl) { URL.revokeObjectURL(drive.previewUrl); drive.previewUrl = null; }
  $("preview-img").hidden = true;
  $("preview-img").removeAttribute("src");
  $("preview-pdf").hidden = true;
  $("preview-pdf").removeAttribute("src");
}

document.querySelectorAll(".drive-area").forEach((b) => b.addEventListener("click", () => {
  drive.area = b.dataset.area;
  drive.path = "";
  $("drive-search").value = "";
  document.querySelectorAll(".drive-area").forEach((o) => o.setAttribute("aria-current", String(o === b)));
  loadDrive();
}));

const driveBaseArea = () => (drive.area === "trash-team" ? "team" : drive.area === "trash-my" ? "my" : drive.area);
const isTrashArea = () => drive.area === "trash-my" || drive.area === "trash-team";
const driveUrl = (route, extra) => "/api/drive" + route + "?area=" + driveBaseArea() + "&path=" + encodeURIComponent(extra === undefined ? drive.path : extra);
const joinPath = (dir, name) => (dir ? dir + "/" : "") + name;

let driveSearchSeq = 0;
async function loadDrive() {
  const seq = ++driveSearchSeq;
  revokePreviewMedia();
  $("drive-preview").hidden = true;
  const q = $("drive-search").value.trim();
  const inTrash = isTrashArea();
  $("drive-new-folder").hidden = inTrash;
  document.querySelector("label[for=drive-upload]").hidden = inTrash;
  if (inTrash) {
    const r = await api("GET", driveUrl("/trash"));
    if (seq !== driveSearchSeq) return;
    if (!r.ok) { $("drive-status").textContent = r.data.error || "Could not open trash"; return; }
    $("drive-crumbs").replaceChildren(el("li", drive.area === "trash-team" ? "Team trash" : "Trash"));
    const rows = r.data.items.map(trashRow);
    $("drive-list").replaceChildren(...rows);
    $("drive-empty").hidden = rows.length > 0;
    return;
  }
  if (q) {
    const r = await api("GET", driveUrl("/search") + "&q=" + encodeURIComponent(q));
    if (seq !== driveSearchSeq) return;
    if (!r.ok) { $("drive-status").textContent = r.data.error || "Search failed"; return; }
    $("drive-crumbs").replaceChildren(el("li", "Search: " + q));
    const rows = r.data.items.map((it) => driveRow({ name: it.path, dir: false, size: 0, modified: 0, confidential: it.confidential, fullPath: it.path }));
    $("drive-list").replaceChildren(...rows);
    $("drive-empty").hidden = rows.length > 0;
    return;
  }
  const r = await api("GET", driveUrl(""));
  if (seq !== driveSearchSeq) return;
  if (!r.ok) { $("drive-status").textContent = r.data.error || "Could not open the folder"; return; }
  renderCrumbs();
  const rows = r.data.entries.map(driveRow);
  $("drive-list").replaceChildren(...rows);
  $("drive-empty").hidden = rows.length > 0;
}

$("drive-search").addEventListener("input", () => { loadDrive(); });

function renderCrumbs() {
  const parts = drive.path ? drive.path.split("/") : [];
  const crumbs = [[drive.area === "team" ? "Team folders" : "My files", ""], ...parts.map((p, i) => [p, parts.slice(0, i + 1).join("/")])];
  $("drive-crumbs").replaceChildren(...crumbs.map(([label, path]) => {
    const li = el("li");
    const b = el("button", label);
    b.type = "button";
    b.addEventListener("click", () => { drive.path = path; loadDrive(); });
    li.append(b);
    return li;
  }));
}

function fmtSize(n) {
  return n < 1000 ? n + " B" : n < 1e6 ? (n / 1e3).toFixed(1) + " KB" : (n / 1e6).toFixed(1) + " MB";
}

function trashRow(t) {
  const tr = el("tr", null, t.dir ? "dir" : "");
  const nameCell = el("td");
  nameCell.append(el("span", t.orig_rel || t.name));
  const access = driveBaseArea() === "team" ? (t.confidential ? "Confidential" : "Team") : "Personal";
  const acts = el("td", null, "acts");
  if (!(driveBaseArea() === "team" && t.confidential && !me.admin)) {
    const res = el("button", "Restore", "ghost");
    res.type = "button";
    res.addEventListener("click", async () => {
      const r = await api("POST", driveUrl("/restore"), { id: t.id });
      $("drive-status").textContent = r.ok ? "Restored " + r.data.path + "." : (r.data.error || "Could not restore");
      loadDrive();
    });
    acts.append(res);
  }
  tr.append(nameCell, el("td", access), el("td", t.modified ? new Date(t.modified * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : ""), el("td", t.dir ? "—" : fmtSize(t.bytes)), acts);
  return tr;
}

function driveRow(e) {
  const tr = el("tr", null, e.dir ? "dir" : "");
  const fullPath = e.fullPath || joinPath(drive.path, e.name);
  const blocked = drive.area === "team" && e.confidential === true && !me.admin;
  const name = el("button", null, "name");
  name.type = "button";
  name.append(el("span", e.dir ? "▸" : "·", "ico"), document.createTextNode(e.name));
  name.addEventListener("click", () => {
    if (e.dir) { drive.path = fullPath; loadDrive(); } else { previewFile(e, tr, fullPath); }
  });
  const access = drive.area === "team" ? (e.confidential === true ? "Confidential" : "Team") : "Personal";
  const acts = el("td", null, "acts");
  if (!e.dir && !blocked) {
    const dl = el("button", "Download", "ghost");
    dl.type = "button";
    dl.addEventListener("click", () => downloadFile(fullPath, e.name));
    acts.append(dl);
  }
  if (!blocked) {
    const ren = el("button", "Rename", "ghost");
    ren.type = "button";
    ren.addEventListener("click", async () => {
      const next = await askModal("Rename or move", fullPath, "Enter new name or folder/name path");
      if (!next || next.trim() === fullPath) return;
      const r = await api("POST", driveUrl("/move"), { from: fullPath, to: next.trim() });
      $("drive-status").textContent = r.ok ? "Moved to " + next.trim() + "." : (r.data.error || "Could not move");
      loadDrive();
    });
    acts.append(ren);
    const del = el("button", "Delete", "ghost");
    del.type = "button";
    del.addEventListener("click", async () => {
      if (!(await confirmModal("Move “" + e.name + "” to the trash?"))) return;
      const r = await api("POST", driveUrl("/trash", fullPath));
      $("drive-status").textContent = r.ok ? "Moved to the trash." : (r.data.error || "Could not delete");
      loadDrive();
    });
    acts.append(del);
  }
  const nameCell = el("td");
  nameCell.append(name);
  tr.append(nameCell, el("td", access), el("td", e.modified ? new Date(e.modified * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : ""), el("td", e.dir ? "—" : fmtSize(e.size || 0)), acts);
  return tr;
}

const CODE_EXT = /\.(py|js|mjs|ts|tsx|jsx|rs|html|htm|css|scss|go|java|c|cpp|h|cs|php|rb|sh|sql)$/i;
const IMAGE_EXT = /\.(png|jpe?g|gif|webp)$/i;

async function previewFile(e, row, fullPath) {
  revokePreviewMedia();
  document.querySelectorAll("#drive-list tr").forEach((tr) => tr.removeAttribute("aria-selected"));
  row.setAttribute("aria-selected", "true");
  const path = fullPath || joinPath(drive.path, e.name);
  const file = drive.file = { path, name: e.name, text: null };
  $("drive-preview").hidden = false;
  $("preview-name").textContent = e.name;
  $("preview-answer").hidden = true;
  const r = await api("GET", driveUrl("/file", path));
  if (drive.file !== file) return; // another file was chosen meanwhile
  const text = r.ok && !r.data.binary ? r.data.text : null;
  const conf = r.data.confidential;
  const blocked = drive.area === "team" && conf === true && !me.admin;
  Object.assign(file, { text, saved: text, extracted: !!r.data.extracted, confidential: conf === true });
  stopEditing();
  const isImg = IMAGE_EXT.test(e.name);
  const isPdf = /\.pdf$/i.test(e.name);
  $("preview-text").hidden = false;
  if (isImg || (isPdf && text === null && !blocked)) {
    const media = await fetch(driveUrl("/preview", path), { headers: auth() }).then((res) => (res.ok ? res.blob() : null)).catch(() => null);
    if (drive.file !== file) return;
    if (media) {
      const url = URL.createObjectURL(media);
      drive.previewUrl = url;
      if (isImg) { $("preview-img").src = url; $("preview-img").hidden = false; $("preview-text").hidden = true; }
      else { $("preview-pdf").src = url; $("preview-pdf").hidden = false; $("preview-text").hidden = true; }
    }
  }
  $("preview-text").textContent = text === null
    ? (isPdf && blocked ? "This confidential PDF has no extracted text. Ask an administrator to open it." : (r.data.detail || "No preview for this file.") + (blocked ? "" : " Download it to open it."))
    : text.slice(0, 20000);
  $("preview-badge").hidden = conf === undefined;
  $("preview-badge").className = "badge-line" + (conf ? "" : " open");
  $("preview-badge").textContent = blocked
    ? ("View only — " + (r.data.viewer || me.name) + ". Cannot be downloaded or edited.")
    : (conf ? "Confidential (administrator access)." : "Not confidential: you can edit and download it.");
  $("preview-download").hidden = blocked;
  $("preview-edit").hidden = text === null || r.data.extracted || blocked;
  $("preview-flag").hidden = !(me.admin && drive.area === "team");
  $("preview-flag").textContent = conf ? "Mark not confidential" : "Mark confidential";
  $("preview-ask").hidden = text === null;
  $("preview-chart").hidden = text === null || me.kind !== "office" || !/\.csv$/i.test(e.name);
  $("preview-ide").hidden = !CODE_EXT.test(e.name) || blocked;
}

$("preview-close").addEventListener("click", () => { revokePreviewMedia(); $("drive-preview").hidden = true; });

function stopEditing() {
  $("preview-editing").hidden = true;
  $("preview-text").hidden = false;
}
$("preview-edit").addEventListener("click", () => {
  $("preview-editor").value = drive.file.saved;
  $("preview-text").hidden = true;
  $("preview-editing").hidden = false;
  $("preview-editor").focus();
});
$("preview-cancel").addEventListener("click", stopEditing);
$("preview-save").addEventListener("click", async () => {
  const f = drive.file;
  const text = $("preview-editor").value;
  const r = await api("POST", "/api/project/write", { root: "drive:" + drive.area, path: f.path, text, expect: f.saved });
  if (!r.ok) { $("drive-status").textContent = r.data.error || "Could not save"; return; }
  f.saved = f.text = text;
  $("preview-text").textContent = text.slice(0, 20000);
  stopEditing();
  $("drive-status").textContent = "Saved " + f.name + ".";
});
$("preview-flag").addEventListener("click", async () => {
  const f = drive.file;
  const r = await api("POST", driveUrl("/flag", f.path) + "&confidential=" + String(!f.confidential));
  $("drive-status").textContent = r.ok ? f.name + (r.data.confidential ? " is now confidential." : " is no longer confidential.") : (r.data.error || "Could not change it");
  if (r.ok) loadDrive();
});
$("preview-download").addEventListener("click", () => drive.file && downloadFile(drive.file.path, drive.file.name));

$("preview-ask").addEventListener("click", async () => {
  const f = drive.file;
  if (!f || f.text === null) return;
  const out = $("preview-answer");
  out.hidden = false;
  out.textContent = "Reading on this laptop…";
  if (me.kind === "office") {
    await startJob({ kind: "doc", task: "Summarise this document for the team in a few short points", text: f.text.slice(0, 12000) }, {
      onEvent: (ev) => { if (ev.answer) out.textContent = ev.answer; if (ev.error) out.textContent = "Error: " + ev.error; },
    });
  } else {
    let acc = "";
    await stream("/api/chat", { message: "Summarise this document in a few short points:\n\n" + f.text.slice(0, 6000) }, (ev) => {
      if (ev.delta) { acc += ev.delta; out.textContent = acc; }
      if (ev.done) out.textContent = ev.text;
      if (ev.error) out.textContent = "Error: " + ev.error;
    });
  }
});

$("preview-chart").addEventListener("click", () => {
  if (!drive.file || drive.file.text === null) return;
  show("canvas");
  $("canvas-text").value = drive.file.text;
  renderCsvChart(drive.file.text, true);
});

$("preview-ide").addEventListener("click", async () => {
  const path = drive.file.path;
  show(me.kind === "office" ? "ide" : "code");
  $("ide-root").value = drive.area === "team" ? "drive:team" : "drive:my";
  $("ide-folder").hidden = true;
  if (await openProject()) openFile(path);
});

async function downloadFile(path, name) {
  const res = await fetch(driveUrl("/raw", path), { headers: auth() }).catch(() => null);
  if (!res || !res.ok) { $("drive-status").textContent = "Could not download"; return; }
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

async function uploadFiles(files) {
  let ok = 0;
  const said = [];
  for (const f of files) {
    if (f.size > MAX_UPLOAD) { said.push(f.name + " is over 1 MB; files up to 1 MB for now."); continue; }
    const res = await fetch(driveUrl("/upload") + "&name=" + encodeURIComponent(f.name), { method: "POST", headers: auth({ "Content-Type": "application/octet-stream" }), body: f }).catch(() => null);
    if (res && res.ok) ok++;
    else said.push(f.name + ": " + (res ? (await res.json().catch(() => ({}))).error || "Upload failed" : UNREACHABLE));
  }
  if (ok) said.unshift("Uploaded " + ok + (ok === 1 ? " file." : " files."));
  $("drive-status").textContent = said.join(" ");
  loadDrive();
}

$("drive-upload").addEventListener("change", () => { uploadFiles([...$("drive-upload").files]); $("drive-upload").value = ""; });
$("drive-new-folder").addEventListener("click", async () => {
  const raw = await askModal("New folder", "", "Folder name");
  const name = (raw || "").trim();
  if (!name) return;
  const r = await api("POST", driveUrl("/folder") + "&name=" + encodeURIComponent(name));
  $("drive-status").textContent = r.ok ? "" : (r.data.error || "Could not create the folder");
  loadDrive();
});
const drop = $("drive-drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); uploadFiles([...e.dataTransfer.files]); });

// ---------- learn ----------

function planRows(plan) {
  return plan.items.map((it) => {
    const li = el("li");
    const a = el("a", it.title ? "Watch" : "Search YouTube");
    // Only YouTube's own pages are linked, whatever a plan says.
    if (String(it.url).startsWith("https://www.youtube.com/")) a.href = it.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    li.append(el("span", it.topic + (it.title ? " · " + it.title + " (" + it.channel + ")" : "")), el("span", it.minutes + " min", "mins"), a);
    return li;
  });
}

const planLine = (p) => p.items.length + " topics, " + p.minutes + " of " + p.budget + " minutes.";

// A plan asked for in chat or by voice.
async function learnFromChat(id, bubble) {
  const g = await followGoal(id, null);
  if (!g) return;
  const said = g.plan ? "Your learning plan is ready: " + planLine(g.plan) : (g.note || "Could not make a plan");
  bubble.append(el("p", said));
  if (g.plan) {
    const b = el("button", "Open the plan", "more");
    b.type = "button";
    b.addEventListener("click", () => { show("goals"); showGoal(g); });
    bubble.append(b);
  }
  speak(said);
}

// ---------- profile ----------

let profile = null;

async function loadProfile() {
  const r = await api("GET", "/api/profile");
  if (!r.ok) return;
  profile = r.data;
  const l = profile.learning;
  $("lp-pace").value = l.pace;
  $("lp-depth").value = l.depth;
  $("lp-max").value = l.max_session_minutes;
  $("lp-avoid").value = l.avoid.join(", ");
  document.querySelectorAll("input[name=lp-format]").forEach((c) => { c.checked = l.formats.includes(c.value); });
  $("code-style").textContent = profile.coding ? "Fixes follow your measured style (" + profile.coding.function_case + " names, " + profile.coding.indent + ")." : "";
}

$("learning-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const learning = {
    pace: $("lp-pace").value,
    depth: $("lp-depth").value,
    max_session_minutes: Number($("lp-max").value) || 180,
    avoid: $("lp-avoid").value.split(",").map((s) => s.trim()).filter(Boolean),
    formats: [...document.querySelectorAll("input[name=lp-format]:checked")].map((c) => c.value),
  };
  const r = await api("POST", "/api/profile", { learning });
  $("lp-saved").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
  if (r.ok) loadProfile();
});

$("style-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("style-result").textContent = "Measuring…";
  const r = await api("POST", "/api/profile/scan", { folder: $("style-folder").value, code: $("style-code").value });
  $("style-result").textContent = r.ok
    ? r.data.summary + "\n\nSampled " + r.data.coding.sampled_files + " file(s), " + r.data.coding.sampled_lines + " lines."
    : (r.data.error || "Could not measure");
  if (r.ok) loadProfile();
});

// ---------- canvas (office, non-coders) ----------

let csvRows = null;

$("canvas-file").addEventListener("change", async () => {
  const f = $("canvas-file").files[0];
  if (!f) return;
  if (f.size > 200000) { $("canvas-status").textContent = "That file is too large; keep documents under 200 KB."; return; }
  $("canvas-text").value = await f.text();
  renderCsvChart($("canvas-text").value, f.name.toLowerCase().endsWith(".csv"));
});
$("canvas-text").addEventListener("change", () => renderCsvChart($("canvas-text").value, false));

function parseCsv(text) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const cells = [];
    let cur = "", q = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (q) { if (c === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (c === '"') q = false; else cur += c; }
      else if (c === '"') q = true;
      else if (c === ",") { cells.push(cur.trim()); cur = ""; }
      else cur += c;
    }
    cells.push(cur.trim());
    rows.push(cells);
  }
  return rows;
}

function renderCsvChart(text, isCsv) {
  const rows = parseCsv(text);
  const looksCsv = isCsv || (rows.length > 2 && rows.every((r) => r.length === rows[0].length && r.length > 1));
  $("chart-wrap").hidden = true;
  csvRows = null;
  if (!looksCsv || rows.length < 2) return;
  const header = rows[0];
  const numeric = header.map((_, c) => rows.slice(1).every((r) => r[c] && !isNaN(Number(r[c].replace(/[%$,]/g, "")))));
  const cols = header.map((h, c) => [h, c]).filter(([, c]) => numeric[c]);
  if (!cols.length) return;
  csvRows = rows;
  $("chart-col").replaceChildren(...cols.map(([h, c]) => { const o = el("option", h); o.value = c; return o; }));
  $("chart-wrap").hidden = false;
  drawChart();
}

$("chart-col").addEventListener("change", drawChart);

function selectCanvasRow(rowNum) {
  const ta = $("canvas-text");
  const lines = ta.value.split(/\r?\n/);
  const idx = Math.max(0, Math.min(lines.length - 1, (Number(rowNum) || 1) - 1));
  const start = lines.slice(0, idx).reduce((a, l) => a + l.length + 1, 0);
  const end = start + (lines[idx] ? lines[idx].length : 0);
  ta.focus();
  ta.setSelectionRange(start, end);
}

function drawChart() {
  if (!csvRows) return;
  const c = Number($("chart-col").value);
  const data = csvRows.slice(1, 31).map((r, idx) => [r[0], Number(r[c].replace(/[%$,]/g, "")), idx + 2]);
  $("chart").replaceChildren(barChart(data, csvRows[0][c] + " by " + csvRows[0][0]));
}

// data: [label, value, document row]
function barChart(data, name) {
  const max = Math.max(...data.map((d) => Math.abs(d[1])), 1);
  const ns = "http://www.w3.org/2000/svg";
  const rowH = 24, labelW = 140, w = 640, h = data.length * rowH + 10;
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 " + w + " " + h);
  svg.setAttribute("role", "img");
  const title = document.createElementNS(ns, "title");
  title.textContent = name;
  svg.append(title);
  data.forEach(([label, v, rowNum], i) => {
    const y = i * rowH + 5;
    const g = document.createElementNS(ns, "g");
    g.setAttribute("class", "row-link");
    g.addEventListener("click", () => selectCanvasRow(rowNum));
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", "0"); t.setAttribute("y", String(y + 15)); t.textContent = String(label).slice(0, 22);
    const r = document.createElementNS(ns, "rect");
    r.setAttribute("x", String(labelW)); r.setAttribute("y", String(y + 3)); r.setAttribute("height", "16"); r.setAttribute("rx", "3");
    r.setAttribute("width", String(Math.max(1, (Math.abs(v) / max) * (w - labelW - 70))));
    const vt = document.createElementNS(ns, "text");
    vt.setAttribute("x", String(labelW + (Math.abs(v) / max) * (w - labelW - 70) + 6)); vt.setAttribute("y", String(y + 15)); vt.textContent = String(v);
    g.append(t, r, vt);
    svg.append(g);
  });
  return svg;
}

function renderCanvasVisual(v) {
  const box = $("canvas-visual");
  box.replaceChildren();
  if (!v || typeof v !== "object") { box.hidden = true; return; }
  const ns = "http://www.w3.org/2000/svg";
  if (v.kind === "table" && Array.isArray(v.rows)) {
    const tbl = el("table");
    if (Array.isArray(v.headers)) {
      const thead = el("thead");
      const tr = el("tr");
      v.headers.forEach((h) => tr.append(el("th", String(h))));
      tr.append(el("th", "Row"));
      thead.append(tr);
      tbl.append(thead);
    }
    const tbody = el("tbody");
    v.rows.slice(0, 50).forEach((r, idx) => {
      const tr = el("tr", null, "row-link");
      const cells = Array.isArray(r.cells) ? r.cells : (Array.isArray(r) ? r : []);
      const rowNum = Number(r.row) || (r.row === null ? 0 : idx + 1);
      cells.forEach((c) => tr.append(el("td", String(c))));
      tr.append(el("td", rowNum ? "L" + rowNum : ""));
      if (rowNum) tr.addEventListener("click", () => selectCanvasRow(rowNum));
      tbody.append(tr);
    });
    tbl.append(tbody);
    box.append(tbl);
    box.hidden = false;
  } else if (v.kind === "timeline" && Array.isArray(v.events) && v.events.length) {
    const items = v.events.slice(0, 20);
    const h = items.length * 36 + 20, w = 620;
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.setAttribute("role", "img");
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", "110"); line.setAttribute("x2", "110"); line.setAttribute("y1", "12"); line.setAttribute("y2", String(h - 12));
    line.setAttribute("stroke", "currentColor"); line.setAttribute("stroke-opacity", "0.3");
    svg.append(line);
    items.forEach((ev, i) => {
      const y = 24 + i * 36;
      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", "row-link");
      if (ev.row) g.addEventListener("click", () => selectCanvasRow(ev.row));
      const dt = document.createElementNS(ns, "text");
      dt.setAttribute("x", "4"); dt.setAttribute("y", String(y + 4)); dt.textContent = String(ev.date || "not stated").slice(0, 14);
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("cx", "110"); dot.setAttribute("cy", String(y)); dot.setAttribute("r", "5");
      const lb = document.createElementNS(ns, "text");
      lb.setAttribute("x", "126"); lb.setAttribute("y", String(y + 4)); lb.textContent = String(ev.label || "") + (ev.row ? " (row " + ev.row + ")" : "");
      g.append(dt, dot, lb);
      svg.append(g);
    });
    box.append(svg);
    box.hidden = false;
  } else if (v.kind === "flow" && Array.isArray(v.steps) && v.steps.length) {
    const steps = v.steps.slice(0, 16);
    const h = steps.length * 46 + 16, w = 520;
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.setAttribute("role", "img");
    steps.forEach((st, i) => {
      const y = 8 + i * 46;
      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", "row-link");
      if (st.row) g.addEventListener("click", () => selectCanvasRow(st.row));
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", "10"); rect.setAttribute("y", String(y)); rect.setAttribute("width", "360"); rect.setAttribute("height", "30"); rect.setAttribute("rx", "6");
      rect.setAttribute("fill", "none"); rect.setAttribute("stroke", "currentColor");
      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("x", "22"); txt.setAttribute("y", String(y + 20)); txt.textContent = String(st.label || st.id || "") + (st.row ? " (row " + st.row + ")" : "");
      g.append(rect, txt);
      svg.append(g);
      if (i + 1 < steps.length) {
        const arr = document.createElementNS(ns, "line");
        arr.setAttribute("x1", "190"); arr.setAttribute("x2", "190"); arr.setAttribute("y1", String(y + 30)); arr.setAttribute("y2", String(y + 46));
        arr.setAttribute("stroke", "currentColor");
        svg.append(arr);
      }
    });
    box.append(svg);
    box.hidden = false;
  } else if (v.kind === "chart" && Array.isArray(v.data)) {
    // Labels and numbers read from the document by code, never written by the model.
    $("chart-wrap").hidden = true;
    // The chart's colours belong to this class.
    const chart = el("div", null, "chart");
    chart.append(barChart(v.data.map((d) => [d.label, d.value, d.row]), String(v.title || "Chart")));
    box.append(chart);
    box.hidden = false;
  } else if (v.kind === "chart") {
    renderCsvChart($("canvas-text").value, true);
    if (Array.isArray(v.rows_used) && v.rows_used.length) {
      const p = el("p", "Rows used: ", "muted small");
      v.rows_used.slice(0, 20).forEach((rn) => {
        const b = el("button", "L" + rn, "ghost");
        b.type = "button";
        b.addEventListener("click", () => selectCanvasRow(rn));
        p.append(b, document.createTextNode(" "));
      });
      box.append(p);
      box.hidden = false;
    }
  } else {
    box.hidden = true;
  }
  // Found by code, because a model may forget a row.
  if (!box.hidden && v.left_out && v.left_out.length) box.append(el("p", "Not shown here: " + v.left_out.map((d) => "row " + d.row + " (" + d.label + ")").join(", ") + ".", "muted small"));
}

$("canvas-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  showPicture({});
  const g = await runGoal({ kind: "picture", mode: $("canvas-mode").value, text: $("canvas-ask").value || "Explain this for the team", material: $("canvas-text").value }, $("canvas-status"));
  if (g) showPicture(g);
});

function showPicture(g) {
  $("canvas-status").textContent = g.note || "";
  $("canvas-answer").textContent = g.answer || g.draft || "";
  $("canvas-trust").textContent = goalTrust(g);
  renderCanvasVisual(g.picture);
}

function canvasEvent(ev) {
  statusText(ev, $("canvas-status"));
  if (ev.visual) renderCanvasVisual(ev.visual);
  if (ev.answer) $("canvas-answer").textContent = ev.answer;
}

// ---------- agent team (office) ----------

const TEAM = ["Leader", "Auditor", "Follower"];
const teamDone = new Set();
let teamActive = null;

function resetTeam() {
  $("agents-trace").replaceChildren();
  $("agents-answer").textContent = "";
  $("agents-answer").hidden = true;
  teamDone.clear();
  teamActive = null;
  renderAgentList($("team-agents"), TEAM, null, teamDone);
}

$("open-agents-btn").addEventListener("click", () => { show("agents"); resetTeam(); });

$("agents-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  resetTeam();
  await startJob({ kind: "agents", task: $("agents-task").value }, { onEvent: agentsEvent });
});

async function agentsEvent(ev) {
  statusText(ev, $("agents-status"));
  if (ev.agent) {
    if (teamActive && teamActive !== ev.agent) teamDone.add(teamActive);
    teamActive = ev.agent;
    renderAgentList($("team-agents"), TEAM, teamActive, teamDone);
  }
  if (ev.trace) $("agents-trace").append(el("li", ev.trace, traceClass(ev.trace)));
  if (ev.answer) { $("agents-answer").textContent = ev.answer; $("agents-answer").hidden = false; speak(ev.answer); }
  if (ev.done) {
    TEAM.forEach((a) => teamDone.add(a));
    teamActive = null;
    renderAgentList($("team-agents"), TEAM, null, teamDone);
  }
  if (ev.needs_approval) {
    $("agents-status").textContent = "The Leader stopped a step it judged irreversible.";
    const task = $("agents-task").value.trim();
    if (task) {
      if (me && me.kind === "office" && !me.admin) {
        if (await confirmModal("The agents marked a step of this task as irreversible.\n\nSend this request to an administrator for approval?")) {
          const r = await api("POST", "/api/jobs", { kind: "agents", task, submit_for_approval: true });
          $("agents-status").textContent = (r.data && r.data.error) || "Sent to your administrator";
          refreshJobs();
        }
      } else if (await confirmModal("The agents marked a step of this task as irreversible and stopped it.\n\nApprove it as " + me.name + " and run again?")) {
        resetTeam();
        startJob({ kind: "agents", task, approved: true }, { onEvent: agentsEvent });
      }
    }
  }
}

// ---------- hub (office) ----------

let channel = "general";
let lastMsg = 0;
let hubTimer = null;
// Last message read per channel, remembered across reloads for this user on this browser.
const seenKey = () => "maya_seen_" + (me ? me.name : "");
function seenChannels() {
  try { return JSON.parse(localStorage.getItem(seenKey()) || "{}") || {}; } catch (_) { return {}; }
}
function markSeen(c, id) {
  const seen = seenChannels();
  if ((seen[c] || 0) >= id) return;
  seen[c] = id;
  try { localStorage.setItem(seenKey(), JSON.stringify(seen)); } catch (_) { /* private mode: unread marks reset on reload */ }
}

function renderMessageText(text) {
  const div = el("div");
  const parts = String(text || "").split(/(@[A-Za-z0-9_-]+)/g);
  for (const p of parts) {
    if (p.startsWith("@") && p.length > 1) div.append(el("span", p, "mention"));
    else div.append(document.createTextNode(p));
  }
  return div;
}

async function loadChannels() {
  const r = await api("GET", "/api/hub/channels").catch(() => ({ ok: false }));
  if (!r.ok) { hubTimer = setTimeout(() => { if (current === "hub") loadChannels(); }, 3000); return; }
  const latest = r.data.latest || {};
  const seenAll = seenChannels();
  $("channel-list").replaceChildren(...r.data.channels.map((c) => {
    const li = el("li");
    const b = el("button", "# " + c);
    b.type = "button";
    if (c === channel) b.setAttribute("aria-current", "true");
    const seen = seenAll[c] || 0;
    if (c !== channel && (latest[c] || 0) > seen) {
      b.append(el("span", "unread", "unread-pill"));
    }
    b.addEventListener("click", () => { channel = c; loadChannels(); });
    li.append(b);
    return li;
  }));
  $("channel-title").textContent = "# " + channel;
  lastMsg = 0;
  $("message-list").replaceChildren();
  loadMessages();
}

async function loadMessages() {
  clearTimeout(hubTimer);
  if (current !== "hub" || !token) return;
  const from = channel, after = lastMsg;
  const r = await api("GET", "/api/hub/messages?channel=" + encodeURIComponent(from) + "&after=" + after);
  // Another channel was opened, or a second look got here first; that one looks again.
  if (from !== channel || after !== lastMsg) return;
  if (!r.ok && !r.status) $("conn-banner").hidden = false;
  if (r.ok) {
    $("conn-banner").hidden = true;
    const myTag = me ? "@" + me.name.toLowerCase() : "";
    for (const m of r.data.messages) {
      const mentionedMe = myTag && String(m.text || "").toLowerCase().includes(myTag);
      const li = el("li", null, mentionedMe ? "mentioned" : "");
      li.append(el("span", m.author, "author"), el("span", new Date(m.unix_time * 1000).toLocaleString(), "time"), renderMessageText(m.text));
      $("message-list").append(li);
      lastMsg = m.id;
      markSeen(channel, m.id);
    }
    if (r.data.messages.length) $("message-list").scrollTop = $("message-list").scrollHeight;
  }
  clearTimeout(hubTimer);
  hubTimer = setTimeout(loadMessages, 3000);
}

$("channel-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/hub/channels", { name: $("channel-name").value.trim() });
  if (r.ok) { channel = $("channel-name").value.trim(); $("channel-name").value = ""; loadChannels(); }
  else await alertModal(r.data.error || "Could not add the channel");
});

$("post-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/hub/messages", { channel, text: $("post-text").value });
  if (r.ok) { $("post-text").value = ""; loadMessages(); }
});

$("digest-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  showNotes({});
  const g = await runGoal({ kind: "meeting", text: $("digest-title").value || "Meeting", material: $("digest-text").value }, $("digest-status"));
  if (g) showNotes(g);
});

// The notes stay on the page until the user posts them.
function showNotes(g) {
  $("digest-answer").hidden = !g.answer && !g.draft;
  $("digest-answer").textContent = g.answer || g.draft || "";
  $("digest-trust").textContent = goalTrust(g);
  $("digest-status").textContent = g.posted_to ? "Posted to #" + g.posted_to + "." : g.note || "";
  const to = channel;
  $("digest-post").hidden = !g.answer || !!g.posted_to;
  $("digest-post").textContent = "Post to #" + to;
  $("digest-post").onclick = async () => {
    $("digest-post").disabled = true;
    const r = await api("POST", "/api/goals/" + g.id + "/post", { channel: to }).catch(() => ({ ok: false, data: {} }));
    $("digest-post").disabled = false;
    if (!r.ok) { $("digest-status").textContent = r.data.error || "Could not post"; return; }
    showNotes(r.data);
    loadMessages();
  };
}

// ---------- settings: computer action history ----------

const ACTION_WORD = { done: "Allowed", declined: "Refused", stale: "Replaced", expired: "Expired", blocked: "Blocked", failed: "Failed" };
async function loadActions() {
  const r = await api("GET", "/api/actions").catch(() => ({ ok: false }));
  if (!r.ok) return;
  const items = r.data.actions || [];
  $("actions-list").replaceChildren(...(items.length
    ? items.map((a) => el("li", new Date(a.unix_time * 1000).toLocaleString() + " · " + (ACTION_WORD[a.status] || a.status) + " · " + a.summary, "action-" + a.status))
    : [el("li", "No computer actions yet.")]));
}

// ---------- other apps on this computer ----------

function showConnect(c) {
  $("connect-card").hidden = !c.available;
  $("connect-state").textContent = c.on ? "On since " + new Date(c.since * 1000).toLocaleString() + "." : "Off. No app can read your files through Maya.";
  $("connect-on").textContent = c.on ? "Make a new key" : "Turn on";
  $("connect-off").hidden = !c.on;
  $("connect-key-box").hidden = !c.key;
  $("connect-key").value = c.key || "";
  $("connect-address").value = location.origin + "/mcp";
}

async function loadConnect() {
  const r = await api("GET", "/api/connect");
  if (r.ok) showConnect(r.data);
}

async function setConnect(on) {
  const r = await api("POST", "/api/connect", { on });
  if (r.ok) showConnect(r.data);
  $("connect-status").textContent = !r.ok ? r.data.error || "Could not change this" : on ? "On. An earlier key no longer works." : "Turned off.";
}
$("connect-on").addEventListener("click", () => setConnect(true));
$("connect-off").addEventListener("click", () => setConnect(false));

$("stop-everything").addEventListener("click", async () => {
  $("stop-everything").disabled = true;
  await api("POST", "/api/stop-all", {});
  $("stop-everything").disabled = false;
  await refreshJobs();
});

function renderGrants(items) {
  const rows = (items || []).map((g) => {
    const li = el("li", "", "row");
    li.append(el("span", g.name || g.key));
    const b = el("button", "Remove", "ghost");
    b.type = "button";
    b.addEventListener("click", async () => {
      const res = await api("POST", "/api/grants/forget", { key: g.key }).catch(() => ({ ok: false }));
      if (res.ok) renderGrants(res.data.grants);
    });
    li.append(b);
    return li;
  });
  $("grants-list").replaceChildren(...(rows.length ? rows : [el("li", "Nothing remembered yet.")]));
}

async function loadGrants() {
  const card = $("grants-card");
  if (me.kind !== "personal") {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  const r = await api("GET", "/api/grants").catch(() => ({ ok: false }));
  if (r.ok) renderGrants(r.data.grants);
}

// ---------- models ----------

const RUNS = { card: "Runs on the graphics card", memory: "Uses the card and memory", disk: "Reads from the disk while it answers: expect minutes, not seconds" };
const runsText = (m) => m.fit === "Won't fit" ? "This computer can't run it" : RUNS[m.runs_from] || "";
const speedText = (m) => m.speed ? "Last answer here: " + m.speed.toFixed(1) + " tokens a second" : "";
const modelText = (m) => [m.id, gb(m.bytes), runsText(m), speedText(m)].filter(Boolean).join(" · ");

async function loadModels() {
  const r = await api("GET", "/api/models").catch(() => ({ ok: false }));
  if (!r.ok) return;
  const can = r.data.can_change;
  for (const id of ["models-form", "convert-form", "idle-form"]) $(id).hidden = !can;
  $("dl-card").hidden = !(can && r.data.can_download);
  $("idle-minutes").value = r.data.idle_minutes || 0;
  $("apps-card").hidden = !r.data.address;
  $("api-address").textContent = r.data.address || "";
  const button = (text, run) => {
    const b = el("button", text, "ghost");
    b.type = "button";
    b.addEventListener("click", run);
    return b;
  };
  const models = r.data.models || [];
  const row = (m) => {
    const li = el("li", "", "row");
    li.append(el("span", modelText(m)));
    if (m.in_use && !m.loaded) li.append(el("span", "Its memory is free. The next question loads it again.", "muted small"));
    if (!can) return li;
    if (m.in_use && m.loaded) li.append(button("Free the memory", () => changeModel("unload", {}, "Freeing the memory…")));
    if (m.in_use) return li;
    li.append(button("Use", () => changeModel("use", { id: m.id }, "Loading the model…")));
    if (m.added) li.append(button("Remove from list", () => changeModel("remove", { id: m.id }, "Removing…")));
    if (m.downloaded && r.data.can_download) li.append(button("Delete", () => deleteModel(m)));
    return li;
  };
  const fill = (id, list, none) => $(id).replaceChildren(...(list.length ? list.map(row) : [el("li", none)]));
  fill("models-current", models.filter((m) => m.in_use), "No model is in use. Choose one below.");
  fill("models-list", models.filter((m) => !m.in_use), models.length ? "No other models." : "No models found yet. Add a folder, or download one: its size is shown first.");
  fill("pc-models-list", models, "No models found yet. Choose your models folder above, or download one later on the Models page.");
}

async function deleteModel(m) {
  const name = await askModal("Delete this model?", "", "This removes the " + gb(m.bytes) + " Maya downloaded from the disk. To delete it, type its name: " + m.id);
  if (name) await changeModel("delete", { id: m.id, name_again: name }, "Deleting…");
}

async function changeModel(action, body, waiting) {
  const say = (text) => { $("models-status").textContent = $("pc-model-status").textContent = text; };
  say(waiting);
  const r = await api("POST", "/api/models/" + action, body).catch(() => ({ ok: false, data: {} }));
  say(r.ok ? "" : (r.data.error || "That didn't work."));
  if (r.ok && action === "add") $("models-path").value = "";
  await loadModels();
}

$("idle-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  changeModel("idle", { minutes: Number($("idle-minutes").value) }, "Saving…");
});

$("models-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  changeModel("add", { path: $("models-path").value }, "Adding…");
});

// ---------- what Maya has learned ----------

function showTaste(t) {
  $("taste-length").value = t.length;
  $("taste-avoid").value = t.avoid;
  $("taste-paused").checked = !!t.paused;
  const rows = (t.topics || []).map((topic) => {
    const li = el("li", "", "row");
    const b = el("button", "Forget", "ghost");
    b.type = "button";
    b.addEventListener("click", () => changeTaste("DELETE", "/api/taste/" + topic));
    li.append(el("span", topic), b);
    return li;
  });
  $("taste-topics").replaceChildren(...(rows.length ? rows : [el("li", "No topics yet.")]));
}

async function changeTaste(method, url, body) {
  const r = await api(method, url, body).catch(() => ({ ok: false, data: {} }));
  $("taste-status").textContent = r.ok ? "" : (r.data.error || "That didn't work.");
  if (r.ok) showTaste(r.data);
}

const loadTaste = () => changeTaste("GET", "/api/taste");

$("taste-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  changeTaste("POST", "/api/taste", { length: $("taste-length").value, avoid: $("taste-avoid").value, paused: $("taste-paused").checked });
});

$("taste-forget").addEventListener("click", () => changeTaste("DELETE", "/api/taste"));

// ---------- goals ----------

let goalId = "", goalTimer = null, goalPicks = {};
// The open goal's live feed, and what the steps looked like when they were last drawn.
let goalLive = null, goalDrawn = "", goalTurn = 0;

function stopLive() {
  clearTimeout(goalTimer);
  if (goalLive) goalLive.abort.abort();
  goalLive = null;
}

// Shows a running goal as it changes. When the feed ends or breaks, the goal is asked for again.
async function followLive(id) {
  if (goalLive && goalLive.id === id) return;
  stopLive();
  const mine = goalLive = { id, abort: new AbortController() };
  let heard = false;
  await stream("/api/goals/" + id + "/live", undefined, (g) => {
    if (goalLive !== mine || g.id !== id) return;
    heard = true;
    showGoal(g);
  }, mine.abort.signal, "GET");
  if (goalLive !== mine) return;
  goalLive = null;
  goalTimer = setTimeout(() => openGoal(id), heard ? 0 : 1500);
}

// Waits for a goal to finish and returns it; null when the page can't reach it.
async function followGoal(id, status) {
  for (;;) {
    const r = await api("GET", "/api/goals/" + id).catch(() => ({ ok: false, data: {} }));
    if (!r.ok) {
      if (status) status.textContent = (r.data && r.data.error) || "Lost sight of this goal. It is listed in the Agent space.";
      return null;
    }
    if (r.data.state !== "running") return r.data;
    const now = (r.data.steps || []).find((s) => s.status === "running");
    if (status) status.textContent = "Working" + (now && now.place ? " on " + now.place : "") + "…";
    await new Promise((go) => setTimeout(go, 1500));
  }
}

// Plans and starts a goal in one go, for pages whose button already says what will happen.
async function runGoal(body, status) {
  status.textContent = "Planning…";
  const fail = (r) => { status.textContent = (r.data && r.data.error) || "Could not start"; return null; };
  const made = await api("POST", "/api/goals", body).catch(() => ({ ok: false, data: {} }));
  if (!made.ok) return fail(made);
  const started = await api("POST", "/api/goals/" + made.data.id + "/start", {}).catch(() => ({ ok: false, data: {} }));
  if (started.ok) refreshJobs();
  return started.ok ? followGoal(made.data.id, status) : fail(started);
}

// How far a result can be trusted, in plain words.
function goalTrust(g) {
  if (g.draft) return "The checker refused this draft. It passed the fixed rules, and a strict checker can also refuse right work, so compare it with the original before you use it.";
  if (!g.answer) return "";
  if (g.kind === "learn") return "The times were added up by Maya. The choice of topics is the model's own.";
  const rules = { files: "Its numbers were found in the files or follow from them. ", picture: "Its numbers were found in the document. ", meeting: "Its numbers and the people named for actions were found in the transcript. " }[g.kind] || "";
  const partly = g.partly_read ? " The checker could read only part of the original." : "";
  if (g.tests_passed) return "Passed your tests (" + g.tests_passed + "). Only what they cover is proven.";
  if (g.state === "not checked") return rules + (rules ? "The rest is not checked. " : "Not checked. ") + "The model in use approves wrong answers too, so this may be wrong. Choose a bigger model on the Models page.";
  return (rules || "Not tested. ") + (g.same_model_check ? "The same model wrote and checked this" : "Only a model checked " + (rules ? "the rest" : "this")) + ", so it can be wrong." + partly;
}

async function loadGoals() {
  const r = await api("GET", "/api/goals").catch(() => ({ ok: false }));
  if (!r.ok) return;
  markReady((r.data.goals || []).filter((g) => g.ready).length);
  showPlans(r.data.plans || []);
  $("goal-list").replaceChildren(...(r.data.goals || []).map((g) => {
    const more = g.state === "running" ? "" : g.ready ? " · ready for you to read" : g.later ? " · " + laterText(g.later) : g.to_apply ? " · waiting for you to apply it" : "";
    const b = el("button", g.text + " · " + g.state + more, "ghost");
    b.type = "button";
    b.addEventListener("click", () => openGoal(g.id));
    const li = el("li");
    li.append(b);
    return li;
  }));
}

function placeSelect(places, value, label, onChange) {
  const select = el("select");
  select.setAttribute("aria-label", label);
  select.append(...[{ id: "", name: "Automatic" }, ...places].map((p) => {
    const o = el("option", p.name);
    o.value = p.id;
    return o;
  }));
  select.value = value || "";
  select.addEventListener("change", () => onChange(select.value));
  return select;
}

const cents = (c) => Math.round(c * 10) / 10 + " cents";
const clock = (secs) => Math.floor(secs / 60) + ":" + String(Math.floor(secs % 60)).padStart(2, "0");

function limitBar(name, value, max, text) {
  const bar = el("meter");
  bar.max = max;
  bar.value = value;
  bar.high = max * 0.8;
  bar.setAttribute("aria-label", name);
  const label = el("span", name + " " + text, "muted small");
  const box = el("div", null, "limit");
  box.append(label, bar);
  return box;
}

const STEP_STATE = { pending: "Waiting", running: "Working", verified: "Done", failed: "Stopped", stale: "Again" };

// What backs a finished step, in a word or two.
function proof(g, s) {
  if (s.status !== "verified" || s.agent !== "Auditor") return "";
  if (g.tests_passed) return "Passed " + g.tests_passed + (g.tests_passed === 1 ? " test" : " tests");
  if (g.state === "not checked") return "Not checked";
  if (s.no_model) return "Fixed rules";
  return g.same_model_check ? "Checked by the same model" : "Checked by another model";
}

const AGENT = { Retriever: "File finder", Action: "Sender" };
const stepName = (s) => (AGENT[s.agent] || s.agent) + (s.for ? " for " + s.for : "");

function stepButton(text, label, key, run) {
  const b = el("button", text, "ghost small-btn");
  b.type = "button";
  b.dataset.key = key;
  b.setAttribute("aria-label", label);
  b.addEventListener("click", run);
  return b;
}

// What the user can do with one step now.
function stepButtons(g, s) {
  const row = el("div", null, "step-do"), open = s.status !== "verified";
  const steer = (text, what) => stepButton(text, text + " " + stepName(s), s.id + ":" + what, () => steerStep(s.id, what));
  if (g.mine !== false && open) {
    if (s.paused) row.append(steer("Resume", "resume"));
    else if (g.state === "running") row.append(steer("Pause", "pause"), steer("Cancel", "cancel"));
  }
  if (!open && s.version) row.append(stepButton("Result", "Result of " + stepName(s), s.id + ":result", () => openResult(s)));
  return row;
}

async function steerStep(step, what) {
  const id = goalId;
  const r = await api("POST", "/api/goals/" + id + "/steps/" + step + "/" + what, what === "resume" ? { placements: goalPicks } : {});
  if (goalId !== id) return;
  if (!r.ok) { $("goal-note").textContent = r.data.error || "Could not do that"; return; }
  showGoal(r.data);
  refreshJobs();
  if (r.data.state === "running") followLive(id);
}

// ---------- one step's result, and the user's own version of it ----------

let resultOf = null;

async function openResult(s) {
  const id = goalId;
  const r = await api("GET", "/api/goals/" + id + "/steps/" + s.id + "/result");
  if (goalId !== id) return;
  if (!r.ok) { $("goal-note").textContent = r.data.error || "Could not show it"; return; }
  resultOf = { goal: id, step: s.id, version: r.data.version };
  $("goal-result").hidden = false;
  $("goal-result-title").textContent = "Result of " + stepName(s) + (s.id.startsWith("part") ? ": " + s.goal.split("\n")[0] : "") + (r.data.version > 1 ? ", version " + r.data.version : "");
  $("goal-result-text").value = r.data.text;
  $("goal-result-text").readOnly = !r.data.can_edit;
  $("goal-result-save").hidden = !r.data.can_edit;
  $("goal-result-help").textContent = r.data.can_edit ? "You can change this. Steps that used the old text run again with yours." : "";
  $("goal-result-status").textContent = "";
  $("goal-result-text").focus();
}

function closeResult() {
  resultOf = null;
  $("goal-result").hidden = true;
}

$("goal-result-close").addEventListener("click", closeResult);
$("goal-result-save").addEventListener("click", async () => {
  const at = resultOf;
  if (!at) return;
  const r = await api("POST", "/api/goals/" + at.goal + "/steps/" + at.step + "/edit", { text: $("goal-result-text").value, version: at.version });
  if (resultOf !== at) return;
  // What was typed stays in the box when it can't be saved.
  if (!r.ok) { $("goal-result-status").textContent = r.data.error || "Could not save it"; return; }
  closeResult();
  showGoal(r.data);
});

// ---------- what the agents did ----------

const TOOL_WORDS = { FindFiles: "look for files", ReadFile: "read", RunTests: "run your tests", FindVideos: "look for videos", LockFile: "keep for this goal", ChangeFile: "change", PostMessage: "post to", SaveFile: "save", Edit: "change the result of" };
const DECISION_WORDS = { Allowed: "allowed", Asked: "asked you", Approved: "you approved", Started: "started", Done: "done", Failed: "failed", Refused: "refused" };

function logLine(l, steps) {
  const who = l.who ? AGENT[l.who] || l.who : "You";
  // The user's own changes name a version of a step's result.
  const of = l.tool === "Edit" && steps.find((s) => s.id === l.target.split(".")[0]), target = of ? stepName(of) : l.target;
  const text = new Date(l.at * 1000).toLocaleTimeString() + "  " + who + ": " + (TOOL_WORDS[l.tool] || l.tool) + (target ? " " + target : "") + ", " + (DECISION_WORDS[l.decision] || l.decision) + (l.detail ? ". " + l.detail : "");
  return el("li", text, l.decision === "Failed" || l.decision === "Refused" ? "bad" : "");
}

// ---------- the user's OK for sending or saving ----------

function showAsk(g) {
  const a = g.ask, post = a && a.tool === "PostMessage";
  $("goal-ask").hidden = !a;
  $("goal-done").hidden = !g.sent;
  $("goal-done").textContent = g.sent || "";
  if (!a) return;
  $("goal-ask-title").textContent = post ? "Post the text above to " + a.target + "?" : "Save the text above as " + a.target + " in your files?";
  $("goal-ask-note").textContent = (a.detail ? a.detail + " " : "") + (a.confidential ? (post ? "It was written from confidential files, and everyone in " + a.target + " will see it. " : "It was written from confidential files, and the new file will not be marked confidential. ") : "") + "Your OK counts for exactly this text. If the text changes, you are asked again.";
  $("goal-ask-yes").textContent = post ? "Approve and post" : "Approve and save";
  const answer = (allow) => async () => {
    $("goal-ask-yes").disabled = $("goal-ask-no").disabled = true;
    const id = g.id, r = await api("POST", "/api/goals/" + id + "/steps/" + a.step + "/decide", { key: a.key, allow });
    $("goal-ask-yes").disabled = $("goal-ask-no").disabled = false;
    if (goalId !== id) return;
    if (r.ok) await openGoal(id);
    else $("goal-note").textContent = r.data.error || "Could not do that";
  };
  $("goal-ask-yes").onclick = answer(true);
  $("goal-ask-no").onclick = answer(false);
}

// ---------- who plans, and plans the user kept ----------

function showPlanned(g) {
  const p = g.planned;
  $("goal-planned").hidden = !p;
  $("goal-planned").textContent = !p ? "" : p.by === "model" ? "A model suggested these steps. Maya checked them and added the last check."
    : p.by === "saved" ? "Follows a plan you kept" + (p.name ? ": " + p.name : "") + "."
    : "This is the standard plan" + (p.why ? ", because " + p.why : "") + ".";
  $("goal-keep").hidden = !(p && p.can_keep);
}

function showPlans(plans) {
  const chosen = $("goal-planner").value;
  $("goal-planner").replaceChildren(...[["", "Maya's standard plan"], ["model", "Let the model suggest a plan"], ...plans.map((p) => [p.id, "Plan I kept: " + p.name])].map(([id, name]) => {
    const o = el("option", name);
    o.value = id;
    return o;
  }));
  $("goal-planner").value = chosen === "model" || plans.some((p) => p.id === chosen) ? chosen : "";
  $("goal-kept").replaceChildren(...plans.map((p) => {
    const li = el("li", null, "row"), drop = el("button", "Remove", "ghost small-btn");
    li.append(el("span", p.name + (p.used ? ": right the first time in " + p.passed + " of " + p.used + " uses" : ": not used again yet")));
    li.title = p.steps.join("\n");
    drop.type = "button";
    drop.setAttribute("aria-label", "Remove the plan " + p.name);
    drop.addEventListener("click", async () => { if ((await api("DELETE", "/api/plans/" + p.id)).ok) await loadGoals(); });
    li.append(drop);
    return li;
  }));
}
showPlans([]);

$("goal-keep").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!(await changeGoal("keep", { name: $("goal-keep-name").value }, "Could not keep it"))) return;
  $("goal-keep-name").value = "";
  await loadGoals();
});

// How long a step has worked and how much it wrote, so it is never silent.
function liveText(s) {
  const l = s.live;
  if (!l) return "";
  return clock(l.seconds) + (l.words ? ", " + l.words + " words" : "") + (l.quiet >= 20 ? ", nothing new for " + clock(l.quiet) : "");
}

function stepCard(g, s) {
  const card = el("div", null, "step");
  const shown = proof(g, s), unsure = shown === "Not checked";
  // Finished is not the same as approved, so this step must not look green.
  card.dataset.state = unsure ? "unsure" : s.paused ? "paused" : s.status;
  const head = el("div", null, "step-head");
  head.append(el("strong", stepName(s)), el("span", unsure ? "Finished" : s.paused ? "Paused" : STEP_STATE[s.status] || s.status, "muted small"));
  card.append(head);
  // In a suggested plan the agent's name alone doesn't say what the step is for.
  if (s.id.startsWith("part") && s.goal) card.append(el("span", s.goal.split("\n")[0], "step-goal small"));
  card.append(el("span", s.problem || s.place, s.problem ? "chip bad" : s.left_computer ? "chip away" : "chip"));
  if (s.read) {
    const cut = g.all_tokens > 0 && s.read_tokens < g.all_tokens ? ", " + Math.max(1, Math.round((100 * s.read_tokens) / g.all_tokens)) + "% of the text" : "";
    card.append(el("span", (s.left_computer ? "Sent " : "Read ") + s.read + (g.all_notes ? " of " + g.all_notes : "") + " notes" + cut, "muted small"));
  }
  if (s.file) card.append(el("span", "Keeps " + s.file + " until this goal ends", "chip"));
  if (s.live) {
    const now = el("span", liveText(s), "step-now small"), tail = el("p", s.live.tail, "step-tail");
    now.dataset.live = s.id;
    tail.dataset.live = s.id;
    // Read aloud it would never stop.
    tail.setAttribute("aria-hidden", "true");
    goalNow.set(s.id, { now, tail });
    card.append(now, tail);
  }
  if (shown) card.append(el("span", shown, unsure ? "chip warn" : "chip ok"));
  if (!s.no_model && s.status === "pending" && g.state !== "running" && (g.places || []).length > 1) {
    card.append(placeSelect(g.places, goalPicks[s.id], "Model for " + s.agent, (v) => { goalPicks[s.id] = v; }));
  }
  if (s.left_computer) {
    const b = el("button", "What was sent", "ghost small-btn");
    b.type = "button";
    b.addEventListener("click", async () => {
      const r = await api("GET", "/api/goals/" + goalId + "/steps/" + s.id + "/sent").catch(() => ({ ok: false, data: {} }));
      $("goal-sent").hidden = false;
      $("goal-sent").textContent = r.ok ? r.data.text : (r.data.error || "Could not show it");
    });
    card.append(b);
  }
  const buttons = stepButtons(g, s);
  if (buttons.children.length) card.append(buttons);
  return card;
}

// The times and words of running steps, updated in place. Drawing the cards again each time would
// take the focus away and lose a click that is half done.
const goalNow = new Map();

function drawSteps(g) {
  const looks = JSON.stringify([g.id, g.state, g.mine, g.places, g.tests_passed, g.same_model_check, g.all_notes, g.all_tokens, g.steps.map((s) => ({ ...s, live: !!s.live }))]);
  if (looks === goalDrawn) {
    for (const s of g.steps) {
      const at = s.live && goalNow.get(s.id);
      if (at) { at.now.textContent = liveText(s); at.tail.textContent = s.live.tail; }
    }
    return;
  }
  goalDrawn = looks;
  goalNow.clear();
  const held = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.key : "";
  $("goal-steps").replaceChildren(...goalGraph(g));
  const again = held && [...$("goal-steps").querySelectorAll("button")].find((b) => b.dataset.key === held);
  if (again) again.focus();
}

// Steps that wait for nothing are on top; each other step is one row below the last one it waits for.
function goalGraph(g) {
  const at = new Map(), rows = [];
  for (const s of g.steps) {
    const row = 1 + Math.max(-1, ...(s.after || []).map((id) => (at.has(id) ? at.get(id).row : -1)));
    (rows[row] = rows[row] || []).push(s);
    at.set(s.id, { row, col: rows[row].length - 1, name: stepName(s) });
  }
  const middle = (p) => String((100 * (p.col + 0.5)) / rows[p.row].length);
  return rows.flatMap((row, i) => {
    const level = el("ol", null, "level");
    level.append(...row.map((s) => {
      const li = el("li"), card = stepCard(g, s);
      const after = (s.after || []).filter((id) => at.has(id));
      // The lines are only drawn, so the order is also there as words.
      if (after.length) card.append(el("span", "After " + after.map((id) => at.get(id).name).join(" and "), i - Math.min(...after.map((id) => at.get(id).row)) > 1 ? "muted small" : "sr-only"));
      li.append(card);
      return li;
    }));
    if (!i) return [level];
    const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 100 10");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", "edges");
    for (const s of row) for (const id of s.after || []) {
      const from = at.get(id);
      if (!from || from.row !== i - 1) continue;
      const line = document.createElementNS(ns, "line");
      for (const [k, v] of [["x1", middle(from)], ["y1", "0"], ["x2", middle(at.get(s.id))], ["y2", "10"]]) line.setAttribute(k, v);
      svg.append(line);
    }
    return [svg, level];
  });
}

const laterText = (l) => l.problem ? "It didn't start by itself: " + l.problem : "Starts by itself at " + l.at + (l.model ? " with " + l.model : "") + ", if Maya is open";

let bigModels = [], leaveFor = null;
const showBigSpeed = () => {
  const m = bigModels.find((m) => m.id === $("goal-big").value);
  $("goal-big-speed").textContent = m ? [runsText(m), speedText(m) || "It has not answered here yet, so its speed is not known"].join(". ") + "." : "There is no other model on this computer.";
};

async function loadBigModels() {
  const r = await api("GET", "/api/models").catch(() => ({ ok: false }));
  if (!r.ok) { leaveFor = null; return; }
  bigModels = (r.data.models || []).filter((m) => !m.in_use && m.fit !== "Won't fit").sort((a, b) => b.bytes - a.bytes);
  $("goal-big").replaceChildren(...bigModels.map((m) => { const o = el("option", m.id + " · " + gb(m.bytes)); o.value = m.id; return o; }));
  $("goal-big").value = bigModels.length ? bigModels[0].id : "";
  $("goal-big-go").disabled = !bigModels.length;
  showBigSpeed();
}

function showGoal(g) {
  if (g.id !== goalId) { goalPicks = {}; closeResult(); }
  goalId = g.id;
  const costs = [];
  if (g.spent_cents > 0) costs.push("About " + cents(g.spent_cents) + " spent so far.");
  if (!g.answer && g.estimate_cents > 0) costs.push("Online steps could cost up to " + cents(g.estimate_cents) + ", more if a step is retried.");
  $("goal-cost").hidden = !costs.length;
  $("goal-cost").textContent = costs.join(" ");
  const limits = [];
  if (typeof g.seconds === "number" && g.limit_seconds) limits.push(limitBar("Time", g.seconds, g.limit_seconds, clock(g.seconds) + " of " + clock(g.limit_seconds)));
  if (g.cap_cents > 0 && g.spent_cents > 0) limits.push(limitBar("Spending", g.spent_cents, g.cap_cents, cents(g.spent_cents) + " of " + cents(g.cap_cents)));
  $("goal-limits").hidden = !limits.length;
  $("goal-limits").replaceChildren(...limits);
  $("goal-discard").hidden = !!g.answer || g.mine === false;
  $("goal-open").hidden = false;
  $("goal-title").textContent = g.text;
  $("goal-note").textContent = g.note;
  // The answer is there, but sending or saving it failed: it can be tried again.
  const unsent = !g.ask && g.steps.some((s) => s.id === "send" && s.status !== "verified");
  $("goal-start").hidden = g.state === "running" || (!!g.answer && !unsent);
  $("goal-start").textContent = g.state === "planned" ? "Start" : "Resume";
  $("goal-stop").hidden = g.state !== "running";
  const c = g.change;
  $("goal-change").hidden = !c;
  $("goal-path").textContent = c ? c.path : "";
  $("goal-old").textContent = c ? c.old : "";
  $("goal-new").textContent = c ? c.new : "";
  if (c && c.by_itself && !g.note) $("goal-note").textContent = "A trusted agent put this into your file. Undo takes it back.";
  $("goal-alone").hidden = !g.can_run_alone || !!g.later;
  $("goal-leave").hidden = !g.can_leave || !!g.later;
  if (g.can_leave && leaveFor !== g.id) { leaveFor = g.id; loadBigModels(); }
  $("goal-waiting").hidden = !g.later || g.state === "running";
  $("goal-waiting-text").textContent = g.later ? laterText(g.later) : "";
  $("goal-apply").hidden = !c || c.applied;
  $("goal-undo").hidden = !c || !c.applied;
  $("goal-answer").hidden = !(g.answer || g.draft) || !!c || !!g.plan;
  $("goal-answer").textContent = g.answer || g.draft || "";
  $("goal-weak").hidden = !g.answer && !g.draft;
  $("goal-weak").textContent = goalTrust(g);
  showGoalExtras(g);
  showAsk(g);
  showPlanned(g);
  const log = g.log || [];
  $("goal-log-box").hidden = !log.length;
  $("goal-log").replaceChildren(...log.map((l) => logLine(l, g.steps)));
  drawSteps(g);
}

function showGoalExtras(g) {
  $("goal-plan").hidden = $("goal-plan-note").hidden = !g.plan;
  $("goal-plan").replaceChildren(...(g.plan ? planRows(g.plan) : []));
  $("goal-plan-note").textContent = g.plan ? planLine(g.plan) + " " + g.plan.note : "";
  $("goal-picture").hidden = !g.picture;
  $("goal-picture").onclick = () => { show("canvas"); showPicture(g); };
  const teams = g.teams || [];
  $("goal-people").hidden = !teams.length;
  $("goal-people").replaceChildren(...teams.map((t) => el("li", t.name + (t.you ? " (you)" : "") + ": " + t.task + " · " + (t.ready ? "ready" : "not handed over yet"))));
  if (g.manner && g.state === "running") $("goal-people").append(el("li", "The agents are " + g.manner + ".", "muted"));
  $("goal-notes-form").hidden = !teams.some((t) => t.you && !t.ready);
  if (teams.length && (!g.mine || g.state === "waiting")) $("goal-start").hidden = true;
  if (teams.length && !g.mine) $("goal-stop").hidden = true;
  const post = g.kind === "meeting" && !!g.answer;
  $("goal-post").hidden = !post || !!g.posted_to;
  if (post && g.posted_to) $("goal-note").textContent = "Posted to #" + g.posted_to + ".";
  else if (post) loadPostChannels();
}

async function loadPostChannels(select = $("goal-channel")) {
  const r = await api("GET", "/api/hub/channels").catch(() => ({ ok: false }));
  if (r.ok) select.replaceChildren(...r.data.channels.map((c) => { const o = el("option", "# " + c); o.value = c; return o; }));
}

async function changeGoal(what, body, failed) {
  const r = await api("POST", "/api/goals/" + goalId + "/" + what, body).catch(() => ({ ok: false, data: {} }));
  if (r.ok) showGoal(r.data);
  else $("goal-note").textContent = r.data.error || failed;
  return r.ok;
}

$("goal-post-go").addEventListener("click", () => changeGoal("post", { channel: $("goal-channel").value }, "Could not post"));

$("goal-notes-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (await changeGoal("ready", { notes: $("goal-notes").value }, "Could not hand this over")) $("goal-notes").value = "";
});

$("team-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("team-status").textContent = "Planning…";
  const r = await api("POST", "/api/goals", { kind: "team", text: $("team-text").value, people: $("team-people").value }).catch(() => ({ ok: false, data: {} }));
  $("team-status").textContent = r.ok ? "Shared. Everyone finds it in the Agent space." : (r.data.error || "Could not plan that");
  if (!r.ok) return;
  showGoal(r.data);
  await loadGoals();
});

// ---------- a person's own agents ----------

let agentTimer = null;

function agentTime(a) {
  if (a.at === null || a.at === undefined) return "Say “run my " + a.name + " agent” to use it.";
  return "Maya offers it every day at " + Math.floor(a.at / 60) + ":" + String(a.at % 60).padStart(2, "0") + " while it is open. Nothing runs until you press Run.";
}

function showAgents(list) {
  const button = (text, run) => { const b = el("button", text, "ghost"); b.type = "button"; b.addEventListener("click", run); return b; };
  const run = async (a) => {
    const r = await api("POST", "/api/agents/" + a.id + "/run").catch(() => ({ ok: false }));
    loadAgents();
    if (!r.ok) return;
    show("chat");
    await sendChat(r.data.text);
  };
  $("agent-list").replaceChildren(...(list.length ? list.map((a) => {
    const li = el("li", "", "row");
    li.append(el("span", a.name + ": " + a.text + (a.at === null ? "" : " · every day at " + Math.floor(a.at / 60) + ":" + String(a.at % 60).padStart(2, "0"))));
    li.append(button("Run", () => run(a)), button("Remove", async () => {
      const r = await api("DELETE", "/api/agents/" + a.id).catch(() => ({ ok: false }));
      if (r.ok) showAgents(r.data.agents);
    }));
    return li;
  }) : [el("li", "No agents yet.")]));
  $("agents-due").replaceChildren(...list.filter((a) => a.due).map((a) => {
    const li = el("li");
    li.append(button("Run “" + a.name + "” now", () => run(a)));
    return li;
  }));
}

// Looks again every minute while the page is open, so a daily agent is offered at its time.
async function loadAgents() {
  clearTimeout(agentTimer);
  if (!token || !me || me.kind !== "personal") return;
  const r = await api("GET", "/api/agents").catch(() => ({ ok: false }));
  if (r.ok) showAgents(r.data.agents || []);
  clearTimeout(agentTimer);
  agentTimer = setTimeout(loadAgents, 60000);
}

$("agent-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/agents", { text: $("agent-text").value }).catch(() => ({ ok: false, data: {} }));
  $("agent-made").textContent = r.ok ? "Made." : (r.data.error || "Could not make it");
  if (!r.ok) return;
  $("agent-text").value = "";
  showAgents(r.data.agents);
});

async function openGoal(id) {
  clearTimeout(goalTimer);
  if (goalLive && goalLive.id !== id) stopLive();
  if (id !== goalId) $("goal-sent").hidden = true;
  const turn = ++goalTurn;
  const r = await api("GET", "/api/goals/" + id);
  // Another goal was opened while this one was on its way.
  if (turn !== goalTurn) return;
  // Without this, one lost request would leave a running goal frozen on the page.
  if (!r.status) goalTimer = setTimeout(() => openGoal(id), 3000);
  if (!r.ok) return;
  showGoal(r.data);
  if (r.data.state === "running") followLive(id);
  else {
    // It starts without a click here, so the page has to look.
    if (r.data.later && !r.data.later.problem) goalTimer = setTimeout(() => openGoal(id), 5000);
    await loadGoals();
  }
}

const goalInput = () => {
  const text = $("goal-text").value, root = $("goal-source").value;
  if (root) {
    const then = $("goal-then").value;
    return { kind: "files", text, root, save_as: then === "save" ? $("goal-save").value.trim() : "", post_to: then === "post" ? $("goal-to").value : "" };
  }
  return { text, material: $("goal-material").value, tests: $("goal-tests").value, root: $("goal-root").value.trim(), plan: $("goal-planner").value };
};

function showGoalInput() {
  const files = !!$("goal-source").value, then = $("goal-then").value;
  $("goal-from-files").hidden = !files;
  $("goal-from-text").hidden = files;
  $("goal-suggest").hidden = files;
  $("goal-save-box").hidden = then !== "save";
  $("goal-save").required = files && then === "save";
  $("goal-to-box").hidden = then !== "post";
}
$("goal-source").addEventListener("change", showGoalInput);
$("goal-then").addEventListener("change", async () => {
  showGoalInput();
  if ($("goal-then").value === "post") await loadPostChannels($("goal-to"));
});

for (const what of ["apply", "undo"]) {
  $("goal-" + what).addEventListener("click", async () => {
    const r = await api("POST", "/api/goals/" + goalId + "/" + what).catch(() => ({ ok: false, data: {} }));
    if (!r.ok) {
      $("goal-note").textContent = r.data.error || "Could not change the file";
      return;
    }
    showGoal(r.data);
    $("goal-note").textContent = what === "apply" ? "Saved in " + r.data.change.path + "." : "Put back as it was.";
  });
}

$("goal-suggest").addEventListener("click", async () => {
  $("goal-suggest").disabled = true;
  $("goal-status").textContent = "Thinking of tests…";
  const r = await api("POST", "/api/goals/suggest-tests", goalInput()).catch(() => ({ ok: false, data: {} }));
  $("goal-suggest").disabled = false;
  if (r.ok && r.data.tests) $("goal-tests").value = [$("goal-tests").value.trim(), r.data.tests].filter(Boolean).join("\n");
  $("goal-status").textContent = !r.ok ? (r.data.error || "Could not suggest tests") : r.data.tests ? "Read these before you use them: a model wrote them, and a wrong test blocks a right fix." : "No usable tests came back. Write one yourself, like add(2, 2) == 4.";
});

$("goal-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("goal-status").textContent = "Planning…";
  // A model that plans can take a while, and it can be stopped.
  if ($("goal-planner").value) $("stop-everything").hidden = false;
  const r = await api("POST", "/api/goals", goalInput()).catch(() => ({ ok: false, data: {} }));
  refreshJobs();
  $("goal-status").textContent = r.ok ? "" : (r.data.error || "Could not plan that");
  if (!r.ok) return;
  $("goal-sent").hidden = true;
  showGoal(r.data);
  await loadGoals();
});

$("goal-start").addEventListener("click", async () => {
  $("goal-start").hidden = true;
  const r = await api("POST", "/api/goals/" + goalId + "/start", { placements: goalPicks }).catch(() => ({ ok: false, data: {} }));
  if (r.ok) { refreshJobs(); await openGoal(goalId); }
  else {
    $("goal-note").textContent = r.data.error || "Could not start";
    $("goal-start").hidden = false;
  }
});

$("goal-later").addEventListener("click", async () => {
  const [h, m] = $("goal-at").value.split(":").map(Number);
  if (await changeGoal("later", $("goal-at").value ? { at: h * 60 + m } : {}, "Could not set that")) await openGoal(goalId);
});
$("goal-big").addEventListener("change", showBigSpeed);
$("goal-big-go").addEventListener("click", async () => {
  const [h, m] = $("goal-big-at").value.split(":").map(Number);
  const body = { model: $("goal-big").value };
  if ($("goal-big-at").value) body.at = h * 60 + m;
  if (await changeGoal("later", body, "Could not set that")) await openGoal(goalId);
});
$("goal-later-off").addEventListener("click", async () => {
  if (await changeGoal("later", { off: true }, "Could not change that")) await openGoal(goalId);
});

$("goal-stop").addEventListener("click", async () => {
  const r = await api("POST", "/api/goals/" + goalId + "/cancel").catch(() => ({ ok: false }));
  $("goal-note").textContent = r.ok ? "Pausing after the step that is running." : "Could not pause";
});

$("goal-discard").addEventListener("click", async () => {
  const id = goalId;
  if (!(await confirmModal("Cancel this goal? Its drafts are thrown away. Your files are not touched.", "Cancel goal"))) return;
  const r = await api("POST", "/api/goals/" + id + "/discard").catch(() => ({ ok: false, data: {} }));
  if (!r.ok) { $("goal-note").textContent = r.data.error || "Could not cancel"; return; }
  stopLive();
  if (goalId === id) { goalId = null; $("goal-open").hidden = true; }
  await loadGoals();
  refreshJobs();
});

// ---------- model downloads ----------

let offer = null, dlTimer = null;
const gb = (b) => (b / 1e9).toFixed(1) + " GB";

async function watchDownload() {
  clearTimeout(dlTimer);
  const r = await api("GET", "/api/models/download").catch(() => ({ ok: false }));
  if (!r.ok) return;
  const d = r.data;
  const part = d.running && d.total ? " " + Math.floor((100 * d.done) / d.total) + "% of " + gb(d.total) : "";
  if (d.message) $("dl-status").textContent = d.message + part;
  $("dl-stop").hidden = !(d.running && d.total);
  if (d.running) dlTimer = setTimeout(watchDownload, 1000);
  else await loadModels();
}

$("dl-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  offer = null;
  $("dl-start").hidden = true;
  $("dl-variants").replaceChildren();
  $("dl-status").textContent = "Looking…";
  const repo = $("dl-repo").value.trim();
  const r = await api("POST", "/api/models/download/check", { repo }).catch(() => ({ ok: false, data: {} }));
  const found = (r.ok && r.data.variants) || [];
  $("dl-status").textContent = !r.ok ? (r.data.error || "Could not look that up") : found.length ? "Choose one. Smaller ones are faster, bigger ones are more exact." : "There is no .gguf model in that repository.";
  $("dl-variants").replaceChildren(...found.map((v) => {
    const li = el("li", "", "row");
    const b = el("button", "Choose", "ghost");
    b.type = "button";
    b.setAttribute("aria-label", "Choose " + v.name);
    b.addEventListener("click", () => checkDownload(repo, v.name));
    li.append(el("span", v.name + " · " + gb(v.bytes) + " · " + RUNS[v.runs_from]), b);
    return li;
  }));
});

async function checkDownload(repo, variant) {
  offer = null;
  $("dl-start").hidden = true;
  $("dl-status").textContent = "Checking the size…";
  const r = await api("POST", "/api/models/download/check", { repo, variant }).catch(() => ({ ok: false, data: {} }));
  if (!r.ok) {
    $("dl-status").textContent = r.data.error || "Could not check that model";
    return;
  }
  offer = r.data;
  const rest = offer.needed < offer.bytes ? " " + gb(offer.needed) + " of it is still to come." : "";
  const warn = offer.checkable ? "" : " The site gives no check value, so a damaged download can't be detected.";
  $("dl-status").textContent = variant + " is " + gb(offer.bytes) + " (" + gb(offer.free_bytes) + " free)." + rest + " " + RUNS[offer.runs_from] + "." + warn;
  $("dl-start").hidden = false;
}

$("dl-start").addEventListener("click", async () => {
  if (!offer) return;
  $("dl-start").hidden = true;
  const r = await api("POST", "/api/models/download/start", { token: offer.token, unchecked_ok: !offer.checkable }).catch(() => ({ ok: false, data: {} }));
  offer = null;
  if (!r.ok) $("dl-status").textContent = r.data.error || "Could not start";
  else await watchDownload();
});

$("dl-stop").addEventListener("click", () => api("POST", "/api/models/download/stop"));

// Converts the typed .gguf path, or else the file just downloaded.
$("convert-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/models/convert", { path: $("models-path").value.trim() }).catch(() => ({ ok: false, data: {} }));
  if (!r.ok) $("dl-status").textContent = r.data.error || "Could not convert";
  else await watchDownload();
});

// ---------- where AI runs ----------

let modelKeys = 0;
async function loadRunMode() {
  const r = await api("GET", "/api/run-mode").catch(() => ({ ok: false }));
  if (!r.ok) return;
  const can = r.data.can_change;
  $("mode-select").value = r.data.mode;
  $("mode-select").disabled = !can;
  $("mode-no-internet").checked = !!r.data.no_internet;
  $("mode-no-internet").disabled = !can;
  $("key-form").hidden = !can;
  const rows = (r.data.keys || []).map((k) => {
    const li = el("li", "", "row");
    li.append(el("span", k.label + " · " + k.model + (k.last4 ? " · key ending " + k.last4 : " · no key")));
    if (can) {
      const b = el("button", "Remove", "ghost");
      b.type = "button";
      b.addEventListener("click", async () => {
        await api("DELETE", "/api/keys/" + k.id);
        await loadRunMode();
      });
      li.append(b);
    }
    return li;
  });
  modelKeys = (r.data.keys || []).filter((k) => k.kind !== "videos").length;
  $("key-list").replaceChildren(...(rows.length ? rows : [el("li", "No keys yet. Without one, Maya works offline.")]));
  await Promise.all([loadPlacement(), loadSpend(), loadDoctor(), loadTrust()]);
}

let trustTimer = null;

function showTrust(t) {
  const test = !t.test ? "The check test has not been run." : "Check test " + (t.test.passed ? "passed" : "not passed") + ": it caught " + Math.round(t.test.caught * 100) + "% of the wrong answers and refused " + Math.round(t.test.false_alarms * 100) + "% of the right ones.";
  $("trust-state").textContent = t.model
    ? t.model + ": " + (t.earned ? "trusted. " : "not trusted yet. ") + Math.min(t.runs, t.needed) + " of " + t.needed + " clean runs in a row. " + test
    : "Choose a model on this computer first. Online models can't earn trust.";
  $("trust-apply").checked = t.apply && t.earned;
  $("trust-apply").disabled = !t.earned;
  $("trust-test").hidden = !t.model || !t.can_test;
  $("trust-test").disabled = t.testing;
  $("trust-status").textContent = t.testing ? "Testing. This takes about 5 minutes with a small model and much longer with a large one. Answers may be slower." : t.note;
  clearTimeout(trustTimer);
  if (t.testing) trustTimer = setTimeout(() => { if (current === "settings") loadTrust(); }, 3000);
}

async function loadTrust() {
  const r = await api("GET", "/api/trust").catch(() => ({ ok: false }));
  if (r.ok && "needed" in r.data) showTrust(r.data);
}

async function changeTrust(url, body) {
  const r = await api("POST", url, body).catch(() => ({ ok: false, data: {} }));
  if (r.ok) return showTrust(r.data);
  await loadTrust();
  $("trust-status").textContent = r.data.error || "Could not change that";
}
$("trust-apply").addEventListener("change", () => changeTrust("/api/trust", { apply: $("trust-apply").checked }));
$("trust-test").addEventListener("click", () => changeTrust("/api/trust/test", {}));

async function loadPlacement() {
  const r = await api("GET", "/api/placement").catch(() => ({ ok: false }));
  if (!r.ok || !r.data.roles) return;
  const picks = { ...r.data.agents };
  $("agent-places").replaceChildren(...r.data.roles.map((role) => {
    const row = el("label", role[0].toUpperCase() + role.slice(1) + " ", "row");
    const select = placeSelect(r.data.places, picks[role], "Model for " + role, async (v) => {
      picks[role] = v;
      const saved = await api("POST", "/api/placement", picks).catch(() => ({ ok: false, data: {} }));
      $("agent-status").textContent = saved.ok ? "Saved." : (saved.data.error || "Could not save");
    });
    select.disabled = !r.data.can_change;
    row.append(select);
    return row;
  }));
}

async function loadSpend() {
  const r = await api("GET", "/api/spend").catch(() => ({ ok: false, data: {} }));
  if (!r.ok) {
    $("spend-status").textContent = (r.data && r.data.error) || "";
    return;
  }
  $("spend-goal").value = r.data.per_goal_cents ?? "";
  $("spend-month").value = r.data.per_month_cents ?? "";
  for (const id of ["spend-goal", "spend-month", "spend-save"]) $(id).disabled = !r.data.can_change;
  if (typeof r.data.spent_cents === "number") $("spend-status").textContent = "About " + Math.round(r.data.spent_cents * 10) / 10 + " cents spent in the last 30 days.";
}

async function loadDoctor() {
  const r = await api("GET", "/api/doctor").catch(() => ({ ok: false }));
  if (!r.ok) return;
  for (const id of ["doctor-advice", "pc-advice"]) $(id).replaceChildren(...(r.data.advice || []).map((line) => el("li", line)));
  for (const mode of MODES) $("pc-tip-" + mode).hidden = mode !== r.data.mode;
  // On the first run the suggestion is ticked; later the page shows what is already chosen.
  const tick = me.first_run ? r.data.mode : $("mode-select").value;
  for (const input of modeInputs()) input.checked = input.value === tick;
}

async function loadHardware() {
  const r = await api("GET", "/api/hardware").catch(() => ({ ok: false }));
  if (!r.ok || !r.data.ram_mb) return;
  const h = r.data, size = (mb) => (mb / 1024).toFixed(1) + " GB";
  $("hardware").replaceChildren(
    el("li", h.gpu ? "Graphics card: " + size(h.vram_mb) + ", " + size(h.vram_free_mb) + " free" : "No graphics card that Maya can use"),
    el("li", "Memory: " + size(h.ram_mb) + ", " + size(h.ram_free_mb) + " free"),
    el("li", "Processor: " + h.cpu_threads + " threads"),
    el("li", "Answers run on the " + h.device));
}

// ---------- setting up this computer ----------

const MODES = ["offline", "hybrid", "online"];
const modeInputs = () => [...document.querySelectorAll("input[name=pc-mode]")];

function showComputer(d) {
  $("pc-form").hidden = !d.can_change;
  $("pc-locked").hidden = d.can_change;
  $("pc-models-list").hidden = current === "settings"; // the Models page has them
  if (!d.can_change) return;
  const options = (list) => list.map((p) => { const o = el("option"); o.value = p; return o; });
  $("pc-models").value = d.models_dir || "";
  $("pc-python").value = d.python || "";
  $("pc-voice").value = d.voice || "";
  $("pc-llama").value = d.llama || "";
  $("pc-pythons").replaceChildren(...options(d.pythons || []));
  $("pc-voices").replaceChildren(...options(d.voices || []));
  $("pc-llamas").replaceChildren(...options(d.llamas || []));
  if (!d.llama && (d.llamas || []).length) $("pc-llama").placeholder = "Found: " + d.llamas[0];
  // Offers what was found; nothing is used before it is saved.
  if (!d.python && (d.pythons || []).length) $("pc-python").placeholder = "Found: " + d.pythons[0];
  $("pc-voice").placeholder = !d.voice && (d.voices || []).length ? "Found: " + d.voices[0] : "";
}

async function loadComputer() {
  const r = await api("GET", "/api/computer").catch(() => ({ ok: false }));
  if (!r.ok) return;
  showComputer(r.data);
  if (r.data.can_change) await loadModels();
}

$("pc-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("pc-status").textContent = "Checking…";
  const r = await api("POST", "/api/computer", { models_dir: $("pc-models").value, python: $("pc-python").value, voice: $("pc-voice").value, llama: $("pc-llama").value }).catch(() => ({ ok: false, data: {} }));
  if (!r.ok) { $("pc-status").textContent = r.data.error || "Could not save"; return; }
  showComputer(r.data);
  const p = r.data.packages, notes = ["Saved."];
  if (p && !p.voice) notes.push("This Python can't do speech: it lacks torch, transformers or numpy.");
  if (p && !p.documents) notes.push("It can't read PDF, Word and Excel files: it lacks PyMuPDF, python-docx or openpyxl.");
  $("pc-status").textContent = notes.join(" ");
  const m = await api("GET", "/api/me").catch(() => ({ ok: false }));
  if (m.ok) { me.python = m.data.python; me.voice = m.data.voice; showAbilities(); }
  await Promise.all([loadModels(), loadDoctor()]);
});

$("pc-mode-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const chosen = modeInputs().find((i) => i.checked);
  const mode = chosen ? chosen.value : "offline";
  if (mode !== "offline" && !modelKeys) {
    $("pc-key-details").open = true;
    $("pc-mode-status").textContent = "To work online, add a key or a server above first. Or choose Offline.";
    return;
  }
  await finishSetup(mode);
});
// Skipping never goes online: the first time it means offline, later it changes nothing.
$("pc-skip").addEventListener("click", () => finishSetup(me.first_run ? "offline" : null));
// A plain #link would scroll the whole window, top bar included; only the page itself may move.
function jumpTo(id) {
  const top = (e) => e.getBoundingClientRect().top;
  $("main").scrollTop += top($(id)) - top($("main")) - 16;
}
document.querySelectorAll(".jump a").forEach((a) => a.addEventListener("click", (ev) => {
  ev.preventDefault();
  jumpTo(a.getAttribute("href").slice(1));
}));
$("pc-switch").addEventListener("click", () => $("settings-switch").click());

async function finishSetup(mode) {
  $("pc-mode-status").textContent = "";
  if (mode) {
    $("mode-select").value = mode;
    if (!(await saveRunMode())) { $("pc-mode-status").textContent = $("mode-status").textContent; return; }
  }
  const first = me.first_run;
  me.first_run = false;
  show(first ? me.features[0] : "settings");
  if (first) greetAloud();
}

$("spend-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const cents = (id) => ($(id).value === "" ? null : Number($(id).value));
  const r = await api("POST", "/api/spend", { per_goal_cents: cents("spend-goal"), per_month_cents: cents("spend-month") }).catch(() => ({ ok: false, data: {} }));
  $("spend-status").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
});

// A server on this computer usually needs no key.
$("key-kind").addEventListener("change", () => {
  const local = $("key-kind").value === "local_server";
  $("key-value").required = !local;
  // Video searches have one fixed address and no model.
  for (const id of ["key-url", "key-model", "key-price"]) $(id).disabled = $("key-kind").value === "videos";
  $("key-url").placeholder = local ? "http://127.0.0.1:11434/v1" : "https://api.example.com/v1";
});

async function saveRunMode() {
  const r = await api("POST", "/api/run-mode", { mode: $("mode-select").value, no_internet: $("mode-no-internet").checked }).catch(() => ({ ok: false, data: {} }));
  $("mode-status").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
  if (r.ok) {
    me.run_mode = $("mode-select").value;
    const m = await api("GET", "/api/me").catch(() => ({ ok: false }));
    if (m.ok) me.cloud = m.data.cloud;
    $("chat-cloud-wrap").hidden = !(me.run_mode === "hybrid" && me.cloud);
  }
  return r.ok;
}

$("mode-select").addEventListener("change", saveRunMode);
$("mode-no-internet").addEventListener("change", saveRunMode);

$("key-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const price = $("key-price").value === "" ? null : Number($("key-price").value);
  const body = { kind: $("key-kind").value, label: $("key-label").value, base_url: $("key-url").value, model: $("key-model").value, key: $("key-value").value, price };
  // The key leaves the page only in this request.
  $("key-value").value = "";
  const r = await api("POST", "/api/keys", body).catch(() => ({ ok: false, data: {} }));
  $("mode-status").textContent = r.ok ? "Key saved." : (r.data.error || "Could not save the key");
  await loadRunMode();
});

// ---------- org: team status and company rules (office) ----------

let currentRules = [];

async function loadOrg() {
  const [n, v, t] = await Promise.all([api("GET", "/api/team-status"), api("GET", "/api/rules"), api("GET", "/api/org/terms")]);
  if (n.ok) {
    $("team-conflicts").replaceChildren(...(n.data.conflicts.length
      ? n.data.conflicts.map((c) => el("li", c.agent + ": " + c.cause))
      : [el("li", "Nothing needs a person right now.")]));
  }
  if (v.ok) {
    currentRules = v.data.rules || [];
    $("rules-list").replaceChildren(...currentRules.map((r, idx) => {
      const li = el("li");
      const info = el("div");
      info.append(el("b", r.title), el("span", r.severity, "sev " + r.severity), el("div", r.then.replace("_", " ") + " · " + (r.source || r.id), "muted small"));
      li.append(info);
      if (me && me.admin) {
        const rm = el("button", "Remove", "ghost");
        rm.type = "button";
        rm.addEventListener("click", async () => {
          const next = currentRules.filter((_, i) => i !== idx);
          const sr = await api("POST", "/api/rules", { rules: next });
          $("rules-msg").textContent = sr.ok ? "Removed." : (sr.data.error || "Could not save");
          if (sr.ok) loadOrg();
        });
        li.append(rm);
      }
      return li;
    }));
    $("rules-decisions").replaceChildren(...(v.data.decisions.length
      ? v.data.decisions.slice().reverse().map((d) => el("li", new Date(d.unix_time * 1000).toLocaleString() + " · " + d.approver + " approved “" + d.task + "” (" + d.rule + ")"))
      : [el("li", "No approvals yet.")]));
  }
  if (t.ok) $("terms").value = t.data.terms.join("\n");
  $("rules-form").hidden = !me.admin;
  $("terms-save").hidden = !me.admin;
  $("terms").readOnly = !me.admin;
}

$("rules-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const title = $("rule-title").value.trim();
  const whenVal = $("rule-when").value.trim();
  const action = $("rule-action").value;
  if (!title || !whenVal) return;
  const rule = {
    id: "rule_" + Date.now(),
    title,
    when: { field: "text", op: "contains", value: whenVal },
    then: action,
    severity: action === "deny" ? "high" : "medium",
    source: "settings",
  };
  const r = await api("POST", "/api/rules", { rules: [...currentRules, rule] });
  $("rules-msg").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
  if (r.ok) {
    $("rule-title").value = "";
    $("rule-when").value = "";
    loadOrg();
  }
});

$("terms-save").addEventListener("click", async () => {
  const r = await api("POST", "/api/org/terms", { terms: $("terms").value.split("\n") });
  $("terms-msg").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
});

// ---------- voice: conversation state machine (local Whisper in, offline voices out) ----------
//
// idle -> listening -> transcribing -> thinking -> speaking -> (conversation on: listening | off: idle).
// Speech start and end are found by loudness, so a reply is sent when the user stops talking. In
// conversation mode the mic stays open while Maya speaks, and talking over her interrupts her.

const VOICE_LABEL = { idle: "", listening: "Listening", transcribing: "Thinking", thinking: "Thinking", speaking: "Speaking (Esc stops)" };
const SPEECH_RMS = 0.02;        // above this a chunk counts as speech
const BARGE_IN_RMS = 0.06;      // louder bar while Maya talks, so her own voice does not trigger it
const END_SILENCE_MS = 1200;
const MAX_UTTERANCE_MS = 28000; // under Whisper's 30 s window (with the pre-roll), and the upload under 1 MB
const PREROLL_CHUNKS = 6;       // keep ~0.5 s before speech so the first word is not cut
let voiceState = "idle";
let rec = null;
let voiceRun = 0; // raised by Esc, Stop and sign-out: voice work begun before then must not carry on

function setVoice(state) {
  voiceState = state;
  document.body.dataset.voice = state;
  // In the small window the switch in the message box, right below, already says it.
  $("voice-state").textContent = state === "idle" && !micOn && !QUICK ? "Mic off" : VOICE_LABEL[state];
  document.querySelectorAll(".orb").forEach((o) => o.setAttribute("aria-pressed", String(!!rec)));
}

// The microphone switch lives on the server, one per account: Maya's windows can run in different
// browsers, and Ctrl+Alt+Esc has to reach them all. Each window hears of a change at once.
const WINDOW = Math.random().toString(36).slice(2, 12);
let micOn = true;
let micSending = 0;   // switched here, not confirmed yet: older news from the server must not undo it
let haltsSeen = null;
let micRun = 0;
let voiceAbort = null; // the speech being written down now
const micEnabled = () => micOn;
function syncMicSwitch(state) {
  const b = $("mic-switch");
  b.textContent = micOn ? "Mic on" : "Mic off";
  b.setAttribute("aria-pressed", String(micOn));
  b.setAttribute("aria-checked", String(micOn));
  b.dataset.state = micOn ? state || "idle" : "muted";
  document.body.dataset.mic = micOn ? "on" : "off";
}
syncMicSwitch();
$("mic-switch").addEventListener("click", async () => {
  const on = !micOn;
  micSet(on);
  micSending++;
  const r = await api("POST", "/api/mic", { on, window: WINDOW });
  micSending--;
  // Off stays off here even when Maya can't be reached; on needs Maya's word.
  if (!r.ok && on) { micSet(false); $("voice-state").textContent = r.data.error || "Could not switch the microphone on"; }
});
function micSet(on) {
  micOn = on;
  syncMicSwitch();
  if (!on) {
    voiceRun++;
    if (voiceAbort) voiceAbort.abort();
    stopListening();
    speechSynthesis.cancel();
    setVoice("idle");
  } else if (voiceState === "idle") {
    setVoice("idle");
  }
  drawOrbs();
}
function micEvent(e) {
  if (typeof e.on !== "boolean") return;
  if (haltsSeen !== null && e.halts > haltsSeen) stopAll();
  haltsSeen = e.halts;
  if (!micSending && e.on !== micOn) micSet(e.on);
  // One microphone: the window that was asked last listens.
  if (e.state === "listening" && e.window !== WINDOW && rec) { voiceRun++; stopListening(true); setVoice("idle"); }
  syncMicSwitch(e.state);
}
async function micLive() {
  const run = ++micRun;
  while (me && run === micRun && !bound.signal.aborted) {
    await stream("/api/mic/live", undefined, micEvent, bound.signal, "GET");
    await new Promise((r) => setTimeout(r, 2000));
  }
}
const micSays = (state) => { if (me && micOn) api("POST", "/api/mic", { state, window: WINDOW }); };

let seeing = false; // "See screen": off whenever the window opens
$("see-screen").addEventListener("click", () => {
  seeing = !seeing;
  $("see-screen").setAttribute("aria-pressed", String(seeing));
  $("see-screen").textContent = seeing ? "Seeing screen" : "See screen";
});

document.querySelectorAll(".orb").forEach((o) => o.addEventListener("click", toggleMic));
$("converse").addEventListener("change", () => {
  if ($("converse").checked) {
    // Without a speech model, or muted, it would open the microphone for nothing.
    if (!me || !me.voice || !micOn) { $("converse").checked = false; toggleMic(); return; }
    if (localVoice) $("speak").checked = true;
    if (!rec) startListening();
  } else if (rec && !rec.speech) {
    stopListening();
    setVoice("idle");
  }
});

const MIC_ERROR = {
  NotAllowedError: "Microphone blocked for Maya. Click the icon at the top-left of this window and set Microphone to Allow",
  SecurityError: "Microphone blocked for Maya. Click the icon at the top-left of this window and set Microphone to Allow",
  NotFoundError: "No microphone found",
  NotReadableError: "Another app is using the microphone",
};

function toggleMic() {
  if (!me) return;
  if (!micEnabled()) {
    $("voice-state").textContent = "Mic off";
    return;
  }
  if (!me.voice) {
    $("voice-state").textContent = "Talking needs Python and a speech model: choose them in Settings";
    if (!QUICK) { show("settings"); jumpTo("settings-pc-slot"); }
    return;
  }
  if (rec) finishUtterance(rec.speech); else startListening();
}

// One caption line: what Maya heard, then what she is saying.
function caption(text) {
  $("voice-caption").textContent = text || "";
  $("voice-caption").title = text || "";
}

async function startListening() {
  if (!micEnabled() || rec) return;
  const run = voiceRun;
  let media;
  try { media = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch (e) {
    if (run !== voiceRun) return;
    const why = MIC_ERROR[e && e.name] || "Microphone unavailable";
    $("voice-state").textContent = why;
    $("voice-state").title = why;
    $("converse").checked = false;
    setVoice("idle");
    return;
  }
  const ctx = new AudioContext();
  // Opened by the hotkey (no click in the page), audio may start paused; resume() then waits for a click.
  if (ctx.state === "suspended") await Promise.race([ctx.resume(), new Promise((r) => setTimeout(r, 300))]);
  if (ctx.state !== "running") {
    media.getTracks().forEach((t) => t.stop());
    ctx.close();
    $("voice-state").textContent = "Click the microphone to talk";
    return;
  }
  let proc;
  try {
    await ctx.audioWorklet.addModule("/voice-worklet.js");
    proc = new AudioWorkletNode(ctx, "mic-capture", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
  } catch (_) {
    media.getTracks().forEach((t) => t.stop());
    ctx.close();
    $("voice-state").textContent = "This browser cannot record audio";
    return;
  }
  // Stopped, or clicked a second time, while the microphone was opening.
  if (rec || run !== voiceRun) { media.getTracks().forEach((t) => t.stop()); ctx.close(); return; }
  const src = ctx.createMediaStreamSource(media);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  const chunkMs = 4096 / ctx.sampleRate * 1000;
  rec = { media, ctx, src, proc, analyser, chunks: [], speech: false, loud: 0, silentMs: 0, spokenMs: 0, idleMs: 0, floor: SPEECH_RMS / 4 };
  const r = rec;
  proc.port.onmessage = (e) => {
    if (rec !== r) return;
    const data = e.data;
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    // Bars follow the room's own noise, so a fan or a busy room still has an end of speech.
    const bar = Math.max(voiceState === "speaking" ? BARGE_IN_RMS : SPEECH_RMS, r.floor * 3);
    r.chunks.push(data);
    if (!r.speech) {
      // Falls fast, rises slowly and is capped, so talking right after the click is not taken as noise.
      r.floor = rms < r.floor ? (r.floor + rms) / 2 : Math.min(0.03, r.floor * 0.98 + rms * 0.02);
      r.loud = rms > bar ? r.loud + 1 : 0;
      if (r.loud >= 2) {
        r.speech = true;
        if (voiceState === "speaking") speechSynthesis.cancel();
        setVoice("listening");
      } else {
        if (r.chunks.length > PREROLL_CHUNKS) r.chunks.shift();
        r.idleMs += chunkMs;
        // Push-to-talk with nothing said for 10 s: give up quietly.
        if (!$("converse").checked && r.idleMs > 10000) { stopListening(); setVoice("idle"); }
      }
      return;
    }
    r.spokenMs += chunkMs;
    r.silentMs = rms < Math.max(SPEECH_RMS * 0.6, r.floor * 1.8) ? r.silentMs + chunkMs : 0;
    if (r.silentMs >= END_SILENCE_MS || r.spokenMs >= MAX_UTTERANCE_MS) finishUtterance(true);
  };
  src.connect(analyser);
  src.connect(proc);
  proc.connect(ctx.destination);
  speechSynthesis.cancel();
  setVoice("listening");
  micSays("listening");
  drawOrbs();
}

// Closes the mic and returns the captured chunks and their sample rate. `quiet`: what comes next says it.
function stopListening(quiet) {
  const r = rec;
  rec = null;
  if (!r) return null;
  r.proc.port.onmessage = null;
  r.proc.disconnect(); r.src.disconnect();
  r.media.getTracks().forEach((t) => t.stop());
  const rate = r.ctx.sampleRate;
  r.ctx.close();
  setVoice(voiceState);
  if (!quiet) micSays("idle");
  return { chunks: r.chunks, rate };
}

async function finishUtterance(send) {
  const got = stopListening(send);
  if (!got || !send) { setVoice("idle"); return; }
  setVoice("transcribing");
  const run = voiceRun;
  const mine = voiceAbort = new AbortController();
  let res, data;
  try {
    res = await fetch("/api/voice", { method: "POST", headers: auth({ "Content-Type": "audio/wav" }), body: encodeWav(got.chunks, got.rate, 16000), signal: mine.signal });
    data = await res.json().catch(() => ({}));
  } catch (_) {
    res = { ok: false };
    data = { error: "Could not reach Maya. Try again" };
  }
  if (voiceAbort === mine) voiceAbort = null;
  if (run !== voiceRun) return;
  if (res.status === 401) { signedOut("Your session ended. Sign in again."); return; }
  if ($("converse").checked && micEnabled()) startListening();
  if (!res.ok || !data.text || !data.text.trim()) {
    setVoice(rec ? "listening" : "idle");
    $("voice-state").textContent = data.error || "Did not catch that";
    return;
  }
  setVoice("thinking");
  caption("You: " + data.text.trim());
  if (current !== "chat") show("chat");
  heardLanguage = data.language || null;
  sendChat(data.text, true);
}

// A microphone in the middle of a `size` wide picture, over a disc that grows with the sound level.
function micIcon(g, size, level, disc, ink, muted) {
  const c = size / 2, line = (...p) => { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(p[2], p[3]); g.stroke(); };
  g.clearRect(0, 0, size, size);
  g.fillStyle = disc;
  g.beginPath();
  g.arc(c, c, 15 + Math.min(1, level * 2.5) * 7, 0, Math.PI * 2);
  g.fill();
  g.strokeStyle = ink;
  g.lineCap = "round";
  g.lineWidth = 8;
  line(c, c - 7, c, c - 1);
  g.lineWidth = 2;
  g.beginPath();
  g.arc(c, c - 1, 8, 0, Math.PI);
  g.stroke();
  line(c, c + 7, c, c + 11);
  line(c - 5, c + 11, c + 5, c + 11);
  if (muted) {
    g.strokeStyle = "#f85149";
    g.lineWidth = 2.5;
    line(c - 10, c - 10, c + 10, c + 10);
  }
}

// The button shows the live mic level, so the user can see Maya hears them.
let orbLoop = false;
function drawOrbs() {
  if (orbLoop) return;
  orbLoop = true;
  const canvases = [...document.querySelectorAll(".orb canvas")];
  const wave = new Uint8Array(256);
  const colors = { idle: "#21262d", listening: "#f85149", transcribing: "#d29922", thinking: "#d29922", speaking: "#3fb950" };
  const frame = () => {
    let level = 0;
    if (rec) {
      rec.analyser.getByteTimeDomainData(wave);
      for (const v of wave) level = Math.max(level, Math.abs(v - 128) / 128);
    }
    for (const c of canvases) micIcon(c.getContext("2d"), c.width, micOn ? level : 0, micOn ? (colors[voiceState] || colors.idle) : "#21262d", micOn ? "#ffffff" : "#8b949e", !micOn);
    if (micOn && (rec || voiceState !== "idle")) requestAnimationFrame(frame); else orbLoop = false;
  };
  requestAnimationFrame(frame);
}

// Mono 16-bit PCM WAV at `outRate`, averaged down from the capture rate.
function encodeWav(chunks, inRate, outRate) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const input = new Float32Array(total);
  let o = 0;
  for (const c of chunks) { input.set(c, o); o += c.length; }
  const ratio = inRate / outRate;
  const n = Math.floor(total / ratio);
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, outRate, true); v.setUint32(28, outRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const start = Math.floor(i * ratio), end = Math.min(total, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let k = start; k < end; k++) s += input[k];
    const x = Math.max(-1, Math.min(1, s / Math.max(1, end - start)));
    v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

let localVoice = null;
let heardLanguage = null; // what Whisper heard, for example "german"; null for typed messages

// The voice for the language just spoken. Without one the answer stays on the page: an English
// voice reading another language can't be understood.
function voiceFor(language) {
  if (!language || language === "english") return localVoice;
  const names = new Intl.DisplayNames(["en"], { type: "language" });
  return speechSynthesis.getVoices().find((v) => v.localService && names.of(v.lang.split(/[-_]/)[0]).toLowerCase() === language);
}

// Only voices that run on this computer: online voices would send the text away.
function setupVoices() {
  const pick = () => {
    const voices = speechSynthesis.getVoices().filter((v) => v.localService && v.lang.startsWith("en"));
    localVoice = voices[0] || null;
    $("speak").disabled = !localVoice;
    $("speak").parentElement.title = localVoice ? "Read replies aloud with " + localVoice.name + " (offline)" : "No offline voice is installed";
  };
  pick();
  speechSynthesis.onvoiceschanged = () => { pick(); if (greetSoon && localVoice) greetAloud(); };
}

// One short sentence after signing in. Turning "Voice replies" off keeps Maya quiet next time too.
let greetSoon = false; // the browser finds its voices a moment after the page opens
function greetAloud() {
  greetSoon = !localVoice;
  if (!localVoice || localStorage.getItem("maya_quiet")) return;
  $("speak").checked = true;
  speak($("greet").textContent + " What shall we do?");
}
$("speak").addEventListener("change", () => {
  if ($("speak").checked) localStorage.removeItem("maya_quiet");
  else { localStorage.setItem("maya_quiet", "1"); speechSynthesis.cancel(); }
});

function speak(text) {
  const voice = voiceFor(heardLanguage);
  if (!micOn || !$("speak").checked || !voice || !text) return;
  speechSynthesis.cancel();
  const said = brief(text);
  const u = new SpeechSynthesisUtterance(said);
  u.voice = voice;
  u.lang = voice.lang;
  caption(said.startsWith("Maya ") ? said : "Maya: " + said);
  u.onstart = () => {
    if (!micOn) { speechSynthesis.cancel(); setVoice("idle"); return; }
    setVoice("speaking");
    drawOrbs();
  };
  u.onend = u.onerror = () => { if (voiceState === "speaking") setVoice(rec ? "listening" : "idle"); };
  speechSynthesis.speak(u);
}

// ---------- passkeys (personal accounts, Windows Hello) ----------

const b64u = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const unb64u = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((s.length + 3) % 4)), (c) => c.charCodeAt(0));
// WebAuthn allows plain http only on localhost.
const passkeyHere = !!window.PublicKeyCredential && location.hostname === "localhost";

$("passkey-login").hidden = !passkeyHere;
if (!passkeyHere && window.PublicKeyCredential) {
  $("passkey-hint").hidden = false;
  $("passkey-link").href = "http://localhost:" + location.port + "/";
  $("passkey-link").textContent = $("passkey-link").href;
}

$("passkey-login").addEventListener("click", async () => {
  const name = $("login-name").value.trim();
  $("login-error").textContent = "";
  if (!name) { $("login-error").textContent = "Type your name first."; $("login-name").focus(); return; }
  const begin = await api("POST", "/api/passkey/login/begin", { name });
  if (!begin.ok) { $("login-error").textContent = begin.data.error || "Passkey sign-in is not available"; return; }
  let cred;
  try {
    cred = await navigator.credentials.get({ publicKey: {
      challenge: unb64u(begin.data.challenge), rpId: begin.data.rp_id, userVerification: "required", timeout: 60000,
      allowCredentials: begin.data.allow.map((id) => ({ type: "public-key", id: unb64u(id) })),
    } });
  } catch (_) { $("login-error").textContent = "Passkey sign-in was cancelled."; return; }
  const r = await api("POST", "/api/passkey/login/finish", {
    name, id: b64u(cred.rawId), client_data: b64u(cred.response.clientDataJSON),
    authenticator_data: b64u(cred.response.authenticatorData), signature: b64u(cred.response.signature),
  });
  if (!r.ok) { $("login-error").textContent = r.data.error || "Passkey sign-in failed"; return; }
  await signedIn(r.data);
});

function setupPasskeyCard() {
  const usable = me.kind === "personal" && me.passkey_origin && location.origin === me.passkey_origin && !!window.PublicKeyCredential;
  $("passkey-add").hidden = !usable;
  $("passkey-count").textContent = (me.passkeys ? me.passkeys + " passkey(s) added." : "No passkey yet.") +
    (usable ? "" : me.passkey_origin ? " To add one, open Maya at " + me.passkey_origin + "." : " Passkeys need Maya running on this computer.");
}

$("passkey-add").addEventListener("click", async () => {
  $("passkey-msg").textContent = "";
  const begin = await api("POST", "/api/passkey/register/begin");
  if (!begin.ok) { $("passkey-msg").textContent = begin.data.error || "Not available"; return; }
  let cred;
  try {
    cred = await navigator.credentials.create({ publicKey: {
      challenge: unb64u(begin.data.challenge), rp: { id: begin.data.rp_id, name: "Maya" },
      user: { id: unb64u(begin.data.user_id), name: begin.data.name, displayName: begin.data.name },
      pubKeyCredParams: [{ type: "public-key", alg: -7 }], attestation: "none", timeout: 60000,
      authenticatorSelection: { userVerification: "required", residentKey: "preferred" },
    } });
  } catch (_) { $("passkey-msg").textContent = "Cancelled."; return; }
  const r = await api("POST", "/api/passkey/register/finish", {
    id: b64u(cred.rawId), public_key: b64u(cred.response.getPublicKey()), alg: cred.response.getPublicKeyAlgorithm(),
    client_data: b64u(cred.response.clientDataJSON), authenticator_data: b64u(cred.response.getAuthenticatorData()),
  });
  $("passkey-msg").textContent = r.ok ? "Passkey added. Next time, sign in with it." : (r.data.error || "Could not add the passkey");
  if (r.ok) { me.passkeys = r.data.passkeys; setupPasskeyCard(); }
});

async function loadPeople() {
  const r = await api("GET", "/api/accounts").catch(() => ({ ok: false }));
  if (!r.ok) return;
  $("people-list").replaceChildren(...r.data.accounts.map((a) => el("li", a.name + " \u00b7 " + (a.kind === "office" ? "Office" : "Personal") + (a.admin ? " (administrator)" : ""))));
}

$("people-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const name = $("people-name").value.trim();
  $("people-status").textContent = "Adding\u2026";
  const r = await api("POST", "/api/accounts", { name, password: $("people-pass").value, kind: $("people-kind").value });
  $("people-pass").value = "";
  if (r.ok) $("people-name").value = "";
  $("people-status").textContent = r.ok ? name + " can sign in now." : (r.data.error || "Could not add the account");
  if (r.ok) loadPeople();
});

$("pw-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("pw-status").textContent = "";
  const r = await api("POST", "/api/password", { current: $("pw-current").value, next: $("pw-next").value });
  $("pw-current").value = "";
  $("pw-next").value = "";
  $("pw-status").textContent = r.ok ? "Password updated. Other sessions signed out." : (r.data.error || "Could not update password");
});

  let hudOn = true, hudStopSeen = null;
  hudSync = async (fold) => {
    if (!hudOn || !me) return;
    const card = [...pendingCards].pop();
    let state;
    if (card && card.d.review) {
      // The pill has no room for the words that go out, so approving happens in the window.
      state = { phase: "thinking", caption: "Click to check and approve" };
    } else if (card) {
      state = { phase: "confirm", caption: "", confirm: { proposal: card.d.proposal, summary: card.d.summary, expires_in: Math.max(0, Math.ceil((card.end - Date.now()) / 1000)) } };
    } else {
      const phase = voiceState === "speaking" ? "speaking" : voiceState === "listening" ? "listening" : chatAbort || voiceState !== "idle" ? "thinking" : "ready";
      let caption = $("voice-caption").textContent;
      if (!caption && chatAbort && hudBody && hudBody.textContent !== "…") caption = hudBody.textContent.slice(-160);
      state = { phase, caption: caption.slice(0, 300) };
    }
    if (fold) state.fold = true;
    const r = await api("POST", "/api/hud", state).catch(() => ({ ok: false, status: 0 }));
    if (!r.ok) { if (r.status === 403 || r.status === 404) hudOn = false; return; }
    if (hudStopSeen === null) hudStopSeen = r.data.stop;
    else if (r.data.stop > hudStopSeen) { hudStopSeen = r.data.stop; stopAll(); }
    for (const d of r.data.decide || []) {
      const c = [...pendingCards].find((x) => x.d.proposal === d.proposal);
      if (c) c.decide(!!d.allow);
    }
  };
  if (QUICK) {
    // A double click on empty space folds the window into the floating sign.
    document.addEventListener("dblclick", (e) => {
      if (!e.target.closest("button, textarea, input, select, label, a, summary, .msg, .modal-dialog")) hudSync(true);
    }, { signal: bound.signal });
  }
  stopAll = () => {
    const busy = !!chatAbort || pendingCards.size > 0 || voiceState !== "idle" || speechSynthesis.speaking;
    voiceRun++;
    if (voiceAbort) voiceAbort.abort();
    greetSoon = false;
    if (chatAbort) chatAbort.abort();
    for (const c of [...pendingCards]) c.cancel();
    $("converse").checked = false;
    stopListening();
    speechSynthesis.cancel();
    setVoice("idle");
    return busy;
  };
  shellEnter = enter;
  shellCleanup = () => {
    bound.abort();
    voiceRun++;
    if (voiceAbort) voiceAbort.abort();
    if (chatAbort) chatAbort.abort();
    clearInterval(hudTimer);
    stopLive();
    clearTimeout(jobsTimer);
    clearTimeout(hubTimer);
    clearTimeout(agentTimer);
    stopListening();
    speechSynthesis.cancel();
  };
}

initShell();

async function checkSetup() {
  const r = await api("GET", "/api/setup").catch(() => ({ ok: false }));
  if (r.ok && r.data.empty && r.data.local) {
    $("login-form").hidden = true;
    $("setup-form").hidden = false;
    $("setup-name").focus();
  }
}

// Keep chat history and the active conversation in sync between Maya and Ask Maya windows.
const chatChannel = typeof BroadcastChannel === "function" ? new BroadcastChannel("maya-chat") : null;
if (chatChannel) {
  chatChannel.onmessage = async (e) => {
    if (!e.data || e.data.from === WINDOW || !token || e.data.type !== "sync") return;
    await loadChatHistory();
    if (!chatAbort && current === "chat") {
      const r = await api("GET", "/api/chats").catch(() => ({ ok: false }));
      const latest = r.ok && r.data && r.data.chats && r.data.chats[0];
      if (latest && latest.id) await openSavedChat(latest.id);
    }
  };
}

// sessionStorage is per window, so the "Ask Maya" window borrows the sign-in of an open Maya window
// over a same-origin channel instead of asking for the password again.
const signInChannel = new BroadcastChannel("maya-signin");
signInChannel.onmessage = (e) => {
  if (e.data === "who?" && token) signInChannel.postMessage({ token });
  else if (QUICK && !token && e.data && typeof e.data.token === "string") {
    token = e.data.token;
    sessionStorage.setItem("maya_token", token);
    enter();
  }
};

if (token) enter(); else { checkSetup(); if (QUICK) signInChannel.postMessage("who?"); }

// Closing the "Ask Maya" window hides the status pill at once (it also hides after 5 s of silence).
addEventListener("pagehide", () => {
  if (!QUICK || !token) return;
  fetch("/api/hud", { method: "POST", keepalive: true, headers: auth({ "Content-Type": "application/json" }), body: JSON.stringify({ phase: "off" }) }).catch(() => {});
});

"use strict";
// Maya App client. Model and user text is always inserted with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("maya_token");
let me = null;

const VIEWS = {
  home: { label: "Home", view: "home" },
  chat: { label: "Chat", view: "chat" },
  code: { label: "Fix my code", view: "code" },
  learn: { label: "Learn", view: "learn" },
  profile: { label: "My profile", view: "profile" },
  canvas: { label: "Canvas", view: "canvas" },
  ide: { label: "Code IDE", view: "code" },
  agents: { label: "Agent team", view: "agents" },
  hub: { label: "Hub", view: "hub" },
  org: { label: "Neel + Vak", view: "org" },
  board: { label: "Leaderboard", view: "board" },
  egress: { label: "Privacy", view: "egress" },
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

async function api(method, url, body) {
  const opts = { method, headers: auth({ "Content-Type": "application/json" }) };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && url !== "/api/login") signedOut();
  return { ok: res.ok, status: res.status, data };
}

// POST answered with server-sent events.
async function stream(url, body, onEvent) {
  const res = await fetch(url, { method: "POST", headers: auth({ "Content-Type": "application/json" }), body: JSON.stringify(body) });
  if (res.status === 401) { signedOut(); return; }
  if (!(res.headers.get("content-type") || "").includes("event-stream")) {
    const j = await res.json().catch(() => ({ error: res.statusText }));
    onEvent({ error: j.error || res.statusText });
    return;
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
        try { onEvent(JSON.parse(chunk.slice(6))); } catch (_) { /* skip a malformed event */ }
      }
    }
  }
}

function traceClass(line) {
  if (line.includes("[MOOD")) return "mood";
  if (line.includes("[COACHING")) return "coach";
  if (/anger|angry|disappoint|reject|dismissed/i.test(line)) return "anger";
  if (/apprecia|praise|innovative|well done/i.test(line)) return "praise";
  return "";
}

// ---------- sign in / out ----------

$("login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("login-error").textContent = "";
  const r = await api("POST", "/api/login", { name: $("login-name").value, password: $("login-pass").value });
  $("login-pass").value = "";
  if (!r.ok) { $("login-error").textContent = r.data.error || "Sign-in failed"; return; }
  token = r.data.token;
  sessionStorage.setItem("maya_token", token);
  await enter();
});

$("logout").addEventListener("click", async () => {
  await api("POST", "/api/logout").catch(() => {});
  signedOut();
});

function signedOut() {
  token = null;
  me = null;
  sessionStorage.removeItem("maya_token");
  $("shell").hidden = true;
  $("who").hidden = true;
  $("login").hidden = false;
  $("chat-log").replaceChildren();
  $("jobs").replaceChildren();
  $("worker-list").replaceChildren();
  $("insp-log").replaceChildren();
  watched.clear();
  stopListening();
  speechSynthesis.cancel();
}

async function enter() {
  const r = await api("GET", "/api/me");
  if (!r.ok) return;
  me = r.data;
  $("login").hidden = true;
  $("shell").hidden = false;
  $("who").hidden = false;
  $("who-name").textContent = me.name;
  $("who-kind").textContent = me.kind;
  document.body.dataset.kind = me.kind;
  const hour = new Date().getHours();
  $("greet").textContent = (hour < 12 ? "Good morning, " : hour < 18 ? "Good afternoon, " : "Good evening, ") + me.name + ".";
  buildNav();
  document.querySelectorAll(".personal-only").forEach((e) => { e.hidden = me.kind !== "personal"; });
  $("chat-cloud-wrap").hidden = !(me.kind === "office" && me.cloud);
  $("code-tests").disabled = !me.python;
  document.querySelectorAll(".orb").forEach((o) => { o.hidden = !me.voice; });
  $("converse-wrap").hidden = !me.voice;
  document.querySelectorAll(".office-only").forEach((e) => { e.hidden = me.kind !== "office"; });
  $("route-pill").textContent = me.kind === "office" ? (me.cloud ? "Auto-route · local first, cloud via gateway" : "Local · OLMoE on this laptop") : "Local · OLMoE on this laptop";
  $("insp-route").replaceChildren(...me.models.map((m) => el("li", m)));
  setupPasskeyCard();
  $("style-folder").hidden = $("style-folder-label").hidden = !me.local_files;
  $("models").replaceChildren(...me.models.map((m) => el("li", m)));
  $("emotions").textContent = me.verified_emotions.length
    ? "Verified emotion vectors on this model: " + me.verified_emotions.join(", ") + "."
    : "No verified emotion vectors are loaded.";
  setupVoices();
  showFlag(me.flagged);
  show(me.features[0]);
  refreshJobs();
}

function showFlag(reason) {
  $("flag").hidden = !reason;
  $("flag").textContent = reason ? "This session is flagged and can no longer send anything outside this laptop: " + reason : "";
}

// ---------- navigation ----------

let current = null;

function buildNav() {
  const nav = $("nav");
  nav.replaceChildren(...me.features.map((f, i) => {
    const b = el("button");
    b.type = "button";
    b.dataset.feature = f;
    b.append(el("span", VIEWS[f].label));
    if (i < 9) b.append(el("kbd", "Alt+" + (i + 1)));
    b.addEventListener("click", () => show(f));
    return b;
  }));
}

function show(feature) {
  current = feature;
  const view = VIEWS[feature].view;
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== "view-" + view; });
  document.querySelectorAll("#nav button").forEach((b) => {
    if (b.dataset.feature === feature) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  if (feature === "ide") $("code-heading").textContent = "Code IDE: coders, Inspector and Leader";
  if (feature === "code") $("code-heading").textContent = "Fix my code";
  if (view === "code" || view === "learn" || view === "profile") loadProfile();
  if (view === "board") loadBoard();
  if (view === "egress") loadEgress();
  if (view === "hub") loadChannels();
  if (view === "org") loadOrg();
  $("main").focus({ preventScroll: true });
}

document.addEventListener("keydown", (e) => {
  if (!me) return;
  if (e.altKey && /^[1-9]$/.test(e.key)) {
    const f = me.features[Number(e.key) - 1];
    if (f) { e.preventDefault(); show(f); }
  } else if (e.ctrlKey && e.key.toLowerCase() === "k") {
    e.preventDefault();
    const target = current === "home" ? $("cmd") : $("chat-input");
    if (current !== "home" && current !== "chat") show(me.kind === "personal" ? "home" : "chat");
    (current === "home" ? $("cmd") : target).focus();
  } else if (e.ctrlKey && e.key.toLowerCase() === "m" && me.voice) {
    e.preventDefault();
    toggleMic();
  } else if (e.ctrlKey && e.key.toLowerCase() === "b") {
    e.preventDefault();
    toggleRail();
  } else if (e.ctrlKey && e.key.toLowerCase() === "i") {
    e.preventDefault();
    toggleInspector();
  } else if (e.key === "Escape") {
    $("converse").checked = false;
    stopListening();
    speechSynthesis.cancel();
    setVoice("idle");
  }
});

// ---------- rail and inspector ----------

function toggleRail() {
  const collapsed = $("shell").classList.toggle("collapsed");
  $("rail-toggle").setAttribute("aria-expanded", String(!collapsed));
  $("rail-toggle").textContent = collapsed ? "⟩" : "⟨";
  localStorage.setItem("maya_rail", collapsed ? "collapsed" : "open");
}
$("rail-toggle").addEventListener("click", toggleRail);
if (localStorage.getItem("maya_rail") === "collapsed") toggleRail();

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
  const [n, v] = await Promise.all([api("GET", "/api/neel"), api("GET", "/api/vak")]);
  if (!n.ok || !v.ok) return;
  const tense = n.data.conflicts.length;
  $("insp-org").textContent = n.data.nodes.length + " agents tracked, " + (tense ? tense + " in conflict" : "no conflicts") + " · " +
    v.data.rules.length + " company rules, " + v.data.decisions.length + " human approvals logged.";
}

// Shows, without sending anything, how the current message would look after scrubbing.
let scrubTimer = null;
function refreshScrub() {
  clearTimeout(scrubTimer);
  scrubTimer = setTimeout(async () => {
    if ($("inspector").hidden || !me) return;
    const text = (current === "chat" ? $("chat-input") : $("cmd")).value;
    if (!text.trim()) { $("insp-scrub").textContent = ""; $("insp-scrub-count").textContent = "Type a message to preview it."; return; }
    const r = await api("POST", "/api/scrub", { text });
    if (!r.ok) return;
    $("insp-scrub").textContent = r.data.text;
    $("insp-scrub-count").textContent = r.data.replaced ? r.data.replaced + " private item(s) replaced: " + [...new Set(r.data.kinds)].join(", ") : "Nothing private found.";
  }, 400);
}
$("cmd").addEventListener("input", refreshScrub);
$("chat-input").addEventListener("input", refreshScrub);

// ---------- jobs (background agents) ----------

const watched = new Map();   // id -> { next, handlers }
const progress = new Map();  // id -> model calls so far
let lastJobs = [];
let jobsTimer = null;

async function startJob(body, handlers) {
  let r = await api("POST", "/api/jobs", body);
  if (r.status === 409 && r.data.approval_needed) {
    const rule = r.data.approval_needed.title || "a company rule";
    if (!confirm("Company rule: " + rule + "\n\nApprove this task as " + me.name + "?")) {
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
  if (!r.ok) { watched.delete(id); return; }
  w.next = r.data.next;
  for (const ev of r.data.events) {
    if (ev.progress) progress.set(id, ev.progress);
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

async function refreshJobs() {
  clearTimeout(jobsTimer);
  const r = await api("GET", "/api/jobs");
  if (!r.ok) return;
  lastJobs = r.data.jobs;
  const running = lastJobs.filter((j) => j.status === "queued" || j.status === "running").length;
  $("running").hidden = running === 0;
  $("running").textContent = running + " working";
  $("jobs").replaceChildren(...(lastJobs.length ? lastJobs.map(jobCard) : [el("p", "No agents yet. Tell Maya what to do above.", "muted")]));
  renderWorkers();
  if (running) jobsTimer = setTimeout(refreshJobs, 2000);
}

// The sidebar drawer: every background worker with its live state.
function renderWorkers() {
  $("worker-list").replaceChildren(...lastJobs.slice(0, 8).map((j) => {
    const live = j.status === "queued" || j.status === "running";
    const li = el("li", null, live ? "running" : "");
    const calls = progress.get(j.id);
    li.append(el("span", j.title, "w-title"), el("span", (KIND_LABEL[j.kind] || j.kind) + " · " + j.status + (live && calls ? " · model call " + calls : ""), "w-meta"));
    li.title = j.title;
    return li;
  }));
  if (!lastJobs.length) $("worker-list").append(el("li", "No workers yet.", "w-meta"));
}

const KIND_LABEL = { agents: "Agent team", code_fix: "Code fix", learn: "Learning playlist", digest: "Meeting digest", doc: "Document" };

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
  if (j.kind === "learn") { show("learn"); resetLearn(); r.data.events.forEach(learnEvent); }
  else if (j.kind === "code_fix") { show(me.kind === "office" ? "ide" : "code"); resetCode(); r.data.events.forEach(codeEvent); }
  else if (j.kind === "agents") { show("agents"); $("agents-trace").replaceChildren(); r.data.events.forEach(agentsEvent); }
  else if (j.kind === "doc") { show("canvas"); r.data.events.forEach(canvasEvent); }
  else if (j.kind === "digest") { show("hub"); }
}

function statusText(ev, target) {
  if (ev.status) target.textContent = ev.status === "running" ? "Working" + (ev.moods ? " (agents have moods" + (ev.emotion_steering ? ", emotion steering on)" : ")") : "") + "…" : ev.status + "…";
  if (ev.progress) target.textContent = "Working… model call " + ev.progress;
  if (ev.error) target.textContent = "Error: " + ev.error;
  if (ev.done) target.textContent = "Done.";
}

// ---------- home: one sentence, several agents ----------

$("cmd-form").addEventListener("submit", (ev) => { ev.preventDefault(); runCommand($("cmd").value); });
$("examples").addEventListener("click", (ev) => {
  if (ev.target.classList.contains("chip")) { $("cmd").value = ev.target.textContent; runCommand(ev.target.textContent); }
});

async function runCommand(text) {
  text = text.trim();
  if (!text) return;
  $("cmd").value = "";
  const r = await api("POST", "/api/dispatch", { text });
  const out = $("home-answer");
  out.hidden = false;
  out.textContent = "";
  if (!r.ok) { out.textContent = r.data.error || "Could not start"; return; }
  for (const j of r.data.jobs) watch(j.id, handlersFor(j.kind));
  for (const p of r.data.problems) out.textContent += "Could not start “" + p.task + "”: " + (p.detail.error || p.status) + "\n";
  refreshJobs();
  if (r.data.chat.length) {
    out.textContent += r.data.jobs.length ? "Started " + r.data.jobs.length + " agent(s). Answering the rest:\n\n" : "";
    const base = out.textContent;
    await stream("/api/chat", { message: r.data.chat.join("\n"), bhav: true, router: "varuna" }, (e) => {
      if (e.delta) out.textContent += e.delta;
      if (e.done) { out.textContent = base + e.text; speak(e.text); }
      if (e.error) out.textContent = base + "Error: " + e.error;
    });
  } else if (r.data.jobs.length) {
    out.textContent += "Started " + r.data.jobs.length + " agent(s). They work in the background; results appear below.";
    speak("Started " + r.data.jobs.length + (r.data.jobs.length === 1 ? " worker." : " workers.") + " I will tell you when it is ready.");
  }
  if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
}

function handlersFor(kind) {
  if (kind === "learn") return { onEvent: learnEvent };
  if (kind === "code_fix") return { onEvent: codeEvent };
  if (kind === "agents") return { onEvent: agentsEvent };
  return {};
}

// ---------- chat ----------

$("chat-form").addEventListener("submit", (ev) => { ev.preventDefault(); sendChat($("chat-input").value); });
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat($("chat-input").value); }
});

async function sendChat(text) {
  text = text.trim();
  if (!text) return;
  $("chat-input").value = "";
  $("chat-send").disabled = true;
  const log = $("chat-log");
  log.append(el("div", text, "msg user"));
  const bot = el("div", null, "msg bot");
  const body = el("span", "…");
  const meta = el("span", "", "meta");
  bot.append(body, meta);
  log.append(bot);
  let started = false;
  if (!$("chat-bhav").checked) $("insp-bhav").textContent = "Mood reading is off for this message.";
  setVoice("thinking");
  await stream("/api/chat", { message: text, bhav: $("chat-bhav").checked, router: $("chat-router").value, cloud: $("chat-cloud").checked }, (e) => {
    if (e.queue) meta.textContent = "Waiting for the model (" + e.queue + " ahead)…";
    if (e.steer) {
      meta.textContent = "Reply shaped by: " + e.steer.join(", ");
      $("insp-bhav").textContent = "Your last message called for a " + e.steer.join(" and ") + " reply (read on this laptop, never stored).";
    }
    if (e.delta) { if (!started) { body.textContent = ""; started = true; } body.textContent += e.delta; }
    if (e.done) {
      body.textContent = e.text;
      meta.textContent += (meta.textContent ? " · " : "") + Math.round(e.tok_per_sec) + " tok/s";
      speak(e.text);
      if (voiceState === "thinking") setVoice(rec ? "listening" : "idle");
    }
    if (e.error) {
      body.textContent = e.error;
      bot.classList.add("error");
      if (/flagged/.test(e.error)) api("GET", "/api/me").then((m) => showFlag(m.data.flagged));
    }
    log.scrollTop = log.scrollHeight;
  });
  $("chat-send").disabled = false;
}

// ---------- code (personal fix, office IDE) ----------

document.querySelectorAll("#view-code .tab").forEach((t) => t.addEventListener("click", () => codePane(t.dataset.pane)));

function codePane(name) {
  document.querySelectorAll("#view-code .tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.pane === name)));
  $("code-diff").hidden = name !== "diff";
  $("code-trace").hidden = name !== "trace";
}

function resetCode() {
  $("code-trace").replaceChildren();
  $("code-diff").replaceChildren();
  $("code-status").textContent = "";
}

$("code-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  resetCode();
  codePane("trace");
  const button = ev.target.querySelector("button[type=submit]");
  button.disabled = true;
  await startJob({ kind: "code_fix", task: $("code-task").value, code: $("code-src").value, run_tests: $("code-tests").checked },
    { onEvent: codeEvent, onFinish: () => { button.disabled = false; } });
  button.disabled = false;
});

function codeEvent(ev) {
  statusText(ev, $("code-status"));
  if (ev.trace) $("code-trace").append(el("li", ev.trace, traceClass(ev.trace)));
  if (ev.done) {
    const b = ev.best;
    if (b) {
      renderDiff(ev.original || "", b.code);
      $("code-status").textContent = "Best fix by " + b.coder + (b.open_bugs.length ? " · open bugs: " + b.open_bugs.join("; ") : " · no open bugs") + (b.on_intent ? " · does what you asked" : " · may miss your intent") + (b.innovative ? " · praised as innovative" : "");
      codePane("diff");
    } else {
      $("code-status").textContent = "No solution passed review. See the team log.";
    }
  }
}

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
}

// ---------- learn ----------

function resetLearn() {
  $("playlist").replaceChildren();
  $("learn-note").textContent = "";
  $("learn-status").textContent = "";
}

$("learn-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  resetLearn();
  await startJob({ kind: "learn", task: $("learn-task").value }, { onEvent: learnEvent });
});

function learnEvent(ev) {
  statusText(ev, $("learn-status"));
  if (ev.playlist) {
    $("playlist").replaceChildren(...ev.playlist.map((it) => {
      const li = el("li");
      const a = el("a", "Open on YouTube");
      a.href = it.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      li.append(el("span", it.topic), el("span", it.minutes + " min", "mins"), a);
      return li;
    }));
    $("learn-status").textContent = "Playlist: " + ev.total_minutes + " of " + ev.budget_minutes + " minutes.";
    $("learn-note").textContent = ev.note;
    if (current !== "learn" && current !== "home") return;
    speak("Your playlist is ready: " + ev.playlist.length + " topics, " + ev.total_minutes + " minutes.");
  }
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
  $("learn-profile").textContent = "Using your profile: " + l.pace.replace("_", " ") + " pace, " + l.depth.replace("_", " ") + ", up to " + l.max_session_minutes + " minutes (a time in your request wins).";
  $("code-style").textContent = profile.coding ? "Fixes follow your measured style (" + profile.coding.function_case + " names, " + profile.coding.indent + ")." : "Tip: measure your coding style under My profile so fixes match it.";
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
  if (!looksCsv) return;
  const header = rows[0];
  const numeric = header.map((_, c) => rows.slice(1).every((r) => r[c] !== "" && !isNaN(Number(r[c].replace(/[%$,]/g, "")))));
  const cols = header.map((h, c) => [h, c]).filter(([, c]) => numeric[c]);
  if (!cols.length) return;
  csvRows = rows;
  $("chart-col").replaceChildren(...cols.map(([h, c]) => { const o = el("option", h); o.value = c; return o; }));
  $("chart-wrap").hidden = false;
  drawChart();
}

$("chart-col").addEventListener("change", drawChart);

function drawChart() {
  if (!csvRows) return;
  const c = Number($("chart-col").value);
  const data = csvRows.slice(1, 31).map((r) => [r[0], Number(r[c].replace(/[%$,]/g, ""))]);
  const max = Math.max(...data.map((d) => Math.abs(d[1])), 1);
  const ns = "http://www.w3.org/2000/svg";
  const rowH = 24, labelW = 140, w = 640, h = data.length * rowH + 10;
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 " + w + " " + h);
  svg.setAttribute("role", "img");
  const title = document.createElementNS(ns, "title");
  title.textContent = csvRows[0][c] + " by " + csvRows[0][0];
  svg.append(title);
  data.forEach(([label, v], i) => {
    const y = i * rowH + 5;
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", "0"); t.setAttribute("y", String(y + 15)); t.textContent = String(label).slice(0, 22);
    const r = document.createElementNS(ns, "rect");
    r.setAttribute("x", String(labelW)); r.setAttribute("y", String(y + 3)); r.setAttribute("height", "16"); r.setAttribute("rx", "3");
    r.setAttribute("width", String(Math.max(1, (Math.abs(v) / max) * (w - labelW - 70))));
    const vt = document.createElementNS(ns, "text");
    vt.setAttribute("x", String(labelW + (Math.abs(v) / max) * (w - labelW - 70) + 6)); vt.setAttribute("y", String(y + 15)); vt.textContent = String(v);
    svg.append(t, r, vt);
  });
  $("chart").replaceChildren(svg);
}

$("canvas-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("canvas-answer").textContent = "";
  await startJob({ kind: "doc", task: $("canvas-ask").value || "Explain this for the team", text: $("canvas-text").value }, { onEvent: canvasEvent });
});

function canvasEvent(ev) {
  statusText(ev, $("canvas-status"));
  if (ev.answer) $("canvas-answer").textContent = ev.answer;
}

// ---------- agent team (office) ----------

$("agents-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("agents-trace").replaceChildren();
  $("agents-answer").textContent = "";
  await startJob({ kind: "agents", task: $("agents-task").value }, { onEvent: agentsEvent });
});

function agentsEvent(ev) {
  statusText(ev, $("agents-status"));
  if (ev.trace) $("agents-trace").append(el("li", ev.trace, traceClass(ev.trace)));
  if (ev.answer) $("agents-answer").textContent = ev.answer;
  if (ev.needs_approval) {
    $("agents-status").textContent = "The Leader stopped a step it judged irreversible.";
    const task = $("agents-task").value.trim();
    if (task && confirm("The agents marked a step of this task as irreversible and stopped it.\n\nApprove it as " + me.name + " and run again?")) {
      $("agents-trace").replaceChildren();
      startJob({ kind: "agents", task, approved: true }, { onEvent: agentsEvent });
    }
  }
}

// ---------- hub (office) ----------

let channel = "general";
let lastMsg = 0;
let hubTimer = null;

async function loadChannels() {
  const r = await api("GET", "/api/hub/channels");
  if (!r.ok) return;
  $("channel-list").replaceChildren(...r.data.channels.map((c) => {
    const li = el("li");
    const b = el("button", "# " + c);
    b.type = "button";
    if (c === channel) b.setAttribute("aria-current", "true");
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
  const r = await api("GET", "/api/hub/messages?channel=" + encodeURIComponent(channel) + "&after=" + lastMsg);
  if (r.ok) {
    for (const m of r.data.messages) {
      const li = el("li");
      li.append(el("span", m.author, "author"), el("span", new Date(m.unix_time * 1000).toLocaleString(), "time"), el("div", m.text));
      $("message-list").append(li);
      lastMsg = m.id;
    }
    if (r.data.messages.length) $("message-list").scrollTop = $("message-list").scrollHeight;
  }
  hubTimer = setTimeout(loadMessages, 3000);
}

$("channel-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/hub/channels", { name: $("channel-name").value.trim() });
  if (r.ok) { channel = $("channel-name").value.trim(); $("channel-name").value = ""; loadChannels(); }
  else alert(r.data.error || "Could not add the channel");
});

$("post-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const r = await api("POST", "/api/hub/messages", { channel, text: $("post-text").value });
  if (r.ok) { $("post-text").value = ""; loadMessages(); }
});

$("digest-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("digest-status").textContent = "Summarising…";
  await startJob({ kind: "digest", task: $("digest-title").value || "Meeting", text: $("digest-text").value, channel }, {
    onEvent: (e) => { statusText(e, $("digest-status")); if (e.posted_to) { $("digest-status").textContent = "Posted to #" + e.posted_to + "."; loadMessages(); } },
  });
});

// ---------- org: Neel + Vak (office) ----------

function bar(value, bad) {
  const s = el("span", null, "bar" + (bad ? " bad" : ""));
  s.style.width = Math.round(Math.abs(value) * 60) + "px";
  return s;
}

async function loadOrg() {
  const [n, v, t] = await Promise.all([api("GET", "/api/neel"), api("GET", "/api/vak"), api("GET", "/api/org/terms")]);
  if (n.ok) {
    const edges = new Map(n.data.edges.map((e) => [e.to, e]));
    const rows = n.data.nodes.map((node) => {
      const e = edges.get(node.id) || { tone: 0, friction: 0 };
      const tr = el("tr");
      const tone = el("td"); tone.append(bar(e.tone, e.tone < 0), document.createTextNode(e.tone.toFixed(2)));
      const fr = el("td"); fr.append(bar(e.friction, true), document.createTextNode(e.friction.toFixed(2)));
      tr.append(el("td", node.id), el("td", node.standing.toFixed(0)), tone, fr);
      return tr;
    });
    $("neel-body").replaceChildren(...(rows.length ? rows : [el("tr")]));
    $("neel-conflicts").replaceChildren(...(n.data.conflicts.length
      ? n.data.conflicts.map((c) => el("li", c.agent + ": " + c.cause.replace("_", " ") + " (friction " + c.friction.toFixed(2) + ")"))
      : [el("li", "No conflicts.")]));
  }
  if (v.ok) {
    $("vak-list").replaceChildren(...v.data.rules.map((r) => {
      const li = el("li");
      li.append(el("b", r.title), el("span", r.severity, "sev " + r.severity), el("div", r.then.replace("_", " ") + " · " + (r.source || r.id), "muted small"));
      return li;
    }));
    $("vak-json").value = JSON.stringify(v.data.rules, null, 2);
    $("vak-decisions").replaceChildren(...(v.data.decisions.length
      ? v.data.decisions.slice().reverse().map((d) => el("li", new Date(d.unix_time * 1000).toLocaleString() + " · " + d.approver + " approved “" + d.task + "” (" + d.rule + ")"))
      : [el("li", "No approvals yet.")]));
  }
  if (t.ok) $("terms").value = t.data.terms.join("\n");
}

$("vak-save").addEventListener("click", async () => {
  let rules;
  try { rules = JSON.parse($("vak-json").value); } catch (e) { $("vak-msg").textContent = "Not valid JSON: " + e.message; return; }
  const r = await api("POST", "/api/vak", { rules });
  $("vak-msg").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
  if (r.ok) loadOrg();
});

$("terms-save").addEventListener("click", async () => {
  const r = await api("POST", "/api/org/terms", { terms: $("terms").value.split("\n") });
  $("terms-msg").textContent = r.ok ? "Saved." : (r.data.error || "Could not save");
});

// ---------- leaderboard, privacy ----------

async function loadBoard() {
  const r = await api("GET", "/api/leaderboard");
  const rows = (r.ok ? r.data.agents : []).map((a) => {
    const tr = el("tr");
    [a.name, a.points.toFixed(0), a.tasks, a.praised, a.rejected, a.bugs_fixed, a.innovative, a.false_alarms].forEach((v) => tr.append(el("td", String(v))));
    return tr;
  });
  if (!rows.length) {
    const td = el("td", "No agent has worked in your space yet.");
    td.colSpan = 8;
    const tr = el("tr");
    tr.append(td);
    rows.push(tr);
  }
  $("board-body").replaceChildren(...rows);
}

async function loadEgress() {
  const r = await api("GET", "/api/egress");
  const items = (r.ok ? r.data.entries : []).slice().reverse().map((e) => el("li",
    new Date(e.unix_time * 1000).toLocaleString() + " · " + e.provider + " · " + e.bytes + " bytes · " +
    (e.allowed ? "sent" : "blocked: " + e.flag) + " · fingerprint " + e.sha256.slice(0, 12)));
  $("egress-list").replaceChildren(...(items.length ? items : [el("li", "Nothing has left this laptop.")]));
}

// ---------- voice: conversation state machine (local Whisper in, offline voices out) ----------
//
// idle -> listening -> transcribing -> thinking -> speaking -> (conversation on: listening | off: idle).
// Speech start and end are found by loudness, so a reply is sent when the user stops talking. In
// conversation mode the mic stays open while Maya speaks, and talking over her interrupts her.

const VOICE_LABEL = { idle: "", listening: "Listening…", transcribing: "Transcribing on this laptop…", thinking: "Thinking…", speaking: "Speaking… (talk to interrupt)" };
const SPEECH_RMS = 0.02;        // above this a chunk counts as speech
const BARGE_IN_RMS = 0.06;      // louder bar while Maya talks, so her own voice does not trigger it
const END_SILENCE_MS = 1200;
const MAX_UTTERANCE_MS = 30000; // the server takes 60 s; 30 s keeps the upload under 1 MB
const PREROLL_CHUNKS = 6;       // keep ~0.5 s before speech so the first word is not cut
let voiceState = "idle";
let rec = null;

function setVoice(state) {
  voiceState = state;
  document.body.dataset.voice = state;
  $("voice-state").textContent = VOICE_LABEL[state];
  document.querySelectorAll(".orb").forEach((o) => o.setAttribute("aria-pressed", String(!!rec)));
}

document.querySelectorAll(".orb").forEach((o) => o.addEventListener("click", toggleMic));
$("converse").addEventListener("change", () => {
  if ($("converse").checked) {
    if (localVoice) $("speak").checked = true;
    if (!rec) startListening();
  } else if (rec && !rec.speech) {
    stopListening();
    setVoice("idle");
  }
});

function toggleMic() {
  if (rec) finishUtterance(rec.speech); else startListening();
}

async function startListening() {
  if (rec) return;
  let media;
  try { media = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch (_) { $("voice-state").textContent = "Microphone blocked"; return; }
  const ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(media);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunkMs = 4096 / ctx.sampleRate * 1000;
  rec = { media, ctx, src, proc, analyser, chunks: [], speech: false, loud: 0, silentMs: 0, spokenMs: 0, idleMs: 0 };
  const r = rec;
  proc.onaudioprocess = (e) => {
    const data = new Float32Array(e.inputBuffer.getChannelData(0));
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    const bar = voiceState === "speaking" ? BARGE_IN_RMS : SPEECH_RMS;
    r.chunks.push(data);
    if (!r.speech) {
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
    r.silentMs = rms < SPEECH_RMS * 0.6 ? r.silentMs + chunkMs : 0;
    if (r.silentMs >= END_SILENCE_MS || r.spokenMs >= MAX_UTTERANCE_MS) finishUtterance(true);
  };
  src.connect(analyser);
  src.connect(proc);
  proc.connect(ctx.destination);
  speechSynthesis.cancel();
  setVoice("listening");
  drawOrbs();
}

// Closes the mic and returns the captured chunks and their sample rate.
function stopListening() {
  const r = rec;
  rec = null;
  if (!r) return null;
  r.proc.onaudioprocess = null;
  r.proc.disconnect(); r.src.disconnect();
  r.media.getTracks().forEach((t) => t.stop());
  const rate = r.ctx.sampleRate;
  r.ctx.close();
  setVoice(voiceState);
  return { chunks: r.chunks, rate };
}

async function finishUtterance(send) {
  const got = stopListening();
  if (!got || !send) { setVoice("idle"); return; }
  setVoice("transcribing");
  const res = await fetch("/api/voice", { method: "POST", headers: auth({ "Content-Type": "audio/wav" }), body: encodeWav(got.chunks, got.rate, 16000) });
  const data = await res.json().catch(() => ({}));
  if ($("converse").checked) startListening();
  if (!res.ok || !data.text || !data.text.trim()) {
    setVoice(rec ? "listening" : "idle");
    $("voice-state").textContent = data.error || "Did not catch that";
    return;
  }
  setVoice("thinking");
  if (me.kind === "personal") { if (current !== "home") show("home"); $("cmd").value = data.text; runCommand(data.text); }
  else { if (current !== "chat") show("chat"); sendChat(data.text); }
}

// The orb shows the live mic level, so the user can see Maya hears them.
let orbLoop = false;
function drawOrbs() {
  if (orbLoop) return;
  orbLoop = true;
  const canvases = [...document.querySelectorAll(".orb canvas")];
  const wave = new Uint8Array(256);
  const colors = { idle: "#30363d", listening: "#f85149", transcribing: "#d29922", thinking: "#d29922", speaking: "#3fb950" };
  const frame = () => {
    let level = 0;
    if (rec) {
      rec.analyser.getByteTimeDomainData(wave);
      for (const v of wave) level = Math.max(level, Math.abs(v - 128) / 128);
    }
    for (const c of canvases) {
      const g = c.getContext("2d");
      g.clearRect(0, 0, c.width, c.height);
      g.fillStyle = colors[voiceState] || colors.idle;
      g.beginPath();
      g.arc(c.width / 2, c.height / 2, 7 + Math.min(1, level * 2.5) * 13, 0, Math.PI * 2);
      g.fill();
    }
    if (rec || voiceState !== "idle") requestAnimationFrame(frame); else orbLoop = false;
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

// Only voices that run on this computer: online voices would send the text away.
function setupVoices() {
  const pick = () => {
    const voices = speechSynthesis.getVoices().filter((v) => v.localService && v.lang.startsWith("en"));
    localVoice = voices[0] || null;
    $("speak").disabled = !localVoice;
    $("speak").parentElement.title = localVoice ? "Read replies aloud with " + localVoice.name + " (offline)" : "No offline voice is installed";
  };
  pick();
  speechSynthesis.onvoiceschanged = pick;
}

function speak(text) {
  if (!$("speak").checked || !localVoice || !text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.slice(0, 600));
  u.voice = localVoice;
  u.onstart = () => { setVoice("speaking"); drawOrbs(); };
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
  token = r.data.token;
  sessionStorage.setItem("maya_token", token);
  await enter();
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

if (token) enter();

"use strict";
// Maya App client. All model and user text is inserted with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("maya_token");
let me = null;

function headers() {
  return { "Content-Type": "application/json", Authorization: "Bearer " + token };
}

async function getJson(url) {
  const res = await fetch(url, { headers: headers() });
  if (res.status === 401) { signedOut(); throw new Error("Please sign in"); }
  return res.json();
}

// POST that answers with server-sent events; calls onEvent for each JSON event.
async function stream(url, body, onEvent) {
  const res = await fetch(url, { method: "POST", headers: headers(), body: JSON.stringify(body) });
  if (res.status === 401) { signedOut(); return; }
  const type = res.headers.get("content-type") || "";
  if (!type.includes("event-stream")) {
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
        try { onEvent(JSON.parse(chunk.slice(6))); } catch (_) { /* ignore a malformed event */ }
      }
    }
  }
}

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

// ---------- sign in / out ----------

$("login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("login-error").textContent = "";
  const res = await fetch("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("login-name").value, password: $("login-pass").value }),
  });
  const j = await res.json().catch(() => ({}));
  $("login-pass").value = "";
  if (!res.ok) { $("login-error").textContent = j.error || "Sign-in failed"; return; }
  token = j.token;
  sessionStorage.setItem("maya_token", token);
  await enter();
});

$("logout").addEventListener("click", async () => {
  await fetch("/api/logout", { method: "POST", headers: headers() }).catch(() => {});
  signedOut();
});

function signedOut() {
  token = null;
  me = null;
  sessionStorage.removeItem("maya_token");
  $("home").hidden = true;
  $("who").hidden = true;
  $("login").hidden = false;
  $("chat-log").replaceChildren();
}

async function enter() {
  try { me = await getJson("/api/me"); } catch (_) { return; }
  $("login").hidden = true;
  $("home").hidden = false;
  $("who").hidden = false;
  $("who-name").textContent = me.name;
  $("who-kind").textContent = me.kind;
  document.body.dataset.kind = me.kind;
  // Show only what the server says this account may use (the server enforces it too).
  document.querySelectorAll("[data-feature]").forEach((b) => { b.hidden = !me.features.includes(b.dataset.feature); });
  document.querySelectorAll(".personal-only").forEach((e) => { e.hidden = me.kind !== "personal"; });
  $("chat-cloud-wrap").hidden = !(me.kind === "office" && me.cloud);
  $("code-tests").disabled = !me.python;
  $("models").replaceChildren(...me.models.map((m) => el("li", m)));
  $("emotions").textContent = me.verified_emotions.length
    ? "Verified emotions on this model: " + me.verified_emotions.join(", ") + "."
    : "No verified emotion vectors are loaded; emotions are described in prompts only.";
  showFlag(me.flagged);
  showTab("chat");
}

function showFlag(reason) {
  $("flag").hidden = !reason;
  $("flag").textContent = reason ? "This session is flagged and can no longer send anything outside this laptop: " + reason : "";
}

// ---------- tabs ----------

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

function showTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  ["chat", "agents", "code", "board", "egress"].forEach((t) => { $("tab-" + t).hidden = t !== name; });
  if (name === "board") loadBoard();
  if (name === "egress") loadEgress();
}

// ---------- chat ----------

$("chat-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = $("chat-input").value.trim();
  if (!text) return;
  $("chat-input").value = "";
  $("chat-send").disabled = true;
  const log = $("chat-log");
  log.append(el("div", text, "msg user"));
  const bot = el("div", "", "msg bot");
  const body = el("span", "…");
  const meta = el("span", "", "meta");
  bot.append(body, meta);
  log.append(bot);
  let started = false;
  await stream("/api/chat", {
    message: text,
    bhav: $("chat-bhav").checked,
    router: $("chat-router").value,
    cloud: $("chat-cloud").checked,
  }, (e) => {
    if (e.queue) meta.textContent = "Waiting for the model (" + e.queue + " ahead)…";
    if (e.steer) meta.textContent = "Reply shaped by: " + e.steer.join(", ");
    if (e.delta) { if (!started) { body.textContent = ""; started = true; } body.textContent += e.delta; }
    if (e.done) { body.textContent = e.text; meta.textContent += (meta.textContent ? " · " : "") + Math.round(e.tok_per_sec) + " tok/s"; }
    if (e.error) {
      body.textContent = e.error;
      bot.classList.add("error");
      if (/flagged/.test(e.error)) getJson("/api/me").then((m) => showFlag(m.flagged)).catch(() => {});
    }
    log.scrollTop = log.scrollHeight;
  });
  $("chat-send").disabled = false;
});

// ---------- agent team and code fix ----------

function traceClass(line) {
  if (line.includes("[MOOD")) return "mood";
  if (line.includes("[COACHING")) return "coach";
  if (/anger|angry|disappoint|reject/i.test(line)) return "anger";
  if (/apprecia|praise|well done|innovative/i.test(line)) return "praise";
  return "";
}

async function runTeam(url, payload, ids, onDone) {
  const form = $(ids.form);
  const button = form.querySelector("button");
  const status = $(ids.status);
  const trace = $(ids.trace);
  button.disabled = true;
  trace.replaceChildren();
  status.textContent = "Starting…";
  await stream(url, payload, (e) => {
    if (e.queue) status.textContent = "Waiting for the model (" + e.queue + " ahead)…";
    if (e.moods !== undefined) status.textContent = "Team is working" + (e.moods ? " (with moods" + (e.emotion_steering ? " and emotion steering" : "") + ")" : "") + "…";
    if (e.progress) status.textContent = "Team is working… model call " + e.progress;
    if (e.note) trace.append(el("li", e.note, "coach"));
    if (e.trace) trace.append(el("li", e.trace, traceClass(e.trace)));
    if (e.error) status.textContent = "Error: " + e.error;
    if (e.done) { status.textContent = "Done."; onDone(e); }
  });
  button.disabled = false;
}

$("agents-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  $("agents-answer").textContent = "";
  runTeam("/api/agents", { task: $("agents-task").value, approve: $("agents-approve").checked },
    { form: "agents-form", status: "agents-status", trace: "agents-trace" },
    (e) => { $("agents-answer").textContent = e.answer || ""; });
});

$("code-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  $("code-best").textContent = "";
  runTeam("/api/code-fix", { task: $("code-task").value, code: $("code-src").value, run_tests: $("code-tests").checked },
    { form: "code-form", status: "code-status", trace: "code-trace" },
    (e) => {
      const b = e.best;
      $("code-best").textContent = b
        ? b.code + "\n\n# by " + b.coder + (b.open_bugs.length ? " · open bugs: " + b.open_bugs.join("; ") : " · no open bugs") + (b.innovative ? " · innovative" : "")
        : "No solution passed review.";
    });
});

// ---------- leaderboard and egress ----------

async function loadBoard() {
  const j = await getJson("/api/leaderboard").catch(() => ({ agents: [] }));
  const rows = j.agents.map((a) => {
    const tr = document.createElement("tr");
    [a.name, a.points.toFixed(0), a.tasks, a.praised, a.rejected, a.bugs_fixed, a.innovative, a.false_alarms]
      .forEach((v) => tr.append(el("td", String(v))));
    return tr;
  });
  if (!rows.length) {
    const td = el("td", "No agent has worked in your space yet.");
    td.colSpan = 8;
    const tr = document.createElement("tr");
    tr.append(td);
    rows.push(tr);
  }
  $("board-body").replaceChildren(...rows);
}

async function loadEgress() {
  const j = await getJson("/api/egress").catch(() => ({ entries: [] }));
  const items = j.entries.slice().reverse().map((e) => el("li",
    new Date(e.unix_time * 1000).toLocaleString() + " · " + e.provider + " · " + e.bytes + " bytes · " +
    (e.allowed ? "sent" : "blocked: " + e.flag) + " · fingerprint " + e.sha256.slice(0, 12)));
  $("egress-list").replaceChildren(...(items.length ? items : [el("li", "Nothing has left this laptop.")]));
}

if (token) enter();

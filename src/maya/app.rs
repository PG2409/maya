//! Maya App: one local web app. Sign-in decides the space (office or personal). Every request is
//! checked on the server against the session and the model plan in `provider_router`; the UI only
//! shows what the server allows.

use crate::maya::accounts::{space_dir, AccountKind, AccountStore, LoginError, Sessions};
use crate::maya::bhav::{AffectVector, BhavMode, BhavState};
use crate::maya::gateway::{self, EgressEntry, Outbound};
use crate::maya::graph1::code_team::{run_code_team, CodeChecks, CodeTeamOptions, NoChecks, PythonChecks};
use crate::maya::graph1::reputation::Leaderboard;
use crate::maya::graph1::run::{run_graph1, Graph1RunOptions};
use crate::maya::graph1::{Agent, EngineAgent};
use crate::maya::profile::{runtime_profile, runtime_steer, Router};
use crate::maya::provider_router::{self, Plan, Provider, Task};
use crate::server::{format_chat_prompt, OpenAiChatMessage, TefqServerState};
use crate::tefq_engine::TefqGenerateConfig;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Instant;

const INDEX_HTML: &str = include_str!("../../ui/index.html");
const APP_JS: &str = include_str!("../../ui/app.js");
const APP_CSS: &str = include_str!("../../ui/app.css");
const HISTORY_MESSAGES: usize = 12;
const MAX_MESSAGE_CHARS: usize = 8_000;
const MAX_TASK_CHARS: usize = 4_000;
const MAX_CODE_BYTES: usize = 20_000;
/// Emotion concepts the agent roles steer (roles.rs); steering is on only if one is verified.
const AGENT_CONCEPTS: [&str; 3] = ["calm", "care", "vigilance"];

type Engine = Arc<Mutex<TefqServerState>>;

pub struct AppState {
    root: PathBuf,
    accounts: Mutex<AccountStore>,
    sessions: Mutex<Sessions>,
    waiting: AtomicUsize,
    /// Python for code-team checks (`SRI_PYTHON`). Tests run only when the user confirms.
    pub python: Option<PathBuf>,
    /// Cloud provider name if one is configured. Every cloud call goes through `gateway`.
    pub cloud: Option<String>,
    /// Shree concepts that passed every gate on the loaded model (names only, for the UI).
    pub verified_emotions: Vec<String>,
}

impl AppState {
    pub fn default_root() -> PathBuf {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("maya")
    }

    pub fn accounts_path(root: &Path) -> PathBuf {
        root.join("accounts.json")
    }

    pub fn open(root: PathBuf) -> Result<Self, String> {
        let accounts = AccountStore::load(&Self::accounts_path(&root))?;
        Ok(Self {
            root,
            accounts: Mutex::new(accounts),
            sessions: Mutex::new(Sessions::default()),
            waiting: AtomicUsize::new(0),
            python: None,
            cloud: None,
            verified_emotions: Vec::new(),
        })
    }

    pub fn account_count(&self) -> usize {
        self.accounts.lock().map(|a| a.accounts.len()).unwrap_or(0)
    }
}

fn path_of(uri: &str) -> &str {
    uri.split('?').next().unwrap_or(uri)
}

pub fn is_app_route(uri: &str) -> bool {
    let p = path_of(uri);
    matches!(p, "/" | "/index.html" | "/app.js" | "/app.css") || p.starts_with("/api/")
}

// ---------- HTTP helpers ----------

const SECURITY_HEADERS: &str = "X-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n";

fn write_static<W: Write>(w: &mut W, content_type: &str, body: &str) -> Result<(), String> {
    // Strict CSP: only this app's own script and style, no inline code, no framing.
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nConnection: close\r\n\r\n",
        body.len()
    );
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(body.as_bytes())).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn write_json<W: Write>(w: &mut W, status: &str, v: &Value) -> Result<(), String> {
    let body = v.to_string();
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n",
        body.len()
    );
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(body.as_bytes())).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn json_err<W: Write>(w: &mut W, status: &str, msg: &str) -> Result<(), String> {
    write_json(w, status, &json!({ "error": msg }))
}

fn sse_start<W: Write>(w: &mut W) -> Result<(), String> {
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n");
    w.write_all(head.as_bytes()).and_then(|()| w.flush()).map_err(|e| e.to_string())
}

/// Sends one event; `false` when the client has gone away.
fn sse<W: Write>(w: &mut W, v: &Value) -> bool {
    w.write_all(format!("data: {v}\n\n").as_bytes()).and_then(|()| w.flush()).is_ok()
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, String> {
    serde_json::from_slice(body).map_err(|e| format!("Invalid request: {e}"))
}

// ---------- sessions ----------

struct Ctx {
    token: String,
    kind: AccountKind,
    name: String,
    flagged: Option<String>,
    space: PathBuf,
}

fn lock<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>, String> {
    m.lock().map_err(|_| "internal state lock poisoned".to_string())
}

fn authorize(app: &AppState, auth: Option<&str>) -> Result<Ctx, (&'static str, &'static str)> {
    let token = auth
        .and_then(|v| v.trim().strip_prefix("Bearer "))
        .map(str::trim)
        .ok_or(("401 Unauthorized", "Please sign in"))?;
    let mut sessions = app.sessions.lock().map_err(|_| ("500 Internal Server Error", "lock poisoned"))?;
    let s = sessions
        .get_mut(token, Instant::now())
        .ok_or(("401 Unauthorized", "Your session has ended. Please sign in again"))?;
    Ok(Ctx {
        token: token.to_string(),
        kind: s.kind,
        name: s.name.clone(),
        flagged: s.flagged.clone(),
        space: space_dir(&app.root, s.kind, &s.user_id),
    })
}

fn flag_session(app: &AppState, token: &str, reason: &str) {
    if let Ok(mut sessions) = app.sessions.lock() {
        if let Some(s) = sessions.get_mut(token, Instant::now()) {
            s.flagged.get_or_insert_with(|| reason.to_string());
        }
    }
}

/// Waits for the one model on the GPU, telling the client its place in line.
fn lock_engine<'a, W: Write>(
    app: &AppState,
    engine: Option<&'a Engine>,
    w: &mut W,
) -> Result<MutexGuard<'a, TefqServerState>, String> {
    let e = engine.ok_or("No model is loaded")?;
    match e.try_lock() {
        Ok(g) => return Ok(g),
        Err(TryLockError::Poisoned(_)) => return Err("engine lock poisoned".into()),
        Err(TryLockError::WouldBlock) => {}
    }
    let ahead = app.waiting.fetch_add(1, Ordering::SeqCst) + 1;
    sse(w, &json!({ "queue": ahead }));
    let g = e.lock().map_err(|_| "engine lock poisoned".to_string());
    app.waiting.fetch_sub(1, Ordering::SeqCst);
    g
}

// ---------- routes ----------

pub fn handle<W: Write>(
    app: &AppState,
    engine: Option<&Engine>,
    method: &str,
    uri: &str,
    auth: Option<&str>,
    body: &[u8],
    w: &mut W,
) -> Result<(), String> {
    let p = path_of(uri);
    match (method, p) {
        ("GET", "/" | "/index.html") => return write_static(w, "text/html; charset=utf-8", INDEX_HTML),
        ("GET", "/app.js") => return write_static(w, "text/javascript; charset=utf-8", APP_JS),
        ("GET", "/app.css") => return write_static(w, "text/css; charset=utf-8", APP_CSS),
        ("POST", "/api/login") => return login(app, body, w),
        _ => {}
    }
    let ctx = match authorize(app, auth) {
        Ok(c) => c,
        Err((status, msg)) => return json_err(w, status, msg),
    };
    match (method, p) {
        ("POST", "/api/logout") => {
            lock(&app.sessions)?.logout(&ctx.token);
            write_json(w, "200 OK", &json!({ "ok": true }))
        }
        ("GET", "/api/me") => me(app, &ctx, w),
        ("GET", "/api/leaderboard") => {
            let board = Leaderboard::load(&ctx.space.join("leaderboard.json"))?;
            write_json(w, "200 OK", &json!({ "agents": board.ranked() }))
        }
        ("GET", "/api/egress") => write_json(w, "200 OK", &json!({ "entries": gateway::read_egress(&ctx.space, 50) })),
        ("POST", "/api/chat") => chat(app, engine, &ctx, body, w),
        ("POST", "/api/agents") => team(app, engine, &ctx, Task::AgentTeam, body, w),
        ("POST", "/api/code-fix") => team(app, engine, &ctx, Task::CodeFix, body, w),
        _ => json_err(w, "404 Not Found", "Not found"),
    }
}

#[derive(Deserialize)]
struct LoginReq {
    name: String,
    password: String,
}

fn login<W: Write>(app: &AppState, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: LoginReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    let res = {
        let accounts = lock(&app.accounts)?;
        lock(&app.sessions)?.login(&accounts, &req.name, &req.password, Instant::now())
    };
    match res {
        Ok(token) => {
            let ctx = authorize(app, Some(&format!("Bearer {token}"))).map_err(|(_, m)| m.to_string())?;
            write_json(w, "200 OK", &json!({ "token": token, "name": ctx.name, "kind": ctx.kind.as_str() }))
        }
        Err(LoginError::BadCredentials) => json_err(w, "401 Unauthorized", "Wrong name or password"),
        Err(LoginError::TooManyAttempts) => json_err(w, "429 Too Many Requests", "Too many attempts. Wait a minute and try again"),
        Err(LoginError::Internal(e)) => {
            eprintln!("login failed: {e}");
            json_err(w, "500 Internal Server Error", "Sign-in failed; see server log")
        }
    }
}

fn me<W: Write>(app: &AppState, ctx: &Ctx, w: &mut W) -> Result<(), String> {
    let features: &[&str] = match ctx.kind {
        AccountKind::Office => &["chat", "agents", "code-fix"],
        AccountKind::Personal => &["chat", "code-fix"],
    };
    write_json(
        w,
        "200 OK",
        &json!({
            "name": ctx.name,
            "kind": ctx.kind.as_str(),
            "flagged": ctx.flagged,
            "features": features,
            "models": provider_router::describe(ctx.kind),
            "verified_emotions": app.verified_emotions,
            "python": app.python.is_some(),
            "cloud": app.cloud,
        }),
    )
}

#[derive(Deserialize)]
struct ChatReq {
    message: String,
    #[serde(default)]
    bhav: bool,
    #[serde(default)]
    router: String,
    #[serde(default)]
    cloud: bool,
}

fn chat<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: ChatReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    let message = req.message.trim().to_string();
    if message.is_empty() || message.chars().count() > MAX_MESSAGE_CHARS {
        return json_err(w, "400 Bad Request", "Message must be 1-8000 characters");
    }
    let plan = match provider_router::plan(ctx.kind, Task::Chat, req.bhav, app.cloud.as_deref(), req.cloud) {
        Ok(p) => p,
        Err(e) => return json_err(w, "403 Forbidden", e),
    };
    if let Provider::Cloud(provider) = &plan.provider {
        return cloud_chat(app, ctx, provider, &message, w);
    }
    let router = Router::parse(&req.router);

    // Bhav and history live in the session (memory only, B-5).
    let (msgs, steer, temperature) = {
        let mut sessions = lock(&app.sessions)?;
        let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
            return json_err(w, "401 Unauthorized", "Your session has ended. Please sign in again");
        };
        if plan.bhav {
            if s.bhav.mode == BhavMode::Neutral {
                s.bhav = BhavState::active(AffectVector::neutral(), 0.5, 1.0);
            }
            s.bhav.observe_text(&message);
        } else {
            s.bhav.pause();
        }
        let profile = runtime_profile(&s.bhav, router);
        let steer = if plan.reply_steering { runtime_steer(&s.bhav, router) } else { Vec::new() };
        s.history.push(OpenAiChatMessage { role: "user".into(), content: message.clone() });
        let excess = s.history.len().saturating_sub(HISTORY_MESSAGES);
        s.history.drain(..excess);
        let mut msgs = vec![OpenAiChatMessage { role: "system".into(), content: profile.system_preamble }];
        msgs.extend(s.history.iter().cloned());
        (msgs, steer, profile.temperature)
    };

    sse_start(w)?;
    let mut guard = match lock_engine(app, engine, w) {
        Ok(g) => g,
        Err(e) => {
            sse(w, &json!({ "error": e }));
            return Ok(());
        }
    };
    let st = &mut *guard;
    // Show which emotion shapes this reply; only verified vectors are applied.
    let steering = st.shree.as_ref().map(|p| p.steering_for(&steer)).unwrap_or_default();
    if !steering.is_empty() {
        let names: Vec<&str> = steer.iter().map(|(c, _)| c.as_str()).collect();
        sse(w, &json!({ "steer": names }));
    }
    let prompt = format_chat_prompt(&msgs, &st.model_type);
    let cfg = TefqGenerateConfig {
        max_tokens: 400,
        greedy: temperature <= 1e-6,
        temperature: temperature.max(0.0),
        seed: 42,
    };
    let res = st.engine.set_steering(steering).and_then(|()| {
        let mut on_text = |d: &str| sse(w, &json!({ "delta": d }));
        st.engine.generate_streaming(&prompt, &cfg, Some(&mut on_text))
    });
    // Steering is per request: never let one user's state leak into the next request.
    let _ = st.engine.set_steering(Vec::new());
    drop(guard);
    match res {
        Ok(r) => {
            if let Ok(mut sessions) = app.sessions.lock() {
                if let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) {
                    s.history.push(OpenAiChatMessage { role: "assistant".into(), content: r.text.clone() });
                }
            }
            sse(w, &json!({ "done": true, "text": r.text, "tok_per_sec": r.telemetry.decode_tok_per_sec }));
        }
        Err(e) => {
            eprintln!("generation failed: {e}");
            sse(w, &json!({ "error": "Generation failed; see server log" }));
        }
    }
    Ok(())
}

/// Office chat routed to a cloud model: only through the gateway, which flags the session on
/// any violation. Sending itself is not enabled yet, so nothing leaves the machine.
fn cloud_chat<W: Write>(app: &AppState, ctx: &Ctx, provider: &str, message: &str, w: &mut W) -> Result<(), String> {
    let out = Outbound { task: message.to_string(), context: Vec::new(), tools: Vec::new() };
    match gateway::check(&out, ctx.flagged.is_some()) {
        Err(reason) => {
            flag_session(app, &ctx.token, &reason.to_string());
            gateway::log_egress(&ctx.space, &EgressEntry::new(provider, message, Some(&reason))?)?;
            json_err(w, "403 Forbidden", &format!("Blocked, and this session is now flagged: {reason}"))
        }
        // shortcut: no HTTPS client crate is approved yet, so cloud sending stops here. Add one
        // (with the user's OK), send the checked payload, then log_egress(allowed).
        Ok(_payload) => json_err(
            w,
            "501 Not Implemented",
            "Cloud sending is not enabled yet (needs an approved HTTPS client). Nothing was sent.",
        ),
    }
}

#[derive(Deserialize)]
struct TeamReq {
    task: String,
    /// Code the user pasted for the code team to fix.
    #[serde(default)]
    code: String,
    /// Run Inspector tests in the Python sandbox (executes model-written code).
    #[serde(default)]
    run_tests: bool,
    /// Graph1: approve irreversible steps.
    #[serde(default)]
    approve: bool,
}

/// Streams each model call so the user sees the team working; stops when the client leaves.
struct Tap<'a, 'b, W: Write> {
    inner: &'a mut dyn Agent,
    w: &'b mut W,
    calls: usize,
}

impl<W: Write> Agent for Tap<'_, '_, W> {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        self.calls += 1;
        if !sse(self.w, &json!({ "progress": self.calls })) {
            return Err("client disconnected".into());
        }
        self.inner.complete(system, user, max_tokens)
    }

    fn set_persona(&mut self, steer: &[(String, f32)]) -> Result<(), String> {
        self.inner.set_persona(steer)
    }

    fn steering_available(&self, concepts: &[&str]) -> bool {
        self.inner.steering_available(concepts)
    }
}

fn team<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, task_kind: Task, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: TeamReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    let task = req.task.trim();
    if task.is_empty() || task.chars().count() > MAX_TASK_CHARS || req.code.len() > MAX_CODE_BYTES {
        return json_err(w, "400 Bad Request", "Task must be 1-4000 characters and code at most 20 KB");
    }
    let plan = match provider_router::plan(ctx.kind, task_kind, false, None, false) {
        Ok(p) => p,
        Err(e) => return json_err(w, "403 Forbidden", e),
    };
    sse_start(w)?;
    if req.run_tests && app.python.is_none() {
        sse(w, &json!({ "note": "Python is not configured (SRI_PYTHON), so tests are skipped." }));
    }
    if let Err(e) = run_team(app, engine, ctx, task_kind, &plan, task, &req, w) {
        sse(w, &json!({ "error": e }));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_team<W: Write>(
    app: &AppState,
    engine: Option<&Engine>,
    ctx: &Ctx,
    task_kind: Task,
    plan: &Plan,
    task: &str,
    req: &TeamReq,
    w: &mut W,
) -> Result<(), String> {
    let mut guard = lock_engine(app, engine, w)?;
    let st = &mut *guard;
    let profile = st.shree.clone();
    let base = EngineAgent::new(&mut st.engine, 0.0);
    let mut agent = match profile {
        Some(p) => base.with_profile(p)?,
        None => base,
    };
    let steering_on = plan.mood_steering && agent.steering_available(&AGENT_CONCEPTS);
    sse(w, &json!({ "moods": plan.agent_moods, "emotion_steering": steering_on }));
    let board_path = ctx.space.join("leaderboard.json");
    let mut board = Leaderboard::load(&board_path)?;

    let mut tap = Tap { inner: &mut agent, w, calls: 0 };
    let (trace, result) = if task_kind == Task::AgentTeam {
        let opts = Graph1RunOptions {
            emotion_on: plan.agent_moods,
            steering_on,
            approve_irreversible: req.approve,
            simulate_lease_expiry_first_node: false,
        };
        let r = run_graph1(&mut tap, task, &BhavState::neutral(), &opts, &mut board)?;
        (r.trace_lines, json!({ "answer": r.final_answer }))
    } else {
        let full_task = if req.code.trim().is_empty() {
            task.to_string()
        } else {
            format!(
                "{task}\n\nThis is the user's current code. Fix it and keep the user's own style (names, formatting, comments):\n```python\n{}\n```",
                req.code.trim()
            )
        };
        let python_checks = app.python.clone().map(|python| PythonChecks { python, run_tests: req.run_tests });
        let checks: &dyn CodeChecks = match &python_checks {
            Some(c) => c,
            None => &NoChecks,
        };
        let opts = CodeTeamOptions { emotion_on: plan.agent_moods, steering_on, ..CodeTeamOptions::default() };
        let r = run_code_team(&mut tap, &full_task, &opts, &mut board, checks)?;
        let best = r.best.and_then(|i| r.outcomes.get(i)).map(|o| {
            json!({ "coder": o.name, "code": o.code, "open_bugs": o.open_bugs, "on_intent": o.intent_ok, "innovative": o.innovative })
        });
        (r.trace, json!({ "best": best }))
    };
    let w = tap.w;
    drop(guard);
    board.save(&board_path)?;
    // Without agent moods in this space, the internal mood bookkeeping is not shown either.
    for line in trace.iter().filter(|l| plan.agent_moods || !l.starts_with("[MOOD")) {
        sse(w, &json!({ "trace": line }));
    }
    let mut done = result;
    done["done"] = json!(true);
    done["leaderboard"] = json!(board.ranked());
    sse(w, &done);
    Ok(())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn app(tag: &str) -> AppState {
        let root = std::env::temp_dir().join(format!("maya_app_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut store = AccountStore::default();
        store.add("asha", AccountKind::Personal, "correct horse", 1_000).unwrap();
        store.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
        store.save(&AppState::accounts_path(&root)).unwrap();
        AppState::open(root).unwrap()
    }

    fn call(app: &AppState, method: &str, uri: &str, token: Option<&str>, body: &str) -> String {
        let auth = token.map(|t| format!("Bearer {t}"));
        let mut out = Vec::new();
        handle(app, None, method, uri, auth.as_deref(), body.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn sign_in(app: &AppState, name: &str, pw: &str) -> String {
        let r = call(app, "POST", "/api/login", None, &json!({ "name": name, "password": pw }).to_string());
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        let body = &r[r.find("\r\n\r\n").unwrap() + 4..];
        serde_json::from_str::<Value>(body).unwrap()["token"].as_str().unwrap().to_string()
    }

    #[test]
    fn test_login_and_kind_decide_features() {
        let app = app("kind");
        assert!(call(&app, "GET", "/api/me", None, "").starts_with("HTTP/1.1 401"));
        let bad = call(&app, "POST", "/api/login", None, r#"{"name":"asha","password":"nope"}"#);
        assert!(bad.starts_with("HTTP/1.1 401"));

        let asha = sign_in(&app, "asha", "correct horse");
        let me = call(&app, "GET", "/api/me", Some(&asha), "");
        assert!(me.contains(r#""kind":"personal""#) && !me.contains(r#""agents""#), "{me}");
        // The server, not the UI, refuses office features to a personal account.
        let r = call(&app, "POST", "/api/agents", Some(&asha), r#"{"task":"plan a launch"}"#);
        assert!(r.starts_with("HTTP/1.1 403"), "{r}");

        let ravi = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "GET", "/api/me", Some(&ravi), "").contains(r#""agents""#));
        // An office account passes the check and only then needs the model.
        let r = call(&app, "POST", "/api/agents", Some(&ravi), r#"{"task":"plan a launch"}"#);
        assert!(r.contains("text/event-stream") && r.contains("No model is loaded"), "{r}");

        call(&app, "POST", "/api/logout", Some(&ravi), "");
        assert!(call(&app, "GET", "/api/me", Some(&ravi), "").starts_with("HTTP/1.1 401"));
    }

    #[test]
    fn test_spaces_are_isolated() {
        let app = app("iso");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        // Something blocked in Asha's space...
        let accounts = app.accounts.lock().unwrap();
        let a = accounts.accounts.iter().find(|a| a.name == "asha").unwrap();
        let space = space_dir(&app.root, a.kind, &a.id);
        drop(accounts);
        gateway::log_egress(&space, &EgressEntry::new("cloud-x", "hello", None).unwrap()).unwrap();
        // ...is visible to Asha and never to Ravi (office), whatever the request says.
        assert!(call(&app, "GET", "/api/egress", Some(&asha), "").contains("cloud-x"));
        let r = call(&app, "GET", "/api/egress?user=asha&space=personal", Some(&ravi), "");
        assert!(!r.contains("cloud-x"), "{r}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_cloud_violation_flags_session_and_blocks_later_calls() {
        let mut app = app("flag");
        app.cloud = Some("cloud-x".into());
        let ravi = sign_in(&app, "ravi", "battery staple");
        let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"my password=hunter2","cloud":true}"#);
        assert!(r.starts_with("HTTP/1.1 403") && r.contains("flagged"), "{r}");
        assert!(call(&app, "GET", "/api/me", Some(&ravi), "").contains("payload contains a secret"));
        let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"summarise our roadmap","cloud":true}"#);
        assert!(r.starts_with("HTTP/1.1 403"), "a flagged session sends nothing: {r}");
        let log = call(&app, "GET", "/api/egress", Some(&ravi), "");
        assert!(!log.contains("hunter2") && log.contains(r#""allowed":false"#), "{log}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_static_pages_have_strict_csp() {
        let app = app("csp");
        let r = call(&app, "GET", "/", None, "");
        assert!(r.starts_with("HTTP/1.1 200") && r.contains("Content-Security-Policy: default-src 'self'"));
        assert!(!r.contains("Access-Control-Allow-Origin"));
        assert!(call(&app, "GET", "/app.js", None, "").contains("text/javascript"));
        assert!(is_app_route("/api/me") && is_app_route("/") && !is_app_route("/v1/chat/completions"));
    }
}

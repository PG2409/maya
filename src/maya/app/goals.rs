//! Goals: the swarm behind the session. Planning and reading happen here; `swarm::run` does the work
//! on its own thread, with the model reached through `AppThinker`.

use super::*;
use crate::maya::board::extract::{envelope, View};
use crate::maya::board::store::BoardStore;
use crate::maya::graph1::code_team::{CodeChecks, PythonChecks, TestOutcome};
use crate::maya::board::{Board, ContextNode, Role, TaskStatus};
use crate::maya::swarm::{self, Limits, Outcome, Places, ThinkError, Thinker};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicBool;

const LOCAL_MAX_TOKENS: u32 = 700;
/// The agents whose model can be chosen.
const AGENTS: [Role; 4] = [Role::Coder, Role::Doc, Role::Researcher, Role::Auditor];
/// After this many failures in a row a model is tried last for a while.
const FAILURES: u32 = 3;
const REST: Duration = Duration::from_secs(5 * 60);

/// How each key or server has been answering. Kept while Maya runs.
pub(super) type Health = Arc<Mutex<HashMap<String, (u32, Instant)>>>;

fn resting(health: &Health, id: &str) -> bool {
    health.lock().ok().and_then(|h| h.get(id).map(|(n, at)| *n >= FAILURES && at.elapsed() < REST)).unwrap_or(false)
}

fn note_health(health: &Health, id: &str, worked: bool) {
    if let Ok(mut h) = health.lock() {
        if worked {
            h.remove(id);
        } else {
            let entry = h.entry(id.to_string()).or_insert((0, Instant::now()));
            *entry = (entry.0.saturating_add(1), Instant::now());
        }
    }
}
const MAX_MATERIAL_CHARS: usize = 60_000;

#[derive(Default)]
pub(super) struct GoalRun {
    user_id: String,
    running: bool,
    stop: Arc<AtomicBool>,
    /// Why it stopped, when the board alone doesn't say.
    note: String,
}

pub(super) type GoalRuns = Arc<Mutex<HashMap<String, GoalRun>>>;

/// The names and company terms removed from anything sent out.
fn terms(app: &AppState, ctx: &Ctx) -> Vec<String> {
    if ctx.kind == AccountKind::Office {
        org_terms(app)
    } else {
        Vec::new()
    }
}

/// Which models on this computer passed the checker's exam.
pub(super) type Checkers = Arc<Mutex<HashMap<String, bool>>>;

struct AppThinker {
    engine: Option<Engine>,
    queue: Arc<EngineQueue>,
    space: PathBuf,
    keys_dir: PathBuf,
    settings: RunSettings,
    transport: Arc<dyn online::Transport + Send + Sync>,
    terms: Vec<String>,
    /// The account's reply style, for the model on this computer only.
    style: String,
    flagged: bool,
    sessions: Arc<Mutex<Sessions>>,
    token: String,
    health: Health,
    goal: String,
    python: Option<PathBuf>,
    checkers: Checkers,
}

impl AppThinker {
    /// The system and user messages for a model on this computer. The checker judges the work, not
    /// the style it was asked for, and no note ids are shown: a small model copies them.
    fn local_prompt(&self, view: &View, shape: &str) -> (String, String) {
        let checking = shape == swarm::shape_for(Role::Auditor);
        let style = if checking { "" } else { &self.style };
        let system = format!("You are one agent in a team. Use only the notes given. {shape} {style}");
        let label = |n: &ContextNode| if checking { swarm::check_label(n) } else { "Note" };
        let notes: String = view.nodes.iter().map(|n| format!("\n\n{}:\n{}", label(n), n.text)).collect();
        (system, format!("{}{notes}", view.objective))
    }
}

impl Thinker for AppThinker {
    /// Asked once per model. Models elsewhere aren't examined: that would spend the user's money.
    fn can_check(&mut self, to: &Thinking) -> bool {
        if !matches!(to, Thinking::ThisComputer { .. } | Thinking::LocalServer { .. }) {
            return true;
        }
        let key = format!("{to:?}");
        if let Some(known) = self.checkers.lock().ok().and_then(|c| c.get(&key).copied()) {
            return known;
        }
        // An exam that couldn't finish proves nothing, and is tried again next time.
        let Ok(passed) = swarm::exam(self, to) else { return false };
        if let Ok(mut c) = self.checkers.lock() {
            c.insert(key, passed);
        }
        passed
    }

    /// The same sandbox as Code's tests: no files, network or other programs, 5 s.
    fn test(&mut self, code: &str, call: &str, expected: &str) -> Option<TestOutcome> {
        PythonChecks { python: self.python.clone()?, run_tests: true }.run(code, call, expected)
    }

    fn think(&mut self, to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError> {
        if matches!(to, Thinking::ThisComputer { .. }) {
            let engine = self.engine.as_ref().ok_or_else(|| ThinkError::Refused("No model is loaded".into()))?;
            let mut st = acquire_engine(&self.queue, None, engine, |_| true).map_err(ThinkError::Refused)?;
            let (system, user) = self.local_prompt(view, shape);
            let model = st.engine_mut().map_err(ThinkError::Refused)?;
            return EngineAgent::new(model, 0.0).complete(&system, &user, LOCAL_MAX_TOKENS).map_err(ThinkError::Refused);
        }
        if let Thinking::LocalServer { id, .. } = to {
            let (system, user) = self.local_prompt(view, shape);
            let res = online::ask_local(&self.keys_dir, &self.settings, id, &system, &user, LOCAL_MAX_TOKENS, &*self.transport);
            note_health(&self.health, id, res.is_ok());
            return match res {
                Ok(reply) => Ok(reply.text),
                Err(SendError::Failed(why)) => Err(ThinkError::Unreachable(format!("The local server didn't answer: {why}"))),
                Err(SendError::NotAllowed(why)) => Err(ThinkError::Refused(why)),
                Err(SendError::Flagged(reason)) => Err(ThinkError::Refused(reason.to_string())),
            };
        }
        let (Thinking::MyServer { id, .. } | Thinking::Online { provider: id, .. }) = to else {
            return Err(ThinkError::Refused("This step has no model".into()));
        };
        let env = envelope(view, shape, &self.terms).map_err(ThinkError::Refused)?;
        let price = keys::find(&self.keys_dir, id).and_then(|k| k.price);
        let most = env.payload.len() / 4 + ONLINE_MAX_TOKENS as usize;
        let spent = spend::goal_total(&self.keys_dir, &self.goal);
        spend::allow(&self.keys_dir, now_unix(), spent, price, most).map_err(ThinkError::Refused)?;
        let res = online::send(&self.space, &self.keys_dir, &self.settings, to, &env, ONLINE_MAX_TOKENS, self.flagged, &*self.transport);
        match res {
            Ok(reply) => {
                note_health(&self.health, id, true);
                if let Some(price) = price {
                    // A provider that reports no usage is charged the most it could have been.
                    let tokens = if reply.tokens > 0 { reply.tokens as usize } else { most };
                    spend::record(&self.keys_dir, now_unix(), &self.goal, spend::cost(price, tokens)).map_err(ThinkError::Refused)?;
                }
                Ok(reply.text)
            }
            Err(SendError::NotAllowed(why)) => Err(ThinkError::Refused(why)),
            Err(SendError::Failed(why)) => {
                note_health(&self.health, id, false);
                Err(ThinkError::Unreachable(why))
            }
            Err(SendError::Flagged(reason)) => {
                self.flagged = true;
                if let Ok(mut sessions) = self.sessions.lock() {
                    if let Some(s) = sessions.get_mut(&self.token, Instant::now()) {
                        s.flagged.get_or_insert_with(|| reason.to_string());
                    }
                }
                Err(ThinkError::Refused(format!("Blocked, and this session is now flagged: {reason}")))
            }
        }
    }
}

fn thinking_of(k: &KeyInfo) -> Thinking {
    let (id, model) = (k.id.clone(), k.model.clone());
    match k.kind {
        ProviderKind::LocalServer => Thinking::LocalServer { id, model },
        ProviderKind::MyServer => Thinking::MyServer { id, model },
        ProviderKind::ApiKey => Thinking::Online { provider: id, model },
    }
}

/// Every model this account could use, by the id the page chooses it with.
fn choices(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Vec<(String, String, Thinking)> {
    let mut out = Vec::new();
    if engine.is_some() {
        let dir = app.current_model.lock().ok().and_then(|m| m.clone());
        let model = dir.and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "this computer".into());
        out.push(("here".to_string(), "this computer".to_string(), Thinking::ThisComputer { model }));
    }
    let no_internet = run_mode::load(&app.root, ctx.kind, &ctx.space).no_internet;
    for k in keys::list(&keys_dir(app, ctx)) {
        let to = thinking_of(&k);
        let name = match k.kind {
            ProviderKind::LocalServer => format!("local server: {}", k.label),
            ProviderKind::MyServer => format!("my server: {}", k.label),
            ProviderKind::ApiKey => format!("online: {}", k.label),
        };
        if !no_internet || k.kind == ProviderKind::LocalServer {
            out.push((k.id, name, to));
        }
    }
    out
}

fn placement_path(app: &AppState, ctx: &Ctx) -> PathBuf {
    keys_dir(app, ctx).join("placement.json")
}

/// The saved model for each agent; agents not listed are automatic.
fn agent_picks(app: &AppState, ctx: &Ctx) -> BTreeMap<String, String> {
    std::fs::read_to_string(placement_path(app, ctx))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn agent_name(role: Role) -> String {
    format!("{role:?}").to_lowercase()
}

/// `chosen` (step → choice id) wins over the saved model for that step's agent.
fn places(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, b: &Board, chosen: &BTreeMap<String, String>) -> Places {
    let mode = run_mode::load(&app.root, ctx.kind, &ctx.space).mode;
    let all = choices(app, ctx, engine);
    let mut automatic: Vec<&(String, String, Thinking)> = all.iter().collect();
    // One that keeps failing is tried last.
    automatic.sort_by_key(|(id, _, _)| resting(&app.health, id));
    let (away, here): (Vec<Thinking>, Vec<Thinking>) =
        automatic.into_iter().map(|c| c.2.clone()).partition(|t| matches!(t, Thinking::MyServer { .. } | Thinking::Online { .. }));
    let saved = agent_picks(app, ctx);
    let picks = b
        .tasks
        .values()
        .filter_map(|t| {
            let id = chosen.get(&t.id).filter(|c| !c.is_empty()).or_else(|| saved.get(&agent_name(t.role?)))?;
            Some((t.id.clone(), all.iter().find(|c| &c.0 == id)?.2.clone()))
        })
        .collect();
    Places { mode, here, away, picks }
}

pub(super) fn placement_view(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Value {
    let places: Vec<Value> = choices(app, ctx, engine).into_iter().map(|(id, name, _)| json!({ "id": id, "name": name })).collect();
    json!({
        "agents": agent_picks(app, ctx),
        "roles": AGENTS.map(agent_name),
        "places": places,
        "can_change": may_change_online(app, ctx).is_ok(),
    })
}

pub(super) fn set_placement(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    let mut picks: BTreeMap<String, String> = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    picks.retain(|_, v| !v.is_empty());
    let all = choices(app, ctx, engine);
    if picks.iter().any(|(agent, id)| !AGENTS.iter().any(|r| &agent_name(*r) == agent) || !all.iter().any(|c| &c.0 == id)) {
        return Err(refuse("400 Bad Request", "No such agent or model"));
    }
    let text = serde_json::to_string(&picks).map_err(|e| internal(e.to_string()))?;
    std::fs::create_dir_all(keys_dir(app, ctx))
        .and_then(|()| std::fs::write(placement_path(app, ctx), text))
        .map_err(|e| internal(format!("Couldn't save: {e}")))?;
    Ok(json!({ "ok": true }))
}

fn not_found() -> Refusal {
    refuse("404 Not Found", "No such goal")
}

fn internal(e: String) -> Refusal {
    refuse("500 Internal Server Error", &e)
}

#[derive(Deserialize)]
struct NewGoal {
    text: String,
    #[serde(default)]
    material: String,
    #[serde(default)]
    tests: String,
}

/// Plans a goal. The user sees the steps and where each would run before anything starts.
pub(super) fn create(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewGoal = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let text = req.text.trim();
    if text.is_empty() || text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "Say what you want in 1-4000 characters"));
    }
    if req.material.chars().count() > MAX_MATERIAL_CHARS {
        return Err(refuse("400 Bad Request", "The attached text is too long"));
    }
    if ctx.kind == AccountKind::Office {
        let verdict = company_verdict(app, "goal", &format!("{text}\n{}\n{}", req.material, req.tests))?;
        match verdict.action {
            vak::Action::Deny => return Err(refuse("403 Forbidden", &format!("Blocked by company rule: {}", verdict.title.unwrap_or_default()))),
            vak::Action::RequireApproval if !is_admin(app, ctx) => return Err(refuse("409 Conflict", "A company rule says an administrator has to do this one")),
            _ => {}
        }
    }
    if req.tests.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "The tests are too long"));
    }
    let tests = swarm::parse_tests(&req.tests).map_err(|e| refuse("400 Bad Request", &e))?;
    if !tests.is_empty() && app.python.is_none() {
        return Err(refuse("503 Service Unavailable", "Running tests needs Python (start Maya with SRI_PYTHON)"));
    }
    let mut taste = Taste::load(&ctx.space);
    taste.observe(text, now_unix() / 86_400);
    if let Err(e) = taste.save(&ctx.space) {
        crate::maya::log::error(&format!("taste not saved: {e}"));
    }
    let mut store = swarm::create(&ctx.space, text, &req.material, ctx.kind.as_str(), &ctx.user_id).map_err(|e| refuse("400 Bad Request", &e))?;
    swarm::add_tests(&mut store, &req.tests).map_err(internal)?;
    Ok(view(app, ctx, engine, store.id(), store.board()))
}

#[derive(Default, Deserialize)]
struct StartGoal {
    /// Step id → the model chosen for it in the plan.
    #[serde(default)]
    placements: BTreeMap<String, String>,
}

pub(super) fn start(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: StartGoal = if body.is_empty() { StartGoal::default() } else { parse(body).map_err(|e| refuse("400 Bad Request", &e))? };
    let all = choices(app, ctx, engine);
    if req.placements.values().any(|p| !p.is_empty() && !all.iter().any(|c| &c.0 == p)) {
        return Err(refuse("400 Bad Request", "No such model to run a step on"));
    }
    let mut runs = locked(&app.goals)?;
    if runs.values().any(|r| r.running && r.user_id == ctx.user_id) {
        return Err(refuse("409 Conflict", "One of your goals is already running"));
    }
    // Opened while holding the lock: nobody else is writing this file.
    let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
    let places = places(app, ctx, engine, store.board(), &req.placements);
    let stop = Arc::new(AtomicBool::new(false));
    runs.insert(id.to_string(), GoalRun { user_id: ctx.user_id.clone(), running: true, stop: stop.clone(), note: String::new() });
    drop(runs);
    let mut thinker = AppThinker {
        engine: engine.map(Arc::clone),
        queue: app.engine_queue.clone(),
        space: ctx.space.clone(),
        keys_dir: keys_dir(app, ctx),
        settings: run_mode::load(&app.root, ctx.kind, &ctx.space),
        transport: app.transport.clone(),
        terms: terms(app, ctx),
        style: Taste::load(&ctx.space).profile().system_preamble,
        flagged: ctx.flagged.is_some(),
        sessions: app.sessions.clone(),
        token: ctx.token.clone(),
        health: app.health.clone(),
        goal: id.to_string(),
        python: app.python.clone(),
        checkers: app.checkers.clone(),
    };
    let (goals, id) = (app.goals.clone(), id.to_string());
    std::thread::spawn(move || {
        let limits = Limits::default();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| swarm::run(&mut store, &places, &mut thinker, &stop, &limits)))
            .unwrap_or_else(|_| Err("The goal stopped unexpectedly".into()));
        let note = match outcome {
            Ok(Outcome::Done) => String::new(),
            Ok(Outcome::Stopped) => "Stopped. Start it again to carry on.".into(),
            Ok(Outcome::NeedsYou(why)) => why,
            Err(e) => {
                crate::maya::log::error(&format!("goal failed: {e}"));
                "Something went wrong while running this goal. See the log.".into()
            }
        };
        if let Ok(mut runs) = goals.lock() {
            if let Some(r) = runs.get_mut(&id) {
                r.running = false;
                r.note = note;
            }
        }
    });
    Ok(json!({ "ok": true }))
}

pub(super) fn cancel(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    let runs = locked(&app.goals)?;
    let run = runs.get(id).filter(|r| r.user_id == ctx.user_id).ok_or_else(not_found)?;
    run.stop.store(true, Ordering::Relaxed);
    Ok(json!({ "ok": true }))
}

fn running_and_note(app: &AppState, id: &str) -> (bool, String) {
    let runs = app.goals.lock().ok();
    runs.and_then(|r| r.get(id).map(|r| (r.running, r.note.clone()))).unwrap_or_default()
}

fn state(running: bool, b: &Board) -> &'static str {
    if running {
        "running"
    } else if swarm::answer(b).is_some() {
        if swarm::unchecked(b) { "not checked" } else { "done" }
    } else if b.tasks.values().any(|t| t.status == TaskStatus::Failed) {
        "needs you"
    } else if b.tasks.values().all(|t| t.status == TaskStatus::Pending) {
        "planned"
    } else {
        "stopped"
    }
}

fn place_name(app: &AppState, ctx: &Ctx, t: &Thinking) -> (String, bool) {
    let label = |id: &str| keys::find(&keys_dir(app, ctx), id).map_or_else(|| "a removed key".into(), |k| k.label);
    match t {
        // Only a check that runs the user's tests uses no model.
        Thinking::None => ("your tests, on this computer".into(), false),
        Thinking::ThisComputer { .. } => ("this computer".into(), false),
        Thinking::LocalServer { id, .. } => (format!("local server: {}", label(id)), false),
        Thinking::MyServer { id, .. } => (format!("my server: {}", label(id)), true),
        Thinking::Online { provider, .. } => (format!("online: {}", label(provider)), true),
    }
}

fn view(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, b: &Board) -> Value {
    let (running, note) = running_and_note(app, id);
    let places = places(app, ctx, engine, b, &BTreeMap::new());
    let attached: usize = b.contexts.values().filter(|n| n.source == "what you attached").map(|n| n.tokens).sum();
    // The most the steps still to run could cost, without retries.
    let mut estimate = 0.0f32;
    let tests = swarm::tests_of(b).len();
    // Steps in the order they run.
    let order: Vec<String> = b
        .task_graph(usize::MAX)
        .map(|g| g.topo_order.iter().map(|&i| g.nodes[i].id.clone()).collect())
        .unwrap_or_default();
    let steps: Vec<Value> = order
        .iter()
        .filter_map(|step| b.tasks.get(step))
        .map(|t| {
            let role = t.role.unwrap_or(Role::Coder);
            // Where it did run, or where it would.
            let planned = || if role == Role::Auditor && tests > 0 { Ok(Thinking::None) } else { places.choose(&t.id, role, 0, &[]) };
            let (place, left, problem) = match t.actual.clone().map_or_else(planned, Ok) {
                Ok(p) => {
                    let (name, away) = place_name(app, ctx, &p);
                    if let (true, TaskStatus::Pending, Thinking::MyServer { id, .. } | Thinking::Online { provider: id, .. }) = (away, t.status, &p) {
                        let price = keys::find(&keys_dir(app, ctx), id).and_then(|k| k.price).unwrap_or(0.0);
                        estimate += spend::cost(price, attached.min(6_000) + ONLINE_MAX_TOKENS as usize);
                    }
                    (name, away && t.actual.is_some(), String::new())
                }
                Err(why) => (String::new(), false, why),
            };
            json!({
                "id": t.id,
                "agent": format!("{role:?}"),
                "status": format!("{:?}", t.status).to_lowercase(),
                "place": place,
                "problem": problem,
                "read": t.read.len(),
                "left_computer": left,
            })
        })
        .collect();
    json!({
        "id": id,
        "text": b.goal.as_ref().map(|g| g.text.as_str()),
        "state": state(running, b),
        "note": note,
        "notes": b.contexts.values().filter(|n| n.source == "what you attached").count(),
        "steps": steps,
        "answer": swarm::answer(b),
        "places": choices(app, ctx, engine).into_iter().map(|(id, name, _)| json!({ "id": id, "name": name })).collect::<Vec<_>>(),
        "estimate_cents": estimate,
        "tests_passed": if swarm::answer(b).is_some() { tests } else { 0 },
        // A model agreeing with itself is weak proof, and the page says so.
        "same_model_check": swarm::answer(b).is_some()
            && b.tasks.get("write").and_then(|t| t.actual.as_ref()) == b.tasks.get("check").and_then(|t| t.actual.as_ref()),
    })
}

pub(super) fn show(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str) -> Result<Value, Refusal> {
    let board = BoardStore::read(&ctx.space, id).map_err(|_| not_found())?;
    Ok(view(app, ctx, engine, id, &board))
}

pub(super) fn list(app: &AppState, ctx: &Ctx) -> Value {
    let mut goals: Vec<(u64, Value)> = std::fs::read_dir(ctx.space.join("goals"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let id = e.path().file_stem()?.to_str()?.to_string();
            let b = BoardStore::read(&ctx.space, &id).ok()?;
            let g = b.goal.as_ref()?;
            let text: String = g.text.chars().take(100).collect();
            Some((g.unix_time, json!({ "id": id, "text": text, "state": state(running_and_note(app, &id).0, &b) })))
        })
        .collect();
    goals.sort_by_key(|(t, _)| std::cmp::Reverse(*t));
    json!({ "goals": goals.into_iter().take(30).map(|(_, v)| v).collect::<Vec<_>>() })
}

/// "What was sent": rebuilt from the notes the step read, and shown only if it matches the egress log.
pub(super) fn sent(app: &AppState, ctx: &Ctx, id: &str, step: &str) -> Result<Value, Refusal> {
    let b = BoardStore::read(&ctx.space, id).map_err(|_| not_found())?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    let (Some(Thinking::MyServer { model, .. }) | Some(Thinking::Online { model, .. })) = &task.actual else {
        return Err(refuse("404 Not Found", "This step stayed on this computer"));
    };
    let nodes: Vec<ContextNode> = task.read.iter().filter_map(|n| b.contexts.get(n).cloned()).collect();
    let rebuilt = View { task: step.into(), objective: task.goal.clone(), nodes, constraints: Vec::new(), left_out: 0 };
    let env = envelope(&rebuilt, swarm::shape_for(task.role.unwrap_or(Role::Coder)), &terms(app, ctx)).map_err(internal)?;
    let body = online::request_body(model, ONLINE_MAX_TOKENS, &env.payload);
    let hash = crate::convert::sha256_digest(body.as_bytes());
    if !gateway::read_egress(&ctx.space, 500).iter().any(|e| e.allowed && e.sha256 == hash) {
        return Err(refuse("409 Conflict", "What was sent can't be rebuilt exactly, for example because the company's private terms changed since"));
    }
    Ok(json!({ "text": env.payload }))
}

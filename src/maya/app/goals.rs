//! Goals: the swarm behind the session. Planning and reading happen here; `swarm::run` does the work
//! on its own thread, with the model reached through `AppThinker`.

use super::*;
use crate::maya::board::extract::{envelope, View};
use crate::maya::board::store::BoardStore;
use crate::maya::graph1::code_team::{CodeChecks, PythonChecks, TestOutcome};
use crate::maya::board::{Board, ContextKind, ContextNode, Role, TaskStatus};
use crate::maya::graph1::graph::TaskNode;
use crate::maya::jobs::PlaylistItem;
use crate::maya::project::{self, JsChecks};
use crate::maya::recipes::{self, Recipe, Team};
use crate::maya::swarm::{self, Block, Change, Limits, Outcome, Places, ThinkError, Thinker};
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
/// How much of a project one goal indexes: the files that match its words best.
const MAX_FILES: usize = 8;
const MAX_BLOCKS: usize = 300;

#[derive(Default)]
pub(super) struct GoalRun {
    user_id: String,
    running: bool,
    stop: Arc<AtomicBool>,
    /// Why it stopped, when the board alone doesn't say.
    note: String,
    started: Option<Instant>,
    /// The user cancelled it: the goal is removed once it stops.
    discard: bool,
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
    node: Option<PathBuf>,
    /// The folder of a goal that works on a project.
    base: Option<PathBuf>,
}

impl AppThinker {
    fn new(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, goal: &str, base: Option<PathBuf>) -> Self {
        Self {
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
            goal: goal.to_string(),
            python: app.python(),
            checkers: app.checkers.clone(),
            node: app.node.clone(),
            base,
        }
    }

    fn flag(&mut self, reason: &str) {
        self.flagged = true;
        if let Ok(mut sessions) = self.sessions.lock() {
            if let Some(s) = sessions.get_mut(&self.token, Instant::now()) {
                s.flagged.get_or_insert_with(|| reason.to_string());
            }
        }
    }

    /// Real videos for a plan's topics, and the searches that were sent.
    fn find_videos(&mut self, key: &str, items: &[PlaylistItem]) -> Result<(Vec<Vec<recipes::Video>>, Vec<String>), String> {
        // Someone's name or address in a topic is not part of the search.
        let words: Vec<String> = items.iter().map(|i| scrub::scrub(&i.query, &self.terms).text).collect();
        let search = |w: &String| format!("search?part=snippet&type=video&maxResults=8&safeSearch=moderate&q={}", jobs::url_encode(w));
        let searches: Vec<String> = words.iter().map(search).collect();
        let answers = self.videos(key, &searches, &words.join("\n"))?;
        let ids: Vec<Vec<String>> = answers.iter().map(recipes::ids_in).collect();
        let details: Vec<String> = ids.iter().filter(|l| !l.is_empty()).map(|l| format!("videos?part=snippet,contentDetails&id={}", l.join(","))).collect();
        let mut answers = self.videos(key, &details, "")?.into_iter();
        let found = ids.iter().map(|l| if l.is_empty() { Vec::new() } else { answers.next().map(|a| recipes::videos_in(&a, l)).unwrap_or_default() }).collect();
        Ok((found, words))
    }

    fn videos(&mut self, key: &str, paths: &[String], words: &str) -> Result<Vec<Value>, String> {
        online::videos(&self.space, &self.keys_dir, &self.settings, key, paths, words, self.flagged, &*self.transport).map_err(|e| match e {
            SendError::NotAllowed(why) | SendError::Failed(why) => why,
            SendError::Flagged(reason) => {
                let reason = reason.to_string();
                self.flag(&reason);
                format!("Blocked, and this session is now flagged: {reason}")
            }
        })
    }

    /// The system and user messages for a model on this computer.
    fn local_prompt(&self, view: &View, shape: &str) -> (String, String) {
        // The reply style is for answers people read, not for code or verdicts.
        let style = if shape == swarm::PLAIN_SHAPE { &self.style } else { "" };
        let system = format!("You are one agent in a team. Use only the notes given. {shape} {style}");
        let notes: String = view.nodes.iter().map(|n| format!("\n\n{}:\n{}", swarm::label(view, shape, n), n.text)).collect();
        (system, format!("{}{notes}", view.objective))
    }
}

impl Thinker for AppThinker {
    /// Finds the videos of a learning plan. Without a key, or when offline, each topic keeps its
    /// search link and the plan says why.
    fn tool(&mut self, b: &Board, step: &str) -> Option<Result<String, String>> {
        let (items, minutes) = (step == VIDEOS).then(|| recipes::topics(b)).flatten()?;
        let (mut found, mut asked, mut note) = (Vec::new(), Vec::new(), String::new());
        match videos_key(&self.keys_dir, &self.settings) {
            Err(why) => note = why.into(),
            Ok(key) => match self.find_videos(&key.id, &items) {
                Ok(done) => (found, asked) = done,
                Err(why) => note = format!("Couldn't pick videos: {why}."),
            },
        }
        let plan = recipes::fit_videos(&items, &found, minutes);
        Some(Ok(json!({ "items": plan, "note": note, "asked": asked }).to_string()))
    }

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
    fn test(&mut self, path: &str, code: &str, call: &str, expected: &str) -> Option<TestOutcome> {
        if project::is_js(path) {
            return Some(JsChecks { node: self.node.as_deref()? }.run(code, call, expected));
        }
        if !path.is_empty() && !project::is_python(path) {
            return None;
        }
        PythonChecks { python: self.python.clone()?, run_tests: true }.run(code, call, expected)
    }

    fn patched(&mut self, c: &Change) -> Result<String, String> {
        let base = self.base.as_ref().ok_or("The project folder can't be opened")?;
        let file = drive::read_text(base, &c.path)?.ok_or("Not a text file")?;
        project::splice(&file, &c.old, &c.new)
    }

    fn syntax(&mut self, path: &str, code: &str) -> Option<String> {
        if project::is_js(path) {
            return JsChecks { node: self.node.as_deref()? }.syntax(code);
        }
        let python = self.python.clone().filter(|_| project::is_python(path))?;
        PythonChecks { python, run_tests: false }.syntax(code)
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
                self.flag(&reason.to_string());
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
        ProviderKind::ApiKey | ProviderKind::Videos => Thinking::Online { provider: id, model },
    }
}

/// The step of a learning plan that needs no model.
const VIDEOS: &str = "videos";

/// The key for video searches, or why Maya can't search now.
fn videos_key(dir: &std::path::Path, settings: &RunSettings) -> Result<KeyInfo, &'static str> {
    let key = keys::list(dir).into_iter().find(|k| k.kind == ProviderKind::Videos);
    let key = key.ok_or("Each link opens a YouTube search. To get chosen videos with real lengths, add a YouTube key in Settings and use Online or Hybrid mode.")?;
    run_mode::allows(settings, &thinking_of(&key)).map_err(|_| "Each link opens a YouTube search, because Maya is set to work offline.")?;
    Ok(key)
}

/// Every model this account could use, by the id the page chooses it with.
fn choices(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Vec<(String, String, Thinking)> {
    let mut out = Vec::new();
    // A model that is busy or loading is there; only a free one can be missing.
    if engine.is_some_and(|e| e.try_lock().map_or(true, |st| st.engine().is_ok())) {
        let dir = app.current_model.lock().ok().and_then(|m| m.clone());
        let model = dir.and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "this computer".into());
        out.push(("here".to_string(), "this computer".to_string(), Thinking::ThisComputer { model }));
    }
    let no_internet = run_mode::load(&app.root, ctx.kind, &ctx.space).no_internet;
    for k in keys::list(&keys_dir(app, ctx)).into_iter().filter(|k| k.kind != ProviderKind::Videos) {
        let to = thinking_of(&k);
        let name = match k.kind {
            ProviderKind::LocalServer => format!("local server: {}", k.label),
            ProviderKind::MyServer => format!("my server: {}", k.label),
            ProviderKind::ApiKey | ProviderKind::Videos => format!("online: {}", k.label),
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

/// Where this goal is kept: the user's own space, or the office's when they share it.
fn find(app: &AppState, ctx: &Ctx, id: &str) -> Result<(PathBuf, Board), Refusal> {
    if let Ok(b) = BoardStore::read(&ctx.space, id) {
        return Ok((ctx.space.clone(), b));
    }
    if ctx.kind == AccountKind::Office {
        let org = app.org_dir();
        if let Some(b) = BoardStore::read(&org, id).ok().filter(|b| takes_part(b, &ctx.user_id)) {
            return Ok((org, b));
        }
    }
    Err(not_found())
}

fn is_mine(b: &Board, user_id: &str) -> bool {
    b.goal.as_ref().is_some_and(|g| g.user_id == user_id)
}

fn takes_part(b: &Board, user_id: &str) -> bool {
    is_mine(b, user_id) || recipes::teams(b).iter().any(|t| t.user_id == user_id)
}

/// Nobody's agents start before everyone has handed over their part.
fn waits_for(b: &Board) -> Vec<String> {
    recipes::teams(b).into_iter().filter(|t| !recipes::is_ready(b, &t.user_id)).map(|t| t.name).collect()
}

/// "name: their part", one line each.
fn people(app: &AppState, lines: &str) -> Result<Vec<Team>, Refusal> {
    let accounts = locked(&app.accounts)?;
    let bad = |e: String| refuse("400 Bad Request", &e);
    lines
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (name, task) = l.split_once(':').ok_or_else(|| bad("Write one line for each person, like: ravi: the sales numbers".into()))?;
            let account = accounts.find(name.trim()).filter(|a| a.kind == AccountKind::Office);
            let account = account.ok_or_else(|| bad(format!("Nobody in the office is called {}", name.trim())))?;
            Ok(Team { user_id: account.id.clone(), name: account.name.clone(), task: task.trim().into() })
        })
        .collect()
}

/// The company's rules for a new goal or anything added to it.
fn company_ok(app: &AppState, ctx: &Ctx, text: &str) -> Result<(), Refusal> {
    if ctx.kind != AccountKind::Office {
        return Ok(());
    }
    let verdict = company_verdict(app, "goal", text)?;
    match verdict.action {
        vak::Action::Deny => Err(refuse("403 Forbidden", &format!("Blocked by company rule: {}", verdict.title.unwrap_or_default()))),
        vak::Action::RequireApproval if !is_admin(app, ctx) => Err(refuse("409 Conflict", "A company rule says an administrator has to do this one")),
        _ => Ok(()),
    }
}

#[derive(Default, Deserialize)]
struct NewGoal {
    /// "" for an ordinary goal, or learn, picture, meeting or team.
    #[serde(default)]
    kind: String,
    /// The picture's kind: chart, table, timeline or flow.
    #[serde(default)]
    mode: String,
    /// Who shares the goal: one "name: their part" on each line.
    #[serde(default)]
    people: String,
    text: String,
    #[serde(default)]
    material: String,
    #[serde(default)]
    tests: String,
    /// A project folder to work on: "drive:my", "drive:team" or a folder on this computer.
    #[serde(default)]
    root: String,
}

/// The parts of the project that match the request, best file first. No model is used.
fn gather(app: &AppState, ctx: &Ctx, text: &str, root: &str) -> Result<Vec<Block>, Refusal> {
    let base = project_base(app, ctx, root)?;
    let on_drive = root.starts_with("drive:");
    let mut out = Vec::new();
    for (path, ..) in drive::locate(&base, text, MAX_FILES) {
        // The Drive's own marks decide what may leave this computer.
        let confidential = on_drive && drive::confidential(&base, &path);
        if confidential && root == "drive:team" && !is_admin(app, ctx) {
            continue;
        }
        let Ok(Some(file)) = drive::read_text(&base, &path) else { continue };
        out.extend(project::blocks(&file).into_iter().map(|text| Block { path: path.clone(), text, confidential }));
    }
    out.retain(|b| !b.text.trim().is_empty());
    out.truncate(MAX_BLOCKS);
    if out.is_empty() {
        return Err(refuse("404 Not Found", "Nothing in this folder matches the request. Name a file, a function or a word shown on the page."));
    }
    Ok(out)
}

/// Tests a model on this computer suggests. Nothing uses them until the user puts them in a goal.
pub(super) fn suggest_tests(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewGoal = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let text = req.text.trim();
    if text.is_empty() || text.chars().count() > MAX_TASK_CHARS || req.material.chars().count() > MAX_MATERIAL_CHARS {
        return Err(refuse("400 Bad Request", "Say what you want first, in 1-4000 characters"));
    }
    let blocks = if req.root.is_empty() {
        project::blocks(&req.material).into_iter().map(|text| Block { path: String::new(), text, confidential: false }).collect()
    } else {
        gather(app, ctx, text, &req.root)?
    };
    let here = choices(app, ctx, engine).into_iter().map(|c| c.2).find(|t| matches!(t, Thinking::ThisComputer { .. } | Thinking::LocalServer { .. }));
    let here = here.ok_or_else(|| refuse("503 Service Unavailable", "Suggesting tests needs a model on this computer. You can still write them yourself."))?;
    let view = swarm::test_view(text, &blocks);
    let reply = AppThinker::new(app, ctx, engine, "", None).think(&here, &view, swarm::SUGGEST_SHAPE).map_err(|e| match e {
        ThinkError::Unreachable(why) | ThinkError::Refused(why) => refuse("503 Service Unavailable", &why),
    })?;
    Ok(json!({ "tests": swarm::tests_in(&reply, &view) }))
}

/// Puts the goal's change into the file, or takes it back. Only the user does this, and only while
/// the file still holds the code the goal read.
pub(super) fn apply(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, on: bool) -> Result<Value, Refusal> {
    let runs = locked(&app.goals)?;
    if runs.get(id).is_some_and(|r| r.running) {
        return Err(refuse("409 Conflict", "This goal is still running"));
    }
    // Held to the end: a start or a second click waits.
    let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
    let (Some(c), Some(_), Some(root)) = (swarm::change(store.board()), swarm::answer(store.board()), swarm::project_root(store.board())) else {
        return Err(refuse("409 Conflict", "This goal has no finished change"));
    };
    if swarm::is_applied(store.board()) == on {
        return Err(refuse("409 Conflict", if on { "Already applied" } else { "Not applied" }));
    }
    let base = project_base(app, ctx, root)?;
    if root == "drive:team" && drive::confidential(&base, &c.path) && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", CONFIDENTIAL_EDIT));
    }
    let conflict = |e: String| refuse("409 Conflict", &e);
    let file = drive::read_text(&base, &c.path).and_then(|t| t.ok_or_else(|| "Not a text file".into())).map_err(conflict)?;
    let (from, to) = if on { (&c.old, &c.new) } else { (&c.new, &c.old) };
    let text = project::splice(&file, from, to).map_err(conflict)?;
    drive::write_text(&base, &c.path, &text, &file).map_err(conflict)?;
    swarm::mark_applied(&mut store, on).map_err(internal)?;
    drop(runs);
    Ok(view(app, ctx, engine, id, store.board()))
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
    let blocks = if req.root.is_empty() { Vec::new() } else { gather(app, ctx, text, &req.root)? };
    let code: String = blocks.iter().map(|b| b.text.as_str()).collect();
    company_ok(app, ctx, &format!("{text}\n{}\n{}\n{}\n{code}", req.material, req.tests, req.people))?;
    if !req.kind.is_empty() {
        let store = create_special(app, ctx, text, &req)?;
        return Ok(view(app, ctx, engine, store.id(), store.board()));
    }
    if req.tests.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "The tests are too long"));
    }
    let tests = swarm::parse_tests(&req.tests).map_err(|e| refuse("400 Bad Request", &e))?;
    if !tests.is_empty() && app.python().is_none() && (blocks.is_empty() || app.node.is_none()) {
        return Err(refuse("503 Service Unavailable", "Running tests needs Python (choose it in Settings, under This computer), or Node.js for a project's .js files"));
    }
    let mut taste = Taste::load(&ctx.space);
    taste.observe(text, now_unix() / 86_400);
    if let Err(e) = taste.save(&ctx.space) {
        crate::maya::log::error(&format!("taste not saved: {e}"));
    }
    let mut store = if blocks.is_empty() {
        swarm::create(&ctx.space, text, &req.material, ctx.kind.as_str(), &ctx.user_id)
    } else {
        let style = style::load(&ctx.space).coding.map(|c| c.summary()).unwrap_or_default();
        swarm::create_in_project(&ctx.space, text, &style, &req.root, &blocks, ctx.kind.as_str(), &ctx.user_id)
    }
    .map_err(|e| refuse("400 Bad Request", &e))?;
    swarm::add_tests(&mut store, &req.tests).map_err(internal)?;
    Ok(view(app, ctx, engine, store.id(), store.board()))
}

/// Goals that follow a recipe of their own.
fn create_special(app: &AppState, ctx: &Ctx, text: &str, req: &NewGoal) -> Result<BoardStore, Refusal> {
    let (space, kind, user) = (&ctx.space, ctx.kind.as_str(), &ctx.user_id);
    match (req.kind.as_str(), ctx.kind) {
        ("learn", AccountKind::Personal) => {
            let learning = style::load(space).learning;
            let minutes = jobs::time_budget(text).unwrap_or(learning.max_session_minutes);
            recipes::learn(space, text, minutes, &learning.describe(), kind, user)
        }
        ("picture", AccountKind::Office) => recipes::picture(space, text, &req.mode, &req.material, kind, user),
        ("meeting", AccountKind::Office) => recipes::meeting(space, text, &req.material, kind, user),
        ("team", AccountKind::Office) => recipes::shared(&app.org_dir(), text, people(app, &req.people)?, user),
        ("learn", _) => return Err(refuse("403 Forbidden", "Learning plans are part of the personal space")),
        ("picture" | "meeting" | "team", _) => return Err(refuse("403 Forbidden", "This is part of the office space")),
        _ => return Err(refuse("400 Bad Request", "Unknown kind of goal")),
    }
    .map_err(|e| refuse("400 Bad Request", &e))
}

/// A learning plan asked for in chat or by voice: planned and started at once.
pub(super) fn learn_now(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, text: &str) -> Result<Value, Refusal> {
    if choices(app, ctx, engine).is_empty() {
        return Err(refuse("503 Service Unavailable", "No model is loaded"));
    }
    let store = create_special(app, ctx, text, &NewGoal { kind: "learn".into(), ..NewGoal::default() })?;
    start(app, ctx, engine, store.id(), &[])?;
    Ok(json!({ "id": store.id(), "title": text }))
}

#[derive(Deserialize)]
struct Ready {
    #[serde(default)]
    notes: String,
}

/// One person's part of a shared goal: their notes go to their own agents only.
pub(super) fn ready(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: Ready = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    company_ok(app, ctx, &req.notes)?;
    // Held while writing, so two people can't write the file at once.
    let runs = locked(&app.goals)?;
    let (space, _) = find(app, ctx, id)?;
    let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
    recipes::give(&mut store, &ctx.user_id, &req.notes).map_err(|e| refuse("409 Conflict", &e))?;
    drop(runs);
    Ok(view(app, ctx, engine, id, store.board()))
}

#[derive(Deserialize)]
struct PostTo {
    channel: String,
}

/// Posts finished meeting notes to a channel, once. Only the user does this.
pub(super) fn post(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: PostTo = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let runs = locked(&app.goals)?;
    let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
    let b = store.board();
    let (Some(Recipe::Meeting), Some(notes), Some(goal)) = (recipes::of(b), swarm::answer(b), b.goal.as_ref()) else {
        return Err(refuse("409 Conflict", "There are no finished meeting notes to post"));
    };
    if let Some(channel) = recipes::posted(b) {
        return Err(refuse("409 Conflict", &format!("Already posted to #{channel}")));
    }
    let text = format_meeting_summary(&goal.text, &notes, &req.channel);
    company_ok(app, ctx, &text)?;
    {
        let _g = app.hub_lock.lock().map_err(|_| internal("hub lock poisoned".into()))?;
        hub::post(&app.org_dir(), &req.channel, "maya", &text).map_err(|e| refuse("400 Bad Request", &e))?;
    }
    recipes::mark_posted(&mut store, &req.channel).map_err(internal)?;
    drop(runs);
    Ok(view(app, ctx, engine, id, store.board()))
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
    let (space, b) = find(app, ctx, id)?;
    if !is_mine(&b, &ctx.user_id) {
        return Err(refuse("403 Forbidden", "The person who made this goal starts it"));
    }
    let waiting = waits_for(&b);
    if !waiting.is_empty() {
        return Err(refuse("409 Conflict", &format!("Still waiting for {}", waiting.join(" and "))));
    }
    let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
    let base = swarm::project_root(store.board()).map(|root| project_base(app, ctx, root)).transpose()?;
    let places = places(app, ctx, engine, store.board(), &req.placements);
    let stop = Arc::new(AtomicBool::new(false));
    runs.insert(id.to_string(), GoalRun { user_id: ctx.user_id.clone(), running: true, stop: stop.clone(), started: Some(Instant::now()), ..GoalRun::default() });
    drop(runs);
    let mut thinker = AppThinker::new(app, ctx, engine, id, base);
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
                // A result that was finished before the cancel arrived is kept.
                if r.discard && swarm::answer(store.board()).is_none() {
                    drop(store);
                    remove(&space, &id);
                    runs.remove(&id);
                }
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

fn remove(space: &std::path::Path, id: &str) {
    if let Err(e) = BoardStore::remove(space, id) {
        crate::maya::log::error(&format!("goal not removed: {e}"));
    }
}

/// Cancels an unfinished goal and throws its drafts away. A running step ends first.
pub(super) fn discard(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    let mut runs = locked(&app.goals)?;
    let (space, b) = find(app, ctx, id)?;
    if !is_mine(&b, &ctx.user_id) {
        return Err(refuse("403 Forbidden", "The person who made this goal cancels it"));
    }
    if swarm::answer(&b).is_some() {
        return Err(refuse("409 Conflict", "This goal is finished, so there is nothing to cancel"));
    }
    if let Some(run) = runs.get_mut(id).filter(|r| r.running) {
        run.discard = true;
        run.stop.store(true, Ordering::Relaxed);
    } else {
        runs.remove(id);
        remove(&space, id);
    }
    Ok(json!({ "ok": true }))
}

/// The user's goals at work now, for the side panel.
pub(super) fn running(app: &AppState, ctx: &Ctx) -> Value {
    let ids: Vec<(String, u64)> = app
        .goals
        .lock()
        .map(|runs| {
            let mine = runs.iter().filter(|(_, r)| r.running && r.user_id == ctx.user_id);
            mine.map(|(id, r)| (id.clone(), r.started.map_or(0, |s| s.elapsed().as_secs()))).collect()
        })
        .unwrap_or_default();
    let goals: Vec<Value> = ids
        .iter()
        .filter_map(|(id, seconds)| {
            let (_, b) = find(app, ctx, id).ok()?;
            let step = b.tasks.values().find(|t| t.status == TaskStatus::Running);
            let place = step.and_then(|t| t.actual.as_ref()).map(|p| place_name(app, ctx, p, !swarm::tests_of(&b).is_empty()).0);
            Some(json!({
                "id": id,
                "text": b.goal.as_ref()?.text.chars().take(100).collect::<String>(),
                "agent": step.and_then(|t| t.role).map(|r| format!("{r:?}")),
                "place": place,
                "seconds": seconds,
            }))
        })
        .collect();
    json!({ "goals": goals })
}

fn running_and_note(app: &AppState, id: &str) -> (bool, String) {
    let runs = app.goals.lock().ok();
    runs.and_then(|r| r.get(id).map(|r| (r.running, r.note.clone()))).unwrap_or_default()
}

fn seconds(app: &AppState, id: &str) -> u64 {
    let runs = app.goals.lock().ok();
    runs.and_then(|r| r.get(id)?.started.map(|s| s.elapsed().as_secs())).unwrap_or(0)
}

fn state(running: bool, b: &Board) -> &'static str {
    if running {
        "running"
    } else if swarm::answer(b).is_some() {
        if swarm::unchecked(b) { "not checked" } else { "done" }
    } else if b.tasks.values().any(|t| t.status == TaskStatus::Failed) {
        "needs you"
    } else if !waits_for(b).is_empty() {
        "waiting"
    } else if b.tasks.values().all(|t| t.status == TaskStatus::Pending) {
        "planned"
    } else {
        "stopped"
    }
}

/// `tests`: whether the user's own tests decided.
fn place_name(app: &AppState, ctx: &Ctx, t: &Thinking, tests: bool) -> (String, bool) {
    let label = |id: &str| keys::find(&keys_dir(app, ctx), id).map_or_else(|| "a removed key".into(), |k| k.label);
    match t {
        Thinking::None if tests => ("your tests, on this computer".into(), false),
        Thinking::None => ("fixed rules, on this computer".into(), false),
        Thinking::ThisComputer { .. } => ("this computer".into(), false),
        Thinking::LocalServer { id, .. } => (format!("local server: {}", label(id)), false),
        Thinking::MyServer { id, .. } => (format!("my server: {}", label(id)), true),
        Thinking::Online { provider, .. } => (format!("online: {}", label(provider)), true),
    }
}

/// The searches a learning plan sent to YouTube.
fn asked_youtube(b: &Board) -> Vec<String> {
    let found = swarm::output(b, VIDEOS).and_then(|n| serde_json::from_str::<Value>(&n.text).ok());
    found.and_then(|v| serde_json::from_value(v["asked"].clone()).ok()).unwrap_or_default()
}

/// A finished learning plan: with videos once they are found, with search links until then.
fn learning_plan(b: &Board) -> Option<Value> {
    swarm::answer(b)?;
    let (items, minutes) = recipes::topics(b)?;
    let made = swarm::output(b, VIDEOS).and_then(|n| serde_json::from_str::<Value>(&n.text).ok());
    let made = made.unwrap_or_else(|| json!({ "items": recipes::fit_videos(&items, &[], minutes), "note": "" }));
    let total: u64 = made["items"].as_array().into_iter().flatten().filter_map(|i| i["minutes"].as_u64()).sum();
    Some(json!({ "items": made["items"], "note": made["note"], "minutes": total, "budget": minutes }))
}

fn may_see_sent(ctx: &Ctx, b: &Board, t: &TaskNode) -> bool {
    is_mine(b, &ctx.user_id) && (t.owner.is_empty() || t.owner == ctx.user_id)
}

fn view(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, b: &Board) -> Value {
    let (running, note) = running_and_note(app, id);
    let places = places(app, ctx, engine, b, &BTreeMap::new());
    let input = |n: &&ContextNode| n.source == swarm::ATTACHED || n.kind == ContextKind::Symbol;
    let attached: usize = b.contexts.values().filter(input).map(|n| n.tokens).sum();
    // The most the steps still to run could cost, without retries.
    let mut estimate = 0.0f32;
    let tests = swarm::tests_of(b).len();
    let recipe = recipes::of(b);
    let asked = asked_youtube(b);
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
            let no_model = t.id == VIDEOS || (role == Role::Auditor && (tests > 0 || matches!(recipe, Some(Recipe::Learn { .. }))));
            let planned = || if no_model { Ok(Thinking::None) } else { places.choose(&t.id, role, 0, &[]) };
            let (place, left, problem) = match t.actual.clone().map_or_else(planned, Ok) {
                Ok(_) if t.id == VIDEOS => {
                    let settings = run_mode::load(&app.root, ctx.kind, &ctx.space);
                    let searches = if t.actual.is_some() { !asked.is_empty() } else { videos_key(&keys_dir(app, ctx), &settings).is_ok() };
                    (if searches { "YouTube, with your key" } else { "search links, made on this computer" }.into(), !asked.is_empty(), String::new())
                }
                Ok(p) => {
                    let (name, away) = place_name(app, ctx, &p, tests > 0);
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
                "read_tokens": t.read.iter().filter_map(|n| b.contexts.get(n)).map(|n| n.tokens).sum::<usize>(),
                "after": t.deps,
                "for": recipes::teams(b).into_iter().find(|p| p.user_id == t.owner).map(|p| p.name),
                // Only the person who ran a shared goal, and never a teammate's notes.
                "left_computer": left && may_see_sent(ctx, b, t),
                "no_model": no_model,
            })
        })
        .collect();
    // Every note on the board, against which each step's share is shown.
    let notes: Vec<&ContextNode> = b.contexts.values().filter(|n| !recipes::is_hidden(n)).collect();
    let answer = swarm::answer(b);
    let draft = recipes::refused_draft(b).filter(|_| !running);
    let shown = answer.is_some() || draft.is_some();
    let picture = recipe.as_ref().filter(|r| shown && matches!(r, Recipe::Picture { .. })).and_then(|_| recipes::visual(b).ok());
    let words = |a: &str| if picture.is_some() { recipes::summary(a) } else { a.to_string() };
    let pages = |n: &&ContextNode| n.source == swarm::ATTACHED && n.kind == ContextKind::DocSection;
    let read_by_check = b.tasks.get("check").map_or(0, |t| t.read.iter().filter_map(|n| b.contexts.get(n)).filter(pages).count());
    let teams: Vec<Value> = recipes::teams(b)
        .iter()
        .map(|t| json!({ "name": t.name, "task": t.task, "ready": recipes::is_ready(b, &t.user_id), "you": t.user_id == ctx.user_id }))
        .collect();
    json!({
        "id": id,
        "kind": match &recipe {
            None => "",
            Some(Recipe::Learn { .. }) => "learn",
            Some(Recipe::Picture { .. }) => "picture",
            Some(Recipe::Meeting) => "meeting",
            Some(Recipe::Shared { .. }) => "team",
        },
        "mine": is_mine(b, &ctx.user_id),
        "teams": teams,
        "manner": if teams.is_empty() { "" } else { recipes::manner(b) },
        "plan": learning_plan(b),
        "picture": picture,
        "posted_to": recipes::posted(b),
        // A checker that saw only some of the original can't vouch for the rest.
        "partly_read": answer.is_some() && read_by_check < b.contexts.values().filter(pages).count(),
        "text": b.goal.as_ref().map(|g| g.text.as_str()),
        "state": state(running, b),
        "note": note,
        "notes": b.contexts.values().filter(input).count(),
        "change": swarm::answer(b).and_then(|_| swarm::change(b)).map(|c| json!({ "path": c.path, "old": c.old, "new": c.new, "applied": swarm::is_applied(b) })),
        "steps": steps,
        "answer": answer.as_deref().map(words),
        "draft": draft.map(words),
        "places": choices(app, ctx, engine).into_iter().map(|(id, name, _)| json!({ "id": id, "name": name })).collect::<Vec<_>>(),
        "estimate_cents": estimate,
        "spent_cents": spend::goal_total(&keys_dir(app, ctx), id),
        "cap_cents": spend::load_caps(&keys_dir(app, ctx)).ok().and_then(|c| c.per_goal_cents),
        "all_notes": notes.len(),
        "all_tokens": notes.iter().map(|n| n.tokens).sum::<usize>(),
        "seconds": running.then(|| seconds(app, id)),
        "limit_seconds": Limits::default().time.as_secs(),
        "tests_passed": if swarm::answer(b).is_some() { tests } else { 0 },
        // A model agreeing with itself is weak proof, and the page says so.
        "same_model_check": swarm::answer(b).is_some()
            && b.tasks.get("write").and_then(|t| t.actual.as_ref()) == b.tasks.get("check").and_then(|t| t.actual.as_ref()),
    })
}

pub(super) fn show(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str) -> Result<Value, Refusal> {
    let (_, board) = find(app, ctx, id)?;
    Ok(view(app, ctx, engine, id, &board))
}

pub(super) fn list(app: &AppState, ctx: &Ctx) -> Value {
    let mut spaces = vec![ctx.space.clone()];
    if ctx.kind == AccountKind::Office {
        spaces.push(app.org_dir());
    }
    let mut goals: Vec<(u64, Value)> = spaces
        .iter()
        .filter_map(|space| Some((space, std::fs::read_dir(space.join("goals")).ok()?)))
        .flat_map(|(space, files)| files.flatten().map(move |e| (space, e)))
        .filter_map(|(space, e)| {
            let id = e.path().file_stem()?.to_str()?.to_string();
            let b = BoardStore::read(space, &id).ok().filter(|b| *space == ctx.space || takes_part(b, &ctx.user_id))?;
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
    let (_, b) = find(app, ctx, id)?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    if !may_see_sent(ctx, &b, task) {
        return Err(refuse("403 Forbidden", "This part belongs to someone else"));
    }
    let asked = asked_youtube(&b);
    if step == VIDEOS && !asked.is_empty() {
        return Ok(json!({ "text": format!("Searches sent to YouTube:\n{}", asked.join("\n")) }));
    }
    let (Some(Thinking::MyServer { model, .. }) | Some(Thinking::Online { model, .. })) = &task.actual else {
        return Err(refuse("404 Not Found", "This step stayed on this computer"));
    };
    let nodes: Vec<ContextNode> = task.read.iter().filter_map(|n| b.contexts.get(n).cloned()).collect();
    let rebuilt = View { task: step.into(), objective: task.goal.clone(), nodes, constraints: Vec::new(), left_out: 0 };
    let env = envelope(&rebuilt, swarm::shape_for(&b, step), &terms(app, ctx)).map_err(internal)?;
    let body = online::request_body(model, ONLINE_MAX_TOKENS, &env.payload);
    let hash = crate::convert::sha256_digest(body.as_bytes());
    if !gateway::read_egress(&ctx.space, 500).iter().any(|e| e.allowed && e.sha256 == hash) {
        return Err(refuse("409 Conflict", "What was sent can't be rebuilt exactly, for example because the company's private terms changed since"));
    }
    Ok(json!({ "text": env.payload }))
}

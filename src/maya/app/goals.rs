//! Goals: the swarm behind the session. Planning and reading happen here; `swarm::run` does the work
//! on its own thread, with the model reached through `AppThinker`.

use super::*;
use crate::local_model::LocalModel;
use crate::maya::gateway::{Caller, PrivacyTier};
use crate::maya::board::extract::{envelope, View};
use crate::maya::board::store::BoardStore;
use crate::maya::graph1::code_team::{CodeChecks, PythonChecks, TestOutcome};
use crate::maya::board::{Board, ContextKind, ContextNode, Role, TaskStatus};
use crate::maya::graph1::graph::TaskNode;
use crate::maya::dispatch::{self, PlaylistItem};
use crate::maya::project::{self, JsChecks};
use crate::maya::planner::{self, Origin, Part};
use crate::maya::recipes::{self, Recipe, Team, Then};
use crate::maya::skills;
use crate::maya::graph1::review_bench;
use crate::maya::swarm::{self, Block, Change, Limits, Outcome, Places, ThinkError, Thinker};
use crate::maya::supervise::{Control, HumanEdit, Leases};
use crate::maya::tools::{Decision, Tool};
use crate::maya::{later, trust};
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
    pub(super) user_id: String,
    pub(super) running: bool,
    pub(super) ctl: Arc<Control>,
    /// Why it stopped, when the board alone doesn't say.
    pub(super) note: String,
    started: Option<Instant>,
    /// The user cancelled it: the goal is removed once it stops.
    discard: bool,
    /// It runs alone on a model that was loaded for it.
    big: bool,
}

#[cfg(test)]
impl GoalRun {
    pub(super) fn running_for(user_id: &str) -> Self {
        Self { user_id: user_id.into(), running: true, ..Self::default() }
    }
}

/// How a goal starts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Start {
    ByUser,
    /// Nobody is there to ask, so nothing leaves this computer.
    Alone,
    /// Alone, on a bigger model that was loaded for it.
    BigModel,
}

/// The goal a bigger model was loaded for, and the model to put back after it.
pub(super) struct BigRun {
    goal: String,
    back: Back,
}

enum Back {
    /// The goal's model was already the one in use.
    Same,
    Earlier(PathBuf, String),
    /// No model was in use before.
    Nothing,
}

pub(super) type GoalRuns = Arc<Mutex<HashMap<String, GoalRun>>>;

/// Which models on this computer passed the checker's exam.
pub(super) type Checkers = Arc<Mutex<HashMap<String, bool>>>;

#[derive(Clone)]
struct AppThinker {
    engine: Option<Engine>,
    queue: Arc<EngineQueue>,
    space: PathBuf,
    keys_dir: PathBuf,
    settings: RunSettings,
    transport: Arc<dyn online::Transport + Send + Sync>,
    /// Without them nothing is sent, but steps on this computer still run.
    terms: Result<Vec<String>, String>,
    /// The account's reply style, for the model on this computer only.
    style: String,
    /// Shared by steps that run at the same time: once one is blocked, none sends anything more.
    flagged: Arc<AtomicBool>,
    /// The most that calls under way could cost, in cents.
    held: Arc<Mutex<f32>>,
    /// Steps whose redacted text the person agreed to send, with the key of what they saw.
    accepted: HashMap<String, String>,
    sessions: Arc<Mutex<Sessions>>,
    token: String,
    owner: String,
    kind: AccountKind,
    lock: gateway::OfflineLock,
    health: Health,
    goal: String,
    python: Option<PathBuf>,
    checkers: Checkers,
    node: Option<PathBuf>,
    /// The folder of a goal that works on a project.
    base: Option<PathBuf>,
    /// Which folder `base` is ("drive:my", "drive:team" or a path), and whether confidential team
    /// files may be read.
    root: String,
    admin: bool,
    /// Where a finished answer may be saved or posted, after the user's OK.
    own_drive: PathBuf,
    org: PathBuf,
    hub_lock: Arc<Mutex<()>>,
    title: String,
    /// Ends a step in the middle: on a big model one step can take many minutes.
    ctl: Arc<Control>,
    leases: Leases,
    /// How long this goal may keep a file.
    lease_time: Duration,
    /// The big model installed here and its folder.
    system2: Option<(Thinking, PathBuf)>,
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
            terms: private_terms(app, ctx),
            style: Taste::load(&ctx.space).profile().system_preamble,
            flagged: Arc::new(AtomicBool::new(ctx.flagged.is_some())),
            held: Arc::default(),
            accepted: HashMap::new(),
            sessions: app.sessions.clone(),
            token: ctx.token.clone(),
            owner: ctx.user_id.clone(),
            kind: ctx.kind,
            lock: app.offline.clone(),
            health: app.health.clone(),
            goal: goal.to_string(),
            python: app.python(),
            checkers: app.checkers.clone(),
            node: app.node.clone(),
            base,
            root: String::new(),
            admin: is_admin(app, ctx),
            own_drive: ctx.space.join("drive"),
            org: app.org_dir(),
            hub_lock: app.hub_lock.clone(),
            title: String::new(),
            ctl: Arc::default(),
            leases: app.leases.clone(),
            lease_time: Limits::default().time,
            system2: None,
        }
    }

    fn flag(&mut self, reason: &str) {
        self.flagged.store(true, Ordering::SeqCst);
        if let Ok(mut sessions) = self.sessions.lock() {
            if let Some(s) = sessions.get_mut(&self.token, Instant::now()) {
                s.flagged.get_or_insert_with(|| reason.to_string());
            }
        }
    }

    /// Real videos for a plan's topics, and the searches that were sent.
    fn find_videos(&mut self, key: &str, items: &[PlaylistItem]) -> Result<(Vec<Vec<recipes::Video>>, Vec<String>), String> {
        // Someone's name or address in a topic is not part of the search.
        let terms = self.terms.clone()?;
        let clean: Vec<scrub::Scrubbed> = items.iter().map(|i| scrub::scrub(&i.query, &terms)).collect();
        // A search that held a password or key waits for nobody: it is not sent, and it counts.
        if clean.iter().any(|s| s.secrets > 0 || s.unclosed_key) {
            return Err("Not sent: it held a password or key.".into());
        }
        let words: Vec<String> = clean.into_iter().map(|s| s.text).collect();
        let search = |w: &String| format!("search?part=snippet&type=video&maxResults=8&safeSearch=moderate&q={}", dispatch::url_encode(w));
        let searches: Vec<String> = words.iter().map(search).collect();
        let answers = self.videos(key, &searches, &words.join("\n"))?;
        let ids: Vec<Vec<String>> = answers.iter().map(recipes::ids_in).collect();
        let details: Vec<String> = ids.iter().filter(|l| !l.is_empty()).map(|l| format!("videos?part=snippet,contentDetails&id={}", l.join(","))).collect();
        let mut answers = self.videos(key, &details, "")?.into_iter();
        let found = ids.iter().map(|l| if l.is_empty() { Vec::new() } else { answers.next().map(|a| recipes::videos_in(&a, l)).unwrap_or_default() }).collect();
        Ok((found, words))
    }

    fn videos(&mut self, key: &str, paths: &[String], words: &str) -> Result<Vec<Value>, String> {
        online::videos(&self.space, &self.keys_dir, &self.settings, key, paths, words, self.flagged.load(Ordering::SeqCst), &self.lock, &*self.transport).map_err(|e| match e {
            SendError::NotAllowed(why) | SendError::Failed(why) | SendError::Rejected(why) => why,
            SendError::NeedsReview { .. } | SendError::UnclosedKey => "Not sent: it held a password or key.".into(),
            SendError::Flagged(reason) => {
                let reason = reason.to_string();
                self.flag(&reason);
                format!("Blocked, and this session is now flagged: {reason}")
            }
        })
    }

    fn caller(&self, step: &str) -> Caller {
        Caller {
            owner_user_id: self.owner.clone(),
            workspace_kind: self.kind,
            agent_id: step.to_string(),
            privacy_tier: PrivacyTier::Normal,
            token_budget: usize::MAX,
            online_allowed: true,
            session_flagged: self.flagged.load(Ordering::SeqCst),
            lock: self.lock.clone(),
        }
    }

    fn watched(&self, step: &str) -> online::Stoppable {
        let (ctl, step, lock) = (self.ctl.clone(), step.to_string(), self.lock.clone());
        online::Stoppable::new(self.transport.clone(), Arc::new(move || ctl.halted(&step) || lock.is_on()))
    }

    /// Asks a model on this computer.
    fn ask_here(&self, step: &str, to: &Thinking, system: &str, user: &str, max: u32) -> Result<String, ThinkError> {
        if let Thinking::LocalServer { id, .. } = to {
            let line = self.watched(step);
            let res = online::ask_local(&self.keys_dir, &self.settings, id, system, user, max, &line);
            if !line.dropped() {
                note_health(&self.health, id, res.is_ok());
            }
            return match res {
                Ok(reply) => Ok(reply.text),
                Err(SendError::Failed(why)) => Err(ThinkError::Unreachable(format!("The local server didn't answer: {why}"))),
                Err(SendError::NotAllowed(why) | SendError::Rejected(why)) => Err(ThinkError::Refused(why)),
                Err(SendError::Flagged(reason)) => Err(ThinkError::Refused(reason.to_string())),
                Err(SendError::NeedsReview { .. } | SendError::UnclosedKey) => Err(ThinkError::Refused("Not sent: it held a password or key.".into())),
            };
        }
        let engine = self.engine.as_ref().ok_or_else(|| ThinkError::Refused("No model is loaded".into()))?;
        let waits = |_| {
            self.ctl.beat(step, "");
            !self.ctl.halted(step)
        };
        let answer = |model: &mut dyn LocalModel| {
            let mut agent = EngineAgent::new(model, 0.0);
            let (ctl, step) = (self.ctl.clone(), step.to_string());
            agent.watch = Some(Arc::new(move |piece: &str| {
                ctl.beat(&step, piece);
                !ctl.halted(&step)
            }));
            agent.complete(system, user, max).map_err(ThinkError::Refused)
        };
        if let Some((_, dir)) = self.system2.as_ref().filter(|(big, _)| big == to) {
            let open = || self.queue.open_to(Some(&self.goal)).map_err(ThinkError::Refused);
            open()?;
            let mut st = acquire_engine(&self.queue, None, engine, waits).map_err(ThinkError::Refused)?;
            // It may have been kept for another goal while this one waited.
            open()?;
            return st.borrow_model(dir, answer).unwrap_or_else(|e| {
                crate::maya::log::error(&format!("the big model did not start: {e}"));
                Err(ThinkError::Refused(if e.starts_with(crate::local_model::LOW_MEMORY) { e } else { "The big model on this computer couldn't start. See the log for details.".into() }))
            });
        }
        let mut st = acquire_for_answer(&self.queue, None, engine, Some(&self.goal), waits).map_err(ThinkError::Refused)?;
        // The model may have been changed since this work was planned, and its record is its own.
        if let Thinking::ThisComputer { model } = to {
            let loaded = st.model_dir().file_name().map(|n| n.to_string_lossy().into_owned());
            if loaded.is_some_and(|l| l != *model) {
                return Err(ThinkError::Refused("The model was changed while this was running. Start it again.".into()));
            }
        }
        answer(st.engine_mut().map_err(ThinkError::Refused)?)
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

/// A model on this computer taking the check test.
struct Examinee {
    thinker: AppThinker,
    to: Thinking,
}

impl Agent for Examinee {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        self.thinker.ask_here("", &self.to, system, user, max_tokens).map_err(|e| match e {
            ThinkError::Unreachable(why) | ThinkError::Refused(why) => why,
            ThinkError::NeedsReview { .. } => "Not sent: it held a password or key.".into(),
        })
    }
}

impl Thinker for AppThinker {
    fn fork(&self) -> Option<Box<dyn Thinker + Send>> {
        Some(Box::new(self.clone()))
    }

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

    fn find_files(&mut self, request: &str, most: usize) -> Result<Vec<(String, bool)>, String> {
        let base = self.base.as_ref().ok_or("The folder can't be opened")?;
        let secret = |p: &str| self.root.starts_with("drive:") && drive::confidential(base, p);
        let found = drive::locate(base, request, most).into_iter().map(|(p, ..)| { let c = secret(&p); (p, c) });
        Ok(found.filter(|(_, c)| !c || self.admin || self.root != "drive:team").collect())
    }

    /// shortcut: text and code files only, read PDF and Word files through `drive::document_text` when someone asks for them.
    fn read_file(&mut self, path: &str) -> Result<Block, String> {
        let base = self.base.as_ref().ok_or("The folder can't be opened")?;
        let text = drive::read_text(base, path)?.ok_or("Not a text file")?;
        let confidential = self.root.starts_with("drive:") && drive::confidential(base, path);
        Ok(Block { path: path.into(), text, confidential })
    }

    fn carry_out(&mut self, then: &Then, text: &str) -> Result<String, String> {
        if self.flagged.load(Ordering::SeqCst) {
            return Err("This session is flagged, so nothing is sent or saved".into());
        }
        match then {
            Then::Post(channel) => {
                let _one = self.hub_lock.lock().map_err(|_| "The team's messages are locked. Restart Maya")?;
                hub::post(&self.org, channel, "maya", &format!("{}\n\n{text}", self.title))?;
                Ok(format!("Posted to #{channel}."))
            }
            Then::Save(path) => {
                std::fs::create_dir_all(&self.own_drive).map_err(|e| format!("Your files can't be opened: {e}"))?;
                if drive::resolve(&self.own_drive, path)?.exists() {
                    return Err(format!("There is already a file called {path}, so nothing was saved"));
                }
                drive::write_text(&self.own_drive, path, text, "")?;
                Ok(format!("Saved as {path} in your files."))
            }
        }
    }

    fn lease(&mut self, path: &str) -> Result<(), String> {
        let base = self.base.as_ref().ok_or("The project folder can't be opened")?;
        self.leases.take(&drive::resolve(base, path)?, &self.goal, self.lease_time)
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

    fn rust_tests(&mut self, path: &str, file: &str) -> Option<project::RustRun> {
        let base = self.base.as_ref()?;
        let ctl = self.ctl.clone();
        project::rust_check_patched(&project::find_cargo()?, base, path, file, &|| ctl.stopped())
    }

    fn locked(&self) -> bool {
        self.lock.is_on()
    }

    fn packet(&self, view: &View, shape: &str) -> Option<String> {
        let env = envelope(view, shape, self.terms.as_ref().ok()?).ok()?;
        (env.secrets == 0 && !env.unclosed_key).then_some(env.payload)
    }

    fn accept(&mut self, step: &str, key: &str) {
        self.accepted.insert(step.into(), key.into());
    }

    fn think(&mut self, to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError> {
        if matches!(to, Thinking::ThisComputer { .. } | Thinking::LocalServer { .. }) {
            let (system, user) = self.local_prompt(view, shape);
            return self.ask_here(&view.task, to, &system, &user, LOCAL_MAX_TOKENS);
        }
        let (Thinking::MyServer { id, .. } | Thinking::Online { provider: id, .. }) = to else {
            return Err(ThinkError::Refused("This step has no model".into()));
        };
        let env = self.terms.as_ref().map_err(Clone::clone).and_then(|t| envelope(view, shape, t)).map_err(ThinkError::Refused)?;
        let price = keys::find(&self.keys_dir, id).and_then(|k| k.price);
        let most = env.payload.len() / 4 + ONLINE_MAX_TOKENS as usize;
        let reserve = price.map_or(0.0, |p| spend::cost(p, most));
        let locked = || ThinkError::Refused("The spending record is locked. Restart Maya".into());
        {
            // Steps that run at the same time each see what the others may still cost.
            let mut held = self.held.lock().map_err(|_| locked())?;
            spend::allow(&self.keys_dir, now_unix(), &self.goal, *held, price, most).map_err(ThinkError::Refused)?;
            *held += reserve;
        }
        let line = self.watched(&view.task);
        let res = online::send(&self.space, &self.keys_dir, &self.settings, to, &env, &self.caller(&view.task), self.accepted.get(&view.task).map(String::as_str), ONLINE_MAX_TOKENS, &line);
        {
            let mut held = self.held.lock().map_err(|_| locked())?;
            *held = (*held - reserve).max(0.0);
            // The most it could have been, for a provider that reports no usage and for a request that
            // was given up: it may still be billed.
            let used = match &res {
                Ok(reply) if reply.tokens > 0 => Some(reply.tokens as usize),
                Ok(_) => Some(most),
                Err(_) => line.dropped().then_some(most),
            };
            if let (Some(tokens), Some(price)) = (used, price) {
                spend::record(&self.keys_dir, now_unix(), &self.goal, spend::cost(price, tokens)).map_err(ThinkError::Refused)?;
            }
        }
        match res {
            Ok(reply) => {
                note_health(&self.health, id, true);
                Ok(reply.text)
            }
            Err(SendError::NotAllowed(why) | SendError::Rejected(why)) => Err(ThinkError::Refused(why)),
            Err(SendError::NeedsReview { preview, key, provider, kinds }) => Err(ThinkError::NeedsReview { preview, key, to: provider, kinds }),
            // An unclosed key block can't be hidden: no button, the step stops.
            Err(SendError::UnclosedKey) => Err(ThinkError::Refused("Not sent: it held an unfinished private key block.".into())),
            Err(SendError::Failed(why)) => {
                if !line.dropped() {
                    note_health(&self.health, id, false);
                }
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
    if engine.is_some_and(|e| e.try_lock().map_or(true, |st| st.has_model())) {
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
    // The loaded model's abilities come from its files. Anything online or on a server is treated as text-only:
    // shortcut: no per-provider ability ticks yet, add them with the media buttons.
    let model_dir = app.current_model.lock().ok().and_then(|m| m.clone());
    let caps = here
        .iter()
        .filter(|t| matches!(t, Thinking::ThisComputer { .. }))
        .filter_map(|t| Some((t.clone(), crate::maya::models::capability(model_dir.as_deref()?))))
        .collect();
    let dir = keys_dir(app, ctx);
    let price = away.iter().filter_map(|t| match t {
        Thinking::MyServer { id, .. } | Thinking::Online { provider: id, .. } => Some((t.clone(), keys::find(&dir, id)?.price?)),
        _ => None,
    });
    let price = price.collect();
    // Office goals spread their independent thinking steps over the allowed providers (zero-moat routing).
    let spread = if ctx.kind == AccountKind::Office {
        let mut ids: Vec<String> = b.tasks.values().filter(|t| matches!(t.role, Some(Role::Doc | Role::Researcher | Role::Coder))).map(|t| t.id.clone()).collect();
        ids.sort();
        ids
    } else {
        Vec::new()
    };
    Places { mode, here, away, system2: None, picks, caps, price, spread }
}

/// The big model for code steps, when it is installed, isn't the one in use, and this person may change the model.
pub(super) fn installed_system2(app: &AppState, ctx: &Ctx) -> Option<(Thinking, PathBuf)> {
    may_change_models(app, ctx).ok()?;
    let (_, dir) = models::discover(&app.root, app.models_dir().as_deref()).into_iter().find(|(_, dir)| crate::local_model::holds_system2(dir))?;
    if app.current_model.lock().ok()?.as_deref().is_some_and(|now| models::same_folder(now, &dir)) {
        return None;
    }
    Some((Thinking::ThisComputer { model: dir.file_name()?.to_string_lossy().into_owned() }, dir))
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
    let mut picks: BTreeMap<String, String> = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    picks.retain(|_, v| !v.is_empty());
    let all = choices(app, ctx, engine);
    if picks.iter().any(|(agent, id)| !AGENTS.iter().any(|r| &agent_name(*r) == agent) || !all.iter().any(|c| &c.0 == id)) {
        return Err(refuse(Status::BadRequest, "No such agent or model"));
    }
    let text = serde_json::to_string(&picks).map_err(|e| internal(e.to_string()))?;
    crate::maya::save_file(&placement_path(app, ctx), text)
        .map_err(|e| internal(format!("Couldn't save: {e}")))?;
    Ok(json!({ "ok": true }))
}

fn not_found() -> Refusal {
    refuse(Status::NotFound, "No such goal")
}

pub(super) fn internal(e: String) -> Refusal {
    refuse(Status::Internal, &e)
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
    let bad = |e: String| refuse(Status::BadRequest, &e);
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
        RuleAction::Deny => Err(refuse(Status::Forbidden, &format!("Blocked by company rule: {}", verdict.title.unwrap_or_default()))),
        RuleAction::RequireApproval if !is_admin(app, ctx) => Err(refuse(Status::Conflict, "A company rule says an administrator has to do this one")),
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
    /// Who plans an ordinary goal: "" for the standard plan, "model", or the id of a saved plan.
    #[serde(default)]
    plan: String,
    /// A question about files: post the answer to this channel, or save it as this file.
    #[serde(default)]
    post_to: String,
    #[serde(default)]
    save_as: String,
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
        return Err(refuse(Status::NotFound, "Nothing in this folder matches the request. Name a file, a function or a word shown on the page."));
    }
    Ok(out)
}

/// Tests a model on this computer suggests. Nothing uses them until the user puts them in a goal.
pub(super) fn suggest_tests(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewGoal = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let text = req.text.trim();
    if text.is_empty() || text.chars().count() > MAX_TASK_CHARS || req.material.chars().count() > MAX_MATERIAL_CHARS {
        return Err(refuse(Status::BadRequest, "Say what you want first, in 1-4000 characters"));
    }
    let blocks = if req.root.is_empty() {
        project::blocks(&req.material).into_iter().map(|text| Block { path: String::new(), text, confidential: false }).collect()
    } else {
        gather(app, ctx, text, &req.root)?
    };
    let here = choices(app, ctx, engine).into_iter().map(|c| c.2).find(|t| matches!(t, Thinking::ThisComputer { .. } | Thinking::LocalServer { .. }));
    let here = here.ok_or_else(|| refuse(Status::Unavailable, "Suggesting tests needs a model on this computer. You can still write them yourself."))?;
    let view = swarm::test_view(text, &blocks);
    let reply = asking(app, ctx, engine)?.think(&here, &view, swarm::SUGGEST_SHAPE).map_err(|e| match e {
        ThinkError::Unreachable(why) | ThinkError::Refused(why) => refuse(Status::Unavailable, &why),
        ThinkError::NeedsReview { .. } => refuse(Status::Unavailable, "Not sent: it held a password or key."),
    })?;
    Ok(json!({ "tests": swarm::tests_in(&reply, &view) }))
}

/// Puts the goal's change into the file, or takes it back. Only the user does this, and only while
/// the file still holds the code the goal read.
pub(super) fn apply(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, on: bool) -> Result<Value, Refusal> {
    let runs = locked(&app.goals)?;
    if runs.get(id).is_some_and(|r| r.running) {
        return Err(refuse(Status::Conflict, "This goal is still running"));
    }
    // Held to the end: a start or a second click waits.
    let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
    let (Some(c), Some(_), Some(root)) = (swarm::change(store.board()), swarm::answer(store.board()), swarm::project_root(store.board())) else {
        return Err(refuse(Status::Conflict, "This goal has no finished change"));
    };
    if swarm::is_applied(store.board()) == on {
        return Err(refuse(Status::Conflict, if on { "Already applied" } else { "Not applied" }));
    }
    let base = project_base(app, ctx, root)?;
    if root == "drive:team" && drive::confidential(&base, &c.path) && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, CONFIDENTIAL_EDIT));
    }
    let (itself, team) = (swarm::applied_itself(store.board()), root == "drive:team");
    let file = drive::resolve(&base, &c.path).map_err(|e| refuse(Status::BadRequest, &e))?;
    app.leases.take(&file, id, Duration::from_secs(60)).map_err(|e| refuse(Status::Conflict, &e))?;
    let written = write_change(&mut store, &base, &c, on, false);
    app.leases.free(id);
    written.map_err(|e| refuse(Status::Conflict, &e))?;
    if team {
        log_change(app, ctx, true, &format!("{} {}", if on { "changed" } else { "put back" }, c.path));
    }
    // Taking back what an agent did by itself says it wasn't right.
    let writer = store.board().tasks.get("write").and_then(|t| trust::key(t.actual.as_ref()?));
    if let (true, false, Some(model)) = (itself, on, writer) {
        trust::record(&ctx.space, &model, false).map_err(internal)?;
    }
    drop(runs);
    Ok(view(app, ctx, engine, id, store.board()))
}

/// Writes the change into the file, or takes it back, only while the file still holds what the goal read.
fn write_change(store: &mut BoardStore, base: &std::path::Path, c: &Change, on: bool, by_maya: bool) -> Result<(), String> {
    let file = drive::read_text(base, &c.path)?.ok_or("Not a text file")?;
    let (from, to) = if on { (&c.old, &c.new) } else { (&c.new, &c.old) };
    let text = project::splice(&file, from, to)?;
    drive::write_text(base, &c.path, &text, &file)?;
    let writer = store.board().workers.values().filter(|w| by_maya && w.task == "write").max_by_key(|w| w.expires_at).map(|w| w.agent_id.clone());
    let who = writer.as_deref().unwrap_or(crate::maya::board::YOU);
    swarm::log(store, who, "write", Tool::ChangeFile, &c.path, Decision::Done, if on { "" } else { "put back" })?;
    swarm::mark_applied(store, on, by_maya)
}

/// Counts a finished run that the user's own tests judged, and lets a trusted model apply its change.
/// `model` is the one on this computer that wrote first. Returns a note for the user.
fn settle(store: &mut BoardStore, root: &std::path::Path, space: &std::path::Path, model: Option<&str>, base: Option<&std::path::Path>, done: bool) -> Result<String, String> {
    let b = store.board();
    let write = b.tasks.get("write");
    let (Some(model), Some(write)) = (model, write.filter(|w| w.role == Some(Role::Coder) && !swarm::tests_of(b).is_empty())) else {
        return Ok(String::new());
    };
    if swarm::refusals(b) > 0 {
        trust::record(space, model, false)?;
        return Ok(String::new());
    }
    if !done || write.actual.as_ref().and_then(trust::key).as_deref() != Some(model) {
        return Ok(String::new());
    }
    trust::record(space, model, true)?;
    // Team files belong to others too, so they always wait for a person.
    let own = swarm::project_root(b).is_some_and(|r| r != "drive:team");
    let (Some(base), Some(change)) = (base.filter(|_| own && trust::may_apply(root, space, model)), swarm::change(b)) else {
        return Ok(String::new());
    };
    Ok(match write_change(store, base, &change, true, true) {
        Ok(()) => "Your tests passed and you trust this agent, so the change is already in your file. Undo puts it back.".into(),
        Err(why) => format!("The change isn't in your file yet: {why}"),
    })
}

/// Plans a goal. The user sees the steps and where each would run before anything starts.
pub(super) fn create(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewGoal = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let text = req.text.trim();
    if text.is_empty() || text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse(Status::BadRequest, "Say what you want in 1-4000 characters"));
    }
    if req.material.chars().count() > MAX_MATERIAL_CHARS {
        return Err(refuse(Status::BadRequest, "The attached text is too long"));
    }
    let blocks = if req.root.is_empty() || !req.kind.is_empty() { Vec::new() } else { gather(app, ctx, text, &req.root)? };
    let code: String = blocks.iter().map(|b| b.text.as_str()).collect();
    company_ok(app, ctx, &format!("{text}\n{}\n{}\n{}\n{code}", req.material, req.tests, req.people))?;
    if !req.kind.is_empty() {
        let store = create_special(app, ctx, text, &req)?;
        return Ok(view(app, ctx, engine, store.id(), store.board()));
    }
    if req.tests.chars().count() > MAX_TASK_CHARS {
        return Err(refuse(Status::BadRequest, "The tests are too long"));
    }
    let tests = swarm::parse_tests(&req.tests).map_err(|e| refuse(Status::BadRequest, &e))?;
    if !tests.is_empty() && app.python().is_none() && (blocks.is_empty() || app.node.is_none()) {
        return Err(refuse(Status::Unavailable, "Running tests needs Python (choose it in Settings, under This computer), or Node.js for a project's .js files"));
    }
    let mut taste = Taste::load(&ctx.space);
    taste.observe(text, now_unix() / 86_400);
    if let Err(e) = taste.save(&ctx.space) {
        crate::maya::log::error(&format!("taste not saved: {e}"));
    }
    let planned = (blocks.is_empty() && tests.is_empty() && !req.plan.is_empty()).then(|| plan(app, ctx, engine, text, &req)).transpose()?;
    let mut store = if let Some(o) = planned {
        let sections = swarm::sections(&req.material);
        let store = if o.parts.is_empty() {
            swarm::create(&ctx.space, text, &req.material, ctx.kind.as_str(), &ctx.user_id)
        } else {
            swarm::create_from(&ctx.space, text, &sections, planner::steps(&o.parts, text, sections.len()), ctx.kind.as_str(), &ctx.user_id)
        };
        store.and_then(|mut s| s.append(planner::note(&o)?).map(|_| s))
    } else if blocks.is_empty() {
        swarm::create(&ctx.space, text, &req.material, ctx.kind.as_str(), &ctx.user_id)
    } else {
        let style = style::load(&ctx.space).coding.map(|c| c.summary()).unwrap_or_default();
        swarm::create_in_project(&ctx.space, text, &style, &req.root, &blocks, ctx.kind.as_str(), &ctx.user_id)
    }
    .map_err(|e| refuse(Status::BadRequest, &e))?;
    swarm::add_tests(&mut store, &req.tests).map_err(internal)?;
    Ok(view(app, ctx, engine, store.id(), store.board()))
}

/// The plan the user asked for, or why it is the standard one after all.
fn plan(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, text: &str, req: &NewGoal) -> Result<Origin, Refusal> {
    let sections = swarm::sections(&req.material).len();
    if req.plan == "model" {
        return Ok(match ask_for_plan(app, ctx, engine, text, sections) {
            Ok(parts) => Origin { by: "model".into(), parts, ..Origin::default() },
            Err(why) => Origin { by: "standard".into(), why, ..Origin::default() },
        });
    }
    let saved = skills::load(&ctx.space).map_err(internal)?.into_iter().find(|s| s.id == req.plan);
    let saved = saved.ok_or_else(|| refuse(Status::NotFound, "This saved plan is gone. Choose another."))?;
    Ok(match planner::check(&saved.parts, sections) {
        Ok(()) => Origin { by: "saved".into(), parts: saved.parts, saved: saved.id, ..Origin::default() },
        Err(why) => Origin { by: "standard".into(), why, ..Origin::default() },
    })
}

/// A model asked before there is a goal. Stop all reaches it like a goal's.
fn asking(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Result<AppThinker, Refusal> {
    let thinker = AppThinker::new(app, ctx, engine, "", None);
    let mut asking = locked(&app.asking)?;
    asking.retain(|(_, c)| c.strong_count() > 0);
    asking.push((ctx.user_id.clone(), Arc::downgrade(&thinker.ctl)));
    Ok(thinker)
}

/// One try. A model that can't tell right work from wrong isn't asked at all.
fn ask_for_plan(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, text: &str, sections: usize) -> Result<Vec<Part>, String> {
    let to = places(app, ctx, engine, &Board::default(), &BTreeMap::new()).choose("plan", Role::Leader, 0, &[])?;
    let mut thinker = asking(app, ctx, engine).map_err(|_| "Maya's list of running work is locked. Restart Maya")?;
    let able = thinker.can_check(&to);
    let reply = if able { Some(thinker.think(&to, &planner::view(text, sections), &planner::shape(sections))) } else { None };
    if thinker.ctl.stopped() {
        return Err("you stopped the model".into());
    }
    let reply = reply.ok_or("the model in use approves wrong answers, so it isn't trusted to plan")?.map_err(|e| match e {
        ThinkError::Unreachable(why) | ThinkError::Refused(why) => why,
            ThinkError::NeedsReview { .. } => "Not sent: it held a password or key.".into(),
    })?;
    planner::parse(&reply, sections)
}

#[derive(Deserialize)]
struct Keep {
    name: String,
}

/// Whether the model's plan for this goal is worth keeping: its result passed the first time.
fn worth_keeping(b: &Board) -> Option<Vec<Part>> {
    let o = planner::origin(b).filter(|o| o.by == "model")?;
    (swarm::answer(b).is_some() && !swarm::unchecked(b) && swarm::refusals(b) == 0).then_some(o.parts)
}

/// Keeps a plan that worked. Only the user does this.
pub(super) fn keep_plan(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: Keep = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let (_, b) = find(app, ctx, id)?;
    let parts = worth_keeping(&b).filter(|_| is_mine(&b, &ctx.user_id));
    let parts = parts.ok_or_else(|| refuse(Status::Conflict, "Only a model's plan whose result passed its check the first time can be kept"))?;
    skills::keep(&ctx.space, &req.name, &parts).map_err(|e| refuse(Status::Conflict, &e))?;
    Ok(view(app, ctx, engine, id, &b))
}

#[derive(Deserialize)]
struct Decide {
    key: String,
    allow: bool,
    /// "It happened": the user looked after a crash and the action did go through.
    #[serde(default)]
    happened: bool,
}

/// The user's yes or no to sending or saving exactly the text they were shown.
pub(super) fn decide(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, step: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: Decide = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    {
        let runs = locked(&app.goals)?;
        if runs.values().any(|r| r.running && r.user_id == ctx.user_id) {
            return Err(refuse(Status::Conflict, "One of your goals is running. Try again when it is done."));
        }
        let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
        if req.allow && !req.happened {
            if ctx.flagged.is_some() {
                return Err(refuse(Status::Forbidden, "This session is flagged, so nothing can be sent or saved"));
            }
            company_ok(app, ctx, &swarm::answer(store.board()).unwrap_or_default())?;
        }
        if req.happened {
            swarm::happened(&mut store, step, &req.key)
        } else {
            swarm::decide(&mut store, step, &req.key, req.allow)
        }
        .map_err(|e| refuse(Status::Conflict, &e))?;
    }
    start(app, ctx, engine, id, &[])?;
    show(app, ctx, engine, id)
}

/// Goals that follow a recipe of their own.
fn create_special(app: &AppState, ctx: &Ctx, text: &str, req: &NewGoal) -> Result<BoardStore, Refusal> {
    let (space, kind, user) = (&ctx.space, ctx.kind.as_str(), &ctx.user_id);
    match (req.kind.as_str(), ctx.kind) {
        ("files", _) => {
            // Opens it once now, so a folder that isn't allowed is refused before anything is planned.
            project_base(app, ctx, &req.root)?;
            let root = if req.root.is_empty() { "drive:my" } else { &req.root };
            recipes::files(space, text, root, then(app, ctx, req)?, kind, user)
        }
        ("learn", AccountKind::Personal) => {
            let learning = style::load(space).learning;
            let minutes = dispatch::time_budget(text).unwrap_or(learning.max_session_minutes);
            recipes::learn(space, text, minutes, &learning.describe(), kind, user)
        }
        ("picture", AccountKind::Office) => recipes::picture(space, text, &req.mode, &req.material, kind, user),
        ("meeting", AccountKind::Office) => recipes::meeting(space, text, &req.material, kind, user),
        ("team", AccountKind::Office) => recipes::shared(&app.org_dir(), text, people(app, &req.people)?, user),
        ("learn", _) => return Err(refuse(Status::Forbidden, "Learning plans are part of the personal space")),
        ("picture" | "meeting" | "team", _) => return Err(refuse(Status::Forbidden, "This is part of the office space")),
        _ => return Err(refuse(Status::BadRequest, "Unknown kind of goal")),
    }
    .map_err(|e| refuse(Status::BadRequest, &e))
}

/// What the user wants done with the answer. It waits for their OK all the same.
fn then(app: &AppState, ctx: &Ctx, req: &NewGoal) -> Result<Option<Then>, Refusal> {
    let bad = |e: &str| Err(refuse(Status::BadRequest, e));
    match (req.post_to.trim(), req.save_as.trim()) {
        ("", "") => Ok(None),
        (channel, "") if ctx.kind != AccountKind::Office => bad(&format!("#{channel} is part of the office space")),
        (channel, "") if !hub::channels(&app.org_dir()).iter().any(|c| c == channel) => bad("There is no such channel"),
        (channel, "") => Ok(Some(Then::Post(channel.into()))),
        ("", path) => {
            let path = if path.contains('.') { path.to_string() } else { format!("{path}.md") };
            let base = project_base(app, ctx, "drive:my")?;
            if !drive::is_text_path(&path) || drive::resolve(&base, &path).is_err() {
                return bad("Give a file name like notes.md");
            }
            Ok(Some(Then::Save(path)))
        }
        _ => bad("Choose to post the answer or to save it, not both"),
    }
}

/// A learning plan asked for in chat or by voice: planned and started at once.
pub(super) fn learn_now(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, text: &str) -> Result<Value, Refusal> {
    if choices(app, ctx, engine).is_empty() {
        return Err(refuse(Status::Unavailable, "No model is loaded"));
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
    let req: Ready = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    company_ok(app, ctx, &req.notes)?;
    // Held while writing, so two people can't write the file at once.
    let runs = locked(&app.goals)?;
    let (space, _) = find(app, ctx, id)?;
    let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
    recipes::give(&mut store, &ctx.user_id, &req.notes).map_err(|e| refuse(Status::Conflict, &e))?;
    drop(runs);
    Ok(view(app, ctx, engine, id, store.board()))
}

#[derive(Deserialize)]
struct PostTo {
    channel: String,
}

/// Posts finished meeting notes to a channel, once. Only the user does this.
pub(super) fn post(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: PostTo = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let runs = locked(&app.goals)?;
    let mut store = BoardStore::open(&ctx.space, id).map_err(|_| not_found())?;
    let b = store.board();
    let (Some(Recipe::Meeting), Some(notes), Some(goal)) = (recipes::of(b), swarm::answer(b), b.goal.as_ref()) else {
        return Err(refuse(Status::Conflict, "There are no finished meeting notes to post"));
    };
    if let Some(channel) = recipes::posted(b) {
        return Err(refuse(Status::Conflict, &format!("Already posted to #{channel}")));
    }
    let text = format_meeting_summary(&goal.text, &notes, &req.channel);
    company_ok(app, ctx, &text)?;
    {
        let _g = app.hub_lock.lock().map_err(|_| internal("hub lock poisoned".into()))?;
        hub::post(&app.org_dir(), &req.channel, "maya", &text).map_err(|e| refuse(Status::BadRequest, &e))?;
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
    let req: StartGoal = if body.is_empty() { StartGoal::default() } else { parse(body).map_err(|e| refuse(Status::BadRequest, &e))? };
    let all = choices(app, ctx, engine);
    if req.placements.values().any(|p| !p.is_empty() && !all.iter().any(|c| &c.0 == p)) {
        return Err(refuse(Status::BadRequest, "No such model to run a step on"));
    }
    launch(app, ctx, engine, id, &req.placements, Start::ByUser)
}

/// Continue after "tried to send a password or key twice": only the person can press it, and the count starts at 0.
pub(super) fn secret_continue(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str) -> Result<Value, Refusal> {
    {
        let runs = locked(&app.goals)?;
        if runs.get(id).is_some_and(|r| r.running) {
            return Err(refuse(Status::Conflict, "This goal is already running"));
        }
        let (space, b) = find(app, ctx, id)?;
        if !is_mine(&b, &ctx.user_id) {
            return Err(refuse(Status::Forbidden, "The person who made this goal continues it"));
        }
        if b.secret_finds.len() >= 2 {
            BoardStore::open(&space, id).and_then(|mut s| s.append(crate::maya::board::Event::SecretCleared).map(drop)).map_err(|e| refuse(Status::Internal, &e))?;
        }
    }
    start(app, ctx, engine, id, &[])?;
    show(app, ctx, engine, id)
}

#[derive(Deserialize)]
struct HeldReq {
    key: String,
    accepted: bool,
}

/// "Send Redacted" or "Cancel" for a text that held a password or key. Only the goal's owner answers.
pub(super) fn held_answer(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, step: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: HeldReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    {
        if locked(&app.goals)?.values().any(|r| r.running && r.user_id == ctx.user_id) {
            return Err(refuse(Status::Conflict, "One of your goals is running. Try again when it is done."));
        }
        let (space, b) = find(app, ctx, id)?;
        if !is_mine(&b, &ctx.user_id) {
            return Err(refuse(Status::Forbidden, "The person who made this goal answers"));
        }
        if req.accepted && ctx.flagged.is_some() {
            return Err(refuse(Status::Forbidden, "This session is flagged, so nothing can be sent or saved"));
        }
        let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
        swarm::answer_held(&mut store, step, &req.key, req.accepted).map_err(|e| refuse(Status::Conflict, &e))?;
    }
    start(app, ctx, engine, id, &[])?;
    show(app, ctx, engine, id)
}

fn launch(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, placements: &BTreeMap<String, String>, how: Start) -> Result<Value, Refusal> {
    let (alone, big) = (how != Start::ByUser, how == Start::BigModel);
    let mut runs = locked(&app.goals)?;
    if runs.values().any(|r| r.running && r.user_id == ctx.user_id) {
        return Err(refuse(Status::Conflict, "One of your goals is already running"));
    }
    // Opened while holding the lock: nobody else is writing this file.
    let (space, b) = find(app, ctx, id)?;
    if !is_mine(&b, &ctx.user_id) {
        return Err(refuse(Status::Forbidden, "The person who made this goal starts it"));
    }
    // Only the person's own Continue (which clears the count first) starts a goal that tried to send a password or key twice.
    if b.secret_finds.len() >= 2 {
        return Err(refuse(Status::Conflict, "Paused: this goal tried to send a password or key twice"));
    }
    let waiting = waits_for(&b);
    if !waiting.is_empty() {
        return Err(refuse(Status::Conflict, &format!("Still waiting for {}", waiting.join(" and "))));
    }
    let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
    let root = swarm::project_root(store.board()).map(str::to_string).or_else(|| recipes::folder(store.board()));
    let base = root.as_ref().map(|root| project_base(app, ctx, root)).transpose()?;
    let mut places = places(app, ctx, engine, store.board(), placements);
    // Only code goals hand a step over, and a goal left with a bigger model keeps that one.
    let system2 = if engine.is_some() && !big && crate::maya::board::system2::is_code(store.board()) { installed_system2(app, ctx).filter(|_| crate::local_model::program().is_some()) } else { None };
    places.system2 = system2.as_ref().map(|(to, _)| to.clone());
    if alone {
        places.mode = RunMode::Offline;
        places.away.clear();
        places.picks.retain(|_, t| trust::key(t).is_some());
        if big {
            places.here.retain(|t| matches!(t, Thinking::ThisComputer { .. }));
            places.picks.clear();
        }
        if places.here.is_empty() {
            return Err(refuse(Status::Unavailable, "There was no model on this computer to run it with"));
        }
    }
    later::remove(&ctx.space, id).map_err(internal)?;
    // A step the user paused stays paused until they resume it.
    let ctl = Arc::new(Control::holding(runs.get(id).map(|r| r.ctl.held()).unwrap_or_default()));
    runs.insert(id.to_string(), GoalRun { user_id: ctx.user_id.clone(), running: true, ctl: ctl.clone(), started: Some(Instant::now()), big, ..GoalRun::default() });
    drop(runs);
    let mut thinker = AppThinker::new(app, ctx, engine, id, base.clone());
    if alone {
        thinker.settings.mode = RunMode::Offline;
    }
    thinker.ctl = ctl.clone();
    thinker.system2 = system2;
    thinker.root = root.unwrap_or_default();
    thinker.title = store.board().goal.as_ref().map(|g| g.text.clone()).unwrap_or_default();
    let limits = if big { Limits::overnight() } else { Limits::default() };
    thinker.lease_time = 2 * limits.time;
    let writer = places.choose("write", Role::Coder, 0, &[]).ok().and_then(|t| trust::key(&t));
    let had_answer = swarm::answer(store.board()).is_some();
    let (goals, id, root, own_space) = (app.goals.clone(), id.to_string(), app.root.clone(), ctx.space.clone());
    std::thread::spawn(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| swarm::run(&mut store, &places, &mut thinker, &ctl, &limits)))
            .unwrap_or_else(|_| Err("The goal stopped unexpectedly".into()));
        let done = outcome == Ok(Outcome::Done);
        // A stop or a pause by the user says nothing about the work.
        let judged = done || matches!(outcome, Ok(Outcome::NeedsYou(_)));
        // A goal with a step that waits for the internet is tried again later; any other end clears the wait.
        let now = i64::try_from(now_unix()).unwrap_or(0);
        let was_waiting = later::load(&own_space).is_ok_and(|all| all.iter().any(|l| l.goal == id && l.wait == later::Wait::Online));
        let kept = match &outcome {
            Ok(Outcome::Waiting(_)) => later::put_online(&own_space, &id, now).and_then(|()| if was_waiting { later::tried_again(&own_space, &id, now) } else { Ok(()) }),
            _ if was_waiting => later::remove(&own_space, &id),
            _ => Ok(()),
        };
        if let Err(e) = kept {
            crate::maya::log::error(&e);
        }
        let mut note = match outcome {
            Ok(Outcome::Done) => String::new(),
            Ok(Outcome::Stopped) => "Stopped. Start it again to carry on.".into(),
            Ok(Outcome::Paused) => "Paused. Press Resume on the paused step to carry on.".into(),
            Ok(Outcome::NeedsYou(why)) => why,
            Ok(Outcome::Waiting(why)) => format!("Waiting for the internet: {why}"),
            Err(e) => {
                crate::maya::log::error(&format!("goal failed: {e}"));
                "Something went wrong while running this goal. See the log.".into()
            }
        };
        if !had_answer && !thinker.flagged.load(Ordering::SeqCst) {
            // What a bigger model made while nobody looked always waits for the user.
            let base = base.as_deref().filter(|_| !big);
            match settle(&mut store, &root, &own_space, writer.as_deref(), base, done) {
                Ok(why) if !why.is_empty() => note = why,
                Ok(_) => {}
                Err(e) => crate::maya::log::error(&format!("trust not saved: {e}")),
            }
        }
        thinker.leases.free(&id);
        // Every use of a saved plan is graded: right the first time, or not.
        let saved = planner::origin(store.board()).filter(|o| o.by == "saved" && !had_answer && judged);
        if let Some(o) = saved {
            let passed = done && swarm::refusals(store.board()) == 0 && !swarm::unchecked(store.board());
            if let Err(e) = skills::record(&own_space, &o.saved, passed) {
                crate::maya::log::error(&format!("a saved plan was not graded: {e}"));
            }
        }
        if let Ok(mut runs) = goals.lock() {
            // A change that arrived after the last step still counts. No more can come: they need this lock.
            if let Err(e) = swarm::take_edits(&mut store, &ctl) {
                crate::maya::log::error(&format!("a change to a goal was not saved: {e}"));
            }
            if let Some(r) = runs.get_mut(&id) {
                if big && !r.discard {
                    if let Err(e) = later::finish(&own_space, &id) {
                        crate::maya::log::error(&e);
                    }
                }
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
    run.ctl.stop();
    Ok(json!({ "ok": true }))
}

/// Pauses, resumes or cancels one step.
pub(super) fn steer(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, step: &str, what: &str, body: &[u8]) -> Result<Value, Refusal> {
    let (_, b) = find(app, ctx, id)?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    if !is_mine(&b, &ctx.user_id) {
        return Err(refuse(Status::Forbidden, "The person who made this goal does this"));
    }
    if task.status == TaskStatus::Verified {
        return Err(refuse(Status::Conflict, "This step is already done"));
    }
    let running = {
        let runs = locked(&app.goals)?;
        let run = runs.get(id).ok_or_else(|| refuse(Status::Conflict, "This goal isn't running"))?;
        match what {
            "resume" => run.ctl.release(step),
            "pause" if run.running => run.ctl.hold(step),
            "cancel" if run.running => run.ctl.cancel(step),
            "pause" | "cancel" => return Err(refuse(Status::Conflict, "This goal isn't running")),
            _ => return Err(refuse(Status::NotFound, "No such page")),
        }
        run.running
    };
    if what == "resume" && !running {
        start(app, ctx, engine, id, body)?;
    }
    show(app, ctx, engine, id)
}

/// What one step made, for the person whose step it is.
pub(super) fn result(app: &AppState, ctx: &Ctx, id: &str, step: &str) -> Result<Value, Refusal> {
    let (_, b) = find(app, ctx, id)?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    if !may_see_sent(ctx, &b, task) {
        return Err(refuse(Status::Forbidden, "This part belongs to someone else"));
    }
    let made = swarm::output(&b, step).ok_or_else(|| refuse(Status::NotFound, "This step has no result yet"))?;
    Ok(json!({ "text": made.text, "version": made.version, "can_edit": swarm::editable(&b, step).is_some() }))
}

#[derive(Deserialize)]
struct EditStep {
    text: String,
    version: u32,
}

/// The user's own version of a step's result. A running goal takes it in at once: the steps that
/// used the old one start again.
pub(super) fn edit(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, step: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: EditStep = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.text.chars().count() > MAX_MATERIAL_CHARS {
        return Err(refuse(Status::BadRequest, "The text is too long"));
    }
    company_ok(app, ctx, &req.text)?;
    // Held to the end: the goal can't start or finish in between.
    let runs = locked(&app.goals)?;
    let (space, b) = find(app, ctx, id)?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    if !may_see_sent(ctx, &b, task) {
        return Err(refuse(Status::Forbidden, "This part belongs to someone else"));
    }
    if swarm::is_applied(&b) {
        return Err(refuse(Status::Conflict, "This change is in your file. Undo it first."));
    }
    if let Some(run) = runs.get(id).filter(|r| r.running) {
        let now = swarm::editable(&b, step).map(|n| n.version);
        if now != Some(req.version) || req.text.trim().is_empty() {
            return Err(refuse(Status::Conflict, "This changed since you opened it, or the text is empty. Open it again first."));
        }
        let mut touches = swarm::after(&b, step);
        touches.push(step.to_string());
        run.ctl.edit(HumanEdit { step: step.into(), text: req.text, version: req.version, touches });
    } else {
        let mut store = BoardStore::open(&space, id).map_err(|_| not_found())?;
        swarm::edit(&mut store, step, &req.text, req.version).map_err(|e| refuse(Status::Conflict, &e))?;
    }
    drop(runs);
    show(app, ctx, engine, id)
}

/// How long one page may listen before it asks again.
const LISTEN: Duration = Duration::from_secs(10 * 60);

/// Sends the goal as it changes, until it stops running.
pub(super) fn live<W: Write>(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, w: &mut W) -> Result<(), String> {
    if let Err(r) = find(app, ctx, id) {
        return respond(w, Err(r));
    }
    sse_start(w)?;
    let (began, mut last, mut sent) = (Instant::now(), String::new(), Instant::now());
    loop {
        // Cancelled goals are removed, and someone who signed out sees nothing more.
        let Ok(v) = show(app, ctx, engine, id) else { return Ok(()) };
        if lock(&app.sessions)?.get_mut(&ctx.token, Instant::now()).is_none() {
            return Ok(());
        }
        let now = v.to_string();
        let there = if now != last {
            (last, sent) = (now, Instant::now());
            sse(w, &v)
        } else if sent.elapsed() > Duration::from_secs(10) {
            sent = Instant::now();
            sse_keepalive(w)
        } else {
            true
        };
        if !there || v["state"] != "running" || began.elapsed() > LISTEN {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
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
        return Err(refuse(Status::Forbidden, "The person who made this goal cancels it"));
    }
    if swarm::answer(&b).is_some() {
        return Err(refuse(Status::Conflict, "This goal is finished, so there is nothing to cancel"));
    }
    if let Some(run) = runs.get_mut(id).filter(|r| r.running) {
        run.discard = true;
        run.ctl.stop();
    } else {
        runs.remove(id);
        remove(&space, id);
    }
    later::remove(&ctx.space, id).map_err(internal)?;
    Ok(json!({ "ok": true }))
}

// ---------- office code goals that run while nobody is there ----------

/// Only a fix that the user's tests can judge: there is nobody to ask.
fn can_run_alone(ctx: &Ctx, b: &Board) -> bool {
    ctx.kind == AccountKind::Office && is_mine(b, &ctx.user_id) && swarm::project_root(b).is_some() && !swarm::tests_of(b).is_empty() && swarm::answer(b).is_none()
}

/// Any goal of one's own that isn't finished. It thinks on this computer only, and what it makes
/// waits for the user.
fn can_leave(app: &AppState, ctx: &Ctx, b: &Board) -> bool {
    may_change_models(app, ctx).is_ok() && is_mine(b, &ctx.user_id) && waits_for(b).is_empty() && swarm::answer(b).is_none()
}

#[derive(Deserialize)]
struct RunLater {
    /// Minutes after midnight; as soon as possible when missing.
    #[serde(default)]
    at: Option<u16>,
    /// The bigger model to leave it with.
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    off: bool,
}

pub(super) fn run_later(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    let req: RunLater = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let (_, b) = find(app, ctx, id)?;
    if req.off {
        later::remove(&ctx.space, id).map_err(internal)?;
        return Ok(view(app, ctx, engine, id, &b));
    }
    if ctx.flagged.is_some() {
        return Err(refuse(Status::Forbidden, "This session is flagged, so nothing can be left to run by itself"));
    }
    match &req.model {
        Some(model) => {
            may_change_models(app, ctx)?;
            if !can_leave(app, ctx, &b) {
                return Err(refuse(Status::Conflict, "Only an unfinished goal of your own can be left with a bigger model"));
            }
            find_model(app, model)?;
        }
        None if !can_run_alone(ctx, &b) => {
            return Err(refuse(Status::Conflict, "Only an office code goal with a project folder and tests can run without you"));
        }
        None => {}
    }
    if req.at.is_some_and(|m| m >= 1_440) {
        return Err(refuse(Status::BadRequest, "No such time"));
    }
    if locked(&app.goals)?.get(id).is_some_and(|r| r.running) {
        return Err(refuse(Status::Conflict, "This goal is already running"));
    }
    let now = i64::try_from(now_unix()).unwrap_or(0);
    later::put(&ctx.space, id, later::next(req.at, now, utc_offset()), req.model).map_err(|e| refuse(Status::Conflict, &e))?;
    Ok(view(app, ctx, engine, id, &b))
}

/// Once the goal it was loaded for has ended, the bigger model makes way for the one used before.
fn put_model_back(app: &AppState, engine: &Engine) {
    let Ok(mut big) = app.big.lock() else { return };
    let Some(run) = big.as_ref() else { return };
    // A lock that can't be read counts as running: the model stays.
    if app.goals.lock().map_or(true, |r| r.get(&run.goal).is_some_and(|r| r.running)) {
        return;
    }
    let Ok(mut st) = acquire_engine(&app.engine_queue, Some(&app.waiting), engine, |_| true) else { return };
    match &run.back {
        Back::Same => {}
        Back::Earlier(dir, id) => {
            // Its own message is in the log; the big model then stays in use.
            let _ = switch_held(app, &mut st, dir, id);
        }
        Back::Nothing => app.free_memory(&mut st),
    }
    app.engine_queue.keep_for(None);
    *big = None;
}

/// Loads the goal's bigger model, keeps it for that goal, and starts the goal.
fn start_big(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, goal: &str, model: &str) -> Result<Value, Refusal> {
    let (_, b) = find(app, ctx, goal)?;
    may_change_models(app, ctx)?;
    if !can_leave(app, ctx, &b) {
        return Err(refuse(Status::Conflict, "It can't run without you any more"));
    }
    company_ok(app, ctx, &all_text(&b))?;
    let dir = find_model(app, model)?;
    let engine = engine.ok_or_else(|| refuse(Status::Unavailable, "No model is loaded"))?;
    {
        let mut big = locked(&app.big)?;
        let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), engine, |_| true).map_err(internal)?;
        if locked(&app.goals)?.values().any(|r| r.running) {
            return Err(refuse(Status::Conflict, "Another goal started running while waiting for the model"));
        }
        let same = st.has_model() && models::same_folder(st.model_dir(), &dir);
        let back = match (same, st.has_model()) {
            (true, _) => Back::Same,
            (_, true) => Back::Earlier(st.model_dir().to_path_buf(), st.model_id.clone()),
            _ => Back::Nothing,
        };
        if !same {
            switch_held(app, &mut st, &dir, model).map_err(|r| or_online(r, app.offline.is_on(), b.contexts.values().any(|n| n.confidential)))?;
        }
        app.engine_queue.keep_for(Some(goal.to_string()));
        *big = Some(BigRun { goal: goal.to_string(), back });
    }
    let started = launch(app, ctx, Some(engine), goal, &BTreeMap::new(), Start::BigModel);
    if started.is_err() {
        put_model_back(app, engine);
    }
    started
}

/// Starts each account's next waiting goal, one at a time per person. Whoever set it may be
/// signed out, so the company's rules are asked again for this moment.
pub(super) fn run_due(app: &AppState, engine: Option<&Engine>) {
    if let Some(engine) = engine {
        put_model_back(app, engine);
    }
    app.sync_accounts_from_disk();
    let people: Vec<(String, String, AccountKind)> =
        app.accounts.lock().map(|a| a.accounts.iter().map(|a| (a.id.clone(), a.name.clone(), a.kind)).collect()).unwrap_or_default();
    let now = i64::try_from(now_unix()).unwrap_or(0);
    for (user_id, name, kind) in people {
        // A big model has one goal at a time, and nothing else runs beside it.
        if app.engine_queue.open_to(None).is_err() {
            return;
        }
        let space = space_dir(&app.root, kind, &user_id);
        let next = later::due(&space, now).unwrap_or_else(|e| {
            crate::maya::log::error(&e);
            None
        });
        // Goals waiting for the internet come next, and never while the Offline Lock is on.
        let next = next.or_else(|| {
            if app.offline.is_on() {
                return None;
            }
            later::due_online(&space, now).unwrap_or_else(|e| {
                crate::maya::log::error(&e);
                None
            })
        });
        let Some(next) = next else { continue };
        // Changing the model would end other people's running goals, so a big one waits for all of them.
        if app.goals.lock().is_ok_and(|r| r.values().any(|r| r.running && (next.model.is_some() || r.user_id == user_id))) {
            continue;
        }
        let ctx = Ctx { token: String::new(), user_id, kind, name, flagged: None, space };
        let started = match &next.model {
            Some(model) => start_big(app, &ctx, engine, &next.goal, model),
            None => start_alone(app, &ctx, engine, &next.goal),
        };
        if let Err(r) = started {
            let why = r.body["error"].as_str().unwrap_or("It couldn't start");
            if let Err(e) = later::fail(&ctx.space, &next.goal, why) {
                crate::maya::log::error(&e);
            }
        }
    }
}

/// The goal's own words and everything attached to it, for the company's rules.
fn all_text(b: &Board) -> String {
    let mut text = b.goal.as_ref().map(|g| g.text.clone()).unwrap_or_default();
    for n in b.contexts.values().filter(|n| matches!(n.kind, ContextKind::Symbol | ContextKind::ToolOutput | ContextKind::DocSection)) {
        text.push('\n');
        text.push_str(&n.text);
    }
    text
}

fn start_alone(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str) -> Result<Value, Refusal> {
    let (_, b) = find(app, ctx, id)?;
    if !can_run_alone(ctx, &b) {
        return Err(refuse(Status::Conflict, "It can't run without you any more"));
    }
    company_ok(app, ctx, &all_text(&b))?;
    launch(app, ctx, engine, id, &BTreeMap::new(), Start::Alone)
}

// ---------- earned trust ----------

/// The check test that is running, or why the last one ended.
#[derive(Default)]
pub(super) struct CheckTest {
    running: bool,
    note: String,
}

/// The model on this computer that writes code for this account.
fn own_coder(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Option<(String, Thinking)> {
    let all = choices(app, ctx, engine);
    let here = |c: &&(String, String, Thinking)| trust::key(&c.2).is_some();
    let picked = agent_picks(app, ctx).get("coder").and_then(|id| all.iter().find(|c| &c.0 == id)).filter(here);
    let (_, name, to) = picked.or_else(|| all.iter().find(here))?;
    let model = match to {
        Thinking::ThisComputer { model } => format!("{model}, on this computer"),
        _ => name.clone(),
    };
    Some((model, to.clone()))
}

pub(super) fn trust_view(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Value {
    let coder = own_coder(app, ctx, engine);
    let key = coder.as_ref().and_then(|(_, to)| trust::key(to)).unwrap_or_default();
    let t = trust::load(&ctx.space);
    let (testing, note) = app.check_test.lock().map(|c| (c.running, c.note.clone())).unwrap_or_default();
    json!({
        "model": coder.map(|c| c.0),
        "runs": t.runs.get(&key).copied().unwrap_or(0),
        "needed": trust::RUNS,
        "test": trust::bench(&app.root, &key).map(|b| json!({ "caught": b.caught, "false_alarms": b.false_alarms, "passed": b.passed() })),
        "testing": testing,
        "note": note,
        "earned": trust::earned(&app.root, &ctx.space, &key),
        "apply": t.apply,
        "can_test": may_change_models(app, ctx).is_ok(),
    })
}

#[derive(Deserialize)]
struct SetTrust {
    apply: bool,
}

pub(super) fn set_trust(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, body: &[u8]) -> Result<Value, Refusal> {
    let req: SetTrust = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let earned = own_coder(app, ctx, engine).and_then(|(_, to)| trust::key(&to)).is_some_and(|k| trust::earned(&app.root, &ctx.space, &k));
    if req.apply && !earned {
        return Err(refuse(Status::Conflict, "This model hasn't earned your trust yet"));
    }
    trust::set_apply(&ctx.space, req.apply).map_err(internal)?;
    Ok(trust_view(app, ctx, engine))
}

/// Gives the model the check test. Other work gets its turn between the questions.
pub(super) fn test_model(app: &AppState, ctx: &Ctx, engine: Option<&Engine>) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let coder = own_coder(app, ctx, engine).and_then(|(_, to)| Some((trust::key(&to)?, to)));
    let (key, to) = coder.ok_or_else(|| refuse(Status::Unavailable, "This needs a model on this computer"))?;
    {
        let mut t = locked(&app.check_test)?;
        if t.running {
            return Err(refuse(Status::Conflict, "The check test is already running"));
        }
        *t = CheckTest { running: true, note: String::new() };
    }
    let mut thinker = AppThinker::new(app, ctx, engine, "", None);
    // The test stays on this computer, also when goals are set to run online.
    thinker.settings.mode = RunMode::Offline;
    let (state, root) = (app.check_test.clone(), app.root.clone());
    std::thread::spawn(move || {
        let run = || {
            let r = review_bench::grade_all(&mut Examinee { thinker, to }, "plain", "")?;
            trust::save_bench(&root, &key, trust::Bench { caught: r.catch_rate(), false_alarms: r.false_alarm_rate() })
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|_| Err("It stopped unexpectedly".into()));
        if let Ok(mut t) = state.lock() {
            *t = CheckTest { running: false, note: res.err().map(|e| format!("The test didn't finish: {e}")).unwrap_or_default() };
        }
    });
    Ok(trust_view(app, ctx, engine))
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
            let working: Vec<&TaskNode> = b.tasks.values().filter(|t| t.status == TaskStatus::Running).collect();
            let step = working.first();
            let actual = step.and_then(|t| t.actual.as_ref());
            let place = actual.map(|p| place_name(app, ctx, p, !swarm::tests_of(&b).is_empty()).0);
            let group = if actual.is_some_and(|p| matches!(p, Thinking::Online { .. } | Thinking::MyServer { .. })) { "online" } else { "here" };
            Some(json!({
                "id": id,
                "text": b.goal.as_ref()?.text.chars().take(100).collect::<String>(),
                "agent": step.and_then(|t| t.role).map(|r| if working.len() > 1 { format!("{} {r:?} agents", working.len()) } else { format!("{r:?}") }),
                "place": place,
                "group": group,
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

fn runs_big(app: &AppState, id: &str) -> bool {
    app.goals.lock().is_ok_and(|r| r.get(id).is_some_and(|r| r.big))
}

fn seconds(app: &AppState, id: &str) -> u64 {
    let runs = app.goals.lock().ok();
    runs.and_then(|r| r.get(id)?.started.map(|s| s.elapsed().as_secs())).unwrap_or(0)
}

/// When this goal starts by itself, or why it couldn't.
fn waiting(ctx: &Ctx, id: &str) -> Option<Value> {
    let l = later::load(&ctx.space).ok()?.into_iter().find(|l| l.goal == id)?;
    (!l.ready).then(|| json!({ "at": later::clock(l.at, utc_offset()), "problem": l.problem, "model": l.model }))
}

/// Goals that ran on a bigger model and weren't opened since.
pub(super) fn ready_goals(ctx: &Ctx) -> usize {
    later::load(&ctx.space).map_or(0, |all| all.iter().filter(|l| l.ready).count())
}

fn state(running: bool, b: &Board) -> &'static str {
    if running {
        "running"
    } else if swarm::asked(b).is_some() {
        "waiting for your OK"
    } else if swarm::answer(b).is_some() {
        if swarm::unchecked(b) { "not checked" } else { "done" }
    } else if b.tasks.values().any(|t| t.status == TaskStatus::Failed) || b.held.values().any(|h| h.answer.is_none()) {
        "needs you"
    } else if !waits_for(b).is_empty() {
        "waiting"
    } else if b.tasks.values().all(|t| t.status == TaskStatus::Pending) {
        "planned"
    } else {
        "stopped"
    }
}

/// Where a goal is right now, for the side panel: on this computer, online, waiting for the internet, or
/// needing a look. Empty for the rest.
fn group(running: bool, b: &Board, waits_online: bool) -> &'static str {
    if swarm::asked(b).is_some() || b.held.values().any(|h| h.answer.is_none()) {
        "review"
    } else if waits_online {
        "internet"
    } else if running {
        let online = b.tasks.values().any(|t| t.status == TaskStatus::Running && crate::maya::board::run::leaves(t.actual.as_ref().unwrap_or(&t.planned)));
        if online { "online" } else { "here" }
    } else {
        ""
    }
}

fn saved_name(ctx: &Ctx, o: &Origin) -> Option<String> {
    skills::load(&ctx.space).ok()?.into_iter().find(|s| s.id == o.saved).map(|s| s.name)
}

/// What agents and the user did with tools, newest first.
fn journal(b: &Board) -> Vec<Value> {
    let role = |id: &str| b.workers.get(id).map(|w| format!("{:?}", w.role));
    let line = |(at, a): &(u64, crate::maya::board::Action)| json!({ "at": at, "who": role(&a.worker), "tool": a.tool, "target": a.target, "decision": a.decision, "detail": a.detail });
    b.actions.iter().rev().take(40).map(line).collect()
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
    view_as(app, ctx, engine, id, b, running_and_note(app, id))
}

fn view_as(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str, b: &Board, (running, note): (bool, String)) -> Value {
    let places = places(app, ctx, engine, b, &BTreeMap::new()).for_goal(b);
    let ctl = app.goals.lock().ok().and_then(|r| r.get(id).map(|r| r.ctl.clone())).unwrap_or_default();
    let locked_file = b.actions.iter().rev().find(|(_, a)| a.tool == Tool::LockFile && a.decision == Decision::Allowed && app.leases.holds(id)).map(|(_, a)| a.target.as_str());
    let input = |n: &&ContextNode| n.source == swarm::ATTACHED || n.kind == ContextKind::Symbol;
    let attached: usize = b.contexts.values().filter(input).map(|n| n.tokens).sum();
    // The most the steps still to run could cost, without retries.
    let mut estimate = 0.0f32;
    let tests = swarm::tests_of(b).len();
    let recipe = recipes::of(b);
    let asked = asked_youtube(b);
    let low = note.starts_with(crate::local_model::LOW_MEMORY);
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
            let no_model = t.id == VIDEOS || role == Role::Action || (role == Role::Auditor && (tests > 0 || matches!(recipe, Some(Recipe::Learn { .. }))));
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
            let own = may_see_sent(ctx, b, t);
            let at_work = running && t.status == TaskStatus::Running;
            json!({
                "id": t.id,
                "goal": t.goal,
                "paused": ctl.is_held(&t.id) && t.status != TaskStatus::Verified,
                "file": locked_file.filter(|_| t.id == "write"),
                "version": swarm::output(b, &t.id).filter(|_| own).map(|n| n.version),
                "live": ctl.progress(&t.id).filter(|_| at_work && own).map(|p| json!({ "seconds": p.seconds, "quiet": p.quiet, "words": p.words, "tail": p.tail })),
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
            Some(Recipe::Files { .. }) => "files",
            Some(Recipe::Learn { .. }) => "learn",
            Some(Recipe::Picture { .. }) => "picture",
            Some(Recipe::Meeting) => "meeting",
            Some(Recipe::Shared { .. }) => "team",
            Some(Recipe::Agents) => "agents",
            Some(Recipe::CodeFix { .. }) => "code_fix",
            Some(Recipe::Doc) => "doc",
        },
        "mine": is_mine(b, &ctx.user_id),
        // Exactly what an OK would send or save.
        "ask": swarm::asked(b).filter(|_| !running && is_mine(b, &ctx.user_id)).map(|a| json!({ "step": a.task, "key": a.key, "tool": a.tool, "target": a.target, "detail": a.detail, "review": a.decision == Decision::NeedsReview, "confidential": b.contexts.values().any(|n| n.confidential && n.kind == ContextKind::DocSection) })),
        "sent": swarm::output(b, "send").map(|n| n.text.as_str()),
        "planned": planner::origin(b).map(|o| json!({
            "by": o.by,
            "why": o.why,
            "name": saved_name(ctx, &o),
            "can_keep": worth_keeping(b).is_some_and(|p| is_mine(b, &ctx.user_id) && !skills::load(&ctx.space).is_ok_and(|all| all.iter().any(|s| s.parts == p))),
        })),
        "teams": teams,
        "manner": if teams.is_empty() { "" } else { recipes::manner(b) },
        "plan": learning_plan(b),
        "picture": picture,
        "posted_to": recipes::posted(b),
        // A checker that saw only some of the original can't vouch for the rest.
        "partly_read": answer.is_some() && read_by_check < b.contexts.values().filter(pages).count(),
        "text": b.goal.as_ref().map(|g| g.text.as_str()),
        "state": match state(running, b) {
            "stopped" | "planned" if b.tasks.values().any(|t| t.status == TaskStatus::Pending && ctl.is_held(&t.id)) => "paused",
            s => s,
        },
        "log": if is_mine(b, &ctx.user_id) { journal(b) } else { Vec::new() },
        // As in a refused model switch. It stopped here because the work could not go online either.
        "reason": low.then_some("low_memory"),
        "online": low.then_some(false),
        "note": note,
        "notes": b.contexts.values().filter(input).count(),
        "change": swarm::answer(b).and_then(|_| swarm::change(b)).map(|c| json!({ "path": c.path, "old": c.old, "new": c.new, "applied": swarm::is_applied(b), "by_itself": swarm::applied_itself(b) })),
        "secret_paused": !running && b.secret_finds.len() >= 2,
        "held": b.held.iter().filter(|(_, h)| h.answer.is_none() && is_mine(b, &ctx.user_id)).map(|(step, h)| json!({ "step": step, "key": h.key, "preview": h.preview, "to": h.to, "kinds": h.kinds })).collect::<Vec<_>>(),
        "can_run_alone": !running && can_run_alone(ctx, b),
        "can_leave": !running && can_leave(app, ctx, b),
        "later": waiting(ctx, id),
        "steps": steps,
        "answer": answer.as_deref().map(words),
        "draft": draft.map(words),
        "places": choices(app, ctx, engine).into_iter().map(|(id, name, _)| json!({ "id": id, "name": name })).collect::<Vec<_>>(),
        "estimate_cents": estimate,
        "spent_cents": spend::goal_total(&keys_dir(app, ctx), id).unwrap_or_default(),
        "cap_cents": spend::load_caps(&keys_dir(app, ctx)).ok().and_then(|c| c.per_goal_cents),
        "all_notes": notes.len(),
        "all_tokens": notes.iter().map(|n| n.tokens).sum::<usize>(),
        "seconds": running.then(|| seconds(app, id)),
        "limit_seconds": if running && runs_big(app, id) { Limits::overnight() } else { Limits::default() }.time.as_secs(),
        "tests_passed": if swarm::answer(b).is_some() { tests } else { 0 },
        // A model agreeing with itself is weak proof, and the page says so.
        "same_model_check": swarm::answer(b).is_some()
            && b.tasks.get("write").and_then(|t| t.actual.as_ref()) == b.tasks.get("check").and_then(|t| t.actual.as_ref()),
    })
}

pub(super) fn show(app: &AppState, ctx: &Ctx, engine: Option<&Engine>, id: &str) -> Result<Value, Refusal> {
    // Asked before the board is read: a goal that ends in between then still shows as running,
    // and the page asks again. The other way round it would show an old board as the end.
    let now = running_and_note(app, id);
    let (_, board) = find(app, ctx, id)?;
    if !now.0 {
        later::seen(&ctx.space, id).map_err(internal)?;
    }
    Ok(view_as(app, ctx, engine, id, &board, now))
}

pub(super) fn list(app: &AppState, ctx: &Ctx) -> Value {
    let ready: Vec<String> = later::load(&ctx.space).unwrap_or_default().into_iter().filter(|l| l.ready).map(|l| l.goal).collect();
    let online_waits: Vec<String> = later::load(&ctx.space).unwrap_or_default().into_iter().filter(|l| l.wait == later::Wait::Online).map(|l| l.goal).collect();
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
            let running = running_and_note(app, &id).0; // before the board, as in `show`
            let b = BoardStore::read(space, &id).ok().filter(|b| *space == ctx.space || takes_part(b, &ctx.user_id))?;
            let g = b.goal.as_ref()?;
            let text: String = g.text.chars().take(100).collect();
            Some((g.unix_time, json!({ "id": id, "text": text, "state": state(running, &b),
                "later": waiting(ctx, &id),
                "group": group(running, &b, online_waits.contains(&id)),
                "ready": ready.contains(&id),
                "to_apply": swarm::answer(&b).is_some() && swarm::change(&b).is_some() && !swarm::is_touched(&b) })))
        })
        .collect();
    goals.sort_by_key(|(t, _)| std::cmp::Reverse(*t));
    let plans: Vec<Value> = skills::load(&ctx.space)
        .unwrap_or_default()
        .into_iter()
        .map(|s| json!({ "id": s.id, "name": s.name, "used": s.used, "passed": s.passed, "steps": s.parts.iter().map(|p| p.what.as_str()).collect::<Vec<_>>() }))
        .collect();
    json!({ "goals": goals.into_iter().take(30).map(|(_, v)| v).collect::<Vec<_>>(), "plans": plans })
}

/// "What was sent": rebuilt from the notes the step read, and shown only if it matches the egress log.
pub(super) fn sent(app: &AppState, ctx: &Ctx, id: &str, step: &str) -> Result<Value, Refusal> {
    let (_, b) = find(app, ctx, id)?;
    let task = b.tasks.get(step).ok_or_else(not_found)?;
    if !may_see_sent(ctx, &b, task) {
        return Err(refuse(Status::Forbidden, "This part belongs to someone else"));
    }
    let asked = asked_youtube(&b);
    if step == VIDEOS && !asked.is_empty() {
        return Ok(json!({ "text": format!("Searches sent to YouTube:\n{}", asked.join("\n")) }));
    }
    let Some(to @ (Thinking::MyServer { model, .. } | Thinking::Online { model, .. })) = &task.actual else {
        return Err(refuse(Status::NotFound, "This step stayed on this computer"));
    };
    let nodes: Vec<ContextNode> = task.read.iter().filter_map(|n| b.contexts.get(n).cloned()).collect();
    let rebuilt = View { task: step.into(), objective: task.goal.clone(), nodes, constraints: Vec::new(), left_out: 0 };
    let env = envelope(&rebuilt, swarm::shape_at(&b, step, to), &private_terms(app, ctx).map_err(internal)?).map_err(internal)?;
    let body = online::request_body(model, ONLINE_MAX_TOKENS, &env.payload);
    let hash = crate::convert::sha256_digest(body.as_bytes());
    if !gateway::read_egress(&ctx.space, 500).iter().any(|e| e.allowed && e.sha256 == hash) {
        return Err(refuse(Status::Conflict, "What was sent can't be rebuilt exactly, for example because the company's private terms changed since"));
    }
    Ok(json!({ "text": env.payload }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_goals_step_reaches_the_big_model_and_the_small_one_answers_after_it() {
        let (app, engine, packs) = super::super::tests::two_models("goal_big");
        let ctx = Ctx { token: String::new(), user_id: "u".into(), kind: AccountKind::Personal, name: "u".into(), flagged: None, space: app.root.join("u") };
        let mut thinker = AppThinker::new(&app, &ctx, Some(&engine), "g1", None);
        let at = |m: &str| Thinking::ThisComputer { model: m.into() };
        thinker.system2 = Some((at("second"), packs.join("second")));
        let ask = |t: &AppThinker, m: &str| t.ask_here("write", &at(m), "s", "u", 4);
        assert!(ask(&thinker, "second").is_ok());
        assert!(engine.lock().unwrap().engine().is_err(), "its memory is free again");
        assert!(ask(&thinker, "first").is_ok(), "the one in use answers next");
        assert!(ask(&thinker, "third").is_err(), "no other model is loaded for a goal");
        // A big model that can't start: no paths in the words.
        thinker.system2 = Some((at("second"), packs.join("missing")));
        assert!(matches!(ask(&thinker, "second"), Err(ThinkError::Refused(w)) if w.contains("couldn't start") && !w.contains("missing")));
        // Kept for another goal: it waits its turn like everyone else, and the model stays as it is.
        ask(&thinker, "first").unwrap();
        app.engine_queue.keep_for(Some("g2".into()));
        assert!(matches!(ask(&thinker, "second"), Err(ThinkError::Refused(w)) if w == BIG_MODEL_BUSY));
        assert!(engine.lock().unwrap().engine().is_ok());
        let _ = std::fs::remove_dir_all(&app.root);
    }
}

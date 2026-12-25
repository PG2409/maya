//! Maya App: one local web app. Sign-in decides the space (office or personal). Every request is
//! checked on the server against the session, the model plan in `provider_router` and, in the
//! office, the Vak rules; the UI only shows what the server allows.

use crate::maya::board::extract::RoutingEnvelope;
use crate::maya::board::Thinking;
use crate::maya::keys::{self, KeyInfo, ProviderKind};
use crate::maya::models;
use crate::maya::online::{self, SendError};
use crate::maya::run_mode::{self, RunMode, RunSettings};
pub mod connect;
mod goals;

use crate::maya::accounts::{space_dir, Account, AccountKind, AccountStore, Sessions};
use crate::maya::crypto::{hex, random_bytes};
use crate::maya::download::{self, Downloads, Offer};
use crate::maya::gateway::{self, EgressEntry};
use crate::maya::graph1::code_team::{run_code_team, CodeChecks, CodeTeamOptions, NoChecks, PythonChecks};
use crate::maya::graph1::reputation::Leaderboard;
use crate::maya::graph1::run::{run_graph1, Graph1RunOptions};
use crate::local_model::Seen;
use crate::maya::graph1::{Agent, EngineAgent};
use crate::maya::harness::hooks::{HookSpec, HookedAgent};
use crate::maya::harness::{library::Selection, subagent, Runtime};
use crate::maya::jobs::{self, Intent, JobKind, JobStatus, Jobs};
use crate::maya::taste::{Length, Taste};
use crate::maya::provider_router::{self, Plan, Provider, Task};
use crate::maya::agents;
use crate::maya::setup::{self, Setup};
use crate::maya::style::{self, LearningProfile, UserStyleProfile};
use crate::maya::voice::{check_wav, Voice};
use crate::maya::passkey::{self, Challenges, Purpose};
use crate::maya::otp::{self, Mail, Otp, OtpError};
use crate::maya::{advice, computer, control, drive, grants, hub, neel, omni, screen, scrub, spend, vak};
use crate::server::{OpenAiChatMessage, TefqServerState};
use crate::tefq_engine::TefqGenerateConfig;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const INDEX_HTML: &str = include_str!("../../ui/index.html");
const INIT_JS: &str = include_str!("../../ui/init.js");
const APP_JS: &str = include_str!("../../ui/app.js");
const APP_CSS: &str = include_str!("../../ui/app.css");
const VOICE_WORKLET_JS: &str = include_str!("../../ui/voice-worklet.js");
const HISTORY_MESSAGES: usize = 40;
/// Old messages leave the prompt this many at a time, so between two cuts the start of the prompt
/// stays the same and the model reads only what is new.
const HISTORY_STEP: usize = 8;
const MAX_MESSAGE_CHARS: usize = 8_000;
const MAX_TASK_CHARS: usize = 4_000;
/// OLMoE has a 4k-token context: larger inputs would be cut off mid-document.
const MAX_CODE_BYTES: usize = 8_000;
const MAX_DOC_CHARS: usize = 12_000;
/// Tokens (prompt + answer) assumed until a model says how many it reads. About 3 characters per
/// token is a safe estimate for English and code.
const CONTEXT_TOKENS: usize = 4096;
const CHARS_PER_TOKEN: usize = 3;
const CHAT_MAX_TOKENS: usize = 1200;
const ONLINE_MAX_TOKENS: u32 = 2048;
const VOICE_MAX_TOKENS: usize = 160;
const DOC_CHARS_IN_CHAT: usize = 4_500;
/// Most characters of a PDF/Word/Excel file read for chat; a promoted reader sub-agent can use them all.
const DOC_READ_CHARS: usize = 36_000;
/// Where the reader's notes go in the system prompt once the engine is free to write them.
const DIGEST_SLOT: &str = "\u{1}reader-notes\u{1}";
/// Who the model is and what it cannot do: without this a small local model invents file
/// contents and expands "LLM" as a law degree.
const IDENTITY: &str = "You are Maya, a private assistant running as a local language model (an LLM, a large language model) on the user's own laptop. \
Answer clearly, concisely, and directly using the conversation, any file provided, and any screen text or screenshot provided. \
Never tell the user to repeat a prompt back to you (never write `Say: \"...\"`). \
Never pretend or claim that you opened an app, searched the browser/Chrome, drafted an email, or sent a WhatsApp message unless this conversation explicitly shows the completed action result. \
If the user asks for both an explanation/summary and an action (like sending a message), give the helpful answer/summary first, then state in one short sentence what still needs to be done as a separate action (or ask for approval if needed). \
If you are asked about a file, page, or fact you were not given, or you are not sure, say so in one sentence instead of guessing. \
Never invent what a document says. Finish every answer: a short complete answer is better than a long unfinished one.";
const CONFIDENTIAL_DOWNLOAD: &str = "This file is confidential: you can view it in Maya, but it cannot be downloaded";
const CONFIDENTIAL_EDIT: &str = "This file is confidential: you can view it, but not edit it. An administrator can mark it not confidential";
/// Emotion concepts the agent roles steer (roles.rs); steering is on only if one is verified.
const AGENT_CONCEPTS: [&str; 3] = ["calm", "care", "vigilance"];
const IRREVERSIBLE_WORDS: [&str; 6] = ["delete", "drop table", "rm -rf", "wipe", "force push", "migrate"];

pub(crate) type Engine = Arc<Mutex<TefqServerState>>;

pub struct AppState {
    root: PathBuf,
    accounts: Mutex<AccountStore>,
    accounts_mtime: Mutex<Option<std::time::SystemTime>>,
    sessions: Arc<Mutex<Sessions>>,
    goals: goals::GoalRuns,
    /// How each key or server has been answering.
    health: goals::Health,
    checkers: goals::Checkers,
    check_test: Arc<Mutex<goals::CheckTest>>,
    /// How often everything was stopped with Ctrl+Alt+Esc: an answer that started before ends.
    halts: std::sync::atomic::AtomicU64,
    /// Models asked for a plan or for tests before there is a goal, and by whom.
    asking: Mutex<Vec<(String, std::sync::Weak<crate::maya::supervise::Control>)>>,
    /// Project files that running goals are changing.
    leases: crate::maya::supervise::Leases,
    /// Computer tasks a person took over, by session, so "continue" can pick them up.
    paused: Mutex<std::collections::HashMap<String, Paused>>,
    /// The words Maya wrote last and left in a window, by session, so "send that" means them.
    left: Mutex<std::collections::HashMap<String, (control::Gate, Instant)>>,
    /// The microphone of each account: the one truth for every window, told apart by `mics_changed`.
    mics: Mutex<Mics>,
    mics_changed: std::sync::Condvar,
    /// The speech helper while it works for a page's microphone.
    hearing: crate::maya::voice::InFlight,
    waiting: AtomicUsize,
    jobs: Arc<Mutex<Jobs>>,
    hub_lock: Arc<Mutex<()>>,
    voice: Mutex<Option<Voice>>,
    /// Qwen3-Omni picture and sound encoders, set only while the model in use is Qwen3-Omni.
    omni: Mutex<Option<Arc<Mutex<omni::Omni>>>>,
    /// Where the encoders are (`--omni`); otherwise they are looked for next to the model.
    pub omni_dir: Option<PathBuf>,
    /// Whether voice is set up, readable while the helper is busy.
    voice_on: AtomicBool,
    /// Python, the models folder and the speech model, changed on the setup page while Maya runs.
    setup: Mutex<Setup>,
    /// The Node.js on this computer, for testing a project's JavaScript.
    pub node: Option<PathBuf>,
    /// How envelopes reach online providers. Every one goes through `online::send`.
    transport: Arc<dyn online::Transport + Send + Sync>,
    /// How model files are fetched, and the one download or conversion under way.
    fetch: Arc<dyn download::Fetch + Send + Sync>,
    downloads: Arc<Mutex<Downloads>>,
    /// Shree concepts that passed every gate on the loaded model (names only, for the UI).
    pub verified_emotions: Vec<String>,
    /// Folder scans read local files, so they are allowed only when bound to this machine.
    pub local_files: bool,
    /// `http://localhost:<port>` when passkeys can work (WebAuthn needs a localhost or https origin).
    pub origin: Option<String>,
    /// Hookable in tests so `desktop_decide` exercises real state transitions without spawning Explorer.
    desktop_run: fn(&computer::Action) -> Result<(), String>,
    desktop_look: fn(isize) -> Result<control::Observation, String>,
    challenges: Mutex<Challenges>,
    /// Sends sign-in codes to accounts that have an email address.
    pub mail: Option<Mail>,
    otp: Mutex<Otp>,
    proposals: Mutex<std::collections::HashMap<String, Proposal>>,
    /// Harness² runtime: base hooks plus promoted artifacts for the loaded model (`--harness`).
    pub harness: Option<Runtime>,
    pub(crate) engine_queue: Arc<EngineQueue>,
    pending_approvals: Mutex<Vec<PendingApproval>>,
    /// Why answers come from the processor (`None` = graphics card in use); readable while the model is busy.
    gpu_error: Mutex<Option<String>>,
    /// How many tokens the model in use reads, its answer included.
    context: AtomicUsize,
    /// The folder of the model Maya started with, and of the one answering now.
    start_model: Option<PathBuf>,
    current_model: Mutex<Option<PathBuf>>,
    /// The goal a bigger model was loaded for, until the earlier model is back.
    big: Mutex<Option<goals::BigRun>>,
    /// How fast each model answered last.
    speeds: Arc<Mutex<models::Speeds>>,
}

const MICS_FILE: &str = "mic_off.json";

/// Which accounts switched their microphone off (kept across restarts), and what the others do.
#[derive(Default)]
struct Mics {
    off: std::collections::BTreeSet<String>,
    /// Whose speech is being written down now.
    hearing: Option<String>,
    /// Account -> (state, the window it is in).
    live: std::collections::HashMap<String, (String, String)>,
    /// Raised by every change.
    version: u64,
}

#[cfg(windows)]
fn look_at(handle: isize) -> Result<control::Observation, String> {
    control::look_at(handle)
}

#[cfg(not(windows))]
fn look_at(_: isize) -> Result<control::Observation, String> {
    Err("Looking at windows works on Windows only".into())
}

/// Pictures and sound ready for the model, and the encoders that read them, if any did.
pub(crate) struct Look {
    pub seen: Seen,
    by: Option<Arc<Mutex<omni::Omni>>>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct PendingApproval {
    id: String,
    requester_id: String,
    requester_name: String,
    rule_title: String,
    rule_id: String,
    #[serde(default)]
    task: String,
    created_at: u64,
    #[serde(default)]
    req: JobReq,
}

fn pending_approvals_path(root: &Path) -> PathBuf {
    root.join("spaces").join("office").join("_org").join("pending_approvals.json")
}

fn load_pending_approvals(root: &Path) -> Vec<PendingApproval> {
    let path = pending_approvals_path(root);
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_pending_approvals(root: &Path, items: &[PendingApproval]) -> Result<(), Refusal> {
    let path = pending_approvals_path(root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(items).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    std::fs::write(&tmp, bytes)
        .and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|e| refuse("500 Internal Server Error", &e.to_string()))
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
        let path = Self::accounts_path(&root);
        let accounts = AccountStore::load(&path)?;
        let mtime = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        let pending = load_pending_approvals(&root);
        // A list that can't be read leaves every microphone off, never on.
        let off = match std::fs::read(root.join(MICS_FILE)) {
            Ok(b) => serde_json::from_slice(&b).unwrap_or_else(|_| accounts.accounts.iter().map(|a| a.id.clone()).collect()),
            Err(_) => Default::default(),
        };
        Ok(Self {
            root,
            accounts: Mutex::new(accounts),
            accounts_mtime: Mutex::new(mtime),
            sessions: Arc::default(),
            goals: Arc::default(),
            health: Arc::default(),
            checkers: Arc::default(),
            check_test: Arc::default(),
            halts: Default::default(),
            asking: Default::default(),
            leases: Default::default(),
            paused: Mutex::default(),
            left: Mutex::default(),
            mics: Mutex::new(Mics { off, ..Mics::default() }),
            mics_changed: Default::default(),
            hearing: Default::default(),
            waiting: AtomicUsize::new(0),
            jobs: Arc::new(Mutex::new(Jobs::default())),
            hub_lock: Arc::new(Mutex::new(())),
            voice: Mutex::new(None),
            omni: Mutex::new(None),
            omni_dir: None,
            voice_on: AtomicBool::new(false),
            setup: Mutex::default(),
            node: crate::maya::project::find_node(),
            transport: Arc::new(online::WinHttp),
            fetch: Arc::new(online::WinHttp),
            downloads: Arc::default(),
            verified_emotions: Vec::new(),
            local_files: false,
            origin: None,
            desktop_run: computer::run,
            desktop_look: look_at,
            challenges: Mutex::new(Challenges::default()),
            mail: None,
            otp: Mutex::new(Otp::default()),
            proposals: Mutex::new(std::collections::HashMap::new()),
            harness: None,
            engine_queue: Arc::new(EngineQueue::default()),
            pending_approvals: Mutex::new(pending),
            gpu_error: Mutex::new(None),
            start_model: None,
            current_model: Mutex::new(None),
            speeds: Arc::default(),
            big: Mutex::default(),
            context: AtomicUsize::new(CONTEXT_TOKENS),
        })
    }

    /// Records whether the loaded model uses the graphics card, for the page's banner.
    pub fn set_gpu_error(&self, reason: Option<String>) {
        if let Ok(mut g) = self.gpu_error.lock() {
            *g = reason;
        }
    }

    /// Shares the loaded model's record of speeds, and keeps it in Maya's data folder.
    pub fn use_speeds(&mut self, speeds: Arc<Mutex<models::Speeds>>) {
        if let Ok(mut s) = speeds.lock() {
            s.open(&self.root);
        }
        self.speeds = speeds;
    }

    pub fn set_context(&self, tokens: usize) {
        self.context.store(if tokens == 0 { CONTEXT_TOKENS } else { tokens }, Ordering::Relaxed);
    }

    /// Records the model Maya started with; other packs beside it are offered in the model list.
    pub fn set_model_dir(&mut self, dir: &Path) {
        self.start_model = Some(dir.to_path_buf());
        self.current_model = Mutex::new(Some(dir.to_path_buf()));
        self.match_encoders();
    }

    /// Stops goals and jobs: one person's from their page, or everyone's with Ctrl+Alt+Esc, which
    /// also ends chat answers. Computer control watches the pill's own Stop.
    pub fn stop_all(&self, user_id: Option<&str>) {
        if let Ok(runs) = self.goals.lock() {
            runs.values().filter(|r| r.running && user_id.is_none_or(|u| u == r.user_id)).for_each(|r| r.ctl.stop());
        }
        if let Ok(asking) = self.asking.lock() {
            asking.iter().filter(|(u, _)| user_id.is_none_or(|id| id == u)).filter_map(|(_, c)| c.upgrade()).for_each(|c| c.stop());
        }
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.cancel_all(user_id);
        }
        if user_id.is_none() {
            self.halts.fetch_add(1, Ordering::SeqCst);
            // Ctrl+Alt+Esc also closes every microphone, in every window.
            let all: Vec<String> = self.accounts.lock().map(|a| a.accounts.iter().map(|a| a.id.clone()).collect()).unwrap_or_default();
            self.switch_mics(&all, false);
        }
    }

    pub(crate) fn mic_on(&self, user_id: &str) -> bool {
        self.mics.lock().is_ok_and(|m| !m.off.contains(user_id))
    }

    /// Off ends a transcription under way as well, and all open windows hear of it at once.
    fn switch_mics(&self, users: &[String], on: bool) {
        let Ok(mut m) = self.mics.lock() else { return };
        let mut hearing = false;
        for u in users {
            if on {
                m.off.remove(u);
            } else {
                m.off.insert(u.clone());
                m.live.remove(u);
                hearing |= m.hearing.as_ref() == Some(u);
            }
        }
        m.version += 1;
        let saved = serde_json::to_vec(&m.off).map_err(|e| e.to_string()).and_then(|b| super::save_file(&self.root.join(MICS_FILE), b).map_err(|e| e.to_string()));
        drop(m);
        if let Err(e) = saved {
            crate::maya::log::error(&format!("the microphone switch was not saved: {e}"));
        }
        if hearing {
            crate::maya::voice::abort(&self.hearing);
        }
        self.mics_changed.notify_all();
    }

    fn mic_state(&self, user_id: &str, state: &str, window: &str) {
        if let Ok(mut m) = self.mics.lock() {
            // Only the window that has the microphone can say it is idle again.
            let other = m.live.get(user_id).is_some_and(|(_, w)| w != window);
            if m.off.contains(user_id) || (state == "idle" && other) {
                return;
            }
            m.live.insert(user_id.to_string(), (state.to_string(), window.to_string()));
            m.version += 1;
        }
        self.mics_changed.notify_all();
    }

    fn mic_view(&self, user_id: &str) -> Value {
        let (on, live) = self.mics.lock().map_or((false, None), |m| (!m.off.contains(user_id), m.live.get(user_id).cloned()));
        let (state, window) = live.unwrap_or_else(|| ("idle".into(), String::new()));
        json!({ "on": on, "state": if on { state.as_str() } else { "muted" }, "window": window, "halts": self.halts.load(Ordering::SeqCst) })
    }

    /// Starts the goals whose time has come. Called every few seconds while Maya is open.
    pub fn run_waiting_goals(&self, engine: &Arc<Mutex<TefqServerState>>) {
        goals::run_due(self, Some(engine));
    }

    fn setup(&self) -> Setup {
        self.setup.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Python for tests, documents and the speech helper.
    pub fn python(&self) -> Option<PathBuf> {
        self.setup().python
    }

    fn models_dir(&self) -> Option<PathBuf> {
        self.setup().models_folder(&self.root, self.start_model.as_deref())
    }

    /// The names other apps can ask for.
    pub(crate) fn model_ids(&self) -> Vec<String> {
        models::discover(&self.root, self.models_dir().as_deref()).into_iter().map(|(e, _)| e.id).collect()
    }

    pub(crate) fn id_of(&self, dir: &Path) -> Option<String> {
        let found = models::discover(&self.root, self.models_dir().as_deref()).into_iter().find(|(_, d)| models::same_folder(d, dir));
        found.map(|(e, _)| e.id)
    }

    /// What the page shows of the model, readable while it is busy.
    fn note_engine(&self, st: &TefqServerState) {
        if let Ok(engine) = st.engine() {
            self.set_context(engine.context_len());
            self.set_gpu_error(engine.gpu_error().map(str::to_string));
        }
    }

    /// Unloads a model nobody used for the time chosen in Settings. Called every few seconds.
    pub fn unload_if_idle(&self, engine: &Engine, now: Instant) {
        let minutes = self.setup().idle_minutes;
        // A busy model is in use. One that was loaded again since is noted here.
        let Ok(mut st) = engine.try_lock() else { return };
        self.note_engine(&st);
        let limit = Duration::from_secs(u64::from(minutes) * 60);
        if minutes > 0 && self.engine_queue.idle_for(now).is_some_and(|idle| idle >= limit) && st.engine().is_ok() {
            self.free_memory(&mut st);
            crate::maya::log::note("the model was unloaded after a time without use");
        }
    }

    fn free_memory(&self, st: &mut TefqServerState) {
        st.unload();
        // The picture and sound encoders hold memory too. They load again when needed.
        let resting = self.omni.lock().is_ok_and(|mut o| {
            // Someone else holding them is reading a picture right now.
            let free = o.as_ref().is_some_and(|e| Arc::strong_count(e) == 1);
            if free {
                *o = None;
            }
            free
        });
        if resting {
            self.match_encoders();
        }
    }

    /// Takes over new settings at once. The speech model loads on first use.
    pub fn use_setup(&self, s: Setup) {
        let voice = s.python.clone().zip(s.voice.clone()).map(|(python, model)| Voice { python, model, sidecar: None });
        self.voice_on.store(voice.is_some(), Ordering::Relaxed);
        crate::local_model::set_program(s.llama.clone());
        if let Ok(mut v) = self.voice.lock() {
            *v = voice;
        }
        if let Ok(mut now) = self.setup.lock() {
            *now = s;
        }
        self.match_encoders();
    }

    fn model_changed(&self) -> bool {
        self.current_model.lock().is_ok_and(|c| *c != self.start_model)
    }

    /// Whether the model in use can take pictures and sound clips.
    pub fn pictures(&self) -> bool {
        self.encoders().is_some() || self.current_model.lock().is_ok_and(|m| m.as_deref().is_some_and(crate::local_model::reads_pictures))
    }

    /// Gets pictures and sound (on the last of `turns`) ready for the model in use, before the model
    /// is taken: reading them can take many seconds, and others can use the model meanwhile.
    pub(crate) fn look(&self, turns: Vec<(String, String)>, images: Vec<Vec<u8>>, audio: Vec<Vec<u8>>, keep_going: &mut dyn FnMut() -> bool) -> Result<Look, String> {
        match self.encoders() {
            Some(enc) => omni::Omni::prepare_watched(&enc, turns, images, audio, keep_going).map(|mm| Look { seen: Seen::Rows(mm), by: Some(enc) }),
            None if !audio.is_empty() => Err(NO_EARS.into()),
            None => Ok(Look { seen: Seen::Files { turns, images, audio }, by: None }),
        }
    }

    pub(crate) fn encoders(&self) -> Option<Arc<Mutex<omni::Omni>>> {
        self.omni.lock().ok()?.clone()
    }

    /// The encoders only make sense with the language model they were trained with: they are set up
    /// (and loaded on first use) when that model comes into use, and dropped when it goes.
    fn match_encoders(&self) {
        let model = self.current_model.lock().ok().and_then(|m| m.clone()).filter(|d| models::is_omni(d));
        let now = model.and_then(|m| {
            let beside = || self.models_dir().and_then(|d| omni::Omni::find(&d)).or_else(|| omni::Omni::find(m.parent()?));
            let dir = self.omni_dir.clone().filter(|d| omni::Omni::looks_ready(d)).or_else(beside)?;
            Some((self.python()?, dir))
        });
        let Ok(mut omni) = self.omni.lock() else { return };
        *omni = now.map(|(python, dir)| Arc::new(Mutex::new(omni::Omni::new(python, dir))));
    }

    /// Fails if the model was changed since `look`: the encoders' rows fit only their own model.
    pub(crate) fn still_in_use(&self, look: &Look) -> Result<(), String> {
        match (self.encoders(), &look.by) {
            (None, None) => Ok(()),
            (Some(now), Some(used)) if Arc::ptr_eq(&now, used) => Ok(()),
            _ => Err("The model was changed while the picture was being read".into()),
        }
    }

    pub fn account_count(&self) -> usize {
        self.sync_accounts_from_disk();
        self.accounts.lock().map(|a| a.accounts.len()).unwrap_or(0)
    }

    fn sync_accounts_from_disk(&self) {
        let path = Self::accounts_path(&self.root);
        let disk_mtime = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        let Ok(mut known) = self.accounts_mtime.lock() else { return };
        if disk_mtime == *known {
            return;
        }
        if let Ok(disk) = AccountStore::load(&path) {
            if let Ok(mut guard) = self.accounts.lock() {
                *guard = disk;
                *known = disk_mtime;
            }
        }
    }

    fn record_accounts_mtime(&self) {
        let path = Self::accounts_path(&self.root);
        let mtime = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        if let Ok(mut known) = self.accounts_mtime.lock() {
            *known = mtime;
        }
    }

    /// Shared folder of the office accounts on this install (hub, Vak, org terms).
    fn org_dir(&self) -> PathBuf {
        self.root.join("spaces").join("office").join("_org")
    }
}

fn path_of(uri: &str) -> &str {
    uri.split('?').next().unwrap_or(uri)
}

fn query(uri: &str, key: &str) -> Option<String> {
    uri.split_once('?')?.1.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == key).then(|| v.to_string())
    })
}

pub fn is_app_route(uri: &str) -> bool {
    let p = path_of(uri);
    matches!(p, "/" | "/index.html" | "/init.js" | "/app.js" | "/app.css" | "/voice-worklet.js") || p.starts_with("/api/")
}

fn host_only(host_port: &str) -> &str {
    let s = host_port.trim();
    if let Some(rest) = s.strip_prefix('[') {
        rest.split(']').next().unwrap_or(s)
    } else {
        s.split(':').next().unwrap_or(s)
    }
}

fn host_port_part(host_port: &str) -> Option<&str> {
    let s = host_port.trim();
    if let Some(rest) = s.strip_prefix('[') {
        rest.split_once("]:").map(|(_, p)| p)
    } else {
        s.split_once(':').map(|(_, p)| p)
    }
}

pub fn check_request_origin_host(
    app: &AppState,
    method: &str,
    host: Option<&str>,
    origin: Option<&str>,
) -> Result<(), (&'static str, &'static str)> {
    let configured_host = app
        .origin
        .as_deref()
        .and_then(|o| o.split("://").nth(1))
        .map(host_only);
    if app.local_files {
        if let Some(h) = host {
            let hn = host_only(h);
            let ok = hn.eq_ignore_ascii_case("127.0.0.1")
                || hn.eq_ignore_ascii_case("localhost")
                || hn == "::1"
                || configured_host.is_some_and(|ch| hn.eq_ignore_ascii_case(ch));
            if !ok {
                return Err(("403 Forbidden", "Unexpected Host header"));
            }
        }
    }
    if method.eq_ignore_ascii_case("POST") {
        if let Some(orig) = origin {
            if app.origin.as_deref().is_some_and(|o| o.eq_ignore_ascii_case(orig)) {
                return Ok(());
            }
            let Some((scheme, rest)) = orig.split_once("://") else {
                return Err(("403 Forbidden", "Cross-origin POST refused"));
            };
            let rest = rest.trim_end_matches('/');
            let orig_host = host_only(rest);
            let orig_port = host_port_part(rest);
            let host_port = host.and_then(host_port_part);
            let is_loopback = orig_host.eq_ignore_ascii_case("127.0.0.1")
                || orig_host.eq_ignore_ascii_case("localhost")
                || orig_host == "::1";
            let port_ok = match (host_port, orig_port) {
                (Some(hp), Some(op)) => hp == op,
                (None, _) => true,
                _ => false,
            };
            if app.local_files && scheme.eq_ignore_ascii_case("http") && is_loopback && port_ok {
                return Ok(());
            }
            if !app.local_files
                && (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
                && host.is_some_and(|h| rest.eq_ignore_ascii_case(h.trim()))
            {
                return Ok(());
            }
            return Err(("403 Forbidden", "Cross-origin POST refused"));
        }
    }
    Ok(())
}

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Weekday name at `offset` seconds east of UTC (1970-01-01 was a Thursday).
fn weekday(unix: u64, offset: i64) -> &'static str {
    ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"][((unix as i64 + offset).div_euclid(86_400) + 4).rem_euclid(7) as usize]
}

/// This computer's time zone, in seconds east of UTC (summer time included).
#[cfg(windows)]
fn utc_offset() -> i64 {
    use windows_sys::Win32::System::Time::{GetTimeZoneInformation, TIME_ZONE_INFORMATION};
    // SAFETY: an all-zero struct is valid, and the call only writes into it.
    let (tz, season) = unsafe {
        let mut tz: TIME_ZONE_INFORMATION = std::mem::zeroed();
        let season = GetTimeZoneInformation(&mut tz);
        (tz, season)
    };
    let extra = match season {
        1 => tz.StandardBias,
        2 => tz.DaylightBias,
        _ => 0,
    };
    -i64::from(tz.Bias + extra) * 60
}

/// shortcut: UTC outside Windows, read the system zone when Maya runs there.
#[cfg(not(windows))]
fn utc_offset() -> i64 {
    0
}

// ---------- HTTP helpers ----------

const SECURITY_HEADERS: &str = "X-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n";

fn write_static<W: Write>(w: &mut W, content_type: &str, body: &str) -> Result<(), String> {
    // Strict CSP: only this app's own script and style, no inline code, no framing. The mic is
    // allowed for push-to-talk on this page only.
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; frame-src 'self' blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nPermissions-Policy: microphone=(self), camera=()\r\nConnection: close\r\n\r\n",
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

/// Sends an SSE comment keepalive; `false` when the client has gone away.
fn sse_keepalive<W: Write>(w: &mut W) -> bool {
    w.write_all(b": keepalive\n\n").and_then(|()| w.flush()).is_ok()
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, String> {
    serde_json::from_slice(body).map_err(|e| format!("Invalid request: {e}"))
}

/// A refusal: HTTP status and JSON body.
pub(crate) type Refusal = (&'static str, Value);

fn refuse(status: &'static str, msg: &str) -> Refusal {
    (status, json!({ "error": msg }))
}

// ---------- sessions ----------

struct Ctx {
    token: String,
    user_id: String,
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
        .ok_or(("401 Unauthorized", "Your session ended. Sign in again."))?;
    Ok(Ctx {
        token: token.to_string(),
        user_id: s.user_id.clone(),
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

#[derive(Default)]
pub(crate) struct EngineQueue {
    inner: Mutex<VecDeque<u64>>,
    cv: Condvar,
    next_id: AtomicU64,
    /// When the model was last let go.
    last_used: Mutex<Option<Instant>>,
    /// The goal a bigger model was loaded for. Until it ends, only that goal gets answers.
    kept_for: Mutex<Option<String>>,
}

pub(crate) const BIG_MODEL_BUSY: &str = "The big model is working until it is done. Stop its goal in the Agent space to use Maya now.";

impl EngineQueue {
    /// `None` while someone waits for the model or a goal has it to itself.
    fn idle_for(&self, now: Instant) -> Option<Duration> {
        if !self.inner.lock().ok()?.is_empty() || self.kept_for.lock().ok()?.is_some() {
            return None;
        }
        // Never used: counted from the first time this is asked.
        let last = *self.last_used.lock().ok()?.get_or_insert(now);
        Some(now.saturating_duration_since(last))
    }

    /// Refuses everyone but the goal the model is kept for.
    pub(crate) fn open_to(&self, goal: Option<&str>) -> Result<(), String> {
        match self.kept_for.lock() {
            Ok(k) if k.is_none() || k.as_deref() == goal => Ok(()),
            _ => Err(BIG_MODEL_BUSY.into()),
        }
    }

    fn keep_for(&self, goal: Option<String>) {
        if let Ok(mut k) = self.kept_for.lock() {
            *k = goal;
        }
    }
}

pub(crate) struct QueueGuard<'a, T> {
    guard: Option<T>,
    queue: &'a EngineQueue,
    ticket: u64,
}

pub(crate) type EngineGuard<'a> = QueueGuard<'a, MutexGuard<'a, TefqServerState>>;

impl<T> std::ops::Deref for QueueGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().unwrap_or_else(|| unreachable!("guard dropped only in Drop"))
    }
}

impl<T> std::ops::DerefMut for QueueGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().unwrap_or_else(|| unreachable!("guard dropped only in Drop"))
    }
}

impl<T> Drop for QueueGuard<'_, T> {
    fn drop(&mut self) {
        drop(self.guard.take());
        if let Ok(mut last) = self.queue.last_used.lock() {
            *last = Some(Instant::now());
        }
        if let Ok(mut q) = self.queue.inner.lock() {
            if let Some(pos) = q.iter().position(|&t| t == self.ticket) {
                q.remove(pos);
            }
            self.queue.cv.notify_all();
        }
    }
}

fn acquire_engine_with<'a, T>(
    queue: &'a EngineQueue,
    waiting: Option<&AtomicUsize>,
    lock_fn: impl FnOnce() -> Result<T, String>,
    mut tick: impl FnMut(Option<usize>) -> bool,
) -> Result<QueueGuard<'a, T>, String> {
    let ticket = queue.next_id.fetch_add(1, Ordering::SeqCst);
    {
        let mut q = queue.inner.lock().map_err(|_| "engine queue poisoned".to_string())?;
        q.push_back(ticket);
        if let Some(w) = waiting {
            w.store(q.len().saturating_sub(1), Ordering::SeqCst);
        }
    }
    let remove_ticket = |queue: &EngineQueue, waiting: Option<&AtomicUsize>, ticket: u64| {
        if let Ok(mut q) = queue.inner.lock() {
            if let Some(p) = q.iter().position(|&t| t == ticket) {
                q.remove(p);
            }
            if let Some(w) = waiting {
                w.store(q.len().saturating_sub(1), Ordering::SeqCst);
            }
            queue.cv.notify_all();
        }
    };
    let mut last_ahead: Option<usize> = None;
    loop {
        let ahead = {
            let q = queue.inner.lock().map_err(|_| "engine queue poisoned".to_string())?;
            q.iter().position(|&t| t == ticket).unwrap_or(0)
        };
        if ahead == 0 {
            return match lock_fn() {
                Ok(g) => Ok(QueueGuard { guard: Some(g), queue, ticket }),
                Err(e) => {
                    remove_ticket(queue, waiting, ticket);
                    Err(e)
                }
            };
        }
        if last_ahead != Some(ahead) {
            last_ahead = Some(ahead);
            if !tick(Some(ahead)) {
                remove_ticket(queue, waiting, ticket);
                return Err("Client disconnected while waiting for model".into());
            }
        }
        let q = queue.inner.lock().map_err(|_| "engine queue poisoned".to_string())?;
        if q.front().copied() == Some(ticket) {
            continue;
        }
        let (q, timed) = queue.cv.wait_timeout(q, Duration::from_millis(250)).map_err(|_| "engine queue poisoned".to_string())?;
        let is_head = q.front().copied() == Some(ticket);
        drop(q);
        if timed.timed_out() && !is_head && !tick(None) {
            remove_ticket(queue, waiting, ticket);
            return Err("Client disconnected while waiting for model".into());
        }
    }
}

pub(crate) fn acquire_engine<'a>(
    queue: &'a EngineQueue,
    waiting: Option<&AtomicUsize>,
    engine: &'a Engine,
    tick: impl FnMut(Option<usize>) -> bool,
) -> Result<EngineGuard<'a>, String> {
    acquire_engine_with(queue, waiting, || Ok(crate::server::lock_model(engine)), tick)
}

/// The model for one answer: loaded again if it gave its memory back. `goal` is the goal that asks.
fn acquire_for_answer<'a>(
    queue: &'a EngineQueue,
    waiting: Option<&AtomicUsize>,
    engine: &'a Engine,
    goal: Option<&str>,
    tick: impl FnMut(Option<usize>) -> bool,
) -> Result<EngineGuard<'a>, String> {
    queue.open_to(goal)?;
    let mut guard = acquire_engine(queue, waiting, engine, tick)?;
    // It may have been kept for a goal while this one waited.
    queue.open_to(goal)?;
    guard.ensure_loaded()?;
    Ok(guard)
}

/// Waits for the one model on the GPU, telling the client its place in line.
fn lock_engine<'a, W: Write>(
    app: &'a AppState,
    engine: Option<&'a Engine>,
    w: &mut W,
) -> Result<EngineGuard<'a>, String> {
    let e = engine.ok_or("No model is loaded")?;
    acquire_for_answer(&app.engine_queue, Some(&app.waiting), e, None, |ev| match ev {
        Some(ahead) => sse(w, &json!({ "queue": ahead })),
        None => sse_keepalive(w),
    })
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
        ("GET", "/init.js") => return write_static(w, "text/javascript; charset=utf-8", INIT_JS),
        ("GET", "/app.js") => return write_static(w, "text/javascript; charset=utf-8", APP_JS),
        ("GET", "/voice-worklet.js") => return write_static(w, "text/javascript; charset=utf-8", VOICE_WORKLET_JS),
        ("GET", "/app.css") => return write_static(w, "text/css; charset=utf-8", APP_CSS),
        ("GET", "/api/setup") => return respond(w, Ok(json!({ "empty": app.account_count() == 0, "local": app.local_files }))),
        ("POST", "/api/setup") => return respond(w, setup_first_account(app, body)),
        ("POST", "/api/login") => return login(app, body, w),
        ("POST", "/api/login/otp") => {
            let res = otp_verify(app, body);
            return respond(w, res);
        }
        ("POST", "/api/login/otp/resend") => {
            let res = otp_resend(app, body);
            return respond(w, res);
        }
        ("POST", "/api/passkey/login/begin") => {
            let res = passkey_login_begin(app, body);
            return respond(w, res);
        }
        ("POST", "/api/passkey/login/finish") => {
            let res = passkey_login_finish(app, body);
            return respond(w, res);
        }
        _ => {}
    }
    let ctx = match authorize(app, auth) {
        Ok(c) => c,
        Err((status, msg)) => return json_err(w, status, msg),
    };
    // The page reports its status pill and looks for due agents on a timer; that alone is not somebody using Maya.
    if p != "/api/hud" && p != "/api/mic/live" && (method, p) != ("GET", "/api/agents") {
        lock(&app.sessions)?.touch(&ctx.token, Instant::now());
    }
    let office_only = matches!(p, "/api/team-status" | "/api/rules" | "/api/org/terms") || p.starts_with("/api/hub/");
    if office_only && ctx.kind != AccountKind::Office {
        return json_err(w, "403 Forbidden", "This is part of the office space");
    }
    if p.starts_with("/api/agents") && ctx.kind != AccountKind::Personal {
        return json_err(w, "403 Forbidden", "Your own agents are part of the personal space");
    }
    let res: Result<Value, Refusal> = match (method, p) {
        ("POST", "/api/logout") => {
            lock(&app.sessions)?.logout(&ctx.token);
            Ok(json!({ "ok": true }))
        }
        ("POST", "/api/password") => change_password_route(app, &ctx, body),
        ("GET", "/api/accounts") => accounts_list(app, &ctx),
        ("POST", "/api/accounts") => accounts_add(app, &ctx, body),
        ("GET", "/api/me") => Ok(me(app, &ctx)),
        ("POST", "/api/engine/retry-gpu") => retry_gpu(app, engine, &ctx),
        ("GET", "/api/computer") => Ok(setup_view(app, &ctx)),
        ("POST", "/api/computer") => save_setup(app, &ctx, body),
        ("GET", "/api/hardware") => Ok(hardware(app)),
        ("GET", "/api/run-mode") => Ok(run_mode_view(app, &ctx)),
        ("POST", "/api/run-mode") => set_run_mode(app, &ctx, body),
        ("POST", "/api/keys") => add_key(app, &ctx, body),
        ("GET", "/api/placement") => Ok(goals::placement_view(app, &ctx, engine)),
        ("POST", "/api/placement") => goals::set_placement(app, &ctx, engine, body),
        ("GET", "/api/trust") => Ok(goals::trust_view(app, &ctx, engine)),
        ("POST", "/api/trust") => goals::set_trust(app, &ctx, engine, body),
        ("POST", "/api/trust/test") => goals::test_model(app, &ctx, engine),
        ("GET", "/api/spend") => spend_view(app, &ctx),
        ("POST", "/api/spend") => set_spend(app, &ctx, body),
        ("GET", "/api/doctor") => Ok(doctor_advice(app, &ctx)),
        ("DELETE", _) if p.starts_with("/api/keys/") => remove_key(app, &ctx, &p["/api/keys/".len()..]),
        ("GET", "/api/goals") => Ok(goals::list(app, &ctx)),
        ("POST", "/api/goals") => goals::create(app, &ctx, engine, body),
        ("POST", "/api/goals/suggest-tests") => goals::suggest_tests(app, &ctx, engine, body),
        ("GET", _) if p.starts_with("/api/goals/") => match p["/api/goals/".len()..].split('/').collect::<Vec<_>>()[..] {
            ["running"] => Ok(goals::running(app, &ctx)),
            [id] => goals::show(app, &ctx, engine, id),
            [id, "live"] => return goals::live(app, &ctx, engine, id, w),
            [id, "steps", step, "sent"] => goals::sent(app, &ctx, id, step),
            [id, "steps", step, "result"] => goals::result(app, &ctx, id, step),
            _ => Err(refuse("404 Not Found", "No such page")),
        },
        ("POST", _) if p.starts_with("/api/goals/") => match p["/api/goals/".len()..].split('/').collect::<Vec<_>>()[..] {
            [id, "start"] => goals::start(app, &ctx, engine, id, body),
            [id, "cancel"] => goals::cancel(app, &ctx, id),
            [id, "later"] => goals::run_later(app, &ctx, engine, id, body),
            [id, "discard"] => goals::discard(app, &ctx, id),
            [id, "apply"] => goals::apply(app, &ctx, engine, id, true),
            [id, "undo"] => goals::apply(app, &ctx, engine, id, false),
            [id, "ready"] => goals::ready(app, &ctx, engine, id, body),
            [id, "post"] => goals::post(app, &ctx, engine, id, body),
            [id, "keep"] => goals::keep_plan(app, &ctx, engine, id, body),
            [id, "steps", step, "decide"] => goals::decide(app, &ctx, engine, id, step, body),
            [id, "steps", step, "edit"] => goals::edit(app, &ctx, engine, id, step, body),
            [id, "steps", step, what] => goals::steer(app, &ctx, engine, id, step, what, body),
            _ => Err(refuse("404 Not Found", "No such page")),
        },
        ("DELETE", _) if p.starts_with("/api/plans/") => crate::maya::skills::remove(&ctx.space, &p["/api/plans/".len()..])
            .map(|()| goals::list(app, &ctx))
            .map_err(|e| refuse("404 Not Found", &e)),
        ("POST", "/api/stop-all") => {
            app.stop_all(Some(&ctx.user_id));
            if app.local_files {
                crate::maya::hud::press_stop();
            }
            Ok(json!({ "ok": true }))
        }
        ("GET", "/api/mic/live") => return mic_live(app, &ctx, w),
        ("POST", "/api/mic") => mic_report(app, &ctx, body),
        ("GET", "/api/agents") => agents_view(&ctx),
        ("POST", "/api/agents") => agents_add(&ctx, body),
        ("POST", _) if p.starts_with("/api/agents/") && p.ends_with("/run") => {
            let id = &p["/api/agents/".len()..p.len() - "/run".len()];
            agents::run(&ctx.space, id, local_now()).map(|a| json!(a)).map_err(|e| refuse("404 Not Found", &e))
        }
        ("DELETE", _) if p.starts_with("/api/agents/") => {
            agents::remove(&ctx.space, &p["/api/agents/".len()..]).map_err(|e| refuse("404 Not Found", &e)).and_then(|()| agents_view(&ctx))
        }
        ("GET", "/api/models") => Ok(model_list(app, engine, &ctx)),
        ("POST", "/api/models/unload") => unload_model(app, engine, &ctx),
        ("POST", "/api/models/idle") => set_idle(app, &ctx, body),
        ("POST", "/api/models/delete") => delete_model(app, engine, &ctx, body),
        ("POST", "/api/models/use") => use_model(app, engine, &ctx, body),
        ("POST", "/api/models/add") => add_model(app, &ctx, body),
        ("POST", "/api/models/remove") => remove_model(app, &ctx, body),
        ("GET", "/api/models/download") => download_status(app, &ctx),
        ("POST", "/api/models/download/check") => download_check(app, &ctx, body),
        ("POST", "/api/models/download/start") => download_start(app, &ctx, body),
        ("POST", "/api/models/download/stop") => download_stop(app, &ctx),
        ("POST", "/api/models/convert") => convert_model(app, &ctx, body),
        ("GET", "/api/egress") => Ok(json!({ "entries": gateway::read_egress(&ctx.space, 50) })),
        ("POST", "/api/chat") => return chat(app, engine, &ctx, body, w),
        ("POST", "/api/chat/reset") => chat_reset(app, &ctx),
        ("GET", "/api/chats") => list_chats(&ctx),
        ("GET", _) if p.starts_with("/api/chats/") => open_chat(app, &ctx, &p["/api/chats/".len()..]),
        ("POST", _) if p.starts_with("/api/chats/") && p.ends_with("/rename") => {
            let id = &p["/api/chats/".len()..p.len() - "/rename".len()];
            rename_chat(&ctx, id, body)
        }
        ("DELETE", _) if p.starts_with("/api/chats/") => delete_chat(app, &ctx, &p["/api/chats/".len()..]),
        ("POST", _) if p.starts_with("/api/chats/") && p.ends_with("/delete") => {
            let id = &p["/api/chats/".len()..p.len() - "/delete".len()];
            delete_chat(app, &ctx, id)
        }
        ("GET", "/api/approvals") => list_approvals(app, &ctx),
        ("POST", _) if p.starts_with("/api/approvals/") && p.ends_with("/approve") => {
            let id = &p["/api/approvals/".len()..p.len() - "/approve".len()];
            approve_pending_job(app, engine, &ctx, id)
        }
        ("POST", _) if p.starts_with("/api/approvals/") && p.ends_with("/deny") => {
            let id = &p["/api/approvals/".len()..p.len() - "/deny".len()];
            deny_pending_job(app, &ctx, id)
        }
        ("POST", "/api/voice") => voice(app, &ctx, body),
        ("POST", "/api/dispatch") => dispatch(app, engine, &ctx, body),
        ("POST", "/api/desktop") => desktop_action(app, &ctx, body),
        ("POST", "/api/desktop/decide") => desktop_decide(app, &ctx, body),
        ("GET", "/api/connect") => connect::view(app, &ctx),
        ("POST", "/api/connect") => connect::switch(app, &ctx, body),
        ("GET", "/api/grants") => Ok(json!({ "grants": grants::load(&ctx.space) })),
        ("POST", "/api/grants/forget") => {
            #[derive(Deserialize)]
            struct ForgetReq {
                key: String,
            }
            parse::<ForgetReq>(body)
                .map_err(|e| refuse("400 Bad Request", &e))
                .and_then(|req| grants::forget(&ctx.space, &req.key).map_err(|e| refuse("500 Internal Server Error", &e)))
                .map(|()| json!({ "grants": grants::load(&ctx.space) }))
        }
        ("POST", "/api/control") => return control_run(app, engine, &ctx, body, w),
        ("POST", "/api/jobs") => parse::<JobReq>(body)
            .map_err(|e| refuse("400 Bad Request", &e))
            .and_then(|req| start_job(app, engine, &ctx, req))
            .map(|id| json!({ "job": id })),
        ("GET", "/api/jobs") => Ok(json!({ "jobs": lock(&app.jobs)?.list(&ctx.user_id) })),
        ("GET", _) if p.starts_with("/api/jobs/") => {
            let id = &p["/api/jobs/".len()..];
            let after = query(uri, "after").and_then(|a| a.parse().ok()).unwrap_or(0);
            lock(&app.jobs)?.events(&ctx.user_id, id, after).ok_or_else(|| refuse("404 Not Found", "No such job"))
        }
        ("POST", _) if p.starts_with("/api/jobs/") && p.ends_with("/cancel") => {
            let id = &p["/api/jobs/".len()..p.len() - "/cancel".len()];
            if lock(&app.jobs)?.cancel(&ctx.user_id, id) {
                Ok(json!({ "ok": true }))
            } else {
                Err(refuse("404 Not Found", "No such job"))
            }
        }
        ("GET", "/api/taste") => Ok(taste_view(&Taste::load(&ctx.space))),
        ("POST", "/api/taste") => save_taste(&ctx, body),
        ("DELETE", "/api/taste") => change_taste(&ctx, |t| t.topics.clear()),
        ("DELETE", _) if p.starts_with("/api/taste/") => change_taste(&ctx, |t| {
            t.topics.remove(&p["/api/taste/".len()..]);
        }),
        ("GET", "/api/profile") => Ok(json!(style::load(&ctx.space))),
        ("POST", "/api/profile") => save_learning(&ctx, body),
        ("POST", "/api/profile/scan") => scan_style(app, &ctx, body),
        ("GET", "/api/hub/channels") => {
            let org = app.org_dir();
            let latest: serde_json::Map<String, Value> = hub::latest_ids(&org).into_iter().map(|(k, v)| (k, json!(v))).collect();
            Ok(json!({ "channels": hub::channels(&org), "latest": latest }))
        }
        ("POST", "/api/hub/channels") => hub_create(app, body),
        ("GET", "/api/hub/messages") => {
            let channel = query(uri, "channel").unwrap_or_default();
            let after = query(uri, "after").and_then(|a| a.parse().ok()).unwrap_or(0);
            hub::messages(&app.org_dir(), &channel, after).map(|m| json!({ "messages": m })).map_err(|e| refuse("400 Bad Request", &e))
        }
        ("POST", "/api/hub/messages") => hub_post(app, &ctx, body),
        ("GET", "/api/rules") => vak::load(&app.org_dir())
            .map(|rules| json!({ "rules": rules, "decisions": vak::read_decisions(&app.org_dir(), 30) }))
            .map_err(|e| refuse("500 Internal Server Error", &e)),
        ("POST", "/api/rules") => rules_save(app, &ctx, body),
        ("GET", "/api/org/terms") => org_terms(app).map(|t| json!({ "terms": t })).map_err(|e| refuse("500 Internal Server Error", &e)),
        ("POST", "/api/org/terms") => terms_save(app, &ctx, body),
        ("GET", "/api/team-status") => team_status(app),
        ("GET", "/api/actions") => Ok(json!({ "actions": read_actions(&ctx, 100) })),
        ("POST", "/api/hud") => hud_report(app, body),
        ("POST", "/api/passkey/register/begin") => passkey_register_begin(app, &ctx),
        ("POST", "/api/passkey/register/finish") => passkey_register_finish(app, &ctx, body),
        ("POST", "/api/scrub") => scrub_preview(app, &ctx, body),
        ("GET", "/api/drive") => drive_base(app, &ctx, uri).and_then(|b| {
            let rel = arg(uri, "path");
            let entries = drive::list(&b, &rel).map_err(|e| refuse("400 Bad Request", &e))?;
            let team = is_team(uri);
            Ok(json!({ "entries": entries.iter().map(|e| {
                let mut v = json!(e);
                if team {
                    v["confidential"] = json!(drive::confidential(&b, &format!("{rel}/{}", e.name)));
                }
                v
            }).collect::<Vec<_>>() }))
        }),
        ("GET", "/api/drive/file") => drive_base(app, &ctx, uri).and_then(|b| {
            let rel = arg(uri, "path");
            let mut v = drive_file(app, &b, &rel)?;
            if is_team(uri) {
                let conf = drive::confidential(&b, &rel);
                v["confidential"] = json!(conf);
                if conf && !is_admin(app, &ctx) {
                    v["view_only"] = json!(true);
                    v["viewer"] = json!(ctx.name);
                }
            }
            Ok(v)
        }),
        ("GET", "/api/drive/preview") => {
            let rel = arg(uri, "path");
            let res = drive_base(app, &ctx, uri).and_then(|b| {
                if is_team(uri) && drive::confidential(&b, &rel) && !is_admin(app, &ctx) && rel.to_ascii_lowercase().ends_with(".pdf") {
                    return Err(refuse("403 Forbidden", "Confidential PDFs can be viewed only as extracted text. Ask an administrator to open the original file."));
                }
                let ct = preview_content_type(&rel).ok_or_else(|| refuse("415 Unsupported Media Type", "Preview not available for this file type"))?;
                let bytes = drive::read_bytes(&b, &rel, 20_000_000).map_err(|e| refuse("404 Not Found", &e))?;
                Ok((ct, bytes))
            });
            return match res {
                Ok((ct, bytes)) => write_bytes_ct(w, ct, &bytes),
                Err((status, v)) => write_json(w, status, &v),
            };
        }
        ("GET", "/api/drive/raw") => {
            let rel = arg(uri, "path");
            let res = drive_base(app, &ctx, uri).and_then(|b| {
                if is_team(uri) && drive::confidential(&b, &rel) {
                    if !is_admin(app, &ctx) {
                        return Err(refuse("403 Forbidden", CONFIDENTIAL_DOWNLOAD));
                    }
                    record_confidential_download(app, &ctx, &rel)?;
                }
                drive::read_bytes(&b, &rel, 50_000_000).map_err(|e| refuse("404 Not Found", &e))
            });
            return match res {
                Ok(bytes) => write_bytes(w, &bytes),
                Err((status, v)) => write_json(w, status, &v),
            };
        }
        ("GET", "/api/drive/search") => drive_base(app, &ctx, uri).map(|b| {
            let q = arg(uri, "q");
            let q_low = q.to_lowercase();
            let items: Vec<Value> = drive::files(&b, 1000)
                .into_iter()
                .filter(|rel| q_low.is_empty() || rel.to_lowercase().contains(&q_low))
                .take(100)
                .map(|rel| {
                    let mut v = json!({ "path": rel });
                    if is_team(uri) {
                        v["confidential"] = json!(drive::confidential(&b, &rel));
                    }
                    v
                })
                .collect();
            json!({ "items": items })
        }),
        ("GET", "/api/drive/trash") => drive_base(app, &ctx, uri).and_then(|b| {
            drive::list_trash(&b).map(|items| json!({ "items": items })).map_err(|e| refuse("500 Internal Server Error", &e))
        }),
        ("POST", "/api/drive/move") => drive_base(app, &ctx, uri).and_then(|b| {
            #[derive(Deserialize)]
            struct MoveReq {
                from: String,
                to: String,
            }
            let req: MoveReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
            if is_team(uri) && !is_admin(app, &ctx) {
                if drive::confidential(&b, &req.from) {
                    return Err(refuse("403 Forbidden", "Only an administrator can rename or move confidential files"));
                }
                if drive::resolve(&b, &req.from).is_ok_and(|p| p.is_dir()) && drive::contains_confidential(&b, &req.from) {
                    return Err(refuse("403 Forbidden", "This folder holds confidential files. Ask an administrator to move it."));
                }
            }
            drive::move_item(&b, &req.from, &req.to).map(|()| json!({ "ok": true })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("POST", "/api/drive/restore") => drive_base(app, &ctx, uri).and_then(|b| {
            #[derive(Deserialize)]
            struct RestoreReq {
                id: String,
            }
            let req: RestoreReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
            if is_team(uri) && !is_admin(app, &ctx) && drive::trash_has_confidential(&b, &req.id) {
                return Err(refuse("403 Forbidden", "Only an administrator can restore confidential files"));
            }
            drive::restore_from_trash(&b, &req.id).map(|path| json!({ "path": path })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("POST", "/api/drive/upload") => drive_base(app, &ctx, uri).and_then(|b| {
            drive::save(&b, &arg(uri, "path"), &arg(uri, "name"), body).map(|n| json!({ "name": n })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("POST", "/api/drive/folder") => drive_base(app, &ctx, uri).and_then(|b| {
            drive::mkdir(&b, &arg(uri, "path"), &arg(uri, "name")).map(|()| json!({ "ok": true })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("POST", "/api/drive/trash") => drive_base(app, &ctx, uri).and_then(|b| {
            let rel = arg(uri, "path");
            if is_team(uri) && !is_admin(app, &ctx) {
                if drive::confidential(&b, &rel) {
                    return Err(refuse("403 Forbidden", "Only an administrator can delete confidential files"));
                }
                if drive::resolve(&b, &rel).is_ok_and(|p| p.is_dir()) && drive::contains_confidential(&b, &rel) {
                    return Err(refuse("403 Forbidden", "This folder holds confidential files. Ask an administrator to delete it."));
                }
            }
            drive::trash(&b, &rel).map(|()| json!({ "ok": true })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("POST", "/api/drive/flag") => drive_base(app, &ctx, uri).and_then(|b| {
            if !is_team(uri) || !is_admin(app, &ctx) {
                return Err(refuse("403 Forbidden", "Only an office administrator can change what is confidential"));
            }
            let conf = arg(uri, "confidential") != "false";
            drive::set_confidential(&b, &arg(uri, "path"), conf).map(|()| json!({ "confidential": conf })).map_err(|e| refuse("400 Bad Request", &e))
        }),
        ("GET", "/api/project/tree") => project_base(app, &ctx, &arg(uri, "root")).map(|b| json!({ "files": drive::tree(&b, 500) })),
        ("GET", "/api/project/file") => project_base(app, &ctx, &arg(uri, "root")).and_then(|b| {
            let rel = arg(uri, "path");
            if arg(uri, "root") == "drive:team" && drive::confidential(&b, &rel) && !is_admin(app, &ctx) {
                return Err(refuse("403 Forbidden", "Confidential files can't be opened in Code"));
            }
            let mut v = drive_file(app, &b, &rel)?;
            if arg(uri, "root") == "drive:team" {
                v["confidential"] = json!(drive::confidential(&b, &rel));
            }
            Ok(v)
        }),
        ("POST", "/api/project/locate") => project_locate(app, &ctx, body),
        ("POST", "/api/project/write") => project_write(app, &ctx, body),
        ("GET", "/api/project/search") => {
            let q = arg(uri, "q");
            if !(2..=100).contains(&q.chars().count()) {
                Err(refuse("400 Bad Request", "Search for 2-100 characters"))
            } else {
                project_base(app, &ctx, &arg(uri, "root")).map(|b| json!({ "hits": drive::search(&b, &q, 200) }))
            }
        }
        ("POST", "/api/project/run") => project_run(app, &ctx, body),
        _ => Err(refuse("404 Not Found", "Not found")),
    };
    respond(w, res)
}

fn respond<W: Write>(w: &mut W, res: Result<Value, Refusal>) -> Result<(), String> {
    match res {
        Ok(v) => write_json(w, "200 OK", &v),
        Err((status, v)) => write_json(w, status, &v),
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
    let now = Instant::now();
    app.sync_accounts_from_disk();
    let checked = (|| {
        {
            let mut sessions = locked(&app.sessions)?;
            sessions.check_rate(&req.name, now).map_err(|_| refuse("429 Too Many Requests", "Too many attempts. Wait a minute and try again"))?;
            // Counted before the check, so guesses sent at the same time can't all slip past the limit.
            sessions.fail(&req.name, now);
        }
        // The password check is slow on purpose: nobody else waits for it.
        let accounts = locked(&app.accounts)?.clone();
        let acc = accounts.verify(&req.name, &req.password).ok_or_else(|| refuse("401 Unauthorized", "Wrong name or password"))?;
        locked(&app.sessions)?.unfail(&req.name);
        Ok(acc.clone())
    })();
    let res = checked.and_then(|acc| finish_sign_in(app, &acc));
    respond(w, res)
}

/// The password or passkey was right: start a session, or first email a sign-in code.
fn finish_sign_in(app: &AppState, acc: &Account) -> Result<Value, Refusal> {
    let Some(email) = &acc.email else {
        return start_session(app, acc);
    };
    let Some(mail) = &app.mail else {
        return Err(refuse("503 Service Unavailable", "This account needs an emailed sign-in code, but email is not set up on this computer. Ask the person who runs this Maya server to set up email."));
    };
    let (ticket, code) = locked(&app.otp)?.begin(&acc.id, email, Instant::now()).map_err(otp_refusal)?;
    send_code(mail, email, &code)?;
    Ok(json!({ "otp_required": true, "ticket": ticket, "to": otp::mask(email) }))
}

#[derive(Deserialize)]
struct NewAccount {
    name: String,
    password: String,
    kind: String,
}

/// Stores a new account. `first` is first-run setup: allowed only while there are no accounts,
/// and an office first account becomes the administrator.
fn add_account(app: &AppState, body: &[u8], first: bool) -> Result<Account, Refusal> {
    let req: NewAccount = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let kind = AccountKind::parse(&req.kind).ok_or_else(|| refuse("400 Bad Request", "Account type must be office or personal"))?;
    let path = AppState::accounts_path(&app.root);
    let acc = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        if first && !accounts.accounts.is_empty() {
            return Err("ALREADY_EXISTS".into());
        }
        accounts.add(&req.name, kind, &req.password, 600_000)?;
        if first && kind == AccountKind::Office {
            if let Some(a) = accounts.find_mut(&req.name) {
                a.admin = true;
            }
        }
        accounts
            .find(&req.name)
            .cloned()
            .ok_or_else(|| "Account was not stored".to_string())
    })
    .map_err(|e| {
        if e == "ALREADY_EXISTS" {
            refuse("403 Forbidden", "An account already exists")
        } else {
            refuse("400 Bad Request", &e)
        }
    })?;
    app.record_accounts_mtime();
    Ok(acc)
}

fn setup_first_account(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse("403 Forbidden", "First-run setup is allowed only from this computer"));
    }
    let acc = add_account(app, body, true)?;
    start_session(app, &acc)
}

/// Office administrators add accounts from Settings (before this, only `sri user add` could).
fn accounts_add(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an office administrator can add accounts"));
    }
    let acc = add_account(app, body, false)?;
    Ok(json!({ "name": acc.name, "kind": acc.kind.as_str() }))
}

/// Names and types only; password hashes, emails and passkeys never leave the server.
fn accounts_list(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an office administrator can see accounts"));
    }
    let accounts = lock(&app.accounts).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let list: Vec<Value> = accounts.accounts.iter().map(|a| json!({ "name": a.name, "kind": a.kind.as_str(), "admin": a.admin })).collect();
    Ok(json!({ "accounts": list }))
}

fn change_password_route(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    #[derive(Deserialize)]
    struct PwReq {
        current: String,
        next: String,
    }
    let req: PwReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let now = Instant::now();
    locked(&app.sessions)?
        .check_rate(&ctx.name, now)
        .map_err(|_| refuse("429 Too Many Requests", "Too many attempts. Wait a minute and try again"))?;
    let path = AppState::accounts_path(&app.root);
    if let Err(e) = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        accounts.change_password(&ctx.user_id, &req.current, &req.next)
    }) {
        if e == "Current password is wrong" {
            locked(&app.sessions)?.fail(&ctx.name, now);
        }
        return Err(refuse("400 Bad Request", &e));
    }
    app.record_accounts_mtime();
    locked(&app.sessions)?.revoke_other_sessions(&ctx.user_id, &ctx.token);
    Ok(json!({ "ok": true }))
}

fn preview_content_type(rel: &str) -> Option<&'static str> {
    let ext = rel.rsplit_once('.')?.1.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "pdf" => Some("application/pdf"),
        _ => None,
    }
}

fn write_bytes_ct<W: Write>(w: &mut W, ct: &str, bytes: &[u8]) -> Result<(), String> {
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n", bytes.len());
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(bytes)).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn record_confidential_download(app: &AppState, ctx: &Ctx, rel: &str) -> Result<(), Refusal> {
    let dir = app.org_dir();
    std::fs::create_dir_all(&dir).map_err(|_| refuse("500 Internal Server Error", "Download blocked: could not record audit log"))?;
    let entry = json!({ "unix_time": now_unix(), "user": ctx.name, "path": rel });
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("confidential_downloads.jsonl"))
        .map_err(|_| refuse("500 Internal Server Error", "Download blocked: could not record audit log"))?;
    writeln!(f, "{entry}").map_err(|_| refuse("500 Internal Server Error", "Download blocked: could not record audit log"))
}

fn start_session(app: &AppState, acc: &Account) -> Result<Value, Refusal> {
    let token = locked(&app.sessions)?.start(acc, Instant::now()).map_err(|e| {
        crate::maya::log::error(&format!("session start failed: {e:?}"));
        refuse("500 Internal Server Error", "Sign-in failed; see server log")
    })?;
    Ok(json!({ "token": token, "name": acc.name, "kind": acc.kind.as_str() }))
}

fn send_code(mail: &Mail, email: &str, code: &str) -> Result<(), Refusal> {
    mail.send_code(email, code).map_err(|e| {
        eprintln!("sign-in code not sent: {e}");
        refuse("502 Bad Gateway", "Could not send the sign-in code. Check the connection and try again")
    })
}

fn otp_refusal(e: OtpError) -> Refusal {
    match e {
        OtpError::Expired => refuse("401 Unauthorized", "This code has expired. Sign in again"),
        OtpError::WrongCode { left } => refuse("401 Unauthorized", &format!("Wrong code. {left} {} left", if left == 1 { "try" } else { "tries" })),
        OtpError::TooSoon { wait_secs } => refuse("429 Too Many Requests", &format!("Wait {wait_secs} s before asking for a new code")),
        OtpError::TooManySends => refuse("429 Too Many Requests", "Too many codes sent. Sign in again later"),
        OtpError::Internal(e) => {
            eprintln!("sign-in code: {e}");
            refuse("500 Internal Server Error", "Sign-in failed; see server log")
        }
    }
}

#[derive(Deserialize)]
struct OtpReq {
    ticket: String,
    #[serde(default)]
    code: String,
}

fn otp_verify(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: OtpReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let id = locked(&app.otp)?.verify(&req.ticket, &req.code, Instant::now()).map_err(otp_refusal)?;
    let acc = locked(&app.accounts)?.by_id(&id).cloned().ok_or_else(|| refuse("404 Not Found", "Account not found"))?;
    start_session(app, &acc)
}

fn otp_resend(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: OtpReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let mail = app.mail.as_ref().ok_or_else(|| refuse("503 Service Unavailable", "Sign-in codes are not set up on this computer"))?;
    let (email, code) = locked(&app.otp)?.resend(&req.ticket, Instant::now()).map_err(otp_refusal)?;
    send_code(mail, &email, &code)?;
    Ok(json!({ "ok": true, "to": otp::mask(&email) }))
}

fn is_admin(app: &AppState, ctx: &Ctx) -> bool {
    app.sync_accounts_from_disk();
    ctx.kind == AccountKind::Office && app.accounts.lock().ok().and_then(|a| a.find(&ctx.name).map(|acc| acc.admin)).unwrap_or(false)
}

fn is_team(uri: &str) -> bool {
    arg(uri, "area") == "team"
}

fn me(app: &AppState, ctx: &Ctx) -> Value {
    let features: &[&str] = match ctx.kind {
        AccountKind::Office => &["goals", "chat", "drive", "ide", "canvas", "hub", "models"],
        AccountKind::Personal => &["chat", "goals", "code", "drive", "models"],
    };
    json!({
        "name": ctx.name,
        "kind": ctx.kind.as_str(),
        "flagged": ctx.flagged,
        "features": features,
        "models": provider_router::describe(ctx.kind),
        "python": app.python().is_some(),
        "voice": app.voice_on.load(Ordering::Relaxed),
        "mic": app.mic_on(&ctx.user_id),
        "can_set_up": may_set_up(app, ctx).is_ok(),
        "first_run": may_change_online(app, ctx).is_ok() && !run_mode::chosen(&app.root, ctx.kind, &ctx.space),
        "pictures": app.pictures(),
        "ready_goals": goals::ready_goals(ctx),
        "local_files": app.local_files,
        "admin": is_admin(app, ctx),
        "cloud": online_key(app, ctx).map(|k| k.label),
        "run_mode": run_mode::load(&app.root, ctx.kind, &ctx.space).mode,
        "gpu_error": app.gpu_error.lock().ok().and_then(|g| g.clone()),
        "passkey_origin": app.origin,
        "passkeys": app.accounts.lock().ok().and_then(|a| a.find(&ctx.name).map(|acc| acc.passkeys.len())).unwrap_or(0),
    })
}

/// "Try the graphics card again": reloads the model once the card is back, without restarting Maya.
fn retry_gpu(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Result<Value, Refusal> {
    // A reload pauses everyone's answers, so in the office only an administrator may start one.
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can reload the model"));
    }
    let e = engine.ok_or_else(|| refuse("503 Service Unavailable", "No model is loaded"))?;
    // Waits its turn: answers already running finish first.
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse("503 Service Unavailable", &e))?;
    let res = st.ensure_loaded().and_then(|()| st.retry_gpu());
    app.note_engine(&st);
    drop(st);
    res.map(|()| json!({ "ok": true })).map_err(|e| refuse("409 Conflict", &e))
}

// ---------- models ----------

#[derive(Deserialize)]
struct ModelId {
    id: String,
}

#[derive(Deserialize)]
struct ModelFolder {
    path: String,
}

/// The model is shared by everyone, so in the office only an administrator changes it.
fn may_change_models(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can change the model"));
    }
    Ok(())
}

fn model_list(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Value {
    let mut list = models::discover(&app.root, app.models_dir().as_deref());
    models::add_fit(&mut list);
    let current = app.current_model.lock().ok().and_then(|c| c.clone());
    // A busy model is loaded.
    let loaded = engine.is_some_and(|e| e.try_lock().map_or(true, |st| st.engine().is_ok()));
    let rows: Vec<Value> = list
        .iter()
        .map(|(e, dir)| {
            let mut row = json!(e);
            let in_use = current.as_deref().is_some_and(|c| models::same_folder(c, dir));
            row["in_use"] = json!(in_use);
            row["loaded"] = json!(in_use && loaded);
            row["speed"] = json!(app.speeds.lock().ok().and_then(|s| s.of(dir)));
            row
        })
        .collect();
    json!({
        "models": rows,
        "can_change": may_change_models(app, ctx).is_ok(),
        "can_download": app.local_files,
        "idle_minutes": app.setup().idle_minutes,
        "address": app.origin.as_ref().map(|o| format!("{o}/v1")),
    })
}

/// Maya starts with this model next time.
fn remember_model(app: &AppState, dir: &Path) {
    let mut saved = setup::load(&app.root);
    saved.model = Some(dir.to_path_buf());
    if let Err(e) = setup::save(&app.root, &saved) {
        crate::maya::log::error(&e);
    }
}

// ---------- setting up this computer ----------

/// The setup names a program Maya runs. Where an office shares this computer, only its
/// administrator chooses that.
fn may_set_up(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    let office = app.accounts.lock().map_or(true, |a| a.accounts.iter().any(|a| a.kind == AccountKind::Office));
    if !app.local_files || (office && !is_admin(app, ctx)) {
        return Err(refuse("403 Forbidden", "Only the administrator can set up this computer, and only on the computer Maya runs on"));
    }
    Ok(())
}

fn setup_view(app: &AppState, ctx: &Ctx) -> Value {
    if may_set_up(app, ctx).is_err() {
        return json!({ "can_change": false });
    }
    let (now, models_dir) = (app.setup(), app.models_dir());
    let show = |p: &Path| p.display().to_string();
    json!({
        "can_change": true,
        "python": now.python.as_deref().map(show),
        "models_dir": models_dir.as_deref().map(show),
        "voice": now.voice.as_deref().map(show),
        "llama": now.llama.as_deref().map(show),
        "llamas": setup::find_llama(models_dir.as_deref()).iter().map(|p| show(p)).collect::<Vec<_>>(),
        "packages": now.python.as_deref().and_then(|p| setup::packages(p).ok()),
        "pythons": setup::find_pythons().iter().map(|p| show(p)).collect::<Vec<_>>(),
        "voices": models_dir.iter().flat_map(|d| setup::find_voices(d)).map(|p| show(&p)).collect::<Vec<_>>(),
    })
}

#[derive(Deserialize)]
struct SetupReq {
    #[serde(default)]
    python: String,
    #[serde(default)]
    models_dir: String,
    #[serde(default)]
    voice: String,
    #[serde(default)]
    llama: String,
}

/// Checks each part, saves them and uses them at once. Nothing is installed.
fn save_setup(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_set_up(app, ctx)?;
    let bad = |e: String| refuse("400 Bad Request", &e);
    let req: SetupReq = parse(body).map_err(bad)?;
    let python = setup::typed(&req.python).map_err(|e| bad(format!("Python: {e}")))?;
    let models_dir = setup::typed(&req.models_dir).map_err(|e| bad(format!("Models folder: {e}")))?;
    let voice = setup::typed(&req.voice).map_err(|e| bad(format!("Speech model: {e}")))?;
    if models_dir.as_ref().is_some_and(|d| !d.is_dir()) {
        return Err(bad("Models folder: there is no such folder".into()));
    }
    let llama = setup::typed(&req.llama).map_err(|e| bad(format!("llama.cpp: {e}")))?;
    if llama.as_deref().is_some_and(|p| !setup::is_llama(p)) {
        return Err(bad("llama.cpp: choose the file called llama-server.exe".into()));
    }
    let packages = python.as_deref().map(setup::packages).transpose().map_err(bad)?;
    if let Some(dir) = &voice {
        if !setup::is_voice(dir) {
            return Err(bad("Speech model: no Whisper model was found in that folder".into()));
        }
        if !packages.is_some_and(|p| p.voice) {
            return Err(bad("Speech needs a Python that has the packages torch, transformers and numpy. Maya installs nothing by itself".into()));
        }
    }
    let new = Setup { python, models_dir, voice, llama, ..setup::load(&app.root) };
    setup::save(&app.root, &new).map_err(|e| refuse("500 Internal Server Error", &e))?;
    app.use_setup(new);
    Ok(setup_view(app, ctx))
}

fn find_model(app: &AppState, id: &str) -> Result<PathBuf, Refusal> {
    let (_, dir) = models::discover(&app.root, app.models_dir().as_deref())
        .into_iter()
        .find(|(e, _)| e.id == id)
        .ok_or_else(|| refuse("404 Not Found", "No such model"))?;
    // Said before the model in use is given up for one that can't start.
    if !crate::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(&dir) && crate::local_model::program().is_none() {
        return Err(refuse("409 Conflict", crate::local_model::NO_PROGRAM));
    }
    Ok(dir)
}

fn kept(app: &AppState) -> Result<(), Refusal> {
    app.engine_queue.open_to(None).map_err(|e| refuse("409 Conflict", &e))
}

/// Puts another model in use. The caller holds the model, so running answers have finished.
fn switch_held(app: &AppState, st: &mut TefqServerState, dir: &Path, id: &str) -> Result<(), Refusal> {
    let res = st.switch_model(dir, |engine| engine.check());
    if res.is_ok() {
        st.rename(id);
    }
    app.note_engine(st);
    if let Ok(mut current) = app.current_model.lock() {
        *current = st.engine().is_ok().then(|| st.model_dir().to_path_buf());
    }
    // Before the model is free again, so no waiting picture reaches the wrong one.
    app.match_encoders();
    if let Some(h) = &app.harness {
        h.set_promoted_off(app.model_changed());
    }
    let has_model = st.engine().is_ok();
    res.map_err(|e| {
        crate::maya::log::error(&format!("model switch failed: {e}"));
        let now = if has_model { "so the earlier one is still in place" } else { "and no other model is loaded" };
        refuse("409 Conflict", &format!("That model couldn't be used, {now}. See the log for details."))
    })
}

/// Another app asked for a model by name. The owner's choice for the next start stays as it is.
pub(crate) fn switch_for_api(app: &AppState, st: &mut TefqServerState, id: &str) -> Result<(), Refusal> {
    // The API has no accounts, and in an office only an administrator changes the model.
    if app.accounts.lock().map_or(true, |a| a.accounts.iter().any(|a| a.kind == AccountKind::Office)) {
        return Err(refuse("403 Forbidden", "On an office computer only an administrator changes the model, in Maya. Ask for the model \"maya\" to use the one that is loaded"));
    }
    kept(app)?;
    // A goal thinks in several steps and stops when its model is gone.
    if app.goals.lock().map_or(true, |g| g.values().any(|r| r.running)) {
        return Err(refuse("409 Conflict", "A goal is working with the model in use. Ask for the model \"maya\" to use that one, or try again when the goal is done"));
    }
    switch_held(app, st, &find_model(app, id)?, id)
}

fn use_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: ModelId = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let dir = find_model(app, &req.id)?;
    kept(app)?;
    let e = engine.ok_or_else(|| refuse("503 Service Unavailable", "No model is loaded"))?;
    // Waits its turn: answers already running finish first.
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse("503 Service Unavailable", &e))?;
    kept(app)?;
    switch_held(app, &mut st, &dir, &req.id)?;
    drop(st);
    remember_model(app, &dir);
    Ok(json!({ "ok": true }))
}

/// Gives the model's memory back. The next answer loads it again.
fn unload_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    kept(app)?;
    let e = engine.ok_or_else(|| refuse("503 Service Unavailable", "No model is loaded"))?;
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse("503 Service Unavailable", &e))?;
    kept(app)?;
    app.free_memory(&mut st);
    Ok(json!({ "ok": true }))
}

#[derive(Deserialize)]
struct Idle {
    minutes: u32,
}

fn set_idle(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: Idle = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.minutes > 1_440 {
        return Err(refuse("400 Bad Request", "Choose at most a day"));
    }
    let mut saved = setup::load(&app.root);
    saved.idle_minutes = req.minutes;
    setup::save(&app.root, &saved).map_err(|e| refuse("500 Internal Server Error", &e))?;
    if let Ok(mut now) = app.setup.lock() {
        now.idle_minutes = req.minutes;
    }
    Ok(json!({ "ok": true }))
}

#[derive(Deserialize)]
struct DeleteModel {
    id: String,
    /// Typed by the user to confirm.
    name_again: String,
}

fn delete_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Models can be deleted only on the computer Maya runs on"));
    }
    let req: DeleteModel = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    // The model used before a big one has to be there afterwards.
    kept(app)?;
    // A conversion may be reading it.
    if lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?.running {
        return Err(busy());
    }
    // Held until the files are gone, so nobody can start using the model in between.
    let _held = engine.map(|e| acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true)).transpose().map_err(|e| refuse("503 Service Unavailable", &e))?;
    kept(app)?;
    let current = app.current_model.lock().ok().and_then(|c| c.clone());
    models::delete(&app.root, app.models_dir().as_deref(), &req.id, &req.name_again, current.as_deref())
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse("409 Conflict", &e))
}

fn add_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    // A folder path means this computer, so it is accepted only when Maya serves this computer.
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Models can be added only on the computer Maya runs on"));
    }
    let req: ModelFolder = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    models::add(&app.root, app.models_dir().as_deref(), &req.path)
        .map(|id| json!({ "id": id }))
        .map_err(|e| refuse("400 Bad Request", &e))
}

fn remove_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: ModelId = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    models::forget(&app.root, app.models_dir().as_deref(), &req.id)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse("400 Bad Request", &e))
}

fn hardware(app: &AppState) -> Value {
    let d = crate::doctor::DoctorEngine::probe();
    let mb = |b: usize| b / (1024 * 1024);
    let on_cpu = app.gpu_error.lock().ok().and_then(|g| g.clone());
    json!({
        "gpu": d.memory.total_vram_bytes > 0,
        "vram_mb": mb(d.memory.total_vram_bytes),
        "vram_free_mb": mb(d.memory.free_vram_bytes),
        "ram_mb": mb(d.memory.total_ram_bytes),
        "ram_free_mb": mb(d.memory.free_ram_bytes),
        "cpu_threads": d.cpu.logical_cores,
        "device": if on_cpu.is_some() { "processor" } else { "graphics card" },
        "warnings": d.warnings,
    })
}

// ---------- model downloads ----------

/// Downloading writes to this computer, so it needs the same rights as adding a folder.
fn may_download(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Models can be downloaded only on the computer Maya runs on"));
    }
    if run_mode::load(&app.root, ctx.kind, &ctx.space).no_internet {
        return Err(refuse("409 Conflict", "\"No internet at all\" is on, so nothing can be downloaded"));
    }
    Ok(())
}

/// Where downloads and converted models go: beside the model in use, so they are listed.
fn model_home(app: &AppState) -> PathBuf {
    app.models_dir().unwrap_or_else(|| app.root.join("models"))
}

fn busy() -> Refusal {
    refuse("409 Conflict", "A download or conversion is already running")
}

#[derive(Deserialize)]
struct Wanted {
    repo: String,
    /// Empty: only show what the repository has.
    #[serde(default)]
    variant: String,
}

/// Asks the site which models a repository holds and how large they are. Nothing is downloaded
/// until the user agrees to one of them.
fn download_check(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_download(app, ctx)?;
    let req: Wanted = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let repo = req.repo.trim();
    let found = download::list(&*app.fetch, repo).map_err(|e| refuse("502 Bad Gateway", &e))?;
    if req.variant.is_empty() {
        let rows: Vec<Value> = found.iter().map(|v| json!({ "name": v.name, "bytes": v.bytes, "runs_from": models::runs_from_here(v.bytes) })).collect();
        return Ok(json!({ "variants": rows }));
    }
    let variant = found.into_iter().find(|v| v.name == req.variant).ok_or_else(|| refuse("404 Not Found", "That repository has no such model"))?;
    let home = model_home(app);
    std::fs::create_dir_all(&home).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    let free = download::free_bytes(&home);
    let needed = download::still_needed(repo, &variant, &home.join(variant.folder())).map_err(|e| refuse("409 Conflict", &e))?;
    download::check_room(free, needed).map_err(|e| refuse("409 Conflict", &e))?;
    let token = hex(&random_bytes(16).map_err(|e| refuse("500 Internal Server Error", &e))?);
    let answer = json!({ "bytes": variant.bytes, "needed": needed, "free_bytes": free, "checkable": variant.checkable(), "runs_from": models::runs_from_here(variant.bytes), "token": token });
    let mut d = lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?;
    d.offer = Some(Offer { token, repo: repo.into(), variant });
    Ok(answer)
}

#[derive(Deserialize)]
struct DownloadYes {
    token: String,
    /// The user accepted a file the site gives no check value for.
    #[serde(default)]
    unchecked_ok: bool,
}

fn download_start(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_download(app, ctx)?;
    let yes: DownloadYes = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let mut d = lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?;
    if d.running {
        return Err(busy());
    }
    let offer = match d.offer.take() {
        Some(o) if o.token == yes.token => o,
        other => {
            d.offer = other;
            return Err(refuse("409 Conflict", "Check the size first, then start the download"));
        }
    };
    if !offer.variant.checkable() && !yes.unchecked_ok {
        d.offer = Some(offer);
        return Err(refuse("409 Conflict", "This model can't be checked after downloading. Confirm to take it anyway."));
    }
    let dir = model_home(app).join(offer.variant.folder());
    d.running = true;
    d.ready = None;
    d.total = offer.variant.bytes;
    d.done.store(0, Ordering::Relaxed);
    d.stop.store(false, Ordering::Relaxed);
    d.message = format!("Downloading {}", offer.variant.name);
    let (stop, done) = (d.stop.clone(), d.done.clone());
    drop(d);
    let (fetch, state) = (app.fetch.clone(), app.downloads.clone());
    std::thread::spawn(move || {
        let res = download::download_all(&*fetch, &offer.repo, &offer.variant, &dir, &stop, &done);
        let Ok(mut d) = state.lock() else { return };
        d.running = false;
        d.message = match res {
            Ok(()) => {
                // The converter reads one file.
                d.ready = crate::local_model::Gguf::find(&dir).map(|g| g.model).filter(|_| offer.variant.is_one_file());
                "Downloaded. It is in the list; press Use.".into()
            }
            Err(e) => {
                crate::maya::log::error(&format!("model download failed: {e}"));
                e
            }
        };
    });
    Ok(json!({ "ok": true }))
}

fn download_stop(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let d = lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?;
    d.stop.store(true, Ordering::Relaxed);
    Ok(json!({ "ok": true }))
}

fn download_status(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let d = lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(json!({
        "running": d.running,
        "done": d.done.load(Ordering::Relaxed),
        "total": d.total,
        "message": d.message,
        "can_convert": !d.running && d.ready.is_some(),
    }))
}

#[derive(Deserialize)]
struct Convert {
    /// The user's own GGUF file; empty means the one just downloaded.
    #[serde(default)]
    path: String,
}

/// Turns a GGUF file into a model folder Maya can load. Runs on the processor, in the background.
fn convert_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Models can be converted only on the computer Maya runs on"));
    }
    let req: Convert = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let mut d = lock(&app.downloads).map_err(|e| refuse("500 Internal Server Error", &e))?;
    if d.running {
        return Err(busy());
    }
    let typed = req.path.trim().trim_matches('"').trim();
    let source = if typed.is_empty() { d.ready.clone() } else { Some(PathBuf::from(typed)) };
    let source = source
        .filter(|p| p.is_absolute() && p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .ok_or_else(|| refuse("400 Bad Request", "Choose a .gguf file by its full path"))?;
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
    let home = model_home(app);
    let out = home.join(format!("{stem}_tefq"));
    if out.exists() {
        return Err(refuse("409 Conflict", "A model folder with that name already exists"));
    }
    let bytes = std::fs::metadata(&source).map(|m| m.len()).unwrap_or(0);
    let _ = std::fs::create_dir_all(&home);
    if download::free_bytes(&home) < bytes.saturating_add(1 << 30) {
        return Err(refuse("409 Conflict", "Not enough disk space to convert this model"));
    }
    d.running = true;
    d.total = 0;
    d.message = format!("Converting {stem}. This can take several minutes.");
    drop(d);
    let (state, root, listed_by_itself) = (app.downloads.clone(), app.root.clone(), app.models_dir().is_some());
    std::thread::spawn(move || {
        // A conversion that panics on a damaged file must not leave the state "running".
        let res = std::panic::catch_unwind(|| crate::convert::convert_model_to_tefq_shards(&source, &out))
            .unwrap_or_else(|_| Err("the converter stopped on this file".into()))
            .and_then(|_| {
                if listed_by_itself {
                    Ok(())
                } else {
                    models::add(&root, None, &out.display().to_string()).map(drop)
                }
            });
        let Ok(mut d) = state.lock() else { return };
        d.running = false;
        d.message = match res {
            Ok(()) => {
                d.ready = None;
                "Converted. It is in the list; press Use to check it.".into()
            }
            Err(e) => {
                crate::maya::log::error(&format!("model conversion failed: {e}"));
                // `out` did not exist before, so only this conversion's files are removed.
                let _ = std::fs::remove_dir_all(&out);
                "This file couldn't be converted. See the log for details.".into()
            }
        };
    });
    Ok(json!({ "ok": true }))
}

// ---------- chat ----------

#[derive(Deserialize)]
struct ChatReq {
    message: String,
    #[serde(default)]
    cloud: bool,
    /// Spoken conversation: the reply is read aloud, so it must be short.
    #[serde(default)]
    voice: bool,
    /// Pictures for this message (base64 PNG, JPEG or WebP, optionally as a data: URL).
    #[serde(default)]
    images: Vec<String>,
    /// A sound clip for this message (base64 16-bit mono WAV, optionally as a data: URL).
    #[serde(default)]
    audio: Vec<String>,
    /// When set, `images` are frames of one video, taken at these seconds.
    #[serde(default)]
    video_secs: Vec<f32>,
}

pub(crate) const MAX_CHAT_IMAGES: usize = 2;
pub(crate) const NO_EARS: &str = "This model can't hear sound clips";
const MAX_VIDEO_FRAMES: usize = 8;

/// Standard or URL-safe base64, optionally as a data: URL.
fn decode_b64(s: &str) -> Option<Vec<u8>> {
    let b64 = s.split_once("base64,").map_or(s, |(_, b)| b);
    let url: String = b64.trim().trim_end_matches('=').chars().map(|c| match c { '+' => '-', '/' => '_', c => c }).collect();
    passkey::unb64url(&url)
}

/// Decodes chat pictures (or video frames) at the trust boundary: only PNG, JPEG or WebP.
pub(crate) fn decode_images(list: &[String], max: usize) -> Result<Vec<Vec<u8>>, &'static str> {
    if list.len() > max {
        return Err("Send at most two pictures, or one short video, per message");
    }
    list.iter()
        .map(|s| {
            let bytes = decode_b64(s).ok_or("A picture could not be read")?;
            let known = bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
                || (bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP");
            if known { Ok(bytes) } else { Err("Send a PNG, JPEG or WebP picture") }
        })
        .collect()
}

/// (pictures or video frames, sound clips, note for the model when the pictures are video frames).
type Media = (Vec<Vec<u8>>, Vec<Vec<u8>>, Option<String>);

/// Decodes chat sound clips at the trust boundary: at most one WAV recording.
pub(crate) fn decode_audio(list: &[String]) -> Result<Vec<Vec<u8>>, &'static str> {
    if list.len() > 1 {
        return Err("Send one sound clip per message");
    }
    list.iter()
        .map(|a| {
            let wav = decode_b64(a).ok_or("The sound clip could not be read")?;
            check_wav(&wav)?;
            Ok(wav)
        })
        .collect()
}

/// Pictures, video frames and a sound clip, checked at the trust boundary.
fn decode_media(req: &ChatReq) -> Result<Media, &'static str> {
    let video = !req.video_secs.is_empty();
    let images = decode_images(&req.images, if video { MAX_VIDEO_FRAMES } else { MAX_CHAT_IMAGES })?;
    if video && (req.video_secs.len() != images.len() || req.video_secs.iter().any(|t| !t.is_finite() || !(0.0..=3600.0).contains(t))) {
        return Err("Video frames need one time each");
    }
    let audio = decode_audio(&req.audio)?;
    let note = video.then(|| {
        let at: Vec<String> = req.video_secs.iter().map(|t| format!("{t:.1} s")).collect();
        format!("(The pictures are frames of one video, at {}{}.)", at.join(", "), if audio.is_empty() { "" } else { "; the sound clip is its audio" })
    });
    Ok((images, audio, note))
}

/// The first message kept in the prompt: at or after `first`, moving only every `HISTORY_STEP` messages.
fn cut_point(first: usize, len: usize) -> usize {
    first.next_multiple_of(HISTORY_STEP).min(len.saturating_sub(1))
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
    let (mut images, audio, media_note) = match decode_media(&req) {
        Ok(v) => v,
        Err(e) => return json_err(w, "400 Bad Request", e),
    };
    let has_media = !images.is_empty() || !audio.is_empty();
    if has_media && !app.pictures() {
        return json_err(w, "400 Bad Request", "The model running now can't see pictures or hear sound clips. Choose UI-TARS (pictures) or Qwen3-Omni (both) on the Models page, to use them.");
    }
    let settings = run_mode::load(&app.root, ctx.kind, &ctx.space);
    let key = online_key(app, ctx);
    // What was seen on the screen stays on this laptop, whatever the mode.
    let (screen, shot) = take_screen(app, ctx).map_or((None, None), |s| (Some(s.text), s.picture));
    // Online mode has no other choice to make; hybrid goes online only when asked.
    let prefer_online = screen.is_none() && (settings.mode == RunMode::Online || (settings.mode == RunMode::Hybrid && req.cloud));
    if settings.mode == RunMode::Online && key.is_none() && screen.is_none() {
        return json_err(w, "409 Conflict", "Maya is set to work online but has no key yet. Add one in Settings, or choose another mode.");
    }
    let plan = match provider_router::plan(ctx.kind, Task::Chat, key.as_ref().map(|k| k.label.as_str()), prefer_online) {
        Ok(p) => p,
        Err(e) => return json_err(w, "403 Forbidden", e),
    };
    if let (Provider::Cloud(_), Some(key)) = (&plan.provider, &key) {
        if has_media {
            return json_err(w, "400 Bad Request", "Pictures, videos and sound clips stay on this laptop. Switch to the model on this computer to ask about them.");
        }
        return online_chat(app, ctx, &settings, key, &message, w);
    }
    // A picture of the screen needs a model that can see: the one in use, or another one here for this answer.
    let eyes = if shot.is_some() && !app.pictures() { seeing_model(app, ctx) } else { None };
    let saw = shot.as_ref().map(|_| match &eyes {
        Some((id, _)) => format!("Looking at your screen with {id}, because the model in use reads only text. Yours comes back after this answer."),
        None if app.pictures() => "Looked at your screen".to_string(),
        None => WORDS_ONLY.to_string(),
    });
    let on_screen = shot.is_some() && images.is_empty();
    images.extend(shot.filter(|_| app.pictures() || eyes.is_some()));
    let max_tokens = if req.voice { VOICE_MAX_TOKENS } else { CHAT_MAX_TOKENS };
    let doc = mentioned_file(app, ctx, &message);
    // A promoted reader sub-agent reads a long file in parts; only its short notes reach the prompt.
    let reader = match &doc {
        Some((_, Ok(text))) if text.chars().count() > DOC_CHARS_IN_CHAT => app.harness.as_ref().and_then(|h| h.select("doc_qa", "", &message).subagent),
        _ => None,
    };
    // A small model invents a summary of a file it never saw; answer this case without it.
    if doc.is_none() && asks_about_missing_doc(&message) {
        let text = "I can't find that file in your Drive, so I can't read it. Upload it in Drive, then ask again.";
        sse_start(w)?;
        sse(w, &json!({ "delta": text }));
        sse(w, &json!({ "done": true, "text": text, "truncated": false, "tok_per_sec": 0.0 }));
        return Ok(());
    }
    // "open downloads": a desktop action the user must allow; the model is not involved. Once a look
    // was taken for this question, only its answer is left: another offer here would look forever.
    supersede(app, ctx);
    let offer = if screen.is_some() { Ok(None) } else { desktop_offer(app, ctx, doc.is_none(), &message) };
    let offer = match offer {
        Ok(o) => o,
        Err((status, v)) => return json_err(w, status, v["error"].as_str().unwrap_or("Not allowed")),
    };
    if let Some(offer) = offer {
        sse_start(w)?;
        let text = format!("{}?", offer["summary"].as_str().unwrap_or_default());
        sse(w, &json!({ "desktop": offer }));
        sse(w, &json!({ "done": true, "text": text, "truncated": false, "tok_per_sec": 0.0 }));
        return Ok(());
    }

    // History lives in the session (memory only).
    let mut taste = Taste::load(&ctx.space);
    let profile = taste.profile();
    taste.observe(&message, now_unix() / 86_400);
    if let Err(e) = taste.save(&ctx.space) {
        crate::maya::log::error(&format!("taste not saved: {e}"));
    }
    let (mut msgs, conv_id) = {
        let mut sessions = lock(&app.sessions)?;
        let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
            return json_err(w, "401 Unauthorized", "Your session has ended. Please sign in again");
        };
        let conv_id = s.conv_id;
        s.history.push(OpenAiChatMessage { role: "user".into(), content: message.clone() });
        let model_floor = s.history.len().saturating_sub(HISTORY_MESSAGES);
        let mut system = format!("{IDENTITY}\n{}", profile.system_preamble);
        if req.voice {
            system.push_str("\nThis is a spoken conversation: answer in one or two short sentences with only what matters most. No lists, no markdown.");
        }
        // Prompt and answer share the context: keep the newest turns that fit (capped at HISTORY_MESSAGES for the model), then the file.
        let context = app.context.load(Ordering::Relaxed);
        let budget = context.saturating_sub(max_tokens + 64) * CHARS_PER_TOKEN;
        let mut first = s.history.len().saturating_sub(1);
        let mut used = system.len() + s.history.last().map_or(0, |m| m.content.len());
        let reserve = (if doc.is_some() { DOC_CHARS_IN_CHAT + 200 } else { 0 }) + screen.as_ref().map_or(0, |t| t.len() + 300);
        while first > model_floor && used + s.history[first - 1].content.len() <= budget.saturating_sub(reserve) {
            first -= 1;
            used += s.history[first].content.len();
        }
        first = cut_point(first, s.history.len());
        if used > budget {
            s.history.pop();
            return json_err(w, "413 Payload Too Large", "That message is too long for the local model. Shorten it or split it");
        }
        match &doc {
            Some((name, Ok(_))) if reader.is_some() => system.push_str(&format!(
                "\n\nNotes from the user's file \"{name}\" (read on this laptop in parts):\n{DIGEST_SLOT}\nAnswer from these notes. If the answer is not in them, say so."
            )),
            Some((name, Ok(text))) => {
                let room = (budget - used).saturating_sub(200).min(DOC_CHARS_IN_CHAT);
                let part: String = text.chars().take(room).collect();
                let cut = if part.len() < text.len() { ", first part only" } else { "" };
                system.push_str(&format!("\n\nThe user's file \"{name}\" (read on this laptop{cut}):\n<<<\n{part}\n>>>\nAnswer from this text. If the answer is not in it, say so."));
            }
            Some((name, Err(e))) => system.push_str(&format!(
                "\n\nThe user mentioned the file \"{name}\", but it could not be read ({e}). Say that in one sentence; do not guess what it contains."
            )),
            None => {}
        }
        if let Some(text) = &screen {
            let room = budget.saturating_sub(used).saturating_sub(300).min(computer::SCREEN_CHARS);
            let part: String = text.chars().take(room).collect();
            system.push_str(&format!(
                "\n\nThe user allowed you to look at their screen just now. This is what is on it, read on this laptop (open windows, then the words on the screen):\n<<<\n{part}\n>>>\n{} Answer the question in plain words: say what it is, then what you can tell about it. If you are not sure what something is, say what it looks like and that you are not sure.",
                if images.is_empty() { "You can see this text." } else { "You can also see the picture of the screen that comes with the question: look at the picture first, and use the text to read names in it." }
            ));
            if let Some((first, _)) = computer::after_look(&message) {
                let part = if first.is_empty() { "say in one or two sentences what is on the screen that matters for it".into() } else { format!("\u{201c}{first}\u{201d}") };
                system.push_str(&format!("\nThe message asks for more than you can do in words. Do only this now: {part}. Right after your answer Maya asks the user whether to do the rest on the computer, so don't do the rest here and never say that it is done."));
            }
        }
        let mut msgs = vec![OpenAiChatMessage { role: "system".into(), content: system }];
        msgs.extend(s.history[first..].iter().cloned());
        (msgs, conv_id)
    };

    sse_start(w)?;
    if let Some((name, text)) = &doc {
        sse(w, &json!({ "doc": name, "readable": text.is_ok() }));
    }
    if let (Some(spec), Some((name, Ok(text)))) = (&reader, &doc) {
        let mut guard = match lock_engine(app, engine, w) {
            Ok(g) => g,
            Err(e) => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
        };
        let st = &mut *guard;
        sse(w, &json!({ "reading": name }));
        let mut agent = EngineAgent::new(st.engine_mut()?, 0.0);
        let mut keep = || sse_keepalive(w);
        let notes = match subagent::digest_cancellable(&mut agent, spec, name, text, &message, &mut keep) {
            Ok(d) => d.text,
            Err(e) if e.contains("cancelled") => return Ok(()),
            Err(e) => format!("(The file could not be read in parts: {e})"),
        };
        msgs[0].content = msgs[0].content.replace(DIGEST_SLOT, &notes);
    }
    if let Some(saw) = &saw {
        sse(w, &json!({ "saw": saw }));
    }
    // The other model is loaded before the picture is read, and stays held until yours is back.
    let (mut held, mut back) = (None, None);
    if let Some((id, dir)) = &eyes {
        sse(w, &json!({ "reading": "your screen" }));
        let mut guard = match lock_engine(app, engine, w) {
            Ok(g) => g,
            Err(e) => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
        };
        let yours = (guard.model_dir().to_path_buf(), guard.model_id.clone());
        if switch_held(app, &mut guard, dir, id).is_ok() {
            back = Some(yours);
        } else {
            images.clear();
            sse(w, &json!({ "saw": WORDS_ONLY }));
        }
        held = Some(guard);
    }
    let look = if images.is_empty() && audio.is_empty() {
        None
    } else {
        let what = if on_screen { "your screen" } else if media_note.is_some() { "your video" } else if images.is_empty() { "your sound clip" } else { "your picture" };
        sse(w, &json!({ "reading": what }));
        let mut turns: Vec<(String, String)> = msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
        if let (Some(note), Some(last)) = (&media_note, turns.last_mut()) {
            last.1 = format!("{note}\n{}", last.1);
        }
        match app.look(turns, images, audio, &mut || sse_keepalive(w)) {
            Ok(r) => Some(r),
            Err(e) if e == NO_EARS => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
            Err(e) => {
                crate::maya::log::error(&format!("reading {what} failed: {e}"));
                sse(w, &json!({ "error": format!("Maya couldn't read {what}; see server log") }));
                return Ok(());
            }
        }
    };
    let halts = app.halts.load(Ordering::SeqCst);
    let halted = || app.halts.load(Ordering::SeqCst) != halts;
    let mut guard = match held.map_or_else(|| lock_engine(app, engine, w), Ok) {
        Ok(g) => g,
        Err(e) => {
            sse(w, &json!({ "error": e }));
            return Ok(());
        }
    };
    let st = &mut *guard;
    let cfg = TefqGenerateConfig { max_tokens, greedy: profile.temperature <= 1e-6, temperature: profile.temperature, seed: 42 };
    let engine = match st.engine_mut() {
        Ok(e) => e,
        Err(msg) => {
            sse(w, &json!({ "error": msg }));
            return Ok(());
        }
    };
    // Replies to people are never steered; emotion vectors are for the office agents only.
    let res = engine.set_steering(Vec::new()).and_then(|()| {
        if let Some(look) = &look {
            app.still_in_use(look)?;
        }
        let mut on_text = |d: &str| {
            let there = if d.is_empty() { sse_keepalive(w) } else { sse(w, &json!({ "delta": d })) };
            there && !halted()
        };
        engine.chat(&msgs, look.as_ref().map(|l| &l.seen), &cfg, Some(&mut on_text))
    });
    // Steering is per request: never let one user's state leak into the next request.
    let _ = engine.set_steering(Vec::new());
    let back = back.map(|yours| (yours, guard));
    match res {
        Ok(r) => {
            save_assistant_reply(app, ctx, conv_id, &r.text);
            // Hit the length limit: the UI offers "Continue" instead of a silently cut answer.
            let truncated = r.generated_count >= max_tokens;
            let next = screen.as_ref().and_then(|_| after_look_offer(app, ctx, &message, &r.text));
            sse(w, &json!({ "done": true, "text": r.text, "truncated": truncated, "tok_per_sec": r.telemetry.decode_tok_per_sec, "desktop": next }));
        }
        Err(_) if halted() => {
            sse(w, &json!({ "error": "Stopped with Ctrl+Alt+Esc" }));
        }
        Err(e) => {
            crate::maya::log::error(&format!("generation failed: {e}"));
            sse(w, &json!({ "error": "Generation failed; see server log" }));
        }
    }
    // The page has its answer; other questions wait in line until this is done.
    if let Some(((dir, id), mut guard)) = back {
        // Its own message is in the log; the seeing model then stays in use.
        let _ = switch_held(app, &mut guard, &dir, &id);
    }
    Ok(())
}

const WORDS_ONLY: &str = "No model here can see pictures right now, so this answer comes from the words on your screen. For pictures, choose UI-TARS or Qwen3-Omni on the Models page.";

/// The smallest model on this computer that takes pictures, if it may be borrowed for one answer.
fn seeing_model(app: &AppState, ctx: &Ctx) -> Option<(String, PathBuf)> {
    may_change_models(app, ctx).ok()?;
    kept(app).ok()?;
    // A goal thinks in several steps and stops when its model is gone.
    if app.goals.lock().map_or(true, |g| g.values().any(|r| r.running)) {
        return None;
    }
    let all = models::discover(&app.root, app.models_dir().as_deref());
    let (e, _) = all.into_iter().filter(|(_, d)| crate::local_model::reads_pictures(d)).min_by_key(|(e, _)| e.bytes)?;
    find_model(app, &e.id).ok().map(|dir| (e.id, dir))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SavedChat {
    id: String,
    title: String,
    updated_at: u64,
    messages: Vec<OpenAiChatMessage>,
}

fn chats_dir(ctx: &Ctx) -> PathBuf {
    ctx.space.join("chats")
}

fn valid_chat_id(id: &str) -> bool {
    (1..=48).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

const MAX_SAVED_CHAT_BYTES: usize = 1_048_576;
const CHAT_TRIM_NOTE: &str = "Earlier messages were removed (size limit)";

fn chat_tmp_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.json.tmp"))
}

fn trim_chat_to_1mb(doc: &mut SavedChat) -> Option<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(doc).ok()?;
    if bytes.len() <= MAX_SAVED_CHAT_BYTES {
        return Some(bytes);
    }
    let has_note = doc.messages.first().is_some_and(|m| m.content == CHAT_TRIM_NOTE);
    if has_note && doc.messages.len() > 1 {
        doc.messages.remove(0);
    }
    while !doc.messages.is_empty() {
        doc.messages.remove(0);
        let mut candidate = vec![OpenAiChatMessage { role: "assistant".into(), content: CHAT_TRIM_NOTE.into() }];
        candidate.extend(doc.messages.iter().cloned());
        let test_doc = SavedChat {
            id: doc.id.clone(),
            title: doc.title.clone(),
            updated_at: doc.updated_at,
            messages: candidate,
        };
        if let Ok(b) = serde_json::to_vec_pretty(&test_doc) {
            if b.len() <= MAX_SAVED_CHAT_BYTES {
                doc.messages = test_doc.messages;
                return Some(b);
            }
            bytes = b;
        }
    }
    let _ = bytes;
    serde_json::to_vec_pretty(doc).ok()
}

fn save_assistant_reply(app: &AppState, ctx: &Ctx, conv_id: u64, reply: &str) {
    let snapshot: Option<(String, Vec<OpenAiChatMessage>)> = (|| {
        let mut sessions = app.sessions.lock().ok()?;
        let s = sessions.get_mut(&ctx.token, Instant::now())?;
        if s.conv_id != conv_id {
            return None;
        }
        s.history.push(OpenAiChatMessage { role: "assistant".into(), content: reply.to_string() });
        if s.active_chat_id.is_none() {
            if let Ok(b) = random_bytes(8) {
                s.active_chat_id = Some(hex(&b));
            }
        }
        s.active_chat_id.clone().map(|id| (id, s.history.clone()))
    })();
    if let Some((id, messages)) = snapshot {
        if valid_chat_id(&id) {
            let dir = chats_dir(ctx);
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{id}.json"));
            let existing_title = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<SavedChat>(&s).ok())
                .map(|c| c.title);
            let title = existing_title.unwrap_or_else(|| {
                let first = messages.iter().find(|m| m.role == "user").map(|m| m.content.trim()).unwrap_or("New chat");
                first.chars().take(48).collect()
            });
            let mut doc = SavedChat { id: id.clone(), title, updated_at: now_unix(), messages };
            if let Some(bytes) = trim_chat_to_1mb(&mut doc) {
                let tmp = chat_tmp_path(&dir, &id);
                if std::fs::write(&tmp, bytes).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            }
        }
    }
}

fn list_chats(ctx: &Ctx) -> Result<Value, Refusal> {
    let dir = chats_dir(ctx);
    let mut items = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(&path) {
                if let Ok(c) = serde_json::from_str::<SavedChat>(&s) {
                    items.push(json!({ "id": c.id, "title": c.title, "updated_at": c.updated_at }));
                }
            }
        }
    }
    items.sort_by(|a, b| b["updated_at"].as_u64().cmp(&a["updated_at"].as_u64()));
    Ok(json!({ "chats": items }))
}

fn open_chat(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse("400 Bad Request", "Invalid chat id"));
    }
    let path = chats_dir(ctx).join(format!("{id}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|_| refuse("404 Not Found", "Chat not found"))?;
    let c: SavedChat = serde_json::from_str(&raw).map_err(|_| refuse("500 Internal Server Error", "Chat file is damaged"))?;
    let mut sessions = lock(&app.sessions).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
        return Err(refuse("401 Unauthorized", "Your session ended. Sign in again."));
    };
    s.history = c.messages.clone();
    s.conv_id = s.conv_id.wrapping_add(1);
    s.active_chat_id = Some(c.id.clone());
    serde_json::to_value(c).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))
}

fn rename_chat(ctx: &Ctx, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse("400 Bad Request", "Invalid chat id"));
    }
    #[derive(Deserialize)]
    struct RenameReq {
        title: String,
    }
    let req: RenameReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let title = req.title.trim();
    if title.is_empty() || title.chars().count() > 80 {
        return Err(refuse("400 Bad Request", "Title must be 1-80 characters"));
    }
    let dir = chats_dir(ctx);
    let path = dir.join(format!("{id}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|_| refuse("404 Not Found", "Chat not found"))?;
    let mut c: SavedChat = serde_json::from_str(&raw).map_err(|_| refuse("500 Internal Server Error", "Chat file is damaged"))?;
    c.title = title.to_string();
    let bytes = serde_json::to_vec_pretty(&c).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    let tmp = chat_tmp_path(&dir, id);
    std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &path)).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    Ok(json!({ "ok": true, "title": c.title }))
}

fn delete_chat(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse("400 Bad Request", "Invalid chat id"));
    }
    let path = chats_dir(ctx).join(format!("{id}.json"));
    if !path.exists() {
        return Err(refuse("404 Not Found", "Chat not found"));
    }
    std::fs::remove_file(&path).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    if let Ok(mut sessions) = app.sessions.lock() {
        if let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) {
            if s.active_chat_id.as_deref() == Some(id) {
                s.active_chat_id = None;
                s.history.clear();
                s.conv_id = s.conv_id.wrapping_add(1);
            }
        }
    }
    Ok(json!({ "ok": true }))
}

fn chat_reset(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    let mut sessions = lock(&app.sessions).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
        return Err(refuse("401 Unauthorized", "Your session ended. Sign in again."));
    };
    s.history.clear();
    s.conv_id = s.conv_id.wrapping_add(1);
    s.active_chat_id = None;
    Ok(json!({ "ok": true }))
}

/// "summarise report.pdf": the message asks Maya to read a document by file name.
fn asks_about_missing_doc(message: &str) -> bool {
    const DOC_EXTS: [&str; 11] = ["pdf", "doc", "docx", "txt", "md", "csv", "xls", "xlsx", "ppt", "pptx", "rtf"];
    let lower = message.to_lowercase();
    let reading = ["summar", "read", "open", "explain", "analy", "review", "what does", "what is in", "tell me about"].iter().any(|v| lower.contains(v));
    let names_doc = lower.split_whitespace().any(|w| {
        let w = w.trim_matches(|c: char| "\"'“”‘’()[]{},;:!?.".contains(c));
        w.rsplit_once('.').is_some_and(|(stem, ext)| !stem.is_empty() && DOC_EXTS.contains(&ext))
    });
    reading && names_doc
}

/// A Drive file the message names ("summarise Lab07.pdf"), with its text or why it cannot be read.
/// The longest matching name wins; names are matched with or without the extension.
fn mentioned_file(app: &AppState, ctx: &Ctx, message: &str) -> Option<(String, Result<String, String>)> {
    let lower = message.to_lowercase();
    let mut bases = vec![ctx.space.join("drive")];
    if ctx.kind == AccountKind::Office {
        bases.push(app.org_dir().join("drive"));
    }
    let mut best: Option<(usize, PathBuf, String)> = None;
    for base in &bases {
        for rel in drive::files(base, 2000) {
            let name = rel.rsplit('/').next().unwrap_or(&rel).to_lowercase();
            let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
            let hit = if lower.contains(&name) {
                name.len()
            } else if stem.chars().count() >= 6 && lower.contains(stem) {
                stem.len()
            } else {
                0
            };
            if hit >= 4 && !matches!(&best, Some((h, ..)) if *h >= hit) {
                best = Some((hit, base.clone(), rel));
            }
        }
    }
    let (_, base, rel) = best?;
    let name = rel.rsplit('/').next().unwrap_or(&rel).to_string();
    let text = if drive::is_document(&rel) {
        match app.python() {
            Some(py) => drive::resolve(&base, &rel).and_then(|p| drive::document_text(&py, &p, DOC_READ_CHARS)),
            None => Err("reading PDF, Word and Excel files needs Python on this computer".into()),
        }
    } else if drive::is_text_path(&rel) {
        drive::read_text(&base, &rel).and_then(|t| t.ok_or_else(|| "it is not a text file".to_string()))
    } else {
        Err("only text, PDF, Word (.docx) and Excel (.xlsx) files can be read".into())
    };
    Some((name, text))
}

/// The office's private terms. A list that can't be read is an error: "no terms" would send them out.
fn org_terms(app: &AppState) -> Result<Vec<String>, String> {
    match std::fs::read_to_string(app.org_dir().join("terms.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "The company's private terms can't be read. An administrator has to save them again".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("The company's private terms can't be opened: {e}")),
    }
}

/// The words this account never sends out.
fn private_terms(app: &AppState, ctx: &Ctx) -> Result<Vec<String>, String> {
    match ctx.kind {
        AccountKind::Office => org_terms(app),
        AccountKind::Personal => Ok(Vec::new()),
    }
}

/// A chat message answered online: scrubbed, checked and logged by `online::send`.
fn online_chat<W: Write>(app: &AppState, ctx: &Ctx, settings: &RunSettings, key: &KeyInfo, message: &str, w: &mut W) -> Result<(), String> {
    let terms = match private_terms(app, ctx) {
        Ok(terms) => terms,
        Err(why) => return json_err(w, "409 Conflict", &why),
    };
    let scrubbed = scrub::scrub(message, &terms);
    let env = RoutingEnvelope { payload: scrubbed.text, node_ids: Vec::new(), map: scrubbed.map };
    let to = match key.kind {
        ProviderKind::MyServer => Thinking::MyServer { id: key.id.clone(), model: key.model.clone() },
        // `online_key` returns only models elsewhere.
        ProviderKind::ApiKey | ProviderKind::LocalServer | ProviderKind::Videos => Thinking::Online { provider: key.id.clone(), model: key.model.clone() },
    };
    let most = env.payload.len() / 4 + ONLINE_MAX_TOKENS as usize;
    if let Err(why) = spend::allow(&keys_dir(app, ctx), now_unix(), "", 0.0, key.price, most) {
        return json_err(w, "409 Conflict", &why);
    }
    // Only history that stays on this computer is used; the provider gets this message alone.
    let conv_id = {
        let mut sessions = lock(&app.sessions)?;
        let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
            return json_err(w, "401 Unauthorized", "Your session has ended. Please sign in again");
        };
        s.history.push(OpenAiChatMessage { role: "user".into(), content: message.to_string() });
        s.conv_id
    };
    let sent = online::send(&ctx.space, &keys_dir(app, ctx), settings, &to, &env, ONLINE_MAX_TOKENS, ctx.flagged.is_some(), &*app.transport);
    match sent {
        Ok(reply) => {
            if let Some(price) = key.price {
                let tokens = if reply.tokens > 0 { reply.tokens as usize } else { most };
                if let Err(e) = spend::record(&keys_dir(app, ctx), now_unix(), "", spend::cost(price, tokens)) {
                    crate::maya::log::error(&e);
                }
            }
            save_assistant_reply(app, ctx, conv_id, &reply.text);
            sse_start(w)?;
            sse(w, &json!({ "delta": reply.text }));
            sse(w, &json!({ "done": true, "text": reply.text, "truncated": false, "tok_per_sec": 0.0 }));
            Ok(())
        }
        Err(SendError::Flagged(reason)) => {
            flag_session(app, &ctx.token, &reason.to_string());
            json_err(w, "403 Forbidden", &format!("Blocked, and this session is now flagged: {reason}"))
        }
        Err(SendError::NotAllowed(why)) => json_err(w, "409 Conflict", &why),
        Err(SendError::Failed(why)) => {
            crate::maya::log::error(&format!("online chat failed: {why}"));
            json_err(w, "502 Bad Gateway", &why)
        }
    }
}

// ---------- what Maya has learned (each account sees only its own) ----------

fn taste_view(t: &Taste) -> Value {
    json!({ "length": t.length, "avoid": t.avoid, "paused": t.paused, "topics": t.top() })
}

fn change_taste(ctx: &Ctx, change: impl FnOnce(&mut Taste)) -> Result<Value, Refusal> {
    let mut t = Taste::load(&ctx.space);
    change(&mut t);
    t.save(&ctx.space).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(taste_view(&t))
}

#[derive(Deserialize)]
struct StatedTaste {
    length: Length,
    #[serde(default)]
    avoid: String,
    #[serde(default)]
    paused: bool,
}

fn save_taste(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let s: StatedTaste = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if s.avoid.chars().count() > 200 {
        return Err(refuse("400 Bad Request", "Keep \"avoid\" under 200 characters"));
    }
    change_taste(ctx, |t| {
        t.length = s.length;
        t.avoid = s.avoid.trim().to_string();
        t.paused = s.paused;
    })
}

// ---------- where AI runs ----------

/// Keys are personal, or shared by the whole office and managed by its administrator.
fn keys_dir(app: &AppState, ctx: &Ctx) -> PathBuf {
    match ctx.kind {
        AccountKind::Office => app.org_dir(),
        AccountKind::Personal => ctx.space.clone(),
    }
}

/// The key online requests use, if the run mode allows going online at all.
fn online_key(app: &AppState, ctx: &Ctx) -> Option<KeyInfo> {
    let s = run_mode::load(&app.root, ctx.kind, &ctx.space);
    if s.mode == RunMode::Offline || s.no_internet {
        return None;
    }
    // shortcut: chat uses the first key; goals choose per agent.
    keys::list(&keys_dir(app, ctx)).into_iter().find(|k| k.kind.is_model_away())
}

fn spend_view(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    let dir = keys_dir(app, ctx);
    let caps = spend::load_caps(&dir).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let spent = spend::month_total(&dir, now_unix()).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(json!({
        "per_goal_cents": caps.per_goal_cents,
        "per_month_cents": caps.per_month_cents,
        "spent_cents": spent,
        "can_change": may_change_online(app, ctx).is_ok(),
    }))
}

fn set_spend(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    let caps: spend::Caps = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    spend::save_caps(&keys_dir(app, ctx), &caps)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse("400 Bad Request", &e))
}

/// The Doctor: hardware numbers and plain rules. It never sees what anyone is working on.
fn doctor_advice(app: &AppState, ctx: &Ctx) -> Value {
    let mut list = models::discover(&app.root, app.models_dir().as_deref());
    models::add_fit(&mut list);
    let fits: Vec<models::Fit> = list.iter().filter_map(|(e, _)| e.fit).collect();
    let best = [models::Fit::Fits, models::Fit::Slow, models::Fit::WontFit].into_iter().find(|f| fits.contains(f));
    let has_key = keys::list(&keys_dir(app, ctx)).iter().any(|k| k.kind.is_model_away());
    let free_ram = crate::doctor::DoctorEngine::probe().memory.free_ram_bytes / (1024 * 1024);
    let (mode, lines) = advice::recommend(best, has_key, free_ram);
    json!({ "mode": mode, "advice": lines })
}

fn may_change_online(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can change where AI runs"));
    }
    Ok(())
}

fn run_mode_view(app: &AppState, ctx: &Ctx) -> Value {
    let s = run_mode::load(&app.root, ctx.kind, &ctx.space);
    json!({
        "mode": s.mode,
        "no_internet": s.no_internet,
        "keys": keys::list(&keys_dir(app, ctx)),
        "can_change": may_change_online(app, ctx).is_ok(),
    })
}

fn set_run_mode(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    let s: RunSettings = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    run_mode::save(&app.root, ctx.kind, &ctx.space, &s)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse("500 Internal Server Error", &e))
}

#[derive(Deserialize)]
struct NewKey {
    kind: ProviderKind,
    label: String,
    base_url: String,
    model: String,
    /// A local server may need none.
    #[serde(default)]
    key: String,
    #[serde(default)]
    price: Option<f32>,
}

fn add_key(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    // The parse error could quote the body, which holds the key.
    let k: NewKey = serde_json::from_slice(body).map_err(|_| refuse("400 Bad Request", "Fill in every field"))?;
    // It makes this computer call one of its own ports, so only someone at this computer may add it.
    if k.kind == ProviderKind::LocalServer && !app.local_files {
        return Err(refuse("403 Forbidden", "A local server can be added only on the computer Maya runs on"));
    }
    let dir = keys_dir(app, ctx);
    keys::add(&dir, k.kind, &k.label, &k.base_url, &k.model, &k.key)
        .and_then(|info| {
            keys::set_price(&dir, &info.id, k.price).inspect_err(|_| {
                let _ = keys::remove(&dir, &info.id);
            })?;
            Ok(json!(keys::find(&dir, &info.id)))
        })
        .map_err(|e| refuse("400 Bad Request", &e))
}

fn remove_key(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    keys::remove(&keys_dir(app, ctx), id)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse("404 Not Found", &e))
}

// ---------- voice ----------

fn voice(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let on = || app.mic_on(&ctx.user_id);
    let muted = || refuse("409 Conflict", crate::maya::voice::MUTED);
    if !on() {
        return Err(muted());
    }
    let window = app.mics.lock().ok().and_then(|m| m.live.get(&ctx.user_id).map(|(_, w)| w.clone())).unwrap_or_default();
    app.mic_state(&ctx.user_id, "transcribing", &window);
    let heard = app.hear(body, &app.hearing, || {
        // Asked once the helper is ready: from here on, switching off ends it.
        if let Ok(mut m) = app.mics.lock() {
            m.hearing = Some(ctx.user_id.clone());
        }
        on()
    });
    if let Ok(mut m) = app.mics.lock() {
        m.hearing = None;
    }
    app.mic_state(&ctx.user_id, "idle", &window);
    // Switched off meanwhile: whatever was heard is dropped here too.
    if !on() {
        return Err(muted());
    }
    heard.map(|(text, language)| json!({ "text": text, "language": language })).map_err(|(status, msg)| refuse(status, &msg))
}

#[derive(Deserialize)]
struct MicReq {
    /// The switch.
    #[serde(default)]
    on: Option<bool>,
    /// What a window does with the microphone now.
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    window: String,
}

fn mic_report(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: MicReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.window.len() > 40 {
        return Err(refuse("400 Bad Request", "No such window"));
    }
    if let Some(on) = req.on {
        app.switch_mics(std::slice::from_ref(&ctx.user_id), on);
    }
    match req.state.as_deref() {
        None => {}
        Some(s @ ("idle" | "listening")) => app.mic_state(&ctx.user_id, s, &req.window),
        Some(_) => return Err(refuse("400 Bad Request", "No such state")),
    }
    Ok(app.mic_view(&ctx.user_id))
}

/// Tells a window what the microphone does, the moment it changes.
fn mic_live<W: Write>(app: &AppState, ctx: &Ctx, w: &mut W) -> Result<(), String> {
    sse_start(w)?;
    let (began, mut last) = (Instant::now(), None);
    // The page asks again after this, so a window that is gone never keeps a connection for long.
    while began.elapsed() < Duration::from_secs(10 * 60) {
        if lock(&app.sessions)?.get_mut(&ctx.token, Instant::now()).is_none() {
            return Ok(());
        }
        let version = lock(&app.mics)?.version;
        let there = if last == Some(version) { sse_keepalive(w) } else { sse(w, &app.mic_view(&ctx.user_id)) };
        if !there {
            return Ok(());
        }
        last = Some(version);
        let held = lock(&app.mics)?;
        drop(app.mics_changed.wait_timeout_while(held, Duration::from_secs(10), |m| m.version == version).map_err(|e| e.to_string())?);
    }
    Ok(())
}

impl AppState {
    /// Local Whisper for other apps (`/v1/audio/transcriptions`, DeskDive), which have their own microphone.
    pub fn transcribe_wav(&self, body: &[u8]) -> Result<(String, Option<String>), (&'static str, String)> {
        self.hear(body, &Default::default(), || true)
    }

    fn hear(&self, body: &[u8], now: &crate::maya::voice::InFlight, wanted: impl Fn() -> bool) -> Result<(String, Option<String>), (&'static str, String)> {
        check_wav(body).map_err(|e| ("400 Bad Request", e.to_string()))?;
        let mut guard = self.voice.lock().map_err(|_| ("500 Internal Server Error", "voice lock poisoned".to_string()))?;
        let v = guard
            .as_mut()
            .ok_or(("503 Service Unavailable", "Voice is not set up. Choose a speech model in Settings, under This computer".to_string()))?;
        v.transcribe(body, now, &wanted).map_err(|e| {
            if !wanted() {
                return ("409 Conflict", crate::maya::voice::MUTED.to_string());
            }
            crate::maya::log::error(&format!("voice failed: {e}"));
            ("500 Internal Server Error", "Speech recognition failed; see server log".to_string())
        })
    }
}

// ---------- jobs ----------

#[derive(Deserialize, serde::Serialize, Clone, Default)]
struct JobReq {
    kind: String,
    task: String,
    /// Code the user pasted for the code team to fix.
    #[serde(default)]
    code: String,
    /// The document to explain.
    #[serde(default)]
    text: String,
    /// Run Inspector tests in the Python sandbox (executes model-written code).
    #[serde(default)]
    run_tests: bool,
    /// A human approved this task (Vak approval rules, Graph1 irreversible steps).
    #[serde(default)]
    approved: bool,
    /// Office non-admin employee confirmed an irreversible step to send to an administrator.
    #[serde(default)]
    submit_for_approval: bool,
    /// File the code came from (IDE); picks the language and is named in the prompt.
    #[serde(default)]
    path: String,
    /// Code team: write a plan for the user to review instead of code.
    #[serde(default)]
    plan_only: bool,
    /// Canvas visual mode: chart, table, timeline, or flow.
    #[serde(default)]
    mode: String,
}

/// Language the code team writes, from the file extension. Unknown or empty means Python.
fn language_of(path: &str) -> &'static str {
    match path.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref() {
        Some("js" | "mjs" | "jsx") => "JavaScript",
        Some("ts" | "tsx") => "TypeScript",
        Some("rs") => "Rust",
        Some("html" | "htm") => "HTML",
        Some("css" | "scss") => "CSS",
        Some("go") => "Go",
        Some("java") => "Java",
        Some("cs") => "CSharp",
        Some("php") => "PHP",
        Some("rb") => "Ruby",
        Some("cpp" | "cc" | "cxx" | "hpp") => "C++",
        Some("c" | "h") => "C",
        _ => "Python",
    }
}

fn task_for(kind: JobKind) -> Task {
    match kind {
        JobKind::Agents => Task::AgentTeam,
        JobKind::CodeFix => Task::CodeFix,
        JobKind::Doc => Task::Doc,
    }
}

const MAX_APPROVALS_PER_USER: usize = 5;
const MAX_APPROVALS_TOTAL: usize = 50;

fn queue_pending_approval(
    app: &AppState,
    ctx: &Ctx,
    req: &JobReq,
    task: &str,
    rule_title: String,
    rule_id: String,
) -> Result<String, Refusal> {
    let mut pa = locked(&app.pending_approvals)?;
    if let Some(existing) = pa.iter().find(|p| p.requester_id == ctx.user_id && same_request(&p.req, req)) {
        return Ok(existing.id.clone());
    }
    if pa.iter().filter(|p| p.requester_id == ctx.user_id).count() >= MAX_APPROVALS_PER_USER {
        return Err(refuse("429 Too Many Requests", "You already have 5 requests waiting for an administrator"));
    }
    if pa.len() >= MAX_APPROVALS_TOTAL {
        return Err(refuse("429 Too Many Requests", "Too many requests are waiting for an administrator (50 max)"));
    }
    let id = hex(&random_bytes(8).map_err(|e| refuse("500 Internal Server Error", &e))?);
    let task_preview: String = task.chars().take(300).collect();
    pa.push(PendingApproval {
        id: id.clone(),
        requester_id: ctx.user_id.clone(),
        requester_name: ctx.name.clone(),
        rule_title,
        rule_id,
        task: task_preview,
        created_at: now_unix(),
        req: req.clone(),
    });
    save_pending_approvals(&app.root, &pa)?;
    Ok(id)
}

fn start_job(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, req: JobReq) -> Result<String, Refusal> {
    start_job_as(app, engine, ctx, req, None)
}

/// What the company's rules say about a request.
fn company_verdict(app: &AppState, task_kind: &str, text: &str) -> Result<vak::Verdict, Refusal> {
    let rules = vak::load(&app.org_dir()).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let lower = text.to_ascii_lowercase();
    Ok(vak::evaluate(
        &rules,
        &vak::Facts {
            task_kind,
            day_of_week: weekday(now_unix(), utc_offset()),
            text,
            irreversible: IRREVERSIBLE_WORDS.iter().any(|w| lower.contains(w)),
        },
    ))
}

fn create_job_entry(
    app: &AppState,
    ctx: &Ctx,
    kind: JobKind,
    task: &str,
    key: u64,
    approved_by: Option<&str>,
) -> Result<String, Refusal> {
    let id = hex(&random_bytes(8).map_err(|e| refuse("500 Internal Server Error", &e))?);
    let mut jobs = lock(&app.jobs).map_err(|e| refuse("500 Internal Server Error", &e))?;
    jobs.create(&id, &ctx.user_id, kind, task, now_unix(), key);
    if let Some(admin_name) = approved_by {
        jobs.set_approved_by(&id, admin_name);
    }
    Ok(id)
}

/// Checks the request and starts it in the background; returns the job id.
fn start_job_as(
    app: &AppState,
    engine: Option<&Engine>,
    ctx: &Ctx,
    mut req: JobReq,
    approved_by: Option<&str>,
) -> Result<String, Refusal> {
    let kind = JobKind::parse(&req.kind).ok_or_else(|| refuse("400 Bad Request", "Unknown job kind"))?;
    let task = req.task.trim().to_string();
    if task.is_empty() || task.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "Task must be 1-4000 characters"));
    }
    if req.code.len() > MAX_CODE_BYTES {
        return Err(refuse("400 Bad Request", "Code must be at most 8 KB (the model's context is 4k tokens)"));
    }
    if req.text.chars().count() > MAX_DOC_CHARS {
        return Err(refuse("400 Bad Request", "Documents must be at most 12,000 characters; split longer ones"));
    }
    if kind == JobKind::Doc && req.text.trim().is_empty() {
        return Err(refuse("400 Bad Request", "Paste or upload the document first"));
    }
    if ctx.kind == AccountKind::Office && req.approved && approved_by.is_none() && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can approve office tasks"));
    }
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (kind.as_str(), &task, &req.code, &req.text, &req.path, req.run_tests, req.approved, req.plan_only).hash(&mut h);
        h.finish()
    };
    if let Some(id) = lock(&app.jobs).map_err(|e| refuse("500 Internal Server Error", &e))?.active_with_key(&ctx.user_id, key) {
        return Ok(id);
    }
    let plan = provider_router::plan(ctx.kind, task_for(kind), None, false).map_err(|e| refuse("403 Forbidden", e))?;
    let org = app.org_dir();

    // Vak: the company's rules are checked before any agent acts.
    if ctx.kind == AccountKind::Office {
        let verdict = company_verdict(app, kind.as_str(), &format!("{task}\n{}\n{}", req.text, req.code))?;
        let acting_as_admin = approved_by.is_some() || is_admin(app, ctx);
        match verdict.action {
            vak::Action::Deny => {
                return Err(("403 Forbidden", json!({ "error": format!("Blocked by company rule: {}", verdict.title.unwrap_or_default()), "rule": verdict.rule_id })))
            }
            vak::Action::RequireApproval if !acting_as_admin => {
                let rule_title = verdict.title.clone().unwrap_or_else(|| "Company rule".into());
                let rule_id = verdict.rule_id.clone().unwrap_or_else(|| "rule".into());
                let id = queue_pending_approval(app, ctx, &req, &task, rule_title.clone(), rule_id)?;
                return Err(("409 Conflict", json!({
                    "error": "Waiting for an administrator",
                    "waiting_admin": true,
                    "approval_id": id,
                    "rule_title": rule_title,
                    "approval_needed": verdict
                })));
            }
            _ if req.submit_for_approval && !acting_as_admin => {
                let id = queue_pending_approval(app, ctx, &req, &task, "Irreversible step".into(), "Irreversible step".into())?;
                return Err(("409 Conflict", json!({
                    "error": "Sent to your administrator",
                    "waiting_admin": true,
                    "sent_to_admin": true,
                    "approval_id": id,
                    "rule_title": "Irreversible step"
                })));
            }
            vak::Action::RequireApproval if !req.approved => {
                return Err(("409 Conflict", json!({ "error": "This task needs an administrator's approval first", "approval_needed": verdict })))
            }
            _ if req.approved => {
                // Every human approval is audited: a Vak rule, or an agent step the planner marked irreversible (G-3).
                let approver = approved_by.unwrap_or(&ctx.name);
                let rule = verdict.rule_id.unwrap_or_else(|| "Irreversible step".into());
                let entry = json!({ "task": task, "rule": rule, "decided_by": "human", "approver": approver, "unix_time": now_unix() });
                vak::record_decision(&org, &entry).map_err(|e| refuse("500 Internal Server Error", &e))?;
            }
            _ => {}
        }
    }

    let engine = Arc::clone(engine.ok_or_else(|| refuse("503 Service Unavailable", "No model is loaded"))?);
    let id = create_job_entry(app, ctx, kind, &task, key, approved_by)?;
    let jc = JobCtx {
        id: id.clone(),
        kind,
        space: ctx.space.clone(),
        python: app.python(),
        plan,
        profile: style::load(&ctx.space),
        jobs: Arc::clone(&app.jobs),
        harness: app.harness.as_ref().map(|h| h.select(kind.as_str(), language_of(&req.path), &task)).unwrap_or_default(),
        engine_queue: Arc::clone(&app.engine_queue),
    };
    req.task = task;
    std::thread::spawn(move || finish_job(&jc.jobs, &jc.id, || run_job(&jc, &engine, &req)));
    Ok(id)
}

/// Runs a job and records how it ended.
fn finish_job(jobs: &Mutex<Jobs>, id: &str, run: impl FnOnce() -> Result<(), String>) {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|_| Err("The task stopped unexpectedly. Try again".into()));
    let status = match &res {
        Ok(()) => JobStatus::Done,
        Err(e) => {
            if let Ok(mut j) = jobs.lock() {
                j.push(id, json!({ "error": e }));
            }
            JobStatus::Failed
        }
    };
    if let Ok(mut j) = jobs.lock() {
        j.set_status(id, status);
    }
}

fn list_approvals(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    if ctx.kind != AccountKind::Office {
        return Err(refuse("403 Forbidden", "This is part of the office space"));
    }
    let admin = is_admin(app, ctx);
    let pa = locked(&app.pending_approvals)?;
    // The saved request (full document, code, path, internal switches) never reaches the page: only what a person needs to decide.
    let items: Vec<Value> = pa.iter().filter(|p| admin || p.requester_id == ctx.user_id).map(approval_view).collect();
    Ok(json!({ "approvals": items }))
}

fn approval_view(p: &PendingApproval) -> Value {
    let doc = if p.req.text.trim().is_empty() { &p.req.code } else { &p.req.text };
    json!({
        "id": p.id,
        "requester_name": p.requester_name,
        "rule_title": p.rule_title,
        "task": p.task,
        "created_at": p.created_at,
        "doc_preview": doc.trim().chars().take(300).collect::<String>(),
    })
}

/// Two requests are the same only if everything the job would act on is the same.
fn same_request(a: &JobReq, b: &JobReq) -> bool {
    a.kind == b.kind
        && a.task.trim() == b.task.trim()
        && a.text == b.text
        && a.code == b.code
        && a.path == b.path
        && a.mode == b.mode
        && a.run_tests == b.run_tests
        && a.plan_only == b.plan_only
}

fn approve_pending_job_with<F>(app: &AppState, ctx: &Ctx, id: &str, starter: F) -> Result<Value, Refusal>
where
    F: FnOnce(&Ctx, JobReq, &str) -> Result<String, Refusal>,
{
    if ctx.kind != AccountKind::Office || !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can approve office tasks"));
    }
    let item = {
        let mut pa = locked(&app.pending_approvals)?;
        let Some(pos) = pa.iter().position(|p| p.id == id) else {
            return Err(refuse("404 Not Found", "Approval request not found"));
        };
        let removed = pa.remove(pos);
        if let Err(e) = save_pending_approvals(&app.root, &pa) {
            pa.insert(pos, removed);
            return Err(e);
        }
        removed
    };
    let employee_ctx = Ctx {
        token: String::new(),
        user_id: item.requester_id.clone(),
        kind: AccountKind::Office,
        name: item.requester_name.clone(),
        flagged: None,
        space: space_dir(&app.root, AccountKind::Office, &item.requester_id),
    };
    let mut req = item.req.clone();
    req.approved = true;
    match starter(&employee_ctx, req, &ctx.name) {
        Ok(job_id) => Ok(json!({ "job": job_id })),
        Err(e) => {
            if let Ok(mut pa) = locked(&app.pending_approvals) {
                pa.push(item);
                let _ = save_pending_approvals(&app.root, &pa);
            }
            Err(e)
        }
    }
}

fn approve_pending_job(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    approve_pending_job_with(app, ctx, id, |emp_ctx, req, admin_name| {
        start_job_as(app, engine, emp_ctx, req, Some(admin_name))
    })
}

fn deny_pending_job(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if ctx.kind != AccountKind::Office || !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an administrator can deny office tasks"));
    }
    let mut pa = locked(&app.pending_approvals)?;
    let Some(pos) = pa.iter().position(|p| p.id == id) else {
        return Err(refuse("404 Not Found", "Approval request not found"));
    };
    pa.remove(pos);
    save_pending_approvals(&app.root, &pa)?;
    Ok(json!({ "ok": true }))
}

struct JobCtx {
    id: String,
    kind: JobKind,
    space: PathBuf,
    python: Option<PathBuf>,
    plan: Plan,
    profile: UserStyleProfile,
    jobs: Arc<Mutex<Jobs>>,
    harness: Selection,
    engine_queue: Arc<EngineQueue>,
}

impl JobCtx {
    fn emit(&self, v: Value) -> bool {
        self.jobs.lock().map(|mut j| j.push(&self.id, v)).unwrap_or(false)
    }
}

/// Reports each model call so the user sees the team working; stops when the job is cancelled.
struct Tap<'a, 'b> {
    inner: &'a mut dyn Agent,
    emit: &'b dyn Fn(Value) -> bool,
    calls: usize,
    /// Name shown for calls whose prompt names no role (single-model jobs).
    fallback: &'static str,
}

/// The agent making a model call, read from its system prompt ("Role: LEADER", "You are coder-1, ...").
fn agent_name(system: &str, fallback: &str) -> String {
    if let Some(role) = system.split("Role: ").nth(1).and_then(|r| r.split_whitespace().next()) {
        let lower = role.to_lowercase();
        let mut c = lower.chars();
        return c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default();
    }
    if let Some(rest) = system.split("You are ").nth(1) {
        let rest = rest.strip_prefix("the ").unwrap_or(rest);
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '-').collect();
        if !name.is_empty() && name != "one" {
            return name;
        }
    }
    fallback.to_string()
}

impl Agent for Tap<'_, '_> {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        self.calls += 1;
        if !(self.emit)(json!({ "progress": self.calls, "agent": agent_name(system, self.fallback) })) {
            return Err("cancelled".into());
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

fn run_job(jc: &JobCtx, engine: &Engine, req: &JobReq) -> Result<(), String> {
    let emit = |v: Value| jc.emit(v);
    let mut guard = acquire_for_answer(&jc.engine_queue, None, engine, None, |ev| match ev {
        Some(ahead) => emit(json!({ "status": "waiting for the model", "ahead": ahead })),
        None => true,
    })?;
    if let Ok(mut j) = jc.jobs.lock() {
        j.set_status(&jc.id, JobStatus::Running);
    }
    let st = &mut *guard;
    let profile = st.shree.clone();
    let base = EngineAgent::new(st.engine_mut()?, 0.0);
    let mut agent = match profile {
        Some(p) => base.with_profile(p)?,
        None => base,
    };
    let steering_on = jc.plan.mood_steering && agent.steering_available(&AGENT_CONCEPTS);
    emit(json!({ "status": "running" }));
    if !jc.harness.used.is_empty() {
        emit(json!({ "harness": jc.harness.used }));
    }
    // The engine enforces the real context limit; the chars/3 guard is for offline failure reports.
    let hooks = jc.harness.hooks.iter().filter(|h| !matches!(h, HookSpec::ContextGuard { .. })).cloned().collect();
    let mut hooked = HookedAgent::new(&mut agent, hooks, jc.harness.skills.clone());
    let fallback = match jc.kind {
        JobKind::Doc => "Analyst",
        JobKind::Agents | JobKind::CodeFix => "Maya",
    };
    let mut tap = Tap { inner: &mut hooked, emit: &emit, calls: 0, fallback };

    match jc.kind {
        // Plan first: the user reviews (and may edit) the plan before any code is written.
        JobKind::CodeFix if req.plan_only => {
            let code = if req.code.trim().is_empty() {
                String::new()
            } else {
                format!("\n\nCurrent code{}:\n```\n{}\n```", if req.path.is_empty() { String::new() } else { format!(" ({})", req.path) }, req.code.trim())
            };
            let user = format!(
                "Task: {}{code}\n\nWrite the implementation plan for a coder: at most 6 numbered steps, one line each, naming the functions or parts of the file to change and how to check the result. No code.",
                req.task
            );
            let reply = tap.complete("You plan code changes before anyone writes code. Role: PLANNER", &user, 300)?;
            emit(json!({ "done": true, "plan": reply.trim() }));
        }
        JobKind::Agents | JobKind::CodeFix => {
            let board_path = jc.space.join("leaderboard.json");
            let mut board = Leaderboard::load(&board_path)?;
            let (trace, mut done) = if jc.kind == JobKind::Agents {
                let opts = Graph1RunOptions {
                    emotion_on: jc.plan.agent_moods,
                    steering_on,
                    approve_irreversible: req.approved,
                    simulate_lease_expiry_first_node: false,
                };
                let r = run_graph1(&mut tap, &req.task, &opts, &mut board)?;
                (r.trace_lines, json!({ "answer": r.final_answer }))
            } else {
                let language = language_of(&req.path);
                let style_note = jc.profile.coding.as_ref().map(|c| format!("\n\n{}", c.summary())).unwrap_or_default();
                let full_task = if req.code.trim().is_empty() {
                    format!("{}{style_note}", req.task)
                } else {
                    format!(
                        "{}\n\nThis is the user's current code{}. Fix it and keep the user's own style (names, formatting, comments):{style_note}\n```{}\n{}\n```",
                        req.task,
                        if req.path.is_empty() { String::new() } else { format!(" (file {})", req.path) },
                        language.to_ascii_lowercase(),
                        req.code.trim()
                    )
                };
                // The Python sandbox can only check Python.
                let python_checks = jc.python.clone().filter(|_| language == "Python").map(|python| PythonChecks { python, run_tests: req.run_tests });
                let checks: &dyn CodeChecks = match &python_checks {
                    Some(c) => c,
                    None => &NoChecks,
                };
                let opts = CodeTeamOptions { emotion_on: jc.plan.agent_moods, steering_on, language, ..CodeTeamOptions::default() };
                let r = run_code_team(&mut tap, &full_task, &opts, &mut board, checks)?;
                let best = r.best.and_then(|i| r.outcomes.get(i)).map(|o| {
                    json!({ "coder": o.name, "code": o.code, "open_bugs": o.open_bugs, "on_intent": o.intent_ok, "innovative": o.innovative })
                });
                let checked = match &python_checks {
                    Some(c) if c.run_tests => "Inspector review, Python syntax check and tests run in the sandbox",
                    Some(_) => "Inspector review and Python syntax check (tests were not run)",
                    None => "Inspector review only (no automatic checks for this language)",
                };
                (r.trace, json!({ "best": best, "original": req.code.trim(), "checks": checked, "coders": r.outcomes.len() }))
            };
            drop(agent);
            drop(guard);
            board.save(&board_path)?;
            for line in trace.iter().filter_map(|l| user_trace(l)) {
                emit(json!({ "trace": line }));
            }
            done["done"] = json!(true);
            // The planner can mark a step irreversible on its own (G-3); the UI then asks the user and reruns approved.
            done["needs_approval"] = json!(!req.approved && trace.iter().any(|l| l.contains("(G-3)")));
            emit(done);
        }
        JobKind::Doc => {
            let mode = match req.mode.as_str() {
                "table" | "timeline" | "flow" | "chart" => req.mode.as_str(),
                _ => "chart",
            };
            let schema_hint = match mode {
                "table" => r#"{"kind":"table","headers":["Col1","Col2"],"rows":[{"cells":["a","b"],"row":1}]}"#,
                "timeline" => r#"{"kind":"timeline","events":[{"label":"...","date":"not stated","row":1}]}"#,
                "flow" => r#"{"kind":"flow","steps":[{"id":"s1","label":"...","next":["s2"],"row":1}]}"#,
                _ => r#"{"kind":"chart","title":"...","rows_used":[1,2]}"#,
            };
            let user = format!(
                "{}\n\nDocument:\n{}\n\nReturn a short plain-word summary, and include a ```json block matching this schema (use 1-based line/row numbers from the document; for chart, do NOT invent numbers, only list rows_used):\n{schema_hint}",
                req.task,
                req.text.trim()
            );
            let reply = tap.complete("You explain documents to people who do not code.", &user, 500)?;
            let visual = parse_canvas_json(&reply, mode);
            emit(json!({ "done": true, "answer": reply, "visual": visual }));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct DispatchReq {
    text: String,
    #[serde(default)]
    code: String,
    #[serde(default)]
    approved: bool,
    /// Asked in "Ask Maya", over another app: "what is this?" means that app.
    #[serde(default)]
    over: bool,
    /// "See screen" is on: every question comes with a look at the screen.
    #[serde(default)]
    see: bool,
}

/// One typed or spoken command can start several agents at once; plain questions go to chat.
fn dispatch(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DispatchReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.text.trim().is_empty() || req.text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "Say or type 1-4000 characters"));
    }
    supersede(app, ctx);
    if let Some(command) = agents::parse(&req.text).filter(|_| ctx.kind == AccountKind::Personal) {
        let bad = |e: String| refuse("400 Bad Request", &e);
        let agent = match command {
            agents::Command::Make { name, text, at } => json!({ "made": agents::add(&ctx.space, &name, &text, at, local_now()).map_err(bad)? }),
            // The page says the agent's words to Maya, as if typed.
            agents::Command::Run(name) => json!({ "run": agents::run(&ctx.space, &name, local_now()).map_err(bad)? }),
        };
        return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "agent": agent }));
    }
    if let Some(offer) = desktop_offer(app, ctx, true, &req.text)? {
        return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "desktop": offer }));
    }
    let (mut started, mut goals, mut chat, mut problems) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let intents = jobs::classify(&req.text);
    let asks = intents.iter().all(|i| matches!(i, Intent::Chat(_)));
    if app.local_files && asks && (req.see || (req.over && computer::points_at_screen(&req.text))) {
        desktop_rules(app, ctx, &req.text)?;
        if let Some(mut offer) = new_proposal(app, ctx, computer::Action::Screen, Vec::new()) {
            // The switch in the window is the user's OK for as long as it is on.
            if req.see && ctx.flagged.is_none() {
                offer["auto"] = json!(true);
            }
            return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "desktop": offer }));
        }
    }
    for intent in intents {
        match intent {
            Intent::Job(kind, task) if provider_router::plan(ctx.kind, task_for(kind), None, false).is_ok() => {
                let jr = JobReq { kind: kind.as_str().into(), task: task.clone(), code: req.code.clone(), approved: req.approved, ..JobReq::default() };
                match start_job(app, engine, ctx, jr) {
                    Ok(id) => started.push(json!({ "id": id, "kind": kind, "title": task })),
                    Err((status, v)) => problems.push(json!({ "task": task, "status": status, "detail": v })),
                }
            }
            Intent::Learn(task) if ctx.kind == AccountKind::Personal => match goals::learn_now(app, ctx, engine, &task) {
                Ok(goal) => goals.push(goal),
                Err((status, v)) => problems.push(json!({ "task": task, "status": status, "detail": v })),
            },
            // Not available in this space: answer in chat instead.
            Intent::Job(_, t) | Intent::Learn(t) | Intent::Chat(t) => chat.push(t),
        }
    }
    Ok(json!({ "jobs": started, "goals": goals, "chat": chat, "problems": problems }))
}

// ---------- a person's own agents ----------

/// This computer's clock, in seconds.
fn local_now() -> i64 {
    i64::try_from(now_unix()).unwrap_or(0) + utc_offset()
}

fn agents_view(ctx: &Ctx) -> Result<Value, Refusal> {
    let now = local_now();
    let all = agents::load(&ctx.space).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let rows: Vec<Value> = all.iter().map(|a| json!({ "id": a.id, "name": a.name, "text": a.text, "at": a.at, "due": a.due(now) })).collect();
    Ok(json!({ "agents": rows }))
}

#[derive(Deserialize)]
struct NewAgent {
    text: String,
}

fn agents_add(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewAgent = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if let agents::Command::Make { name, text, at } = agents::described(&req.text) {
        agents::add(&ctx.space, &name, &text, at, local_now()).map_err(|e| refuse("400 Bad Request", &e))?;
    }
    agents_view(ctx)
}

// ---------- desktop actions ----------
//
// Each offered action is a proposal with an id, tied to the session and the instruction that asked
// for it. It runs at most once: a repeated "Allow" returns the stored outcome. It expires after a
// review deadline, and a newer instruction from the same session supersedes it.

/// How long the user has to allow an action before it must be asked for again.
const PROPOSAL_SECS: u64 = 60;
/// Decided proposals are kept this long, so a retried "Allow" still finds its outcome.
const PROPOSAL_KEEP_SECS: u64 = 600;

struct Proposal {
    token: String,
    action: computer::Action,
    /// What was already done, when this goes on with a task the user took over.
    history: Vec<String>,
    summary: String,
    created: Instant,
    outcome: Option<Value>,
    /// The screen the user allowed Maya to look at; taken by the next local answer, never stored or sent.
    seen: Option<screen::Seen>,
}

/// A computer task the user took over with Esc, or that asked them something.
struct Paused {
    task: String,
    history: Vec<String>,
    question: Option<String>,
    at: Instant,
}

/// How long "continue" can pick up a stopped task.
const PAUSED_SECS: u64 = 30 * 60;

fn paused_task(app: &AppState, ctx: &Ctx) -> Option<(String, Vec<String>, Option<String>)> {
    let mut map = app.paused.lock().ok()?;
    map.retain(|_, p| p.at.elapsed().as_secs() < PAUSED_SECS);
    map.get(&ctx.token).map(|p| (p.task.clone(), p.history.clone(), p.question.clone()))
}

/// If the paused task asked which WhatsApp chat to open and the user replied with a contact name,
/// rewrite the task with that full name so it continues cleanly instead of falling back to chat.
fn reply_to_chat_question(task: &str, question: Option<&str>, reply: &str) -> Option<String> {
    let q = question?;
    let prefix = ["Several WhatsApp chats match \u{201c}", "Maya couldn't find a WhatsApp chat called \u{201c}"]
        .iter()
        .find(|p| q.starts_with(**p))?;
    let old_name = q.strip_prefix(*prefix)?.split('\u{201d}').next()?.trim();
    let new_name = reply.trim();
    if old_name.is_empty()
        || new_name.is_empty()
        || new_name.chars().count() > 40
        || !new_name.chars().all(|c| c.is_alphanumeric() || " .-'_".contains(c))
    {
        return None;
    }
    let lower_reply = new_name.to_ascii_lowercase();
    if matches!(lower_reply.as_str(), "no" | "cancel" | "stop" | "never mind" | "nevermind" | "skip") {
        return None;
    }
    let lower_task = task.to_ascii_lowercase();
    let lower_old = old_name.to_ascii_lowercase();
    let mut start = 0;
    while let Some(rel) = lower_task[start..].find(&lower_old) {
        let idx = start + rel;
        let end = idx + lower_old.len();
        let left_ok = idx == 0 || !task[..idx].ends_with(|c: char| c.is_alphanumeric());
        let right_ok = end == task.len() || !task[end..].starts_with(|c: char| c.is_alphanumeric());
        if left_ok && right_ok {
            return Some(format!("{}{new_name}{}", &task[..idx], &task[end..]));
        }
        start = idx + 1;
    }
    None
}

/// How long allowed screen text waits for the answer it was read for.
const SCREEN_KEEP_SECS: u64 = 180;

/// How long the user has: an email takes longer to read than "Open Notepad?".
fn proposal_secs(a: &computer::Action) -> u64 {
    if matches!(a, computer::Action::Approve(_)) { 300 } else { PROPOSAL_SECS }
}

/// "Send that": the words Maya wrote last, read again in their window as they are now.
fn send_offer(app: &AppState, ctx: &Ctx) -> Result<Option<Value>, Refusal> {
    let last = locked(&app.left)?.get(&ctx.token).filter(|(_, at)| at.elapsed().as_secs() < PAUSED_SECS).map(|(g, _)| g.clone());
    let Some(g) = last else {
        return Err(refuse("409 Conflict", "Maya has nothing written that waits to be sent. Say what and to whom, for example \u{201c}message Sam hi on WhatsApp\u{201d} or \u{201c}draft an email to sam@example.com saying hi\u{201d}."));
    };
    let now = (app.desktop_look)(g.handle).map_err(|e| refuse("409 Conflict", &format!("Maya can't look at \u{201c}{}\u{201d}: {e}. Nothing was sent.", g.title)))?;
    let Some(g) = control::gate(&g.what, &now, &g.text, g.to.as_deref()) else {
        return Err(refuse("409 Conflict", &format!("The words Maya wrote are not in \u{201c}{}\u{201d} any more. Nothing was sent.", g.title)));
    };
    if !g.can_send() {
        return Err(refuse("409 Conflict", &format!("\u{201c}{}\u{201d} is in \u{201c}{}\u{201d}, which has no Send button. Say who it is for, for example \u{201c}message Sam {} on WhatsApp\u{201d}.", g.text, g.title, g.text)));
    }
    desktop_rules(app, ctx, &format!("send a message: {}", g.text))?;
    Ok(new_proposal(app, ctx, computer::Action::Approve(g), Vec::new()))
}

/// The screen this session just allowed, handed out once.
fn take_screen(app: &AppState, ctx: &Ctx) -> Option<screen::Seen> {
    let mut map = app.proposals.lock().ok()?;
    map.values_mut().filter(|p| p.token == ctx.token && p.created.elapsed().as_secs() < SCREEN_KEEP_SECS).find_map(|p| p.seen.take())
}

/// Offers the desktop action this whole text asks for (when Maya runs on this laptop), as a new proposal.
/// Office accounts are held to the company rules here too.
fn desktop_offer(app: &AppState, ctx: &Ctx, no_file_named: bool, text: &str) -> Result<Option<Value>, Refusal> {
    if !app.local_files || !no_file_named {
        return Ok(None);
    }
    if computer::wants_send(text) {
        return send_offer(app, ctx);
    }
    let paused = if control::is_continue(text) {
        paused_task(app, ctx).map(|(task, history, _)| (task, history))
    } else {
        paused_task(app, ctx).and_then(|(task, history, question)| {
            reply_to_chat_question(&task, question.as_deref(), text).map(|updated| (updated, history))
        })
    };
    // The company's rules look at the task itself, not at the word "continue" or the contact name.
    let text = paused.as_ref().map_or(text, |(task, _)| task.as_str());
    if let Some((task, history)) = &paused {
        desktop_rules(app, ctx, text)?;
        return Ok(new_proposal(app, ctx, computer::Action::Control(task.clone()), history.clone()));
    }
    let action = match computer::parse(text) {
        // Offered only if Windows has an app by that name; otherwise the text is ordinary chat.
        Some(computer::Action::Installed(name, id)) if id.is_empty() => computer::find_app(&name),
        a => a,
    }
    .or_else(|| {
        let (app_name, task) = computer::app_then_task(text)?;
        computer::find_app(&app_name).map(|_| computer::Action::Control(task))
    });
    let Some(action) = action else { return Ok(None) };
    desktop_rules(app, ctx, text)?;
    Ok(new_proposal(app, ctx, action, Vec::new()))
}

/// The rest of a request that began with a look at the screen, with what Maya read there. It is
/// planned step by step from the screen like any computer task, and asks first like one.
fn after_look_offer(app: &AppState, ctx: &Ctx, message: &str, answer: &str) -> Option<Value> {
    let (_, rest) = computer::after_look(message)?;
    // The rules already passed the whole request when the look was offered.
    desktop_rules(app, ctx, &rest).ok()?;
    new_proposal(app, ctx, computer::Action::Control(rest), vec![control::kept(answer)])
}

fn desktop_rules(app: &AppState, ctx: &Ctx, text: &str) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office {
        let verdict = company_verdict(app, "desktop", text)?;
        let title = verdict.title.unwrap_or_default();
        match verdict.action {
            vak::Action::Deny => return Err(refuse("403 Forbidden", &format!("Blocked by company rule: {title}"))),
            // An administrator's own "Allow once" is the approval.
            vak::Action::RequireApproval if !is_admin(app, ctx) => {
                return Err(refuse("403 Forbidden", &format!("Only an administrator can do this (company rule: {title})")))
            }
            _ => {}
        }
    }
    Ok(())
}

fn new_proposal(app: &AppState, ctx: &Ctx, action: computer::Action, history: Vec<String>) -> Option<Value> {
    let summary = match &action {
        computer::Action::Control(task) if !history.is_empty() => format!("Carry on from your screen as it is now with: {task} (up to {} steps; press Esc to stop)", control::MAX_STEPS),
        a => computer::describe(a),
    };
    let id = match random_bytes(8) {
        Ok(b) => hex(&b),
        Err(e) => {
            eprintln!("desktop proposal id: {e}");
            return None;
        }
    };
    let mut map = app.proposals.lock().ok()?;
    map.retain(|_, p| p.created.elapsed().as_secs() < PROPOSAL_KEEP_SECS);
    // Screen text is waiting for its answer: this text is that question, not a new request.
    if map.values().any(|p| p.token == ctx.token && p.seen.is_some() && p.created.elapsed().as_secs() < SCREEN_KEEP_SECS) {
        return None;
    }
    let mut out = json!({ "proposal": id, "summary": summary, "expires_in": proposal_secs(&action) });
    if let computer::Action::Approve(g) = &action {
        out["review"] = json!({ "text": g.text, "to": g.to, "window": g.title });
    }
    if ctx.kind == AccountKind::Personal && ctx.flagged.is_none() {
        if let Some(grant_key) = grants::key(&action) {
            if grants::has(&ctx.space, &grant_key) {
                out["auto"] = json!(true);
            } else {
                out["remembers"] = json!(true);
                if let Some(name) = grants::label(&action) {
                    out["name"] = json!(name);
                }
            }
        }
    }
    map.insert(id, Proposal { token: ctx.token.clone(), action, history, summary, created: Instant::now(), outcome: None, seen: None });
    Some(out)
}

/// A new instruction makes this session's undecided proposals stale: they were asked for in an older context.
fn supersede(app: &AppState, ctx: &Ctx) {
    let Ok(mut map) = app.proposals.lock() else { return };
    for (id, p) in map.iter_mut().filter(|(_, p)| p.token == ctx.token && p.outcome.is_none()) {
        let o = json!({ "status": "stale", "message": "Replaced by your newer request. Nothing was opened." });
        audit_action(ctx, id, &p.summary, &o);
        p.outcome = Some(o);
    }
}

/// One line per decision in this space (allowed, declined, stale, expired, blocked, failed). Stays on this laptop.
fn audit_action(ctx: &Ctx, id: &str, summary: &str, outcome: &Value) {
    if let Err(e) = app_action(&ctx.space, id, summary, outcome["status"].as_str().unwrap_or_default()) {
        eprintln!("action log {}: {e}", ctx.space.display());
    }
}

fn app_action(space: &Path, id: &str, summary: &str, status: &str) -> std::io::Result<()> {
    let line = json!({ "unix_time": now_unix(), "proposal": id, "summary": summary, "status": status });
    std::fs::create_dir_all(space)?;
    writeln!(std::fs::OpenOptions::new().create(true).append(true).open(space.join("actions.jsonl"))?, "{line}")
}

#[derive(Deserialize)]
struct DesktopReq {
    text: String,
}

/// Preview: what this text would do, as a proposal to allow or decline.
fn desktop_action(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DesktopReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Desktop actions work only when Maya runs on this laptop"));
    }
    if req.text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse("400 Bad Request", "Request is too long"));
    }
    supersede(app, ctx);
    desktop_offer(app, ctx, true, &req.text)?.ok_or_else(|| refuse("400 Bad Request", computer::HELP))
}

#[derive(Deserialize)]
struct DecideReq {
    proposal: String,
    allow: bool,
    /// Not yet: the user changes the draft in its window first.
    #[serde(default)]
    edit: bool,
}

/// The user's decision on one proposal. Runs the action at most once.
fn desktop_decide(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DecideReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let mut map = locked(&app.proposals)?;
    let Some(p) = map.get_mut(&req.proposal) else {
        return Err(refuse("410 Gone", "This request has expired. Ask again."));
    };
    if p.token != ctx.token {
        // Proposal ids are only ever shown to the session that asked; using another's is not from the app.
        drop(map);
        flag_session(app, &ctx.token, "desktop action from another session");
        return Err(refuse("403 Forbidden", "This action belongs to another session. The session is flagged."));
    }
    if let Some(o) = &p.outcome {
        let mut o = o.clone();
        o["repeat"] = json!(true);
        return Ok(o);
    }
    let outcome = if ctx.flagged.is_some() {
        json!({ "status": "blocked", "message": "This session is flagged, so desktop actions are off." })
    } else if p.created.elapsed().as_secs() >= proposal_secs(&p.action) {
        json!({ "status": "expired", "message": "This request expired before it was allowed. Ask again." })
    } else if let (true, computer::Action::Approve(g)) = (req.edit, &p.action) {
        match (app.desktop_look)(g.handle) {
            Ok(_) => json!({ "status": "editing", "message": "Nothing was sent. Change it in its window, then say \u{201c}send it\u{201d} to check it again." }),
            Err(e) => json!({ "status": "failed", "message": format!("Nothing was sent. Maya can't show the window: {e}") }),
        }
    } else if !req.allow {
        json!({ "status": "declined", "message": if matches!(p.action, computer::Action::Approve(_)) { "Cancelled. Nothing was sent; the draft is still in its window." } else { "Cancelled. Nothing was opened." } })
    } else if matches!(p.action, computer::Action::Control(_) | computer::Action::Draft(_) | computer::Action::Approve(_)) {
        // The task itself runs in /api/control, streamed to the window that allowed it.
        json!({ "status": "allowed", "control": true, "message": "Maya is using your computer. Press Esc to stop." })
    } else if computer::reads_back(&p.action) {
        // News and web searches: the user's browser fetches the page, then Maya reads it off the
        // screen like "what's on my screen?". No network code in Maya; the address is logged.
        // shortcut: waits ~7 s holding the proposals lock; fine for one person per Maya, move it out if shared.
        let logged = computer::address(&p.action).map_or(Ok(()), |url| EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(&ctx.space, &e)));
        match logged.and_then(|()| (app.desktop_run)(&p.action)) {
            Ok(()) => {
                std::thread::sleep(std::time::Duration::from_secs(6));
                match computer::read_screen(false) {
                    Ok(seen) => {
                        p.seen = Some(seen);
                        json!({ "status": "done", "message": "Opened in your browser and read the page.", "answer": true })
                    }
                    Err(e) => json!({ "status": "done", "message": format!("Opened in your browser, but Maya couldn't read the page: {e}") }),
                }
            }
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    } else if p.action == computer::Action::Screen {
        // shortcut: looks (about 2 s) while holding the proposals lock; move outside it if several people share one Maya.
        match computer::read_screen(true) {
            Ok(seen) => {
                p.seen = Some(seen);
                json!({ "status": "done", "message": "Maya looked at your screen.", "answer": true })
            }
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    } else {
        // The browser sends the address out: record it like any other data leaving this laptop.
        let logged = match computer::address(&p.action) {
            Some(url) => EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(&ctx.space, &e)),
            None => Ok(()),
        };
        match logged.and_then(|()| (app.desktop_run)(&p.action)) {
            Ok(()) => json!({ "status": "done", "message": "Done." }),
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    };
    if req.allow && ctx.kind == AccountKind::Personal && ctx.flagged.is_none() && outcome["status"] == "done" {
        if let (Some(grant_key), Some(name)) = (grants::key(&p.action), grants::label(&p.action)) {
            let at = i64::try_from(now_unix()).unwrap_or(i64::MAX);
            // It was opened all the same; Maya only asks again next time.
            if let Err(e) = grants::add(&ctx.space, grants::Grant { key: grant_key, name, at }) {
                crate::maya::log::error(&format!("an allowed action could not be remembered: {e}"));
            }
        }
    }
    audit_action(ctx, &req.proposal, &p.summary, &outcome);
    p.outcome = Some(outcome.clone());
    Ok(outcome)
}

// ---------- computer control ----------

#[derive(Deserialize)]
struct ControlReq {
    proposal: String,
}

/// Runs one allowed "use my computer to ..." task, streaming each step. Runs once per allowed proposal.
fn control_run<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: ControlReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    if ctx.flagged.is_some() {
        return json_err(w, "403 Forbidden", "This session is flagged, so desktop actions are off.");
    }
    if !cfg!(windows) {
        return json_err(w, "501 Not Implemented", "Using the mouse and keyboard works on Windows only");
    }
    let task = {
        let mut map = lock(&app.proposals)?;
        let Some(p) = map.get_mut(&req.proposal) else { return json_err(w, "410 Gone", "This request has expired. Ask again.") };
        if p.token != ctx.token {
            drop(map);
            flag_session(app, &ctx.token, "computer control from another session");
            return json_err(w, "403 Forbidden", "This action belongs to another session. The session is flagged.");
        }
        // Only these need the model: a draft with the user's own words, and an approved send, don't.
        let thinks = match &p.action {
            computer::Action::Control(_) => true,
            computer::Action::Draft(d) => d.body.is_empty() && d.about.is_some(),
            computer::Action::Approve(_) => false,
            _ => return json_err(w, "400 Bad Request", "This is not a computer task"),
        };
        if p.outcome.as_ref().is_none_or(|o| o["status"] != "allowed") || p.created.elapsed().as_secs() >= proposal_secs(&p.action) + PROPOSAL_SECS {
            return json_err(w, "409 Conflict", "Allow this task first. Each allowed task runs once.");
        }
        if thinks && engine.is_none() {
            return json_err(w, "503 Service Unavailable", "No model is loaded");
        }
        let task = (p.action.clone(), p.history.clone());
        p.outcome = Some(json!({ "status": "running", "message": "Maya is using your computer." }));
        task
    };
    let (action, mut history) = task;
    // A new task replaces the one that was stopped.
    lock(&app.paused)?.remove(&ctx.token);
    sse_start(w)?;
    let (end, wrote) = run_on_desk(app, engine, ctx, &action, &mut history, w);
    let task = if let computer::Action::Control(task) = action { Some(task) } else { None };
    let can_continue = task.is_some() && control::can_continue(&end);
    if let (true, Some(task)) = (can_continue, task) {
        // Something must mark it as begun, or "continue" would start it over.
        if history.is_empty() {
            history.push("(nothing was done yet)".into());
        }
        let question = if let control::End::Question(q) = &end { Some(q.clone()) } else { None };
        lock(&app.paused)?.insert(ctx.token.clone(), Paused { task, history, question, at: Instant::now() });
    }
    // What was written waits for "send that". Where Maya can send it, the user is asked right away.
    let waits = if let control::End::Review(g) = &end { Some(g.clone()) } else { wrote };
    {
        let mut left = lock(&app.left)?;
        left.retain(|_, (_, at)| at.elapsed().as_secs() < PAUSED_SECS);
        match &waits {
            Some(g) => drop(left.insert(ctx.token.clone(), (g.clone(), Instant::now()))),
            // Sent, or a new task: the older words are not "that" any more.
            None if matches!(end, control::End::Done(_)) => drop(left.remove(&ctx.token)),
            None => {}
        }
    }
    let offer = waits.filter(|g| g.can_send() && matches!(end, control::End::Review(_) | control::End::Done(_))).and_then(|g| new_proposal(app, ctx, computer::Action::Approve(g), Vec::new()));
    if let control::End::Blocked(e) = &end {
        flag_session(app, &ctx.token, &format!("computer control: {e}"));
    }
    let (status, message) = control::end_message(&end);
    let outcome = json!({ "status": status, "message": message });
    if let Ok(mut map) = app.proposals.lock() {
        if let Some(p) = map.get_mut(&req.proposal) {
            audit_action(ctx, &req.proposal, &p.summary, &outcome);
            p.outcome = Some(outcome.clone());
        }
    }
    let _ = crate::maya::hud::report("ready", &message, None);
    sse(w, &json!({ "done": true, "status": status, "text": message, "can_continue": can_continue, "desktop": offer }));
    Ok(())
}

/// How it ended, and the words it left in a window.
#[cfg(windows)]
fn run_on_desk<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, action: &computer::Action, history: &mut Vec<String>, w: &mut W) -> (control::End, Option<control::Gate>) {
    let picture = app.pictures();
    let hud_stop = crate::maya::hud::report("thinking", "Using your computer \u{b7} Esc to stop", None).map_or(0, |r| r.0);
    let desk = control::Desk::start(move || crate::maya::hud::stops() > hud_stop);
    let mut host = DeskHost { app, engine, space: &ctx.space, w, desk, picture, hud_stop, caption: String::new(), gone: false, wrote: None };
    let end = match action {
        computer::Action::Control(task) => control::carry_on(task, history, &mut host),
        computer::Action::Draft(d) => control::draft(d, &mut host),
        computer::Action::Approve(g) => control::approve(g, &mut host),
        _ => control::End::Failed("this is not a computer task".into()),
    };
    (end, host.wrote)
}

#[cfg(not(windows))]
fn run_on_desk<W: Write>(_: &AppState, _: Option<&Engine>, _: &Ctx, _: &computer::Action, _: &mut Vec<String>, _: &mut W) -> (control::End, Option<control::Gate>) {
    (control::End::Failed("using the mouse and keyboard works on Windows only".into()), None)
}

/// What the user sees while the model chooses the next step.
#[cfg(windows)]
fn waiting_text(secs: u64) -> String {
    let slow = if secs >= 45 { " This model is slow for this job: one marked \"Runs on the graphics card\" on the Models page is faster." } else { "" };
    format!("Reading the screen and choosing the next step, {}:{:02} \u{b7} Esc to stop.{slow}", secs / 60, secs % 60)
}

/// The real computer and the loaded model, for one task.
#[cfg(windows)]
struct DeskHost<'a, W: Write> {
    app: &'a AppState,
    engine: Option<&'a Engine>,
    space: &'a Path,
    w: &'a mut W,
    desk: control::Desk,
    picture: bool,
    hud_stop: u64,
    caption: String,
    gone: bool,
    wrote: Option<control::Gate>,
}

#[cfg(windows)]
impl<W: Write> DeskHost<'_, W> {
    /// Keeps the status pill showing the task (Maya's own windows are tucked away) and notes its Stop.
    fn pill(&mut self) -> bool {
        !matches!(crate::maya::hud::report("thinking", &self.caption, None), Ok((seq, _)) if seq > self.hud_stop)
    }
}

#[cfg(windows)]
impl<W: Write> control::Host for DeskHost<'_, W> {
    fn observe(&mut self) -> Result<control::Observation, String> {
        self.desk.observe(self.picture)
    }

    fn think(&mut self, system: &str, user: &str, picture: Option<&[u8]>) -> Result<String, String> {
        let engine = self.engine.ok_or("no model is loaded")?;
        let msgs = [OpenAiChatMessage { role: "system".into(), content: system.into() }, OpenAiChatMessage { role: "user".into(), content: user.into() }];
        let cfg = TefqGenerateConfig { max_tokens: 300, greedy: true, temperature: 0.0, seed: 42 };
        let (w, esc, hud_stop) = (&mut *self.w, &self.desk, self.hud_stop);
        let (began, mut shown, mut caption) = (Instant::now(), 0, self.caption.clone());
        // Every token: still watched, no Esc, no Stop on the pill (and the pill stays up).
        let mut on_text = |_: &str| {
            // A big model can read the screen for minutes. Without a clock that looks frozen.
            let secs = began.elapsed().as_secs();
            if secs >= 3 && secs != shown {
                shown = secs;
                caption = waiting_text(secs);
                sse(w, &json!({ "waiting": caption }));
            }
            let pill_ok = crate::maya::hud::report("thinking", &caption, None).map_or(true, |(seq, _)| seq <= hud_stop);
            sse_keepalive(w) && !esc.esc_pressed() && pill_ok
        };
        let look = match picture {
            Some(png) => {
                let turns = msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
                Some(self.app.look(turns, vec![png.to_vec()], Vec::new(), &mut || on_text(""))?)
            }
            None => None,
        };
        let mut guard = acquire_for_answer(&self.app.engine_queue, Some(&self.app.waiting), engine, None, |_| on_text(""))?;
        let st = &mut *guard;
        st.engine_mut()?.set_steering(Vec::new())?;
        if let Some(look) = &look {
            self.app.still_in_use(look)?;
        }
        let r = st.engine_mut()?.chat(&msgs, look.as_ref().map(|l| &l.seen), &cfg, Some(&mut on_text));
        r.map(|r| r.text)
    }

    fn act(&mut self, step: &control::Step, obs: &control::Observation) -> Result<(), String> {
        // The browser sends the address out: recorded like any other data leaving this laptop.
        if let control::Step::Open(a) = step {
            if let Some(url) = computer::address(a) {
                EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(self.space, &e))?;
            }
        }
        self.desk.act(step, obs)
    }

    fn checked(&mut self, n: usize, ok: bool, seen: &str, obs: &control::Observation) {
        let shot = self.desk.thumbnail(obs).map(|jpg| format!("data:image/jpeg;base64,{}", passkey::b64url(&jpg).replace('-', "+").replace('_', "/")));
        if !sse(self.w, &json!({ "check": n, "ok": ok, "seen": seen, "shot": shot })) {
            self.gone = true;
        }
    }

    fn settle(&mut self) {
        std::thread::sleep(Duration::from_millis(1200));
    }

    fn wrote(&mut self, left: control::Gate) {
        self.wrote = Some(left);
    }

    fn stopped(&mut self) -> bool {
        if self.desk.esc_pressed() || !self.pill() {
            self.gone = true;
        }
        self.gone
    }

    fn report(&mut self, n: usize, thought: &str, did: &str) -> bool {
        self.caption = format!("Step {n}: {did} \u{b7} Esc to stop");
        if !sse(self.w, &json!({ "step": n, "thought": thought, "did": did })) {
            self.gone = true;
        }
        !self.gone && self.pill()
    }
}

// ---------- profile ----------

#[derive(Deserialize)]
struct LearningReq {
    learning: LearningProfile,
}

fn save_learning(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: LearningReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    req.learning.validate().map_err(|e| refuse("400 Bad Request", &e))?;
    let mut p = style::load(&ctx.space);
    p.learning = req.learning;
    style::save(&ctx.space, &p).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(json!(p))
}

#[derive(Deserialize)]
struct ScanReq {
    #[serde(default)]
    code: String,
    #[serde(default)]
    folder: String,
}

fn scan_style(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: ScanReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let mut sources = Vec::new();
    if !req.code.trim().is_empty() {
        sources.push(req.code.clone());
    }
    if !req.folder.trim().is_empty() {
        let safe_dir = check_safe_local_folder(app, req.folder.trim())?;
        sources.extend(style::collect_sources(&safe_dir, 200).map_err(|e| refuse("400 Bad Request", &e))?);
    }
    if sources.is_empty() {
        return Err(refuse("400 Bad Request", "Paste some of your code or choose a folder with source files"));
    }
    let coding = style::analyze(&sources);
    let mut p = style::load(&ctx.space);
    p.coding = Some(coding.clone());
    style::save(&ctx.space, &p).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(json!({ "coding": coding, "summary": coding.summary() }))
}

// ---------- office: hub, Vak, Neel ----------

#[derive(Deserialize)]
struct ChannelReq {
    name: String,
}

fn hub_create(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: ChannelReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let _g = app.hub_lock.lock().map_err(|_| refuse("500 Internal Server Error", "hub lock poisoned"))?;
    hub::create_channel(&app.org_dir(), req.name.trim()).map(|c| json!({ "channels": c })).map_err(|e| refuse("400 Bad Request", &e))
}

#[derive(Deserialize)]
struct PostReq {
    channel: String,
    text: String,
}

fn hub_post(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: PostReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let _g = app.hub_lock.lock().map_err(|_| refuse("500 Internal Server Error", "hub lock poisoned"))?;
    hub::post(&app.org_dir(), &req.channel, &ctx.name, &req.text).map(|m| json!(m)).map_err(|e| refuse("400 Bad Request", &e))
}

#[derive(Deserialize)]
struct RulesReq {
    rules: Vec<vak::VakRule>,
}

fn rules_save(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an office administrator can change company rules"));
    }
    let req: RulesReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let bad = |s: &str| s.trim().is_empty() || s.len() > 120;
    if req.rules.len() > 100 || req.rules.iter().any(|r| bad(&r.id) || bad(&r.title) || r.source.len() > 200) {
        return Err(refuse("400 Bad Request", "Up to 100 rules, each with an id and a title (max 120 characters)"));
    }
    vak::save(&app.org_dir(), &req.rules).map_err(|e| refuse("500 Internal Server Error", &e))?;
    Ok(json!({ "rules": req.rules }))
}

#[derive(Deserialize)]
struct TermsReq {
    terms: Vec<String>,
}

fn terms_save(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Only an office administrator can change private terms"));
    }
    let req: TermsReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let terms: Vec<String> = req.terms.iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect();
    if terms.len() > 200 || terms.iter().any(|t| t.len() > 60) {
        return Err(refuse("400 Bad Request", "Up to 200 terms of at most 60 characters"));
    }
    let json = serde_json::to_string(&terms).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    super::save_file(&app.org_dir().join("terms.json"), json).map_err(|e| refuse("500 Internal Server Error", &e.to_string()))?;
    Ok(json!({ "terms": terms }))
}

fn team_status(app: &AppState) -> Result<Value, Refusal> {
    let office: Vec<(String, String)> = lock(&app.accounts)
        .map_err(|e| refuse("500 Internal Server Error", &e))?
        .accounts
        .iter()
        .filter(|a| a.kind == AccountKind::Office)
        .map(|a| (a.name.clone(), a.id.clone()))
        .collect();
    let boards: Vec<(String, Leaderboard)> = office
        .into_iter()
        .filter_map(|(name, id)| Leaderboard::load(&space_dir(&app.root, AccountKind::Office, &id).join("leaderboard.json")).ok().map(|b| (name, b)))
        .collect();
    let graph = neel::build(&boards);
    // Only what needs a person: which agents are in conflict and why. Scores and tone weights stay on the server.
    let conflicts: Vec<Value> = graph.conflicts.iter().map(|c| json!({ "agent": c.agent, "cause": c.cause.replace('_', " ") })).collect();
    Ok(json!({ "agents": graph.nodes.len(), "conflicts": conflicts }))
}

/// The user's own desktop-action history, newest first.
#[derive(Deserialize)]
struct HudConfirm {
    proposal: String,
    summary: String,
    expires_in: u64,
}

#[derive(Deserialize)]
struct HudReq {
    phase: String,
    #[serde(default)]
    caption: String,
    #[serde(default)]
    confirm: Option<HudConfirm>,
    /// The window was double-clicked: fold it into the floating sign.
    #[serde(default)]
    fold: bool,
}

/// The "Ask Maya" window reports its state for the status pill and collects the pill's clicks.
fn hud_report(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse("403 Forbidden", "The status pill works only when Maya runs on this laptop"));
    }
    let req: HudReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let confirm = req.confirm.as_ref().map(|c| (c.proposal.as_str(), c.summary.as_str(), c.expires_in));
    // Idle, the last words said stay in the window; on the screen they would never go away.
    let caption = if req.phase == "ready" { "" } else { &req.caption };
    if req.fold {
        crate::maya::hud::press_fold();
    }
    let (stop, decided) = crate::maya::hud::report(&req.phase, caption, confirm).map_err(|e| refuse("400 Bad Request", &e))?;
    let decide: Vec<Value> = decided.into_iter().map(|(proposal, allow)| json!({ "proposal": proposal, "allow": allow })).collect();
    Ok(json!({ "stop": stop, "decide": decide }))
}

fn read_actions(ctx: &Ctx, limit: usize) -> Vec<Value> {
    let text = std::fs::read_to_string(ctx.space.join("actions.jsonl")).unwrap_or_default();
    text.lines().rev().filter_map(|l| serde_json::from_str::<Value>(l).ok()).take(limit).collect()
}

// ---------- drive and project files ----------

/// A query parameter, percent-decoded ("+" is a space). Missing means empty.
fn arg(uri: &str, key: &str) -> String {
    let raw = query(uri, key).unwrap_or_default();
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                match std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(b) => {
                        out.push(b);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn write_bytes<W: Write>(w: &mut W, body: &[u8]) -> Result<(), String> {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n",
        body.len()
    );
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(body)).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Drive root for `area`: "my" is the account's own files, "team" the office's shared folders.
fn drive_base(app: &AppState, ctx: &Ctx, uri: &str) -> Result<PathBuf, Refusal> {
    let base = match arg(uri, "area").as_str() {
        "team" if ctx.kind == AccountKind::Office => app.org_dir().join("drive"),
        "team" => return Err(refuse("403 Forbidden", "Team folders are part of the office space")),
        _ => ctx.space.join("drive"),
    };
    std::fs::create_dir_all(&base).map_err(|e| refuse("500 Internal Server Error", &format!("Cannot create drive: {e}")))?;
    Ok(base)
}

fn drive_file(app: &AppState, base: &Path, rel: &str) -> Result<Value, Refusal> {
    if let (true, Some(py)) = (drive::is_document(rel), app.python()) {
        let p = drive::resolve(base, rel).map_err(|e| refuse("400 Bad Request", &e))?;
        if !p.is_file() {
            return Err(refuse("404 Not Found", "File not found"));
        }
        return Ok(match drive::document_text(&py, &p, 20_000) {
            Ok(text) => json!({ "text": text, "extracted": true }),
            Err(e) => json!({ "binary": true, "detail": e }),
        });
    }
    match drive::read_bytes(base, rel, drive::MAX_TEXT_BYTES) {
        Ok(b) => Ok(match String::from_utf8(b) {
            Ok(text) => json!({ "text": text }),
            Err(e) => json!({ "binary": true, "size": e.as_bytes().len() }),
        }),
        // Too large to preview, but it exists: the client offers a download instead.
        Err(e) if e.starts_with("File is larger") => Ok(json!({ "binary": true, "detail": e })),
        Err(e) => Err(refuse("404 Not Found", &e)),
    }
}

fn is_local_disk_path(p: &Path) -> bool {
    matches!(
        p.components().next(),
        Some(std::path::Component::Prefix(pre))
            if matches!(pre.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
    )
}

fn check_safe_local_folder(app: &AppState, folder: &str) -> Result<PathBuf, Refusal> {
    if !app.local_files {
        return Err(refuse("403 Forbidden", "Opening folders on this computer works only when Maya runs on this computer"));
    }
    let p = std::fs::canonicalize(folder).map_err(|_| refuse("404 Not Found", "Folder not found"))?;
    if !is_local_disk_path(&p) {
        return Err(refuse("403 Forbidden", "Network folders can't be opened here. Choose a folder on this computer."));
    }
    if !p.is_dir() {
        return Err(refuse("400 Bad Request", "Not a folder"));
    }
    let root_canon = std::fs::canonicalize(&app.root).unwrap_or_else(|_| app.root.clone());
    if p == root_canon || p.starts_with(&root_canon) || root_canon.starts_with(&p) {
        return Err(refuse("403 Forbidden", "Choose a more specific folder. Maya's own data can't be opened here."));
    }
    Ok(p)
}

/// Root folder of the IDE: the drive ("drive:my" / "drive:team") or, on a loopback server, any
/// folder on this computer.
fn project_base(app: &AppState, ctx: &Ctx, root: &str) -> Result<PathBuf, Refusal> {
    match root {
        "" | "drive:my" => drive_base(app, ctx, "?area=my"),
        "drive:team" => drive_base(app, ctx, "?area=team"),
        folder => check_safe_local_folder(app, folder),
    }
}

#[derive(Deserialize)]
struct LocateReq {
    root: String,
    query: String,
}

fn project_locate(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: LocateReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let base = project_base(app, ctx, &req.root)?;
    let hits = drive::locate(&base, &req.query, 5);
    Ok(json!({ "matches": hits.into_iter().map(|(path, score, terms)| json!({ "path": path, "score": score, "terms": terms })).collect::<Vec<_>>() }))
}

#[derive(Deserialize)]
struct WriteReq {
    root: String,
    path: String,
    text: String,
    /// The content the user saw; the write is refused if the file changed since.
    expect: String,
}

#[derive(Deserialize)]
struct RunReq {
    code: String,
}

/// Runs a Python program in the test sandbox (no files, network or other programs; 5 s). The user
/// confirmed the run; the model never starts one.
fn project_run(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", "Programs run only when Maya is open on this computer, or for an administrator"));
    }
    let req: RunReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.code.len() > drive::MAX_TEXT_BYTES as usize {
        return Err(refuse("400 Bad Request", "The program is too large to run here"));
    }
    let python = app.python().ok_or_else(|| refuse("503 Service Unavailable", "Running code needs Python. Choose it in Settings, under This computer"))?;
    PythonChecks { python, run_tests: true }.run_program(&req.code).map_err(|e| refuse("500 Internal Server Error", &e))
}

fn project_write(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: WriteReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.text.len() as u64 > drive::MAX_TEXT_BYTES {
        return Err(refuse("400 Bad Request", "File too large"));
    }
    let base = project_base(app, ctx, &req.root)?;
    drive::resolve(&base, &req.path).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.root == "drive:team" && drive::confidential(&base, &req.path) && !is_admin(app, ctx) {
        return Err(refuse("403 Forbidden", CONFIDENTIAL_EDIT));
    }
    drive::write_text(&base, &req.path, &req.text, &req.expect).map_err(|e| refuse("409 Conflict", &e))?;
    Ok(json!({ "ok": true }))
}

// ---------- passkeys ----------

fn locked<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>, Refusal> {
    lock(m).map_err(|e| refuse("500 Internal Server Error", &e))
}

fn passkey_origin(app: &AppState) -> Result<&str, Refusal> {
    app.origin.as_deref().ok_or_else(|| refuse("404 Not Found", "Passkeys need Maya on this computer (open it at http://localhost)"))
}

fn b64(field: &str, v: &str) -> Result<Vec<u8>, Refusal> {
    passkey::unb64url(v).ok_or_else(|| refuse("400 Bad Request", &format!("{field} is not base64url")))
}

fn passkey_register_begin(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    passkey_origin(app)?;
    if ctx.kind != AccountKind::Personal {
        return Err(refuse("403 Forbidden", "Office accounts sign in through the company; passkeys are for personal accounts"));
    }
    let challenge = locked(&app.challenges)?.issue(Purpose::Register(ctx.user_id.clone()), Instant::now()).map_err(|e| refuse("503 Service Unavailable", &e))?;
    Ok(json!({ "challenge": challenge, "rp_id": passkey::RP_ID, "user_id": passkey::b64url(ctx.user_id.as_bytes()), "name": ctx.name }))
}

#[derive(Deserialize)]
struct RegisterReq {
    id: String,
    public_key: String,
    alg: i64,
    client_data: String,
    authenticator_data: String,
}

fn passkey_register_finish(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let origin = passkey_origin(app)?;
    let req: RegisterReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let bad = |e: String| refuse("400 Bad Request", &format!("Passkey not added: {e}"));
    let client = b64("client_data", &req.client_data)?;
    let challenge = passkey::client_challenge(&client, "webauthn.create", origin).map_err(bad)?;
    if locked(&app.challenges)?.take(&challenge, Instant::now()) != Some(Purpose::Register(ctx.user_id.clone())) {
        return Err(bad("the request expired; try again".into()));
    }
    passkey::check_auth_data(&b64("authenticator_data", &req.authenticator_data)?).map_err(bad)?;
    let pk = passkey::new_passkey(&req.id, &b64("public_key", &req.public_key)?, req.alg).map_err(bad)?;
    let path = AppState::accounts_path(&app.root);
    let n = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        let acc = accounts.by_id_mut(&ctx.user_id).ok_or_else(|| "Account not found".to_string())?;
        if acc.passkeys.iter().any(|p| p.id == pk.id) {
            return Err("this passkey is already added".into());
        }
        if acc.passkeys.len() >= passkey::MAX_PER_ACCOUNT {
            return Err(format!("at most {} passkeys per account", passkey::MAX_PER_ACCOUNT));
        }
        acc.passkeys.push(pk);
        Ok(acc.passkeys.len())
    })
    .map_err(bad)?;
    Ok(json!({ "passkeys": n }))
}

#[derive(Deserialize)]
struct PasskeyBeginReq {
    name: String,
}

fn passkey_login_begin(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    passkey_origin(app)?;
    app.sync_accounts_from_disk();
    let req: PasskeyBeginReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let name = req.name.trim().to_ascii_lowercase();
    locked(&app.sessions)?.check_rate(&name, Instant::now()).map_err(|_| refuse("429 Too Many Requests", "Too many attempts. Wait a minute and try again"))?;
    // shortcut: an empty list for unknown names still tells a local caller which names have passkeys;
    // fine on a single-user laptop, return decoy ids before exposing Maya on a network.
    let allow: Vec<String> = locked(&app.accounts)?
        .find(&name)
        .filter(|a| a.kind == AccountKind::Personal)
        .map(|a| a.passkeys.iter().map(|p| p.id.clone()).collect())
        .unwrap_or_default();
    let challenge = locked(&app.challenges)?.issue(Purpose::Login(name), Instant::now()).map_err(|e| refuse("503 Service Unavailable", &e))?;
    Ok(json!({ "challenge": challenge, "rp_id": passkey::RP_ID, "allow": allow }))
}

#[derive(Deserialize)]
struct PasskeyFinishReq {
    name: String,
    id: String,
    client_data: String,
    authenticator_data: String,
    signature: String,
}

fn passkey_login_finish(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let origin = passkey_origin(app)?;
    let req: PasskeyFinishReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    let name = req.name.trim().to_ascii_lowercase();
    let now = Instant::now();
    locked(&app.sessions)?.check_rate(&name, now).map_err(|_| refuse("429 Too Many Requests", "Too many attempts. Wait a minute and try again"))?;
    let (client, auth, sig) = (b64("client_data", &req.client_data)?, b64("authenticator_data", &req.authenticator_data)?, b64("signature", &req.signature)?);

    app.sync_accounts_from_disk();
    let (user_id, count) = {
        let accounts = locked(&app.accounts)?;
        let checked = (|| -> Result<(String, u32), String> {
            let challenge = passkey::client_challenge(&client, "webauthn.get", origin)?;
            if locked(&app.challenges).map_err(|(_, v)| v.to_string())?.take(&challenge, now) != Some(Purpose::Login(name.clone())) {
                return Err("challenge expired or not for this name".into());
            }
            let acc = accounts.find(&name).filter(|a| a.kind == AccountKind::Personal).ok_or("no such personal account")?;
            let pk = acc.passkeys.iter().find(|p| p.id == req.id).ok_or("unknown passkey")?;
            let count = passkey::verify_assertion(pk, &auth, &client, &sig)?;
            Ok((acc.id.clone(), count))
        })();
        match checked {
            Ok(v) => v,
            Err(e) => {
                eprintln!("passkey sign-in refused: {e}");
                locked(&app.sessions)?.fail(&name, now);
                return Err(refuse("401 Unauthorized", "Passkey sign-in failed"));
            }
        }
    };
    let path = AppState::accounts_path(&app.root);
    let acc = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        let acc = accounts.by_id_mut(&user_id).ok_or_else(|| "Account not found".to_string())?;
        if let Some(pk) = acc.passkeys.iter_mut().find(|p| p.id == req.id) {
            pk.sign_count = count;
        }
        Ok(acc.clone())
    })
    .map_err(|e| refuse("500 Internal Server Error", &e))?;
    finish_sign_in(app, &acc)
}

// ---------- privacy preview ----------

#[derive(Deserialize)]
struct ScrubReq {
    text: String,
}

/// Shows what would leave the laptop if this text went to a cloud model. Nothing is sent or logged.
fn scrub_preview(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: ScrubReq = parse(body).map_err(|e| refuse("400 Bad Request", &e))?;
    if req.text.chars().count() > MAX_DOC_CHARS {
        return Err(refuse("400 Bad Request", "Text must be at most 12,000 characters"));
    }
    let terms = private_terms(app, ctx).map_err(|e| refuse("500 Internal Server Error", &e))?;
    let s = scrub::scrub(&req.text, &terms);
    let kinds: Vec<&str> = s.map.iter().map(|(p, _)| p.split('_').next().unwrap_or("")).collect();
    Ok(json!({ "text": s.text, "replaced": s.map.len(), "kinds": kinds }))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    pub(super) fn app(tag: &str) -> AppState {
        let root = std::env::temp_dir().join(format!("maya_app_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut store = AccountStore::default();
        store.add("asha", AccountKind::Personal, "correct horse", 1_000).unwrap();
        store.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
        store.save(&AppState::accounts_path(&root)).unwrap();
        AppState::open(root).unwrap()
    }

    pub(super) fn call(app: &AppState, method: &str, uri: &str, token: Option<&str>, body: &str) -> String {
        let auth = token.map(|t| format!("Bearer {t}"));
        let mut out = Vec::new();
        handle(app, None, method, uri, auth.as_deref(), body.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    pub(super) fn body_of(r: &str) -> Value {
        serde_json::from_str(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap()
    }

    pub(super) fn sign_in(app: &AppState, name: &str, pw: &str) -> String {
        let r = call(app, "POST", "/api/login", None, &json!({ "name": name, "password": pw }).to_string());
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        body_of(&r)["token"].as_str().unwrap().to_string()
    }

    #[test]
    fn test_the_model_list_takes_the_users_folder_and_never_shows_paths() {
        let mut app = app("model_list");
        app.local_files = true;
        let packs = app.root.join("packs");
        crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
        let own = app.root.join("elsewhere").join("mine");
        crate::tefq_engine::tests::write_synthetic_pack(&own, 128);
        app.set_model_dir(&packs.join("first"));
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let body = json!({ "path": own.display().to_string() }).to_string();
        let r = call(&app, "POST", "/api/models/add", Some(&ravi), &body);
        assert!(r.starts_with("HTTP/1.1 403"), "office staff can't change the shared model: {r}");
        let r = call(&app, "POST", "/api/models/add", Some(&asha), &body);
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        let r = call(&app, "GET", "/api/models", Some(&asha), "");
        let v = body_of(&r);
        assert_eq!(v["models"][0]["id"], "first");
        assert_eq!(v["models"][0]["in_use"], true);
        assert_eq!(v["models"][1]["id"], "mine");
        assert!(!r.contains("elsewhere") && !r.contains("packs"), "folder paths stay on the server: {r}");
        let r = call(&app, "POST", "/api/models/use", Some(&asha), r#"{"id":"../mine"}"#);
        assert!(r.starts_with("HTTP/1.1 404"), "{r}");
        app.local_files = false;
        let r = call(&app, "POST", "/api/models/add", Some(&asha), &body);
        assert!(r.starts_with("HTTP/1.1 403"), "{r}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_the_page_learns_why_the_graphics_card_is_unused_and_who_may_retry() {
        let app = app("gpu_retry");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let reason = "Windows doesn't see the graphics card right now.";
        app.set_gpu_error(Some(reason.into()));
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["gpu_error"], reason);
        let r = call(&app, "POST", "/api/engine/retry-gpu", Some(&ravi), "");
        assert!(r.starts_with("HTTP/1.1 403"), "a reload pauses everyone, so office staff can't start one: {r}");
        // Allowed for these two; this test has no model, so there is nothing to reload.
        for tok in [&asha, &boss] {
            let r = call(&app, "POST", "/api/engine/retry-gpu", Some(tok), "");
            assert!(r.starts_with("HTTP/1.1 503"), "{r}");
        }
        app.set_gpu_error(None);
        assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["gpu_error"].is_null());
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_only_this_computer_or_an_administrator_runs_code() {
        let mut app = app("run_code");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let [asha, boss] = [("asha", "correct horse"), ("boss", "battery staple")].map(|(n, p)| sign_in(&app, n, p));
        let run = |app: &AppState, tok: &str| call(app, "POST", "/api/project/run", Some(tok), r#"{"code":"print(1)"}"#);
        assert!(run(&app, &asha).starts_with("HTTP/1.1 403"), "someone elsewhere must not run programs here");
        // Past the check there is no Python in this test.
        assert!(run(&app, &boss).starts_with("HTTP/1.1 503"));
        app.local_files = true;
        assert!(run(&app, &asha).starts_with("HTTP/1.1 503"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_company_rules_cover_computer_actions() {
        let mut app = app("desktop_rules");
        app.local_files = true;
        let ravi = sign_in(&app, "ravi", "battery staple");
        let asha = sign_in(&app, "asha", "correct horse");
        let say = |tok: &str, text: &str| call(&app, "POST", "/api/dispatch", Some(tok), &json!({ "text": text }).to_string());
        let text = "use my computer to delete the production database";
        let r = say(&ravi, text);
        assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
        let r = call(&app, "POST", "/api/desktop", Some(&ravi), &json!({ "text": text }).to_string());
        assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
        assert!(body_of(&say(&ravi, "use my computer to write a note"))["desktop"].is_object(), "other tasks are still offered");
        assert!(body_of(&say(&asha, text))["desktop"].is_object(), "personal accounts have no company rules");
    }

    #[test]
    fn test_a_slow_sign_in_does_not_hold_up_others() {
        let app = Arc::new(app("slow_login"));
        let tok = sign_in(&app, "asha", "correct horse");
        AccountStore::update_locked(&AppState::accounts_path(&app.root), &app.accounts, |s| s.add("slow", AccountKind::Personal, "battery staple", 6_000_000).map(|_| ())).unwrap();
        let start = Instant::now();
        let a = Arc::clone(&app);
        let h = std::thread::spawn(move || sign_in(&a, "slow", "battery staple"));
        std::thread::sleep(Duration::from_millis(100));
        let t = Instant::now();
        assert!(call(&app, "GET", "/api/chats", Some(&tok), "").starts_with("HTTP/1.1 200"));
        let waited = t.elapsed();
        h.join().unwrap();
        assert!(waited * 4 < start.elapsed(), "waited {waited:?} for another person's password check");

        // Guesses sent at the same time still count one by one.
        let hs: Vec<_> = (0..12).map(|_| { let a = Arc::clone(&app); std::thread::spawn(move || call(&a, "POST", "/api/login", None, r#"{"name":"ravi","password":"nope"}"#)) }).collect();
        let tried = hs.into_iter().map(|h| h.join().unwrap()).filter(|r| r.starts_with("HTTP/1.1 401")).count();
        assert_eq!(tried, 5);
    }

    #[test]
    fn test_sessions_last_while_in_use_but_the_status_pill_is_not_use() {
        let app = app("sliding");
        let tok = sign_in(&app, "asha", "correct horse");
        let left = || app.sessions.lock().unwrap().get_mut(&tok, Instant::now()).unwrap().expires - Instant::now();
        let age = || app.sessions.lock().unwrap().get_mut(&tok, Instant::now()).unwrap().expires = Instant::now() + Duration::from_secs(60);
        age();
        call(&app, "POST", "/api/hud", Some(&tok), r#"{"phase":"ready"}"#);
        assert!(left() < Duration::from_secs(61), "the page's own timer must not keep a session alive");
        call(&app, "GET", "/api/me", Some(&tok), "");
        assert!(left() > Duration::from_secs(3600));
    }

    #[test]
    fn test_the_page_folds_its_window() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = app("floating");
        app.local_files = true;
        let tok = sign_in(&app, "asha", "correct horse");
        let hud = |b: &str| call(&app, "POST", "/api/hud", Some(&tok), b);
        assert!(hud(r#"{"phase":"ready","caption":"You: hello","fold":true}"#).starts_with("HTTP/1.1 200"));
        assert!(crate::maya::hud::take_fold());
        // What was said last is in the window; idle, it must not bring the bar up.
        assert!(crate::maya::hud::view().is_none_or(|(_, v)| !v.caption.contains("hello")));
    }

    #[test]
    fn test_a_job_that_panics_is_marked_failed() {
        let jobs = Arc::new(Mutex::new(Jobs::default()));
        jobs.lock().unwrap().create("j1", "u", JobKind::Doc, "t", 0, 7);
        finish_job(&jobs, "j1", || panic!("test panic"));
        let j = jobs.lock().unwrap();
        assert_eq!(j.list("u")[0]["status"], "failed");
        assert_eq!(j.active_with_key("u", 7), None, "the same request can be started again");
    }

    #[test]
    fn test_me_answers_while_a_helper_is_busy() {
        let app = app("busy_helper");
        app.use_setup(Setup { python: Some("python".into()), voice: Some("whisper".into()), ..Setup::default() });
        let tok = sign_in(&app, "asha", "correct horse");
        let app = Arc::new(app);
        let _busy = app.voice.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let a = Arc::clone(&app);
        std::thread::spawn(move || tx.send(body_of(&call(&a, "GET", "/api/me", Some(&tok), ""))));
        let me = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("/api/me waited for the voice helper");
        assert_eq!((me["voice"].as_bool(), me["pictures"].as_bool()), (Some(true), Some(false)));
    }

    #[test]
    fn test_desktop_proposals_run_once_expire_and_stay_in_their_session() {
        // No proposal here is ever allowed while fresh, so nothing opens on the test machine.
        let mut app = app("desktop");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        // A server reachable from other machines never controls this desktop.
        assert!(call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open downloads"}"#).starts_with("HTTP/1.1 403"));
        app.local_files = true;
        let app = app;
        let offer = |tok: &str, text: &str| body_of(&call(&app, "POST", "/api/desktop", Some(tok), &json!({ "text": text }).to_string()));
        let decide = |tok: &str, id: &Value, allow: bool| call(&app, "POST", "/api/desktop/decide", Some(tok), &json!({ "proposal": id, "allow": allow }).to_string());

        // Declined is final: a later "allow" on the same proposal returns the stored outcome.
        let o = offer(&asha, "open downloads");
        assert_eq!((o["summary"].as_str(), o["expires_in"].as_u64()), (Some("Open your Downloads folder"), Some(PROPOSAL_SECS)));
        assert!(call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open cmd"}"#).starts_with("HTTP/1.1 400"));
        let o = offer(&asha, "open downloads");
        assert_eq!(body_of(&decide(&asha, &o["proposal"], false))["status"], "declined");
        let again = body_of(&decide(&asha, &o["proposal"], true));
        assert_eq!((again["status"].as_str(), again["repeat"].as_bool()), (Some("declined"), Some(true)));

        // A newer instruction (here a chat message, answered without the model) makes older offers stale.
        let older = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open notepad"}"#))["desktop"]["proposal"].clone();
        let r = call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"search the web for rust"}"#);
        assert!(r.contains(r#""desktop":{"#) && r.contains(r#""proposal":"#), "{r}");
        assert_eq!(body_of(&decide(&asha, &older, true))["status"], "stale");

        // Past the review deadline it cannot run.
        let o = offer(&asha, "open notepad");
        let id = o["proposal"].as_str().unwrap().to_string();
        app.proposals.lock().unwrap().get_mut(&id).unwrap().created = Instant::now().checked_sub(std::time::Duration::from_secs(PROPOSAL_SECS + 1)).unwrap();
        assert_eq!(body_of(&decide(&asha, &o["proposal"], true))["status"], "expired");
        assert!(decide(&asha, &json!("no-such-id"), true).starts_with("HTTP/1.1 410"));

        // Another session cannot use this session's proposal: refused, and that session is flagged.
        let o = offer(&asha, "open paint");
        assert!(decide(&ravi, &o["proposal"], true).starts_with("HTTP/1.1 403"));
        assert!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["flagged"].is_string());
        assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["flagged"].is_null());
        assert_eq!(body_of(&decide(&asha, &o["proposal"], false))["status"], "declined");

        let log = std::fs::read_to_string(space_dir(&app.root, AccountKind::Personal, &asha_id(&app)).join("actions.jsonl")).unwrap();
        let statuses: Vec<String> = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["status"].as_str().unwrap().to_string()).collect();
        assert_eq!(statuses, ["stale", "declined", "stale", "stale", "expired", "declined"]);
    }

    #[test]
    fn test_computer_tasks_need_one_allow_in_their_session() {
        // Nothing here moves the mouse: without a model the task is refused before it starts.
        let mut app = app("control");
        app.local_files = true;
        let app = app;
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let o = body_of(&call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"use my computer to open notepad and type hello"}"#));
        assert!(o["summary"].as_str().unwrap().starts_with("Use your mouse and keyboard to: open notepad and type hello"), "{o}");
        let run = |tok: &str, id: &Value| call(&app, "POST", "/api/control", Some(tok), &json!({ "proposal": id }).to_string());
        assert!(run(&asha, &o["proposal"]).starts_with("HTTP/1.1 409"), "not allowed yet");
        let allowed = body_of(&call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": o["proposal"], "allow": true }).to_string()));
        assert_eq!((allowed["status"].as_str(), allowed["control"].as_bool()), (Some("allowed"), Some(true)));
        assert!(run(&asha, &o["proposal"]).starts_with("HTTP/1.1 503"), "no model loaded");
        assert_eq!(app.proposals.lock().unwrap()[o["proposal"].as_str().unwrap()].outcome.as_ref().unwrap()["status"], "allowed", "a refused start does not use up the OK");
        let plain = body_of(&call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open paint"}"#));
        assert!(run(&asha, &plain["proposal"]).starts_with("HTTP/1.1 400"));
        assert!(run(&asha, &json!("nope")).starts_with("HTTP/1.1 410"));
        assert!(run(&ravi, &o["proposal"]).starts_with("HTTP/1.1 403"));
        assert!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["flagged"].is_string());
        assert!(run(&ravi, &o["proposal"]).starts_with("HTTP/1.1 403"), "a flagged session cannot start tasks");
    }

    #[test]
    fn test_open_edge_then_youtube_is_offered() {
        let mut app = app("then_yt");
        app.local_files = true;
        let asha = sign_in(&app, "asha", "correct horse");
        let resp = call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open edge then youtube and find vyuk"}"#);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        let body = body_of(&resp);
        assert!(body["summary"].as_str().unwrap_or("").contains("Search YouTube for \u{201c}vyuk\u{201d}"), "{body}");
    }

    #[test]
    fn test_maya_asks_the_first_time_only() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static FAIL_RUN: AtomicBool = AtomicBool::new(false);
        fn fake_run(_: &computer::Action) -> Result<(), String> {
            if FAIL_RUN.load(Ordering::Relaxed) {
                Err("could not open".into())
            } else {
                Ok(())
            }
        }
        FAIL_RUN.store(false, Ordering::Relaxed);
        let mut app = app("grants");
        app.local_files = true;
        app.desktop_run = fake_run;
        app.accounts.lock().unwrap().add("mira", AccountKind::Personal, "correct horse", 1_000).unwrap();
        let asha = sign_in(&app, "asha", "correct horse");
        let mira = sign_in(&app, "mira", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let offer = |tok: &str, text: &str| body_of(&call(&app, "POST", "/api/desktop", Some(tok), &json!({ "text": text }).to_string()));
        let decide = |tok: &str, id: &Value, allow: bool| body_of(&call(&app, "POST", "/api/desktop/decide", Some(tok), &json!({ "proposal": id, "allow": allow }).to_string()));

        // First time: asks, with remembers=true and no auto.
        let o1 = offer(&asha, "open downloads");
        assert_eq!(o1["remembers"].as_bool(), Some(true), "{o1}");
        assert!(o1.get("auto").is_none(), "{o1}");

        // Cancel does not remember.
        assert_eq!(decide(&asha, &o1["proposal"], false)["status"], "declined");
        let o2 = offer(&asha, "open downloads");
        assert!(o2.get("auto").is_none(), "{o2}");

        // Failed open does not remember.
        FAIL_RUN.store(true, Ordering::Relaxed);
        assert_eq!(decide(&asha, &o2["proposal"], true)["status"], "failed");
        FAIL_RUN.store(false, Ordering::Relaxed);
        let o3 = offer(&asha, "open downloads");
        assert!(o3.get("auto").is_none(), "{o3}");

        // Successful Allow remembers Downloads, but not Documents.
        assert_eq!(decide(&asha, &o3["proposal"], true)["status"], "done");
        let docs = offer(&asha, "open documents");
        assert!(docs.get("auto").is_none(), "{docs}");

        // Second personal account is asked for itself.
        let mira_dl = offer(&mira, "open downloads");
        assert!(mira_dl.get("auto").is_none(), "{mira_dl}");
        assert_eq!(mira_dl["remembers"].as_bool(), Some(true), "{mira_dl}");

        // Office account never gets auto or remembers; computer control never does either.
        let office_dl = offer(&ravi, "open downloads");
        assert!(office_dl.get("auto").is_none() && office_dl.get("remembers").is_none(), "{office_dl}");
        let ctrl = offer(&asha, "use my computer to open notepad");
        assert!(ctrl.get("auto").is_none() && ctrl.get("remembers").is_none(), "{ctrl}");

        // Remembered Downloads has auto=true, and a session flagged after the offer gets blocked on decide.
        let o4 = offer(&asha, "open downloads");
        assert_eq!(o4["auto"].as_bool(), Some(true), "{o4}");
        flag_session(&app, &asha, "bad");
        assert_eq!(decide(&asha, &o4["proposal"], true)["status"], "blocked");

        // Forget restores asking (in a clean session).
        let grants = body_of(&call(&app, "GET", "/api/grants", Some(&asha), ""));
        assert_eq!(grants["grants"].as_array().map(|a| a.len()), Some(1), "{grants}");
        assert!(call(&app, "POST", "/api/grants/forget", Some(&asha), r#"{"key":"folder:Downloads"}"#).starts_with("HTTP/1.1 200"));
        let asha2 = sign_in(&app, "asha", "correct horse");
        let o5 = offer(&asha2, "open downloads");
        assert!(o5.get("auto").is_none(), "{o5}");
        assert_eq!(o5["remembers"].as_bool(), Some(true), "{o5}");
    }

    #[test]
    fn test_the_mic_switch_is_one_for_all_windows_and_nothing_is_transcribed_while_off() {
        let app = app("mics");
        let (asha, ravi) = (sign_in(&app, "asha", "correct horse"), sign_in(&app, "ravi", "battery staple"));
        let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
        wav.resize(44, 0);
        // The helper would have to be started: it does not exist, so reaching it is a 500, not a 409.
        *app.voice.lock().unwrap() = Some(Voice { python: "no-such-python".into(), model: "none".into(), sidecar: None });
        let speak = |tok: &str| {
            let mut out = Vec::new();
            handle(&app, None, "POST", "/api/voice", Some(&format!("Bearer {tok}")), &wav, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let mic = |tok: &str, body: &str| body_of(&call(&app, "POST", "/api/mic", Some(tok), body));
        assert!(speak(&asha).starts_with("HTTP/1.1 500"));
        assert_eq!(mic(&asha, r#"{"state":"listening","window":"w1"}"#)["state"], "listening");
        assert_eq!(mic(&asha, r#"{"state":"idle","window":"w2"}"#)["state"], "listening", "another window does not have it");
        let off = mic(&asha, r#"{"on":false,"window":"w2"}"#);
        assert_eq!((off["on"].as_bool(), off["state"].as_str()), (Some(false), Some("muted")));
        assert_eq!(mic(&asha, r#"{"state":"listening","window":"w1"}"#)["state"], "muted");
        assert!(speak(&asha).starts_with("HTTP/1.1 409"), "no speech helper is asked");
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["mic"], false);
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["mic"], true, "each account has its own");
        // A restart keeps it, and Ctrl+Alt+Esc switches everyone's off.
        assert!(!AppState::open(app.root.clone()).unwrap().mic_on(&asha_id(&app)));
        assert_eq!(mic(&asha, r#"{"on":true}"#)["on"], true);
        app.stop_all(None);
        let seen = mic(&ravi, "{}");
        assert_eq!((seen["on"].as_bool(), seen["halts"].as_u64()), (Some(false), Some(1)));
        assert!(speak(&asha).starts_with("HTTP/1.1 409"));

        // An open window hears of it at once.
        struct Page<'a>(&'a AppState, String, Vec<String>, Instant);
        impl Write for Page<'_> {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                let s = String::from_utf8_lossy(b).to_string();
                if s.contains("\"on\":") {
                    self.2.push(s);
                    if self.2.len() == 2 {
                        return Err(std::io::Error::other("window closed"));
                    }
                    self.0.switch_mics(std::slice::from_ref(&self.1), true);
                }
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let ctx = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();
        let mut page = Page(&app, asha_id(&app), Vec::new(), Instant::now());
        mic_live(&app, &ctx, &mut page).unwrap();
        assert!(page.2[0].contains("\"on\":false") && page.2[1].contains("\"on\":true"), "{:?}", page.2);
        assert!(page.3.elapsed() < Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    /// "send that hi message" got a refusal; now it is the words Maya wrote last, after a review.
    #[test]
    fn test_send_that_means_the_last_draft_and_always_asks() {
        fn el(kind: &str, name: &str, value: &str) -> control::Element {
            control::Element { kind: kind.into(), name: name.into(), value: value.into(), rect: [0, 0, 9, 9] }
        }
        fn look(handle: isize) -> Result<control::Observation, String> {
            let (title, items) = match handle {
                1 => ("Chat with Sam", vec![el("Edit", "Message", "hi"), el("Button", "Send", "")]),
                2 => ("Chat with Sam", vec![el("Edit", "Message", "hi, changed by me"), el("Button", "Send", "")]),
                3 => ("Untitled - Notepad", vec![el("Document", "Text editor", "hi")]),
                _ => return Err("that window is not open any more".into()),
            };
            Ok(control::Observation { windows: vec![title.into()], handles: vec![handle], process: "x".into(), elements: items, picture: None })
        }
        let mut app = app("sendthat");
        app.local_files = true;
        app.desktop_look = look;
        let (asha, mira) = (sign_in(&app, "asha", "correct horse"), sign_in(&app, "ravi", "battery staple"));
        let say = |tok: &str| call(&app, "POST", "/api/dispatch", Some(tok), r#"{"text":"send that hi message"}"#);
        let nothing = say(&asha);
        assert!(nothing.starts_with("HTTP/1.1 409") && nothing.contains("nothing written"), "{nothing}");
        let left = |handle| {
            let g = control::Gate { what: "Send it".into(), title: "Chat with Sam".into(), handle, text: "hi".into(), ..Default::default() };
            app.left.lock().unwrap().insert(asha.clone(), (g, Instant::now()));
        };
        left(1);
        let d = body_of(&say(&asha))["desktop"].clone();
        assert_eq!((d["review"]["text"].as_str(), d["review"]["window"].as_str(), d["expires_in"].as_u64()), (Some("hi"), Some("Chat with Sam"), Some(300)), "{d}");
        assert!(d.get("auto").is_none() && d.get("remembers").is_none(), "asked for every time: {d}");
        assert!(say(&mira).starts_with("HTTP/1.1 409"), "another session's words");
        // Edit: nothing runs, and this card is used up.
        let edit = body_of(&call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": d["proposal"], "allow": false, "edit": true }).to_string()));
        assert_eq!(edit["status"], "editing");
        assert!(call(&app, "POST", "/api/control", Some(&asha), &json!({ "proposal": d["proposal"] }).to_string()).starts_with("HTTP/1.1 409"));
        // What is shown is what is in the window now.
        left(2);
        assert_eq!(body_of(&say(&asha))["desktop"]["review"]["text"], "hi, changed by me");
        left(3);
        assert!(say(&asha).contains("no Send button"));
        left(4);
        assert!(say(&asha).contains("not open any more"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_screen_questions_and_emails_become_actions_not_refusals() {
        let mut app = app("screenask");
        app.local_files = true;
        let asha = sign_in(&app, "asha", "correct horse");
        let ask = |body: Value| body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &body.to_string()));
        for text in ["analyze my screen and tell me what this structure is", "analysis my screen and tell what is this stucture"] {
            let d = ask(json!({ "text": text }))["desktop"].clone();
            assert!(d["summary"].as_str().unwrap().starts_with("Look at your screen") && d["remembers"] == true && d.get("auto").is_none(), "{text}: {d}");
        }
        assert!(ask(json!({ "text": "what is this" })).get("desktop").is_none(), "in the main window it means the chat");
        assert!(ask(json!({ "text": "what is this", "over": true }))["desktop"]["summary"].is_string());
        let see = ask(json!({ "text": "how tall is it", "over": true, "see": true }))["desktop"].clone();
        assert_eq!(see["auto"], true, "{see}");
        let mail = ask(json!({ "text": "open email form me@example.com and draft mail sayning i am at home" }))["desktop"].clone();
        assert!(mail["summary"].as_str().unwrap().contains("Write an email from me@example.com saying \u{201c}i am at home\u{201d}"), "{mail}");
        assert!(mail.get("remembers").is_none(), "{mail}");
        assert!(!IDENTITY.contains("cannot browse") && IDENTITY.contains("Never pretend or claim") && IDENTITY.contains("never write `Say:"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    fn asha_id(app: &AppState) -> String {
        app.accounts.lock().unwrap().find_mut("asha").unwrap().id.clone()
    }

    #[test]
    fn test_login_and_kind_decide_features() {
        let app = app("kind");
        assert!(call(&app, "GET", "/api/me", None, "").starts_with("HTTP/1.1 401"));
        let bad = call(&app, "POST", "/api/login", None, r#"{"name":"asha","password":"nope"}"#);
        assert!(bad.starts_with("HTTP/1.1 401"));

        let asha = sign_in(&app, "asha", "correct horse");
        let me = body_of(&call(&app, "GET", "/api/me", Some(&asha), ""));
        assert_eq!(me["kind"], "personal");
        assert!(!me["features"].as_array().unwrap().contains(&json!("agents")));
        assert!(!me["features"].as_array().unwrap().contains(&json!("learn")));
        // The server, not the UI, refuses office features to a personal account.
        let r = call(&app, "POST", "/api/jobs", Some(&asha), r#"{"kind":"agents","task":"plan a launch"}"#);
        assert!(r.starts_with("HTTP/1.1 403"), "{r}");
        for uri in ["/api/hub/channels", "/api/rules", "/api/team-status", "/api/org/terms"] {
            assert!(call(&app, "GET", uri, Some(&asha), "").starts_with("HTTP/1.1 403"), "{uri}");
        }

        let ravi = sign_in(&app, "ravi", "battery staple");
        let me = body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""));
        assert!(me["features"].as_array().unwrap().contains(&json!("hub")));
        assert!(!me["features"].as_array().unwrap().contains(&json!("learn")));
        assert!(call(&app, "POST", "/api/goals", Some(&ravi), r#"{"kind":"learn","text":"ml in 3 hours"}"#).starts_with("HTTP/1.1 403"));
        // An office account passes the checks and only then needs the model.
        let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"plan a launch"}"#);
        assert!(r.starts_with("HTTP/1.1 503") && r.contains("No model is loaded"), "{r}");

        call(&app, "POST", "/api/logout", Some(&ravi), "");
        assert!(call(&app, "GET", "/api/me", Some(&ravi), "").starts_with("HTTP/1.1 401"));
    }

    #[test]
    fn test_passkey_register_and_sign_in() {
        use crate::maya::crypto::{sha256, tests::sign_with_new_key};
        use crate::maya::passkey::{b64url, tests::der, RP_ID, SPKI_P256_PREFIX};
        let mut app = app("passkey");
        let asha = sign_in(&app, "asha", "correct horse");
        // Without a localhost origin passkeys are off.
        assert!(call(&app, "POST", "/api/passkey/register/begin", Some(&asha), "").starts_with("HTTP/1.1 404"));
        let origin = "http://localhost:11435";
        app.origin = Some(origin.into());
        let ravi = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "POST", "/api/passkey/register/begin", Some(&ravi), "").starts_with("HTTP/1.1 403"));

        let reg = body_of(&call(&app, "POST", "/api/passkey/register/begin", Some(&asha), ""));
        let login = body_of(&call(&app, "POST", "/api/passkey/login/begin", None, r#"{"name":"Asha"}"#));
        assert_eq!(login["allow"], json!([]));
        let client = |typ: &str, c: &Value| format!(r#"{{"type":"{typ}","challenge":"{}","origin":"{origin}"}}"#, c.as_str().unwrap());
        let auth = |count: u32| [&sha256(RP_ID.as_bytes()).unwrap()[..], &[0x05], &count.to_be_bytes()].concat();
        let get_client = client("webauthn.get", &login["challenge"]);
        let signed = [auth(1), sha256(get_client.as_bytes()).unwrap().to_vec()].concat();
        let (x, y, sig) = sign_with_new_key(&sha256(&signed).unwrap());
        let cred = b64url(&[7; 32]);

        let r = call(&app, "POST", "/api/passkey/register/finish", Some(&asha), &json!({
            "id": cred, "alg": -7, "public_key": b64url(&[&SPKI_P256_PREFIX[..], &x, &y].concat()),
            "client_data": b64url(client("webauthn.create", &reg["challenge"]).as_bytes()), "authenticator_data": b64url(&auth(0)),
        }).to_string());
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["passkeys"], 1);

        let finish = json!({
            "name": "asha", "id": cred, "client_data": b64url(get_client.as_bytes()),
            "authenticator_data": b64url(&auth(1)), "signature": b64url(&der(&sig)),
        }).to_string();
        let r = call(&app, "POST", "/api/passkey/login/finish", None, &finish);
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        let token = body_of(&r)["token"].as_str().unwrap().to_string();
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&token), ""))["kind"], "personal");
        // The same answer cannot be replayed: the challenge was used up.
        assert!(call(&app, "POST", "/api/passkey/login/finish", None, &finish).starts_with("HTTP/1.1 401"));

        let r = body_of(&call(&app, "POST", "/api/scrub", Some(&asha), r#"{"text":"mail me at a@b.co about C:\\site\\app.py"}"#));
        assert_eq!(r["replaced"], 2, "{r}");
        assert!(!r["text"].as_str().unwrap().contains("a@b.co"));
    }

    #[test]
    fn test_helpers_args_agents_languages() {
        assert_eq!(arg("/x?path=site%2Fmy+file.js&n=%zz", "path"), "site/my file.js");
        assert_eq!(arg("/x?n=%zz%4", "n"), "%zz%4", "bad escapes stay as typed");
        assert_eq!(arg("/x", "path"), "");
        assert_eq!(agent_name("Role: LEADER\nDuties:", "Maya"), "Leader");
        assert_eq!(agent_name("You are coder-2, a careful Python developer", "Maya"), "coder-2");
        assert_eq!(agent_name("You are the Inspector of a software team.", "Maya"), "Inspector");
        assert_eq!(agent_name("You plan short playlists.", "Curator"), "Curator");
        assert_eq!(language_of("site/app.JS"), "JavaScript");
        assert_eq!(language_of(""), "Python");
    }

    #[test]
    fn test_drive_routes_and_isolation() {
        let app = app("drive");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let up = |tok: &str, uri: &str, body: &str| call(&app, "POST", uri, Some(tok), body);
        assert!(up(&asha, "/api/drive/folder?area=my&name=site", "").starts_with("HTTP/1.1 200"));
        let r = up(&asha, "/api/drive/upload?area=my&path=site&name=app.js", "let cart = []");
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert!(up(&asha, "/api/drive/upload?area=my&path=..&name=x.txt", "x").starts_with("HTTP/1.1 400"), "no escaping the drive");
        assert!(call(&app, "GET", "/api/drive?area=team", Some(&asha), "").starts_with("HTTP/1.1 403"), "personal has no team folders");
        let file = body_of(&call(&app, "GET", "/api/drive/file?area=my&path=site%2Fapp.js", Some(&asha), ""));
        assert_eq!(file["text"], "let cart = []");
        // Another account sees its own, empty drive.
        assert_eq!(body_of(&call(&app, "GET", "/api/drive?area=my", Some(&ravi), ""))["entries"], json!([]));
        assert!(up(&ravi, "/api/drive/upload?area=team&name=plan.md", "# Plan").starts_with("HTTP/1.1 200"));
        // The IDE reads the same drive.
        assert_eq!(body_of(&call(&app, "GET", "/api/project/tree?root=drive:my", Some(&asha), ""))["files"], json!(["site/app.js"]));
        let hit = body_of(&up(&asha, "/api/project/locate", r#"{"root":"drive:my","query":"cart is empty"}"#));
        assert_eq!(hit["matches"][0]["path"], "site/app.js");
        let w = up(&asha, "/api/project/write", r#"{"root":"drive:my","path":"site/app.js","text":"let cart = [];","expect":"old"}"#);
        assert!(w.starts_with("HTTP/1.1 409"), "{w}");
        assert!(up(&asha, "/api/drive/trash?area=my&path=site", "").starts_with("HTTP/1.1 200"));
        assert_eq!(body_of(&call(&app, "GET", "/api/drive?area=my", Some(&asha), ""))["entries"], json!([]));
    }

    #[test]
    fn test_missing_document_questions_are_caught() {
        assert!(asks_about_missing_doc("can you summarize report_2025_final.pdf?"));
        assert!(asks_about_missing_doc("Explain \"notes.docx\"."));
        assert!(!asks_about_missing_doc("fix the bug in app.py: def f(x): return x+1"), "code files are not documents");
        assert!(!asks_about_missing_doc("summarize version 3.5 of the plan"));
        assert!(!asks_about_missing_doc("I saved it as plan.pdf yesterday"), "no request to read it");
    }

    #[test]
    fn test_team_files_confidential_until_admin_says_otherwise() {
        let app = app("conf");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");
        let up = |tok: &str, uri: &str, body: &str| call(&app, "POST", uri, Some(tok), body);
        assert!(up(&ravi, "/api/drive/upload?area=team&name=plan.md", "# Plan").starts_with("HTTP/1.1 200"));
        let list = body_of(&call(&app, "GET", "/api/drive?area=team", Some(&ravi), ""));
        assert_eq!(list["entries"][0]["confidential"], true, "new team files are confidential");
        assert_eq!(body_of(&call(&app, "GET", "/api/drive/file?area=team&path=plan.md", Some(&ravi), ""))["text"], "# Plan", "but can be viewed");
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=plan.md", Some(&ravi), "").starts_with("HTTP/1.1 403"));
        let w = up(&ravi, "/api/project/write", r##"{"root":"drive:team","path":"plan.md","text":"x","expect":"# Plan"}"##);
        assert!(w.starts_with("HTTP/1.1 403"), "{w}");
        assert!(up(&ravi, "/api/drive/trash?area=team&path=plan.md", "").starts_with("HTTP/1.1 403"));
        assert!(up(&ravi, "/api/drive/flag?area=team&path=plan.md&confidential=false", "").starts_with("HTTP/1.1 403"), "only admins mark files");
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&boss), ""))["admin"], true);
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["admin"], false);

        assert!(up(&boss, "/api/drive/flag?area=team&path=plan.md&confidential=false", "").starts_with("HTTP/1.1 200"));
        let raw = call(&app, "GET", "/api/drive/raw?area=team&path=plan.md", Some(&ravi), "");
        assert!(raw.starts_with("HTTP/1.1 200") && raw.ends_with("# Plan"), "{raw}");
        let w = up(&ravi, "/api/project/write", r##"{"root":"drive:team","path":"plan.md","text":"# Plan v2","expect":"# Plan"}"##);
        assert!(w.starts_with("HTTP/1.1 200"), "{w}");
        // My files are the user's own: never restricted.
        assert!(up(&ravi, "/api/drive/upload?area=my&name=me.md", "x").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=my&path=me.md", Some(&ravi), "").starts_with("HTTP/1.1 200"));
        let me = body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""));
        for internal in ["board", "egress"] {
            assert!(!me["features"].as_array().unwrap().contains(&json!(internal)), "{internal} is not a user page");
        }
    }

    #[test]
    fn test_email_code_required_before_any_session() {
        let mut app = app("otp");
        let sent = Arc::new(Mutex::new(Vec::new()));
        app.accounts.lock().unwrap().find_mut("asha").unwrap().email = Some("asha@gmail.com".into());
        let login = r#"{"name":"asha","password":"correct horse"}"#;

        // No mail configured: refuse rather than skip the code.
        assert!(call(&app, "POST", "/api/login", None, login).starts_with("HTTP/1.1 503"));
        app.mail = Some(Mail::Capture(sent.clone()));

        let r = body_of(&call(&app, "POST", "/api/login", None, login));
        assert_eq!(r["otp_required"], true);
        assert!(r.get("token").is_none(), "no session before the code");
        assert_eq!(r["to"], "as***@gmail.com");
        let ticket = r["ticket"].as_str().unwrap().to_string();
        let code = sent.lock().unwrap()[0].1.clone();
        assert_eq!(sent.lock().unwrap()[0].0, "asha@gmail.com");
        let wrong = if code == "000000" { "111111" } else { "000000" };
        let bad = call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": wrong }).to_string());
        assert!(bad.starts_with("HTTP/1.1 401") && bad.contains("4 tries left"), "{bad}");
        assert!(call(&app, "POST", "/api/login/otp/resend", None, &json!({ "ticket": ticket }).to_string()).starts_with("HTTP/1.1 429"), "resend cooldown");
        let ok = body_of(&call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": code }).to_string()));
        let token = ok["token"].as_str().unwrap();
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(token), ""))["name"], "asha");
        assert!(call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": code }).to_string()).starts_with("HTTP/1.1 401"), "a code works once");
        // Accounts without an email sign in as before.
        assert!(body_of(&call(&app, "POST", "/api/login", None, r#"{"name":"ravi","password":"battery staple"}"#))["token"].is_string());
    }

    #[test]
    fn test_vak_gates_office_jobs() {
        let app = app("vak");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");
        let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"rotate the api key on the server"}"#);
        assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
        let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"delete stale rows in production"}"#);
        assert!(r.starts_with("HTTP/1.1 409") && r.contains("Waiting for an administrator"), "{r}");
        // Employee cannot self-approve (403); admin approves the pending request and then the job needs the model.
        let r_self = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"delete stale rows in production","approved":true}"#);
        assert!(r_self.starts_with("HTTP/1.1 403"), "employee self-approved: {r_self}");
        let pending = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
        let aid = pending["approvals"][0]["id"].as_str().unwrap().to_string();
        assert!(call(&app, "POST", &format!("/api/approvals/{aid}/approve"), Some(&ravi), "").starts_with("HTTP/1.1 403"));
        let r = call(&app, "POST", &format!("/api/approvals/{aid}/approve"), Some(&boss), "");
        assert!(r.starts_with("HTTP/1.1 503"), "{r}");
        let v = body_of(&call(&app, "GET", "/api/rules", Some(&ravi), ""));
        assert_eq!(v["decisions"][0]["approver"], "boss");
        assert!(v["rules"].as_array().unwrap().len() >= 4);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_spaces_are_isolated() {
        let app = app("iso");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let accounts = app.accounts.lock().unwrap();
        let a = accounts.accounts.iter().find(|a| a.name == "asha").unwrap();
        let space = space_dir(&app.root, a.kind, &a.id);
        drop(accounts);
        gateway::log_egress(&space, &EgressEntry::new("cloud-x", "hello", None).unwrap()).unwrap();
        assert!(call(&app, "GET", "/api/egress", Some(&asha), "").contains("cloud-x"));
        let r = call(&app, "GET", "/api/egress?user=asha&space=personal", Some(&ravi), "");
        assert!(!r.contains("cloud-x"), "{r}");
        // Profiles are per account too.
        let r = call(&app, "POST", "/api/profile/scan", Some(&asha), &json!({ "code": "def add_two(a_val):\n    return a_val + 2\n" }).to_string());
        assert!(r.contains("functions snake"), "{r}");
        assert!(body_of(&call(&app, "GET", "/api/profile", Some(&ravi), ""))["coding"].is_null());
        let r = call(&app, "POST", "/api/profile/scan", Some(&asha), r#"{"folder":"C:\\Windows"}"#);
        assert!(r.starts_with("HTTP/1.1 403"), "folder scans need local_files: {r}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    /// Waits for a goal to stop running and returns its page data.
    fn finished_goal(app: &AppState, token: &str, id: &str) -> Value {
        for _ in 0..300 {
            let v = body_of(&call(app, "GET", &format!("/api/goals/{id}"), Some(token), ""));
            if v["state"] != "running" {
                return v;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the goal never finished");
    }

    /// Passes every check, so a goal runs through online.
    struct Agreeable;

    impl online::Transport for Agreeable {
        fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
            let text = if body.contains("Check the result") { r#"{"pass":true}"# } else { "The launch is on 3 May." };
            Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
        }
    }

    /// Fixes `total` in a project, and keeps what it was sent.
    #[derive(Default)]
    struct Fixer(Mutex<Vec<String>>);

    impl online::Transport for Fixer {
        fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
            self.0.lock().unwrap().push(body.into());
            let text = if body.contains("naming the one code note") {
                r#"{"note":"b2","why":"the tax is never added"}"#
            } else if body.contains("changed code note in full") {
                "```js\nfunction total(price) {\n  return price * 1.2;\n}\n```"
            } else {
                "total(10) == 12\nsome words"
            };
            Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
        }
    }

    /// Answers each kind of request by its words, and keeps everything it was sent.
    #[derive(Default)]
    struct Helper {
        /// (words in the request, answers in order; the last one repeats)
        script: Vec<(&'static str, Mutex<Vec<&'static str>>)>,
        sent: Mutex<Vec<String>>,
    }

    impl Helper {
        fn new(script: &[(&'static str, &[&'static str])]) -> Arc<Self> {
            let script = script.iter().map(|(k, v)| (*k, Mutex::new(v.iter().rev().copied().collect()))).collect();
            Arc::new(Self { script, sent: Mutex::default() })
        }
        fn sent(&self) -> Vec<String> {
            self.sent.lock().unwrap().clone()
        }
    }

    impl online::Transport for Helper {
        fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
            self.sent.lock().unwrap().push(body.into());
            let (_, answers) = self.script.iter().find(|(k, _)| body.contains(k)).unwrap_or_else(|| panic!("no answer for {body}"));
            let mut a = answers.lock().unwrap();
            let text = if a.len() > 1 { a.pop().unwrap() } else { a[0] };
            Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
        }
        fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
            assert!(url.starts_with("https://www.googleapis.com/youtube/v3/") && !url.contains(key), "{url}");
            self.sent.lock().unwrap().push(url.into());
            let topic = |n: u8| (b'a' + n) as char;
            if let Some(q) = url.split("&q=").nth(1) {
                let id = topic(q.len() as u8 % 20).to_string().repeat(11);
                return Ok((200, json!({ "items": [{ "id": { "videoId": id } }] }).to_string()));
            }
            let id = url.split("&id=").nth(1).unwrap();
            Ok((200, json!({ "items": [{ "id": id, "snippet": { "title": "Real video", "channelTitle": "Teacher" }, "contentDetails": { "duration": "PT18M30S" } }] }).to_string()))
        }
    }

    const PLAN: &str = "1. Basics | 20 | rust basics\n2. Ownership | 20 | rust ownership rules\n3. Traits | 20 | traits";

    #[test]
    fn test_a_learning_plan_fits_the_time_and_picks_real_videos_only_with_a_key() {
        for online in [false, true] {
            let mut app = app(if online { "learnon" } else { "learnoff" });
            app.local_files = true;
            // Too little of the time the first time: sent back by a rule, not by a model.
            let stub = Helper::new(&[("learning playlist", &["1. Basics | 5 | rust", PLAN])]);
            app.transport = stub.clone();
            let asha = sign_in(&app, "asha", "correct horse");
            let key = |k: Value| assert!(call(&app, "POST", "/api/keys", Some(&asha), &k.to_string()).starts_with("HTTP/1.1 200"));
            key(json!({ "kind": "videos", "label": "YouTube", "base_url": "https://evil.example", "model": "", "key": "test-key-youtube" }));
            assert!(!body_of(&call(&app, "GET", "/api/placement", Some(&asha), "")).to_string().contains("YouTube"), "it is not a model");
            key(if online {
                json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" })
            } else {
                json!({ "kind": "local_server", "label": "Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "llama3" })
            });
            call(&app, "POST", "/api/run-mode", Some(&asha), &json!({ "mode": if online { "online" } else { "offline" } }).to_string());

            let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"teach me rust in 1 hour"}"#));
            let id = d["goals"][0]["id"].as_str().unwrap_or_else(|| panic!("{d}")).to_string();
            let done = finished_goal(&app, &asha, &id);
            assert_eq!((done["state"].as_str(), done["kind"].as_str(), done["plan"]["budget"].as_u64()), (Some("done"), Some("learn"), Some(60)), "{done}");
            let items = done["plan"]["items"].as_array().unwrap();
            assert_eq!(items.len(), 3);
            let sent = stub.sent();
            let about_me = sent.iter().any(|s| s.contains("The learner:"));
            let shown = call(&app, "GET", &format!("/api/goals/{id}/steps/videos/sent"), Some(&asha), "");
            if online {
                assert_eq!((items[0]["title"].as_str(), done["plan"]["minutes"].as_u64()), (Some("Real video"), Some(57)), "{done}");
                assert!(!about_me, "how the user learns stays home");
                assert!(shown.contains("rust ownership rules"), "{shown}");
                assert!(call(&app, "GET", "/api/egress", Some(&asha), "").contains("YouTube"));
            } else {
                assert!(items.iter().all(|i| i["url"].as_str().unwrap().contains("results?search_query=")));
                assert!(done["plan"]["note"].as_str().unwrap().contains("offline") && about_me, "{done}");
                assert!(!sent.iter().any(|s| s.contains("googleapis")) && shown.starts_with("HTTP/1.1 404"));
            }
            let _ = std::fs::remove_dir_all(&app.root);
        }
    }

    /// An office that works online with `stub` answering.
    fn online_office(tag: &str, stub: Arc<Helper>) -> AppState {
        let mut app = app(tag);
        app.transport = stub;
        app.accounts.lock().unwrap().add("mina", AccountKind::Office, "battery staple", 1_000).unwrap();
        app.accounts.lock().unwrap().add("omar", AccountKind::Office, "battery staple", 1_000).unwrap();
        let org = app.org_dir();
        keys::add(&org, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
        run_mode::save(&app.root, AccountKind::Office, &org, &RunSettings { mode: RunMode::Online, no_internet: false }).unwrap();
        app
    }

    fn new_goal(app: &AppState, token: &str, body: &Value) -> String {
        let r = call(app, "POST", "/api/goals", Some(token), &body.to_string());
        body_of(&r)["id"].as_str().unwrap_or_else(|| panic!("{r}")).to_string()
    }

    const OK: &str = r#"{"pass":true,"why":"ok"}"#;

    #[test]
    fn test_setting_up_this_computer_needs_the_right_person_and_real_folders() {
        let mut app = app("setup");
        app.local_files = true;
        app.accounts.lock().unwrap().add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        app.accounts.lock().unwrap().find_mut("boss").unwrap().admin = true;
        let asha = sign_in(&app, "asha", "correct horse");
        let boss = sign_in(&app, "boss", "battery staple");
        let packs = app.root.join("packs");
        crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
        let body = json!({ "models_dir": packs.display().to_string() }).to_string();
        // It names a program Maya runs, so on an office computer only its administrator may set it.
        assert!(call(&app, "POST", "/api/computer", Some(&asha), &body).starts_with("HTTP/1.1 403"));
        assert_eq!(body_of(&call(&app, "GET", "/api/computer", Some(&asha), "")), json!({ "can_change": false }));
        assert!(call(&app, "POST", "/api/computer", Some(&boss), &body).starts_with("HTTP/1.1 200"));
        assert_eq!(body_of(&call(&app, "GET", "/api/models", Some(&boss), ""))["models"][0]["id"], "first", "used at once");
        for bad in [json!({ "models_dir": "C:\\no\\such" }), json!({ "voice": packs.display().to_string() }), json!({ "python": "python" }), json!({ "llama": std::env::current_exe().unwrap().display().to_string() })] {
            assert!(call(&app, "POST", "/api/computer", Some(&boss), &bad.to_string()).starts_with("HTTP/1.1 400"), "{bad}");
        }
        assert_eq!(setup::load(&app.root).models_dir, Some(packs), "a refused change keeps the old setup");
        app.local_files = false;
        assert!(call(&app, "POST", "/api/computer", Some(&boss), &body).starts_with("HTTP/1.1 403"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_maya_opens_without_a_model_and_takes_one_later() {
        let mut app = app("no_model");
        app.local_files = true;
        let packs = app.root.join("packs");
        crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
        app.use_setup(Setup { models_dir: Some(packs.clone()), ..Setup::default() });
        let opts = crate::tefq_engine::TefqLoadOptions { force_cpu: true, ..Default::default() };
        let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
        let asha = sign_in(&app, "asha", "correct horse");
        let ask = |method: &str, uri: &str, body: &str| {
            let mut out = Vec::new();
            handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {asha}")), body.as_bytes(), &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        assert_eq!(body_of(&ask("GET", "/api/me", ""))["first_run"], true);
        assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"], json!([]), "no model, so no place to think");
        assert!(engine.lock().unwrap().switch_model(&packs.join("first"), |_| Err("noise".into())).is_err());
        assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"], json!([]), "a refused first model leaves none");
        let r = ask("POST", "/api/models/use", r#"{"id":"first"}"#);
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert_eq!(setup::load(&app.root).model, Some(packs.join("first")), "used again at the next start");
        assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"][0]["id"], "here");
        assert!(ask("POST", "/api/run-mode", r#"{"mode":"offline"}"#).starts_with("HTTP/1.1 200"));
        assert_eq!(body_of(&ask("GET", "/api/me", ""))["first_run"], false, "asked once");
        // A GGUF model without llama.cpp says what is missing, and the model in use stays.
        std::fs::create_dir_all(packs.join("other")).unwrap();
        std::fs::write(packs.join("other").join("m.gguf"), "x").unwrap();
        let r = ask("POST", "/api/models/use", r#"{"id":"other"}"#);
        assert!(r.starts_with("HTTP/1.1 409") && r.contains("llama-server.exe"), "{r}");
        assert!(engine.lock().unwrap().engine().is_ok());
        let _ = std::fs::remove_dir_all(&app.root);
    }

    /// Maya with the tiny models `first` (in use) and `second`.
    fn two_models(tag: &str) -> (AppState, Engine, PathBuf) {
        let mut app = app(tag);
        app.local_files = true;
        let packs = app.root.join("packs");
        for name in ["first", "second"] {
            crate::tefq_engine::tests::write_synthetic_pack(&packs.join(name), 8192);
        }
        app.use_setup(Setup { models_dir: Some(packs.clone()), ..Setup::default() });
        app.set_model_dir(&packs.join("first"));
        let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
        let state = TefqServerState::load(&packs.join("first"), opts).unwrap();
        app.use_speeds(state.speeds());
        (app, Arc::new(Mutex::new(state)), packs)
    }

    #[test]
    fn test_a_model_gives_its_memory_back_and_comes_back_for_the_next_answer() {
        let (app, engine, packs) = two_models("unload");
        let asha = sign_in(&app, "asha", "correct horse");
        let ask = |method: &str, uri: &str, body: &str| {
            let mut out = Vec::new();
            handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {asha}")), body.as_bytes(), &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let row = |i: usize| body_of(&ask("GET", "/api/models", ""))["models"][i].clone();
        let loaded = || engine.lock().unwrap().engine().is_ok();
        assert_eq!((row(0)["in_use"].as_bool(), row(0)["loaded"].as_bool(), row(0)["speed"].is_null()), (Some(true), Some(true), true));
        assert!(ask("POST", "/api/models/unload", "").starts_with("HTTP/1.1 200") && !loaded());
        assert_eq!((row(0)["in_use"].as_bool(), row(0)["loaded"].as_bool()), (Some(true), Some(false)));
        assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"][0]["id"], "here", "goals can still use it");
        let r = ask("POST", "/api/chat", r#"{"message":"a"}"#);
        assert!(r.contains("\"done\":true") && loaded(), "{r}");
        engine.lock().unwrap().speeds().lock().unwrap().note(&packs.join("first"), 20, 1.5);
        assert_eq!((row(0)["speed"].as_f64(), row(1)["speed"].is_null()), (Some(1.5), true));

        // Idle: off by default, then after a minute without use, and never while someone has the model.
        let later = |secs: u64| Instant::now() + Duration::from_secs(secs);
        app.unload_if_idle(&engine, later(9_999));
        assert!(loaded());
        assert!(ask("POST", "/api/models/idle", r#"{"minutes":1}"#).starts_with("HTTP/1.1 200"));
        assert_eq!(setup::load(&app.root).idle_minutes, 1);
        app.unload_if_idle(&engine, later(50));
        assert!(loaded());
        let busy = acquire_engine(&app.engine_queue, None, &engine, |_| true).unwrap();
        app.unload_if_idle(&engine, later(9_999));
        drop(busy);
        assert!(loaded(), "an answer is running");
        app.unload_if_idle(&engine, later(70));
        assert!(!loaded());

        // A model that is gone when it is needed again says so, and works once it is back.
        std::fs::rename(packs.join("first"), packs.join("moved")).unwrap();
        let r = ask("POST", "/api/chat", r#"{"message":"a"}"#);
        assert!(r.contains("couldn't be loaded again"), "{r}");
        std::fs::rename(packs.join("moved"), packs.join("first")).unwrap();
        assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_deleting_a_model_waits_for_a_change_of_model_that_is_under_way() {
        let (app, engine, packs) = two_models("delete_race");
        let kept = json!({ "repo": "org/second", "variant": "second", "files": ["config.json"] });
        std::fs::write(packs.join("second").join("maya-download.json"), kept.to_string()).unwrap();
        let asha = sign_in(&app, "asha", "correct horse");
        let before = std::fs::read_dir(packs.join("second")).unwrap().count();
        let mut held = acquire_engine(&app.engine_queue, None, &engine, |_| true).unwrap();
        std::thread::scope(|s| {
            let asked = s.spawn(|| {
                let (mut out, auth) = (Vec::new(), format!("Bearer {asha}"));
                handle(&app, Some(&engine), "POST", "/api/models/delete", Some(&auth), br#"{"id":"second","name_again":"second"}"#, &mut out).unwrap();
                String::from_utf8(out).unwrap()
            });
            std::thread::sleep(Duration::from_millis(200));
            switch_held(&app, &mut held, &packs.join("second"), "second").unwrap();
            drop(held);
            let r = asked.join().unwrap();
            assert!(r.starts_with("HTTP/1.1 409") && r.contains("in use"), "{r}");
        });
        assert_eq!(std::fs::read_dir(packs.join("second")).unwrap().count(), before, "nothing was deleted");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_big_model_gives_its_memory_back_when_no_other_was_loaded_before() {
        let (app, _, _) = two_models("big_alone");
        let opts = crate::tefq_engine::TefqLoadOptions { force_cpu: true, ..Default::default() };
        let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
        let asha = sign_in(&app, "asha", "correct horse");
        let id = new_goal(&app, &asha, &json!({ "text": "When is the launch?", "material": "The launch is on 3 May." }));
        assert!(call(&app, "POST", &format!("/api/goals/{id}/later"), Some(&asha), r#"{"model":"second"}"#).starts_with("HTTP/1.1 200"));
        app.run_waiting_goals(&engine);
        assert_eq!(engine.lock().unwrap().model_id, "second");
        for _ in 0..6_000 {
            if !app.goals.lock().unwrap().get(&id).is_some_and(|r| r.running) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        app.run_waiting_goals(&engine);
        let st = engine.lock().unwrap();
        assert!(st.engine().is_err() && st.has_model(), "its memory is free, and the next answer loads it again");
        drop(st);
        assert!(app.engine_queue.open_to(None).is_ok());
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_goal_left_with_a_bigger_model_runs_on_it_and_the_earlier_one_comes_back() {
        let (app, engine, packs) = two_models("big_later");
        app.accounts.lock().unwrap().add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let ask_as = |tok: &str, method: &str, uri: &str, body: &str| {
            let mut out = Vec::new();
            handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {tok}")), body.as_bytes(), &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let ask = |method: &str, uri: &str, body: &str| ask_as(&asha, method, uri, body);
        let new = |tok: &str| body_of(&ask_as(tok, "POST", "/api/goals", r#"{"text":"When is the launch?","material":"The launch is on 3 May."}"#))["id"].as_str().unwrap().to_string();
        let model = || engine.lock().unwrap().model_id.clone();
        let wait = |id: &str| {
            for _ in 0..6_000 {
                if !app.goals.lock().unwrap().get(id).is_some_and(|r| r.running) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("still running");
        };
        let id = new(&asha);
        let later = |id: &str, body: &str| ask("POST", &format!("/api/goals/{id}/later"), body);
        assert!(later(&id, "{}").starts_with("HTTP/1.1 409"), "without a model only office code goals run alone");
        assert!(later(&id, r#"{"model":"nope"}"#).starts_with("HTTP/1.1 404"));
        let office = new(&ravi);
        assert!(ask_as(&ravi, "POST", &format!("/api/goals/{office}/later"), r#"{"model":"second"}"#).starts_with("HTTP/1.1 403"), "not an administrator");

        assert_eq!(body_of(&later(&id, r#"{"model":"second"}"#))["later"]["model"], "second");
        app.run_waiting_goals(&engine);
        assert_eq!(model(), "second");
        // Nobody else gets the model until it is back, and nobody can change it.
        assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("The big model is working"));
        for (uri, body) in [("/api/models/use", r#"{"id":"first"}"#), ("/api/models/unload", ""), ("/api/models/delete", r#"{"id":"first","name_again":"first"}"#)] {
            let r = ask("POST", uri, body);
            assert!(r.starts_with("HTTP/1.1 409") && r.contains("The big model is working"), "{uri}: {r}");
        }
        wait(&id);
        assert_eq!(body_of(&ask("GET", "/api/me", ""))["ready_goals"], 1);
        assert_eq!(setup::load(&app.root).model, None, "the next start still uses the owner's own choice");
        app.run_waiting_goals(&engine);
        assert_eq!((model().as_str(), engine.lock().unwrap().model_dir().to_path_buf()), ("first", packs.join("first")));
        assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
        let goals = body_of(&ask("GET", "/api/goals", ""));
        assert_eq!(goals["goals"][0]["ready"], true, "{goals}");
        ask("GET", &format!("/api/goals/{id}"), "");
        assert_eq!(body_of(&ask("GET", "/api/me", ""))["ready_goals"], 0, "it was opened");

        // Another goal is running: the model isn't taken away from it.
        let id = new(&asha);
        later(&id, r#"{"model":"second"}"#);
        app.goals.lock().unwrap().insert("other".into(), goals::GoalRun::running_for("someone"));
        app.run_waiting_goals(&engine);
        assert_eq!(model(), "first");
        // Another app can't take it either. In an office it never can.
        app.accounts.lock().unwrap().accounts.retain(|a| a.kind == AccountKind::Personal);
        let r = switch_for_api(&app, &mut engine.lock().unwrap(), "second").unwrap_err();
        assert!(r.0.starts_with("409") && r.1.to_string().contains("A goal is working"), "{r:?}");
        app.goals.lock().unwrap().remove("other");
        // A model that can't be loaded leaves the earlier one, and says why.
        for f in std::fs::read_dir(packs.join("second")).unwrap().flatten().filter(|f| f.path().extension().is_none_or(|e| e != "json")) {
            std::fs::write(f.path(), b"broken").unwrap();
        }
        app.run_waiting_goals(&engine);
        assert_eq!(model(), "first");
        let g = body_of(&ask("GET", &format!("/api/goals/{id}"), ""));
        assert!(g["later"]["problem"].as_str().is_some_and(|p| p.contains("earlier one is still in place")), "{g}");
        assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_the_graph_shows_order_share_and_cost_and_cancel_removes_only_unfinished_goals() {
        let mut app = online_office("graph", Helper::new(&[]));
        app.transport = Arc::new(Agreeable);
        keys::set_price(&app.org_dir(), &keys::list(&app.org_dir())[0].id, Some(1.0)).unwrap();
        let ravi = sign_in(&app, "ravi", "battery staple");
        let mina = sign_in(&app, "mina", "battery staple");
        let post = |tok: &str, id: &str, what: &str| call(&app, "POST", &format!("/api/goals/{id}/{what}"), Some(tok), "");
        let goal = json!({ "text": "When is the launch?", "material": "The launch is on 3 May." });
        let id = new_goal(&app, &ravi, &goal);
        post(&ravi, &id, "start");
        let done = finished_goal(&app, &ravi, &id);
        let steps = done["steps"].as_array().unwrap();
        assert_eq!((steps[0]["after"].clone(), steps[1]["after"].clone()), (json!([]), json!([steps[0]["id"]])), "{done}");
        let (read, all) = (steps[0]["read_tokens"].as_u64().unwrap(), done["all_tokens"].as_u64().unwrap());
        assert!(read > 0 && read < all, "the first step saw {read} of {all}");
        assert!(done["spent_cents"].as_f64().unwrap() > 0.0);
        assert_eq!(body_of(&call(&app, "GET", "/api/goals/running", Some(&ravi), "")), json!({ "goals": [] }));
        let r = post(&ravi, &id, "discard");
        assert!(r.starts_with("HTTP/1.1 409"), "a finished goal stays: {r} {done}");
        let second = new_goal(&app, &ravi, &goal);
        assert!(post(&mina, &second, "discard").starts_with("HTTP/1.1 404"));
        assert!(post(&ravi, &second, "discard").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", &format!("/api/goals/{second}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_nothing_is_sent_while_the_private_terms_cannot_be_read() {
        let stub = Helper::new(&[("", &[OK])]);
        let app = online_office("badterms", stub.clone());
        let ravi = sign_in(&app, "ravi", "battery staple");
        std::fs::write(app.org_dir().join("terms.json"), r#"["ProjectX""#).unwrap();
        let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"Is ProjectX late?"}"#);
        assert!(!r.starts_with("HTTP/1.1 200"), "{r}");
        let id = new_goal(&app, &ravi, &json!({ "text": "Is ProjectX late?" }));
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let done = finished_goal(&app, &ravi, &id);
        assert!(stub.sent().is_empty(), "{:?}", stub.sent());
        assert!(done.to_string().contains("private terms"), "the goal says why: {done}");
        assert!(call(&app, "GET", "/api/org/terms", Some(&ravi), "").starts_with("HTTP/1.1 500"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_picture_shows_only_what_the_document_says() {
        let chart = "Sales grew to 95 in May.\n```json\n{\"kind\":\"chart\",\"title\":\"Sales\",\"rows_used\":[2,3],\"data\":[{\"value\":999}]}\n```";
        let table = r#"Two months. {"kind":"table","headers":["Month","Sales"],"rows":[{"cells":["April","4"],"row":2}]}"#;
        let stub = Helper::new(&[
            ("Check that the result", &[OK]),
            ("rows_used", &["Sales grew to 77.\n{\"kind\":\"chart\",\"rows_used\":[2,3]}", chart]),
            ("headers", &[table]),
        ]);
        let app = online_office("picture", stub.clone());
        let ravi = sign_in(&app, "ravi", "battery staple");
        let doc = "month,sales\nApril,40\nMay,95";
        let id = new_goal(&app, &ravi, &json!({ "kind": "picture", "mode": "chart", "text": "show sales", "material": doc }));
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let done = finished_goal(&app, &ravi, &id);
        assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("Sales grew to 95 in May.")), "{done}");
        assert_eq!(done["picture"]["data"], json!([{ "label": "April", "value": 40.0, "row": 2 }, { "label": "May", "value": 95.0, "row": 3 }]), "numbers come from the document");
        assert_eq!(stub.sent().iter().filter(|s| s.contains("Check that the result")).count(), 1, "77 was refused before any model was asked");

        let id = new_goal(&app, &ravi, &json!({ "kind": "picture", "mode": "table", "text": "show sales", "material": doc }));
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let bad = finished_goal(&app, &ravi, &id);
        assert!(bad["state"] == "needs you" && bad["picture"].is_null() && bad["draft"].is_null() && bad["note"].as_str().unwrap().contains("not in the document"), "4 is not 40: {bad}");

        for (body, status) in [
            (json!({ "kind": "picture", "mode": "chart", "text": "x", "material": "word ".repeat(2_000) }), "400"),
            (json!({ "kind": "picture", "mode": "song", "text": "x", "material": doc }), "400"),
            (json!({ "kind": "learn", "text": "teach me rust" }), "403"),
            (json!({ "kind": "nope", "text": "x" }), "400"),
        ] {
            assert!(call(&app, "POST", "/api/goals", Some(&ravi), &body.to_string()).starts_with(&format!("HTTP/1.1 {status}")), "{body}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    /// Answers only once it is opened.
    struct Gate(Arc<Helper>, AtomicBool);

    impl online::Transport for Gate {
        fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String> {
            while !self.1.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.0.post(url, key, body)
        }
        fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
            self.0.lookup(url, key)
        }
    }

    #[test]
    fn test_the_user_pauses_changes_and_stops_running_work() {
        let gate = Arc::new(Gate(Helper::new(&[("Check the result", &[OK]), ("launch", &["In May."])]), AtomicBool::new(false)));
        let mut app = online_office("steer", Helper::new(&[]));
        app.transport = gate.clone();
        let (ravi, mina) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"));
        let post = |tok: &str, url: &str, body: &str| call(&app, "POST", url, Some(tok), body);
        let see = |id: &str| body_of(&call(&app, "GET", &format!("/api/goals/{id}"), Some(&ravi), ""));
        let busy = |id: &str| (0..300).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            see(id)["steps"][0]["status"] == "running"
        });
        let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch" }));
        let step = |s: &str, what: &str| format!("/api/goals/{id}/steps/{s}/{what}");
        assert!(post(&ravi, &step("check", "pause"), "").starts_with("HTTP/1.1 409"), "nothing runs yet");
        post(&ravi, &format!("/api/goals/{id}/start"), "");
        assert!(busy(&id));
        assert!(see(&id)["steps"][0]["live"]["seconds"].is_u64());
        assert!(post(&mina, &step("check", "pause"), "").starts_with("HTTP/1.1 404"), "not hers");
        assert!(post(&ravi, &step("check", "explode"), "").starts_with("HTTP/1.1 404"));
        assert_eq!(body_of(&post(&ravi, &step("check", "pause"), ""))["steps"][1]["paused"], true);
        gate.1.store(true, Ordering::SeqCst);
        let v = finished_goal(&app, &ravi, &id);
        assert!(v["state"] == "paused" && v["steps"][0]["status"] == "verified", "{v}");

        let made = body_of(&call(&app, "GET", &step("write", "result"), Some(&ravi), ""));
        assert_eq!(made, json!({ "text": "In May.", "version": 1, "can_edit": true }));
        let edit = |version: u32| post(&ravi, &step("write", "edit"), &json!({ "text": "On 3 May.", "version": version }).to_string());
        assert_eq!(body_of(&edit(1))["steps"][0]["version"], 2);
        assert!(edit(1).starts_with("HTTP/1.1 409"), "someone who saw the old text can't overwrite the new one");
        post(&ravi, &step("check", "resume"), "");
        let v = finished_goal(&app, &ravi, &id);
        assert_eq!((v["state"].as_str(), v["answer"].as_str()), (Some("done"), Some("On 3 May.")), "{v}");
        assert!(v["log"][0]["tool"] == "Edit" && v["log"][0]["who"].is_null(), "{v}");
        let live = call(&app, "GET", &format!("/api/goals/{id}/live"), Some(&ravi), "");
        assert!(live.contains("text/event-stream") && live.matches("data: ").count() == 1, "a finished goal is sent once: {live}");
        assert!(call(&app, "GET", &format!("/api/goals/{id}/live"), Some(&mina), "").starts_with("HTTP/1.1 404"));

        // A model that is still planning is stopped too, and the standard plan is used.
        gate.1.store(false, Ordering::SeqCst);
        std::thread::scope(|s| {
            let made = s.spawn(|| post(&ravi, "/api/goals", &json!({ "text": "when is the launch", "plan": "model" }).to_string()));
            while app.asking.lock().unwrap().iter().all(|(_, c)| c.upgrade().is_none()) {
                std::thread::sleep(Duration::from_millis(5));
            }
            post(&mina, "/api/stop-all", "");
            std::thread::sleep(Duration::from_millis(250));
            assert!(!made.is_finished(), "mina stops only her own");
            post(&ravi, "/api/stop-all", "");
            let v = body_of(&made.join().unwrap());
            assert!(v["planned"]["by"] == "standard" && v["planned"]["why"] == "you stopped the model", "{v}");
        });
        gate.1.store(true, Ordering::SeqCst);

        keys::set_price(&app.org_dir(), &keys::list(&app.org_dir())[0].id, Some(1.0)).unwrap();
        // Stop all reaches the person's own work, and Ctrl+Alt+Esc everyone's.
        for everyone in [false, true] {
            gate.1.store(false, Ordering::SeqCst);
            let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch" }));
            post(&ravi, &format!("/api/goals/{id}/start"), "");
            assert!(busy(&id));
            post(&mina, "/api/stop-all", "");
            assert!(!app.goals.lock().unwrap()[&id].ctl.stopped(), "mina stops only her own");
            if everyone {
                app.stop_all(None);
            } else {
                post(&ravi, "/api/stop-all", "");
            }
            // The provider still hasn't answered: stopping doesn't wait for it.
            let v = finished_goal(&app, &ravi, &id);
            assert!(v["state"] == "planned" && v["note"].as_str().unwrap().starts_with("Stopped."), "no step was finished: {v}");
            assert!(v["spent_cents"].as_f64().unwrap() > 0.0, "it may still be billed, so it counts: {v}");
            gate.1.store(true, Ordering::SeqCst);
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_answers_from_files_are_posted_or_saved_only_after_an_ok() {
        let picks = r#"{"read":["plan.md"]}"#;
        let stub = Helper::new(&[("Check the result", &[OK]), ("Choose the files", &[picks]), ("from the files", &["The launch is on 14 May (plan.md)."])]);
        let app = online_office("files", stub.clone());
        let (ravi, mina) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"));
        let folder = app.org_dir().join("drive");
        std::fs::create_dir_all(&folder).unwrap();
        for (name, text, secret) in [("plan.md", "The launch is on 14 May.", false), ("launch-costs.md", "The launch costs SECRET-900.", true)] {
            std::fs::write(folder.join(name), text).unwrap();
            drive::set_confidential(&folder, name, secret).unwrap();
        }
        let post = |tok: &str, url: &str, body: &Value| call(&app, "POST", url, Some(tok), &body.to_string());
        let ask = |extra: Value| {
            let mut body = json!({ "kind": "files", "text": "When is the launch?", "root": "drive:team" });
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            body
        };
        for bad in [json!({ "post_to": "nowhere" }), json!({ "save_as": "../x.md" }), json!({ "save_as": "run.exe" }), json!({ "post_to": "general", "save_as": "a.md" }), json!({ "root": r"C:\Windows" })] {
            let r = post(&ravi, "/api/goals", &ask(bad.clone()));
            assert!(r.starts_with("HTTP/1.1 4"), "{bad}: {r}");
        }
        for (extra, allow) in [(json!({ "post_to": "general" }), true), (json!({ "save_as": "launch" }), true), (json!({ "post_to": "general" }), false)] {
            let id = new_goal(&app, &ravi, &ask(extra));
            call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
            let v = finished_goal(&app, &ravi, &id);
            assert_eq!(v["state"], "waiting for your OK", "{v}");
            assert_eq!(v["steps"][3]["place"], "fixed rules, on this computer", "no model sends anything");
            assert_eq!(v["ask"]["confidential"], false);
            let decide = |tok: &str, key: &Value| post(tok, &format!("/api/goals/{id}/steps/send/decide"), &json!({ "key": key, "allow": allow }));
            assert!(decide(&mina, &v["ask"]["key"]).starts_with("HTTP/1.1 404"), "only the person whose goal it is");
            assert!(decide(&ravi, &json!("made up")).starts_with("HTTP/1.1 409"));
            assert!(decide(&ravi, &v["ask"]["key"]).starts_with("HTTP/1.1 200"));
            let v = finished_goal(&app, &ravi, &id);
            assert!(v["state"] == "done" && v["ask"].is_null(), "{v}");
            assert!(decide(&ravi, &v["ask"]["key"]).starts_with("HTTP/1.1 4"), "once");
        }
        let posted = hub::messages(&app.org_dir(), "general", 0).unwrap();
        assert!(posted.len() == 1 && posted[0].text.contains("14 May"), "{posted:?}");
        let ravi_id = app.accounts.lock().unwrap().find("ravi").unwrap().id.clone();
        let saved = space_dir(&app.root, AccountKind::Office, &ravi_id).join("drive").join("launch.md");
        assert!(std::fs::read_to_string(saved).unwrap().contains("14 May"));
        assert!(!stub.sent().iter().any(|s| s.contains("SECRET-900") || s.contains("launch-costs")), "a confidential file isn't even named");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_models_plan_is_checked_and_kept_only_when_it_worked_and_the_user_says_so() {
        let good = r#"{"steps":[{"id":"a","agent":"researcher","do":"find the date"},{"id":"b","agent":"researcher","do":"find the place"}]}"#;
        let bad = r#"{"steps":[{"id":"a","agent":"terminal","do":"rm"}]}"#;
        let stub = Helper::new(&[("Plan how a team", &[good, bad]), ("Check the result", &[OK]), ("find the", &["May."]), ("when is the launch", &["In May, in Pune."])]);
        let app = online_office("planner", stub);
        let ravi = sign_in(&app, "ravi", "battery staple");
        let run = |plan: &str| {
            let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch", "plan": plan }));
            call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
            finished_goal(&app, &ravi, &id)
        };
        let keep = |id: &Value, name: &str| call(&app, "POST", &format!("/api/goals/{}/keep", id.as_str().unwrap()), Some(&ravi), &json!({ "name": name }).to_string());
        let steps = |v: &Value| v["steps"].as_array().unwrap().iter().map(|s| s["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();

        let v = run("model");
        assert_eq!((v["state"].as_str(), steps(&v)), (Some("done"), ["part1", "part2", "write", "check"].map(String::from).to_vec()), "{v}");
        assert_eq!((v["planned"]["by"].as_str(), v["planned"]["can_keep"].as_bool()), (Some("model"), Some(true)));
        assert!(keep(&v["id"], " ").starts_with("HTTP/1.1 409"));
        assert_eq!(body_of(&keep(&v["id"], "Date and place"))["planned"]["can_keep"], false, "it is kept now");

        // A plan that can't be used: the standard one runs instead, and the page says why.
        let v = run("model");
        assert_eq!((v["state"].as_str(), steps(&v)), (Some("done"), ["write", "check"].map(String::from).to_vec()), "{v}");
        assert!(v["planned"]["by"] == "standard" && v["planned"]["why"].as_str().unwrap().contains("terminal"), "{v}");
        assert!(keep(&v["id"], "Bad").starts_with("HTTP/1.1 409"));

        let plans = || body_of(&call(&app, "GET", "/api/goals", Some(&ravi), ""))["plans"].clone();
        let id = plans()[0]["id"].as_str().unwrap().to_string();
        let v = run(&id);
        assert!(v["state"] == "done" && v["planned"]["name"] == "Date and place" && steps(&v).len() == 4, "{v}");
        assert_eq!((plans()[0]["used"].as_u64(), plans()[0]["passed"].as_u64()), (Some(1), Some(1)));
        assert!(call(&app, "DELETE", &format!("/api/plans/{id}"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
        assert!(plans().as_array().unwrap().is_empty());
        assert!(call(&app, "POST", "/api/goals", Some(&ravi), &json!({ "text": "x", "plan": id }).to_string()).starts_with("HTTP/1.1 404"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_meeting_notes_are_posted_once_and_only_by_the_user() {
        // The checking model refuses twice: the user may read the notes with the reason, not post them.
        let good = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- Mina: write the notes (not stated)";
        let strict = online_office("strict", Helper::new(&[("Check the result", &[r#"{"pass":false,"why":"too short"}"#]), ("Write exactly these sections", &[good])]));
        let ravi = sign_in(&strict, "ravi", "battery staple");
        let id = new_goal(&strict, &ravi, &json!({ "kind": "meeting", "text": "Standup", "material": "Ravi: we ship. Mina will write the notes." }));
        call(&strict, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let v = finished_goal(&strict, &ravi, &id);
        assert!(v["state"] == "needs you" && v["answer"].is_null() && v["draft"] == good && v["note"].as_str().unwrap().contains("too short"), "{v}");
        assert!(call(&strict, "POST", &format!("/api/goals/{id}/post"), Some(&ravi), r#"{"channel":"general"}"#).starts_with("HTTP/1.1 409"));
        let _ = std::fs::remove_dir_all(&strict.root);

        let wrong = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- John: write the notes (not stated)";
        let right = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- Mina: write the notes (not stated)";
        let app = online_office("meeting", Helper::new(&[("Check the result", &[OK]), ("Write exactly these sections", &[wrong, right])]));
        let ravi = sign_in(&app, "ravi", "battery staple");
        let id = new_goal(&app, &ravi, &json!({ "kind": "meeting", "text": "Standup", "material": "Ravi: we ship. Mina will write the notes." }));
        let post = |channel: &str| call(&app, "POST", &format!("/api/goals/{id}/post"), Some(&ravi), &json!({ "channel": channel }).to_string());
        assert!(post("general").starts_with("HTTP/1.1 409"), "nothing to post yet");
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let done = finished_goal(&app, &ravi, &id);
        assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some(right)), "{done}");
        let messages = || hub::messages(&app.org_dir(), "general", 0).unwrap();
        assert!(messages().is_empty(), "nothing is posted by itself");
        assert!(post("nowhere").starts_with("HTTP/1.1 400"));
        assert_eq!(body_of(&post("general"))["posted_to"], "general");
        assert!(post("general").starts_with("HTTP/1.1 409"));
        assert!(messages().len() == 1 && messages()[0].text.contains("Mina: write the notes"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_shared_goal_keeps_each_persons_notes_to_their_own_agents() {
        let stub = Helper::new(&[
            ("Check the result", &[r#"{"pass":false,"why":"misses the date"}"#, OK]),
            ("Put the parts", &["Sales up, hiring open.", "Sales up, hiring open, by June."]),
            ("the sales part", &["Sales are up."]),
            ("the hiring part", &["Two roles are open."]),
        ]);
        let app = online_office("team", stub.clone());
        let (ravi, mina, omar) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"), sign_in(&app, "omar", "battery staple"));
        let id = new_goal(&app, &ravi, &json!({ "kind": "team", "text": "Quarter report", "people": "ravi: the sales part\nmina: the hiring part" }));
        let url = |what: &str| format!("/api/goals/{id}{what}");
        assert!(call(&app, "GET", &url(""), Some(&omar), "").starts_with("HTTP/1.1 404"), "not their goal");
        assert!(call(&app, "POST", &url("/ready"), Some(&omar), r#"{"notes":"x"}"#).starts_with("HTTP/1.1 404"));
        assert!(body_of(&call(&app, "GET", "/api/goals", Some(&mina), ""))["goals"][0]["state"] == "waiting");
        assert!(body_of(&call(&app, "GET", "/api/goals", Some(&omar), ""))["goals"].as_array().unwrap().is_empty());
        assert!(call(&app, "POST", &url("/ready"), Some(&ravi), r#"{"notes":"SALES-SECRET the sales part is up"}"#).starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", &url("/start"), Some(&ravi), "").contains("Still waiting for mina"));
        let r = call(&app, "POST", &url("/ready"), Some(&mina), r#"{"notes":"HIRING-SECRET sales hiring report result"}"#);
        assert!(r.starts_with("HTTP/1.1 200") && !r.contains("SALES-SECRET"), "{r}");
        assert!(call(&app, "POST", &url("/ready"), Some(&mina), r#"{"notes":"again"}"#).starts_with("HTTP/1.1 409"));
        assert!(call(&app, "POST", &url("/start"), Some(&mina), "").starts_with("HTTP/1.1 403"), "the maker starts it");
        assert!(call(&app, "POST", &url("/start"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
        let done = finished_goal(&app, &ravi, &id);
        assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("Sales up, hiring open, by June.")), "{done}");

        let sent = stub.sent();
        for (secret, part) in [("SALES-SECRET", "the sales part"), ("HIRING-SECRET", "the hiring part")] {
            assert_eq!(sent.iter().filter(|s| s.contains(secret)).count(), 1, "{secret}");
            assert!(sent.iter().any(|s| s.contains(secret) && s.contains(part)));
        }
        let rewrite = sent.iter().rfind(|s| s.contains("Put the parts")).unwrap();
        assert!(rewrite.contains("misses the date") && rewrite.contains("Two roles"), "{rewrite}");
        assert!(!sent.iter().any(|s| s.contains("watchful")), "a mood never leaves this computer");
        assert!(!done.to_string().contains("SECRET") && !done.to_string().contains("watchful"), "{done}");
        assert!(call(&app, "GET", &url("/steps/team1/sent"), Some(&ravi), "").contains("SALES-SECRET"), "your own part");
        assert!(call(&app, "GET", &url("/steps/team2/sent"), Some(&ravi), "").starts_with("HTTP/1.1 403"));
        assert!(call(&app, "GET", &url(""), Some(&mina), "").contains("by June"), "everyone in it sees the result");

        for people in ["ravi: a", "ravi: a\nravi: b", "ravi: a\nasha: b", "ravi a\nmina b", "ravi: a\nmina: "] {
            let body = json!({ "kind": "team", "text": "x", "people": people }).to_string();
            assert!(call(&app, "POST", "/api/goals", Some(&ravi), &body).starts_with("HTTP/1.1 400"), "{people}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_agents_made_by_voice_run_only_when_asked() {
        let app = app("agents");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let say = |tok: &str, t: &str| body_of(&call(&app, "POST", "/api/dispatch", Some(tok), &json!({ "text": t }).to_string()));
        let made = say(&asha, "Make an agent called News that reads me the news every morning at 7");
        assert_eq!((made["agent"]["made"]["name"].as_str(), made["agent"]["made"]["at"].as_u64()), (Some("News"), Some(420)), "{made}");
        assert_eq!(say(&asha, "run my news agent")["agent"]["run"]["text"], "read me the news", "the page says these words; nothing ran by itself");
        let list = body_of(&call(&app, "GET", "/api/agents", Some(&asha), ""));
        assert!(list["agents"][0]["due"] == false, "it ran today: {list}");
        let id = list["agents"][0]["id"].as_str().unwrap();
        assert!(call(&app, "POST", &format!("/api/agents/{id}/run"), Some(&asha), "").contains("read me the news"));
        assert!(body_of(&call(&app, "POST", "/api/agents", Some(&asha), r#"{"text":"tell me a joke"}"#))["agents"].as_array().unwrap().len() == 2);
        assert!(body_of(&call(&app, "DELETE", &format!("/api/agents/{id}"), Some(&asha), ""))["agents"].as_array().unwrap().len() == 1);
        assert!(call(&app, "GET", "/api/agents", Some(&ravi), "").starts_with("HTTP/1.1 403"));
        assert!(say(&ravi, "make an agent that tells me jokes")["agent"].is_null(), "office accounts have shared goals instead");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_project_bug_is_fixed_in_each_mode_and_only_the_user_applies_it() {
        let site = std::env::temp_dir().join(format!("maya_site_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&site);
        std::fs::create_dir_all(&site).unwrap();
        let file = site.join("cart.js");
        let before = "const shop = 'x';\r\n\r\nfunction total(price) {\r\n  return price;\r\n}\r\n\r\nfunction secretPlan() {\r\n  return 1;\r\n}\r\n";
        std::fs::write(&file, before).unwrap();
        let root = site.to_string_lossy().to_string();
        for (mode, tag, key) in [
            ("online", "fixonline", json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" })),
            ("offline", "fixoffline", json!({ "kind": "local_server", "label": "Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "llama3" })),
        ] {
            let mut app = app(tag);
            app.local_files = true;
            let stub = Arc::new(Fixer::default());
            app.transport = stub.clone();
            let asha = sign_in(&app, "asha", "correct horse");
            assert!(call(&app, "POST", "/api/keys", Some(&asha), &key.to_string()).starts_with("HTTP/1.1 200"));
            call(&app, "POST", "/api/run-mode", Some(&asha), &json!({ "mode": mode }).to_string());
            let new = json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 12" }).to_string();
            let r = call(&app, "POST", "/api/goals", Some(&asha), &new);
            if app.node.is_none() {
                assert!(r.starts_with("HTTP/1.1 503"), "tests can't run here");
                continue;
            }
            let id = body_of(&r)["id"].as_str().unwrap_or_else(|| panic!("{r}")).to_string();
            let go = |what: &str| call(&app, "POST", &format!("/api/goals/{id}/{what}"), Some(&asha), "");
            assert!(go("apply").starts_with("HTTP/1.1 409"), "nothing to apply yet");
            assert!(go("start").starts_with("HTTP/1.1 200"));
            let done = finished_goal(&app, &asha, &id);
            assert_eq!((done["state"].as_str(), done["tests_passed"].as_u64(), done["change"]["path"].as_str()), (Some("done"), Some(1), Some("cart.js")), "{done}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), before, "a goal never writes to the project");
            let sent = stub.0.lock().unwrap().join("\n");
            assert!(!sent.contains("maya_site_"), "the folder's place never leaves");

            assert!(go("apply").starts_with("HTTP/1.1 200"));
            assert_eq!(std::fs::read_to_string(&file).unwrap(), before.replace("return price;", "return price * 1.2;"));
            assert!(go("apply").starts_with("HTTP/1.1 409"), "once");
            assert!(go("undo").starts_with("HTTP/1.1 200"));
            assert_eq!(std::fs::read_to_string(&file).unwrap(), before);

            // An edit made since is never overwritten.
            std::fs::write(&file, before.replace("return price;", "return price + 0;")).unwrap();
            assert!(go("apply").contains("The file changed"));
            std::fs::write(&file, before).unwrap();
            let ravi = sign_in(&app, "ravi", "battery staple");
            assert!(call(&app, "POST", &format!("/api/goals/{id}/apply"), Some(&ravi), "").starts_with("HTTP/1.1 404"));

            let r = call(&app, "POST", "/api/goals/suggest-tests", Some(&asha), &new);
            match mode {
                "offline" => assert_eq!(body_of(&r)["tests"], "total(10) == 12"),
                _ => assert!(r.starts_with("HTTP/1.1 503"), "suggesting never goes online"),
            }
            let none = json!({ "text": "zebra crossing", "root": root }).to_string();
            assert!(call(&app, "POST", "/api/goals", Some(&asha), &none).starts_with("HTTP/1.1 404"));
            let _ = std::fs::remove_dir_all(&app.root);
        }
        let _ = std::fs::remove_dir_all(site);
    }

    /// An office with a small project, a model server on this computer and an online key.
    fn office_project(tag: &str) -> (AppState, String, String, PathBuf) {
        let (mut app, _boss, ravi) = office_with_prod_rule(tag);
        app.local_files = true;
        app.transport = Arc::new(Fixer::default());
        let org = app.org_dir();
        keys::add(&org, ProviderKind::LocalServer, "Ollama", "http://127.0.0.1:11434/v1", "llama3", "").unwrap();
        keys::add(&org, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
        let site = std::env::temp_dir().join(format!("maya_shop_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&site);
        std::fs::create_dir_all(&site).unwrap();
        std::fs::write(site.join("cart.js"), SHOP).unwrap();
        let asha = sign_in(&app, "asha", "correct horse");
        (app, ravi, asha, site)
    }

    const SHOP: &str = "const shop = 'x';\n\nfunction total(price) {\n  return price;\n}\n";
    const FIXED: &str = "const shop = 'x';\n\nfunction total(price) {\n  return price * 1.2;\n}\n";

    fn fix(root: &str) -> Value {
        json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 12" })
    }

    fn settled(app: &AppState, token: &str, id: &str) -> Value {
        finished_goal(app, token, id)
    }

    #[test]
    fn test_an_office_fix_runs_by_itself_on_this_computer_only_and_waits_for_apply() {
        let (app, ravi, asha, site) = office_project("alone");
        let root = site.to_string_lossy().to_string();
        if app.node.is_none() {
            return; // its tests can't run here
        }
        let later = |tok: &str, id: &str, body: &str| call(&app, "POST", &format!("/api/goals/{id}/later"), Some(tok), body);
        let list = |tok: &str| body_of(&call(&app, "GET", "/api/goals", Some(tok), ""))["goals"].clone();

        call(&app, "POST", "/api/keys", Some(&asha), r#"{"kind":"local_server","label":"Ollama","base_url":"http://127.0.0.1:11434/v1","model":"llama3"}"#);
        let own = new_goal(&app, &asha, &fix(&root));
        assert!(later(&asha, &own, "{}").starts_with("HTTP/1.1 409"), "part of the office space");
        let untested = new_goal(&app, &ravi, &json!({ "text": "the cart total must add 20% tax", "root": root }));
        assert!(later(&ravi, &untested, "{}").starts_with("HTTP/1.1 409"), "nobody is there to judge it");

        // Online for goals started by hand; alone it still stays here.
        run_mode::save(&app.root, AccountKind::Office, &app.org_dir(), &RunSettings { mode: RunMode::Online, no_internet: false }).unwrap();
        let (a, b) = (new_goal(&app, &ravi, &fix(&root)), new_goal(&app, &ravi, &fix(&root)));
        assert!(later(&asha, &a, "{}").starts_with("HTTP/1.1 404"));
        assert!(later(&ravi, &a, r#"{"at":1440}"#).starts_with("HTTP/1.1 400"));
        let v = body_of(&later(&ravi, &a, r#"{"at":1325}"#));
        assert_eq!((v["later"]["at"].as_str(), v["state"].as_str()), (Some("22:05"), Some("planned")), "{v}");
        goals::run_due(&app, None);
        assert_eq!(body_of(&call(&app, "GET", &format!("/api/goals/{a}"), Some(&ravi), ""))["state"], "planned", "not its time yet");
        assert!(later(&ravi, &a, "{}").starts_with("HTTP/1.1 200") && later(&ravi, &b, "{}").starts_with("HTTP/1.1 200"));

        call(&app, "POST", "/api/logout", Some(&ravi), "");
        goals::run_due(&app, None);
        goals::run_due(&app, None); // the second waits for the first, or runs after it
        let ravi = sign_in(&app, "ravi", "battery staple");
        for _ in 0..200 {
            goals::run_due(&app, None);
            if [&a, &b].iter().all(|id| settled(&app, &ravi, id)["state"] == "done") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        for id in [&a, &b] {
            let g = settled(&app, &ravi, id);
            assert_eq!((g["state"].as_str(), g["steps"][0]["place"].as_str(), g["later"].is_null()), (Some("done"), Some("local server: Ollama"), true), "{g}");
        }
        assert!(gateway::read_egress(&space_dir(&app.root, AccountKind::Office, &authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap().user_id), 10).is_empty(), "nothing left this computer");
        assert_eq!(std::fs::read_to_string(site.join("cart.js")).unwrap(), SHOP, "it waits for Apply");
        assert_eq!(list(&ravi).as_array().unwrap().iter().filter(|g| g["to_apply"] == true).count(), 2);

        // The company's rules are asked again when it starts, not only when it was planned.
        let c = new_goal(&app, &ravi, &fix(&root));
        later(&ravi, &c, "{}");
        let boss = sign_in(&app, "boss", "correct horse");
        assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[{"id":"R","title":"No tax changes","when":{"field":"text","op":"contains","value":"tax"},"then":"deny","severity":"high"}]}"#).starts_with("HTTP/1.1 200"));
        goals::run_due(&app, None);
        let g = settled(&app, &ravi, &c);
        assert!(g["state"] == "planned" && g["later"]["problem"].as_str().unwrap().contains("No tax changes"), "{g}");
        assert!(body_of(&later(&ravi, &c, r#"{"off":true}"#))["later"].is_null());
        let _ = std::fs::remove_dir_all(site);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_trusted_agent_skips_only_apply_on_the_users_own_files() {
        use crate::maya::trust;
        let (app, ravi, _, site) = office_project("trust");
        let root = site.to_string_lossy().to_string();
        let file = site.join("cart.js");
        if app.node.is_none() {
            return;
        }
        let get = || body_of(&call(&app, "GET", "/api/trust", Some(&ravi), ""));
        let turn_on = || call(&app, "POST", "/api/trust", Some(&ravi), r#"{"apply":true}"#);
        let run = |body: &Value| {
            let id = new_goal(&app, &ravi, body);
            assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
            (settled(&app, &ravi, &id), id)
        };
        let (g, _) = run(&fix(&root));
        assert_eq!((g["state"].as_str(), get()["runs"].as_u64()), (Some("done"), Some(1)), "{g}");
        assert!(turn_on().starts_with("HTTP/1.1 409"), "one run is not enough");
        assert!(call(&app, "POST", "/api/trust/test", Some(&ravi), "").starts_with("HTTP/1.1 403"), "an administrator's job");
        let boss = sign_in(&app, "boss", "correct horse");
        assert!(call(&app, "POST", "/api/trust/test", Some(&boss), "").starts_with("HTTP/1.1 200"));
        while get()["testing"] == true {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(get()["test"]["passed"], false, "this stand-in can't tell right from wrong: {}", get());

        let ctx = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap();
        let model = trust::load(&ctx.space).runs.keys().next().unwrap().clone();
        for _ in 1..trust::RUNS {
            trust::record(&ctx.space, &model, true).unwrap();
        }
        assert!(turn_on().starts_with("HTTP/1.1 409"), "the check test counts too");
        trust::save_bench(&app.root, &model, trust::Bench { caught: 1.0, false_alarms: 0.0 }).unwrap();
        assert!(turn_on().starts_with("HTTP/1.1 200"));

        // Files that belong to the team always wait for a person.
        let team = drive_base(&app, &ctx, "?area=team").unwrap();
        std::fs::write(team.join("cart.js"), SHOP).unwrap();
        drive::set_confidential(&team, "cart.js", false).unwrap();
        let (g, _) = run(&fix("drive:team"));
        assert_eq!((g["state"].as_str(), g["change"]["applied"].as_bool()), (Some("done"), Some(false)), "{g}");
        assert_eq!(std::fs::read_to_string(team.join("cart.js")).unwrap(), SHOP);

        let (g, id) = run(&fix(&root));
        assert_eq!((g["change"]["applied"].as_bool(), g["change"]["by_itself"].as_bool()), (Some(true), Some(true)), "{g}");
        assert!(g["note"].as_str().unwrap().contains("already in your file"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), FIXED);
        // Trust changes nothing about what the mouse, or anything else that asks, needs.
        let offer = body_of(&call(&app, "POST", "/api/desktop", Some(&ravi), r#"{"text":"use my computer to open notepad"}"#));
        assert!(offer["proposal"].is_string(), "{offer}");

        // Undo says it was wrong: the count starts again.
        assert!(call(&app, "POST", &format!("/api/goals/{id}/undo"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), SHOP);
        assert_eq!((get()["runs"].as_u64(), get()["earned"].as_bool()), (Some(0), Some(false)));
        let (g, _) = run(&fix(&root));
        assert_eq!(g["change"]["applied"], false, "{g}");

        // So does one failed check.
        let wrong = json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 13" });
        assert_eq!(get()["runs"], 1);
        assert_eq!(run(&wrong).0["state"], "needs you");
        assert_eq!(get()["runs"], 0);
        let _ = std::fs::remove_dir_all(site);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[cfg(windows)]
    #[test]
    fn test_a_long_wait_shows_a_clock_and_then_the_reason() {
        assert!(waiting_text(9).contains("0:09") && !waiting_text(9).contains("slow"));
        assert!(waiting_text(80).contains("1:20") && waiting_text(80).contains("slow"));
    }

    #[test]
    fn test_continue_offers_the_stopped_task_again_to_its_own_session_only() {
        let (mut app, _boss, ravi) = office_with_prod_rule("goon");
        app.local_files = true;
        let asha = sign_in(&app, "asha", "correct horse");
        let say = |tok: &str| body_of(&call(&app, "POST", "/api/dispatch", Some(tok), r#"{"text":"continue"}"#));
        let pause = |tok: &str, task: &str, at: Instant| {
            app.paused.lock().unwrap().insert(tok.into(), Paused { task: task.into(), history: vec!["Clicked Save".into()], question: None, at });
        };
        assert!(say(&asha)["desktop"].is_null(), "nothing was stopped: an ordinary message");
        pause(&asha, "tidy the desktop", Instant::now());
        let offer = say(&asha);
        let id = offer["desktop"]["proposal"].as_str().unwrap().to_string();
        assert!(offer["desktop"]["summary"].as_str().unwrap().contains("Carry on from your screen as it is now with: tidy the desktop"), "{offer}");
        {
            let map = app.proposals.lock().unwrap();
            assert!(map[&id].outcome.is_none(), "it waits for Allow once");
            assert_eq!(map[&id].history, ["Clicked Save"]);
        }
        assert!(call(&app, "POST", "/api/control", Some(&asha), &json!({ "proposal": id }).to_string()).starts_with("HTTP/1.1 409"));
        assert!(say(&ravi)["desktop"].is_null(), "another session's task");
        pause(&ravi, "push to prod", Instant::now());
        assert!(call(&app, "POST", "/api/dispatch", Some(&ravi), r#"{"text":"continue"}"#).starts_with("HTTP/1.1 403"), "the rule sees the task, not the word");
        if let Some(old) = Instant::now().checked_sub(Duration::from_secs(PAUSED_SECS + 1)) {
            pause(&asha, "tidy the desktop", old);
            assert!(say(&asha)["desktop"].is_null(), "too long ago");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_replying_with_full_whatsapp_name_resumes_the_paused_task() {
        let mut app = app("wa_followup");
        app.local_files = true;
        let asha = sign_in(&app, "asha", "correct horse");
        app.paused.lock().unwrap().insert(
            asha.clone(),
            Paused {
                task: "open whatsapp and send hi to anuj".into(),
                history: vec!["Opened WhatsApp".into()],
                question: Some("Several WhatsApp chats match \u{201c}anuj\u{201d} (anuj dau, anuj kumar). Say the full name.".into()),
                at: Instant::now(),
            },
        );
        let offer = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"anuj dau"}"#));
        let summary = offer["desktop"]["summary"].as_str().unwrap_or("");
        assert!(summary.contains("open whatsapp and send hi to anuj dau"), "{offer}");
        assert_eq!(reply_to_chat_question("open whatsapp and send hi to anuj", Some("Several WhatsApp chats match \u{201c}anuj\u{201d} (a, b). Say the full name."), "cancel"), None);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_goal_with_tests_needs_python_and_says_the_tests_will_check_it() {
        let app = app("goaltests");
        let asha = sign_in(&app, "asha", "correct horse");
        let new = |tests: &str| json!({ "text": "fix f", "material": "def f():\n    return 0", "tests": tests }).to_string();
        assert!(call(&app, "POST", "/api/goals", Some(&asha), &new("f() == 1")).starts_with("HTTP/1.1 503"));
        app.use_setup(Setup { python: Some("python".into()), ..Setup::default() });
        assert!(call(&app, "POST", "/api/goals", Some(&asha), &new("f()")).starts_with("HTTP/1.1 400"));
        let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), &new("f() == 1")));
        let check = plan["steps"].as_array().and_then(|s| s.last()).cloned().unwrap_or_default();
        assert_eq!(check["place"], "your tests, on this computer", "{plan}");
    }

    #[test]
    fn test_a_goal_is_planned_run_and_shows_exactly_what_left() {
        let mut app = app("goal");
        app.transport = Arc::new(Agreeable);
        let asha = sign_in(&app, "asha", "correct horse");
        let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
        call(&app, "POST", "/api/keys", Some(&asha), &key);
        call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);

        let new = json!({ "text": "when is the launch", "material": "The launch is 3 May. Mail asha@example.com." }).to_string();
        let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), &new));
        assert_eq!((plan["state"].as_str(), plan["steps"].as_array().map(Vec::len)), (Some("planned"), Some(2)), "{plan}");
        assert_eq!(plan["steps"][0]["place"], "online: Mine");
        let id = plan["id"].as_str().unwrap().to_string();
        assert!(call(&app, "GET", &format!("/api/goals/{id}/steps/write/sent"), Some(&asha), "").starts_with("HTTP/1.1 404"), "nothing left yet");

        assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "").starts_with("HTTP/1.1 200"));
        let done = finished_goal(&app, &asha, &id);
        assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("The launch is on 3 May.")), "{done}");
        assert_eq!(done["steps"][0]["left_computer"], true);

        let sent = body_of(&call(&app, "GET", &format!("/api/goals/{id}/steps/write/sent"), Some(&asha), ""));
        let text = sent["text"].as_str().unwrap();
        assert!(text.contains("launch is 3 May") && !text.contains("asha@example.com"), "{text}");

        // Another account can neither read it nor run it.
        let ravi = sign_in(&app, "ravi", "battery staple");
        for (method, uri) in [("GET", format!("/api/goals/{id}")), ("POST", format!("/api/goals/{id}/start"))] {
            assert!(call(&app, method, &uri, Some(&ravi), "").starts_with("HTTP/1.1 404"), "{uri}");
        }
        assert_eq!(body_of(&call(&app, "GET", "/api/goals", Some(&asha), ""))["goals"].as_array().map(Vec::len), Some(1));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_goal_with_a_secret_is_stopped_and_flags_the_session() {
        let mut app = app("goalflag");
        let stub = Arc::new(Echo::default());
        app.transport = stub.clone();
        let asha = sign_in(&app, "asha", "correct horse");
        let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
        call(&app, "POST", "/api/keys", Some(&asha), &key);
        call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
        let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"remember password=hunter2"}"#));
        let id = plan["id"].as_str().unwrap();
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
        let end = finished_goal(&app, &asha, id);
        assert_eq!(end["state"], "needs you", "{end}");
        assert_eq!(stub.0.load(Ordering::SeqCst), 0, "nothing was sent");
        assert!(!body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["flagged"].is_null());
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_local_server_runs_a_goal_offline_and_a_step_can_be_placed() {
        let mut app = app("goallocal");
        app.transport = Arc::new(Agreeable);
        let asha = sign_in(&app, "asha", "correct horse");
        let local = r#"{"kind":"local_server","label":"Ollama","base_url":"http://127.0.0.1:11434/v1","model":"llama3"}"#;
        app.local_files = false;
        assert!(call(&app, "POST", "/api/keys", Some(&asha), local).starts_with("HTTP/1.1 403"), "only on the computer Maya runs on");
        app.local_files = true;
        let added = body_of(&call(&app, "POST", "/api/keys", Some(&asha), local));
        let server = added["id"].as_str().unwrap().to_string();

        let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"when is the launch"}"#));
        assert_eq!(plan["steps"][0]["place"], "local server: Ollama", "{plan}");
        assert_eq!(plan["places"][0]["id"], server.as_str());
        let id = plan["id"].as_str().unwrap();
        let bad = r#"{"placements":{"write":"no-such-place"}}"#;
        assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), bad).starts_with("HTTP/1.1 400"));
        let pick = json!({ "placements": { "write": server } }).to_string();
        assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), &pick).starts_with("HTTP/1.1 200"));
        let done = finished_goal(&app, &asha, id);
        // This stand-in approves everything, so its word on the result doesn't count.
        assert_eq!((done["state"].as_str(), done["steps"][0]["left_computer"].as_bool()), (Some("not checked"), Some(false)), "{done}");
        assert!(body_of(&call(&app, "GET", "/api/egress", Some(&asha), ""))["entries"].as_array().unwrap().is_empty());

        let saved = json!({ "researcher": server }).to_string();
        assert!(call(&app, "POST", "/api/placement", Some(&asha), &saved).starts_with("HTTP/1.1 200"));
        assert_eq!(body_of(&call(&app, "GET", "/api/placement", Some(&asha), ""))["agents"]["researcher"], server.as_str());
        for bad in [r#"{"researcher":"gone"}"#, r#"{"boss":"here"}"#] {
            assert!(call(&app, "POST", "/api/placement", Some(&asha), bad).starts_with("HTTP/1.1 400"), "{bad}");
        }
        let advice = body_of(&call(&app, "GET", "/api/doctor", Some(&asha), ""));
        assert!(advice["mode"].is_string() && !advice["advice"].as_array().unwrap().is_empty(), "{advice}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a_spending_limit_stops_a_goal_before_anything_is_sent() {
        let mut app = app("goalspend");
        let asha = sign_in(&app, "asha", "correct horse");
        let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ", "price": 100.0 }).to_string();
        call(&app, "POST", "/api/keys", Some(&asha), &key);
        call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
        assert!(call(&app, "POST", "/api/spend", Some(&asha), r#"{"per_goal_cents":1,"per_month_cents":null}"#).starts_with("HTTP/1.1 200"));

        let stub = Arc::new(Echo::default());
        app.transport = stub.clone();
        let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"when is the launch"}"#));
        assert!(plan["estimate_cents"].as_f64().unwrap() > 1.0, "{plan}");
        let id = plan["id"].as_str().unwrap().to_string();
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
        let end = finished_goal(&app, &asha, &id);
        assert!(end["note"].as_str().unwrap().contains("spending limit"), "{end}");
        assert_eq!(stub.0.load(Ordering::SeqCst), 0);

        app.transport = Arc::new(Agreeable);
        call(&app, "POST", "/api/spend", Some(&asha), r#"{"per_goal_cents":1000,"per_month_cents":null}"#);
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
        let end = finished_goal(&app, &asha, &id);
        assert_eq!(end["state"], "done", "{end}");
        assert!(body_of(&call(&app, "GET", "/api/spend", Some(&asha), ""))["spent_cents"].as_f64().unwrap() > 0.0);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_what_maya_learned_is_private_and_can_be_forgotten() {
        let app = app("taste");
        let asha = sign_in(&app, "asha", "correct horse");
        let r = call(&app, "POST", "/api/taste", Some(&asha), r#"{"length":"short","avoid":"jargon"}"#);
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"explain kernels and schedulers"}"#);
        let seen = body_of(&call(&app, "GET", "/api/taste", Some(&asha), ""));
        assert_eq!((seen["length"].as_str(), seen["avoid"].as_str()), (Some("short"), Some("jargon")));
        let ravi = sign_in(&app, "ravi", "battery staple");
        assert_eq!(body_of(&call(&app, "GET", "/api/taste", Some(&ravi), ""))["topics"], json!([]));
        let left = body_of(&call(&app, "DELETE", "/api/taste", Some(&asha), ""));
        assert_eq!((left["topics"].clone(), left["length"].as_str()), (json!([]), Some("short")));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    /// An online provider that counts the calls it gets.
    #[derive(Default)]
    struct Echo(std::sync::atomic::AtomicUsize);

    impl online::Transport for Echo {
        fn post(&self, _url: &str, _key: &str, _body: &str) -> Result<(u16, String), String> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok((200, r#"{"choices":[{"message":{"content":"from online"}}]}"#.into()))
        }
    }

    /// A model host with one small model in two parts, counting how often a part is fetched.
    #[derive(Default)]
    struct Host(std::sync::atomic::AtomicUsize);

    impl download::Fetch for Host {
        fn get(&self, url: &str, _from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
            if url.contains("/tree/main") {
                let part = |n: u8| json!({ "type": "file", "path": format!("m-0000{n}-of-00002.gguf"), "size": 4 });
                return sink(json!([part(1), part(2)]).to_string().as_bytes());
            }
            self.0.fetch_add(1, Ordering::SeqCst);
            sink(b"data")
        }
    }

    #[test]
    fn test_nothing_downloads_without_the_users_yes() {
        let mut app = app("downloads");
        app.local_files = true;
        let host = Arc::new(Host::default());
        app.fetch = host.clone();
        let asha = sign_in(&app, "asha", "correct horse");
        let post = |uri: &str, body: &str| call(&app, "POST", uri, Some(&asha), body);
        let fetched = || host.0.load(Ordering::SeqCst);

        let r = post("/api/models/download/start", r#"{"token":"guess"}"#);
        assert!(r.starts_with("HTTP/1.1 409"), "{r}");
        let list = body_of(&post("/api/models/download/check", r#"{"repo":"org/m"}"#));
        assert_eq!((list["variants"][0]["name"].as_str(), list["variants"][0]["runs_from"].as_str().is_some()), (Some("m"), true), "{list}");
        assert!(post("/api/models/download/check", r#"{"repo":"org/m","variant":"x"}"#).starts_with("HTTP/1.1 404"));
        let shown = body_of(&post("/api/models/download/check", r#"{"repo":"org/m","variant":"m"}"#));
        assert_eq!((shown["bytes"].as_u64(), shown["checkable"].as_bool()), (Some(8), Some(false)));
        let token = shown["token"].as_str().unwrap().to_string();
        let r = post("/api/models/download/start", &json!({ "token": token }).to_string());
        assert!(r.starts_with("HTTP/1.1 409"), "no check value, so ask again: {r}");
        assert_eq!(fetched(), 0);

        let yes = json!({ "token": token, "unchecked_ok": true }).to_string();
        assert!(post("/api/models/download/start", &yes).starts_with("HTTP/1.1 200"));
        for _ in 0..200 {
            if body_of(&call(&app, "GET", "/api/models/download", Some(&asha), ""))["running"] == false {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(std::fs::read(app.root.join("models/m/m-00002-of-00002.gguf")).unwrap(), b"data");
        assert!(post("/api/models/download/start", &yes).starts_with("HTTP/1.1 409"), "a yes works once");
        assert_eq!(fetched(), 2);
        let row = body_of(&call(&app, "GET", "/api/models", Some(&asha), ""))["models"][0].clone();
        assert_eq!((row["id"].as_str(), row["downloaded"].as_bool()), (Some("m"), Some(true)), "{row}");
        assert!(post("/api/models/delete", r#"{"id":"m","name_again":"no"}"#).starts_with("HTTP/1.1 409"));
        assert!(post("/api/models/delete", r#"{"id":"m","name_again":"m"}"#).starts_with("HTTP/1.1 200"));
        assert!(!app.root.join("models/m").exists());

        assert!(post("/api/run-mode", r#"{"mode":"offline","no_internet":true}"#).starts_with("HTTP/1.1 200"));
        let r = post("/api/models/download/check", r#"{"repo":"org/m"}"#);
        assert!(r.starts_with("HTTP/1.1 409"), "no internet: {r}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_the_run_mode_decides_whether_anything_leaves() {
        let mut app = app("modes");
        let stub = Arc::new(Echo::default());
        app.transport = stub.clone();
        let sent = || stub.0.load(std::sync::atomic::Ordering::SeqCst);
        let asha = sign_in(&app, "asha", "correct horse");
        let key = "test-key-000000000000WXYZ";
        let new = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": key }).to_string();
        let r = call(&app, "POST", "/api/keys", Some(&asha), &new);
        assert!(r.starts_with("HTTP/1.1 200") && !r.contains(key), "{r}");
        let ask = r#"{"message":"hello","cloud":true}"#;

        // Offline is the default: even with a key and a ticked box, the answer stays here.
        assert!(!call(&app, "POST", "/api/chat", Some(&asha), ask).contains("from online"));
        assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["cloud"].is_null());
        assert_eq!(sent(), 0);

        assert!(call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#).starts_with("HTTP/1.1 200"));
        let view = call(&app, "GET", "/api/run-mode", Some(&asha), "");
        assert!(view.contains("WXYZ") && !view.contains(key), "{view}");
        assert!(call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"hello"}"#).contains("from online"));
        assert_eq!(sent(), 1);

        let ravi = sign_in(&app, "ravi", "battery staple");
        for (uri, body) in [("/api/run-mode", r#"{"mode":"online"}"#), ("/api/keys", new.as_str())] {
            let r = call(&app, "POST", uri, Some(&ravi), body);
            assert!(r.starts_with("HTTP/1.1 403"), "office staff can't: {r}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_cloud_violation_flags_session_and_blocks_later_calls() {
        let mut app = app("flag");
        let stub = Arc::new(Echo::default());
        app.transport = stub.clone();
        keys::add(&app.org_dir(), ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
        let ravi = sign_in(&app, "ravi", "battery staple");
        let space = app.org_dir();
        run_mode::save(&app.root, AccountKind::Office, &space, &RunSettings { mode: RunMode::Hybrid, no_internet: false }).unwrap();
        let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"my password=hunter2","cloud":true}"#);
        assert!(r.starts_with("HTTP/1.1 403") && r.contains("flagged"), "{r}");
        assert!(call(&app, "GET", "/api/me", Some(&ravi), "").contains("payload contains a secret"));
        let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"summarise our roadmap","cloud":true}"#);
        assert!(r.starts_with("HTTP/1.1 403"), "a flagged session sends nothing: {r}");
        let log = call(&app, "GET", "/api/egress", Some(&ravi), "");
        assert!(!log.contains("hunter2") && log.contains(r#""allowed":false"#), "{log}");
        assert_eq!(stub.0.load(std::sync::atomic::Ordering::SeqCst), 0, "nothing was sent");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_hub_dispatch_and_jobs() {
        let app = app("hub");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let asha = sign_in(&app, "asha", "correct horse");
        assert!(call(&app, "POST", "/api/hub/channels", Some(&ravi), r#"{"name":"billing"}"#).contains("billing"));
        assert!(call(&app, "POST", "/api/hub/messages", Some(&ravi), r#"{"channel":"billing","text":"Invoice fix shipped"}"#).starts_with("HTTP/1.1 200"));
        let m = body_of(&call(&app, "GET", "/api/hub/messages?channel=billing&after=0", Some(&ravi), ""));
        assert_eq!(m["messages"][0]["author"], "ravi");
        // Meeting notes need a transcript; without one they are refused before any model work.
        assert!(call(&app, "POST", "/api/goals", Some(&ravi), r#"{"kind":"meeting","text":"standup"}"#).starts_with("HTTP/1.1 400"));

        // Personal: one sentence, two intents. Without a model the job cannot start, the chat part still routes.
        let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open youtube and find ML videos for 3 hours and also how are you?"}"#));
        assert_eq!(d["chat"][0], "how are you?");
        assert_eq!(d["problems"][0]["status"], "503 Service Unavailable");
        assert!(body_of(&call(&app, "GET", "/api/jobs", Some(&asha), ""))["jobs"].as_array().unwrap().is_empty());
        assert!(call(&app, "GET", "/api/jobs/nope", Some(&asha), "").starts_with("HTTP/1.1 404"));
        assert!(call(&app, "POST", "/api/voice", Some(&asha), "not audio").starts_with("HTTP/1.1 400"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_static_pages_have_strict_csp() {
        let app = app("csp");
        let r = call(&app, "GET", "/", None, "");
        assert!(r.starts_with("HTTP/1.1 200") && r.contains("Content-Security-Policy: default-src 'self'"));
        assert!(!r.contains("Access-Control-Allow-Origin"));
        assert!(call(&app, "GET", "/app.js", None, "").contains("text/javascript"));
        assert!(call(&app, "GET", "/voice-worklet.js", None, "").contains("registerProcessor"));
        assert!(is_app_route("/api/me") && is_app_route("/") && !is_app_route("/v1/chat/completions"));
        // Company rules like "no deploys on Friday" mean the office's Friday, not London's.
        assert_eq!([weekday(0, 0), weekday(0, 19_800), weekday(0, -3_600), weekday(86_400 - 3_600, 19_800)], ["thursday", "thursday", "wednesday", "friday"]);
        assert_eq!(query("/x?a=1&b=two", "b").as_deref(), Some("two"));
    }

    #[test]
    fn test_step0_item1_project_base_blocks_maya_data_and_parent() {
        let mut app = app("s0_item1");
        app.local_files = true;
        let ravi = sign_in(&app, "ravi", "battery staple");
        let asha = sign_in(&app, "asha", "correct horse");

        // Create a dummy file in app.root and org_dir so accounts.json / root / org_dir exist.
        std::fs::write(app.root.join("accounts.json"), r#"[{"name":"x"}]"#).unwrap();
        std::fs::create_dir_all(app.org_dir()).unwrap();
        let parent = app.root.parent().unwrap().to_path_buf();
        let ok_proj = std::env::temp_dir().join(format!("sri_ok_proj_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&ok_proj);
        std::fs::write(ok_proj.join("main.rs"), "fn main() {}\n").unwrap();

        let root_str = app.root.to_string_lossy().to_string();
        let org_str = app.org_dir().to_string_lossy().to_string();
        let parent_str = parent.to_string_lossy().to_string();
        let ok_str = ok_proj.to_string_lossy().to_string();

        for bad_root in [&root_str, &org_str, &parent_str] {
            let enc = bad_root.replace('\\', "%5C");
            let r_tree = call(&app, "GET", &format!("/api/project/tree?root={enc}"), Some(&asha), "");
            assert!(r_tree.starts_with("HTTP/1.1 403"), "tree allowed {bad_root}: {r_tree}");
            assert!(r_tree.contains("Choose a more specific folder. Maya's own data can't be opened here."), "{r_tree}");

            let r_file = call(&app, "GET", &format!("/api/project/file?root={enc}&path=accounts.json"), Some(&asha), "");
            assert!(r_file.starts_with("HTTP/1.1 403"), "file allowed {bad_root}: {r_file}");

            let r_search = call(&app, "GET", &format!("/api/project/search?root={enc}&q=accounts"), Some(&ravi), "");
            assert!(r_search.starts_with("HTTP/1.1 403"), "search allowed {bad_root}: {r_search}");

            let r_locate = call(&app, "POST", "/api/project/locate", Some(&ravi), &json!({ "root": bad_root, "query": "accounts" }).to_string());
            assert!(r_locate.starts_with("HTTP/1.1 403"), "locate allowed {bad_root}: {r_locate}");

            let r_write = call(&app, "POST", "/api/project/write", Some(&ravi), &json!({ "root": bad_root, "path": "evil.txt", "text": "x", "expect": "" }).to_string());
            assert!(r_write.starts_with("HTTP/1.1 403"), "write allowed {bad_root}: {r_write}");
        }

        // Ordinary project folder still opens cleanly.
        let ok_enc = ok_str.replace('\\', "%5C");
        let r_ok = call(&app, "GET", &format!("/api/project/tree?root={ok_enc}"), Some(&asha), "");
        assert!(r_ok.starts_with("HTTP/1.1 200"), "ordinary folder failed: {r_ok}");

        let _ = std::fs::remove_dir_all(&ok_proj);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item2_scan_style_blocks_maya_data_and_parent() {
        let mut app = app("s0_item2");
        app.local_files = true;
        std::fs::create_dir_all(app.org_dir()).unwrap();
        let ravi = sign_in(&app, "ravi", "battery staple");
        let parent = app.root.parent().unwrap().to_path_buf();

        for bad_folder in [
            app.root.to_string_lossy().to_string(),
            app.org_dir().to_string_lossy().to_string(),
            parent.to_string_lossy().to_string(),
        ] {
            let r = call(&app, "POST", "/api/profile/scan", Some(&ravi), &json!({ "folder": bad_folder }).to_string());
            assert!(r.starts_with("HTTP/1.1 403"), "scan_style allowed {bad_folder}: {r}");
            assert!(r.contains("Choose a more specific folder. Maya's own data can't be opened here."), "{r}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item3_case_and_short_name_confidential_bypass() {
        let app = app("s0_item3");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        assert!(call(&app, "POST", "/api/drive/folder?area=team&name=shared", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=shared&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/upload?area=team&path=shared&name=secret.txt", Some(&ravi), "topsecret").starts_with("HTTP/1.1 200"));
        // Explicitly mark shared/secret.txt confidential=true.
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=shared/secret.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));

        // Different letter case must STILL be blocked as confidential!
        let r_raw = call(&app, "GET", "/api/drive/raw?area=team&path=shared/SECRET.txt", Some(&ravi), "");
        assert!(r_raw.starts_with("HTTP/1.1 403"), "uppercase bypass succeeded: {r_raw}");

        let r_write = call(&app, "POST", "/api/project/write", Some(&ravi), r#"{"root":"drive:team","path":"shared/SECRET.txt","text":"hacked","expect":"topsecret"}"#);
        assert!(r_write.starts_with("HTTP/1.1 403"), "uppercase write bypass succeeded: {r_write}");

        // Colliding marks in .maya-meta.json: confidential (true) must win.
        let team_dir = app.org_dir().join("drive");
        std::fs::write(
            team_dir.join(".maya-meta.json"),
            r#"{"shared/secret.txt": true, "shared/SECRET.txt": false}"#,
        )
        .unwrap();
        assert!(drive::confidential(&team_dir, "shared/secret.txt"), "confidential must win on case collision");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item4_reserved_maya_and_trash_paths_refused() {
        let app = app("s0_item4");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        for reserved in [".maya-meta.json", ".MAYA-META.JSON", ".maya-other", ".trash", ".TRASH"] {
            let up = call(&app, "POST", &format!("/api/drive/upload?area=team&name={reserved}"), Some(&ravi), "{}");
            assert!(up.starts_with("HTTP/1.1 400") || up.starts_with("HTTP/1.1 403"), "upload {reserved}: {up}");

            let mk = call(&app, "POST", &format!("/api/drive/folder?area=team&name={reserved}"), Some(&ravi), "");
            assert!(mk.starts_with("HTTP/1.1 400") || mk.starts_with("HTTP/1.1 403"), "mkdir {reserved}: {mk}");

            let ls = call(&app, "GET", &format!("/api/drive?area=team&path={reserved}"), Some(&ravi), "");
            assert!(ls.starts_with("HTTP/1.1 400") || ls.starts_with("HTTP/1.1 403"), "list {reserved}: {ls}");

            let rd = call(&app, "GET", &format!("/api/drive/file?area=team&path={reserved}"), Some(&ravi), "");
            assert!(
                (rd.starts_with("HTTP/1.1 400") || rd.starts_with("HTTP/1.1 403") || rd.starts_with("HTTP/1.1 404"))
                    && rd.contains("Invalid name"),
                "read {reserved}: {rd}"
            );

            let wr = call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":reserved,"text":"{}","expect":""}).to_string());
            assert!(wr.starts_with("HTTP/1.1 400") || wr.starts_with("HTTP/1.1 403"), "write {reserved}: {wr}");

            let tr = call(&app, "POST", &format!("/api/drive/trash?area=team&path={reserved}"), Some(&boss), "");
            assert!(tr.starts_with("HTTP/1.1 400") || tr.starts_with("HTTP/1.1 403"), "trash {reserved}: {tr}");

            let fl = call(&app, "POST", &format!("/api/drive/flag?area=team&path={reserved}&confidential=false"), Some(&boss), "");
            assert!(fl.starts_with("HTTP/1.1 400") || fl.starts_with("HTTP/1.1 403"), "flag {reserved}: {fl}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item5_trash_folder_holding_confidential_refused() {
        let app = app("s0_item5");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        assert!(call(&app, "POST", "/api/drive/folder?area=team&name=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/upload?area=team&path=pub&name=inner.txt", Some(&ravi), "secret").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub/inner.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));

        let tr = call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&ravi), "");
        assert!(tr.starts_with("HTTP/1.1 403"), "non-admin deleted folder with confidential file: {tr}");
        assert!(tr.contains("This folder holds confidential files. Ask an administrator to delete it."), "{tr}");

        // Admin can still delete it.
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item6_vak_save_admin_only() {
        let app = app("s0_item6");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        let r_emp = call(&app, "POST", "/api/rules", Some(&ravi), r#"{"rules":[]}"#);
        assert!(r_emp.starts_with("HTTP/1.1 403"), "non-admin updated vak rules: {r_emp}");

        let r_boss = call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[]}"#);
        assert!(r_boss.starts_with("HTTP/1.1 200"), "admin failed vak save: {r_boss}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_item7_terms_save_admin_only() {
        let app = app("s0_item7");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        let r_emp = call(&app, "POST", "/api/org/terms", Some(&ravi), r#"{"terms":[]}"#);
        assert!(r_emp.starts_with("HTTP/1.1 403"), "non-admin updated org terms: {r_emp}");

        let r_boss = call(&app, "POST", "/api/org/terms", Some(&boss), r#"{"terms":["ProjectX"]}"#);
        assert!(r_boss.starts_with("HTTP/1.1 200"), "admin failed terms save: {r_boss}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_hole_a_network_paths_refused() {
        // Direct unit check on UNC / VerbatimUNC / Disk / VerbatimDisk prefixes so this never passes by skipping.
        assert!(!is_local_disk_path(Path::new(r"\\localhost\C$\temp")));
        assert!(!is_local_disk_path(Path::new(r"\\?\UNC\localhost\C$\temp")));
        assert!(is_local_disk_path(Path::new(r"C:\temp")));
        assert!(is_local_disk_path(Path::new(r"\\?\C:\temp")));

        let mut app = app("s0_hole_a");
        app.local_files = true;
        std::fs::write(app.root.join("accounts.json"), r#"[{"name":"x"}]"#).unwrap();
        let ravi = sign_in(&app, "ravi", "battery staple");
        let asha = sign_in(&app, "asha", "correct horse");

        // Try \\localhost\C$\... if C$ admin share is reachable on this machine.
        let root_str = app.root.to_string_lossy().to_string();
        if let Some(rest) = root_str.strip_prefix("C:\\").or_else(|| root_str.strip_prefix("c:\\")) {
            let unc = format!(r"\\localhost\C$\{rest}");
            if std::fs::canonicalize(&unc).is_ok() {
                let enc = unc.replace('\\', "%5C");
                for (method, uri, tok, body) in [
                    ("GET", format!("/api/project/tree?root={enc}"), &asha, String::new()),
                    ("GET", format!("/api/project/file?root={enc}&path=accounts.json"), &asha, String::new()),
                    ("GET", format!("/api/project/search?root={enc}&q=accounts"), &ravi, String::new()),
                    ("POST", "/api/project/locate".to_string(), &ravi, json!({ "root": unc, "query": "accounts" }).to_string()),
                    ("POST", "/api/project/write".to_string(), &ravi, json!({ "root": unc, "path": "evil.txt", "text": "x", "expect": "" }).to_string()),
                    ("POST", "/api/profile/scan".to_string(), &ravi, json!({ "folder": unc }).to_string()),
                ] {
                    let resp = call(&app, method, &uri, Some(tok), &body);
                    assert!(resp.starts_with("HTTP/1.1 403"), "{method} {uri} allowed UNC: {resp}");
                    assert!(resp.contains("Network folders can't be opened here. Choose a folder on this computer."), "{resp}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_hole_b_short_names_reserved_refused() {
        let app = app("s0_hole_b");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        // Ensure team drive exists with .maya-meta.json and .trash populated.
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.txt", Some(&boss), "classified").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=secret.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

        let team_dir = app.org_dir().join("drive");
        let dir_out = std::process::Command::new("cmd")
            .args(["/C", "dir", "/x", "/a", &team_dir.to_string_lossy()])
            .output()
            .expect("cmd dir /x /a must run");
        assert!(dir_out.status.success(), "dir /x /a failed: {:?}", dir_out.status);
        let dir_text = String::from_utf8_lossy(&dir_out.stdout);
        let find_short = |target: &str| -> Option<String> {
            for line in dir_text.lines() {
                let trimmed = line.trim_end();
                if let Some(stripped) = trimmed.strip_suffix(target) {
                    let prefix = stripped.trim();
                    if let Some(last_tok) = prefix.split_whitespace().last() {
                        if !last_tok.contains('<') && !last_tok.chars().all(|c| c.is_ascii_digit() || c == ',') {
                            return Some(last_tok.to_string());
                        }
                    }
                }
            }
            None
        };

        let meta_short = find_short(".maya-meta.json");
        let trash_short = find_short(".trash");
        assert!(
            meta_short.is_some() || trash_short.is_some(),
            "Expected 8.3 short names in dir /x /a output:\n{dir_text}"
        );
        if let Some(ref ts) = trash_short {
            let up_nested = call(
                &app,
                "POST",
                &format!("/api/drive/upload?area=team&path={ts}&name=new.txt"),
                Some(&boss),
                "sneaky",
            );
            assert!(
                !up_nested.starts_with("HTTP/1.1 200"),
                "upload into {ts}/new.txt succeeded: {up_nested}"
            );
            let up_deep = call(
                &app,
                "POST",
                &format!("/api/drive/upload?area=team&path={ts}/sub&name=new.txt"),
                Some(&boss),
                "sneaky",
            );
            assert!(
                !up_deep.starts_with("HTTP/1.1 200"),
                "upload into {ts}/sub/new.txt succeeded: {up_deep}"
            );
        }
        for short in meta_short.into_iter().chain(trash_short) {
            let ls = call(&app, "GET", &format!("/api/drive?area=team&path={short}"), Some(&ravi), "");
            assert!(!ls.starts_with("HTTP/1.1 200"), "list via short name {short}: {ls}");

            let rd = call(&app, "GET", &format!("/api/drive/file?area=team&path={short}"), Some(&ravi), "");
            assert!(!rd.starts_with("HTTP/1.1 200"), "file via short name {short}: {rd}");

            let raw = call(&app, "GET", &format!("/api/drive/raw?area=team&path={short}"), Some(&ravi), "");
            assert!(!raw.starts_with("HTTP/1.1 200"), "raw via short name {short}: {raw}");

            let wr = call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":short,"text":"{}","expect":""}).to_string());
            assert!(!wr.starts_with("HTTP/1.1 200"), "write via short name {short}: {wr}");

            let tr = call(&app, "POST", &format!("/api/drive/trash?area=team&path={short}"), Some(&boss), "");
            assert!(!tr.starts_with("HTTP/1.1 200"), "trash via short name {short}: {tr}");

            let fl = call(&app, "POST", &format!("/api/drive/flag?area=team&path={short}&confidential=false"), Some(&boss), "");
            assert!(!fl.starts_with("HTTP/1.1 200"), "flag via short name {short}: {fl}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step0_hole_c_deleted_file_mark_cleared_on_reupload() {
        let app = app("s0_hole_c");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
        }
        let ravi = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        // 1. Upload pay.txt, admin marks it non-confidential, then deletes it.
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=pay.txt", Some(&boss), "v1").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pay.txt&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pay.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

        // 2. Re-upload pay.txt: new team files MUST start confidential!
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=pay.txt", Some(&ravi), "v2").starts_with("HTTP/1.1 200"));
        let raw = call(&app, "GET", "/api/drive/raw?area=team&path=pay.txt", Some(&ravi), "");
        assert!(raw.starts_with("HTTP/1.1 403"), "re-uploaded pay.txt inherited deleted mark: {raw}");

        // 3. Files inside a folder still marked non-confidential keep inheriting from that folder.
        assert!(call(&app, "POST", "/api/drive/folder?area=team&name=open", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=open&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/upload?area=team&path=open&name=notes.txt", Some(&ravi), "hi").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open/notes.txt", Some(&ravi), "").starts_with("HTTP/1.1 200"));

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step1_chat_reset_clears_history() {
        let app = app("s1_chat_reset");
        let ravi = sign_in(&app, "ravi", "battery staple");
        {
            let mut sessions = app.sessions.lock().unwrap();
            let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
            s.history.push(OpenAiChatMessage { role: "user".into(), content: "remember secret token alpha-999".into() });
            s.history.push(OpenAiChatMessage { role: "assistant".into(), content: "noted alpha-999".into() });
        }
        let resp = call(&app, "POST", "/api/chat/reset", Some(&ravi), "");
        assert!(resp.starts_with("HTTP/1.1 200"), "reset failed: {resp}");
        {
            let mut sessions = app.sessions.lock().unwrap();
            let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
            assert!(s.history.is_empty(), "history was not cleared");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step1_static_assets_in_index_pass_route_check() {
        let app = app("s1_assets");
        for attr in ["src=\"", "href=\""] {
            let mut rest = INDEX_HTML;
            while let Some(i) = rest.find(attr) {
                rest = &rest[i + attr.len()..];
                let Some(end) = rest.find('"') else { break };
                let path = &rest[..end];
                if path.starts_with('/') && path != "/" {
                    assert!(is_app_route(path), "is_app_route({path}) returned false");
                    let resp = call(&app, "GET", path, None, "");
                    assert!(resp.starts_with("HTTP/1.1 200"), "GET {path} failed: {resp}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step1_chat_reset_during_reply_does_not_restore_old_chat() {
        let app = app("s1_conv_id");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let conv_before = {
            let mut sessions = app.sessions.lock().unwrap();
            let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
            s.history.push(OpenAiChatMessage { role: "user".into(), content: "old question".into() });
            s.conv_id
        };
        assert!(call(&app, "POST", "/api/chat/reset", Some(&ravi), "").starts_with("HTTP/1.1 200"));
        let ctx = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap();
        save_assistant_reply(&app, &ctx, conv_before, "stale reply");
        let mut sessions = app.sessions.lock().unwrap();
        let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
        assert_ne!(s.conv_id, conv_before);
        assert!(s.history.is_empty(), "stale reply leaked into reset history");
        drop(sessions);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step1_engine_queue_fifo_order() {
        let queue = Arc::new(EngineQueue::default());
        let fake_engine = Arc::new(Mutex::new(()));
        let order = Arc::new(Mutex::new(Vec::new()));
        let g1 = acquire_engine_with(&queue, None, || fake_engine.lock().map_err(|e| e.to_string()), |_| true).unwrap();

        let (q2, e2, o2) = (Arc::clone(&queue), Arc::clone(&fake_engine), Arc::clone(&order));
        let w2 = Arc::new(Mutex::new(Vec::new()));
        let w2c = Arc::clone(&w2);
        let h2 = std::thread::spawn(move || {
            let _g = acquire_engine_with(&q2, None, || e2.lock().map_err(|e| e.to_string()), |ev| {
                if let Some(a) = ev { w2c.lock().unwrap().push(a); }
                true
            }).unwrap();
            o2.lock().unwrap().push(2usize);
        });
        while queue.inner.lock().unwrap().len() < 2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        let (q3, e3, o3) = (Arc::clone(&queue), Arc::clone(&fake_engine), Arc::clone(&order));
        let w3 = Arc::new(Mutex::new(Vec::new()));
        let w3c = Arc::clone(&w3);
        let h3 = std::thread::spawn(move || {
            let _g = acquire_engine_with(&q3, None, || e3.lock().map_err(|e| e.to_string()), |ev| {
                if let Some(a) = ev { w3c.lock().unwrap().push(a); }
                true
            }).unwrap();
            o3.lock().unwrap().push(3usize);
        });
        while queue.inner.lock().unwrap().len() < 3 {
            std::thread::sleep(Duration::from_millis(5));
        }
        order.lock().unwrap().push(1usize);
        drop(g1);
        h2.join().unwrap();
        h3.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
        assert_eq!(*w2.lock().unwrap(), vec![1]);
        assert_eq!(w3.lock().unwrap().first().copied(), Some(2));
    }

    #[test]
    fn test_step2_setup_first_account_only_when_empty_and_local() {
        let dir = std::env::temp_dir().join("maya_s2_setup");
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = AppState::open(dir.clone()).unwrap();
        // Remote server (local_files = false) must refuse setup.
        app.local_files = false;
        let r_remote = call(&app, "POST", "/api/setup", None, &json!({"name":"first","password":"long-password-1","kind":"office"}).to_string());
        assert!(r_remote.starts_with("HTTP/1.1 403"), "remote setup allowed: {r_remote}");

        // Local empty server allows creating first account.
        app.local_files = true;
        assert!(call(&app, "GET", "/api/setup", None, "").contains("\"empty\":true"));
        let r_ok = call(&app, "POST", "/api/setup", None, &json!({"name":"first","password":"long-password-1","kind":"office"}).to_string());
        assert!(r_ok.starts_with("HTTP/1.1 200"), "local empty setup failed: {r_ok}");

        // Second setup must be refused once an account exists.
        let r_second = call(&app, "POST", "/api/setup", None, &json!({"name":"second","password":"long-password-2","kind":"personal"}).to_string());
        assert!(r_second.starts_with("HTTP/1.1 403"), "second setup allowed: {r_second}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_only_admins_add_and_list_accounts() {
        let app = app("accounts_admin");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let new = |name: &str| json!({ "name": name, "password": "long-password-1", "kind": "personal" }).to_string();
        for (who, pw) in [("asha", "correct horse"), ("ravi", "battery staple")] {
            let t = sign_in(&app, who, pw);
            assert!(call(&app, "POST", "/api/accounts", Some(&t), &new("sneaky")).starts_with("HTTP/1.1 403"), "{who} added an account");
            assert!(call(&app, "GET", "/api/accounts", Some(&t), "").starts_with("HTTP/1.1 403"), "{who} listed accounts");
        }
        let boss = sign_in(&app, "boss", "battery staple");
        let r = call(&app, "POST", "/api/accounts", Some(&boss), &new("mira"));
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert!(call(&app, "POST", "/api/accounts", Some(&boss), &new("MIRA")).starts_with("HTTP/1.1 400"), "duplicate name");
        let short = json!({ "name": "x", "password": "short", "kind": "personal" }).to_string();
        assert!(call(&app, "POST", "/api/accounts", Some(&boss), &short).starts_with("HTTP/1.1 400"), "short password");
        sign_in(&app, "mira", "long-password-1");
        let list = call(&app, "GET", "/api/accounts", Some(&boss), "");
        assert!(list.contains("\"mira\"") && list.contains("\"personal\""), "{list}");
        assert!(!list.contains("hash") && !list.contains("salt"), "secrets listed: {list}");
        assert!(!body_of(&list)["accounts"].as_array().unwrap().iter().any(|a| a["name"] == "mira" && a["admin"] == true), "new accounts are not admins");
    }

    #[test]
    fn test_step2_drive_permission_table_all_cells() {
        let app = app("s2_perms");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let emp = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        // Upload a confidential file (secret.txt) and a non-confidential file (open.txt).
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.txt", Some(&boss), "top-secret").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=open.txt", Some(&boss), "public-text").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=open.txt&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));

        // 1. Preview: emp gets view_only + viewer name on secret.txt; boss gets normal preview.
        let prev_emp = body_of(&call(&app, "GET", "/api/drive/file?area=team&path=secret.txt", Some(&emp), ""));
        assert_eq!(prev_emp["view_only"], true);
        assert_eq!(prev_emp["viewer"], "ravi");
        let prev_boss = body_of(&call(&app, "GET", "/api/drive/file?area=team&path=secret.txt", Some(&boss), ""));
        assert!(prev_boss["view_only"].is_null());

        // 2. Edit: open.txt allowed for emp; secret.txt 403 for emp, 200 for boss.
        assert!(call(&app, "POST", "/api/project/write", Some(&emp), &json!({"root":"drive:team","path":"open.txt","text":"public-v2","expect":"public-text"}).to_string()).starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/project/write", Some(&emp), &json!({"root":"drive:team","path":"secret.txt","text":"hacked","expect":"top-secret"}).to_string()).starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":"secret.txt","text":"boss-v2","expect":"top-secret"}).to_string()).starts_with("HTTP/1.1 200"));

        // 3. Download: open.txt 200 for emp; secret.txt 403 for emp, 200 for boss AND recorded.
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open.txt", Some(&emp), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=secret.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));
        let audit = std::fs::read_to_string(app.org_dir().join("confidential_downloads.jsonl")).unwrap();
        assert!(audit.contains("\"user\":\"boss\"") && audit.contains("\"path\":\"secret.txt\""), "download not recorded: {audit}");

        // 4. Open in Code: open.txt 200 for emp; secret.txt 403 for emp, 200 for boss.
        assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=open.txt", Some(&emp), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=secret.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
        assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

        // 5. Rename or move: secret.txt 403 for emp, 200 for boss (mark follows!), open.txt 200 for emp.
        assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&emp), &json!({"from":"secret.txt","to":"renamed.txt"}).to_string()).starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&boss), &json!({"from":"secret.txt","to":"renamed.txt"}).to_string()).starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"), "confidential mark did not follow rename");
        assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&emp), &json!({"from":"open.txt","to":"open2.txt"}).to_string()).starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open2.txt", Some(&emp), "").starts_with("HTTP/1.1 200"), "non-confidential mark did not follow rename");

        // 6. Delete & Restore: renamed.txt 403 for emp, 200 for boss; emp cannot restore confidential trash, boss can and mark follows!
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=renamed.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));
        let trash = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&boss), ""));
        let tid = trash["items"][0]["id"].as_str().unwrap().to_string();
        assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&emp), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&boss), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/raw?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"), "confidential mark lost on restore");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step2_accounts_disk_sync_preserves_cli_add_on_password_change_and_setup() {
        let dir = std::env::temp_dir().join("maya_s2_disk_sync");
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = AppState::open(dir.clone()).unwrap();
        app.local_files = true;

        // 1. Setup creates boss.
        assert!(call(&app, "POST", "/api/setup", None, &json!({"name":"boss","password":"battery staple","kind":"office"}).to_string()).starts_with("HTTP/1.1 200"));
        let boss = sign_in(&app, "boss", "battery staple");

        // 2. External process (CLI) adds 'cliuser' directly to accounts.json while server is running.
        let path = AppState::accounts_path(&dir);
        AccountStore::update_file(&path, |s| {
            s.add("cliuser", AccountKind::Personal, "cli-password-1", 1_000)?;
            Ok(())
        }).unwrap();

        // 3. Setup must now refuse even if in-memory store didn't have cliuser, and password change must keep cliuser!
        assert!(call(&app, "POST", "/api/setup", None, &json!({"name":"hacker","password":"battery staple","kind":"office"}).to_string()).starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/password", Some(&boss), &json!({"current":"battery staple","next":"new-boss-pw1"}).to_string()).starts_with("HTTP/1.1 200"));
        let disk = AccountStore::load(&path).unwrap();
        assert!(disk.find("cliuser").is_some(), "cliuser was erased by password change");

        // 4. cliuser can sign in immediately without server restart!
        let cli_login = call(&app, "POST", "/api/login", None, &json!({"name":"cliuser","password":"cli-password-1"}).to_string());
        assert!(cli_login.starts_with("HTTP/1.1 200"), "cliuser login failed without restart: {cli_login}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step2_http_origin_and_host_enforced() {
        let dir = std::env::temp_dir().join("maya_s2_origin");
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = AppState::open(dir.clone()).unwrap();
        app.local_files = true;
        app.origin = Some("http://localhost:11436".into());

        let send_raw = |raw_req: &str| -> String {
            let mut out = Vec::new();
            crate::server::handle_http_connection_opt(
                None,
                Some(&app),
                std::io::Cursor::new(raw_req.as_bytes()),
                &mut out,
            ).unwrap();
            String::from_utf8_lossy(&out).to_string()
        };

        // Evil Origin on POST /api/setup -> 403
        let body = r#"{"name":"evil","password":"battery staple","kind":"office"}"#;
        let evil_req = format!("POST /api/setup HTTP/1.1\r\nHost: 127.0.0.1:11436\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
        let r_evil = send_raw(&evil_req);
        assert!(r_evil.starts_with("HTTP/1.1 403"), "evil Origin allowed: {r_evil}");

        // Unexpected Host (DNS rebinding) -> 403
        let rebind_req = "GET /api/setup HTTP/1.1\r\nHost: evil.example:11436\r\n\r\n";
        let r_rebind = send_raw(rebind_req);
        assert!(r_rebind.starts_with("HTTP/1.1 403"), "unexpected Host allowed: {r_rebind}");

        // Valid localhost Origin -> 200
        let ok_req = format!("POST /api/setup HTTP/1.1\r\nHost: localhost:11436\r\nOrigin: http://localhost:11436\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
        let r_ok = send_raw(&ok_req);
        assert!(r_ok.starts_with("HTTP/1.1 200"), "valid localhost Origin refused: {r_ok}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step2_confidential_pdf_preview_refused_for_employee() {
        let app = app("s2_pdf_prev");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let emp = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.pdf", Some(&boss), "%PDF-1.4\nsecret").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "GET", "/api/drive/preview?area=team&path=secret.pdf", Some(&emp), "").starts_with("HTTP/1.1 403"));
        assert!(call(&app, "GET", "/api/drive/preview?area=team&path=secret.pdf", Some(&boss), "").starts_with("HTTP/1.1 200"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step2_change_password_rate_limited() {
        let app = app("s2_pw_rate");
        let ravi = sign_in(&app, "ravi", "battery staple");
        for _ in 0..5 {
            let r = call(&app, "POST", "/api/password", Some(&ravi), &json!({"current":"wrong-pw","next":"new-pass-123"}).to_string());
            assert!(r.starts_with("HTTP/1.1 400"), "{r}");
        }
        let blocked = call(&app, "POST", "/api/password", Some(&ravi), &json!({"current":"battery staple","next":"new-pass-123"}).to_string());
        assert!(blocked.starts_with("HTTP/1.1 429"), "rate limit did not trigger: {blocked}");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step2_trash_folder_with_confidential_and_manifest_id_refused_and_case_rename() {
        let app = app("s2_trash_case");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let emp = sign_in(&app, "ravi", "battery staple");
        let boss = sign_in(&app, "boss", "battery staple");

        // Folder marked non-confidential holds one confidential file; admin deletes folder; emp cannot restore it!
        assert!(call(&app, "POST", "/api/drive/folder?area=team&name=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/upload?area=team&path=pub&name=inner.txt", Some(&boss), "secret").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub/inner.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
        let trash = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&boss), ""));
        let tid = trash["items"][0]["id"].as_str().unwrap().to_string();
        assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&emp), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 403"));
        assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&boss), &json!({"id":"MANIFE~1.JSO"}).to_string()).starts_with("HTTP/1.1 400"));

        // Case-only rename dup.txt -> Dup.txt succeeds
        assert!(call(&app, "POST", "/api/drive/upload?area=team&name=dup.txt", Some(&boss), "v1").starts_with("HTTP/1.1 200"));
        assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&boss), &json!({"from":"dup.txt","to":"Dup.txt"}).to_string()).starts_with("HTTP/1.1 200"));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_step2_network_mode_origin_matches_host() {
        let dir = std::env::temp_dir().join("maya_s2_net_origin");
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = AccountStore::default();
        store.add("p1", AccountKind::Personal, "battery staple", 1_000).unwrap();
        store.save(&AppState::accounts_path(&dir)).unwrap();
        let mut app = AppState::open(dir.clone()).unwrap();
        app.local_files = false;
        app.origin = None;

        let send_raw = |raw_req: &str| -> String {
            let mut out = Vec::new();
            crate::server::handle_http_connection_opt(
                None,
                Some(&app),
                std::io::Cursor::new(raw_req.as_bytes()),
                &mut out,
            )
            .unwrap();
            String::from_utf8_lossy(&out).to_string()
        };

        let body = r#"{"name":"p1","password":"battery staple"}"#;
        // Same-host Origin in network mode -> 200 OK
        let ok_req = format!(
            "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: http://192.168.1.42:11437\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r_ok = send_raw(&ok_req);
        assert!(r_ok.starts_with("HTTP/1.1 200"), "network same-host Origin refused: {r_ok}");

        // Evil Origin in network mode -> 403 Forbidden
        let evil_req = format!(
            "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r_evil = send_raw(&evil_req);
        assert!(r_evil.starts_with("HTTP/1.1 403"), "evil Origin allowed in network mode: {r_evil}");

        // Wrong port Origin in network mode -> 403 Forbidden
        let port_req = format!(
            "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: http://192.168.1.42:9999\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r_port = send_raw(&port_req);
        assert!(r_port.starts_with("HTTP/1.1 403"), "mismatched port Origin allowed: {r_port}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step3_chat_history_isolated_and_deletes_from_disk() {
        let app = app("s3_chats");
        let asha = sign_in(&app, "asha", "correct horse");
        let ravi = sign_in(&app, "ravi", "battery staple");
        let ctx_asha = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();

        let conv_id = {
            let mut ss = app.sessions.lock().unwrap();
            let s = ss.get_mut(&asha, Instant::now()).unwrap();
            s.history.push(OpenAiChatMessage { role: "user".into(), content: "Hello private chat".into() });
            s.conv_id
        };
        save_assistant_reply(&app, &ctx_asha, conv_id, "Hi Asha!");

        let list_asha = body_of(&call(&app, "GET", "/api/chats", Some(&asha), ""));
        let cid = list_asha["chats"][0]["id"].as_str().unwrap().to_string();

        // Another user (ravi) cannot read or delete asha's chat!
        assert!(call(&app, "GET", &format!("/api/chats/{cid}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));
        assert!(call(&app, "DELETE", &format!("/api/chats/{cid}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));

        // Rename & open & delete
        assert!(call(&app, "POST", &format!("/api/chats/{cid}/rename"), Some(&asha), r#"{"title":"Renamed chat"}"#).starts_with("HTTP/1.1 200"));
        let opened = body_of(&call(&app, "GET", &format!("/api/chats/{cid}"), Some(&asha), ""));
        assert_eq!(opened["title"], "Renamed chat");
        assert!(call(&app, "DELETE", &format!("/api/chats/{cid}"), Some(&asha), "").starts_with("HTTP/1.1 200"));
        assert!(!ctx_asha.space.join("chats").join(format!("{cid}.json")).exists(), "chat file still on disk after delete");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a2_a3_approvals_task_text_dedup_nonadmin_approved_caps_and_reload() {
        let app = app("s3_a2_a3");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let boss = sign_in(&app, "boss", "correct horse");
        let emp = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
            {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
        ]}"#).starts_with("HTTP/1.1 200"));

        // Non-admin sending approved:true must be refused (403) and NEVER add a pending approval
        let r_forged = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod","approved":true}"#);
        assert!(r_forged.starts_with("HTTP/1.1 403"), "non-admin approved:true must be 403: {r_forged}");
        let list0 = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
        assert_eq!(list0["approvals"].as_array().unwrap().len(), 0, "forged approved:true added an entry");

        // Task text >300 chars is cut to 300 chars in GET /api/approvals; duplicate reuses same id
        let long_task = format!("deploy prod {}", "x".repeat(340));
        let req_body = serde_json::json!({ "kind": "agents", "task": long_task }).to_string();
        let r1 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &req_body));
        let r2 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &req_body));
        assert_eq!(r1["approval_id"], r2["approval_id"], "duplicate request must reuse existing approval_id");
        let list1 = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
        let arr1 = list1["approvals"].as_array().unwrap();
        assert_eq!(arr1.len(), 1);
        let task_field = arr1[0]["task"].as_str().expect("GET /api/approvals must include task");
        assert_eq!(task_field.chars().count(), 300, "task must be cut to 300 chars");

        // Cap 5 per user
        for i in 1..=4 {
            let b = serde_json::json!({ "kind": "agents", "task": format!("deploy prod batch {i}") }).to_string();
            assert!(call(&app, "POST", "/api/jobs", Some(&emp), &b).starts_with("HTTP/1.1 409"));
        }
        let r6 = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod batch 5"}"#);
        assert!(!r6.contains("approval_id"), "6th waiting request per user must be rejected: {r6}");

        // Reload from disk preserves pending_approvals
        let reloaded = AppState::open(app.root.clone()).unwrap();
        let boss2 = sign_in(&reloaded, "boss", "correct horse");
        let list_reloaded = body_of(&call(&reloaded, "GET", "/api/approvals", Some(&boss2), ""));
        assert_eq!(list_reloaded["approvals"].as_array().unwrap().len(), 5, "pending_approvals must survive restart");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a4_irreversible_submit_for_approval_office_employee() {
        let app = app("s3_a4");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let boss = sign_in(&app, "boss", "correct horse");
        let emp = sign_in(&app, "ravi", "battery staple");

        let r = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"clean up temp files","submit_for_approval":true}"#);
        assert!(r.starts_with("HTTP/1.1 409"), "expected 409: {r}");
        let body = body_of(&r);
        assert_eq!(body["error"], "Sent to your administrator");
        let list = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
        assert_eq!(list["approvals"].as_array().unwrap().len(), 1);

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a5_a6_chat_history_keeps_all_40_messages_and_per_chat_tmp() {
        let app = app("s3_a5_a6");
        let asha = sign_in(&app, "asha", "correct horse");
        let ctx_asha = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();

        let mut cid = String::new();
        for turn in 0..20 {
            // The real chat route adds the user's turn; with no model loaded it stops after that.
            let body = json!({ "message": format!("user turn {turn}") }).to_string();
            call(&app, "POST", "/api/chat", Some(&asha), &body);
            let conv_id = app.sessions.lock().unwrap().get_mut(&asha, Instant::now()).unwrap().conv_id;
            save_assistant_reply(&app, &ctx_asha, conv_id, &format!("assistant turn {turn}"));
            if cid.is_empty() {
                let list = body_of(&call(&app, "GET", "/api/chats", Some(&asha), ""));
                cid = list["chats"][0]["id"].as_str().unwrap().to_string();
            }
        }
        let opened = body_of(&call(&app, "GET", &format!("/api/chats/{cid}"), Some(&asha), ""));
        let msgs = opened["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 40, "expected all 40 messages saved, got {}", msgs.len());
        assert_eq!(msgs[0]["content"], "user turn 0");
        assert_eq!(msgs[39]["content"], "assistant turn 19");

        // A6: per-chat temp file path
        let dir = chats_dir(&ctx_asha);
        assert_ne!(chat_tmp_path(&dir, "chat_a"), chat_tmp_path(&dir, "chat_b"));
        assert!(chat_tmp_path(&dir, "chat_a").ends_with("chat_a.json.tmp"));

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a1_approved_office_task_runs_as_employee_and_records_admin() {
        let app = app("s3_a1");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let boss = sign_in(&app, "boss", "correct horse");
        let emp = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
            {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
        ]}"#).starts_with("HTTP/1.1 200"));

        let r_wait = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod v2"}"#));
        let aid = r_wait["approval_id"].as_str().unwrap().to_string();
        let boss_ctx = authorize(&app, Some(&format!("Bearer {boss}"))).unwrap();
        let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();

        let out = approve_pending_job_with(&app, &boss_ctx, &aid, |target_ctx, _req, admin_name| {
            assert_eq!(target_ctx.user_id, emp_ctx.user_id, "approved job must run in employee user_id");
            assert_eq!(target_ctx.space, emp_ctx.space, "approved job must run in employee space");
            create_job_entry(&app, target_ctx, JobKind::Agents, "deploy prod v2", 42, Some(admin_name))
        }).unwrap();
        let jid = out["job"].as_str().unwrap();

        let emp_jobs = body_of(&call(&app, "GET", "/api/jobs", Some(&emp), ""));
        let arr = emp_jobs["jobs"].as_array().unwrap();
        assert_eq!(arr.len(), 1, "employee must see the approved job");
        assert_eq!(arr[0]["id"], jid);
        assert_eq!(arr[0]["approved_by"], "boss");

        let boss_jobs = body_of(&call(&app, "GET", "/api/jobs", Some(&boss), ""));
        assert_eq!(boss_jobs["jobs"].as_array().unwrap().len(), 0, "admin must not own the employee's job");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a3_approvals_50_total_cap() {
        let app = app("s3_a3_50");
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            for u in 0..10 {
                a.add(&format!("emp_cap_{u}"), AccountKind::Office, "battery staple", 1_000).unwrap();
            }
            a.add("emp_cap_extra", AccountKind::Office, "battery staple", 1_000).unwrap();
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let boss = sign_in(&app, "boss", "correct horse");
        assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
            {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
        ]}"#).starts_with("HTTP/1.1 200"));

        for u in 0..10 {
            let name = format!("emp_cap_{u}");
            let tok = sign_in(&app, &name, "battery staple");
            for t in 0..5 {
                let body = serde_json::json!({ "kind": "agents", "task": format!("deploy prod u{u}_t{t}") }).to_string();
                assert!(call(&app, "POST", "/api/jobs", Some(&tok), &body).starts_with("HTTP/1.1 409"));
            }
        }
        let tok_extra = sign_in(&app, "emp_cap_extra", "battery staple");
        let r51 = call(&app, "POST", "/api/jobs", Some(&tok_extra), r#"{"kind":"agents","task":"deploy prod 51"}"#);
        assert!(r51.starts_with("HTTP/1.1 429"), "51st total approval must be rejected: {r51}");

        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_a5_chat_1mb_cap_drops_oldest_and_keeps_note() {
        let chunk = "a".repeat(200_000);
        let messages = (0..7)
            .map(|i| OpenAiChatMessage { role: "user".into(), content: format!("m{i}:{chunk}") })
            .collect();
        let mut doc = SavedChat { id: "big".into(), title: "big".into(), updated_at: 1, messages };
        let bytes = trim_chat_to_1mb(&mut doc).unwrap();
        assert!(bytes.len() <= MAX_SAVED_CHAT_BYTES, "trimmed chat exceeded 1 MB: {}", bytes.len());
        assert_eq!(doc.messages[0].content, CHAT_TRIM_NOTE);
        assert!(doc.messages.last().unwrap().content.starts_with("m6:"));
    }

    #[test]
    fn test_part_b_canvas_json_parser_and_validation() {
        let raw = "Here is the timeline:\n```json\n{\"kind\":\"timeline\",\"events\":[{\"label\":\"Kickoff\",\"date\":\"2026-01-10\",\"row\":1}]}\n```";
        let v = parse_canvas_json(raw, "timeline").expect("valid timeline JSON");
        assert_eq!(v["kind"], "timeline");
        assert_eq!(v["events"][0]["row"], 1);
        assert!(parse_canvas_json("not json at all", "chart").is_none());
        assert!(parse_canvas_json(r#"{"kind":"unknown"}"#, "chart").is_none());
    }

    #[test]
    fn test_part_b_meeting_summary_decisions_actions_not_stated() {
        let out = format_meeting_summary(
            "Sprint Sync",
            "Summary: Reviewed release.\nDecisions:\n- Ship on Friday\nAction items:\n- Update changelog",
            "meetings",
        );
        assert!(out.contains("Decisions:"), "{out}");
        assert!(out.contains("Actions:"), "{out}");
        assert!(out.contains("not stated"), "{out}");
        assert!(out.contains("Transcript: #meetings"), "{out}");
    }

    #[test]
    fn test_part_b_hub_latest_ids_unread_tracking() {
        let app = app("s3_b_hub");
        let org = app.org_dir();
        let m = hub::post(&org, "general", "ravi", "Hello @boss").unwrap();
        let latest = hub::latest_ids(&org);
        assert!(latest.iter().any(|(c, id)| c == "general" && *id == m.id));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    fn office_with_prod_rule(tag: &str) -> (AppState, String, String) {
        let app = app(tag);
        {
            let mut a = app.accounts.lock().unwrap();
            a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
            a.find_mut("boss").unwrap().admin = true;
            a.save(&AppState::accounts_path(&app.root)).unwrap();
        }
        let boss = sign_in(&app, "boss", "correct horse");
        let emp = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
            {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
        ]}"#).starts_with("HTTP/1.1 200"));
        (app, boss, emp)
    }

    #[test]
    fn test_f1_approval_list_sends_only_what_a_person_needs() {
        let (app, boss, emp) = office_with_prod_rule("f1_view");
        let doc = format!("SECRET-START {}", "y".repeat(5000));
        let req = json!({ "kind": "doc", "task": "summarise prod report", "text": doc, "path": "C:/hidden/path.txt" }).to_string();
        assert!(call(&app, "POST", "/api/jobs", Some(&emp), &req).starts_with("HTTP/1.1 409"));
        for token in [&boss, &emp] {
            let raw = call(&app, "GET", "/api/approvals", Some(token), "");
            let list = body_of(&raw);
            let item = list["approvals"][0].as_object().unwrap();
            let mut keys: Vec<&str> = item.keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(keys, ["created_at", "doc_preview", "id", "requester_name", "rule_title", "task"]);
            assert_eq!(item["doc_preview"].as_str().unwrap().chars().count(), 300);
            assert!(!raw.contains(&"y".repeat(400)) && !raw.contains("hidden/path") && !raw.contains("submit_for_approval"), "{raw}");
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_f2_same_task_with_another_document_is_a_new_request() {
        let (app, boss, emp) = office_with_prod_rule("f2_dedup");
        let a = json!({ "kind": "doc", "task": "summarise prod report", "text": "Revenue 10." }).to_string();
        let b = json!({ "kind": "doc", "task": "summarise prod report", "text": "Delete all customer data." }).to_string();
        let ra = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &a));
        let ra2 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &a));
        let rb = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &b));
        assert_eq!(ra["approval_id"], ra2["approval_id"], "an identical request is reused");
        assert_ne!(ra["approval_id"], rb["approval_id"], "another document must not be merged");
        let list = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
        let previews: Vec<&str> = list["approvals"].as_array().unwrap().iter().map(|p| p["doc_preview"].as_str().unwrap()).collect();
        assert_eq!(previews, ["Revenue 10.", "Delete all customer data."]);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_user_trace_hides_bookkeeping_and_internal_names() {
        for hidden in ["[MOOD leader] calm (0.4)", "[COACHING -> coder-2] be brief", "[LEADERBOARD]\na 3", "[RANKS] coder-1"] {
            assert_eq!(user_trace(hidden), None, "{hidden}");
        }
        assert_eq!(user_trace("[NODE 1 | BLOCKED] Graph1 governance").as_deref(), Some("[NODE 1 | BLOCKED] Agent safety"));
        assert_eq!(user_trace("[AUDITOR] ok").as_deref(), Some("[AUDITOR] ok"));
    }

    #[test]
    fn test_renamed_routes_and_replies_carry_no_internal_names() {
        let (app, boss, _emp) = office_with_prod_rule("renames");
        for old in ["/api/neel", "/api/vak", "/api/leaderboard"] {
            assert!(call(&app, "GET", old, Some(&boss), "").starts_with("HTTP/1.1 404"), "{old} still answers");
        }
        let status = call(&app, "GET", "/api/team-status", Some(&boss), "");
        let v = body_of(&status);
        assert!(v["agents"].is_number() && v["conflicts"].is_array(), "{status}");
        let me = call(&app, "GET", "/api/me", Some(&boss), "");
        let rules = call(&app, "GET", "/api/rules", Some(&boss), "");
        for reply in [&status, &me, &rules] {
            let low = reply.to_lowercase();
            for name in ["bhav", "neel", "vak", "shree", "indra", "varuna", "graph1", "verified_emotions", "standing", "friction"] {
                assert!(!low.contains(name), "{name} in {reply}");
            }
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_action_history_is_the_users_own_newest_first() {
        let (app, boss, emp) = office_with_prod_rule("actions");
        let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();
        audit_action(&emp_ctx, "p1", "Open Downloads", &json!({ "status": "done" }));
        audit_action(&emp_ctx, "p2", "Open Desktop", &json!({ "status": "declined" }));
        let mine = body_of(&call(&app, "GET", "/api/actions", Some(&emp), ""));
        let got: Vec<(&str, &str)> = mine["actions"].as_array().unwrap().iter().map(|a| (a["summary"].as_str().unwrap(), a["status"].as_str().unwrap())).collect();
        assert_eq!(got, [("Open Desktop", "declined"), ("Open Downloads", "done")]);
        let theirs = body_of(&call(&app, "GET", "/api/actions", Some(&boss), ""));
        assert_eq!(theirs["actions"].as_array().unwrap().len(), 0, "another user's actions leaked");
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_chat_pictures_are_checked_and_need_the_omni_model() {
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        assert_eq!(decode_images(&[png.to_string()], MAX_CHAT_IMAGES).unwrap()[0][..4], *b"\x89PNG");
        assert!(decode_images(&[STD_B64_TEXT.to_string()], MAX_CHAT_IMAGES).is_err(), "not a picture");
        assert!(decode_images(&vec![png.to_string(); 3], MAX_CHAT_IMAGES).is_err(), "at most two");
        assert!(decode_images(&["%%%".to_string()], MAX_CHAT_IMAGES).is_err());

        // A video is up to 8 frames, each with its time; a sound clip is one WAV.
        let wav = format!("data:audio/wav;base64,{}", crate::maya::passkey::b64url(&{
            let mut h = b"RIFF\0\0\0\0WAVE".to_vec();
            h.resize(44, 0);
            h
        }));
        let req = |v: Value| serde_json::from_value::<ChatReq>(v).unwrap();
        let (frames, clip, note) = decode_media(&req(json!({ "message": "m", "images": vec![png; 3], "video_secs": [0.0, 1.5, 3.0], "audio": [wav] }))).unwrap();
        assert_eq!((frames.len(), clip.len()), (3, 1));
        assert_eq!(note.as_deref(), Some("(The pictures are frames of one video, at 0.0 s, 1.5 s, 3.0 s; the sound clip is its audio.)"));
        assert!(decode_media(&req(json!({ "message": "m", "images": vec![png; 9], "video_secs": vec![0.0; 9] }))).is_err(), "at most 8 frames");
        assert!(decode_media(&req(json!({ "message": "m", "images": vec![png; 2], "video_secs": [0.0] }))).is_err(), "a time per frame");
        assert!(decode_media(&req(json!({ "message": "m", "images": [png], "video_secs": [-1.0] }))).is_err());
        assert!(decode_media(&req(json!({ "message": "m", "audio": [STD_B64_TEXT] }))).is_err(), "not a WAV");
        assert!(decode_media(&req(json!({ "message": "m", "audio": [wav, wav] }))).is_err(), "one clip");
        assert_eq!(decode_media(&req(json!({ "message": "m", "audio": [wav] }))).unwrap().2, None);

        let app = app("pictures");
        let asha = sign_in(&app, "asha", "correct horse");
        let body = json!({ "message": "what is this?", "images": [png] }).to_string();
        let r = call(&app, "POST", "/api/chat", Some(&asha), &body);
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("can't see pictures"), "{r}");
        let r = call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": "what is this sound?", "audio": [wav] }).to_string());
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("hear sound clips"), "{r}");
        assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["pictures"], false);
    }

    #[test]
    fn test_pictures_follow_the_model_in_use_and_never_hold_it_up() {
        let mut app = app("omni_follow");
        let packs = app.root.join("packs");
        for (dir, name) in [("omni", "Qwen3-Omni-Test"), ("text", "Text-Test")] {
            crate::tefq_engine::tests::write_synthetic_pack(&packs.join(dir), 128);
            let path = packs.join(dir).join("manifest.json");
            let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            m["model_name"] = json!(name);
            std::fs::write(&path, m.to_string()).unwrap();
        }
        let original = packs.join("original");
        std::fs::create_dir_all(&original).unwrap();
        for f in ["preprocessor_config.json", "chat_template.json", "model.safetensors"] {
            std::fs::write(original.join(f), "{}").unwrap();
        }
        std::fs::write(original.join("config.json"), r#"{"model_type":"qwen3_omni_moe"}"#).unwrap();

        app.set_model_dir(&packs.join("text"));
        app.use_setup(Setup { python: Some("no-such-python".into()), ..Setup::default() });
        assert!(!app.pictures(), "a text model sees nothing");
        // Maya started with the text model; the user switches to Omni, and later back.
        let switch = |name: &str| {
            *app.current_model.lock().unwrap() = Some(packs.join(name));
            app.match_encoders();
        };
        switch("omni");
        assert!(app.pictures());
        let first = Look { seen: Seen::Rows(Default::default()), by: app.encoders() };
        assert!(app.still_in_use(&first).is_ok());

        // Someone else is using the model: the picture is read (here: fails) without waiting for it.
        let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: None, ram_cap_mb: None, force_cpu: true };
        let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
        let busy = engine.lock().unwrap();
        let tok = sign_in(&app, "asha", "correct horse");
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        let body = json!({ "message": "what is this?", "images": [png] }).to_string();
        let r = std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let (app, engine, tok) = (&app, &engine, &tok);
            s.spawn(move || {
                let mut out = Vec::new();
                handle(app, Some(engine), "POST", "/api/chat", Some(&format!("Bearer {tok}")), body.as_bytes(), &mut out).unwrap();
                tx.send(String::from_utf8(out).unwrap())
            });
            let r = rx.recv_timeout(Duration::from_secs(10));
            drop(busy);
            r.expect("the picture waited for the model")
        });
        assert!(r.contains("couldn't read your picture"), "{r}");

        switch("text");
        assert!(!app.pictures());
        assert!(app.still_in_use(&first).is_err(), "rows for Omni must not reach another model");

        // A GGUF model with its picture file reads pictures itself; one without can't.
        for f in ["m.gguf", "mmproj-m.gguf"] {
            std::fs::create_dir_all(packs.join("tars")).unwrap();
            assert!(!app.pictures());
            std::fs::write(packs.join("tars").join(f), "x").unwrap();
            switch("tars");
        }
        assert!(app.pictures());
        assert!(matches!(app.look(vec![], vec![vec![1]], vec![], &mut || true), Ok(Look { seen: Seen::Files { .. }, by: None })));
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_old_messages_leave_a_few_at_a_time() {
        // One more message at a time: the start of the prompt moves only every few messages.
        let cuts: Vec<usize> = (20..36).map(|len| cut_point(len - 12, len)).collect();
        assert_eq!(cuts, [8, 16, 16, 16, 16, 16, 16, 16, 16, 24, 24, 24, 24, 24, 24, 24]);
        assert_eq!((cut_point(0, 5), cut_point(3, 4), cut_point(9, 10)), (0, 3, 9), "a short chat is whole, and the newest message always stays");
    }

    /// "hello world" in standard base64.
    const STD_B64_TEXT: &str = "aGVsbG8gd29ybGQ=";

    /// The user's recording of 25 Dec 2026: Maya looked at the screen once a second and never answered.
    #[test]
    fn test_a_look_is_followed_by_its_answer_and_then_by_the_rest() {
        let mut app = app("lookonce");
        app.local_files = true;
        let asha = sign_in(&app, "asha", "correct horse");
        let ctx = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();
        let ask = "Scan the PDF on my screen, summarize it, find similar papers in Chrome, and draft a WhatsApp message to Mom with the summary and links for similar papers";
        for action in [computer::Action::Screen, computer::Action::Search("rust traits".into())] {
            let q = if action == computer::Action::Screen { ask } else { "search the web for rust traits" };
            let p = Proposal { token: asha.clone(), action, history: Vec::new(), summary: "Look".into(), created: Instant::now(), outcome: Some(json!({ "status": "done" })), seen: Some(screen::Seen { text: "Words on the screen:\nhello".into(), picture: None }) };
            app.proposals.lock().unwrap().insert("p1".into(), p);
            let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &json!({ "text": q, "over": true, "see": true }).to_string()));
            assert!(d.get("desktop").is_none() && d["chat"][0].is_string(), "{d}");
            let out = call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": q }).to_string());
            assert!(!out.contains("\"desktop\""), "asked to look again instead of answering: {out}");
        }
        // The rest of the sentence comes as one card, with what was read; nothing runs by itself.
        let d = after_look_offer(&app, &ctx, ask, "The paper is about graphs.").unwrap();
        assert!(d["summary"].as_str().unwrap().contains("find similar papers in Chrome, and draft a WhatsApp message") && d.get("auto").is_none(), "{d}");
        let map = app.proposals.lock().unwrap();
        assert_eq!(map[d["proposal"].as_str().unwrap()].history, vec![control::kept("The paper is about graphs.")]);
        drop(map);
        assert!(after_look_offer(&app, &ctx, "what's on my screen", "A page.").is_none());
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_screen_text_is_used_once_by_its_own_session() {
        let (app, boss, emp) = office_with_prod_rule("screen");
        let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();
        let boss_ctx = authorize(&app, Some(&format!("Bearer {boss}"))).unwrap();
        let p = Proposal { token: emp.clone(), action: computer::Action::Screen, history: Vec::new(), summary: "Look".into(), created: Instant::now(), outcome: None, seen: Some(screen::Seen { text: "Words on the screen:\nhello".into(), picture: None }) };
        app.proposals.lock().unwrap().insert("p1".into(), p);
        assert_eq!(take_screen(&app, &boss_ctx), None, "another session read this screen");
        // The follow-up question is answered from the screen text, not offered as a new card.
        let out = call(&app, "POST", "/api/chat", Some(&emp), r#"{"message":"can you see my screen"}"#);
        assert!(!out.contains("\"desktop\""), "asked again instead of answering: {out}");
        assert_eq!(take_screen(&app, &emp_ctx), None, "screen text was kept after the answer");
        let _ = std::fs::remove_dir_all(&app.root);
    }
}

fn parse_canvas_json(raw: &str, expected_mode: &str) -> Option<Value> {
    let slice = if let Some(start) = raw.find("```json") {
        let rest = &raw[start + 7..];
        rest.find("```").map(|end| &rest[..end])
    } else if let Some(start) = raw.find('{') {
        raw.rfind('}').filter(|&end| end >= start).map(|end| &raw[start..=end])
    } else {
        None
    }?;
    let v: Value = serde_json::from_str(slice.trim()).ok()?;
    let kind = v.get("kind").and_then(|k| k.as_str()).unwrap_or(expected_mode);
    match kind {
        "chart" | "table" | "timeline" | "flow" => Some(v),
        _ => None,
    }
}

/// Agent log lines as the user sees them: mood, coaching and scoring bookkeeping stay on the server,
/// and internal names become plain words.
fn user_trace(line: &str) -> Option<String> {
    const HIDDEN: [&str; 4] = ["[MOOD", "[COACHING", "[LEADERBOARD", "[RANKS"];
    if HIDDEN.iter().any(|h| line.trim_start().starts_with(h)) {
        return None;
    }
    Some(line.replace("Graph1 governance", "Agent safety").replace("Graph1", "Agent team"))
}

fn format_meeting_summary(title: &str, raw: &str, channel: &str) -> String {
    let mut out = String::from("Meeting digest: ");
    out.push_str(title);
    out.push_str("\n\n");
    let mut has_decisions = false;
    let mut has_actions = false;
    let mut in_actions = false;
    for line in raw.trim().lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("decisions:") {
            has_decisions = true;
            in_actions = false;
            out.push_str("Decisions:\n");
        } else if lower.starts_with("action items:") || lower.starts_with("actions:") {
            has_actions = true;
            in_actions = true;
            out.push_str("Actions:\n");
        } else if in_actions && trimmed.starts_with("- ") {
            let item = trimmed.trim_start_matches("- ").trim();
            let with_owner = if item.contains(':') { item.to_string() } else { format!("not stated: {item}") };
            let with_date = if with_owner.contains('(') && with_owner.contains(')') {
                with_owner
            } else {
                format!("{with_owner} (not stated)")
            };
            out.push_str("- ");
            out.push_str(&with_date);
            out.push('\n');
        } else {
            if !lower.is_empty() && !trimmed.starts_with("- ") {
                in_actions = false;
            }
            out.push_str(line);
            out.push('\n');
        }
    }
    if !has_decisions {
        out.push_str("Decisions:\n- not stated\n");
    }
    if !has_actions {
        out.push_str("Actions:\n- not stated: none stated (not stated)\n");
    }
    out.push_str(&format!("Transcript: #{channel} (meeting: {title})"));
    out
}

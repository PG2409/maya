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
mod auth;
mod model_routes;
mod chat;
mod work_routes;
mod desktop_routes;
mod drive_routes;
mod office_routes;
mod wake;
use auth::*;
pub(crate) use model_routes::*;
pub(crate) use chat::*;
use work_routes::*;
use desktop_routes::*;
use drive_routes::*;
use office_routes::*;
use wake::*;
#[cfg(windows)]
pub use wake::watch_wake_word;
#[cfg(all(test, windows))]
mod tests;

use crate::maya::accounts::{space_dir, Account, AccountKind, AccountStore, Sessions};
use crate::maya::crypto::{hex, random_bytes};
use crate::maya::download::{self, Downloads, Offer};
use crate::maya::gateway::{self, EgressEntry};
use crate::maya::services::{Facts, Preferences, PreferenceService, PolicyService, Rule, RuleAction, Verdict};
use crate::local_model::Seen;
use crate::maya::graph1::{Agent, EngineAgent};
use crate::maya::harness::hooks::{HookSpec, HookedAgent};
use crate::maya::harness::{library::Selection, subagent, Runtime};
use crate::maya::dispatch::{Intent, JobKind};
use crate::maya::taste::{Length, Taste};
use crate::maya::provider_router::{self, Plan, Provider, Task};
use crate::maya::agents;
use crate::maya::setup::{self, Setup};
use crate::maya::style::{self, LearningProfile, UserStyleProfile};
use crate::maya::voice::{check_wav, Voice};
use crate::maya::passkey::{self, Challenges, Purpose};
use crate::maya::otp::{self, Mail, Otp, OtpError};
use crate::maya::{advice, computer, control, drive, grants, hub, omni, screen, scrub, spend};
use crate::server::{OpenAiChatMessage, TefqServerState};
use crate::tefq_engine::TefqGenerateConfig;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const INDEX_HTML: &str = include_str!("../../ui/index.html");
const INIT_JS: &str = include_str!("../../ui/init.js");
// One script, written as parts: the page keeps all its state in one closure (`initShell`), so ES modules would
// first need that state moved out. shortcut: parts share one scope, split into modules when the state has a home.
const APP_JS: &str = concat!(
    include_str!("../../ui/parts/state.part"),
    include_str!("../../ui/parts/shell.part"),
    include_str!("../../ui/parts/chat.part"),
    include_str!("../../ui/parts/code.part"),
    include_str!("../../ui/parts/drive.part"),
    include_str!("../../ui/parts/models.part"),
    include_str!("../../ui/parts/agents.part"),
    include_str!("../../ui/parts/setup.part"),
    include_str!("../../ui/parts/voice.part"),
    include_str!("../../ui/parts/hud.part"),
    include_str!("../../ui/parts/start.part"),
);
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
Never pretend or claim that you opened an app, saved a file, searched the browser/Chrome, drafted an email, or sent a WhatsApp message unless this conversation explicitly shows the completed action result. \
If the user asks for both an explanation/summary and an action (like sending a message), give the helpful answer/summary first, then state in one short sentence what still needs to be done as a separate action (or ask for approval if needed). \
If you are asked about a file, page, or fact you were not given, or you are not sure, say so in one sentence instead of guessing. \
Never invent what a document says. Finish every answer: a short complete answer is better than a long unfinished one.";
const CONFIDENTIAL_DOWNLOAD: &str = "This file is confidential: you can view it in Maya, but it cannot be downloaded";
const CONFIDENTIAL_EDIT: &str = "This file is confidential: you can view it, but not edit it. An administrator can mark it not confidential";
/// Emotion concepts the agent roles steer (roles.rs); steering is on only if one is verified.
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
    wake: Mutex<Wake>,
    /// `--wake-word`: on for accounts that never chose.
    pub wake_flag: bool,
    /// Guide mode: Maya shows what she would do and does nothing.
    guide: AtomicBool,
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
    /// Offline Lock: while it is on, nothing of Maya's reaches the internet.
    pub(crate) offline: gateway::OfflineLock,
    /// Previews of messages that held a password or key, waiting for "Send Redacted": key → when. Kept
    /// in memory only, for 10 minutes and one use.
    reviews: Mutex<HashMap<String, Instant>>,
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
    /// Why the model in use is slower than it could be (see `LocalModel::card_note`).
    card_note: Mutex<Option<String>>,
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
    /// What F8 points at while it is held anywhere on this computer; taken by the window that listens.
    hold: Option<crate::maya::voice::PointerContext>,
    /// Which hold it is; 0 while F8 is up.
    holding: u64,
    holds: u64,
    /// The windows in which Maya speaks, and since when.
    speaking: std::collections::HashMap<String, Instant>,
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
    if !path.exists() {
        return Vec::new();
    }
    match std::fs::read_to_string(&path).and_then(|s| serde_json::from_str(&s).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))) {
        Ok(v) => v,
        Err(e) => {
            crate::maya::log::error(&format!("pending approvals unreadable: {e}"));
            Vec::new()
        }
    }
}

fn save_pending_approvals(root: &Path, items: &[PendingApproval]) -> Result<(), Refusal> {
    let path = pending_approvals_path(root);
    let data = serde_json::to_string_pretty(items).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    crate::maya::save_file(&path, data).map_err(|e| refuse(Status::Internal, &e.to_string()))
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
        let offline = gateway::OfflineLock::load(&root);
        Ok(Self {
            offline: offline.clone(),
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
            wake: Mutex::default(),
            wake_flag: false,
            guide: AtomicBool::new(false),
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
            reviews: Mutex::default(),
            transport: Arc::new(online::WinHttp::new(offline.clone())),
            fetch: Arc::new(online::WinHttp::new(offline)),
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
            card_note: Mutex::new(None),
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

    /// Changes what the windows are told, and tells them.
    fn tell_windows(&self, change: impl FnOnce(&mut Mics)) {
        if let Ok(mut m) = self.mics.lock() {
            change(&mut m);
            m.version += 1;
        }
        self.mics_changed.notify_all();
    }

    /// F8 is held anywhere on this computer, over `at`; None when it came up.
    pub fn point(&self, at: Option<crate::maya::voice::PointerContext>) {
        self.tell_windows(|m| {
            m.holds += u64::from(at.is_some());
            m.holding = if at.is_some() { m.holds } else { 0 };
            m.hold = at;
        });
    }

    fn mic_view(&self, user_id: &str) -> Value {
        let (on, live, hold) = self.mics.lock().map_or((false, None, 0), |m| (!m.off.contains(user_id), m.live.get(user_id).cloned(), m.holding));
        let (state, window) = live.unwrap_or_else(|| ("idle".into(), String::new()));
        json!({ "offline": self.offline.is_on(), "on": on, "state": if on { state.as_str() } else { "muted" }, "window": window, "halts": self.halts.load(Ordering::SeqCst), "hold": hold, "guide": self.guide.load(Ordering::SeqCst), "wake": self.wake_feed(user_id) })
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
            if let Ok(mut n) = self.card_note.lock() {
                *n = engine.card_note().map(str::to_string);
            }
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
        let Some(h) = host.map(str::trim).filter(|s| !s.is_empty()) else {
            return Err(("403 Forbidden", "Missing Host header"));
        };
        if h.contains('@') {
            return Err(("403 Forbidden", "Unexpected Host header"));
        }
        let hn = host_only(h);
        let ok = hn.eq_ignore_ascii_case("127.0.0.1")
            || hn.eq_ignore_ascii_case("localhost")
            || hn == "::1"
            || configured_host.is_some_and(|ch| hn.eq_ignore_ascii_case(ch));
        if !ok {
            return Err(("403 Forbidden", "Unexpected Host header"));
        }
    }
    let mutating = method.eq_ignore_ascii_case("POST")
        || method.eq_ignore_ascii_case("PUT")
        || method.eq_ignore_ascii_case("PATCH")
        || method.eq_ignore_ascii_case("DELETE");
    if mutating {
        if let Some(orig) = origin {
            if app.origin.as_deref().is_some_and(|o| o.eq_ignore_ascii_case(orig)) {
                return Ok(());
            }
            let Some((scheme, rest)) = orig.split_once("://") else {
                return Err(("403 Forbidden", "Cross-origin POST refused"));
            };
            let rest = rest.trim_end_matches('/');
            if rest.contains('@') {
                return Err(("403 Forbidden", "Cross-origin POST refused"));
            }
            let orig_host = host_only(rest);
            let orig_port = host_port_part(rest);
            let host_port = host.and_then(host_port_part);
            let is_loopback = orig_host.eq_ignore_ascii_case("127.0.0.1")
                || orig_host.eq_ignore_ascii_case("localhost")
                || orig_host == "::1";
            let port_ok = host_port == orig_port;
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
/// The HTTP statuses a route can refuse with. One list, so a refusal can't carry a misspelt line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    BadRequest,
    Unauthorized,
    Forbidden,
    NotFound,
    Conflict,
    Gone,
    UnsupportedMedia,
    TooManyRequests,
    Internal,
    BadGateway,
    Unavailable,
}

impl Status {
    pub(crate) const fn line(self) -> &'static str {
        match self {
            Self::BadRequest => "400 Bad Request",
            Self::Unauthorized => "401 Unauthorized",
            Self::Forbidden => "403 Forbidden",
            Self::NotFound => "404 Not Found",
            Self::Conflict => "409 Conflict",
            Self::Gone => "410 Gone",
            Self::UnsupportedMedia => "415 Unsupported Media Type",
            Self::TooManyRequests => "429 Too Many Requests",
            Self::Internal => "500 Internal Server Error",
            Self::BadGateway => "502 Bad Gateway",
            Self::Unavailable => "503 Service Unavailable",
        }
    }
}

#[derive(Debug)]
pub(crate) struct Refusal {
    pub status: Status,
    pub body: Value,
}

fn refuse(status: Status, msg: &str) -> Refusal {
    Refusal { status, body: json!({ "error": msg }) }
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

/// Whether this `Authorization` header holds a live session.
pub(crate) fn signed_in(app: &AppState, auth: Option<&str>) -> bool {
    authorize(app, auth).is_ok()
}

fn authorize(app: &AppState, auth: Option<&str>) -> Result<Ctx, (&'static str, &'static str)> {
    let token = auth
        .and_then(|v| v.trim().strip_prefix("Bearer "))
        .map(str::trim)
        .ok_or(("401 Unauthorized", "Please sign in"))?;
    let (user_id, kind, name, flagged) = {
        let mut sessions = app.sessions.lock().map_err(|_| ("500 Internal Server Error", "lock poisoned"))?;
        let s = sessions
            .get_mut(token, Instant::now())
            .ok_or(("401 Unauthorized", "Your session ended. Sign in again."))?;
        (s.user_id.clone(), s.kind, s.name.clone(), s.flagged.clone())
    };
    app.sync_accounts_from_disk();
    let still_valid = app
        .accounts
        .lock()
        .ok()
        .and_then(|a| a.by_id(&user_id).map(|acc| acc.kind == kind))
        .unwrap_or(false);
    if !still_valid {
        if let Ok(mut sessions) = app.sessions.lock() {
            sessions.logout(token);
        }
        return Err(("401 Unauthorized", "Your session ended. Sign in again."));
    }
    Ok(Ctx {
        token: token.to_string(),
        user_id: user_id.clone(),
        kind,
        name,
        flagged,
        space: space_dir(&app.root, kind, &user_id),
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
        ("POST", "/api/offline") => set_offline(app, &ctx, body),
        ("POST", "/api/engine/retry-gpu") => retry_gpu(app, engine, &ctx),
        ("GET", "/api/computer") => Ok(setup_view(app, &ctx)),
        ("POST", "/api/computer") => save_setup(app, &ctx, body),
        ("GET", "/api/voice/setup") => Ok(voice_setup_view(app, &ctx)),
        ("POST", "/api/voice/setup") => save_voice_setup(app, &ctx, body),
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
            _ => Err(refuse(Status::NotFound, "No such page")),
        },
        ("POST", _) if p.starts_with("/api/goals/") => match p["/api/goals/".len()..].split('/').collect::<Vec<_>>()[..] {
            [id, "start"] => goals::start(app, &ctx, engine, id, body),
            [id, "cancel"] => goals::cancel(app, &ctx, id),
            [id, "continue"] => goals::secret_continue(app, &ctx, engine, id),
            [id, "steps", step, "held"] => goals::held_answer(app, &ctx, engine, id, step, body),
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
            _ => Err(refuse(Status::NotFound, "No such page")),
        },
        ("DELETE", _) if p.starts_with("/api/plans/") => crate::maya::skills::remove(&ctx.space, &p["/api/plans/".len()..])
            .map(|()| goals::list(app, &ctx))
            .map_err(|e| refuse(Status::NotFound, &e)),
        ("POST", "/api/stop-all") => {
            app.stop_all(Some(&ctx.user_id));
            if app.local_files {
                crate::maya::hud::press_stop();
            }
            Ok(json!({ "ok": true }))
        }
        ("GET", "/api/mic/live") => {
            let window = query(uri, "window").unwrap_or_default();
            let _seat = app.wake_seat(&ctx, &window.chars().take(40).collect::<String>());
            return mic_live(app, &ctx, w);
        }
        ("GET", "/api/wake") => wake_view(app, &ctx),
        ("POST", "/api/wake") => wake_save(app, &ctx, body),
        ("POST", "/api/mic") => mic_report(app, &ctx, body),
        ("POST", "/api/desktop/mode") => desktop_mode(app, body),
        ("GET", "/api/agents") => agents_view(&ctx),
        ("POST", "/api/agents") => agents_add(&ctx, body),
        ("POST", _) if p.starts_with("/api/agents/") && p.ends_with("/run") => {
            let id = &p["/api/agents/".len()..p.len() - "/run".len()];
            agents::run(&ctx.space, id, local_now()).map(|a| json!(a)).map_err(|e| refuse(Status::NotFound, &e))
        }
        ("DELETE", _) if p.starts_with("/api/agents/") => {
            agents::remove(&ctx.space, &p["/api/agents/".len()..]).map_err(|e| refuse(Status::NotFound, &e)).and_then(|()| agents_view(&ctx))
        }
        ("GET", "/api/models") => Ok(model_list(app, engine, &ctx)),
        ("GET", "/api/models/capacity") => Ok(json!(capacity_now(app, engine))),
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
        ("POST", "/api/voice/ready") => voice_ready(app, &ctx),
        ("POST", "/api/dispatch") => dispatch(app, engine, &ctx, body),
        ("POST", "/api/desktop") => desktop_action(app, &ctx, body),
        ("POST", "/api/control/forget") => {
            lock(&app.paused)?.remove(&ctx.token);
            Ok(json!({ "ok": true }))
        }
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
                .map_err(|e| refuse(Status::BadRequest, &e))
                .and_then(|req| grants::forget(&ctx.space, &req.key).map_err(|e| refuse(Status::Internal, &e)))
                .map(|()| json!({ "grants": grants::load(&ctx.space) }))
        }
        ("POST", "/api/control") => return control_run(app, engine, &ctx, body, w),
        ("POST", "/api/jobs") => parse::<JobReq>(body)
            .map_err(|e| refuse(Status::BadRequest, &e))
            .and_then(|req| start_job(app, engine, &ctx, req))
            .map(|id| json!({ "job": id })),
        ("GET", "/api/jobs") => Ok(json!({ "jobs": lock(&app.jobs)?.list(&ctx.user_id) })),
        ("GET", _) if p.starts_with("/api/jobs/") => {
            let id = &p["/api/jobs/".len()..];
            let after = query(uri, "after").and_then(|a| a.parse().ok()).unwrap_or(0);
            lock(&app.jobs)?.events(&ctx.user_id, id, after).ok_or_else(|| refuse(Status::NotFound, "No such job"))
        }
        ("POST", _) if p.starts_with("/api/jobs/") && p.ends_with("/cancel") => {
            let id = &p["/api/jobs/".len()..p.len() - "/cancel".len()];
            if lock(&app.jobs)?.cancel(&ctx.user_id, id) {
                Ok(json!({ "ok": true }))
            } else {
                Err(refuse(Status::NotFound, "No such job"))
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
            hub::messages(&app.org_dir(), &channel, after).map(|m| json!({ "messages": m })).map_err(|e| refuse(Status::BadRequest, &e))
        }
        ("POST", "/api/hub/messages") => hub_post(app, &ctx, body),
        ("GET", "/api/rules") => PolicyService::rules(&app.org_dir())
            .map(|rules| json!({ "rules": rules, "decisions": PolicyService::decisions(&app.org_dir(), 30) }))
            .map_err(|e| refuse(Status::Internal, &e)),
        ("POST", "/api/rules") => rules_save(app, &ctx, body),
        ("GET", "/api/org/terms") => org_terms(app).map(|t| json!({ "terms": t })).map_err(|e| refuse(Status::Internal, &e)),
        ("POST", "/api/org/terms") => terms_save(app, &ctx, body),
        ("GET", "/api/team-status") => team_status(app),
        ("GET", "/api/actions") => Ok(json!({ "actions": read_actions(app, &ctx, 100) })),
        ("POST", "/api/hud") => hud_report(app, body),
        ("POST", "/api/passkey/register/begin") => passkey_register_begin(app, &ctx),
        ("POST", "/api/passkey/register/finish") => passkey_register_finish(app, &ctx, body),
        ("POST", "/api/scrub") => scrub_preview(app, &ctx, body),
        ("GET", "/api/drive") => drive_base(app, &ctx, uri).and_then(|b| {
            let rel = arg(uri, "path");
            let entries = drive::list(&b, &rel).map_err(|e| refuse(Status::BadRequest, &e))?;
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
                let _one = drive::marks_lock();
                if is_team(uri) && drive::confidential(&b, &rel) && !is_admin(app, &ctx) {
                    let msg = if rel.to_ascii_lowercase().ends_with(".pdf") {
                        "Confidential PDFs can be viewed only as extracted text. Ask an administrator to open the original file."
                    } else {
                        "Confidential files can be viewed only by an administrator."
                    };
                    return Err(refuse(Status::Forbidden, msg));
                }
                let ct = preview_content_type(&rel).ok_or_else(|| refuse(Status::UnsupportedMedia, "Preview not available for this file type"))?;
                let bytes = drive::read_bytes(&b, &rel, 20_000_000).map_err(|e| refuse(Status::NotFound, &e))?;
                Ok((ct, bytes))
            });
            return match res {
                Ok((ct, bytes)) => write_bytes_ct(w, ct, &bytes),
                Err(r) => write_json(w, r.status.line(), &r.body),
            };
        }
        ("GET", "/api/drive/raw") => {
            let rel = arg(uri, "path");
            let res = drive_base(app, &ctx, uri).and_then(|b| {
                let _one = drive::marks_lock();
                if is_team(uri) && drive::confidential(&b, &rel) {
                    if !is_admin(app, &ctx) {
                        return Err(refuse(Status::Forbidden, CONFIDENTIAL_DOWNLOAD));
                    }
                    record_confidential_download(app, &ctx, &rel)?;
                }
                drive::read_bytes(&b, &rel, 50_000_000).map_err(|e| refuse(Status::NotFound, &e))
            });
            return match res {
                Ok(bytes) => write_bytes(w, &bytes),
                Err(r) => write_json(w, r.status.line(), &r.body),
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
            let hide_conf = is_team(uri) && !is_admin(app, &ctx);
            drive::list_trash(&b)
                .map(|items| {
                    let filtered: Vec<_> = items
                        .into_iter()
                        .filter(|e| !hide_conf || (!e.confidential && !drive::trash_has_confidential(&b, &e.id)))
                        .collect();
                    json!({ "items": filtered })
                })
                .map_err(|e| refuse(Status::Internal, &e))
        }),
        ("POST", "/api/drive/move") => drive_base(app, &ctx, uri).and_then(|b| {
            #[derive(Deserialize)]
            struct MoveReq {
                from: String,
                to: String,
            }
            let req: MoveReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
            if is_team(uri) && !is_admin(app, &ctx) {
                let _one = drive::marks_lock();
                if drive::confidential(&b, &req.from) {
                    return Err(refuse(Status::Forbidden, "Only an administrator can rename or move confidential files"));
                }
                if drive::resolve(&b, &req.from).is_ok_and(|p| p.is_dir()) && drive::contains_confidential(&b, &req.from) {
                    return Err(refuse(Status::Forbidden, "This folder holds confidential files. Ask an administrator to move it."));
                }
            }
            not_held(app, &b, &req.from)?;
            drive::move_item(&b, &req.from, &req.to).map_err(|e| refuse(Status::BadRequest, &e))?;
            log_change(app, &ctx, is_team(uri), &format!("moved {} to {}", req.from, req.to));
            Ok(json!({ "ok": true }))
        }),
        ("POST", "/api/drive/restore") => drive_base(app, &ctx, uri).and_then(|b| {
            #[derive(Deserialize)]
            struct RestoreReq {
                id: String,
            }
            let req: RestoreReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
            if is_team(uri) && !is_admin(app, &ctx) {
                let _one = drive::marks_lock();
                if drive::trash_has_confidential(&b, &req.id) {
                    return Err(refuse(Status::Forbidden, "Only an administrator can restore confidential files"));
                }
            }
            let path = drive::restore_from_trash(&b, &req.id).map_err(|e| refuse(Status::BadRequest, &e))?;
            log_change(app, &ctx, is_team(uri), &format!("restored {path}"));
            Ok(json!({ "path": path }))
        }),
        ("POST", "/api/drive/upload") => drive_base(app, &ctx, uri).and_then(|b| {
            let dir = arg(uri, "path");
            let name = drive::save(&b, &dir, &arg(uri, "name"), body).map_err(|e| refuse(Status::BadRequest, &e))?;
            log_change(app, &ctx, is_team(uri), &format!("added {}", format!("{dir}/{name}").trim_start_matches('/')));
            Ok(json!({ "name": name }))
        }),
        ("POST", "/api/drive/folder") => drive_base(app, &ctx, uri).and_then(|b| {
            let (dir, name) = (arg(uri, "path"), arg(uri, "name"));
            drive::mkdir(&b, &dir, &name).map_err(|e| refuse(Status::BadRequest, &e))?;
            log_change(app, &ctx, is_team(uri), &format!("made the folder {}", format!("{dir}/{name}").trim_start_matches('/')));
            Ok(json!({ "ok": true }))
        }),
        ("POST", "/api/drive/trash") => drive_base(app, &ctx, uri).and_then(|b| {
            let rel = arg(uri, "path");
            if is_team(uri) && !is_admin(app, &ctx) {
                let _one = drive::marks_lock();
                if drive::confidential(&b, &rel) {
                    return Err(refuse(Status::Forbidden, "Only an administrator can delete confidential files"));
                }
                if drive::resolve(&b, &rel).is_ok_and(|p| p.is_dir()) && drive::contains_confidential(&b, &rel) {
                    return Err(refuse(Status::Forbidden, "This folder holds confidential files. Ask an administrator to delete it."));
                }
            }
            not_held(app, &b, &rel)?;
            drive::trash(&b, &rel).map_err(|e| refuse(Status::BadRequest, &e))?;
            log_change(app, &ctx, is_team(uri), &format!("moved {rel} to the trash"));
            Ok(json!({ "ok": true }))
        }),
        ("POST", "/api/drive/flag") => drive_base(app, &ctx, uri).and_then(|b| {
            if !is_team(uri) || !is_admin(app, &ctx) {
                return Err(refuse(Status::Forbidden, "Only an office administrator can change what is confidential"));
            }
            mark(app, &ctx, &b, &arg(uri, "path"), arg(uri, "confidential") != "false")
        }),
        ("GET", "/api/project/tree") => project_base(app, &ctx, &arg(uri, "root")).map(|b| json!({ "files": drive::tree(&b, 500) })),
        ("GET", "/api/project/file") => project_base(app, &ctx, &arg(uri, "root")).and_then(|b| {
            let rel = arg(uri, "path");
            if arg(uri, "root") == "drive:team" && drive::confidential(&b, &rel) && !is_admin(app, &ctx) {
                return Err(refuse(Status::Forbidden, "Confidential files can't be opened in Code"));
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
                Err(refuse(Status::BadRequest, "Search for 2-100 characters"))
            } else {
                let root = arg(uri, "root");
                let hide_conf = root == "drive:team" && !is_admin(app, &ctx);
                project_base(app, &ctx, &root).map(|b| {
                    let hits: Vec<_> = drive::search(&b, &q, 400)
                        .into_iter()
                        .filter(|h| !hide_conf || !drive::confidential(&b, &h.path))
                        .take(200)
                        .collect();
                    json!({ "hits": hits })
                })
            }
        }
        ("POST", "/api/project/run") => project_run(app, &ctx, body),
        _ => Err(refuse(Status::NotFound, "Not found")),
    };
    respond(w, res)
}

fn respond<W: Write>(w: &mut W, res: Result<Value, Refusal>) -> Result<(), String> {
    match res {
        Ok(v) => write_json(w, "200 OK", &v),
        Err(r) => write_json(w, r.status.line(), &r.body),
    }
}

fn is_admin(app: &AppState, ctx: &Ctx) -> bool {
    app.sync_accounts_from_disk();
    ctx.kind == AccountKind::Office && app.accounts.lock().ok().and_then(|a| a.by_id(&ctx.user_id).map(|acc| acc.admin)).unwrap_or(false)
}

fn is_team(uri: &str) -> bool {
    arg(uri, "area") == "team"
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

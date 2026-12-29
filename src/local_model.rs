//! The model in use, whichever engine runs it: Maya's own (converted packs), or llama.cpp for a
//! folder of `.gguf` files. llama.cpp runs as a child program that listens only on this computer,
//! wants a key that only Maya knows, and ends when Maya ends.

use crate::maya::crypto::{hex, random_bytes};
use crate::server::{format_chat_prompt, OpenAiChatMessage};
use crate::tefq_engine::{MmPrompt, SteeringDelta, TefqGenerateConfig, TefqGenerateResult, TefqMoeEngine, TefqTelemetry, PROMPT_TOO_LONG};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::RwLock;
use std::time::{Duration, Instant};

pub type OnText<'a> = Option<&'a mut dyn FnMut(&str) -> bool>;

/// Pictures and sound for one answer, in the form the engine in use needs.
pub enum Seen {
    /// Read by the Qwen3-Omni encoders, for Maya's own engine.
    Rows(MmPrompt),
    /// As they came, for llama.cpp, which reads them itself. `turns` replaces the messages.
    Files { turns: Vec<(String, String)>, images: Vec<Vec<u8>>, audio: Vec<Vec<u8>> },
}

const MODEL_CHANGED: &str = "The model was changed while the picture was being read";

pub trait LocalModel: Send {
    fn model_type(&self) -> &str;
    /// Why answers come from the processor; `None` when the graphics card is used.
    fn gpu_error(&self) -> Option<&str>;
    /// Why this model answers slower than it could, when a part of it did not fit on the card.
    fn card_note(&self) -> Option<&str> {
        None
    }
    fn context_len(&self) -> usize;
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String>;
    /// Refuses a model whose answers would be noise.
    fn check(&mut self) -> Result<(), String>;
    /// `on_text` gets each new piece, and "" now and then while there is none; `false` stops.
    fn chat(&mut self, msgs: &[OpenAiChatMessage], seen: Option<&Seen>, cfg: &TefqGenerateConfig, on_text: OnText) -> Result<TefqGenerateResult, String>;
}

impl LocalModel for TefqMoeEngine {
    fn model_type(&self) -> &str {
        &self.manifest.model_type
    }
    fn gpu_error(&self) -> Option<&str> {
        self.gpu_error.as_deref()
    }
    fn context_len(&self) -> usize {
        TefqMoeEngine::context_len(self)
    }
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
        TefqMoeEngine::set_steering(self, steering)
    }
    fn check(&mut self) -> Result<(), String> {
        crate::maya::models::health(self).map(drop)
    }
    fn chat(&mut self, msgs: &[OpenAiChatMessage], seen: Option<&Seen>, cfg: &TefqGenerateConfig, on_text: OnText) -> Result<TefqGenerateResult, String> {
        match seen {
            None => {
                let prompt = format_chat_prompt(msgs, &self.manifest.model_type);
                self.generate_streaming(&prompt, cfg, on_text)
            }
            Some(Seen::Rows(mm)) => self.generate_multimodal(mm, cfg, on_text),
            Some(Seen::Files { .. }) => Err(MODEL_CHANGED.into()),
        }
    }
}

/// A model that leaves the speed of each long enough answer behind.
pub struct Timed {
    pub inner: Box<dyn LocalModel>,
    pub dir: PathBuf,
    pub speeds: std::sync::Arc<std::sync::Mutex<crate::maya::models::Speeds>>,
}

impl LocalModel for Timed {
    fn model_type(&self) -> &str {
        self.inner.model_type()
    }
    fn gpu_error(&self) -> Option<&str> {
        self.inner.gpu_error()
    }
    fn card_note(&self) -> Option<&str> {
        self.inner.card_note()
    }
    fn context_len(&self) -> usize {
        self.inner.context_len()
    }
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
        self.inner.set_steering(steering)
    }
    fn check(&mut self) -> Result<(), String> {
        self.inner.check()
    }
    fn chat(&mut self, msgs: &[OpenAiChatMessage], seen: Option<&Seen>, cfg: &TefqGenerateConfig, on_text: OnText) -> Result<TefqGenerateResult, String> {
        let r = self.inner.chat(msgs, seen, cfg, on_text)?;
        if let Ok(mut s) = self.speeds.lock() {
            s.note(&self.dir, r.generated_count, r.telemetry.decode_tok_per_sec);
        }
        Ok(r)
    }
}

pub fn load(dir: &Path, opts: &crate::tefq_engine::TefqLoadOptions) -> Result<Box<dyn LocalModel>, String> {
    match Gguf::find(dir) {
        Some(files) if !TefqMoeEngine::is_tefq_pack_dir(dir) => Ok(Box::new(LlamaServer::start(&files, opts.force_cpu)?)),
        _ => Ok(Box::new(TefqMoeEngine::load(dir, opts.clone())?)),
    }
}

// ---------- the files ----------

/// One llama.cpp model: its file (the first, if it has parts) and its picture reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gguf {
    pub model: PathBuf,
    pub reader: Option<PathBuf>,
    /// All parts of the model and the reader.
    pub bytes: u64,
}

impl Gguf {
    /// The model in `dir`: the first `.gguf` by name. `None` if there is none, or a part is missing.
    pub fn find(dir: &Path) -> Option<Self> {
        let mut files: Vec<(String, PathBuf, u64)> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                let size = e.metadata().ok().filter(std::fs::Metadata::is_file)?.len();
                name.ends_with(".gguf").then(|| (name, e.path(), size))
            })
            .collect();
        files.sort();
        let (readers, models): (Vec<_>, Vec<_>) = files.into_iter().partition(|(n, ..)| n.starts_with("mmproj"));
        let (name, model, size) = models.first()?.clone();
        let mut bytes = size;
        if let Some((stem, count)) = name.strip_suffix(".gguf").and_then(|n| n.rsplit_once("-of-")).and_then(|(n, c)| Some((n.strip_suffix("-00001")?, c))) {
            let part = |i: usize| models.iter().find(|(n, ..)| *n == format!("{stem}-{i:05}-of-{count}.gguf"));
            bytes = (1..=count.parse().ok()?).map(|i| part(i).map(|p| p.2)).sum::<Option<u64>>()?;
        }
        let reader = readers.into_iter().next();
        bytes += reader.as_ref().map_or(0, |r| r.2);
        Some(Self { model, reader: reader.map(|r| r.1), bytes })
    }
}

/// Whether the model in `dir` runs in llama.cpp and can take pictures there.
pub fn reads_pictures(dir: &Path) -> bool {
    !TefqMoeEngine::is_tefq_pack_dir(dir) && Gguf::find(dir).is_some_and(|g| g.reader.is_some())
}

// ---------- the program ----------

/// Chosen on the setup page. It decides which program Maya runs, so it is never looked for near a model.
static PROGRAM: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn set_program(path: Option<PathBuf>) {
    *PROGRAM.write().unwrap_or_else(std::sync::PoisonError::into_inner) = path;
}

pub fn program() -> Option<PathBuf> {
    PROGRAM.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone().filter(|p| p.is_file())
}

pub const NO_PROGRAM: &str = "This model runs in llama.cpp. Choose the file llama-server.exe in Settings, under This computer, then try again";
/// A big model is read from disk at the start, and Windows checks new files first.
const START_LIMIT: Duration = Duration::from_secs(600);
/// One test token must come within this long.
const PROBE_LIMIT: Duration = Duration::from_secs(120);
/// How long an answer may show no sign of life before the caller is asked whether to go on.
const TICK: Duration = Duration::from_millis(500);

/// Closing the last handle ends every program in the job, so a Maya that is killed or crashes
/// leaves no model behind on the graphics card.
#[cfg(windows)]
pub(crate) struct Job(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: a job handle may be used and closed from any thread.
#[cfg(windows)]
unsafe impl Send for Job {}

#[cfg(windows)]
impl Job {
    /// `most`: how much memory, in bytes, the program and what it starts may use together.
    pub(crate) fn holding(child: &Child, most: Option<usize>) -> Result<Self, String> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        let failed = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
        // SAFETY: null attributes and name are allowed; the handle is checked and owned by `Job`.
        let job = Self(unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) });
        if job.0.is_null() {
            return Err(failed("no job for the program"));
        }
        // SAFETY: the structure is plain data, and its true size is passed.
        let ok = unsafe {
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if let Some(most) = most {
                info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
                info.JobMemoryLimit = most;
            }
            SetInformationJobObject(job.0, JobObjectExtendedLimitInformation, std::ptr::from_ref(&info).cast(), std::mem::size_of_val(&info) as u32) != 0
                && AssignProcessToJobObject(job.0, child.as_raw_handle()) != 0
        };
        if ok { Ok(job) } else { Err(failed("the program could not be tied to Maya")) }
    }
}

#[cfg(windows)]
impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and closed once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

/// Stops the program when dropped, also while it is still starting.
struct Running {
    child: Child,
    #[cfg(windows)]
    _job: Option<Job>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct LlamaServer {
    run: Running,
    /// After `run`: the place is free only when the program has ended.
    slot: Option<Slot>,
    port: u16,
    key: String,
    context: usize,
    gpu_error: Option<String>,
    card_note: Option<String>,
    log: PathBuf,
    source: Option<(Gguf, bool)>,
    /// Bigger than the card and the memory together: one token can take minutes, so only /health is asked.
    too_big_to_probe: bool,
}

/// Leaves a gigabyte for the screen and the chat's memory.
fn on_card(bytes: u64, vram: u64, force_cpu: bool) -> bool {
    !force_cpu && bytes + (1 << 30) < vram
}

/// How much text a model reads at once: less when it doesn't fit on the card.
fn context_for(on_card: bool) -> usize {
    if on_card { 16_384 } else { 8_192 }
}

/// Everything llama.cpp is started with, except the port, the key and the files.
fn launch_args(context: usize, bytes: u64, vram: u64, force_cpu: bool, has_reader: bool) -> Vec<String> {
    let on_card = on_card(bytes, vram, force_cpu);
    let context = context.to_string();
    let mut args = vec!["-c", &context, "-np", "1", "--cache-ram", "0", "--offline", "--no-ui", "--reasoning-budget", "0"];
    if has_reader {
        // Qwen's own advice is at least 1,024 per picture; a model read from disk would need minutes for that.
        let (least, most) = if on_card { ("1024", "2048") } else { ("256", "1024") };
        args.extend(["--image-min-tokens", least, "--image-max-tokens", most]);
    }
    if force_cpu {
        args.extend(["-ngl", "0", "--no-mmproj-offload"]);
    } else {
        // llama.cpp chooses what goes on the card; this leaves 1.5 GB for the screen and Maya's own work.
        args.extend(["--fit-target", "1536"]);
    }
    args.into_iter().map(str::to_string).collect()
}

/// Everything `files` is started with, except the port, the key and the paths. `tuned`: with the newer flags.
fn all_args(files: &Gguf, vram: u64, force_cpu: bool, tuned: bool) -> Vec<String> {
    let on_card = on_card(files.bytes, vram, force_cpu);
    let mut args = launch_args(context_of(files, on_card), files.bytes, vram, force_cpu, files.reader.is_some());
    args.extend(own_args(files).iter().map(|a| a.to_string()));
    args.extend(tuned_args(files, on_card && tuned).into_iter().map(str::to_string));
    args
}

/// The big model's chat memory is small enough for 16K although the model itself is not on the card.
fn context_of(files: &Gguf, on_card: bool) -> usize {
    context_for(on_card || is_system2(files))
}

/// Starts the message about too little memory, so the page can show it as it is.
pub const LOW_MEMORY: &str = "Not enough free memory for this model";

/// 10.5 GB: with less, Windows starts to page while System 2 answers.
const SYSTEM2_MEMORY: u64 = 21 << 29;

fn enough_memory(files: &Gguf, free: u64) -> Result<(), String> {
    if !is_system2(files) || free >= SYSTEM2_MEMORY {
        return Ok(());
    }
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(format!("{LOW_MEMORY}: {:.1} GB is free and it needs {:.1} GB. Close programs you don't need, such as the browser, and try again.", gb(free), gb(SYSTEM2_MEMORY)))
}

/// Free memory and free card memory, once neither rises any more: Windows takes a moment to give back what
/// the model before this one held.
fn settled(mut look: impl FnMut() -> (u64, u64), pause: Duration) -> (u64, u64) {
    const SAME: u64 = 64 << 20;
    let mut last = look();
    for _ in 0..20 {
        std::thread::sleep(pause);
        let now = look();
        if now.0 <= last.0 + SAME && now.1 <= last.1 + SAME {
            return now;
        }
        last = now;
    }
    last
}

fn free_now() -> (u64, u64) {
    #[cfg(windows)]
    let card = sri_hal::windows_hal::card_free_for_all().unwrap_or(0);
    #[cfg(not(windows))]
    let card = 0;
    (crate::doctor::DoctorEngine::probe_system_ram().1 as u64, card)
}

/// The one llama.cpp model this program may run: 0 none, 1 any model, 2 System 2.
static RUNNING: AtomicU8 = AtomicU8::new(0);

/// Whether System 2 is in memory now, so that other heavy work should stay small.
pub fn system2_runs() -> bool {
    RUNNING.load(Ordering::SeqCst) == 2
}

/// Held as long as a model's program lives. The queue already gives models their turn; this makes two at once
/// impossible whichever way a model is started.
struct Slot(&'static AtomicU8);

impl Slot {
    fn take(place: &'static AtomicU8, system2: bool) -> Result<Self, String> {
        match place.compare_exchange(0, if system2 { 2 } else { 1 }, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => Ok(Self(place)),
            Err(_) => Err("Another model is still in memory, and this computer has room for one".into()),
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.store(0, Ordering::SeqCst);
    }
}

/// Inkling 2 Mini, the big model with experts that runs partly on the card and partly in memory.
/// shortcut: by file name, like `is_qwen_9b`.
fn is_system2(files: &Gguf) -> bool {
    files.model.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().starts_with("inkling-2-mini"))
}

/// Whether the big model, System 2, is in this folder.
pub fn holds_system2(dir: &Path) -> bool {
    Gguf::find(dir).is_some_and(|files| is_system2(&files))
}

fn is_qwen_9b(files: &Gguf) -> bool {
    files.model.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().starts_with("qwen3.5-9b"))
}

/// What one model is started with besides `launch_args`. The picture reader of Qwen3.5-9B would push a quarter
/// of the model off an 8 GB card: with it on the processor, text comes 2.6 times as fast (docs/PARETO.md).
/// shortcut: by file name, ask the card's size when a bigger card has room for both.
fn own_args(files: &Gguf) -> &'static [&'static str] {
    if is_system2(files) {
        // Small steps through the prompt keep the table of positions small.
        &["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "auto", "-ub", "64", "--no-mmproj-offload"]
    } else if files.reader.is_some() && is_qwen_9b(files) {
        &["--no-mmproj-offload"]
    } else {
        &[]
    }
}

/// Flags that need a recent llama.cpp, for a model that belongs on the card.
/// Mapped, Windows keeps the whole file in memory although the card has it: 0.6 GB stayed free of 16, now 5.
/// The smaller chat memory puts the last layer of Qwen3.5-9B on the card too, with the same accuracy (docs/PARETO.md).
fn tuned_args(files: &Gguf, on_card: bool) -> Vec<&'static str> {
    if !on_card {
        return Vec::new();
    }
    // Log level 4 is where llama.cpp says how many layers are on the card. It holds no words of the chat.
    let mut args = vec!["--load-mode", "none", "-lv", "4"];
    if is_qwen_9b(files) {
        args.extend(["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "auto"]);
    }
    args
}

/// Says when part of a model that belongs on the card had to stay in memory. `log` is what llama.cpp wrote.
fn spill_note(log: &str) -> Option<String> {
    let (on, all) = log.lines().rev().find_map(|l| l.split_once("offloaded ")?.1.split_once(" layers to GPU")?.0.split_once('/'))?;
    let (on, all): (u32, u32) = (on.parse().ok()?, all.parse().ok()?);
    (on < all).then(|| format!("Only {on} of {all} layers of this model fit on the graphics card, so it answers slower. Close programs that use the card, then free the model's memory: the next question loads it again."))
}

/// How many bytes of the model in `dir` have to be on the card for it to be fast.
pub fn card_bytes(dir: &Path, bytes: u64) -> u64 {
    let reader = Gguf::find(dir).filter(|g| !TefqMoeEngine::is_tefq_pack_dir(dir) && !own_args(g).is_empty()).and_then(|g| g.reader);
    bytes.saturating_sub(reader.and_then(|r| r.metadata().ok()).map_or(0, |m| m.len()))
}

/// A log stays behind when Maya is stopped the hard way. After a day without a new line nobody
/// needs it: it only explains a start that failed.
fn clear_old_logs(dir: &Path) {
    let day = Duration::from_secs(86_400);
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let old = || e.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.elapsed().ok()).is_some_and(|d| d > day);
        if name.starts_with("maya-llama-") && name.ends_with(".log") && old() {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

impl LlamaServer {
    fn start(files: &Gguf, force_cpu: bool) -> Result<Self, String> {
        match Self::start_with(files, force_cpu, true) {
            // An older llama.cpp doesn't know the newer flags.
            Err(e) if e.contains("invalid argument") => Self::start_with(files, force_cpu, false),
            r => r,
        }
    }

    fn start_with(files: &Gguf, force_cpu: bool, tuned: bool) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static LOG_SEQ: AtomicU64 = AtomicU64::new(0);
        let program = program().ok_or(NO_PROGRAM)?;
        let slot = Slot::take(&RUNNING, is_system2(files))?;
        let (free, card) = settled(free_now, Duration::from_millis(250));
        crate::maya::log::note(&format!("before the model starts: {:.1} GB of memory and {:.1} GB of the card are free", free as f64 / (1u64 << 30) as f64, card as f64 / (1u64 << 30) as f64));
        enough_memory(files, free)?;
        let memory = crate::doctor::DoctorEngine::probe().memory;
        let vram = memory.total_vram_bytes as u64;
        let too_big_to_probe = files.bytes > vram + memory.total_ram_bytes as u64;
        let on_card = on_card(files.bytes, vram, force_cpu);
        let context = context_of(files, on_card);
        // The port is free now and taken again at once; if another program is quicker, the start fails.
        let port = TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let key = hex(&random_bytes(16)?);
        let seq = LOG_SEQ.fetch_add(1, Ordering::Relaxed);
        clear_old_logs(&std::env::temp_dir());
        let log = std::env::temp_dir().join(format!("maya-llama-{}-{seq}.log", std::process::id()));
        let out = std::fs::File::create(&log).map_err(|e| format!("no log for llama.cpp: {e}"))?;
        let mut cmd = Command::new(&program);
        cmd.arg("-m").arg(&files.model);
        if let Some(r) = &files.reader {
            cmd.arg("-mm").arg(r);
        }
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()]).args(all_args(files, vram, force_cpu, tuned));
        // The key goes in the environment: command lines can be read by other programs.
        cmd.env("LLAMA_API_KEY", &key).stdin(Stdio::null()).stdout(Stdio::null()).stderr(out);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
        }
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_file(&log);
                return Err(format!("llama.cpp could not be started: {e}"));
            }
        };
        #[cfg(windows)]
        let run = {
            let mut run = Running { child, _job: None };
            run._job = Some(Job::holding(&run.child, None)?);
            run
        };
        #[cfg(not(windows))]
        let run = Running { child };
        let gpu_error = if force_cpu { Some(crate::tefq_engine::STARTED_WITH_CPU.to_string()) } else { None };
        let mut s = Self { run, slot: Some(slot), port, key, context, gpu_error, card_note: None, log, source: Some((files.clone(), force_cpu)), too_big_to_probe };
        let began = Instant::now();
        while !s.ready() {
            if s.run.child.try_wait().map_err(|e| e.to_string())?.is_some() {
                let err = format!("llama.cpp could not load the model: {}", s.last_error());
                let _ = std::fs::remove_file(&s.log);
                return Err(err);
            }
            if began.elapsed() > START_LIMIT {
                let _ = std::fs::remove_file(&s.log);
                return Err("llama.cpp took too long to load the model".into());
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        // A model bigger than the card is expected to use the memory: the Models page says so already.
        s.card_note = spill_note(&s.log_text()).filter(|_| on_card);
        if let Some(note) = &s.card_note {
            crate::maya::log::note(note);
        }
        Ok(s)
    }

    fn log_text(&self) -> String {
        std::fs::read(&self.log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default()
    }

    fn last_error(&self) -> String {
        let text = self.log_text();
        text.lines().rev().find(|l| l.contains("error") || l.contains("failed")).unwrap_or("no reason given").trim().to_string()
    }

    fn connect(&self, method: &str, path: &str, body: &str) -> Result<TcpStream, String> {
        let gone = |e: std::io::Error| format!("llama.cpp doesn't answer: {e}");
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).map_err(gone)?;
        write!(
            s,
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.key,
            body.len()
        )
        .map_err(gone)?;
        Ok(s)
    }

    fn check_within(&mut self, limit: Duration) -> Result<(), String> {
        if self.run.child.try_wait().is_ok_and(|s| s.is_some()) {
            return Err(format!("llama.cpp has stopped: {}", self.last_error()));
        }
        if !self.ready() {
            return Err("llama.cpp is not ready: /health does not say 200".into());
        }
        if self.too_big_to_probe {
            return Ok(());
        }
        let body = serde_json::json!({ "messages": [{ "role": "user", "content": "Hi" }], "max_tokens": 1, "stream": false }).to_string();
        let s = self.connect("POST", "/v1/chat/completions", &body)?;
        let _ = s.set_read_timeout(Some(limit));
        let (status, _) = read_head(&mut BufReader::new(s)).map_err(|e| format!("llama.cpp gave no token within {} s: {e}", limit.as_secs()))?;
        if status == 200 { Ok(()) } else { Err(format!("llama.cpp answered {status} to a test question")) }
    }

    fn ready(&self) -> bool {
        let Ok(s) = self.connect("GET", "/health", "") else { return false };
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        read_head(&mut BufReader::new(s)).is_ok_and(|(status, _)| status == 200)
    }

    fn revive(&mut self) -> Result<(), String> {
        if !self.run.child.try_wait().is_ok_and(|s| s.is_some()) {
            return Ok(());
        }
        let Some((files, force_cpu)) = self.source.clone() else {
            return Ok(());
        };
        crate::maya::log::error(&format!("llama.cpp stopped ({}); restarting", self.last_error()));
        // Its program has ended, so its place is free for the new one.
        self.slot = None;
        *self = Self::start(&files, force_cpu)?;
        Ok(())
    }
}

/// The status, and whether the body comes in chunks.
fn read_head(r: &mut impl BufRead) -> Result<(u16, bool), String> {
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    let status = line.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or("llama.cpp sent no answer")?;
    let mut chunked = false;
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 || line.trim().is_empty() {
            return Ok((status, chunked));
        }
        let l = line.to_ascii_lowercase();
        chunked |= l.starts_with("transfer-encoding:") && l.contains("chunked");
    }
}

/// The body of a chunked answer.
struct Chunks<R> {
    inner: R,
    left: usize,
}

impl<R: BufRead> Read for Chunks<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.left == 0 {
            let mut size = String::new();
            // The line end after the chunk before this one comes first.
            while size.trim().is_empty() {
                size.clear();
                if self.inner.read_line(&mut size)? == 0 {
                    return Ok(0);
                }
            }
            let size = size.split(';').next().unwrap_or("").trim();
            self.left = usize::from_str_radix(size, 16).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            if self.left == 0 {
                return Ok(0);
            }
        }
        let n = buf.len().min(self.left);
        let n = self.inner.read(&mut buf[..n])?;
        self.left -= n;
        Ok(n)
    }
}

/// Reads the whole answer on its own thread, sending each event as it comes.
fn read_events(stream: TcpStream, tx: &std::sync::mpsc::Sender<Result<Value, String>>) -> Result<(), String> {
    let mut r = BufReader::new(stream);
    let (status, chunked) = read_head(&mut r)?;
    let body: Box<dyn Read> = if chunked { Box::new(Chunks { inner: r, left: 0 }) } else { Box::new(r) };
    let mut body = BufReader::new(body);
    if status != 200 {
        let mut text = String::new();
        let _ = body.take(64 * 1024).read_to_string(&mut text);
        let v: Value = serde_json::from_str(&text).unwrap_or_default();
        let e = &v["error"];
        return Err(match e["type"].as_str() {
            Some("exceed_context_size_error") => format!("{PROMPT_TOO_LONG}: {} tokens, and the model reads at most {} including its answer", e["n_prompt_tokens"], e["n_ctx"]),
            _ => format!("llama.cpp refused ({status}): {}", e["message"].as_str().unwrap_or("no reason given")),
        });
    }
    let mut line = String::new();
    loop {
        line.clear();
        // A program that crashes resets the connection instead of closing it.
        match body.read_line(&mut line) {
            Ok(0) => return Err("llama.cpp stopped in the middle of an answer".into()),
            Err(e) => return Err(format!("llama.cpp stopped in the middle of an answer: {e}")),
            Ok(_) => {}
        }
        let Some(data) = line.trim().strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            return Ok(());
        }
        let v = serde_json::from_str(data).map_err(|e| format!("bad answer from llama.cpp: {e}"))?;
        if tx.send(Ok(v)).is_err() {
            return Ok(());
        }
    }
}

/// Messages in a row from one side become one: some models' templates (Gemma, Mistral) refuse a chat
/// where a question was left without an answer, and would then refuse every question after it.
fn in_turns<'a>(msgs: impl Iterator<Item = (&'a str, &'a str)>) -> Vec<Value> {
    let mut out: Vec<(&str, String)> = Vec::new();
    for (role, content) in msgs {
        match out.last_mut() {
            Some((r, text)) if *r == role => {
                text.push_str("\n\n");
                text.push_str(content);
            }
            _ => out.push((role, content.to_string())),
        }
    }
    out.into_iter().map(|(role, content)| json!({ "role": role, "content": content })).collect()
}

fn request(msgs: &[OpenAiChatMessage], seen: Option<&Seen>, cfg: &TefqGenerateConfig) -> Result<Value, String> {
    let messages: Vec<Value> = match seen {
        None => in_turns(msgs.iter().map(|m| (m.role.as_str(), m.content.as_str()))),
        Some(Seen::Files { turns, images, audio }) => {
            let mut all = in_turns(turns.iter().map(|(r, c)| (r.as_str(), c.as_str())));
            let last = all.last_mut().ok_or("no message")?;
            let b64 = crate::maya::omni::base64_std::encode;
            let mut parts: Vec<Value> = images.iter().map(|i| json!({ "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", b64(i)) } })).collect();
            parts.extend(audio.iter().map(|a| json!({ "type": "input_audio", "input_audio": { "data": b64(a), "format": "wav" } })));
            parts.push(json!({ "type": "text", "text": last["content"] }));
            last["content"] = json!(parts);
            all
        }
        Some(Seen::Rows(_)) => return Err(MODEL_CHANGED.into()),
    };
    Ok(json!({
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "temperature": if cfg.greedy { 0.0 } else { cfg.temperature },
        "seed": cfg.seed,
        "stream": true,
        "timings_per_token": true,
        // Thinking first would cost minutes on a model read from disk. Templates use either name.
        "chat_template_kwargs": { "enable_thinking": false, "thinking": false },
    }))
}

impl LocalModel for LlamaServer {
    fn model_type(&self) -> &str {
        "gguf"
    }
    fn gpu_error(&self) -> Option<&str> {
        self.gpu_error.as_deref()
    }
    fn card_note(&self) -> Option<&str> {
        self.card_note.as_deref()
    }
    fn context_len(&self) -> usize {
        self.context
    }
    /// Emotion vectors need Maya's own engine. Clearing them is always fine.
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
        if steering.is_empty() { Ok(()) } else { Err("steering works only with converted models".into()) }
    }
    /// `/health`, then one real token, so a server that is up but can't answer is found now and not in the first chat.
    fn check(&mut self) -> Result<(), String> {
        self.check_within(PROBE_LIMIT)
    }

    fn chat(&mut self, msgs: &[OpenAiChatMessage], seen: Option<&Seen>, cfg: &TefqGenerateConfig, mut on_text: OnText) -> Result<TefqGenerateResult, String> {
        self.revive()?;
        let stream = self.connect("POST", "/v1/chat/completions", &request(msgs, seen, cfg)?.to_string())?;
        let closer = stream.try_clone().map_err(|e| e.to_string())?;
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            if let Err(e) = read_events(stream, &tx) {
                let _ = tx.send(Err(e));
            }
        });
        let mut keep = |piece: &str| on_text.as_mut().is_none_or(|f| f(piece));
        let (mut text, mut timings, mut stopped) = (String::new(), Value::Null, false);
        loop {
            let piece = match rx.recv_timeout(TICK) {
                Ok(v) => {
                    let v = v?;
                    if v["timings"].is_object() {
                        timings = v["timings"].clone();
                    }
                    if let Some(e) = v["error"]["message"].as_str() {
                        return Err(format!("llama.cpp: {e}"));
                    }
                    v["choices"][0]["delta"]["content"].as_str().unwrap_or_default().to_string()
                }
                Err(RecvTimeoutError::Timeout) => String::new(),
                Err(RecvTimeoutError::Disconnected) => break,
            };
            text.push_str(&piece);
            if !keep(&piece) {
                // Closing the connection makes llama.cpp stop working on the answer.
                let _ = closer.shutdown(Shutdown::Both);
                stopped = true;
                break;
            }
        }
        if stopped && text.is_empty() {
            return Err("Generation cancelled by client".into());
        }
        let num = |k: &str| timings[k].as_f64().unwrap_or(0.0);
        let (read, reused) = (num("prompt_n") as usize, num("cache_n") as usize);
        let written = num("predicted_n") as usize;
        Ok(TefqGenerateResult {
            text,
            tokens: Vec::new(),
            generated_count: written,
            telemetry: TefqTelemetry {
                mode: "llama.cpp".into(),
                prefill_tokens: read + reused,
                prefill_tok_per_sec: num("prompt_per_second"),
                reused_tokens: reused,
                decode_tokens: written,
                decode_tok_per_sec: num("predicted_per_second"),
                ..TefqTelemetry::default()
            },
        })
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.run.child.kill();
        let _ = self.run.child.wait();
        let _ = std::fs::remove_file(&self.log);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_gguf_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_a_folder_counts_only_when_every_part_is_there() {
        let d = temp("parts");
        assert_eq!(Gguf::find(&d), None);
        for (n, size) in [("Big-00001-of-00002.gguf", 10), ("Big-00001-of-00002.gguf.bak", 10), ("Other.gguf", 500), ("mmproj-Big.gguf", 3)] {
            std::fs::write(d.join(n), vec![0; size]).unwrap();
        }
        assert_eq!(Gguf::find(&d), None, "part 2 is still missing");
        std::fs::write(d.join("Big-00002-of-00002.gguf"), [0; 7]).unwrap();
        let g = Gguf::find(&d).unwrap();
        assert_eq!((g.model, g.reader, g.bytes), (d.join("Big-00001-of-00002.gguf"), Some(d.join("mmproj-Big.gguf")), 20));
        assert!(reads_pictures(&d));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn test_chunks_are_joined_wherever_they_were_cut() {
        let raw = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\ndata:\r\nA;x=1\r\n {\"a\":1}\r\n\r\n1\r\n\n\r\n0\r\n\r\n";
        let mut r = BufReader::with_capacity(3, raw.as_bytes());
        assert_eq!(read_head(&mut r).unwrap(), (200, true));
        let mut text = String::new();
        Chunks { inner: r, left: 0 }.read_to_string(&mut text).unwrap();
        assert_eq!(text, "data: {\"a\":1}\r\n\n");
    }

    /// Answers one request with `events` and hands back what was asked.
    fn stand_in(status: &'static str, events: &'static [&'static str], wait: Duration) -> (LlamaServer, std::thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let (mut head, mut len) = (String::new(), 0);
            while !head.ends_with("\r\n\r\n") {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if let Some(n) = line.strip_prefix("Content-Length: ") {
                    len = n.trim().parse().unwrap();
                }
                head.push_str(&line);
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            std::thread::sleep(wait);
            let _ = write!(s, "HTTP/1.1 {status}\r\n\r\n{}", events.concat());
            head + &String::from_utf8(body).unwrap()
        });
        let child = Command::new("cmd").args(["/c", "exit"]).spawn().unwrap();
        let run = Running { child, #[cfg(windows)] _job: None };
        (LlamaServer { run, slot: None, port, key: "k1".into(), context: 8192, gpu_error: None, card_note: None, log: "none".into(), source: None, too_big_to_probe: false }, t)
    }

    /// A stand-in that answers /health with `health` and anything else only after `chat_wait`.
    fn probe_server(health: &'static str, chat_wait: Duration, ended: bool) -> (LlamaServer, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut s, _)) = l.accept() else { return };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut first = String::new();
                r.read_line(&mut first).unwrap();
                let mut len = 0;
                loop {
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    if let Some(n) = line.strip_prefix("Content-Length: ") {
                        len = n.trim().parse().unwrap();
                    }
                    if line == "\r\n" {
                        break;
                    }
                }
                std::io::copy(&mut r.by_ref().take(len), &mut std::io::sink()).unwrap();
                if first.contains("/health") {
                    let _ = write!(s, "HTTP/1.1 {health}\r\n\r\n");
                } else {
                    std::thread::sleep(chat_wait);
                    let _ = write!(s, "HTTP/1.1 200 OK\r\n\r\n{{}}");
                    return;
                }
            }
        });
        let child = Command::new("cmd").args(["/c", if ended { "exit" } else { "ping -n 20 127.0.0.1 >nul" }]).spawn().unwrap();
        let run = Running { child, #[cfg(windows)] _job: None };
        (LlamaServer { run, slot: None, port, key: "k1".into(), context: 8192, gpu_error: None, card_note: None, log: "none".into(), source: None, too_big_to_probe: false }, t)
    }

    #[test]
    fn test_check_asks_health_then_one_token_and_fails_when_either_is_missing() {
        let (mut m, t) = probe_server("200 OK", Duration::ZERO, false);
        assert_eq!(m.check_within(Duration::from_secs(5)), Ok(()));
        t.join().unwrap();
        let (mut m, t) = probe_server("503 Loading", Duration::ZERO, false);
        assert!(m.check_within(Duration::from_secs(5)).unwrap_err().contains("/health"));
        drop(t);
        let (mut m, _t) = probe_server("200 OK", Duration::ZERO, true);
        std::thread::sleep(Duration::from_millis(500));
        assert!(m.check_within(Duration::from_secs(5)).unwrap_err().contains("stopped"));
        let (mut m, _t) = probe_server("200 OK", Duration::from_secs(3), false);
        let began = Instant::now();
        assert!(m.check_within(Duration::from_millis(300)).unwrap_err().contains("no token"));
        assert!(began.elapsed() < Duration::from_secs(2), "the limit is kept");
        // A model too big for card and memory together is asked /health only.
        let (mut m, _t) = probe_server("200 OK", Duration::from_secs(3), false);
        m.too_big_to_probe = true;
        assert_eq!(m.check_within(Duration::from_millis(300)), Ok(()));
        assert_eq!(PROBE_LIMIT, Duration::from_secs(120));
    }

    const OK: &str = "200 OK";

    #[test]
    fn test_an_answer_arrives_in_pieces_with_its_counts() {
        let events = &[
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hé\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n",
            "data: {\"choices\":[],\"timings\":{\"prompt_n\":5,\"cache_n\":7,\"predicted_n\":2,\"predicted_per_second\":3.5}}\n\ndata: [DONE]\n\n",
        ];
        let (mut m, t) = stand_in(OK, events, Duration::ZERO);
        let seen = Seen::Files { turns: vec![("user".into(), "what?".into())], images: vec![b"PIC".to_vec()], audio: vec![] };
        let mut got = String::new();
        let r = m.chat(&[], Some(&seen), &TefqGenerateConfig::default(), Some(&mut |p: &str| { got.push_str(p); true })).unwrap();
        assert_eq!((r.text.as_str(), got.as_str(), r.generated_count, r.telemetry.prefill_tokens), ("Héllo", "Héllo", 2, 12));
        let asked = t.join().unwrap();
        assert!(asked.contains("Authorization: Bearer k1") && asked.contains("data:image/png;base64,UElD"), "{asked}");
    }

    /// The templates of Gemma and Mistral refuse a chat with two messages in a row from one side.
    #[test]
    fn test_messages_in_a_row_from_one_side_are_sent_as_one() {
        let turn = |r: &str, c: &str| (r.to_string(), c.to_string());
        let turns = [turn("system", "a"), turn("system", "b"), turn("user", "unanswered"), turn("user", "again"), turn("assistant", "yes"), turn("user", "ok")];
        let msgs: Vec<OpenAiChatMessage> = turns.iter().map(|(role, content)| OpenAiChatMessage { role: role.clone(), content: content.clone() }).collect();
        let cfg = TefqGenerateConfig::default();
        let want = json!([
            { "role": "system", "content": "a\n\nb" }, { "role": "user", "content": "unanswered\n\nagain" },
            { "role": "assistant", "content": "yes" }, { "role": "user", "content": "ok" },
        ]);
        assert_eq!(request(&msgs, None, &cfg).unwrap()["messages"], want);
        let seen = Seen::Files { turns: turns[..4].to_vec(), images: vec![b"PIC".to_vec()], audio: vec![] };
        let sent = request(&[], Some(&seen), &cfg).unwrap()["messages"].clone();
        assert_eq!((sent.as_array().unwrap().len(), &sent[1]["content"][1]["text"]), (2, &json!("unanswered\n\nagain")), "{sent}");
    }

    #[test]
    fn test_only_old_llama_cpp_logs_are_cleared_away() {
        let d = temp("old_logs");
        let old = std::time::SystemTime::now() - Duration::from_secs(2 * 86_400);
        for (name, aged) in [("maya-llama-1-0.log", true), ("maya-llama-2-0.log", false), ("other.log", true), ("maya-llama-notes.txt", true)] {
            let f = std::fs::File::create(d.join(name)).unwrap();
            if aged {
                f.set_modified(old).unwrap();
            }
        }
        clear_old_logs(&d);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["maya-llama-2-0.log", "maya-llama-notes.txt", "other.log"]);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn test_a_stopped_agent_ends_in_the_middle_and_half_an_answer_is_none() {
        use crate::maya::graph1::{Agent, EngineAgent};
        let events: &[&str] = &[
            "data: {\"choices\":[{\"delta\":{\"content\":\"half \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"an answer\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ];
        for stopped in [false, true] {
            let (mut m, _t) = stand_in(OK, events, Duration::ZERO);
            let mut agent = EngineAgent::new(&mut m, 0.0);
            agent.watch = Some(std::sync::Arc::new(move |_| !stopped));
            let r = agent.complete("s", "u", 50);
            assert_eq!(r.is_err(), stopped, "{r:?}");
        }
    }

    #[test]
    fn test_what_llama_cpp_is_started_with() {
        let args = |gb: u64, cpu, reader| launch_args(context_for(on_card(gb << 30, 8 << 30, cpu)), gb << 30, 8 << 30, cpu, reader).join(" ");
        let same = "-np 1 --cache-ram 0 --offline --no-ui --reasoning-budget 0";
        let fit = "--fit-target 1536";
        assert_eq!(args(4, false, true), format!("-c 16384 {same} --image-min-tokens 1024 --image-max-tokens 2048 {fit}"));
        assert_eq!(args(4, false, false), format!("-c 16384 {same} {fit}"));
        assert_eq!(args(68, false, true), format!("-c 8192 {same} --image-min-tokens 256 --image-max-tokens 1024 {fit}"));
        assert!(!args(4, true, false).contains("fit-target") && args(4, false, false).matches("-ngl").count() == 0, "no fixed layer count; --cpu gives -ngl 0 and no reserve");
        assert_eq!(args(4, true, false), format!("-c 8192 {same} -ngl 0 --no-mmproj-offload"));
    }

    #[test]
    fn test_qwen_reads_pictures_on_the_processor_and_other_models_do_not() {
        let model = |f: &str| Gguf { model: PathBuf::from(f), reader: Some("mmproj-F16.gguf".into()), bytes: 1 };
        assert_eq!(own_args(&model("Qwen3.5-9B-Q4_K_M.gguf")), ["--no-mmproj-offload"]);
        assert!(own_args(&model("UI-TARS-1.5-7B-Q4_K_M.gguf")).is_empty());
        assert!(own_args(&Gguf { reader: None, ..model("Qwen3.5-9B-Q4_K_M.gguf") }).is_empty(), "nothing to move without a reader");
    }

    #[test]
    fn test_a_long_enough_answer_leaves_its_speed() {
        let msgs = [OpenAiChatMessage { role: "user".into(), content: "hi".into() }];
        let short: &[&str] = &["data: {\"choices\":[],\"timings\":{\"predicted_n\":15,\"predicted_per_second\":9.5}}\n\ndata: [DONE]\n\n"];
        let long: &[&str] = &["data: {\"choices\":[],\"timings\":{\"predicted_n\":20,\"predicted_per_second\":3.5}}\n\ndata: [DONE]\n\n"];
        let speeds = std::sync::Arc::<std::sync::Mutex<crate::maya::models::Speeds>>::default();
        let dir = PathBuf::from("no-such-model");
        for (events, want) in [(short, None), (long, Some(3.5)), (short, Some(3.5))] {
            let (m, _t) = stand_in(OK, events, Duration::ZERO);
            let mut m = Timed { inner: Box::new(m), dir: dir.clone(), speeds: speeds.clone() };
            m.chat(&msgs, None, &TefqGenerateConfig::default(), None).unwrap();
            assert_eq!(speeds.lock().unwrap().of(&dir), want);
        }
    }

    #[test]
    fn test_stopping_refusals_and_broken_answers() {
        let msgs = [OpenAiChatMessage { role: "user".into(), content: "hi".into() }];
        let cfg = TefqGenerateConfig::default();
        let (mut m, _t) = stand_in(OK, &[], Duration::from_secs(4));
        let began = Instant::now();
        assert!(m.chat(&msgs, None, &cfg, Some(&mut |_: &str| false)).unwrap_err().contains("cancelled"));
        assert!(began.elapsed() < Duration::from_secs(3), "stop works while the prompt is being read");
        let (mut m, _t) = stand_in("400 Bad Request", &["{\"error\":{\"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":9000,\"n_ctx\":8192}}"], Duration::ZERO);
        assert!(m.chat(&msgs, None, &cfg, None).unwrap_err().starts_with(PROMPT_TOO_LONG));
        let (mut m, _t) = stand_in(OK, &["data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n"], Duration::ZERO);
        let cut = m.chat(&msgs, None, &cfg, None).unwrap_err();
        assert!(cut.contains("in the middle"), "a cut answer is not shown as a whole one: {cut}");
        assert!(m.chat(&msgs, Some(&Seen::Rows(MmPrompt::default())), &cfg, None).unwrap_err().contains("model was changed"));
    }

    #[test]
    fn test_a_dead_program_is_started_again() {
        let msgs = [OpenAiChatMessage { role: "user".into(), content: "hi".into() }];
        let cfg = TefqGenerateConfig::default();
        let (mut m, t) = stand_in(OK, &["data: [DONE]\n\n"], Duration::ZERO);
        let _ = m.run.child.wait();
        assert!(m.chat(&msgs, None, &cfg, None).is_ok());
        t.join().unwrap();
        m.source = Some((Gguf { model: PathBuf::from("no-such.gguf"), reader: None, bytes: 0 }, false));
        let err = m.chat(&msgs, None, &cfg, None).unwrap_err();
        assert!(!err.contains("doesn't answer"), "{err}");
    }

    #[test]
    fn test_a_model_on_the_card_leaves_the_memory_free() {
        let model = |f: &str| Gguf { model: PathBuf::from(f), reader: Some("mmproj-F16.gguf".into()), bytes: 1 };
        let args = |f: &str, on_card| tuned_args(&model(f), on_card).join(" ");
        // Mapped, Windows keeps a second copy of the whole model in memory.
        assert!(args("UI-TARS-1.5-7B-Q4_K_M.gguf", true).contains("--load-mode none"));
        assert!(!args("UI-TARS-1.5-7B-Q4_K_M.gguf", true).contains("-ctk"), "measured for one model only");
        assert!(args("Qwen3.5-9B-Q4_K_M.gguf", true).contains("-ctk q8_0 -ctv q8_0"));
        assert_eq!(args("Qwen3.5-9B-Q4_K_M.gguf", false), "", "one read from the disk has to stay mapped");
    }

    fn system(two: bool) -> Gguf {
        let (model, bytes) = if two { ("Inkling-2-Mini-UD-IQ3_XXS.gguf", 12_302_658_944) } else { ("Qwen3.5-9B-Q4_K_M.gguf", 6_598_688_544) };
        Gguf { model: model.into(), reader: Some("mmproj-F16.gguf".into()), bytes }
    }

    #[test]
    fn test_the_two_systems_start_with_exactly_their_own_flags() {
        let vram = 8_151 << 20;
        let args = |two| format!(" {} ", all_args(&system(two), vram, false, true).join(" "));
        for two in [false, true] {
            let a = args(two);
            for flag in ["-c 16384", "-ctk q8_0", "-ctv q8_0", "-fa auto", "-np 1", "--no-mmproj-offload", "--reasoning-budget 0"] {
                assert_eq!(a.matches(&format!(" {flag} ")).count(), 1, "{flag} once in{a}");
            }
        }
        assert!(args(true).contains(" -ub 64 ") && !args(false).contains("-ub"), "small steps only for the big one");
        assert!(!args(true).contains("--load-mode none"), "it is bigger than the card, so Windows must be able to drop parts of it");
        assert_eq!(context_of(&system(true), false), 16_384, "Maya counts with the same number the program got");
    }

    #[test]
    fn test_the_big_model_needs_ten_and_a_half_gigabytes_free() {
        let gib = |x: f64| (x * (1u64 << 30) as f64) as u64;
        let no = enough_memory(&system(true), gib(1.33)).unwrap_err();
        assert!(no.starts_with(LOW_MEMORY) && no.contains("1.3 GB") && no.contains("10.5 GB"), "{no}");
        assert!(enough_memory(&system(true), gib(10.49)).is_err());
        assert!(enough_memory(&system(true), gib(10.5)).is_ok());
        assert!(enough_memory(&system(false), gib(0.5)).is_ok(), "System 1 lives on the card");
    }

    #[test]
    fn test_one_model_at_a_time_and_the_big_one_is_known_to_run() {
        static PLACE: AtomicU8 = AtomicU8::new(0);
        let first = Slot::take(&PLACE, false).unwrap();
        assert!(Slot::take(&PLACE, true).is_err_and(|e| e.contains("still in memory")), "System 2 never starts beside System 1");
        assert_ne!(PLACE.load(Ordering::SeqCst), 2);
        drop(first);
        let second = Slot::take(&PLACE, true).unwrap();
        assert_eq!(PLACE.load(Ordering::SeqCst), 2);
        assert!(Slot::take(&PLACE, false).is_err(), "nor the other way round");
        drop(second);
        assert_eq!(PLACE.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_memory_is_counted_only_when_the_old_model_has_given_it_back() {
        // Memory, then card: both still rising in the first looks.
        let mut looks = [(1, 1), (4, 3), (9, 6), (9, 7), (9, 7), (0, 0)].map(|(r, c)| (r << 30, c << 30)).into_iter();
        assert_eq!(settled(|| looks.next().unwrap(), Duration::ZERO), (9 << 30, 7 << 30));
        let mut n = 0;
        settled(|| { n += 1; (n << 30, 0) }, Duration::ZERO);
        assert!(n < 50, "a computer that never comes to rest does not hold the start up");
    }

    #[test]
    fn test_layers_left_in_memory_are_said_out_loud() {
        let note = spill_note("0.02 I load_tensors: offloaded 24/33 layers to GPU\nmore").unwrap();
        assert!(note.contains("24 of 33") && note.contains("slower"), "{note}");
        assert_eq!(spill_note("0.02 I load_tensors: offloaded 33/33 layers to GPU"), None);
        assert_eq!(spill_note("an older llama.cpp says nothing"), None);
        assert_eq!(spill_note("offloaded x/33 layers to GPU"), None);
    }

    #[test]
    fn test_a_picture_reader_on_the_processor_needs_no_room_on_the_card() {
        for (name, want) in [("Qwen3.5-9B-Q4_K_M.gguf", 10), ("UI-TARS-1.5-7B.gguf", 13)] {
            let d = temp(&format!("card_{want}"));
            std::fs::write(d.join(name), [0; 10]).unwrap();
            std::fs::write(d.join("mmproj-F16.gguf"), [0; 3]).unwrap();
            assert_eq!(card_bytes(&d, 13), want, "{name}");
            std::fs::remove_dir_all(d).unwrap();
        }
        assert_eq!(card_bytes(Path::new("no-such-folder"), 7), 7);
    }

    /// When Maya ends in any way, Windows closes her handles, and this one takes the model along.
    #[cfg(windows)]
    #[test]
    fn test_no_model_program_outlives_maya() {
        let mut child = Command::new("cmd").args(["/c", "ping -n 30 127.0.0.1 >nul"]).stdin(Stdio::null()).spawn().unwrap();
        let job = Job::holding(&child, None).unwrap();
        assert!(child.try_wait().unwrap().is_none(), "it runs while Maya does");
        drop(job);
        let began = Instant::now();
        while child.try_wait().unwrap().is_none() {
            assert!(began.elapsed() < Duration::from_secs(5), "still running");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

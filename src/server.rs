//! The local HTTP server: the OpenAI-style API and the listener Maya's own page is served from.

use crate::maya::taste::RuntimeProfile;
use crate::maya::shree::ShreeProfile;
use crate::local_model::{self, LocalModel, Timed};
use crate::maya::models::Speeds;
use crate::tefq_engine::{TefqGenerateConfig, TefqLoadOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub const TEFQ_MAX_BODY_BYTES: usize = 1024 * 1024;
/// For the sound routes: about two minutes of 16 kHz mono sound.
const SOUND_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// For chat with pictures and video, but only from a signed-in person or a caller with the API key.
const MEDIA_MAX_BODY_BYTES: usize = 25 * 1024 * 1024;
/// Chat requests this large that are read at the same time; a third is told to wait.
const BIG_AT_ONCE: usize = 2;
static BIG_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Holds one of the `BIG_AT_ONCE` places while a large request is read and answered.
struct BigPlace;

impl BigPlace {
    fn take() -> Option<Self> {
        use std::sync::atomic::Ordering::SeqCst;
        BIG_NOW.try_update(SeqCst, SeqCst, |n| (n < BIG_AT_ONCE).then_some(n + 1)).ok().map(|_| Self)
    }
}

impl Drop for BigPlace {
    fn drop(&mut self) {
        BIG_NOW.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Largest request body a route accepts from someone who hasn't proved who they are.
fn max_body(uri: &str) -> usize {
    match uri.split('?').next().unwrap_or(uri) {
        "/api/voice" | "/v1/audio/transcriptions" => SOUND_MAX_BODY_BYTES,
        _ => TEFQ_MAX_BODY_BYTES,
    }
}

/// The same, once the caller has a session or the API key.
fn max_body_signed_in(uri: &str) -> usize {
    match uri.split('?').next().unwrap_or(uri) {
        "/api/chat" | "/v1/chat/completions" => MEDIA_MAX_BODY_BYTES,
        _ => max_body(uri),
    }
}

pub const TEFQ_MAX_TOKENS_CAP: usize = 4096;
pub const TEFQ_MAX_HEADER_BYTES: usize = 64 * 1024;

fn deserialize_openai_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    Ok(extract_openai_content_value(&val))
}

/// Stands in for a picture the model can't see.
const IMAGE_NOTE: &str = "[screenshot attached; local text model relies on UI/accessibility text]";
/// Stands in for a sound clip the model can't hear.
const AUDIO_NOTE: &str = "[sound clip attached; this model can't hear it]";

fn last_message_parts<'a>(v: &'a Value, pick: impl Fn(&'a Value) -> Option<&'a str>) -> Vec<String> {
    v["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["content"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|p| pick(p).map(str::to_string))
        .collect()
}

/// The picture addresses in the last message of a chat request. Earlier ones stay a note: each
/// picture costs hundreds of tokens, and agents send a new screenshot every turn.
fn last_message_images(body: &[u8]) -> Vec<String> {
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    last_message_parts(&v, |p| p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str()))
}

/// The `data:` addresses of videos in the last message. A web address is never fetched.
fn last_message_video(body: &[u8]) -> Vec<String> {
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    last_message_parts(&v, |p| p["video_url"]["url"].as_str().or_else(|| p["video_url"].as_str()))
}

/// The sound clip payloads in the last message of a chat request.
fn last_message_audio(body: &[u8]) -> Vec<String> {
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    last_message_parts(&v, |p| p["input_audio"]["data"].as_str())
}

fn extract_openai_content_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            let mut has_image = false;
            let mut has_audio = false;
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_string());
                    }
                    continue;
                }
                let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(ty, "image_url" | "input_image" | "video_url") || part.get("image_url").is_some() || part.get("video_url").is_some() {
                    has_image = true;
                } else if ty == "input_audio" || part.get("input_audio").is_some() {
                    has_audio = true;
                } else if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    if !t.is_empty() {
                        texts.push(t.to_string());
                    }
                }
            }
            if has_image {
                texts.push(IMAGE_NOTE.into());
            }
            if has_audio {
                texts.push(AUDIO_NOTE.into());
            }
            texts.join("\n")
        }
        other => other.to_string(),
    }
}

fn format_tools_hint(tools: &[Value]) -> Option<String> {
    let mut names = Vec::new();
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
            let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
            if desc.is_empty() {
                names.push(name.to_string());
            } else {
                let short: String = desc.chars().take(80).collect();
                names.push(format!("{name} ({short})"));
            }
        }
    }
    if names.is_empty() {
        None
    } else {
        Some(format!("Available client tools: {}.", names.join("; ")))
    }
}

const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

/// Length in bytes of the longest stop word.
fn longest_stop(stop: Option<&Value>) -> usize {
    match stop {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::len).max().unwrap_or(0),
        _ => 0,
    }
}

fn apply_stop_sequences(text: &str, stop: Option<&Value>) -> String {
    let Some(stop) = stop else {
        return text.to_string();
    };
    let mut earliest = text.len();
    match stop {
        Value::String(s) if !s.is_empty() => {
            if let Some(pos) = text.find(s.as_str()) {
                earliest = earliest.min(pos);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str().filter(|s| !s.is_empty()) {
                    if let Some(pos) = text.find(s) {
                        earliest = earliest.min(pos);
                    }
                }
            }
        }
        _ => {}
    }
    text[..earliest].to_string()
}

fn extract_multipart_file(content_type: Option<&str>, body: &[u8]) -> Option<Vec<u8>> {
    let ct = content_type?;
    if !ct.to_ascii_lowercase().contains("multipart/form-data") {
        return None;
    }
    let boundary = ct
        .split(';')
        .find_map(|p| p.trim().strip_prefix("boundary="))
        .map(|b| b.trim().trim_matches('"'))?;
    if boundary.is_empty() {
        return None;
    }
    let marker = format!("--{boundary}").into_bytes();
    let mut pos = 0usize;
    while let Some(rel) = body[pos..].windows(marker.len()).position(|w| w == marker.as_slice()) {
        let part_start = pos + rel + marker.len();
        if body.get(part_start..part_start + 2) == Some(b"--") {
            break;
        }
        let after_crlf = if body.get(part_start..part_start + 2) == Some(b"\r\n") {
            part_start + 2
        } else if body.get(part_start..part_start + 1) == Some(b"\n") {
            part_start + 1
        } else {
            part_start
        };
        let header_end = body[after_crlf..]
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|i| (after_crlf + i, 4usize))
            .or_else(|| {
                body[after_crlf..]
                    .windows(2)
                    .position(|w| w == b"\n\n")
                    .map(|i| (after_crlf + i, 2usize))
            });
        let Some((h_end, sep_len)) = header_end else { break };
        let hdrs = String::from_utf8_lossy(&body[after_crlf..h_end]);
        let data_start = h_end + sep_len;
        let next_rel = body[data_start..].windows(marker.len()).position(|w| w == marker.as_slice())?;
        let mut data_end = data_start + next_rel;
        if body.get(data_end.saturating_sub(2)..data_end) == Some(b"\r\n") {
            data_end -= 2;
        } else if body.get(data_end.saturating_sub(1)..data_end) == Some(b"\n") {
            data_end -= 1;
        }
        if hdrs.contains("name=\"file\"") || hdrs.contains("filename=") {
            return Some(body[data_start..data_end].to_vec());
        }
        pos = data_start + next_rel;
    }
    None
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_openai_content")]
    pub content: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenAiChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub stop: Option<Value>,
}

/// Formats OpenAI chat messages into the prompt format the model was trained on.
/// `model_type` is the TEFQ manifest's `model_type`: `olmoe` uses the Tulu format from
/// OLMoE-Instruct's tokenizer_config; everything else (qwen3moe) uses ChatML.
// shortcut: two hand-written formats, upgrade to a Jinja template engine in P3
pub fn format_chat_prompt(messages: &[OpenAiChatMessage], model_type: &str) -> String {
    let mut out = String::new();
    if model_type.eq_ignore_ascii_case("olmoe") {
        out.push_str("<|endoftext|>");
        for msg in messages {
            let tag = match msg.role.trim() {
                "system" => "<|system|>",
                "assistant" => "<|assistant|>",
                _ => "<|user|>",
            };
            out.push_str(tag);
            out.push('\n');
            out.push_str(&msg.content);
            if tag == "<|assistant|>" {
                out.push_str("<|endoftext|>");
            }
            out.push('\n');
        }
        out.push_str("<|assistant|>\n");
        return out;
    }
    for msg in messages {
        let role = msg.role.trim();
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub struct TefqServerState {
    /// `None` only if a model switch failed and the old model could not be loaded again.
    engine: Option<Box<dyn LocalModel>>,
    pub model_id: String,
    /// The same name, readable by the API while a request holds the model.
    name: Arc<Mutex<String>>,
    pub model_type: String,
    /// When set, every endpoint except `/health` requires `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Verified Shree emotion vectors, used by the office agents only.
    pub shree: Option<ShreeProfile>,
    /// The profile set aside while a model of another type is loaded.
    shree_aside: Option<ShreeProfile>,
    /// Where and how the model was loaded, so it can be loaded again.
    model_dir: std::path::PathBuf,
    opts: TefqLoadOptions,
    /// The model gave its memory back and is loaded again for the next answer.
    asleep: bool,
    speeds: Arc<Mutex<Speeds>>,
}

impl TefqServerState {
    /// Maya without a model yet: the setup page or an online key comes first.
    pub fn empty(opts: TefqLoadOptions) -> Self {
        Self {
            engine: None,
            name: Arc::default(),
            shree_aside: None,
            model_id: String::new(),
            model_type: String::new(),
            api_key: None,
            shree: None,
            model_dir: Default::default(),
            opts,
            asleep: false,
            speeds: Arc::default(),
        }
    }

    pub fn load(model_dir: &std::path::Path, opts: TefqLoadOptions) -> Result<Self, String> {
        let speeds = Arc::default();
        let engine = open_model(model_dir, &opts, &speeds)?;
        let model_type = engine.model_type().to_string();
        let model_id = model_name(model_dir);
        Ok(Self {
            engine: Some(engine),
            name: Arc::new(Mutex::new(model_id.clone())),
            shree_aside: None,
            model_id,
            model_type,
            api_key: None,
            shree: None,
            model_dir: model_dir.to_path_buf(),
            opts,
            asleep: false,
            speeds,
        })
    }

    /// Gives the model's memory back. The next answer loads it again.
    pub fn unload(&mut self) {
        if self.engine.take().is_some() {
            self.asleep = true;
        }
    }

    /// Called before every answer: loads the model again if it gave its memory back.
    pub fn ensure_loaded(&mut self) -> Result<(), String> {
        if self.asleep {
            let engine = open_model(&self.model_dir, &self.opts, &self.speeds).map_err(|e| {
                crate::maya::log::error(&format!("the model could not be loaded again: {e}"));
                if e.starts_with(local_model::LOW_MEMORY) { e } else { "The model couldn't be loaded again. See the log for details.".into() }
            })?;
            self.engine = Some(engine);
            self.asleep = false;
        }
        self.engine().map(drop)
    }

    /// Whether an answer can be given, now or after loading the model again.
    pub fn has_model(&self) -> bool {
        self.engine.is_some() || self.asleep
    }

    /// The name other apps use for this model.
    pub fn rename(&mut self, id: &str) {
        self.model_id = id.to_string();
        if let Ok(mut n) = self.name.lock() {
            n.clone_from(&self.model_id);
        }
    }

    /// How fast each model answered last, shared with the model list.
    pub fn speeds(&self) -> Arc<Mutex<Speeds>> {
        Arc::clone(&self.speeds)
    }

    /// Loads the same model again so it can use a graphics card that was missing when Maya started.
    /// On any failure the running model stays as it was.
    pub fn retry_gpu(&mut self) -> Result<(), String> {
        if self.engine()?.gpu_error().is_none() {
            return Err("Maya is already using the graphics card.".into());
        }
        if self.opts.force_cpu {
            return Err(crate::tefq_engine::STARTED_WITH_CPU.into());
        }
        // A card that is still missing fails here in milliseconds, before a full reload.
        drop(crate::gpu_runtime::TefqGpuRuntime::new().map_err(|e| crate::tefq_engine::gpu_hint(&e))?);
        let engine = open_model(&self.model_dir, &self.opts, &self.speeds)?;
        if let Some(e) = engine.gpu_error() {
            return Err(e.to_string());
        }
        // The old model ran on the processor, so it holds no graphics memory the new one needs.
        self.engine = Some(engine);
        Ok(())
    }

    /// One answer from the model in `dir`. The one in use gives its memory back first and is loaded again for
    /// the next answer, so there are never two. The caller holds the model, so nobody else meets the other one.
    pub fn borrow_model<R>(&mut self, dir: &std::path::Path, ask: impl FnOnce(&mut dyn LocalModel) -> R) -> Result<R, String> {
        self.unload();
        open_model(dir, &self.opts, &self.speeds).map(|mut other| ask(other.as_mut()))
    }

    pub fn engine(&self) -> Result<&dyn LocalModel, String> {
        self.engine.as_deref().ok_or_else(|| NO_MODEL.to_string())
    }

    pub fn engine_mut(&mut self) -> Result<&mut dyn LocalModel, String> {
        match &mut self.engine {
            Some(e) => Ok(e.as_mut()),
            None => Err(NO_MODEL.to_string()),
        }
    }

    pub fn model_dir(&self) -> &std::path::Path {
        &self.model_dir
    }

    /// Replaces the model with the one in `dir`. An 8 GB card cannot hold two, so the old one is
    /// dropped first and loaded again if the new one fails to load or fails `accept`.
    pub fn switch_model(
        &mut self,
        dir: &std::path::Path,
        accept: impl FnOnce(&mut dyn LocalModel) -> Result<(), String>,
    ) -> Result<(), String> {
        self.engine = None;
        self.asleep = false;
        let loaded = open_model(dir, &self.opts, &self.speeds).and_then(|mut e| accept(e.as_mut()).map(|()| e));
        match loaded {
            Ok(engine) => {
                self.model_type = engine.model_type().to_string();
                self.model_dir = dir.to_path_buf();
                self.engine = Some(engine);
                self.rename(&model_name(dir));
                // Emotion vectors are measured on one model type and mean nothing on another.
                let profile = self.shree.take().or_else(|| self.shree_aside.take());
                match profile {
                    Some(p) if p.model_type == self.model_type => self.shree = Some(p),
                    other => self.shree_aside = other,
                }
                Ok(())
            }
            Err(why) if self.model_dir.as_os_str().is_empty() => Err(why),
            Err(why) => match open_model(&self.model_dir, &self.opts, &self.speeds) {
                Ok(old) => {
                    self.engine = Some(old);
                    Err(why)
                }
                Err(again) => Err(format!("{why}. The earlier model could not be loaded again either: {again}")),
            },
        }
    }
}

const NO_MODEL: &str = "No model is loaded. Choose one on the Models page.";

/// Every model Maya answers with is opened here, so each long enough answer leaves its speed.
fn open_model(dir: &std::path::Path, opts: &TefqLoadOptions, speeds: &Arc<Mutex<Speeds>>) -> Result<Box<dyn LocalModel>, String> {
    Ok(Box::new(Timed { inner: local_model::load(dir, opts)?, dir: dir.to_path_buf(), speeds: Arc::clone(speeds) }))
}

/// Which model a request is for.
#[derive(Debug, PartialEq, Eq)]
enum Asked {
    /// Whichever is in use.
    Any,
    /// This one, by its name in the model list.
    Model(String),
    Unknown,
}

fn asked_model(asked: Option<&str>, current: &str, installed: &[String]) -> Asked {
    let Some(name) = asked.map(str::trim).filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("maya")) else {
        return Asked::Any;
    };
    if name.eq_ignore_ascii_case(current) {
        return Asked::Model(current.to_string());
    }
    installed.iter().find(|i| i.eq_ignore_ascii_case(name)).map_or(Asked::Unknown, |i| Asked::Model(i.clone()))
}

fn model_name(dir: &std::path::Path) -> String {
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

/// The model for one request. A panic in an earlier request must not end the service: each request
/// starts with its own memory and sets its own steering, so the model is still usable.
pub(crate) fn lock_model(m: &Mutex<TefqServerState>) -> std::sync::MutexGuard<'_, TefqServerState> {
    m.lock().unwrap_or_else(|e| {
        m.clear_poison();
        e.into_inner()
    })
}

/// What the API needs: facts it can read without waiting, and the model behind its queue.
#[derive(Clone)]
pub struct ApiState {
    engine: Arc<Mutex<TefqServerState>>,
    model_id: Arc<Mutex<String>>,
    api_key: Option<String>,
    /// Shared with the Maya app, so API and app requests wait in one line.
    queue: Arc<crate::maya::app::EngineQueue>,
}

impl ApiState {
    pub fn new(engine: Arc<Mutex<TefqServerState>>, app: Option<&crate::maya::app::AppState>) -> Self {
        let (model_id, api_key) = {
            let mut st = lock_model(&engine);
            if let Some(id) = app.and_then(|a| a.id_of(st.model_dir())) {
                st.rename(&id);
            }
            (Arc::clone(&st.name), st.api_key.clone())
        };
        Self { engine, model_id, api_key, queue: app.map(|a| Arc::clone(&a.engine_queue)).unwrap_or_default() }
    }

    fn model(&self) -> String {
        self.model_id.lock().map(|n| n.clone()).unwrap_or_default()
    }

    /// Whether the model is in memory. One that is busy is.
    fn is_loaded(&self) -> bool {
        self.engine.try_lock().map_or(true, |st| st.engine().is_ok())
    }
}

/// A connection that can tell whether the other side has left.
pub trait Client: Write {
    fn gone(&self) -> bool {
        false
    }
}

impl Client for &mut Vec<u8> {}

impl Client for std::net::TcpStream {
    fn gone(&self) -> bool {
        let _ = self.set_nonblocking(true);
        let seen = self.peek(&mut [0u8; 1]);
        let _ = self.set_nonblocking(false);
        match seen {
            Ok(n) => n == 0,
            Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
        }
    }
}

/// Constant-time bearer check, so response timing does not leak key bytes or length.
fn bearer_matches(header_value: Option<&str>, key: &str) -> bool {
    let Some(given) = header_value.and_then(|v| v.trim().strip_prefix("Bearer ")) else {
        return false;
    };
    let (a, b) = (given.trim().as_bytes(), key.as_bytes());
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

fn read_bounded_line<R: std::io::BufRead>(reader: &mut R, limit: usize) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    let cap = limit.saturating_add(1);
    let n = reader.by_ref().take(cap as u64).read_until(b'\n', &mut buf).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > limit {
        return Err("too_large".into());
    }
    String::from_utf8(buf).map(Some).map_err(|e| e.to_string())
}

fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(h) = host.map(str::trim) else {
        return false;
    };
    if h.is_empty() || h.contains('@') {
        return false;
    }
    let name = if let Some(rest) = h.strip_prefix('[') {
        let Some((ip, tail)) = rest.split_once(']') else { return false };
        if !tail.is_empty() && !tail.starts_with(':') {
            return false;
        }
        ip
    } else {
        h.split_once(':').map_or(h, |(n, _)| n)
    };
    matches!(name.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1" | "::1")
}

// No CORS headers: a wildcard origin would let any web page the user visits drive the local model.
fn write_http_json<W: Write>(writer: &mut W, status: &str, body: &str) -> Result<(), String> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    writer.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}

pub fn validate_tefq_request_limits(
    uri: &str,
    content_length: usize,
    max_tokens: Option<usize>,
) -> Result<(), (&'static str, &'static str)> {
    let limit = max_body(uri);
    if content_length > limit {
        return Err((
            "413 Payload Too Large",
            match limit {
                MEDIA_MAX_BODY_BYTES => r#"{"error":"Request body exceeds 25 MiB limit"}"#,
                SOUND_MAX_BODY_BYTES => r#"{"error":"Request body exceeds 4 MiB limit"}"#,
                _ => r#"{"error":"Request body exceeds 1 MiB limit"}"#,
            },
        ));
    }
    if let Some(mt) = max_tokens {
        if mt == 0 || mt > TEFQ_MAX_TOKENS_CAP {
            return Err((
                "400 Bad Request",
                r#"{"error":"max_tokens must be in 1..=4096"}"#,
            ));
        }
    }
    Ok(())
}

/// Handles one HTTP/1.1 connection for the default-build `TefqMoeEngine` OpenAI server.
pub fn handle_tefq_http_connection<R: Read, W: Client>(
    api: &ApiState,
    app: Option<&crate::maya::app::AppState>,
    reader: R,
    writer: W,
) -> Result<(), String> {
    handle_http_connection_opt(Some(api), app, reader, writer)
}

pub fn handle_http_connection_opt<R: Read, W: Client>(
    api: Option<&ApiState>,
    app: Option<&crate::maya::app::AppState>,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    // Hard cap on everything read from one connection: headers can't grow memory without bound.
    let mut buf_reader = BufReader::new(reader.take((MEDIA_MAX_BODY_BYTES + TEFQ_MAX_HEADER_BYTES) as u64));
    let req_line = match read_bounded_line(&mut buf_reader, TEFQ_MAX_HEADER_BYTES) {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(()),
        Err(e) if e == "too_large" => {
            return write_http_json(&mut writer, "431 Request Header Fields Too Large", r#"{"error":"Headers exceed 64 KiB"}"#);
        }
        Err(e) => return Err(e),
    };
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_http_json(&mut writer, "400 Bad Request", r#"{"error":"Malformed request line"}"#);
    }
    let method = parts[0];
    let uri = parts[1];

    let mut content_length = 0usize;
    let mut content_type: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut host_hdr: Option<String> = None;
    let mut origin_hdr: Option<String> = None;
    let mut connect = crate::maya::app::connect::Headers::default();
    let mut header_bytes = req_line.len();
    loop {
        let remain = TEFQ_MAX_HEADER_BYTES.saturating_sub(header_bytes);
        let header_line = match read_bounded_line(&mut buf_reader, remain) {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) if e == "too_large" => {
                return write_http_json(
                    &mut writer,
                    "431 Request Header Fields Too Large",
                    r#"{"error":"Headers exceed 64 KiB"}"#,
                );
            }
            Err(e) => return Err(e),
        };
        header_bytes += header_line.len();
        let line = header_line.trim();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(usize::MAX);
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                authorization = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("host") {
                host_hdr = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin_hdr = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("mcp-protocol-version") {
                connect.version = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("mcp-method") {
                connect.method = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("mcp-name") {
                connect.name = Some(v.trim().to_string());
            }
        }
    }

    // Large pictures and videos are read only from someone who has signed in or sent the API key.
    let signed_in = if uri.starts_with("/api/") {
        app.is_some_and(|a| crate::maya::app::signed_in(a, authorization.as_deref()))
    } else {
        api.is_some_and(|a| match &a.api_key {
            Some(key) => bearer_matches(authorization.as_deref(), key),
            None => origin_hdr.is_none(),
        })
    };
    let limit_uri = |signed: bool| if signed { max_body_signed_in(uri) } else { max_body(uri) };
    if content_length > limit_uri(signed_in) {
        if !signed_in && content_length <= limit_uri(true) {
            return write_http_json(&mut writer, "401 Unauthorized", r#"{"error":"Sign in, or send the API key, to send a request this large"}"#);
        }
        return write_http_json(&mut writer, "413 Payload Too Large", validate_tefq_request_limits(uri, content_length, None).err().map_or(r#"{"error":"Request body is too large"}"#, |e| e.1));
    }
    let _big = if content_length > max_body(uri) {
        match BigPlace::take() {
            Some(place) => Some(place),
            None => return write_http_json(&mut writer, "503 Service Unavailable", r#"{"error":"Maya is reading other large requests. Try again in a moment"}"#),
        }
    } else {
        None
    };
    if let Err((status, err_json)) = validate_tefq_request_limits(uri, content_length.min(max_body(uri)), None) {
        return write_http_json(&mut writer, status, err_json);
    }

    // App routes carry their own session sign-in, and are checked before taking the engine lock,
    // so a long agent run never blocks sign-in.
    let for_apps = crate::maya::app::connect::is_route(uri);
    if let Some(app) = app.filter(|_| for_apps || crate::maya::app::is_app_route(uri)) {
        if let Err((status, msg)) = crate::maya::app::check_request_origin_host(app, method, host_hdr.as_deref(), origin_hdr.as_deref()) {
            return write_http_json(&mut writer, status, &serde_json::json!({ "error": msg }).to_string());
        }
        if !for_apps && !signed_in && content_length > 64 * 1024 && uri.starts_with("/api/") {
            return write_http_json(&mut writer, "401 Unauthorized", r#"{"error":"Sign in first"}"#);
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            buf_reader.read_exact(&mut body).map_err(|e| e.to_string())?;
        }
        if for_apps {
            connect.authorization = authorization;
            return crate::maya::app::connect::handle(app, method, &connect, &body, &mut writer);
        }
        return crate::maya::app::handle(app, api.map(|a| &a.engine), method, uri, authorization.as_deref(), &body, &mut writer);
    }

    let Some(api) = api else {
        return write_http_json(&mut writer, "503 Service Unavailable", r#"{"error":"No model loaded"}"#);
    };
    // Without a key, any web page could POST here (browsers send no-cors POSTs, and DNS rebinding
    // dodges the Host). Real API clients send no Origin; browsers always do on POST.
    if api.api_key.is_none() && (origin_hdr.is_some() || (host_hdr.is_some() && !is_loopback_host(host_hdr.as_deref()))) {
        return write_http_json(&mut writer, "403 Forbidden", r#"{"error":"Browser requests need an API key"}"#);
    }
    if let Some(key) = &api.api_key {
        if !uri.starts_with("/health") && !bearer_matches(authorization.as_deref(), key) {
            return write_http_json(&mut writer, "401 Unauthorized", r#"{"error":"Missing or invalid API key"}"#);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        buf_reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    if method == "POST" && uri.starts_with("/v1/audio/transcriptions") {
        let Some(app_state) = app else {
            return write_http_json(
                &mut writer,
                "503 Service Unavailable",
                r#"{"error":"Voice is not set up. Choose a speech model in Settings"}"#,
            );
        };
        let wav = extract_multipart_file(content_type.as_deref(), &body).unwrap_or(body);
        return match app_state.transcribe_wav(&wav) {
            Ok((text, _)) => write_http_json(&mut writer, "200 OK", &json!({ "text": text }).to_string()),
            Err((status, msg)) => write_http_json(&mut writer, status.line(), &json!({ "error": msg }).to_string()),
        };
    }

    if method == "GET" && uri.starts_with("/health") {
        let payload = json!({ "status": "ok", "model": api.model() }).to_string();
        return write_http_json(&mut writer, "200 OK", &payload);
    }

    if method == "GET" && uri.starts_with("/v1/models") {
        let current = api.model();
        let mut ids = app.map(|a| a.model_ids()).unwrap_or_default();
        // The model in use may be outside the models folder.
        if !current.is_empty() && !ids.contains(&current) {
            ids.insert(0, current.clone());
        }
        let loaded = api.is_loaded();
        let data: Vec<Value> = ids.iter().map(|id| json!({ "id": id, "object": "model", "owned_by": "sri", "loaded": loaded && *id == current })).collect();
        let payload = json!({ "object": "list", "data": data }).to_string();
        return write_http_json(&mut writer, "200 OK", &payload);
    }

    if method == "POST" && uri.starts_with("/v1/chat/completions") {
        let req: OpenAiChatRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                let err_json = json!({ "error": format!("Invalid JSON: {e}") }).to_string();
                return write_http_json(&mut writer, "400 Bad Request", &err_json);
            }
        };
        if req.messages.is_empty() {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                r#"{"error":"messages must not be empty"}"#,
            );
        }
        let max_tokens = req.max_tokens.unwrap_or(256);
        if let Err((status, err_json)) = validate_tefq_request_limits(uri, 0, Some(max_tokens)) {
            return write_http_json(&mut writer, status, err_json);
        }
        let temperature = req.temperature.unwrap_or(0.0).max(0.0);
        let greedy = temperature <= 1e-6;
        let stream = req.stream.unwrap_or(false);

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let refused = |r: crate::maya::app::Refusal| (r.status.line(), r.body.to_string());
        let current = api.model();
        let named = match asked_model(req.model.as_deref(), &current, &[]) {
            Asked::Any => None,
            Asked::Model(id) => Some(id),
            Asked::Unknown => {
                let ids = app.map(|a| a.model_ids()).unwrap_or_default();
                let Asked::Model(id) = asked_model(req.model.as_deref(), &current, &ids) else {
                    return write_http_json(&mut writer, "404 Not Found", r#"{"error":"No such model. GET /v1/models lists the ones on this computer; \"maya\" means the one in use"}"#);
                };
                Some(id)
            }
        };
        // Loads the model this request names, if another one is in use. The caller holds the model.
        let bring = |st: &mut TefqServerState| match (&named, app) {
            (Some(id), Some(app)) if *id != api.model() => crate::maya::app::switch_for_api(app, st, id).map_err(refused),
            (Some(id), None) if *id != api.model() => Err(("409 Conflict", r#"{"error":"The model was changed"}"#.to_string())),
            _ => Ok(()),
        };
        let answered = std::cell::RefCell::new(current);
        let chunk = |delta: Value, finish: Value| {
            json!({
                "id": format!("chatcmpl-sri-{created}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": *answered.borrow(),
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            })
        };
        // Text that could be the start of a stop word waits until the next piece settles it.
        let hold = longest_stop(req.stop.as_ref()).saturating_sub(1);
        let (mut full, mut sent, mut stopped) = (String::new(), 0usize, false);
        let profile = RuntimeProfile::default();
        let mut effective_msgs = Vec::with_capacity(req.messages.len() + 2);
        effective_msgs.push(OpenAiChatMessage {
            role: "system".to_string(),
            content: profile.system_preamble,
        });
        if let Some(hint) = req.tools.as_deref().and_then(format_tools_hint) {
            effective_msgs.push(OpenAiChatMessage {
                role: "system".to_string(),
                content: hint,
            });
        }
        effective_msgs.extend(req.messages.iter().cloned());
        // Which model answers decides who reads the pictures and sound clips.
        let has_media = !last_message_images(&body).is_empty() || !last_message_audio(&body).is_empty();
        if has_media && named.as_ref().is_some_and(|id| *id != api.model()) {
            let Ok(mut guard) = crate::maya::app::acquire_engine(&api.queue, None, &api.engine, |_| !writer.gone()) else {
                return Ok(());
            };
            if let Err((status, body)) = bring(&mut guard) {
                return write_http_json(&mut writer, status, &body);
            }
        }
        // Pictures and sound clips are read before the model is taken, so others can use it meanwhile.
        let eyes = app.filter(|a| a.pictures());
        let mut urls = if eyes.is_some() { last_message_images(&body) } else { Vec::new() };
        let videos = last_message_video(&body);
        // Nobody is here to press a button, so media never goes online and a model that can't see says so.
        if eyes.is_none() && (!videos.is_empty() || !last_message_images(&body).is_empty()) {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                r#"{"error":"The model in use can't see pictures or video. Ask for one that can (GET /v1/models lists them); media is never sent online"}"#,
            );
        }
        let mut video_note = None;
        if let (Some(app), false) = (eyes, videos.is_empty()) {
            if videos.len() > 1 || !urls.is_empty() {
                return write_http_json(&mut writer, "400 Bad Request", r#"{"error":"Send pictures or one video in a message, not both"}"#);
            }
            let Some(bytes) = videos[0].strip_prefix("data:").and_then(|d| d.split_once(";base64,")).and_then(|(_, b)| crate::maya::app::decode_b64_public(b)) else {
                return write_http_json(&mut writer, "400 Bad Request", r#"{"error":"A video must be sent as a data: URL"}"#);
            };
            let Some(python) = app.python() else {
                return write_http_json(&mut writer, "503 Service Unavailable", r#"{"error":"Video needs Python, which is not set up"}"#);
            };
            match crate::maya::media::video_frames(&bytes, &python) {
                Ok(frames) => {
                    let at: Vec<String> = frames.iter().map(|(t, _)| format!("{t:.1} s")).collect();
                    video_note = Some(format!("(The pictures are frames of one video, at {}.)", at.join(", ")));
                    urls = frames.iter().map(|(_, j)| format!("data:image/jpeg;base64,{}", crate::maya::passkey::b64url(j).replace('-', "+").replace('_', "/"))).collect();
                }
                Err(e) => return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string()),
            }
        }
        let clips = if eyes.is_some() { last_message_audio(&body) } else { Vec::new() };
        let seen = match eyes {
            Some(app) if !urls.is_empty() || !clips.is_empty() => {
                let images = match crate::maya::app::decode_images(&urls, if video_note.is_some() { 8 } else { crate::maya::app::MAX_CHAT_IMAGES }) {
                    Ok(i) => i,
                    Err(e) => return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": format!("{e} (as a data: URL)") }).to_string()),
                };
                let audio = match crate::maya::app::decode_audio(&clips) {
                    Ok(a) => a,
                    Err(e) => return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string()),
                };
                let mut turns: Vec<(String, String)> = effective_msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
                if let Some(last) = turns.last_mut() {
                    let mut s = last.1.trim_end();
                    loop {
                        let before = s;
                        s = s.strip_suffix(AUDIO_NOTE).unwrap_or(s).trim_end();
                        s = s.strip_suffix(IMAGE_NOTE).unwrap_or(s).trim_end();
                        if s == before {
                            break;
                        }
                    }
                    last.1 = s.to_string();
                    if let Some(n) = &video_note {
                        last.1 = format!("{n}\n{}", last.1);
                    }
                }
                match app.look(turns, images, audio, &mut || !writer.gone()) {
                    Ok(look) => Some((app, look)),
                    Err(_) if writer.gone() => return Ok(()),
                    Err(e) if e == crate::maya::app::NO_EARS => {
                        return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string());
                    }
                    Err(e) => {
                        crate::maya::log::error(&format!("reading media failed: {e}"));
                        return write_http_json(&mut writer, "500 Internal Server Error", r#"{"error":"The picture or sound clip could not be read; see server log"}"#);
                    }
                }
            }
            _ => None,
        };
        let kept = || api.queue.open_to(None).map_err(|e| json!({ "error": e }).to_string());
        if let Err(body) = kept() {
            return write_http_json(&mut writer, "503 Service Unavailable", &body);
        }
        let (res, context_len) = {
            let Ok(mut guard) = crate::maya::app::acquire_engine(&api.queue, None, &api.engine, |_| !writer.gone()) else {
                return Ok(()); // the caller left while waiting
            };
            // It may have been kept for a goal while this request waited.
            if let Err(body) = kept() {
                return write_http_json(&mut writer, "503 Service Unavailable", &body);
            }
            if let Err((status, body)) = bring(&mut guard) {
                return write_http_json(&mut writer, status, &body);
            }
            if let Err(e) = guard.ensure_loaded() {
                return write_http_json(&mut writer, "503 Service Unavailable", &json!({ "error": e }).to_string());
            }
            answered.replace(api.model());
            let eff_temp = req.temperature.unwrap_or(profile.temperature).max(0.0);
            let cfg = TefqGenerateConfig {
                max_tokens,
                greedy: greedy && req.temperature.is_some(),
                temperature: eff_temp,
                seed: 42,
            };
            let mut on_text = |d: &str| {
                if d.is_empty() {
                    return !writer.gone();
                }
                full.push_str(d);
                let end = apply_stop_sequences(&full, req.stop.as_ref()).len();
                stopped = end < full.len();
                if stream {
                    let mut safe = if stopped { end } else { full.len().saturating_sub(hold) };
                    while !full.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    if safe > sent {
                        if sent == 0 && writer.write_all(SSE_HEAD).is_err() {
                            return false;
                        }
                        let ev = chunk(json!({ "role": "assistant", "content": &full[sent..safe] }), Value::Null);
                        sent = safe;
                        if writer.write_all(format!("data: {ev}\n\n").as_bytes()).and_then(|()| writer.flush()).is_err() {
                            return false;
                        }
                    }
                }
                !stopped && !writer.gone()
            };
            match guard.engine_mut() {
                Ok(engine) => {
                    let gen_res = engine.set_steering(Vec::new()).and_then(|()| {
                        if let Some((app, look)) = &seen {
                            app.still_in_use(look)?;
                        }
                        engine.chat(&effective_msgs, seen.as_ref().map(|(_, l)| &l.seen), &cfg, Some(&mut on_text))
                    });
                    (gen_res, engine.context_len())
                }
                Err(e) => (Err(e), 0),
            }
        };
        let res = match res {
            Ok(r) => r,
            Err(e) if e.starts_with(crate::tefq_engine::PROMPT_TOO_LONG) => {
                return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string());
            }
            Err(e) if sent == 0 && !clips.is_empty() && (e.contains("can't hear") || e.to_ascii_lowercase().contains("audio")) => {
                return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": crate::maya::app::NO_EARS }).to_string());
            }
            Err(e) => {
                crate::maya::log::error(&format!("generation failed: {e}"));
                if sent > 0 {
                    let ev = json!({ "error": "Generation failed; see server log" });
                    return writer.write_all(format!("data: {ev}\n\n").as_bytes()).map_err(|e| e.to_string());
                }
                return write_http_json(
                    &mut writer,
                    "500 Internal Server Error",
                    r#"{"error":"Generation failed; see server log"}"#,
                );
            }
        };

        let total_accesses =
            (res.telemetry.store.hot_hits + res.telemetry.store.warm_hits + res.telemetry.store.cold_reads)
                .max(1) as f64;
        let hit_rate = (res.telemetry.store.hot_hits + res.telemetry.store.warm_hits) as f64
            / total_accesses;
        let completion_tokens = res.generated_count;
        let prompt_tokens = res.telemetry.prefill_tokens;
        let finish_reason = if !stopped && (completion_tokens >= max_tokens || prompt_tokens + completion_tokens >= context_len) {
            "length"
        } else {
            "stop"
        };
        let reply_text = apply_stop_sequences(&res.text, req.stop.as_ref());
        let x_sri = json!({
            "mode": res.telemetry.mode,
            "decode_tok_per_sec": res.telemetry.decode_tok_per_sec,
            "prefill_tok_per_sec": res.telemetry.prefill_tok_per_sec,
            "hot_warm_hit_rate": hit_rate,
            "hot_hits": res.telemetry.store.hot_hits,
            "warm_hits": res.telemetry.store.warm_hits,
            "cold_reads": res.telemetry.store.cold_reads,
            "d2h_demotions": res.telemetry.store.d2h_demotions,
        });

        if stream {
            if sent == 0 {
                writer.write_all(SSE_HEAD).map_err(|e| e.to_string())?;
            }
            // What was held back, or the whole text if nothing was sent yet.
            let rest = reply_text.get(sent..).unwrap_or_default();
            if !rest.is_empty() {
                let ev = chunk(json!({ "role": "assistant", "content": rest }), Value::Null);
                writer.write_all(format!("data: {ev}\n\n").as_bytes()).map_err(|e| e.to_string())?;
            }
            let mut last = chunk(json!({}), json!(finish_reason));
            last["usage"] = json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            });
            last["x_sri"] = x_sri;
            writer
                .write_all(format!("data: {last}\n\ndata: [DONE]\n\n").as_bytes())
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }

        let resp_json = json!({
            "id": format!("chatcmpl-sri-{created}"),
            "object": "chat.completion",
            "created": created,
            "model": *answered.borrow(),
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply_text },
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "x_sri": x_sri,
        })
        .to_string();
        return write_http_json(&mut writer, "200 OK", &resp_json);
    }

    write_http_json(&mut writer, "404 Not Found", r#"{"error":"Not Found"}"#)
}

/// Refuses to expose the server beyond this machine unless an API key is configured.
pub fn check_bind_policy(host: &str, api_key: Option<&str>) -> Result<(), String> {
    let loopback = host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if !loopback && api_key.is_none_or(|k| k.len() < 16) {
        return Err(format!(
            "Refusing to bind {host} without an API key: set SRI_API_KEY (at least 16 chars) or use --host 127.0.0.1"
        ));
    }
    Ok(())
}

/// Takes the server's address. Done before the model is loaded, so a second start fails at once
/// instead of loading a second copy next to the first.
pub fn bind(host: &str, port: u16) -> Result<TcpListener, String> {
    TcpListener::bind((host, port)).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AddrInUse {
            format!("Port {port} is in use: Maya is probably already running. Close it first or use --port")
        } else {
            format!("Cannot listen on {host}:{port}: {e}")
        }
    })
}

/// Starts the default-build OpenAI-compatible HTTP server on `listener` (see `bind`).
pub fn serve_tefq(
    state: Arc<Mutex<TefqServerState>>,
    app: Option<Arc<crate::maya::app::AppState>>,
    listener: TcpListener,
) -> Result<(), String> {
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let api = ApiState::new(state, app.as_deref());
    check_bind_policy(&addr.ip().to_string(), api.api_key.as_deref())?;
    println!(
        "sri server listening on http://{addr} (model={}, auth={})",
        api.model(),
        if api.api_key.is_some() { "bearer" } else { "off" }
    );
    println!("  - POST /v1/chat/completions");
    println!("  - GET  /v1/models");
    println!("  - GET  /health");
    if app.is_some() {
        println!("Maya app: open http://{addr}/ in your browser");
    }

    if let Some(app) = app.clone() {
        let engine = Arc::clone(&api.engine);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(15));
            app.run_waiting_goals(&engine);
            app.unload_if_idle(&engine, std::time::Instant::now());
        });
    }

    // Each connection gets a thread; cap them so a flood can't exhaust threads or memory.
    const MAX_CONNECTIONS: usize = 128;
    let open = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                use std::sync::atomic::Ordering;
                if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    open.fetch_sub(1, Ordering::SeqCst);
                    let _ = write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"Too many connections"}"#);
                    continue;
                }
                // Frees the slot even if the handler panics.
                struct Slot(Arc<std::sync::atomic::AtomicUsize>);
                impl Drop for Slot {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                let slot = Slot(Arc::clone(&open));
                // Idle or slow clients must not pin a thread forever.
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
                let api_clone = api.clone();
                let app_clone = app.clone();
                // `thread::spawn` would panic, and end the server, if Windows cannot start a thread.
                let started = std::thread::Builder::new().spawn(move || {
                    if let Ok(reader_clone) = stream.try_clone() {
                        let closer = stream.try_clone();
                        let _ = handle_tefq_http_connection(&api_clone, app_clone.as_deref(), reader_clone, stream);
                        // A helper started meanwhile holds a copy of this connection, so letting go
                        // of ours would not end it and the client would wait forever.
                        if let Ok(c) = closer {
                            let _ = c.shutdown(std::net::Shutdown::Write);
                        }
                    }
                    drop(slot);
                });
                if let Err(e) = started {
                    crate::maya::log::error(&format!("connection dropped: {e}"));
                }
            }
            Err(e) => crate::maya::log::error(&format!("Server accept error: {e}")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tefq_server_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_tefq_request_parse_and_chatml_format() {
        let raw = r#"{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hi"}],"max_tokens":32,"temperature":0.0,"stream":false}"#;
        let req: OpenAiChatRequest = serde_json::from_str(raw).expect("parse request");
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.max_tokens, Some(32));
        let formatted = format_chat_prompt(&req.messages, "qwen3moe");
        assert_eq!(
            formatted,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn test_olmoe_uses_tulu_chat_format() {
        let msgs = [
            OpenAiChatMessage { role: "system".into(), content: "Be concise.".into() },
            OpenAiChatMessage { role: "user".into(), content: "Hi".into() },
            OpenAiChatMessage { role: "assistant".into(), content: "Hello".into() },
            OpenAiChatMessage { role: "user".into(), content: "Bye".into() },
        ];
        assert_eq!(
            format_chat_prompt(&msgs, "olmoe"),
            "<|endoftext|><|system|>\nBe concise.\n<|user|>\nHi\n<|assistant|>\nHello<|endoftext|>\n<|user|>\nBye\n<|assistant|>\n"
        );
    }

    #[test]
    fn test_bearer_check_and_bind_policy() {
        let key = "0123456789abcdef";
        assert!(bearer_matches(Some("Bearer 0123456789abcdef"), key));
        assert!(!bearer_matches(Some("Bearer 0123456789abcdeX"), key));
        assert!(!bearer_matches(Some("Bearer 0123"), key));
        assert!(!bearer_matches(Some("0123456789abcdef"), key));
        assert!(!bearer_matches(None, key));

        assert!(check_bind_policy("127.0.0.1", None).is_ok());
        assert!(check_bind_policy("::1", None).is_ok());
        assert!(check_bind_policy("localhost", None).is_ok());
        assert!(check_bind_policy("0.0.0.0", None).is_err());
        assert!(check_bind_policy("0.0.0.0", Some("short")).is_err());
        assert!(check_bind_policy("0.0.0.0", Some(key)).is_ok());
    }

    #[test]
    fn test_tefq_oversize_and_max_tokens_rejection() {
        assert_eq!(
            validate_tefq_request_limits("/v1/models", TEFQ_MAX_BODY_BYTES + 1, Some(32)),
            Err((
                "413 Payload Too Large",
                r#"{"error":"Request body exceeds 1 MiB limit"}"#,
            ))
        );
        assert_eq!(
            validate_tefq_request_limits("/v1/chat/completions", 128, Some(TEFQ_MAX_TOKENS_CAP + 1)),
            Err((
                "400 Bad Request",
                r#"{"error":"max_tokens must be in 1..=4096"}"#,
            ))
        );
        assert!(validate_tefq_request_limits("/v1/chat/completions", 1024, Some(256)).is_ok());
    }

    #[test]
    fn test_tefq_server_live_smoke_olmoe() {
        let model_dir = std::path::Path::new(r"C:\onep\models\olmoe_tefq");
        let require = std::env::var("SRI_REQUIRE_MODELS").as_deref() == Ok("1");
        if !model_dir.exists() || !crate::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(model_dir) {
            if require {
                panic!("SRI_REQUIRE_MODELS=1 set, but OLMoE TEFQ pack missing");
            }
            return;
        }
        let state = Arc::new(Mutex::new(
            TefqServerState::load(model_dir, TefqLoadOptions::default())
                .expect("load olmoe_tefq for server smoke"),
        ));

        let api = ApiState::new(Arc::clone(&state), None);

        // 1. /health
        let mut out = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /health HTTP/1.1\r\n\r\n".as_slice()),
            &mut out,
        )
        .expect("health");
        assert!(String::from_utf8_lossy(&out).contains("200 OK"));

        // 2. Oversize Content-Length -> 413
        let mut out_413 = Vec::new();
        let req_413 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MEDIA_MAX_BODY_BYTES + 1
        );
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_413.as_bytes()),
            &mut out_413,
        )
        .expect("oversize");
        assert!(String::from_utf8_lossy(&out_413).contains("413 Payload Too Large"));

        // 3. max_tokens > 4096 -> 400
        let body_400 = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":5000}"#;
        let req_400 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body_400.len(),
            body_400
        );
        let mut out_400 = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_400.as_bytes()),
            &mut out_400,
        )
        .expect("bad max_tokens");
        assert!(String::from_utf8_lossy(&out_400).contains("400 Bad Request"));

        // 4. Valid 8-token completion
        let body_ok = r#"{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0.0}"#;
        let req_ok = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body_ok.len(),
            body_ok
        );
        let mut out_ok = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_ok.as_bytes()),
            &mut out_ok,
        )
        .expect("chat completion");
        let resp_str = String::from_utf8_lossy(&out_ok);
        assert!(resp_str.contains("200 OK"));
        let from_page = req_ok.replacen("\r\n", "\r\nOrigin: http://evil.test\r\n", 1);
        let mut out_page = Vec::new();
        handle_tefq_http_connection(&api, None, Cursor::new(from_page.as_bytes()), &mut out_page).expect("web page");
        assert!(String::from_utf8_lossy(&out_page).contains("403 Forbidden"), "a web page must not drive the model without a key");
        assert!(resp_str.contains("x_sri"));
        assert!(resp_str.contains("completion_tokens"));
        assert!(!resp_str.contains("\"router\""));
        assert!(!resp_str.contains("plutchik"));
        assert!(!resp_str.contains("bhav"));
        assert!(!resp_str.contains("vad"));
        assert!(!resp_str.contains("Access-Control-Allow-Origin"));

        // 5. With an API key set: missing key -> 401, /health stays open.
        let api = ApiState { api_key: Some("0123456789abcdef".into()), ..api };
        let mut out_401 = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /v1/models HTTP/1.1\r\n\r\n".as_slice()),
            &mut out_401,
        )
        .expect("unauthorized");
        assert!(String::from_utf8_lossy(&out_401).contains("401 Unauthorized"));
        let mut out_ok_auth = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer 0123456789abcdef\r\n\r\n".as_slice()),
            &mut out_ok_auth,
        )
        .expect("authorized");
        assert!(String::from_utf8_lossy(&out_ok_auth).contains("200 OK"));
        let mut out_health = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /health HTTP/1.1\r\n\r\n".as_slice()),
            &mut out_health,
        )
        .expect("health with key set");
        assert!(String::from_utf8_lossy(&out_health).contains("200 OK"));
    }

    #[test]
    fn test_switching_the_model_and_keeping_the_old_one_when_the_new_one_fails() {
        let base = std::env::temp_dir().join(format!("sri_switch_{}", std::process::id()));
        let (a, b) = (base.join("alpha"), base.join("beta"));
        crate::tefq_engine::tests::write_synthetic_pack(&a, 128);
        crate::tefq_engine::tests::write_synthetic_pack(&b, 128);
        let opts = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
        let mut st = TefqServerState::load(&a, opts).unwrap();
        st.switch_model(&b, |_| Ok(())).unwrap();
        assert_eq!(st.model_id, "beta");
        assert_eq!(st.name.lock().unwrap().as_str(), "beta", "/v1/models follows the switch");

        assert!(st.switch_model(&a, |_| Err("refused".into())).unwrap_err().contains("refused"));
        assert!(st.switch_model(&base.join("missing"), |_| Ok(())).is_err());
        assert_eq!(st.model_id, "beta");
        assert!(st.engine_mut().is_ok(), "the earlier model is loaded again");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_the_model_in_use_is_gone_before_the_next_one_loads() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Old(Arc<AtomicBool>);
        impl Drop for Old {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        impl LocalModel for Old {
            fn model_type(&self) -> &str {
                "old"
            }
            fn gpu_error(&self) -> Option<&str> {
                None
            }
            fn context_len(&self) -> usize {
                1
            }
            fn set_steering(&mut self, _: Vec<crate::tefq_engine::SteeringDelta>) -> Result<(), String> {
                Ok(())
            }
            fn check(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn chat(&mut self, _: &[OpenAiChatMessage], _: Option<&local_model::Seen>, _: &TefqGenerateConfig, _: local_model::OnText) -> Result<crate::tefq_engine::TefqGenerateResult, String> {
                Err("old".into())
            }
        }
        let dir = std::env::temp_dir().join(format!("sri_gone_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&dir, 128);
        let mut st = TefqServerState::empty(TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true });
        let gone = Arc::new(AtomicBool::new(false));
        st.engine = Some(Box::new(Old(Arc::clone(&gone))));
        st.switch_model(&dir, |_| if gone.load(Ordering::SeqCst) { Ok(()) } else { Err("two models at once".into()) }).unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_retrying_the_graphics_card_keeps_the_model_when_it_cannot_switch() {
        let dir = std::env::temp_dir().join(format!("sri_retry_gpu_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&dir, 64);
        let cpu = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
        let mut st = TefqServerState::load(&dir, cpu.clone()).unwrap();
        let started_cpu = Some(crate::tefq_engine::STARTED_WITH_CPU);
        assert_eq!(st.engine().unwrap().gpu_error(), started_cpu);
        assert_eq!(st.retry_gpu().unwrap_err(), crate::tefq_engine::STARTED_WITH_CPU);
        assert_eq!(st.engine().unwrap().gpu_error(), started_cpu, "the running model stays");
        // Without --cpu: on a GPU there is nothing to retry; without one the same reason comes back.
        let mut st = TefqServerState::load(&dir, TefqLoadOptions { force_cpu: false, ..cpu }).unwrap();
        let before = st.engine().unwrap().gpu_error().map(str::to_string);
        let err = st.retry_gpu().unwrap_err();
        match &before {
            None => assert!(err.contains("already using"), "{err}"),
            Some(reason) => assert_eq!(&err, reason),
        }
        assert_eq!(st.engine().unwrap().gpu_error().map(str::to_string), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real server on a free port with a tiny model. The model is returned so a test can hold it.
    fn api(tag: &str, context: usize) -> (Arc<Mutex<TefqServerState>>, u16) {
        api_with(tag, context, None)
    }

    fn api_with(tag: &str, context: usize, app: Option<Arc<crate::maya::app::AppState>>) -> (Arc<Mutex<TefqServerState>>, u16) {
        let dir = std::env::temp_dir().join(format!("sri_api_{tag}_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&dir, context);
        let opts = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
        let state = Arc::new(Mutex::new(TefqServerState::load(&dir, opts).unwrap()));
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let s = Arc::clone(&state);
        std::thread::spawn(move || serve_tefq(s, app, listener));
        ask(port, "GET", "/health", b""); // the server has started before a test takes the model
        (state, port)
    }

    #[test]
    fn test_the_api_says_when_no_model_is_loaded() {
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(Mutex::new(TefqServerState::empty(TefqLoadOptions { force_cpu: true, ..Default::default() })));
        std::thread::spawn(move || serve_tefq(state, None, listener));
        assert!(ask(port, "GET", "/v1/models", b"").contains(r#""data":[]"#));
        for stream in ["true", "false"] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#);
            let r = ask(port, "POST", "/v1/chat/completions", body.as_bytes());
            assert!(r.starts_with("HTTP/1.1 503") && r.contains("No model is loaded"), "{r}");
        }
    }

    #[test]
    #[cfg(windows)]
    fn test_an_answer_ends_while_a_helper_started_during_it_still_runs() {
        let (_state, port) = api_with("helper", 128, None);
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(3))).unwrap();
        s.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        // Like the speech and picture helpers, which stay and get a copy of every inheritable handle.
        let mut helper = std::process::Command::new("ping").args(["-n", "8", "127.0.0.1"]).stdout(std::process::Stdio::piped()).spawn().unwrap();
        s.write_all(b"\r\n").unwrap();
        let ended = s.read_to_end(&mut Vec::new());
        let _ = helper.kill();
        let _ = helper.wait();
        assert!(ended.is_ok(), "the connection stayed open: {ended:?}");
    }

    fn send(port: u16, method: &str, uri: &str, body: &[u8]) -> std::net::TcpStream {
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        s.write_all(format!("{method} {uri} HTTP/1.1\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes()).unwrap();
        let _ = s.write_all(body);
        s
    }

    fn ask(port: u16, method: &str, uri: &str, body: &[u8]) -> String {
        let mut out = Vec::new();
        let _ = send(port, method, uri, body).read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    }

    fn chat(port: u16, content: &str, extra: Value) -> String {
        let mut body = json!({ "messages": [{ "role": "user", "content": content }], "max_tokens": 6, "temperature": 0.0 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        ask(port, "POST", "/v1/chat/completions", body.to_string().as_bytes())
    }

    fn json_of(r: &str) -> Value {
        serde_json::from_str(r.split_once("\r\n\r\n").expect(r).1).expect(r)
    }

    #[test]
    fn test_health_and_models_answer_while_the_model_is_busy() {
        let (state, port) = api("busy", 256);
        let _busy = state.lock().unwrap();
        for uri in ["/health", "/v1/models"] {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || tx.send(ask(port, "GET", uri, b"")));
            let r = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap_or_default();
            assert!(r.starts_with("HTTP/1.1 200"), "{uri} waited for the model: {r}");
        }
    }

    #[test]
    fn test_which_model_an_app_asks_for() {
        let have = ["olmoe_tefq".to_string(), "qwen3_30b_tefq".to_string()];
        let ask = |name| asked_model(name, "olmoe_tefq", &have);
        for any in [None, Some(""), Some("maya"), Some("Maya")] {
            assert_eq!(ask(any), Asked::Any, "{any:?}");
        }
        assert_eq!(ask(Some("OLMoE_tefq")), Asked::Model("olmoe_tefq".into()));
        assert_eq!(ask(Some("qwen3_30b_tefq")), Asked::Model("qwen3_30b_tefq".into()));
        assert_eq!(ask(Some("gpt-9")), Asked::Unknown);
    }

    #[test]
    fn test_an_app_gets_the_model_it_names_and_is_told_which_one_answered() {
        use crate::maya::accounts::AccountKind;
        let root = std::env::temp_dir().join(format!("sri_api_names_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // `api_with` loads sri_api_named_<pid>; the second model lies beside it.
        let first = std::env::temp_dir().join(format!("sri_api_named_{}", std::process::id()));
        let own = root.join("own").join("second");
        crate::tefq_engine::tests::write_synthetic_pack(&own, 1024);
        let mut app = crate::maya::app::AppState::open(root.clone()).unwrap();
        crate::maya::models::add(&root, None, &own.display().to_string()).unwrap();
        app.use_setup(crate::maya::setup::Setup { models_dir: Some(root.join("none")), ..Default::default() });
        app.set_model_dir(&first);
        let app = Arc::new(app);
        let (state, port) = api_with("named", 1024, Some(Arc::clone(&app)));
        let first = first.file_name().unwrap().to_str().unwrap().to_string();
        let listed = || json_of(&ask(port, "GET", "/v1/models", b""))["data"].as_array().unwrap().iter().map(|m| (m["id"].as_str().unwrap().to_string(), m["loaded"] == true)).collect::<Vec<_>>();
        assert_eq!(listed(), [(first.clone(), true), ("second".into(), false)]);
        let answered = |name: &str, stream: bool| {
            let r = chat(port, "a", json!({ "model": name, "stream": stream }));
            let body = r.lines().find_map(|l| l.strip_prefix("data: ")).map(str::to_string);
            body.map_or_else(|| json_of(&r), |b| serde_json::from_str(&b).unwrap())["model"].as_str().unwrap_or(&r).to_string()
        };
        assert_eq!(answered("maya", false), first, "the name it asked with is not repeated");
        assert_eq!((answered("second", false), answered("maya", true)), ("second".into(), "second".into()));
        assert!(listed().contains(&("second".into(), true)));
        let r = chat(port, "a", json!({ "model": "gpt-9" }));
        assert!(r.starts_with("HTTP/1.1 404") && r.contains("/v1/models"), "{r}");
        assert_eq!(crate::maya::setup::load(&root).model, None, "the owner's choice for the next start stays");

        state.lock().unwrap().unload();
        assert!(ask(port, "GET", "/health", b"").starts_with("HTTP/1.1 200"));
        assert!(listed().iter().all(|(_, loaded)| !loaded));
        assert_eq!(answered("SECOND", false), "second", "loaded again for the answer");

        // In an office only an administrator changes the model.
        let mut accounts = crate::maya::accounts::AccountStore::load(&crate::maya::app::AppState::accounts_path(&root)).unwrap();
        accounts.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
        accounts.save(&crate::maya::app::AppState::accounts_path(&root)).unwrap();
        app.account_count(); // reads the accounts again
        crate::tefq_engine::tests::write_synthetic_pack(&root.join("own").join("third"), 1024);
        crate::maya::models::add(&root, None, &root.join("own").join("third").display().to_string()).unwrap();
        assert!(chat(port, "a", json!({ "model": "third" })).starts_with("HTTP/1.1 403"));
        assert_eq!(answered("second", false), "second");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_a_prompt_over_the_context_is_a_client_error() {
        let (_state, port) = api("long", 256);
        let r = chat(port, &"a".repeat(1000), json!({}));
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("too long"), "{r}");
    }

    #[test]
    fn test_one_callers_mood_does_not_reach_the_next() {
        let (_state, port) = api("mood", 1024);
        let used = || json_of(&chat(port, "a plan", json!({})))["usage"]["prompt_tokens"].as_u64().unwrap();
        let before = used();
        for _ in 0..3 {
            chat(port, "This is terrible!!! I am furious and angry, you failed again", json!({}));
        }
        assert_eq!(used(), before, "the same request must build the same prompt");
    }

    #[test]
    fn test_work_stops_when_the_caller_leaves() {
        let (state, port) = api("gone", 4096);
        let body = json!({ "messages": [{ "role": "user", "content": "a" }], "max_tokens": 3500, "temperature": 0.0 }).to_string();
        let s = send(port, "POST", "/v1/chat/completions", body.as_bytes());
        std::thread::sleep(std::time::Duration::from_millis(500));
        assert!(state.try_lock().is_err(), "the answer should still be running");
        drop(s);
        std::thread::sleep(std::time::Duration::from_millis(1000));
        assert!(state.try_lock().is_ok(), "the model still works for a caller who left");
    }

    #[test]
    fn test_stream_sends_pieces_and_matches_the_plain_answer() {
        let (_state, port) = api("stream", 1024);
        let plain = json_of(&chat(port, "a", json!({})))["choices"][0]["message"]["content"].as_str().unwrap().to_string();
        let r = chat(port, "a", json!({ "stream": true }));
        let events: Vec<Value> = r.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str(d).ok()).collect();
        let pieces: Vec<&str> = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
        assert!(pieces.len() > 1, "everything came at the end: {r}");
        assert_eq!(pieces.concat(), plain);
        assert!(r.trim_end().ends_with("data: [DONE]"));
    }

    #[test]
    fn test_stop_words_end_the_answer() {
        let (_state, port) = api("stop", 1024);
        let plain = json_of(&chat(port, "a", json!({ "max_tokens": 12 })));
        let text = plain["choices"][0]["message"]["content"].as_str().unwrap();
        let stop = &text[..2];
        let r = json_of(&chat(port, "a", json!({ "max_tokens": 12, "stop": [stop] })));
        assert_eq!(r["choices"][0]["message"]["content"], "");
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() < 12, "{r}");
        let s = chat(port, "a", json!({ "max_tokens": 12, "stop": [stop], "stream": true }));
        assert!(!s.contains(&format!(r#""content":"{}"#, &stop[..1])), "part of the stop word leaked: {s}");
    }

    #[test]
    fn test_a_panic_while_the_model_is_held_does_not_end_the_api() {
        let (state, port) = api("poison", 1024);
        let s = Arc::clone(&state);
        let _ = std::thread::spawn(move || {
            let _held = s.lock().unwrap();
            panic!("test panic");
        })
        .join();
        assert!(chat(port, "a", json!({})).starts_with("HTTP/1.1 200"));
        assert!(ask(port, "GET", "/health", b"").starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn test_a_large_request_needs_the_key_and_only_two_are_read_at_once() {
        let (state, _port) = api("bigkey", 256);
        let api = ApiState { api_key: Some("0123456789abcdef".into()), ..ApiState::new(Arc::clone(&state), None) };
        let post = |len: usize, auth: &str| {
            let head = format!("POST /v1/chat/completions HTTP/1.1\r\n{auth}Content-Length: {len}\r\n\r\n");
            let mut out = Vec::new();
            // Only the header is supplied: a refusal must come before the body is read.
            let _ = handle_tefq_http_connection(&api, None, Cursor::new(head.into_bytes()), &mut out);
            String::from_utf8_lossy(&out).into_owned()
        };
        let twenty = 20 * 1024 * 1024;
        assert!(post(twenty, "").contains("401 Unauthorized"), "no key, no 20 MiB");
        assert!(post(twenty, "Authorization: Bearer wrongwrongwrong12\r\n").contains("401 Unauthorized"));
        assert!(post(26 * 1024 * 1024, "Authorization: Bearer 0123456789abcdef\r\n").contains("413"), "26 MiB is too much even with the key");
        assert!(post(2 * 1024 * 1024, "").contains("401"), "a stranger's 2 MiB asks for the key before a byte is read");
        assert!(post(26 * 1024 * 1024, "").contains("413"));
        let (a, b) = (BigPlace::take(), BigPlace::take());
        assert!(a.is_some() && b.is_some());
        assert!(post(twenty, "Authorization: Bearer 0123456789abcdef\r\n").contains("503"), "a third waits");
        drop((a, b));
        assert!(BigPlace::take().is_some(), "places are given back");
    }

    #[test]
    fn test_a_model_that_cannot_see_says_so_instead_of_getting_a_note() {
        let (_state, port) = api("noeyes", 256);
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        let body = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "what?" }, { "type": "image_url", "image_url": { "url": png } }] }], "max_tokens": 4 });
        let r = ask(port, "POST", "/v1/chat/completions", body.to_string().as_bytes());
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("can't see pictures or video"), "{r}");
        let video = json!({ "messages": [{ "role": "user", "content": [{ "type": "video_url", "video_url": { "url": "data:video/mp4;base64,AAAA" } }] }], "max_tokens": 4 });
        let r = ask(port, "POST", "/v1/chat/completions", video.to_string().as_bytes());
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("media is never sent online"), "{r}");
    }

    #[test]
    fn test_only_media_routes_take_large_bodies() {
        let (_state, port) = api("large", 256);
        let two_mib = vec![b'x'; 2 * 1024 * 1024];
        let r = ask(port, "POST", "/v1/audio/transcriptions", &two_mib);
        assert!(r.starts_with("HTTP/1.1 503"), "a 60 s recording must reach the voice check: {r}");
        assert_eq!(max_body_signed_in("/v1/chat/completions"), MEDIA_MAX_BODY_BYTES, "it can carry pictures and video");
        assert_eq!(max_body_signed_in("/api/chat"), MEDIA_MAX_BODY_BYTES);
        assert_eq!(max_body("/v1/chat/completions"), TEFQ_MAX_BODY_BYTES, "but not for a stranger");
        assert_eq!(max_body("/api/voice"), max_body("/v1/audio/transcriptions"));
        assert_eq!(max_body("/api/chats/x/rename"), TEFQ_MAX_BODY_BYTES);
    }

    #[test]
    fn test_no_mood_reading_in_the_answer() {
        let (_state, port) = api("leak", 1024);
        for extra in [json!({}), json!({ "stream": true })] {
            let r = chat(port, "I am furious and sad", extra).to_lowercase();
            assert!(r.starts_with("http/1.1 200"), "{r}");
            for word in ["bhav", "plutchik", "\"vad", "valence", "arousal", "anger"] {
                assert!(!r.contains(word), "{word}: {r}");
            }
        }
    }

    #[test]
    fn test_api_and_app_requests_wait_in_one_line() {
        let app = Arc::new(crate::maya::app::AppState::open(std::env::temp_dir().join(format!("sri_api_line_{}", std::process::id()))).unwrap());
        let (_state, port) = api_with("line", 1024, Some(Arc::clone(&app)));
        // The app is first in line, with another model, so only the line can hold the API back.
        let (other, _) = api("line_other", 256);
        let first = crate::maya::app::acquire_engine(&app.engine_queue, None, &other, |_| true).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(chat(port, "a", json!({}))));
        assert!(rx.recv_timeout(std::time::Duration::from_millis(1500)).is_err(), "the API jumped the line");
        drop(first);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap().starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn test_deskdive_multimodal_content_and_tools_deserialize() {
        let payload = json!({
            "model": "olmoe_tefq",
            "messages": [
                { "role": "system", "content": null },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Click the Save button" },
                        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                    ]
                }
            ],
            "tools": [
                { "type": "function", "function": { "name": "desktop_act", "description": "Click or type" } }
            ],
            "stop": ["DONE"]
        });
        let req: OpenAiChatRequest = serde_json::from_value(payload.clone()).expect("multimodal OpenAI request");
        assert_eq!(req.messages[0].content, "");
        assert!(req.messages[1].content.contains("Click the Save button"));
        assert!(req.messages[1].content.contains("screenshot attached"));
        assert!(!req.messages[1].content.contains("AAAA"));
        assert_eq!(last_message_images(payload.to_string().as_bytes()), ["data:image/png;base64,AAAA"]);
        let older = json!({ "messages": [payload["messages"][1], { "role": "user", "content": "and now?" }] });
        assert!(last_message_images(older.to_string().as_bytes()).is_empty(), "only the newest message's pictures are read");
        let hint = format_tools_hint(req.tools.as_deref().unwrap_or(&[])).expect("tools hint");
        assert!(hint.contains("desktop_act"));
        assert_eq!(apply_stop_sequences("click x DONE extra", req.stop.as_ref()), "click x ");
    }

    #[test]
    fn test_deskdive_multipart_audio_is_extracted() {
        let boundary = "----deskdive77";
        let ct = format!("multipart/form-data; boundary={boundary}");
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFfake\r\n--{boundary}--\r\n"
        );
        let extracted = extract_multipart_file(Some(&ct), body.as_bytes()).expect("multipart file");
        assert_eq!(extracted, b"RIFFfake");
    }

    #[test]
    fn test_sound_in_the_newest_message_is_found() {
        let part = json!({ "type": "input_audio", "input_audio": { "data": "UklGRg==", "format": "wav" } });
        let new = json!({ "messages": [{ "role": "user", "content": [part, { "type": "text", "text": "what is this?" }] }] });
        assert_eq!(last_message_audio(new.to_string().as_bytes()), ["UklGRg=="]);
        let old = json!({ "messages": [new["messages"][0], { "role": "user", "content": "and now?" }] });
        assert!(last_message_audio(old.to_string().as_bytes()).is_empty());
        assert!(extract_openai_content_value(&new["messages"][0]["content"]).contains(AUDIO_NOTE));

        let root = std::env::temp_dir().join(format!("sri_api_audio_app_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gguf = root.join("tars");
        std::fs::create_dir_all(&gguf).unwrap();
        std::fs::write(gguf.join("m.gguf"), b"x").unwrap();
        std::fs::write(gguf.join("mmproj-m.gguf"), b"x").unwrap();
        let mut app = crate::maya::app::AppState::open(root.clone()).unwrap();
        app.set_model_dir(&gguf);
        assert!(app.pictures());
        let (_state, port) = api_with("audio", 1024, Some(Arc::new(app)));
        let send = |parts: Value| {
            let body = json!({ "messages": [{ "role": "user", "content": parts }] });
            ask(port, "POST", "/v1/chat/completions", body.to_string().as_bytes())
        };
        let bad = send(json!([{ "type": "input_audio", "input_audio": { "data": "bm90LXdhdg==", "format": "wav" } }]));
        assert!(bad.starts_with("HTTP/1.1 400"), "{bad}");
        let wav = crate::maya::omni::base64_std::encode(&{
            let mut b = vec![0u8; 44];
            b[..4].copy_from_slice(b"RIFF");
            b[8..12].copy_from_slice(b"WAVE");
            b
        });
        let p = json!({ "type": "input_audio", "input_audio": { "data": wav, "format": "wav" } });
        let two = send(json!([p.clone(), p.clone()]));
        assert!(two.starts_with("HTTP/1.1 400"), "{two}");
        let no_ears = send(json!([p, { "type": "text", "text": "hear?" }]));
        assert!(no_ears.starts_with("HTTP/1.1 400") && no_ears.contains("This model can't hear sound clips"), "{no_ears}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

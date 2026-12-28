//! The one place a prompt leaves this computer: run mode, then gateway, then egress log, then HTTPS.

use crate::maya::board::extract::RoutingEnvelope;
use crate::maya::board::Thinking;
use crate::maya::download::{self, Fetch};
use crate::maya::gateway::{self, Caller, EgressEntry, FlagReason, GatewayError, Outbound};
use crate::maya::keys;
use crate::maya::run_mode::{self, RunSettings};
use crate::maya::scrub::Scrubbed;
use std::path::Path;

const MAX_REPLY_BYTES: usize = 1024 * 1024;

pub trait Transport {
    /// POSTs JSON with the key as a bearer token; returns the status and body.
    fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String>;
    /// GETs JSON from a Google API with the key in its header, never in the address.
    fn lookup(&self, _url: &str, _key: &str) -> Result<(u16, String), String> {
        Err("This connection can't search for videos".into())
    }
}

/// A request that isn't waited for any longer once `stop` says so: the person stops or pauses its step, or
/// Offline Lock goes on. A reader that is slow to notice may go on working on it; the person doesn't wait.
// shortcut: the connection is left to time out on its own, close it at once when a provider is slow to notice.
pub struct Stoppable {
    to: std::sync::Arc<dyn Transport + Send + Sync>,
    stop: std::sync::Arc<dyn Fn() -> bool + Send + Sync>,
    dropped: std::sync::atomic::AtomicBool,
}

impl Stoppable {
    pub fn new(to: std::sync::Arc<dyn Transport + Send + Sync>, stop: std::sync::Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        Self { to, stop, dropped: std::sync::atomic::AtomicBool::new(false) }
    }

    pub fn dropped(&self) -> bool {
        self.dropped.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Transport for Stoppable {
    fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String> {
        use std::sync::mpsc::RecvTimeoutError;
        let (done, answer) = std::sync::mpsc::channel();
        let (to, url, key, body) = (self.to.clone(), url.to_string(), key.to_string(), body.to_string());
        std::thread::spawn(move || done.send(to.post(&url, &key, &body)));
        loop {
            match answer.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(r) => return r,
                Err(RecvTimeoutError::Disconnected) => return Err("The request stopped unexpectedly".into()),
                Err(RecvTimeoutError::Timeout) if (self.stop)() => {
                    self.dropped.store(true, std::sync::atomic::Ordering::SeqCst);
                    return Err("Stopped".into());
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

#[derive(Debug)]
pub enum SendError {
    /// The run mode or a missing key says no. Not a violation.
    NotAllowed(String),
    /// The payload broke a rule; the caller must flag the session.
    Flagged(FlagReason),
    /// A password or key was found and replaced. Nothing was sent; it goes only after the person accepts `preview`.
    NeedsReview { preview: String, key: String, provider: String, kinds: Vec<String> },
    /// A private key block with no end: not redactable, not sendable.
    UnclosedKey,
    /// The provider answered 400, 401 or 403: another place gets the same answer, so the step stops with this reason.
    Rejected(String),
    Failed(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Reply {
    pub text: String,
    pub tokens: u32,
}

/// Pictures (or video frames) and one sound clip that go with one message, as the page made them.
#[derive(Clone, Debug, Default)]
pub struct MediaSet {
    pub images: Vec<Vec<u8>>,
    pub audio: Vec<Vec<u8>>,
}

const MAX_MEDIA_BYTES: usize = 4 * 1024 * 1024;
const MAX_MEDIA_IMAGES: usize = 8;

impl MediaSet {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.audio.is_empty()
    }
}

fn has_exif_metadata(bytes: &[u8]) -> bool {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        // Walk JPEG segments to catch APP1/Exif even past 64 KiB.
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            if marker == 0xFF {
                i += 1;
                continue;
            }
            let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if len < 2 || i + 2 + len > bytes.len() {
                break;
            }
            let payload = &bytes[i + 4..i + 2 + len];
            if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
                return true;
            }
            i += 2 + len;
        }
        return false;
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut i = 8usize;
        while i + 12 <= bytes.len() {
            let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
            let chunk = &bytes[i + 4..i + 8];
            if matches!(chunk, b"eXIf" | b"tEXt" | b"iTXt" | b"zTXt") {
                return true;
            }
            if chunk == b"IEND" {
                break;
            }
            let Some(next) = i.checked_add(12).and_then(|v| v.checked_add(len)) else { break };
            if next > bytes.len() {
                break;
            }
            i = next;
        }
        return false;
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut i = 12usize;
        while i + 8 <= bytes.len() {
            let chunk = &bytes[i..i + 4];
            let len = u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
            if matches!(chunk, b"EXIF" | b"XMP ") {
                return true;
            }
            let padded = len.saturating_add(len & 1);
            let Some(next) = i.checked_add(8).and_then(|v| v.checked_add(padded)) else { break };
            if next > bytes.len() {
                break;
            }
            i = next;
        }
        return false;
    }
    bytes.windows(6).any(|w| w == b"Exif\0\0")
}

impl MediaSet {
    /// Why this media may not leave, if it may not: too many, too big, or a camera's data block inside.
    pub fn problem(&self) -> Option<&'static str> {
        let size: usize = self.images.iter().chain(&self.audio).map(Vec::len).sum();
        if self.images.len() > MAX_MEDIA_IMAGES || self.audio.len() > 1 {
            Some("At most 2 pictures or 8 video frames and one sound clip can go online")
        } else if size > MAX_MEDIA_BYTES {
            Some("This media is over 4 MiB, too big to send online")
        } else if self.images.iter().any(|i| has_exif_metadata(i)) {
            Some("A picture still holds its camera data (where and how it was taken), so it can't be sent. Send it again from the page, which redraws it")
        } else if self.images.iter().any(|i| !(i.starts_with(&[0xFF, 0xD8, 0xFF]) || i.starts_with(b"\x89PNG\r\n\x1a\n") || (i.len() >= 12 && &i[0..4] == b"RIFF" && &i[8..12] == b"WEBP"))) {
            Some("Only JPEG, PNG or WebP pictures can be sent online")
        } else {
            None
        }
    }

    /// What stands for exactly this media: a hash, never the bytes.
    pub fn fingerprint(&self) -> String {
        let mut all = Vec::new();
        for m in self.images.iter().chain(&self.audio) {
            all.extend(crate::maya::crypto::sha256(m).unwrap_or_default());
        }
        crate::maya::crypto::sha256(&all).map(|h| crate::maya::crypto::hex(&h)).unwrap_or_default()
    }
}

/// The person's "yes, this once": the only way media gets into a request. Made only by `redeem`.
pub struct MediaGrant(());

/// What a "Send this media online once" button stands for: the person, the place, the exact text and media.
pub fn media_key(owner: &str, to: &str, message: &str, media: &MediaSet) -> String {
    let h = crate::maya::crypto::sha256(format!("media\u{1f}{owner}\u{1f}{to}\u{1f}{message}\u{1f}{}", media.fingerprint()).as_bytes())
        .map(|h| crate::maya::crypto::hex(&h))
        .unwrap_or_default();
    h.chars().take(32).collect()
}

/// Takes the button's key out of `held` (so it works once) if it is still fresh and stands for this exact message.
pub fn redeem(held: &mut std::collections::HashMap<String, std::time::Instant>, key: &str, expected: &str, life: std::time::Duration) -> Option<MediaGrant> {
    let made = held.remove(key)?;
    (made.elapsed() < life && key == expected).then_some(MediaGrant(()))
}

fn request_body_media(model: &str, max_tokens: u32, payload: &str, media: &MediaSet) -> String {
    let mime = |b: &[u8]| if b.starts_with(&[0xFF, 0xD8, 0xFF]) { "image/jpeg" } else if b.starts_with(b"\x89PNG") { "image/png" } else { "image/webp" };
    let b64 = crate::maya::omni::base64_std::encode;
    let mut parts = vec![serde_json::json!({ "type": "text", "text": payload })];
    parts.extend(media.images.iter().map(|i| serde_json::json!({ "type": "image_url", "image_url": { "url": format!("data:{};base64,{}", mime(i), b64(i)) } })));
    parts.extend(media.audio.iter().map(|a| serde_json::json!({ "type": "input_audio", "input_audio": { "data": b64(a), "format": "wav" } })));
    serde_json::json!({ "model": model, "max_tokens": max_tokens, "messages": [{ "role": "user", "content": parts }] }).to_string()
}

/// As `send`, with pictures or a sound clip. The grant is the person's yes for this message only.
#[allow(clippy::too_many_arguments)]
pub fn send_media(
    space: &Path,
    keys_dir: &Path,
    settings: &RunSettings,
    to: &Thinking,
    env: &RoutingEnvelope,
    caller: &Caller,
    ok: Option<&str>,
    max_tokens: u32,
    _grant: MediaGrant,
    media: &MediaSet,
    transport: &dyn Transport,
) -> Result<Reply, SendError> {
    if let Some(why) = media.problem() {
        return Err(SendError::NotAllowed(why.into()));
    }
    send_inner(space, keys_dir, settings, to, env, caller, ok, max_tokens, Some(media), transport)
}

#[allow(clippy::too_many_arguments)]
pub fn send(
    space: &Path,
    keys_dir: &Path,
    settings: &RunSettings,
    to: &Thinking,
    env: &RoutingEnvelope,
    caller: &Caller,
    ok: Option<&str>,
    max_tokens: u32,
    transport: &dyn Transport,
) -> Result<Reply, SendError> {
    send_inner(space, keys_dir, settings, to, env, caller, ok, max_tokens, None, transport)
}

#[allow(clippy::too_many_arguments)]
fn send_inner(
    space: &Path,
    keys_dir: &Path,
    settings: &RunSettings,
    to: &Thinking,
    env: &RoutingEnvelope,
    caller: &Caller,
    ok: Option<&str>,
    max_tokens: u32,
    media: Option<&MediaSet>,
    transport: &dyn Transport,
) -> Result<Reply, SendError> {
    run_mode::allows(settings, to).map_err(|e| SendError::NotAllowed(e.into()))?;
    let key_id = match to {
        Thinking::MyServer { id, .. } => id,
        Thinking::Online { provider, .. } => provider,
        Thinking::None | Thinking::ThisComputer { .. } | Thinking::LocalServer { .. } => {
            return Err(SendError::NotAllowed("This step runs on this computer".into()))
        }
    };
    let info = keys::find(keys_dir, key_id)
        .filter(|k| k.kind.is_model_away())
        .ok_or_else(|| SendError::NotAllowed("That key has been removed".into()))?;

    // The one door: nothing below runs unless `authorize` cleared this text.
    let finding = |verdict: &str, e: &mut EgressEntry| {
        let s = env.scrubbed();
        e.nodes.clone_from(&env.node_ids);
        e.redacted_bytes = s.secret_bytes;
        e.secrets = s.secrets;
        e.secret_kinds = s.secret_kinds.iter().map(|k| (*k).to_string()).collect();
        e.verdict = verdict.into();
    };
    let cleared = match gateway::authorize_scrubbed(caller, to, &[], env.scrubbed(), ok) {
        Ok(c) => c,
        Err(e) => {
            // Every find is on record when it is found, also when the person then cancels. If it
            // can't be recorded, no preview is shown.
            let (verdict, flag, shown) = match &e {
                GatewayError::NeedsRedactionOk { preview, .. } => ("waiting_for_review", None, preview.as_str()),
                GatewayError::UnclosedKey => ("blocked", None, ""),
                GatewayError::Flagged(r) => ("blocked", Some(r), env.payload.as_str()),
                _ => ("", None, ""),
            };
            if !verdict.is_empty() {
                let mut entry = EgressEntry::new(&info.label, shown, flag).map_err(SendError::Failed)?;
                finding(verdict, &mut entry);
                entry.allowed = false;
                entry.agent.clone_from(&caller.agent_id);
                gateway::log_egress(space, &entry).map_err(|e| SendError::Failed(format!("The record of what leaves this computer can't be written, so nothing was sent: {e}")))?;
            }
            return Err(match e {
                GatewayError::NeedsRedactionOk { preview, key, kinds, .. } => SendError::NeedsReview { preview, key, provider: info.label.clone(), kinds },
                GatewayError::UnclosedKey => SendError::UnclosedKey,
                GatewayError::Flagged(r) => SendError::Flagged(r),
                GatewayError::OfflineLocked => SendError::NotAllowed(gateway::OFFLINE_LOCKED.into()),
                GatewayError::NotAllowed(m) => SendError::NotAllowed(m),
                GatewayError::Confidential(n) => SendError::NotAllowed(format!("'{n}' is confidential and stays on this computer")),
                GatewayError::OverBudget { asked, most } => SendError::NotAllowed(format!("This needs about {asked} tokens but only {most} are allowed")),
            });
        }
    };
    let key = keys::secret(keys_dir, key_id).map_err(SendError::NotAllowed)?;
    let body = match media {
        Some(m) => request_body_media(&info.model, max_tokens, cleared.payload(), m),
        None => request_body(&info.model, max_tokens, cleared.payload()),
    };
    // Logged before sending: if it can't be recorded, it doesn't leave.
    let entry = cleared.log_entry(&info.label, &body, &caller.agent_id).map_err(SendError::Failed)?;
    gateway::log_egress(space, &entry).map_err(SendError::Failed)?;

    let url = format!("{}/chat/completions", info.base_url);
    let (status, text) = transport.post(&url, &key, &body).map_err(SendError::Failed)?;
    let mut reply = read_reply(status, &text)?;
    reply.text = Scrubbed { map: env.map.clone(), ..Scrubbed::default() }.restore(&reply.text);
    Ok(reply)
}

/// Video searches with the user's own key: run mode, gateway and egress log as for a prompt.
/// `paths` are fetched side by side; `words` is everything in them that came from the user.
#[allow(clippy::too_many_arguments)]
pub fn videos(
    space: &Path,
    keys_dir: &Path,
    settings: &RunSettings,
    key_id: &str,
    paths: &[String],
    words: &str,
    already_flagged: bool,
    lock: &gateway::OfflineLock,
    transport: &(dyn Transport + Send + Sync),
) -> Result<Vec<serde_json::Value>, SendError> {
    if lock.is_on() {
        return Err(SendError::NotAllowed(gateway::OFFLINE_LOCKED.into()));
    }
    let info = keys::find(keys_dir, key_id)
        .filter(|k| k.kind == keys::ProviderKind::Videos)
        .ok_or_else(|| SendError::NotAllowed("That key has been removed".into()))?;
    run_mode::allows(settings, &Thinking::Online { provider: info.id.clone(), model: info.model.clone() }).map_err(|e| SendError::NotAllowed(e.into()))?;
    let out = Outbound { task: words.to_string(), context: Vec::new(), tools: Vec::new() };
    if let Err(reason) = gateway::check(&out, already_flagged) {
        let entry = EgressEntry::new(&info.label, words, Some(&reason)).map_err(SendError::Failed)?;
        gateway::log_egress(space, &entry).map_err(SendError::Failed)?;
        return Err(SendError::Flagged(reason));
    }
    let key = keys::secret(keys_dir, key_id).map_err(SendError::NotAllowed)?;
    let urls: Vec<String> = paths.iter().map(|p| format!("{}/{p}", info.base_url)).collect();
    for url in &urls {
        let entry = EgressEntry::new(&info.label, url, None).map_err(SendError::Failed)?;
        gateway::log_egress(space, &entry).map_err(SendError::Failed)?;
    }
    let answers: Vec<Result<(u16, String), String>> = std::thread::scope(|s| {
        let running: Vec<_> = urls.iter().map(|url| s.spawn(|| transport.lookup(url, &key))).collect();
        running.into_iter().map(|t| t.join().unwrap_or_else(|_| Err("The search stopped unexpectedly".into()))).collect()
    });
    let read = |a: Result<(u16, String), String>| match a? {
        (200, body) => serde_json::from_str(&body).map_err(|_| "YouTube's answer was unreadable".to_string()),
        (400 | 401 | 403, _) => Err("YouTube refused the key, or its free searches for today are used up".to_string()),
        (s, _) => Err(format!("YouTube answered with error {s}")),
    };
    answers.into_iter().map(read).collect::<Result<_, String>>().map_err(SendError::Failed)
}

/// A model served on this computer. Nothing leaves, so there is no scrubbing and no egress entry.
pub fn ask_local(
    keys_dir: &Path,
    settings: &RunSettings,
    id: &str,
    system: &str,
    user: &str,
    max_tokens: u32,
    transport: &dyn Transport,
) -> Result<Reply, SendError> {
    let info = keys::find(keys_dir, id)
        .filter(|k| k.kind == keys::ProviderKind::LocalServer)
        .ok_or_else(|| SendError::NotAllowed("That local server has been removed".into()))?;
    let to = Thinking::LocalServer { id: info.id.clone(), model: info.model.clone() };
    run_mode::allows(settings, &to).map_err(|e| SendError::NotAllowed(e.into()))?;
    let key = keys::secret(keys_dir, id).map_err(SendError::NotAllowed)?;
    let body = serde_json::json!({
        "model": info.model,
        "max_tokens": max_tokens,
        "messages": [{ "role": "system", "content": system }, { "role": "user", "content": user }],
    })
    .to_string();
    let url = format!("{}/chat/completions", info.base_url);
    let (status, text) = transport.post(&url, &key, &body).map_err(SendError::Failed)?;
    read_reply(status, &text)
}

/// The exact bytes sent, so "what was sent" can be rebuilt and checked against the log's hash.
pub fn request_body(model: &str, max_tokens: u32, payload: &str) -> String {
    serde_json::json!({
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{ "role": "user", "content": payload }],
    })
    .to_string()
}

/// Plain messages only: a provider's error body is not shown, as it may echo the request.
fn read_reply(status: u16, body: &str) -> Result<Reply, SendError> {
    let failed = |m: &str| SendError::Failed(m.to_string());
    match status {
        200 => {}
        400 => return Err(SendError::Rejected("The provider didn't accept this request (error 400).".into())),
        401 | 403 => return Err(SendError::Rejected("The provider refused the key. Check it in Settings.".into())),
        404 => return Err(failed("The provider has no model or address like that. Check them in Settings.")),
        429 => return Err(failed("The provider says to slow down, or the account is out of credit.")),
        s => return Err(SendError::Failed(format!("The provider answered with error {s}."))),
    }
    let v: serde_json::Value = serde_json::from_str(body).map_err(|_| failed("The provider's answer was cut off or unreadable."))?;
    let text = v["choices"][0]["message"]["content"].as_str().filter(|t| !t.is_empty());
    let tokens = v["usage"]["total_tokens"].as_u64().and_then(|t| u32::try_from(t).ok()).unwrap_or(0);
    text.map(|t| Reply { text: t.to_string(), tokens }).ok_or_else(|| failed("The provider sent an empty answer."))
}

/// HTTPS through Windows' own library: certificates are checked and redirects are not followed
/// (a redirect could carry the key to another host).
#[derive(Clone, Default)]
pub struct WinHttp {
    lock: gateway::OfflineLock,
}

impl WinHttp {
    /// Every request it makes first asks `lock`, so with Offline Lock on nothing leaves.
    pub fn new(lock: gateway::OfflineLock) -> Self {
        Self { lock }
    }
}

/// Downloads follow redirects (model hosts use a second address) and carry no key.
#[cfg(windows)]
mod http {
    use windows_sys::Win32::Networking::WinHttp as w;

    pub const DOWN: &str = "Couldn't reach that address. Check the internet connection and the address.";

    struct Handle(*mut core::ffi::c_void);
    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: a non-null handle from WinHTTP, closed once.
            unsafe { w::WinHttpCloseHandle(self.0) };
        }
    }

    fn open(h: *mut core::ffi::c_void) -> Result<Handle, String> {
        if h.is_null() {
            Err(DOWN.into())
        } else {
            Ok(Handle(h))
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// A request whose response headers have arrived. Fields drop in this order: child first.
    pub struct Response {
        request: Handle,
        _connect: Handle,
        _session: Handle,
        lock: super::gateway::OfflineLock,
        local: bool,
    }

    pub fn request(lock: &super::gateway::OfflineLock, verb: &str, url: &str, headers: &str, body: &[u8], follow: bool) -> Result<Response, String> {
        let (secure, rest) = match (url.strip_prefix("https://"), url.strip_prefix("http://")) {
            (Some(rest), _) => (true, rest),
            (None, Some(rest)) => (false, rest),
            _ => return Err("Only https:// addresses are used".into()),
        };
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (h, p.parse::<u16>().map_err(|_| "Bad port in the address")?),
            None => (authority, if secure { 443 } else { 80 }),
        };
        // Before any address lookup: with Offline Lock on, only this computer can be reached.
        if lock.is_on() && (secure || !matches!(host, "127.0.0.1" | "localhost")) {
            return Err(super::gateway::OFFLINE_LOCKED.into());
        }
        // Plain http would show the prompt and key to the network, so it stays on this computer.
        if !secure && (follow || !matches!(host, "127.0.0.1" | "localhost")) {
            return Err("Only https:// addresses are used".into());
        }
        // A proxy must never sit between Maya and a server on this computer.
        let access = if secure { w::WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY } else { w::WINHTTP_ACCESS_TYPE_NO_PROXY };
        let flags = if secure { w::WINHTTP_FLAG_SECURE } else { 0 };
        let (agent, host, verb, path) = (wide("maya"), wide(host), wide(verb), wide(&format!("/{path}")));
        let headers = wide(headers);
        let header_len = if headers.len() > 1 { u32::MAX } else { 0 };
        let len = u32::try_from(body.len()).map_err(|_| "Request too large")?;

        // SAFETY: every string is NUL-terminated and outlives its call, the body is passed with
        // its true length, and handles are closed by `Handle`.
        unsafe {
            let session = open(w::WinHttpOpen(agent.as_ptr(), access, std::ptr::null(), std::ptr::null(), 0))?;
            // A local model may think for minutes before its first byte.
            w::WinHttpSetTimeouts(session.0, 15_000, 15_000, 30_000, if secure { 120_000 } else { 300_000 });
            let connect = open(w::WinHttpConnect(session.0, host.as_ptr(), port, 0))?;
            let request = open(w::WinHttpOpenRequest(connect.0, verb.as_ptr(), path.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), flags))?;
            // Windows never follows https to http; `follow = false` stops every redirect.
            if !follow {
                let never: u32 = w::WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
                if w::WinHttpSetOption(request.0, w::WINHTTP_OPTION_REDIRECT_POLICY, std::ptr::from_ref(&never).cast(), 4) == 0 {
                    return Err(DOWN.into());
                }
            }
            if w::WinHttpSendRequest(request.0, headers.as_ptr(), header_len, body.as_ptr().cast(), len, len, 0) == 0
                || w::WinHttpReceiveResponse(request.0, std::ptr::null_mut()) == 0
            {
                return Err(DOWN.into());
            }
            Ok(Response { request, _connect: connect, _session: session, lock: lock.clone(), local: !secure })
        }
    }

    impl Response {
        pub fn status(&self) -> Result<u16, String> {
            let (mut status, mut size) = (0u32, 4u32);
            // SAFETY: a 4-byte number is asked for and 4 bytes are offered.
            let ok = unsafe {
                w::WinHttpQueryHeaders(self.request.0, w::WINHTTP_QUERY_STATUS_CODE | w::WINHTTP_QUERY_FLAG_NUMBER, std::ptr::null(), std::ptr::from_mut(&mut status).cast(), &mut size, std::ptr::null_mut())
            };
            if ok == 0 {
                return Err(DOWN.into());
            }
            Ok(u16::try_from(status).unwrap_or(0))
        }

        pub fn read(&self, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
            let mut chunk = vec![0u8; 64 * 1024];
            loop {
                // Switched on during a download or an answer: it stops here, and what arrived stays.
                if !self.local && self.lock.is_on() {
                    return Err(super::gateway::OFFLINE_LOCKED.into());
                }
                let mut got = 0u32;
                // SAFETY: the buffer is 64 KiB, the length passed.
                if unsafe { w::WinHttpReadData(self.request.0, chunk.as_mut_ptr().cast(), 64 * 1024, &mut got) } == 0 {
                    return Err("The connection dropped while the answer was arriving.".into());
                }
                if got == 0 {
                    return Ok(());
                }
                sink(&chunk[..got as usize])?;
            }
        }
    }
}

#[cfg(windows)]
fn read_text(response: &http::Response) -> Result<(u16, String), String> {
    let status = response.status()?;
    let mut out = Vec::new();
    response.read(&mut |chunk| {
        out.extend_from_slice(chunk);
        if out.len() > MAX_REPLY_BYTES {
            return Err("The provider's answer was too large.".into());
        }
        Ok(())
    })?;
    Ok((status, String::from_utf8_lossy(&out).into_owned()))
}

#[cfg(windows)]
impl Transport for WinHttp {
    fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String> {
        if key.bytes().any(|b| b < 0x20 || b == 0x7F) {
            return Err("Invalid key characters".into());
        }
        let auth = if key.is_empty() { String::new() } else { format!("\r\nAuthorization: Bearer {key}") };
        let headers = format!("Content-Type: application/json{auth}");
        read_text(&http::request(&self.lock, "POST", url, &headers, body.as_bytes(), false)?)
    }

    fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
        if key.bytes().any(|b| b < 0x20 || b == 0x7F) {
            return Err("Invalid key characters".into());
        }
        read_text(&http::request(&self.lock, "GET", url, &format!("X-Goog-Api-Key: {key}"), &[], false)?)
    }
}

#[cfg(windows)]
impl Fetch for WinHttp {
    fn get(&self, url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
        let range = if from > 0 { format!("Range: bytes={from}-") } else { String::new() };
        let response = http::request(&self.lock, "GET", url, &range, &[], true)?;
        match (response.status()?, from) {
            (206, 1..) | (200, 0) => response.read(sink),
            (200, _) => Err(download::NO_RESUME.into()),
            (s, _) => Err(format!("The site answered with error {s}.")),
        }
    }
}

#[cfg(not(windows))]
impl Transport for WinHttp {
    fn post(&self, _url: &str, _key: &str, _body: &str) -> Result<(u16, String), String> {
        Err("Online models need Windows".into())
    }
}

#[cfg(not(windows))]
impl Fetch for WinHttp {
    fn get(&self, _url: &str, _from: u64, _sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
        Err("Downloads need Windows".into())
    }
}

#[cfg(all(test, windows))]
pub(crate) mod tests {
    use super::*;
    use crate::maya::keys::ProviderKind;
    use crate::maya::run_mode::RunMode;
    use std::cell::RefCell;

    pub(crate) struct Stub {
        pub status: u16,
        pub body: String,
        pub calls: RefCell<Vec<(String, String, String)>>,
    }

    impl Stub {
        pub(crate) fn answering(text: &str) -> Self {
            let body = serde_json::json!({ "choices": [{ "message": { "content": text } }], "usage": { "total_tokens": 7 } });
            Self { status: 200, body: body.to_string(), calls: RefCell::default() }
        }
    }

    impl Transport for Stub {
        fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String> {
            self.calls.borrow_mut().push((url.into(), key.into(), body.into()));
            Ok((self.status, self.body.clone()))
        }
    }

    const KEY: &str = "test-key-000000000000WXYZ";

    struct Set {
        dir: std::path::PathBuf,
        to: Thinking,
    }

    fn set(tag: &str) -> Set {
        let dir = std::env::temp_dir().join(format!("maya_online_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let k = keys::add(&dir, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", KEY).unwrap();
        Set { dir, to: Thinking::Online { provider: k.id, model: "m1".into() } }
    }

    fn env(payload: &str) -> RoutingEnvelope {
        RoutingEnvelope {
            payload: payload.into(),
            node_ids: vec!["c1".into()],
            map: vec![("EMAIL_1".into(), "a@b.com".into())],
            secrets: 0,
            secret_bytes: 0,
            secret_kinds: Vec::new(),
            unclosed_key: false,
        }
    }

    fn caller() -> Caller {
        Caller {
            owner_user_id: "asha".into(),
            workspace_kind: crate::maya::accounts::AccountKind::Personal,
            agent_id: String::new(),
            privacy_tier: gateway::PrivacyTier::Normal,
            token_budget: usize::MAX,
            online_allowed: true,
            session_flagged: false,
            lock: gateway::OfflineLock::default(),
        }
    }

    /// What the scrubber makes of a message, as `online_chat` hands it over.
    fn scrubbed_env(text: &str) -> RoutingEnvelope {
        let s = crate::maya::scrub::scrub(text, &[]);
        RoutingEnvelope { payload: s.text, node_ids: Vec::new(), map: s.map, secrets: s.secrets, secret_bytes: s.secret_bytes, secret_kinds: s.secret_kinds, unclosed_key: s.unclosed_key }
    }

    fn go(s: &Set, mode: RunMode, payload: &str, stub: &Stub) -> Result<Reply, SendError> {
        let settings = RunSettings { mode, no_internet: false };
        send(&s.dir, &s.dir, &settings, &s.to, &env(payload), &caller(), None, 64, stub)
    }

    #[test]
    fn test_offline_sends_nothing_and_does_not_flag() {
        let (s, stub) = (set("offline"), Stub::answering("x"));
        assert!(matches!(go(&s, RunMode::Offline, "hello", &stub), Err(SendError::NotAllowed(_))));
        assert!(stub.calls.borrow().is_empty());
        assert!(gateway::read_egress(&s.dir, 9).is_empty());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_a_secret_is_stopped_and_logged_without_its_text() {
        let (s, stub) = (set("secret"), Stub::answering("x"));
        assert!(matches!(go(&s, RunMode::Online, "password=hunter2", &stub), Err(SendError::Flagged(_))));
        assert!(stub.calls.borrow().is_empty());
        let log = std::fs::read_to_string(s.dir.join("egress.jsonl")).unwrap();
        assert!(log.contains(r#""allowed":false"#) && log.contains("c1") && !log.contains("hunter2"), "{log}");
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    fn send_text(s: &Set, text: &str, ok: Option<&str>, stub: &Stub) -> Result<Reply, SendError> {
        let settings = RunSettings { mode: RunMode::Online, no_internet: false };
        send(&s.dir, &s.dir, &settings, &s.to, &scrubbed_env(text), &caller(), ok, 64, stub)
    }

    /// A connection that must never be used.
    struct Never;

    impl Transport for Never {
        fn post(&self, _: &str, _: &str, _: &str) -> Result<(u16, String), String> {
            panic!("a request reached the transport while Offline Lock was on");
        }
        fn lookup(&self, _: &str, _: &str) -> Result<(u16, String), String> {
            panic!("a search reached the transport while Offline Lock was on");
        }
    }

    #[test]
    fn test_with_the_lock_on_nothing_reaches_the_transport_or_the_real_http() {
        let s = set("locked");
        let lock = gateway::OfflineLock::load(&s.dir);
        lock.set(&s.dir, true, "me", "page").unwrap();
        let on = Caller { lock: lock.clone(), ..caller() };
        let settings = RunSettings { mode: RunMode::Online, no_internet: false };
        let r = send(&s.dir, &s.dir, &settings, &s.to, &env("hello"), &on, None, 64, &Never);
        assert!(matches!(r, Err(SendError::NotAllowed(m)) if m == gateway::OFFLINE_LOCKED));
        let k = keys::add(&s.dir, ProviderKind::Videos, "Tube", "https://www.googleapis.com/youtube/v3", "videos", KEY).unwrap();
        let r = videos(&s.dir, &s.dir, &settings, &k.id, &["search".to_string()], "cats", false, &lock, &Never);
        assert!(matches!(r, Err(SendError::NotAllowed(m)) if m == gateway::OFFLINE_LOCKED));
        // The real transport refuses before any address lookup; this computer stays reachable.
        let real = WinHttp::new(lock.clone());
        assert_eq!(real.post("https://api.example.invalid/v1", "k", "{}").unwrap_err(), gateway::OFFLINE_LOCKED);
        assert_eq!(real.get("https://huggingface.co/x", 0, &mut |_| Ok(())).unwrap_err(), gateway::OFFLINE_LOCKED);
        assert_ne!(real.post("http://127.0.0.1:1/v1", "", "{}").unwrap_err(), gateway::OFFLINE_LOCKED, "loopback is not the internet");
        assert!(gateway::read_egress(&s.dir, 9).is_empty(), "nothing was logged as leaving");
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_a_secret_waits_for_send_redacted_and_nothing_is_sent_by_itself() {
        let (s, stub) = (set("review"), Stub::answering("fine"));
        let text = "my login is password=hunter2 please check";
        let Err(SendError::NeedsReview { preview, key, kinds, .. }) = send_text(&s, text, None, &stub) else { panic!("no preview") };
        assert!(stub.calls.borrow().is_empty(), "nothing is sent without the person's answer");
        assert_eq!(preview, "my login is password=SECRET_1 please check", "the preview is the text that would be sent");
        assert_eq!(kinds, ["password"]);
        // Found, then cancelled: one line, with the kind but never the secret or the preview.
        let log = std::fs::read_to_string(s.dir.join("egress.jsonl")).unwrap();
        assert_eq!(log.lines().count(), 1, "{log}");
        assert!(log.contains("waiting_for_review") && log.contains("password") && !log.contains("hunter2") && !log.contains("SECRET_1"), "{log}");
        // Another message, another person, a wrong key: each is a new preview and nothing is sent.
        assert!(matches!(send_text(&s, "other password=hunter2", Some(&key), &stub), Err(SendError::NeedsReview { .. })));
        assert!(matches!(send_text(&s, text, Some("not-the-key"), &stub), Err(SendError::NeedsReview { .. })));
        let other = Caller { owner_user_id: "ravi".into(), ..caller() };
        let settings = RunSettings { mode: RunMode::Online, no_internet: false };
        assert!(matches!(send(&s.dir, &s.dir, &settings, &s.to, &scrubbed_env(text), &other, Some(&key), 64, &stub), Err(SendError::NeedsReview { .. })));
        assert!(stub.calls.borrow().is_empty());
        // The accepted preview goes, once; what goes holds SECRET_1 and not the password.
        assert!(send_text(&s, text, Some(&key), &stub).is_ok());
        let sent = stub.calls.borrow()[0].2.clone();
        assert!(sent.contains("SECRET_1") && !sent.contains("hunter2"), "{sent}");
        let last = gateway::read_egress(&s.dir, 1).remove(0);
        assert_eq!((last.verdict.as_str(), last.secrets, last.allowed), ("sent_after_review", 1, true));
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_an_unclosed_key_block_has_no_way_to_be_sent() {
        let (s, stub) = (set("unclosed"), Stub::answering("x"));
        let text = "see -----BEGIN RSA PRIVATE KEY-----\nMIIE";
        assert!(matches!(send_text(&s, text, None, &stub), Err(SendError::UnclosedKey)));
        assert!(matches!(send_text(&s, text, Some("anything"), &stub), Err(SendError::UnclosedKey)));
        assert!(stub.calls.borrow().is_empty());
        assert!(std::fs::read_to_string(s.dir.join("egress.jsonl")).unwrap().contains("blocked"));
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_no_preview_is_shown_when_the_find_cannot_be_logged() {
        let (s, stub) = (set("nolog2"), Stub::answering("x"));
        std::fs::create_dir_all(s.dir.join("egress.jsonl")).unwrap();
        assert!(matches!(send_text(&s, "password=hunter2", None, &stub), Err(SendError::Failed(_))));
        assert!(stub.calls.borrow().is_empty());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_nothing_is_sent_when_the_log_cannot_be_written() {
        let (s, stub) = (set("nolog"), Stub::answering("x"));
        std::fs::create_dir_all(s.dir.join("egress.jsonl")).unwrap();
        assert!(matches!(go(&s, RunMode::Hybrid, "hello", &stub), Err(SendError::Failed(_))));
        assert!(stub.calls.borrow().is_empty());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_a_local_server_is_asked_on_this_computer_only() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let served = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            while !String::from_utf8_lossy(&got).contains("\"max_tokens\"") {
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                got.extend_from_slice(&buf[..n]);
            }
            let body = r#"{"choices":[{"message":{"content":"hi"}}]}"#;
            write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            String::from_utf8_lossy(&got).into_owned()
        });
        let s = set("local");
        let k = keys::add(&s.dir, ProviderKind::LocalServer, "Ollama", &format!("http://127.0.0.1:{port}/v1"), "llama3", "").unwrap();
        let offline = RunSettings { mode: RunMode::Offline, no_internet: true };
        let reply = ask_local(&s.dir, &offline, &k.id, "be short", "hello", 16, &WinHttp::default()).unwrap();
        assert_eq!(reply.text, "hi");
        let sent = served.join().unwrap();
        assert!(sent.starts_with("POST /v1/chat/completions") && !sent.contains("Authorization"), "{sent}");
        assert!(gateway::read_egress(&s.dir, 9).is_empty(), "nothing left the computer");
        let online = RunSettings { mode: RunMode::Online, no_internet: false };
        assert!(matches!(ask_local(&s.dir, &online, &k.id, "a", "b", 16, &WinHttp::default()), Err(SendError::NotAllowed(_))));
        assert!(WinHttp::default().post("http://example.com/v1", "", "{}").is_err(), "plain http stays on this computer");
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_the_answer_gets_the_real_names_back() {
        let (s, stub) = (set("restore"), Stub::answering("mail EMAIL_1"));
        assert_eq!(go(&s, RunMode::Online, "mail EMAIL_1", &stub).unwrap(), Reply { text: "mail a@b.com".into(), tokens: 7 });
        let (url, key, body) = stub.calls.borrow()[0].clone();
        assert_eq!((url.as_str(), key.as_str()), ("https://api.example.com/v1/chat/completions", KEY));
        assert!(body.contains(r#""model":"m1""#) && !body.contains("a@b.com"));
        assert!(!std::fs::read_to_string(s.dir.join("egress.jsonl")).unwrap().contains("EMAIL_1"));
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn test_400_and_401_stop_and_429_or_5xx_may_change_place() {
        for status in [400, 401, 403] {
            assert!(matches!(read_reply(status, "x"), Err(SendError::Rejected(_))), "{status}");
        }
        for status in [429, 500, 502, 503] {
            assert!(matches!(read_reply(status, "x"), Err(SendError::Failed(_))), "{status}");
        }
    }

    #[test]
    fn test_bad_answers_become_plain_messages_without_the_key() {
        let s = set("bad");
        for (status, body) in [(401, KEY), (429, "x"), (500, "x"), (200, "{\"choices\":[{\"mess"), (200, ""), (200, "{}")] {
            let stub = Stub { status, body: body.into(), calls: RefCell::default() };
            let (Err(SendError::Failed(msg)) | Err(SendError::Rejected(msg))) = go(&s, RunMode::Online, "hello", &stub) else { panic!("{status} {body}") };
            assert!(!msg.is_empty() && !msg.contains(KEY), "{msg}");
        }
        let _ = std::fs::remove_dir_all(&s.dir);
    }
    /// Needs the internet, so it runs only when asked: `cargo test -- --ignored real_site`.
    /// Reads a list of models and a small text file; no model.
    #[test]
    #[ignore = "uses the internet"]
    fn test_the_real_site_gives_size_hash_and_parts() {
        let found = download::list(&WinHttp::default(), "unsloth/Qwen3-0.6B-GGUF").unwrap();
        found.iter().for_each(|v| println!("{} {} {}", v.name, v.bytes, v.parts.len()));
        assert!(found.len() > 3 && found[0].bytes > 100_000_000 && found.iter().all(download::Variant::checkable));
        let small = download::hf_url("openai/whisper-tiny", "config.json").unwrap();
        let mut all = Vec::new();
        WinHttp::default().get(&small, 0, &mut |c| {
            all.extend_from_slice(c);
            Ok(())
        })
        .unwrap();
        assert!(all.starts_with(b"{"));
        let mut rest = Vec::new();
        WinHttp::default().get(&small, 10, &mut |c| {
            rest.extend_from_slice(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(rest, all[10..], "a stopped download can continue");
    }
}

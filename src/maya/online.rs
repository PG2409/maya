//! The one place a prompt leaves this computer: run mode, then gateway, then egress log, then HTTPS.

use crate::maya::board::extract::RoutingEnvelope;
use crate::maya::board::Thinking;
use crate::maya::download::{self, Fetch, FileInfo};
use crate::maya::gateway::{self, EgressEntry, FlagReason, Outbound};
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

#[derive(Debug)]
pub enum SendError {
    /// The run mode or a missing key says no. Not a violation.
    NotAllowed(String),
    /// The payload broke a rule; the caller must flag the session.
    Flagged(FlagReason),
    Failed(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Reply {
    pub text: String,
    pub tokens: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn send(
    space: &Path,
    keys_dir: &Path,
    settings: &RunSettings,
    to: &Thinking,
    env: &RoutingEnvelope,
    max_tokens: u32,
    already_flagged: bool,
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
    let info = keys::find(keys_dir, key_id).ok_or_else(|| SendError::NotAllowed("That key has been removed".into()))?;

    let out = Outbound { task: env.payload.clone(), context: Vec::new(), tools: Vec::new() };
    if let Err(reason) = gateway::check(&out, already_flagged) {
        let mut entry = EgressEntry::new(&info.label, &env.payload, Some(&reason)).map_err(SendError::Failed)?;
        entry.nodes.clone_from(&env.node_ids);
        gateway::log_egress(space, &entry).map_err(SendError::Failed)?;
        return Err(SendError::Flagged(reason));
    }
    let key = keys::secret(keys_dir, key_id).map_err(SendError::NotAllowed)?;
    let body = request_body(&info.model, max_tokens, &env.payload);
    // Logged before sending: if it can't be recorded, it doesn't leave.
    let mut entry = EgressEntry::new(&info.label, &body, None).map_err(SendError::Failed)?;
    entry.nodes.clone_from(&env.node_ids);
    gateway::log_egress(space, &entry).map_err(SendError::Failed)?;

    let url = format!("{}/chat/completions", info.base_url);
    let (status, text) = transport.post(&url, &key, &body).map_err(SendError::Failed)?;
    let mut reply = read_reply(status, &text).map_err(SendError::Failed)?;
    reply.text = Scrubbed { text: String::new(), map: env.map.clone() }.restore(&reply.text);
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
    transport: &(dyn Transport + Send + Sync),
) -> Result<Vec<serde_json::Value>, SendError> {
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
    read_reply(status, &text).map_err(SendError::Failed)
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
fn read_reply(status: u16, body: &str) -> Result<Reply, String> {
    match status {
        200 => {}
        401 | 403 => return Err("The provider refused the key. Check it in Settings.".into()),
        404 => return Err("The provider has no model or address like that. Check them in Settings.".into()),
        429 => return Err("The provider says to slow down, or the account is out of credit.".into()),
        s => return Err(format!("The provider answered with error {s}.")),
    }
    let v: serde_json::Value = serde_json::from_str(body).map_err(|_| "The provider's answer was cut off or unreadable.".to_string())?;
    let text = v["choices"][0]["message"]["content"].as_str().filter(|t| !t.is_empty());
    let tokens = v["usage"]["total_tokens"].as_u64().and_then(|t| u32::try_from(t).ok()).unwrap_or(0);
    text.map(|t| Reply { text: t.to_string(), tokens }).ok_or_else(|| "The provider sent an empty answer.".into())
}

/// HTTPS through Windows' own library: certificates are checked and redirects are not followed
/// (a redirect could carry the key to another host).
pub struct WinHttp;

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
    }

    pub fn request(verb: &str, url: &str, headers: &str, body: &[u8], follow: bool) -> Result<Response, String> {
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
            Ok(Response { request, _connect: connect, _session: session })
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

        pub fn header(&self, name: &str) -> Option<String> {
            let name = wide(name);
            let mut buf = [0u16; 512];
            let mut size = 1024u32;
            // SAFETY: `size` is the buffer's length in bytes; the name is NUL-terminated.
            let ok = unsafe {
                w::WinHttpQueryHeaders(self.request.0, w::WINHTTP_QUERY_CUSTOM, name.as_ptr(), buf.as_mut_ptr().cast(), &mut size, std::ptr::null_mut())
            };
            (ok != 0).then(|| String::from_utf16_lossy(&buf[..(size as usize / 2).min(512)]))
        }

        pub fn read(&self, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
            let mut chunk = vec![0u8; 64 * 1024];
            loop {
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
        let auth = if key.is_empty() { String::new() } else { format!("\r\nAuthorization: Bearer {key}") };
        let headers = format!("Content-Type: application/json{auth}");
        read_text(&http::request("POST", url, &headers, body.as_bytes(), false)?)
    }

    fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
        read_text(&http::request("GET", url, &format!("X-Goog-Api-Key: {key}"), &[], false)?)
    }
}

#[cfg(windows)]
impl Fetch for WinHttp {
    fn head(&self, url: &str) -> Result<FileInfo, String> {
        const UNKNOWN: &str = "That file wasn't found, or the site didn't say how large it is.";
        // The model host puts the true size and hash on its first answer, before redirecting.
        let first = http::request("HEAD", url, "", &[], false)?;
        let sha256 = first.header("X-Linked-ETag").and_then(|e| download::sha256_of_etag(&e));
        if let Some(bytes) = first.header("X-Linked-Size").and_then(|s| s.trim().parse().ok()) {
            return Ok(FileInfo { bytes, sha256 });
        }
        let last = http::request("HEAD", url, "", &[], true)?;
        let bytes = last.header("Content-Length").and_then(|s| s.trim().parse().ok()).filter(|b| *b > 0);
        match (last.status()?, bytes) {
            (200, Some(bytes)) => Ok(FileInfo { bytes, sha256 }),
            _ => Err(UNKNOWN.into()),
        }
    }

    fn get(&self, url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
        let range = if from > 0 { format!("Range: bytes={from}-") } else { String::new() };
        let response = http::request("GET", url, &range, &[], true)?;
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
    fn head(&self, _url: &str) -> Result<FileInfo, String> {
        Err("Downloads need Windows".into())
    }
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
        RoutingEnvelope { payload: payload.into(), node_ids: vec!["c1".into()], map: vec![("EMAIL_1".into(), "a@b.com".into())] }
    }

    fn go(s: &Set, mode: RunMode, payload: &str, stub: &Stub) -> Result<Reply, SendError> {
        let settings = RunSettings { mode, no_internet: false };
        send(&s.dir, &s.dir, &settings, &s.to, &env(payload), 64, false, stub)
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
        let reply = ask_local(&s.dir, &offline, &k.id, "be short", "hello", 16, &WinHttp).unwrap();
        assert_eq!(reply.text, "hi");
        let sent = served.join().unwrap();
        assert!(sent.starts_with("POST /v1/chat/completions") && !sent.contains("Authorization"), "{sent}");
        assert!(gateway::read_egress(&s.dir, 9).is_empty(), "nothing left the computer");
        let online = RunSettings { mode: RunMode::Online, no_internet: false };
        assert!(matches!(ask_local(&s.dir, &online, &k.id, "a", "b", 16, &WinHttp), Err(SendError::NotAllowed(_))));
        assert!(WinHttp.post("http://example.com/v1", "", "{}").is_err(), "plain http stays on this computer");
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
    fn test_bad_answers_become_plain_messages_without_the_key() {
        let s = set("bad");
        for (status, body) in [(401, KEY), (429, "x"), (500, "x"), (200, "{\"choices\":[{\"mess"), (200, ""), (200, "{}")] {
            let stub = Stub { status, body: body.into(), calls: RefCell::default() };
            let Err(SendError::Failed(msg)) = go(&s, RunMode::Online, "hello", &stub) else { panic!("{status} {body}") };
            assert!(!msg.is_empty() && !msg.contains(KEY), "{msg}");
        }
        let _ = std::fs::remove_dir_all(&s.dir);
    }
    /// Needs the internet, so it runs only when asked: `cargo test -- --ignored real_site`.
    /// Reads sizes, a hash and a small text file; no model.
    #[test]
    #[ignore = "uses the internet"]
    fn test_the_real_site_gives_size_hash_and_parts() {
        let big = download::hf_url("openai/whisper-tiny", "model.safetensors").unwrap();
        let info = WinHttp.head(&big).unwrap();
        println!("model.safetensors: {info:?}");
        assert!(info.bytes > 1_000_000 && info.sha256.is_some());
        let small = download::hf_url("openai/whisper-tiny", "config.json").unwrap();
        let info = WinHttp.head(&small).unwrap();
        println!("config.json: {info:?}");
        let mut all = Vec::new();
        WinHttp.get(&small, 0, &mut |c| {
            all.extend_from_slice(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(all.len() as u64, info.bytes);
        let mut rest = Vec::new();
        WinHttp.get(&small, 10, &mut |c| {
            rest.extend_from_slice(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(rest, all[10..], "a stopped download can continue");
    }
}

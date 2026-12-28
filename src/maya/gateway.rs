//! Privacy gateway (user rule 1): the only path for data leaving this machine.
//!
//! An `Outbound` holds plain task text and user-selected context only. Tool schemas, routing
//! weights, and Shree vectors have no field here, so they cannot be sent. Every check
//! that fails flags the session; a flagged session sends nothing more.

use crate::maya::accounts::{Account, AccountKind, AccountStore};
use crate::maya::board::{ContextNode, Thinking};
use crate::maya::crypto::{hex, sha256};
use crate::maya::scrub::{self, Scrubbed};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub const MAX_OUTBOUND_BYTES: usize = 32 * 1024;

pub struct Outbound {
    pub task: String,
    /// Text the user explicitly selected for this task (e.g. a pasted snippet).
    pub context: Vec<String>,
    /// Tools the caller asked the provider to call. No tool is ever exposed off-machine.
    pub tools: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlagReason {
    SessionAlreadyFlagged,
    UnauthorizedTool(String),
    Oversize(usize),
    Secret(&'static str),
    /// Internal Maya state (moods, traces, affect vectors) found in the payload.
    InternalState(&'static str),
}

impl std::fmt::Display for FlagReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SessionAlreadyFlagged => write!(f, "session is flagged; nothing may leave this machine"),
            Self::UnauthorizedTool(t) => write!(f, "unauthorized tool call '{t}'"),
            Self::Oversize(n) => write!(f, "payload of {n} bytes exceeds {MAX_OUTBOUND_BYTES}"),
            Self::Secret(kind) => write!(f, "payload contains a secret ({kind})"),
            Self::InternalState(m) => write!(f, "payload contains internal Maya state ({m})"),
        }
    }
}

/// Matched against the lowercased payload, so every marker is lowercase. A marker is fine when the
/// value after it was already replaced by `SECRET_n`; any other value (or a block start) stops the message.
const SECRET_MARKERS: &[(&str, &str)] = &[
    ("-----begin", "private key"),
    ("password", "password"),
    ("passwd", "password"),
    ("pwd", "password"),
    ("api_key", "API key"),
    ("api-key", "API key"),
    ("apikey", "API key"),
    ("secret", "secret"),
    ("token", "token"),
    ("authorization: bearer", "bearer token"),
    ("authorization: basic", "basic auth"),
    ("ghp_", "GitHub token"),
    ("gho_", "GitHub token"),
    ("ghu_", "GitHub token"),
    ("ghs_", "GitHub token"),
    ("github_pat_", "GitHub token"),
];

fn is_secret_placeholder(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("SECRET_") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    rest[digits..].chars().next().is_none_or(|c| c.is_whitespace() || "\"',;)".contains(c))
}

/// Whether `marker` occurs in `lower` with a value that is not a stand-in.
fn marker_with_value(payload: &str, lower: &str, marker: &str) -> bool {
    let mut at = 0;
    while let Some(i) = lower[at..].find(marker) {
        let end = at + i + marker.len();
        at = end;
        if matches!(marker, "-----begin" | "ghp_" | "gho_" | "ghu_" | "ghs_" | "github_pat_") {
            return true;
        }
        let rest = payload[end..].trim_start_matches(|c: char| c.is_whitespace() || c == '"' || c == '\'');
        // "Bearer" / "Basic" are their own words: the value follows them.
        let rest = if marker == "authorization: bearer" || marker == "authorization: basic" {
            rest
        } else if let Some(r) = rest.strip_prefix(['=', ':']) {
            r.trim_start_matches(|c: char| c.is_whitespace() || c == '"' || c == '\'')
        } else {
            continue;
        };
        if !rest.is_empty() && !is_secret_placeholder(rest) {
            return true;
        }
    }
    false
}

const INTERNAL_MARKERS: &[&str] = &["[MOOD", "[LEADERBOARD]", "[COACHING", "AffectVector", "plutchik", "shree_profile"];

fn looks_like_sk_key(text: &str) -> bool {
    text.match_indices("sk-").any(|(i, _)| {
        text[i + 3..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').count() >= 20
    })
}

/// The exact payload that may leave, or why the session must be flagged.
pub fn check(out: &Outbound, already_flagged: bool) -> Result<String, FlagReason> {
    if already_flagged {
        return Err(FlagReason::SessionAlreadyFlagged);
    }
    if let Some(t) = out.tools.first() {
        return Err(FlagReason::UnauthorizedTool(t.clone()));
    }
    let mut payload = out.task.trim().to_string();
    for c in &out.context {
        payload.push_str("\n\n");
        payload.push_str(c.trim());
    }
    if payload.len() > MAX_OUTBOUND_BYTES {
        return Err(FlagReason::Oversize(payload.len()));
    }
    let lower = payload.to_ascii_lowercase();
    if let Some((_, kind)) = SECRET_MARKERS.iter().find(|(m, _)| marker_with_value(&payload, &lower, m)) {
        return Err(FlagReason::Secret(kind));
    }
    if looks_like_sk_key(&payload) {
        return Err(FlagReason::Secret("API key"));
    }
    if payload.contains("AKIA") {
        return Err(FlagReason::Secret("AWS key"));
    }
    if let Some(m) = INTERNAL_MARKERS.iter().find(|m| payload.contains(**m)) {
        return Err(FlagReason::InternalState(m));
    }
    Ok(payload)
}

/// One line of the egress log. Holds a hash of the payload, never the payload itself.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EgressEntry {
    pub unix_time: u64,
    pub provider: String,
    pub bytes: usize,
    pub sha256: String,
    pub allowed: bool,
    pub flag: Option<String>,
    /// Which context nodes were in the payload (ids only).
    #[serde(default)]
    pub nodes: Vec<String>,
    /// How many bytes of the message were replaced because they were a password or key.
    #[serde(default)]
    pub redacted_bytes: usize,
    /// How many passwords or keys were found, and what kinds ("API key"). Never the secret itself.
    #[serde(default)]
    pub secrets: usize,
    #[serde(default)]
    pub secret_kinds: Vec<String>,
    /// `sent`, `sent_after_review`, `waiting_for_review` or `blocked`. Empty in old lines.
    #[serde(default)]
    pub verdict: String,
    /// The agent or step that sent it; empty for a chat message.
    #[serde(default)]
    pub agent: String,
}

impl EgressEntry {
    pub fn new(provider: &str, payload: &str, flag: Option<&FlagReason>) -> Result<Self, String> {
        Ok(Self {
            unix_time: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            provider: provider.to_string(),
            bytes: payload.len(),
            sha256: hex(&sha256(payload.as_bytes())?),
            allowed: flag.is_none(),
            flag: flag.map(ToString::to_string),
            nodes: Vec::new(),
            redacted_bytes: 0,
            secrets: 0,
            secret_kinds: Vec::new(),
            verdict: if flag.is_none() { "sent" } else { "blocked" }.to_string(),
            agent: String::new(),
        })
    }
}

// ---------- the one door ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivacyTier {
    Normal,
    /// Whatever this caller reads never goes to a model elsewhere.
    StaysHere,
}

/// Who is asking, and what they may do. Built by the server from the signed-in person.
#[derive(Clone, Debug)]
pub struct Caller {
    pub owner_user_id: String,
    pub workspace_kind: AccountKind,
    pub agent_id: String,
    pub privacy_tier: PrivacyTier,
    pub token_budget: usize,
    pub online_allowed: bool,
    pub session_flagged: bool,
    /// Offline Lock: while on, nothing leaves, whatever else is true.
    pub lock: OfflineLock,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GatewayError {
    /// Offline Lock is on.
    OfflineLocked,
    NotAllowed(String),
    Confidential(String),
    OverBudget { asked: usize, most: usize },
    /// A password or key was found. Nothing is sent until the person accepts `preview`, with `key`.
    NeedsRedactionOk { preview: String, key: String, kinds: Vec<String>, secrets: usize, redacted_bytes: usize },
    /// A key block began and never ended; it can't be redacted safely and has no way to be sent.
    UnclosedKey,
    Flagged(FlagReason),
}

/// Proof that the checks passed. Only `authorize` makes one, and the transport takes nothing else.
#[derive(Debug)]
pub struct Cleared {
    payload: String,
    map: Vec<(String, String)>,
    node_ids: Vec<String>,
    redacted_bytes: usize,
    secrets: usize,
    secret_kinds: Vec<String>,
    after_review: bool,
}

impl Cleared {
    pub fn payload(&self) -> &str {
        &self.payload
    }
    pub fn map(&self) -> &[(String, String)] {
        &self.map
    }
    pub fn node_ids(&self) -> &[String] {
        &self.node_ids
    }
    /// The log line for what is about to be sent.
    pub fn log_entry(&self, provider: &str, sent_bytes: &str, agent: &str) -> Result<EgressEntry, String> {
        let mut e = EgressEntry::new(provider, sent_bytes, None)?;
        e.nodes.clone_from(&self.node_ids);
        e.redacted_bytes = self.redacted_bytes;
        e.secrets = self.secrets;
        e.secret_kinds.clone_from(&self.secret_kinds);
        e.agent = agent.to_string();
        if self.after_review {
            e.verdict = "sent_after_review".into();
        }
        Ok(e)
    }
}

/// What stands for one preview: the person, the place it goes to and the exact text.
pub fn review_key(owner: &str, to: &str, preview: &str) -> String {
    let h = sha256(format!("{owner}\u{1f}{to}\u{1f}{preview}").as_bytes()).map(|h| hex(&h)).unwrap_or_default();
    h.chars().take(32).collect()
}

fn provider_of(to: &Thinking) -> Option<&str> {
    match to {
        Thinking::MyServer { id, .. } => Some(id),
        Thinking::Online { provider, .. } => Some(provider),
        Thinking::None | Thinking::ThisComputer { .. } | Thinking::LocalServer { .. } => None,
    }
}

/// The checks every prompt passes before it can leave, in order: caller, confidential context, budget,
/// secrets, names and paths, size. `ok` is the key of the preview the person accepted, if any.
pub fn authorize(caller: &Caller, to: &Thinking, nodes: &[&ContextNode], payload: &str, terms: &[String], ok: Option<&str>) -> Result<Cleared, GatewayError> {
    // A model on this computer gets the text as it is.
    let clean = if provider_of(to).is_none() { Scrubbed { text: payload.to_string(), ..Scrubbed::default() } } else { scrub::scrub(payload, terms) };
    authorize_scrubbed(caller, to, nodes, clean, ok)
}

/// As `authorize`, for text that was already scrubbed in one pass with its neighbours.
pub fn authorize_scrubbed(caller: &Caller, to: &Thinking, nodes: &[&ContextNode], clean: Scrubbed, ok: Option<&str>) -> Result<Cleared, GatewayError> {
    let node_ids = nodes.iter().map(|n| n.id.clone()).collect();
    if provider_of(to).is_some() && caller.lock.is_on() {
        return Err(GatewayError::OfflineLocked);
    }
    let Some(provider) = provider_of(to) else {
        let asked = clean.text.len() / 4;
        if asked > caller.token_budget {
            return Err(GatewayError::OverBudget { asked, most: caller.token_budget });
        }
        return Ok(Cleared { payload: clean.text, map: clean.map, node_ids, redacted_bytes: 0, secrets: 0, secret_kinds: Vec::new(), after_review: false });
    };
    if !caller.online_allowed {
        return Err(GatewayError::NotAllowed("This account may not send anything off this computer".into()));
    }
    if caller.privacy_tier == PrivacyTier::StaysHere {
        return Err(GatewayError::Confidential(caller.agent_id.clone()));
    }
    if let Some(n) = nodes.iter().find(|n| n.confidential) {
        return Err(GatewayError::Confidential(n.id.clone()));
    }
    let asked = clean.text.len() / 4;
    if asked > caller.token_budget {
        return Err(GatewayError::OverBudget { asked, most: caller.token_budget });
    }
    if clean.unclosed_key {
        return Err(GatewayError::UnclosedKey);
    }
    // Checked as it will be sent: a password marker with any other value stops here.
    let out = Outbound { task: clean.text.clone(), context: Vec::new(), tools: Vec::new() };
    let payload = check(&out, caller.session_flagged).map_err(GatewayError::Flagged)?;
    let kinds: Vec<String> = clean.secret_kinds.iter().map(|k| (*k).to_string()).collect();
    let after_review = clean.secrets > 0;
    if after_review {
        let key = review_key(&caller.owner_user_id, provider, &payload);
        if ok != Some(key.as_str()) {
            return Err(GatewayError::NeedsRedactionOk { preview: payload, key, kinds, secrets: clean.secrets, redacted_bytes: clean.secret_bytes });
        }
    }
    Ok(Cleared { payload, map: clean.map, node_ids, redacted_bytes: clean.secret_bytes, secrets: clean.secrets, secret_kinds: kinds, after_review })
}

// ---------- Offline Lock ----------

pub const OFFLINE_LOCKED: &str = "Offline Lock is on, so nothing can reach the internet. Maya stays offline. Other programs, and websites already open, are not affected.";

/// What `offline_lock.json` says. A missing file is off; a damaged one is on.
#[derive(Clone, Debug, PartialEq)]
pub enum LockFile {
    Missing,
    Set { on: bool, by: String, at: u64 },
    Damaged,
}

#[derive(Serialize, Deserialize)]
struct LockJson {
    on: bool,
    by: String,
    at: u64,
}

fn lock_path(root: &Path) -> PathBuf {
    root.join("offline_lock.json")
}

pub fn read_lock(root: &Path) -> LockFile {
    match std::fs::read_to_string(lock_path(root)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => LockFile::Missing,
        Err(_) => LockFile::Damaged,
        Ok(s) => serde_json::from_str::<LockJson>(&s).map_or(LockFile::Damaged, |j| LockFile::Set { on: j.on, by: j.by, at: j.at }),
    }
}

fn lock_wanted(f: &LockFile) -> bool {
    !matches!(f, LockFile::Missing | LockFile::Set { on: false, .. })
}

/// The switch. Cloning it shares the state, so every part of one Maya sees the same answer, while
/// separate tests each have their own. It follows the file too, so `sri offline on` is seen by a running Maya.
#[derive(Clone, Debug, Default)]
pub struct OfflineLock {
    on: Arc<AtomicBool>,
    watch: Option<Arc<(PathBuf, Mutex<Option<SystemTime>>)>>,
}

impl OfflineLock {
    pub fn load(root: &Path) -> Self {
        let lock = Self { on: Arc::new(AtomicBool::new(lock_wanted(&read_lock(root)))), watch: Some(Arc::new((lock_path(root), Mutex::new(None)))) };
        lock.refresh();
        lock
    }

    /// Reads the file again when it changed since the last look.
    fn refresh(&self) {
        let Some(w) = &self.watch else { return };
        let stamp = std::fs::metadata(&w.0).and_then(|m| m.modified()).ok();
        let Ok(mut seen) = w.1.lock() else { return };
        if *seen != stamp {
            *seen = stamp;
            if let Some(root) = w.0.parent() {
                self.on.store(lock_wanted(&read_lock(root)), Ordering::SeqCst);
            }
        }
    }

    pub fn is_on(&self) -> bool {
        self.refresh();
        self.on.load(Ordering::SeqCst)
    }

    /// Switches it, with a line in `offline_lock.jsonl`. Switching off needs that line written first.
    pub fn set(&self, root: &Path, on: bool, by: &str, from: &str) -> Result<(), String> {
        let at = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let line = serde_json::json!({ "unix_time": at, "on": on, "by": by, "from": from }).to_string();
        let audit = (|| {
            std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(root.join("offline_lock.jsonl")).map_err(|e| e.to_string())?;
            f.write_all(format!("{line}\n").as_bytes()).map_err(|e| e.to_string())
        })();
        match (&audit, on) {
            (Err(e), false) => return Err(format!("The record of who switched Offline Lock can't be written, so it stays on: {e}")),
            (Err(e), true) => crate::maya::log::error(&format!("offline lock audit line not written: {e}")),
            _ => {}
        }
        let json = serde_json::to_string(&LockJson { on, by: by.to_string(), at }).map_err(|e| e.to_string())?;
        if let Err(e) = crate::maya::save_file(&lock_path(root), json) {
            if on {
                // Fail closed in memory without calling `refresh()`, which would revert to disk's `false`.
                self.on.store(true, Ordering::SeqCst);
                return Err(format!("Offline Lock is on for now, but could not be saved: {e}"));
            }
            return Err(format!("Offline Lock could not be switched off: {e}"));
        }
        self.on.store(on, Ordering::SeqCst);
        self.refresh();
        Ok(())
    }
}

/// Who may switch Offline Lock off: the person who switched it on; an administrator; and anyone only when
/// nobody on this computer is an administrator and the lock's own account is gone or its file is damaged.
pub fn may_unlock(file: &LockFile, who: &Account, accounts: &AccountStore) -> bool {
    if who.admin {
        return true;
    }
    match file {
        LockFile::Set { by, .. } if *by == who.id => true,
        LockFile::Missing => true,
        LockFile::Set { by, .. } => accounts.by_id(by).is_none() && !accounts.accounts.iter().any(|a| a.admin),
        LockFile::Damaged => !accounts.accounts.iter().any(|a| a.admin),
    }
}

/// What the page shows about the lock for one person.
pub fn lock_view(root: &Path, lock: &OfflineLock, who: &Account, accounts: &AccountStore) -> serde_json::Value {
    let file = read_lock(root);
    let by_me = matches!(&file, LockFile::Set { by, on: true, .. } if *by == who.id);
    serde_json::json!({ "on": lock.is_on(), "by_me": by_me, "may_unlock": may_unlock(&file, who, accounts) })
}

/// The one rule for both the page and `sri offline`: switching on is for anyone signed in; off needs `may_unlock`.
pub fn switch_lock(root: &Path, lock: &OfflineLock, on: bool, who: &Account, accounts: &AccountStore, from: &str) -> Result<(), String> {
    if !on && lock.is_on() && !may_unlock(&read_lock(root), who, accounts) {
        return Err("Only the person who switched Offline Lock on, or an administrator, can switch it off".into());
    }
    lock.set(root, on, &who.id, from)
}

pub fn log_egress(space: &Path, entry: &EgressEntry) -> Result<(), String> {
    std::fs::create_dir_all(space).map_err(|e| format!("Failed to create {}: {e}", space.display()))?;
    let path = space.join("egress.jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
    // One write, so lines from calls that end together never mix.
    f.write_all(format!("{line}\n").as_bytes()).map_err(|e| e.to_string())
}

/// The newest `limit` entries of this space's egress log (empty when nothing ever left).
pub fn read_egress(space: &Path, limit: usize) -> Vec<EgressEntry> {
    let Ok(text) = std::fs::read_to_string(space.join("egress.jsonl")) else {
        return Vec::new();
    };
    let all: Vec<EgressEntry> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    all[all.len().saturating_sub(limit)..].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(task: &str) -> Outbound {
        Outbound { task: task.into(), context: Vec::new(), tools: Vec::new() }
    }

    #[test]
    fn test_clean_payload_passes() {
        let mut o = out("Summarise this paragraph in two lines.");
        o.context.push("Quarterly sales rose in the north region.".into());
        let p = check(&o, false).unwrap();
        assert!(p.contains("Summarise") && p.contains("north region"));
    }

    #[test]
    fn test_every_flag_reason() {
        assert_eq!(check(&out("hi"), true), Err(FlagReason::SessionAlreadyFlagged));
        let mut o = out("hi");
        o.tools.push("shell".into());
        assert_eq!(check(&o, false), Err(FlagReason::UnauthorizedTool("shell".into())));
        assert_eq!(check(&out(&"x".repeat(MAX_OUTBOUND_BYTES + 1)), false), Err(FlagReason::Oversize(MAX_OUTBOUND_BYTES + 1)));
        assert_eq!(check(&out("my password=hunter2"), false), Err(FlagReason::Secret("password")));
        assert_eq!(check(&out("-----BEGIN RSA PRIVATE KEY-----"), false), Err(FlagReason::Secret("private key")));
        assert_eq!(check(&out("use sk-abcdefghijklmnopqrstuvwxyz123"), false), Err(FlagReason::Secret("API key")));
        assert!(check(&out("ask-me later"), false).is_ok(), "'sk-' inside a word with no key is fine");
        assert_eq!(check(&out("[MOOD leader] calm"), false), Err(FlagReason::InternalState("[MOOD")));
        assert_eq!(check(&out("AffectVector(..)"), false), Err(FlagReason::InternalState("AffectVector")));
    }

    fn caller() -> Caller {
        Caller {
            owner_user_id: "asha".into(),
            workspace_kind: AccountKind::Personal,
            agent_id: "step1".into(),
            privacy_tier: PrivacyTier::Normal,
            token_budget: 1000,
            online_allowed: true,
            session_flagged: false,
            lock: OfflineLock::default(),
        }
    }

    fn away() -> Thinking {
        Thinking::Online { provider: "a".into(), model: "m".into() }
    }

    #[test]
    fn test_the_door_refuses_before_anything_is_read() {
        let secret = ContextNode { id: "n1".into(), confidential: true, ..Default::default() };
        assert_eq!(authorize(&caller(), &away(), &[&secret], "hello", &[], None).unwrap_err(), GatewayError::Confidential("n1".into()));
        let flagged = Caller { session_flagged: true, ..caller() };
        assert!(matches!(authorize(&flagged, &away(), &[], "hello", &[], None), Err(GatewayError::Flagged(FlagReason::SessionAlreadyFlagged))));
        let here = Caller { privacy_tier: PrivacyTier::StaysHere, ..caller() };
        assert!(matches!(authorize(&here, &away(), &[], "hello", &[], None), Err(GatewayError::Confidential(_))));
        let no = Caller { online_allowed: false, ..caller() };
        assert!(matches!(authorize(&no, &away(), &[], "hello", &[], None), Err(GatewayError::NotAllowed(_))));
        let small = Caller { token_budget: 2, ..caller() };
        assert!(matches!(authorize(&small, &away(), &[], &"x".repeat(100), &[], None), Err(GatewayError::OverBudget { .. })));
        // A model on this computer sees the text as it is; only the budget and the caller apply.
        let here_model = Thinking::ThisComputer { model: "m".into() };
        let c = authorize(&caller(), &here_model, &[&secret], "password=hunter2 for C:\\a b\\c.txt", &[], None).unwrap();
        assert_eq!(c.payload(), "password=hunter2 for C:\\a b\\c.txt");
    }

    #[test]
    fn test_a_secret_needs_the_previews_own_key_and_a_stand_in_passes_the_check() {
        let Err(GatewayError::NeedsRedactionOk { preview, key, secrets, .. }) = authorize(&caller(), &away(), &[], "use password=hunter2 now", &[], None) else { panic!() };
        assert_eq!((preview.as_str(), secrets), ("use password=SECRET_1 now", 1));
        let ok = authorize(&caller(), &away(), &[], "use password=hunter2 now", &[], Some(&key)).unwrap();
        assert_eq!(ok.payload(), preview, "what is sent is byte for byte the preview");
        // The key is for this text, this person and this place.
        assert!(authorize(&caller(), &away(), &[], "use password=hunter2 later", &[], Some(&key)).is_err());
        // The same preview with another secret behind it is the same preview: the person saw these exact bytes.
        assert!(authorize(&caller(), &away(), &[], "use password=hunter3 now", &[], Some(&key)).is_ok());
        assert!(authorize(&Caller { owner_user_id: "ravi".into(), ..caller() }, &away(), &[], "use password=hunter2 now", &[], Some(&key)).is_err());
        assert!(authorize(&caller(), &Thinking::Online { provider: "b".into(), model: "m".into() }, &[], "use password=hunter2 now", &[], Some(&key)).is_err());
        // A marker with a value that was not replaced stops the message, like an unclosed key.
        assert!(check(&out("password=SECRET_1"), false).is_ok());
        assert_eq!(check(&out("password=hunter2"), false), Err(FlagReason::Secret("password")));
        assert!(check(&out("how do I set a password in this form?"), false).is_ok(), "the word alone is not a secret");
        assert_eq!(authorize(&caller(), &away(), &[], "-----BEGIN PRIVATE KEY-----\nabc", &[], Some("anything")).unwrap_err(), GatewayError::UnclosedKey);
    }

    fn people(admin: bool) -> AccountStore {
        let mut s = AccountStore::default();
        s.add("asha", AccountKind::Personal, "correct horse", 1_000).unwrap();
        s.add("bela", AccountKind::Personal, "battery staple", 1_000).unwrap();
        s.add("ravi", AccountKind::Office, "tin roof rusted", 1_000).unwrap();
        s.find_mut("ravi").unwrap().admin = admin;
        s
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_lock_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn test_who_may_unlock() {
        for admin in [false, true] {
            let s = people(admin);
            let (asha, bela, ravi) = (s.find("asha").unwrap(), s.find("bela").unwrap(), s.find("ravi").unwrap());
            let by_asha = LockFile::Set { on: true, by: asha.id.clone(), at: 1 };
            assert!(may_unlock(&by_asha, asha, &s), "the person who locked");
            assert!(!may_unlock(&by_asha, bela, &s), "a second account can't");
            assert_eq!(may_unlock(&by_asha, ravi, &s), admin, "only an administrator, if there is one");
            // The locker's account is gone: anyone, but only while nobody is an administrator.
            let by_gone = LockFile::Set { on: true, by: "gone".into(), at: 1 };
            assert_eq!(may_unlock(&by_gone, bela, &s), !admin);
            assert_eq!(may_unlock(&LockFile::Damaged, bela, &s), !admin, "damaged file: anyone without an administrator, else the administrator");
            assert!(may_unlock(&LockFile::Damaged, ravi, &s) || !admin);
        }
    }

    #[test]
    fn test_a_missing_file_is_off_a_damaged_one_is_on_and_a_running_maya_follows_the_file() {
        let dir = tmp("file");
        std::fs::create_dir_all(&dir).unwrap();
        let lock = OfflineLock::load(&dir);
        assert!(!lock.is_on());
        std::fs::write(dir.join("offline_lock.json"), "{ not json").unwrap();
        assert!(OfflineLock::load(&dir).is_on(), "damaged means on");
        std::fs::write(dir.join("offline_lock.json"), r#"{"on":true,"by":"x","at":1}"#).unwrap();
        // `sri offline on`, run while Maya is open, is seen by it.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(lock.is_on());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_every_switch_leaves_one_audit_line_and_off_needs_that_line() {
        let dir = tmp("audit");
        let s = people(false);
        let asha = s.find("asha").unwrap();
        let lock = OfflineLock::load(&dir);
        switch_lock(&dir, &lock, true, asha, &s, "page").unwrap();
        assert!(lock.is_on());
        switch_lock(&dir, &lock, false, asha, &s, "command").unwrap();
        assert!(!lock.is_on());
        let log = std::fs::read_to_string(dir.join("offline_lock.jsonl")).unwrap();
        let lines: Vec<serde_json::Value> = log.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2, "{log}");
        assert_eq!((lines[0]["on"].clone(), lines[0]["from"].clone(), lines[1]["on"].clone(), lines[1]["from"].clone()), (true.into(), "page".into(), false.into(), "command".into()));
        assert_eq!(lines[0]["by"], asha.id.as_str());
        // A person who may not unlock is refused, and nothing is written.
        switch_lock(&dir, &lock, true, asha, &s, "page").unwrap();
        let bela = s.find("bela").unwrap();
        assert!(switch_lock(&dir, &lock, false, bela, &s, "page").is_err());
        assert!(lock.is_on());
        assert_eq!(std::fs::read_to_string(dir.join("offline_lock.jsonl")).unwrap().lines().count(), 3);
        // Off is refused when the line can't be written; on still works.
        std::fs::remove_file(dir.join("offline_lock.jsonl")).unwrap();
        std::fs::create_dir(dir.join("offline_lock.jsonl")).unwrap();
        assert!(switch_lock(&dir, &lock, false, asha, &s, "page").is_err());
        assert!(lock.is_on(), "it stays on");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_an_account_cannot_be_made_without_a_password() {
        let mut s = AccountStore::default();
        assert!(s.add("nopw", AccountKind::Personal, "", 1_000).is_err());
        assert!(s.add("short", AccountKind::Personal, "abc", 1_000).is_err());
    }

    #[test]
    fn test_the_door_is_shut_while_the_lock_is_on() {
        let dir = tmp("door");
        let lock = OfflineLock::load(&dir);
        lock.set(&dir, true, "me", "page").unwrap();
        let on = Caller { lock: lock.clone(), ..caller() };
        assert_eq!(authorize(&on, &away(), &[], "hello", &[], None).unwrap_err(), GatewayError::OfflineLocked);
        // A model on this computer is not the internet.
        assert!(authorize(&on, &Thinking::ThisComputer { model: "m".into() }, &[], "hello", &[], None).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_old_log_lines_still_load() {
        let old = r#"{"unix_time":1,"provider":"x","bytes":5,"sha256":"ab","allowed":true,"flag":null}"#;
        let e: EgressEntry = serde_json::from_str(old).unwrap();
        assert_eq!((e.secrets, e.verdict.as_str(), e.agent.as_str()), (0, "", ""));
    }

    #[cfg(windows)]
    #[test]
    fn test_egress_log_holds_hash_not_payload() {
        let dir = std::env::temp_dir().join(format!("maya_egress_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let payload = "the secret plan is in room 42";
        log_egress(&dir, &EgressEntry::new("cloud-x", payload, None).unwrap()).unwrap();
        let reason = FlagReason::Secret("password");
        log_egress(&dir, &EgressEntry::new("cloud-x", "password=x", Some(&reason)).unwrap()).unwrap();
        let raw = std::fs::read_to_string(dir.join("egress.jsonl")).unwrap();
        assert!(!raw.contains("room 42") && !raw.contains("password=x"), "payload text must never be logged");
        let e = read_egress(&dir, 10);
        assert_eq!(e.len(), 2);
        assert!(e[0].allowed && !e[1].allowed);
        assert_eq!(e[0].bytes, payload.len());
        assert_eq!(read_egress(&dir, 1).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

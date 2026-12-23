//! Privacy gateway (user rule 1): the only path for data leaving this machine.
//!
//! An `Outbound` holds plain task text and user-selected context only. Tool schemas, routing
//! weights, and Shree vectors have no field here, so they cannot be sent. Every check
//! that fails flags the session; a flagged session sends nothing more.

use crate::maya::crypto::{hex, sha256};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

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

/// Matched against the lowercased payload, so every marker is lowercase.
const SECRET_MARKERS: &[(&str, &str)] = &[
    ("-----begin", "private key"),
    ("password=", "password"),
    ("password:", "password"),
    ("api_key", "API key"),
    ("apikey", "API key"),
    ("sri_api_key", "API key"),
    ("authorization: bearer", "bearer token"),
    ("ghp_", "GitHub token"),
];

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
    if let Some((_, kind)) = SECRET_MARKERS.iter().find(|(m, _)| lower.contains(m)) {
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
        })
    }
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

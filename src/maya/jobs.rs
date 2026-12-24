//! Background agent jobs (the UI never blocks on a long run), the intent dispatcher for typed or
//! spoken commands, and the learning-playlist parser.

use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Office: Graph1 Leader / Auditor / Follower.
    Agents,
    /// Code team (both spaces).
    CodeFix,
    /// Office canvas: document summary for non-coders.
    Doc,
}

impl JobKind {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "agents" => Self::Agents,
            "code_fix" => Self::CodeFix,
            "doc" => Self::Doc,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agents => "agents",
            Self::CodeFix => "code_fix",
            Self::Doc => "doc",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

pub struct Job {
    pub user_id: String,
    pub kind: JobKind,
    pub title: String,
    pub status: JobStatus,
    pub events: Vec<Value>,
    pub created: u64,
    pub approved_by: Option<String>,
    cancel: bool,
    /// Same request (kind, task and inputs): a repeat while it runs joins this job instead.
    key: u64,
}

const MAX_EVENTS: usize = 2_000;
const KEEP_PER_USER: usize = 30;

#[derive(Default)]
pub struct Jobs {
    map: HashMap<String, Job>,
}

impl Jobs {
    /// This user's queued or running job for the same request, if any. A double submit (Enter
    /// twice, voice plus typing, a client retry) then returns the existing job, never a second run.
    pub fn active_with_key(&self, user_id: &str, key: u64) -> Option<String> {
        self.map
            .iter()
            .find(|(_, j)| j.user_id == user_id && j.key == key && !j.cancel && matches!(j.status, JobStatus::Queued | JobStatus::Running))
            .map(|(id, _)| id.clone())
    }

    pub fn create(&mut self, id: &str, user_id: &str, kind: JobKind, title: &str, created: u64, key: u64) {
        // Forget the oldest finished jobs of this user beyond the limit.
        let mut mine: Vec<(u64, String)> = self
            .map
            .iter()
            .filter(|(_, j)| j.user_id == user_id && !matches!(j.status, JobStatus::Queued | JobStatus::Running))
            .map(|(k, j)| (j.created, k.clone()))
            .collect();
        mine.sort();
        for (_, k) in mine.iter().take(mine.len().saturating_sub(KEEP_PER_USER)) {
            self.map.remove(k);
        }
        let title: String = title.chars().take(80).collect();
        self.map.insert(
            id.to_string(),
            Job { user_id: user_id.to_string(), kind, title, status: JobStatus::Queued, events: Vec::new(), created, approved_by: None, cancel: false, key },
        );
    }

    pub fn set_approved_by(&mut self, id: &str, admin_name: &str) {
        if let Some(j) = self.map.get_mut(id) {
            j.approved_by = Some(admin_name.to_string());
        }
    }

    /// Adds an event; `false` tells the runner to stop (job cancelled or gone).
    pub fn push(&mut self, id: &str, ev: Value) -> bool {
        match self.map.get_mut(id) {
            Some(j) if !j.cancel => {
                if j.events.len() < MAX_EVENTS {
                    j.events.push(ev);
                }
                true
            }
            _ => false,
        }
    }

    pub fn set_status(&mut self, id: &str, status: JobStatus) {
        if let Some(j) = self.map.get_mut(id) {
            j.status = if j.cancel { JobStatus::Cancelled } else { status };
        }
    }

    pub fn cancel(&mut self, user_id: &str, id: &str) -> bool {
        match self.map.get_mut(id) {
            Some(j) if j.user_id == user_id => {
                j.cancel = true;
                true
            }
            _ => false,
        }
    }

    /// Stops this user's jobs, or everyone's.
    pub fn cancel_all(&mut self, user_id: Option<&str>) {
        for j in self.map.values_mut().filter(|j| user_id.is_none_or(|u| u == j.user_id) && matches!(j.status, JobStatus::Queued | JobStatus::Running)) {
            j.cancel = true;
        }
    }

    /// This user's jobs, newest first, without their events.
    pub fn list(&self, user_id: &str) -> Vec<Value> {
        let mut v: Vec<(&String, &Job)> = self.map.iter().filter(|(_, j)| j.user_id == user_id).collect();
        v.sort_by_key(|(_, j)| std::cmp::Reverse(j.created));
        v.iter()
            .map(|(id, j)| {
                // Which agent holds the model right now, for the live "agents running" view.
                let last = |key: &str| j.events.iter().rev().find_map(|e| e.get(key).cloned());
                let live = matches!(j.status, JobStatus::Queued | JobStatus::Running);
                serde_json::json!({
                    "id": id, "kind": j.kind, "title": j.title, "status": j.status, "events": j.events.len(), "created": j.created,
                    "approved_by": j.approved_by,
                    "agent": if live { last("agent") } else { None }, "calls": last("progress"),
                    "error": if matches!(j.status, JobStatus::Failed) { last("error") } else { None },
                    // Stop is honoured between model calls; until then the user sees "Stopping".
                    "stopping": live && j.cancel,
                })
            })
            .collect()
    }

    /// Events after index `after` of one of this user's jobs.
    pub fn events(&self, user_id: &str, id: &str, after: usize) -> Option<Value> {
        let j = self.map.get(id).filter(|j| j.user_id == user_id)?;
        Some(serde_json::json!({ "status": j.status, "kind": j.kind, "next": j.events.len(), "events": j.events.get(after..).unwrap_or(&[]) }))
    }
}

/// What a typed or spoken command asks for. Several requests in one sentence become several jobs.
#[derive(Debug, PartialEq, Eq)]
pub enum Intent {
    Job(JobKind, String),
    /// A learning plan, which runs as a goal.
    Learn(String),
    Chat(String),
}

pub fn classify(text: &str) -> Vec<Intent> {
    let lower = text.to_ascii_lowercase();
    let mut parts: Vec<String> = vec![lower.clone()];
    for sep in [" and also ", " and then ", " also ", ". then ", "; "] {
        parts = parts.iter().flat_map(|p| p.split(sep).map(str::to_string).collect::<Vec<_>>()).collect();
    }
    // Keep the user's original casing for each part.
    let mut out = Vec::new();
    let mut cursor = 0;
    for p in parts.iter().map(|p| p.trim()).filter(|p| !p.is_empty()) {
        let start = lower[cursor..].find(p).map(|i| i + cursor).unwrap_or(cursor);
        let end = (start + p.len()).min(text.len());
        let original = text.get(start..end).unwrap_or(p).trim().to_string();
        cursor = end;
        let words: Vec<&str> = p.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect();
        // Whole words only ("learning rate", "fixed income" are not requests); phrases match as text.
        let has = |list: &[&str]| list.iter().any(|w| if w.contains(' ') { p.contains(w) } else { words.contains(w) });
        // A question is answered in chat; it never starts an agent.
        if matches!(words.first(), Some(&("what" | "what's" | "why" | "who" | "whose" | "where" | "which" | "how" | "is" | "are" | "was" | "does" | "did" | "explain" | "define"))) || p.starts_with("tell me ")
            // "When it crashes, fix it" and "do a bug fix" are requests, not questions.
            || (matches!(words.first(), Some(&("when" | "do"))) && p.ends_with('?') && !words.contains(&"fix"))
        {
            out.push(Intent::Chat(original));
            continue;
        }
        // A bare "youtube" or "video" is a search or a chat; a playlist needs a learning word or a time budget.
        let learn = has(&["playlist", "course", "teach me", "learn", "tutorial"]) || (has(&["youtube", "video", "videos"]) && time_budget(p).is_some());
        out.push(if learn {
            Intent::Learn(original)
        } else if has(&["bug", "bugs", "fix", "error", "errors", "crash", "crashes", "broken", "failing test", "traceback"]) {
            Intent::Job(JobKind::CodeFix, original)
        } else if has(&["agent team", "team plan", "plan the", "break down"]) {
            Intent::Job(JobKind::Agents, original)
        } else {
            Intent::Chat(original)
        });
    }
    out
}

/// A time budget stated in the request ("in 3 hours", "90 min", "2hr"), in minutes.
pub fn time_budget(text: &str) -> Option<u32> {
    let lower = text.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        let digits: String = w.chars().take_while(char::is_ascii_digit).collect();
        let Ok(n) = digits.parse::<u32>() else { continue };
        let rest = &w[digits.len()..];
        let unit = if rest.is_empty() { words.get(i + 1).copied().unwrap_or("") } else { rest };
        let unit = unit.trim_end_matches(|c: char| !c.is_ascii_alphabetic());
        if unit.starts_with("hour") || matches!(unit, "h" | "hr" | "hrs") {
            return Some(n.saturating_mul(60).clamp(10, 600));
        }
        if unit.starts_with("min") {
            return Some(n.clamp(10, 600));
        }
    }
    None
}

#[derive(Debug, PartialEq, Serialize)]
pub struct PlaylistItem {
    pub topic: String,
    pub minutes: u32,
    pub query: String,
    pub url: String,
}

pub(crate) fn url_encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            b' ' => "+".into(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Parses "N. topic | minutes | search query" lines and keeps the total within `max_minutes`.
pub fn parse_playlist(reply: &str, max_minutes: u32) -> Vec<PlaylistItem> {
    let mut items = Vec::new();
    let mut total = 0;
    for line in reply.lines() {
        let line = line.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ')' || c == '-' || c == '*').trim();
        // Small models sometimes copy the "N." placeholder from the format line.
        let line = line.strip_prefix("N.").map_or(line, str::trim);
        let cols: Vec<&str> = line.split('|').map(str::trim).collect();
        if cols.len() < 2 || cols[0].is_empty() {
            continue;
        }
        let Some(minutes) = cols[1].split(|c: char| !c.is_ascii_digit()).find(|s| !s.is_empty()).and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        // The user asked for short videos; one long item must not eat the whole budget.
        let minutes = minutes.clamp(3, 30);
        // Skip what does not fit; a shorter later item may still fit the budget.
        if total + minutes > max_minutes {
            continue;
        }
        total += minutes;
        let topic: String = cols[0].chars().take(100).collect();
        let query: String = cols.get(2).filter(|q| !q.is_empty()).map_or(topic.as_str(), |q| q).chars().take(120).collect();
        // A search like "step by step explanation" would find anything.
        let names = |w: &str| w.chars().count() > 4 && query.to_lowercase().contains(&w.to_lowercase());
        let long = topic.split_whitespace().any(|w| w.chars().count() > 4);
        let query: String = if long && !topic.split_whitespace().any(names) { format!("{topic} {query}").chars().take(120).collect() } else { query };
        let url = format!("https://www.youtube.com/results?search_query={}", url_encode(&query));
        items.push(PlaylistItem { topic, minutes, query, url });
        if items.len() == 12 {
            break;
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_an_absurd_time_budget_is_only_the_longest_one() {
        assert_eq!(time_budget("videos for 71582789 hours"), Some(600));
    }

    #[test]
    fn test_questions_are_chat_and_requests_are_jobs() {
        for q in ["What does learning rate mean?", "what is an error bar?", "Explain fixed income", "who won the crash course prize", "tell me what a meeting quorum is", "why do bugs like light?", "is this video from 2 hours ago?", "when does the course start?", "do bugs like light?"] {
            assert_eq!(classify(q), [Intent::Chat(q.trim_end_matches('.').into())], "{q}");
        }
        for (r, kind) in [
            ("fix the bug in my cart page", JobKind::CodeFix),
            ("My page shows an error, can you fix it?", JobKind::CodeFix),
            ("do a bug fix on the cart page", JobKind::CodeFix),
            ("When I click login it crashes, can you fix it?", JobKind::CodeFix),
            ("the login button is broken", JobKind::CodeFix),
        ] {
            assert_eq!(classify(r), [Intent::Job(kind, r.into())], "{r}");
        }
        for r in ["I want to learn Rust in 3 hours", "teach me piano", "make a playlist about statistics"] {
            assert_eq!(classify(r), [Intent::Learn(r.into())], "{r}");
        }
    }

    #[test]
    fn test_classify_splits_and_routes() {
        let v = classify("Open YouTube and find me short videos that explain ML in 3 hours and also fix the login bug on my site");
        assert_eq!(v.len(), 2);
        assert!(matches!(&v[0], Intent::Learn(t) if t.starts_with("Open YouTube")));
        assert!(matches!(&v[1], Intent::Job(JobKind::CodeFix, t) if t == "fix the login bug on my site"));
        assert_eq!(classify("How are you today?"), vec![Intent::Chat("How are you today?".into())]);
        // The user's report: a YouTube search started an unrelated ML playlist.
        assert!(matches!(&classify("open chrome and search youtube for vyuk")[0], Intent::Chat(_)));
        assert!(matches!(&classify("teach me rust")[0], Intent::Learn(_)));
    }

    #[test]
    fn test_playlist_parse_and_budget() {
        let reply = "Here is your plan:\n1. What is ML | 12 min | machine learning explained\n2. Linear regression | 20 | linear regression intuition\n3) Neural nets | 200 minutes | neural networks from scratch\nnot a line\n4. Transformers | 60 | transformers & attention";
        let p = parse_playlist(reply, 100);
        assert_eq!(p.iter().map(|i| i.minutes).collect::<Vec<_>>(), vec![12, 20, 30, 30]);
        assert_eq!(p[0].topic, "What is ML");
        assert_eq!(p[0].url, "https://www.youtube.com/results?search_query=machine+learning+explained");
        assert!(p.iter().map(|i| i.minutes).sum::<u32>() <= 100);
        assert!(parse_playlist(reply, 20).len() == 1);
        assert_eq!(parse_playlist("N. Basics | 15 | ml basics", 60)[0].topic, "Basics");
        assert_eq!(parse_playlist("Linear regression | 15 | step-by-step explanation", 60)[0].query, "Linear regression step-by-step explanation");
        assert_eq!(time_budget("explain all of ML in under 3 hours"), Some(180));
        assert_eq!(time_budget("a 2hr course"), Some(120));
        assert_eq!(time_budget("in 45 minutes"), Some(45));
        assert_eq!(time_budget("top 5 videos"), None);
    }

    #[test]
    fn test_jobs_are_private_and_cancellable() {
        let mut j = Jobs::default();
        j.create("a", "u1", JobKind::Doc, "learn ml", 1, 7);
        assert_eq!(j.active_with_key("u1", 7).as_deref(), Some("a"), "a repeat joins the running job");
        assert!(j.active_with_key("u2", 7).is_none() && j.active_with_key("u1", 8).is_none());
        assert!(j.push("a", serde_json::json!({"x": 1})));
        assert!(j.events("u2", "a", 0).is_none(), "another user cannot read the job");
        assert_eq!(j.events("u1", "a", 0).unwrap()["events"].as_array().unwrap().len(), 1);
        assert!(!j.cancel("u2", "a"));
        assert!(j.cancel("u1", "a"));
        assert!(!j.push("a", serde_json::json!({})), "runner is told to stop");
        assert!(j.active_with_key("u1", 7).is_none(), "a cancelled job is not joined");
        j.set_status("a", JobStatus::Done);
        assert_eq!(j.list("u1")[0]["status"], "cancelled");
        assert!(j.list("u2").is_empty());
    }
}

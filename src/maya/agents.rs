//! A person's own agents: a name, what to say to Maya, and perhaps a time of day. Running one is the
//! same as typing its words, so everything that needs "Allow once" still asks.

use crate::maya::crypto::{hex, random_bytes};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

const MAX_AGENTS: usize = 20;
const MAX_TEXT: usize = 500;
const DAY: i64 = 86_400;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub text: String,
    /// Minutes after midnight on this computer's clock; `None` runs only when asked.
    pub at: Option<u16>,
    /// The last day it ran, so it is offered once a day.
    #[serde(default)]
    pub last_day: i64,
}

impl Agent {
    /// `now` is local time in seconds.
    pub fn due(&self, now: i64) -> bool {
        self.at.is_some_and(|at| self.last_day < now.div_euclid(DAY) && now.rem_euclid(DAY) / 60 >= i64::from(at))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Make { name: String, text: String, at: Option<u16> },
    Run(String),
}

/// The words a spoken schedule may start with; anything else is ordinary talk ("every day I run").
const VERBS: [&str; 24] = [
    "tell", "read", "show", "find", "open", "play", "search", "give", "remind", "summarise", "summarize", "check", "write", "make", "plan", "teach", "get", "start", "look", "explain", "suggest", "list", "help", "ask",
];

fn strip<'a>(t: &'a str, prefix: &str) -> Option<&'a str> {
    let head = t.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| t[prefix.len()..].trim_start())
}

fn bare(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase()
}

/// "8", "8:30", "8am", or "8" followed by "pm": minutes after midnight, and how many words it took.
fn clock(words: &[&str], evening: bool) -> Option<(u16, usize)> {
    let first = words.first()?.trim_end_matches([',', '.']).to_ascii_lowercase();
    let digits = first.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let (h, m) = digits.split_once(':').unwrap_or((digits, "0"));
    let (h, m): (u16, u16) = (h.parse().ok()?, m.parse().ok()?);
    let next = words.get(1).map(|w| w.replace('.', "").trim_end_matches(',').to_ascii_lowercase()).unwrap_or_default();
    let (half, used) = match &first[digits.len()..] {
        "" if matches!(next.as_str(), "am" | "pm") => (next.as_str(), 2),
        s => (s, 1),
    };
    let h = match half {
        "am" if h == 12 => 0,
        "pm" if h < 12 => h + 12,
        "" if evening && h < 12 => h + 12,
        "am" | "pm" | "" => h,
        _ => return None,
    };
    (h < 24 && m < 60).then_some((h * 60 + m, used))
}

/// Takes "every morning at 8" out of a sentence.
fn take_time(text: &str) -> (String, Option<u16>) {
    let mut words: Vec<&str> = text.split_whitespace().collect();
    let found = words.iter().enumerate().find_map(|(i, w)| {
        let unit = words.get(i + 1).map(|n| bare(n)).unwrap_or_default();
        let hour = match (bare(w).as_str(), unit.as_str()) {
            ("daily", _) => return Some((i, 1, 9, false)),
            ("every" | "each", "morning") => 8,
            ("every" | "each", "day") => 9,
            ("every" | "each", "afternoon") => 14,
            ("every" | "each", "evening") => 18,
            ("every" | "each", "night") => 21,
            _ => return None,
        };
        Some((i, 2, hour, hour > 12))
    });
    let Some((i, n, hour, evening)) = found else { return (words.join(" "), None) };
    words.drain(i..i + n);
    let mut at = hour * 60;
    let named = words.iter().enumerate().find_map(|(j, w)| (bare(w) == "at").then(|| clock(&words[j + 1..], evening).map(|(t, used)| (j, t, used))).flatten());
    if let Some((j, t, used)) = named {
        words.drain(j..=j + used);
        at = t;
    }
    (words.join(" ").trim_matches([',', ' ']).to_string(), Some(at))
}

/// "reads me the news" is what the agent does; "read me the news" is what to say to Maya.
fn as_request(text: &str) -> String {
    let (verb, rest) = text.split_once(' ').unwrap_or((text, ""));
    let v = verb.to_ascii_lowercase();
    let verb = if let Some(s) = v.strip_suffix("ies") {
        format!("{s}y")
    } else if ["ches", "shes", "sses", "xes", "oes"].iter().any(|e| v.ends_with(e)) {
        v[..v.len() - 2].to_string()
    } else if v.ends_with('s') && !v.ends_with("ss") {
        v[..v.len() - 1].to_string()
    } else {
        verb.to_string()
    };
    format!("{verb} {rest}").trim_end().to_string()
}

/// "Make an agent that reads me the news every morning", "every evening tell me a story", "run my
/// news agent". `None` for everything else.
pub fn parse(text: &str) -> Option<Command> {
    let mut t = text.trim().trim_end_matches(['.', '!', '?']).trim();
    while let Some(rest) = ["hey maya", "maya", "please", "can you", "could you", ","].iter().find_map(|p| strip(t, p)) {
        t = rest;
    }
    for verb in ["run ", "start ", "use "] {
        let Some(rest) = strip(t, verb) else { continue };
        let rest = ["my ", "the "].iter().find_map(|p| strip(rest, p)).unwrap_or(rest);
        let cut = rest.len().checked_sub(" agent".len()).filter(|&i| rest.get(i..).is_some_and(|s| s.eq_ignore_ascii_case(" agent")));
        return cut.map(|i| Command::Run(rest[..i].trim().to_string()));
    }
    let made = ["make ", "create ", "build ", "set up ", "add "].iter().find_map(|v| strip(t, v)).and_then(|r| {
        let r = strip(r, "me ").unwrap_or(r);
        ["an agent", "a new agent", "new agent", "my own agent", "a daily agent"].iter().find_map(|p| strip(r, p))
    });
    let Some(rest) = made else {
        let (text, at) = take_time(t);
        let starts = ["every ", "each ", "daily "].iter().any(|p| strip(t, p).is_some());
        let asks = text.split_whitespace().next().is_some_and(|w| VERBS.contains(&bare(w).as_str()));
        return (at.is_some() && starts && asks).then(|| Command::Make { name: name_for(&text), text, at });
    };
    let (mut rest, at) = take_time(rest);
    let mut name = String::new();
    if let Some(r) = ["called ", "named "].iter().find_map(|p| strip(&rest, p)).map(str::to_string) {
        let end = [" that ", " which ", " who ", " to ", ", "].iter().filter_map(|s| r.to_ascii_lowercase().find(s)).min().unwrap_or(r.len());
        name = r[..end].trim().to_string();
        rest = r[end..].trim_matches([',', ' ']).to_string();
    }
    let says = ["that ", "which ", "who "].iter().find_map(|p| strip(&rest, p)).map(as_request);
    let text = says.unwrap_or_else(|| strip(&rest, "to ").unwrap_or(&rest).to_string());
    let name = if name.is_empty() { name_for(&text) } else { name };
    Some(Command::Make { name, text, at })
}

fn name_for(text: &str) -> String {
    const SMALL: [&str; 9] = ["me", "a", "an", "the", "my", "for", "of", "about", "to"];
    let words: Vec<&str> = text.split_whitespace().filter(|w| !SMALL.contains(&bare(w).as_str())).take(3).collect();
    words.join(" ").chars().take(40).collect()
}

/// What the page's own box means: a full sentence, or only what the agent should do.
pub fn described(text: &str) -> Command {
    match parse(text) {
        Some(c @ Command::Make { .. }) => c,
        _ => {
            let (text, at) = take_time(text);
            Command::Make { name: name_for(&text), text, at }
        }
    }
}

/// Changes are read, made and saved one at a time.
static CHANGING: Mutex<()> = Mutex::new(());

pub fn load(space: &Path) -> Result<Vec<Agent>, String> {
    match std::fs::read_to_string(space.join("agents.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "Your saved agents can't be read".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Your saved agents can't be opened: {e}")),
    }
}

fn change<T>(space: &Path, f: impl FnOnce(&mut Vec<Agent>) -> Result<T, String>) -> Result<T, String> {
    let _guard = CHANGING.lock().map_err(|_| "Agents are locked. Restart Maya")?;
    let mut all = load(space)?;
    let out = f(&mut all)?;
    let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(space).and_then(|()| std::fs::write(space.join("agents.json"), text)).map_err(|e| format!("Couldn't save: {e}"))?;
    Ok(out)
}

pub fn add(space: &Path, name: &str, text: &str, at: Option<u16>, now: i64) -> Result<Agent, String> {
    let (name, text) = (name.trim(), text.trim());
    if text.is_empty() || name.is_empty() {
        return Err("Say what the agent should do, for example: make an agent that reads me the news every morning".into());
    }
    if name.chars().count() > 40 || text.chars().count() > MAX_TEXT {
        return Err("Keep the name under 40 characters and the request under 500".into());
    }
    if parse(text).is_some() {
        return Err("An agent can't make or run other agents".into());
    }
    let mut agent = Agent { id: hex(&random_bytes(8)?), name: name.into(), text: text.into(), at, last_day: 0 };
    // Made after today's time: the first run is tomorrow.
    if agent.due(now) {
        agent.last_day = now.div_euclid(DAY);
    }
    change(space, |all| {
        if all.len() >= MAX_AGENTS {
            return Err("You already have 20 agents. Remove one first".into());
        }
        if all.iter().any(|a| a.name.eq_ignore_ascii_case(name)) {
            return Err(format!("You already have an agent called {name}"));
        }
        all.push(agent.clone());
        Ok(agent)
    })
}

/// Marks an agent as run today and returns it. `which` is its id or its name.
pub fn run(space: &Path, which: &str, now: i64) -> Result<Agent, String> {
    change(space, |all| {
        let a = all.iter_mut().find(|a| a.id == which || a.name.eq_ignore_ascii_case(which)).ok_or_else(|| format!("You have no agent called {which}"))?;
        a.last_day = now.div_euclid(DAY);
        Ok(a.clone())
    })
}

pub fn remove(space: &Path, id: &str) -> Result<(), String> {
    change(space, |all| {
        let before = all.len();
        all.retain(|a| a.id != id);
        if all.len() == before { Err("No such agent".into()) } else { Ok(()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(name: &str, text: &str, at: Option<u16>) -> Option<Command> {
        Some(Command::Make { name: name.into(), text: text.into(), at })
    }

    #[test]
    fn test_spoken_agents_are_understood_and_talk_is_left_alone() {
        assert_eq!(parse("Hey Maya, make an agent that reads me the news every morning at 7:30."), make("read news", "read me the news", Some(450)));
        assert_eq!(parse("create an agent called Story Time that tells me a story every evening at 8"), make("Story Time", "tell me a story", Some(1200)));
        assert_eq!(parse("make me an agent to search YouTube for jazz"), make("search YouTube jazz", "search YouTube for jazz", None));
        assert_eq!(parse("every day at 1 pm teach me one German word"), make("teach one German", "teach me one German word", Some(780)));
        assert_eq!(parse("run my news agent"), Some(Command::Run("news".into())));
        for talk in ["every day I feel tired", "how do agents work?", "run the tests", "make a cake", "start notepad", "what is an agent", "é", ""] {
            assert_eq!(parse(talk), None, "{talk}");
        }
        assert!(clock(&["25"], false).is_none() && clock(&["12", "am"], false) == Some((0, 2)));
        assert_eq!(as_request("searches the web"), "search the web");
        assert_eq!(described("read me the news daily"), make("read news", "read me the news", Some(540)).unwrap());
    }

    #[test]
    fn test_an_agent_is_due_once_a_day_and_never_calls_agents() {
        let dir = std::env::temp_dir().join(format!("maya_agents_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let noon = 100 * DAY + 12 * 3600;
        let a = add(&dir, "News", "read me the news", Some(480), noon).unwrap();
        assert!(!a.due(noon), "8:00 has passed today");
        assert!(!a.due(noon + 19 * 3600) && a.due(noon + 20 * 3600));
        let ran = run(&dir, "news", noon + 20 * 3600).unwrap();
        assert!(!ran.due(noon + 22 * 3600) && ran.due(noon + 44 * 3600));
        assert!(add(&dir, "news", "x", None, noon).is_err() && add(&dir, "Loop", "run my news agent", None, noon).is_err());
        assert!(add(&dir, "Empty", " ", None, noon).is_err() && run(&dir, "nobody", noon).is_err());
        remove(&dir, &a.id).unwrap();
        assert!(load(&dir).unwrap().is_empty());
        std::fs::write(dir.join("agents.json"), "{broken").unwrap();
        assert!(add(&dir, "B", "tell me a joke", None, noon).is_err(), "a damaged file is never overwritten");
        let _ = std::fs::remove_dir_all(dir);
    }
}

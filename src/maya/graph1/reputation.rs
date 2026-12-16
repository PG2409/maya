//! Agent leaderboard: reputation points earned from reviewed work, kept across runs.
//!
//! Good work, fixed bugs and innovative code earn points; missing the user's intent, bugs found
//! by the Inspector and failed redos cost points. Rank drives two things:
//! - low-ranked agents get explicit coaching in their prompt (and a vigilance-leaning mood),
//! - when results tie, the higher-ranked agent's work is preferred.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Something the Leader or Inspector recorded about an agent's work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkEvent {
    Praised,
    Accepted,
    Rejected,
    RedoAccepted,
    RedoFailed,
    /// The work did not do what the user asked.
    MissedIntent,
    /// The Inspector (or the syntax check) reported a bug.
    BugReported,
    BugFixed,
    /// The Leader judged the solution clean and innovative.
    Innovative,
    /// Inspector: a reported bug was confirmed by the Leader.
    BugConfirmed,
    /// Inspector: a reported bug was dismissed as false.
    FalseAlarm,
}

impl WorkEvent {
    pub fn points(self) -> f32 {
        match self {
            Self::Praised => 2.0,
            Self::Accepted => 1.0,
            Self::Rejected => -2.0,
            Self::RedoAccepted => 1.0,
            Self::RedoFailed => -2.0,
            Self::MissedIntent => -3.0,
            Self::BugReported => -1.0,
            Self::BugFixed => 1.0,
            Self::Innovative => 2.0,
            Self::BugConfirmed => 1.0,
            Self::FalseAlarm => -1.0,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AgentRecord {
    pub name: String,
    pub points: f32,
    pub tasks: u32,
    pub praised: u32,
    pub rejected: u32,
    pub missed_intent: u32,
    pub bugs_reported: u32,
    pub bugs_fixed: u32,
    pub innovative: u32,
    #[serde(default)]
    pub false_alarms: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Leaderboard {
    pub agents: Vec<AgentRecord>,
}

impl Leaderboard {
    pub fn default_path() -> PathBuf {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("maya")
            .join("graph1")
            .join("leaderboard.json")
    }

    /// Loads the board, or an empty one if the file does not exist yet.
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| format!("Invalid leaderboard {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("Failed to read leaderboard {}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    fn entry(&mut self, name: &str) -> &mut AgentRecord {
        if let Some(i) = self.agents.iter().position(|a| a.name == name) {
            &mut self.agents[i]
        } else {
            self.agents.push(AgentRecord { name: name.to_string(), ..Default::default() });
            let last = self.agents.len() - 1;
            &mut self.agents[last]
        }
    }

    /// Makes sure the agent is on the board (so it can be ranked before its first event).
    pub fn register(&mut self, name: &str) {
        self.entry(name);
    }

    pub fn record(&mut self, name: &str, event: WorkEvent) {
        let a = self.entry(name);
        a.points += event.points();
        match event {
            WorkEvent::Praised => a.praised += 1,
            WorkEvent::Rejected | WorkEvent::RedoFailed => a.rejected += 1,
            WorkEvent::MissedIntent => a.missed_intent += 1,
            WorkEvent::BugReported => a.bugs_reported += 1,
            WorkEvent::BugFixed => a.bugs_fixed += 1,
            WorkEvent::Innovative => a.innovative += 1,
            WorkEvent::FalseAlarm => a.false_alarms += 1,
            WorkEvent::Accepted | WorkEvent::RedoAccepted | WorkEvent::BugConfirmed => {}
        }
    }

    pub fn finish_task(&mut self, name: &str) {
        self.entry(name).tasks += 1;
    }

    pub fn points(&self, name: &str) -> f32 {
        self.agents.iter().find(|a| a.name == name).map_or(0.0, |a| a.points)
    }

    /// Agents ordered best first (points, then fewer missed intents, then name for stability).
    pub fn ranked(&self) -> Vec<&AgentRecord> {
        let mut v: Vec<&AgentRecord> = self.agents.iter().collect();
        v.sort_by(|a, b| {
            b.points
                .total_cmp(&a.points)
                .then(a.missed_intent.cmp(&b.missed_intent))
                .then(a.name.cmp(&b.name))
        });
        v
    }

    /// 1-based rank among `among` (the agents currently in play); unknown agents rank last.
    pub fn rank_among(&self, name: &str, among: &[&str]) -> usize {
        let mine = self.points(name);
        1 + among.iter().filter(|o| **o != name && self.points(o) > mine).count()
    }

    /// Leader coaching for an agent in the bottom half of `among` with negative points.
    /// `None` for agents doing fine.
    pub fn coaching(&self, name: &str, among: &[&str], user_intent: &str) -> Option<String> {
        let rank = self.rank_among(name, among);
        let points = self.points(name);
        if among.len() < 2 || points >= 0.0 || rank * 2 <= among.len() {
            return None;
        }
        let a = self.agents.iter().find(|a| a.name == name)?;
        let mut why = Vec::new();
        if a.missed_intent > 0 {
            why.push(format!("missed the user's intent {} time(s)", a.missed_intent));
        }
        if a.bugs_reported > a.bugs_fixed {
            why.push(format!("left {} reported bug(s) unfixed", a.bugs_reported - a.bugs_fixed));
        }
        if a.rejected > 0 {
            why.push(format!("had {} piece(s) of work rejected", a.rejected));
        }
        if a.false_alarms > 0 {
            why.push(format!("reported {} bug(s) that were not real", a.false_alarms));
        }
        let why = if why.is_empty() { "scored low in review".to_string() } else { why.join(", ") };
        Some(format!(
            "Coaching from your Leader: you are ranked {rank} of {} ({points:+.0} points) because you {why}. \
             Before you answer, restate the user's goal in one line: \"{user_intent}\". Then deliver exactly that, \
             check every detail, and do not add things nobody asked for.",
            among.len()
        ))
    }

    pub fn table(&self) -> String {
        let mut md = String::from(
            "| Rank | Agent | Points | Tasks | Praised | Rejected | Missed intent | Bugs reported / fixed | Innovative | False alarms |\n|---|---|---|---|---|---|---|---|---|---|\n",
        );
        for (i, a) in self.ranked().iter().enumerate() {
            md.push_str(&format!(
                "| {} | {} | {:+.0} | {} | {} | {} | {} | {} / {} | {} | {} |\n",
                i + 1,
                a.name,
                a.points,
                a.tasks,
                a.praised,
                a.rejected,
                a.missed_intent,
                a.bugs_reported,
                a.bugs_fixed,
                a.innovative,
                a.false_alarms
            ));
        }
        md
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ranking_follows_points() {
        let mut b = Leaderboard::default();
        b.record("good", WorkEvent::Praised);
        b.record("good", WorkEvent::Innovative);
        b.record("bad", WorkEvent::MissedIntent);
        b.record("bad", WorkEvent::BugReported);
        b.register("new");
        let names: Vec<&str> = b.ranked().iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["good", "new", "bad"]);
        assert_eq!(b.points("good"), 4.0);
        assert_eq!(b.points("bad"), -4.0);
        assert_eq!(b.rank_among("bad", &["good", "bad"]), 2);
        assert_eq!(b.rank_among("good", &["good", "bad"]), 1);
    }

    #[test]
    fn test_only_low_ranked_negative_agents_get_coaching() {
        let mut b = Leaderboard::default();
        b.record("good", WorkEvent::Praised);
        b.record("bad", WorkEvent::MissedIntent);
        b.record("bad", WorkEvent::BugReported);
        let among = ["good", "bad"];
        assert!(b.coaching("good", &among, "sort a list").is_none());
        let c = b.coaching("bad", &among, "sort a list").expect("coaching");
        assert!(c.contains("ranked 2 of 2") && c.contains("missed the user's intent") && c.contains("sort a list"), "{c}");
        assert!(c.contains("1 reported bug(s) unfixed"), "{c}");
        // Alone on the team: nobody to compare with, no coaching.
        assert!(b.coaching("bad", &["bad"], "x").is_none());
    }

    #[test]
    fn test_save_and_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("sri_lb_test_{}", std::process::id()));
        let path = dir.join("leaderboard.json");
        let mut b = Leaderboard::default();
        b.record("coder-1", WorkEvent::BugFixed);
        b.finish_task("coder-1");
        b.save(&path).expect("save");
        assert_eq!(Leaderboard::load(&path).expect("load"), b);
        assert_eq!(Leaderboard::load(&dir.join("missing.json")).expect("missing is empty"), Leaderboard::default());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! A person's taste, learned from what they ask and say they like (never from how they feel), and
//! the reply profile it fills in.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Moving average: moves `old` toward `sample` by the fraction `k`.
pub fn blend(old: f32, sample: f32, k: f32) -> f32 {
    let k = k.clamp(0.0, 1.0);
    (1.0 - k) * old + k * sample
}

pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Whether one of the two words before `words[idx]` turns it into a "not".
pub fn is_negated(words: &[String], idx: usize) -> bool {
    (1..=2)
        .filter_map(|back| idx.checked_sub(back))
        .any(|j| matches!(words[j].as_str(), "not" | "no" | "never" | "dont" | "don't" | "cant" | "can't" | "isnt" | "isn't"))
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeProfile {
    pub system_preamble: String,
    pub temperature: f32,
}

impl Default for RuntimeProfile {
    fn default() -> Self {
        Self { system_preamble: "Respond clearly, concisely, and accurately.".into(), temperature: 0.2 }
    }
}

// ---------- the profile ----------

const HALF_LIFE_DAYS: f32 = 30.0;
const KEEP_TOPICS: usize = 20;
const STYLE_LINE_CHARS: usize = 200;
/// Common words that say nothing about a person's interests.
const PLAIN: &[&str] = &[
    "about", "after", "again", "also", "because", "been", "before", "could", "does", "from", "give", "have", "here", "into", "just", "like",
    "make", "more", "most", "need", "only", "open", "please", "should", "some", "tell", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "want", "what", "when", "where", "which", "will", "with", "would", "write", "your",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Length {
    Short,
    #[default]
    Normal,
    Detailed,
}

/// What one account likes: what it said, and how often topics come up. Never message text, and
/// never a feeling. It stays on this computer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Taste {
    pub length: Length,
    pub avoid: String,
    /// While on, nothing new is learned.
    pub paused: bool,
    pub topics: BTreeMap<String, f32>,
    /// The day the topic weights were last aged.
    pub day: u64,
}

impl Taste {
    pub fn load(space: &Path) -> Self {
        std::fs::read_to_string(space.join("taste.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    pub fn save(&self, space: &Path) -> Result<(), String> {
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(space)
            .and_then(|()| std::fs::write(space.join("taste.json"), text))
            .map_err(|e| format!("Couldn't save: {e}"))
    }

    /// Counts the topics of one request. Older interests fade by half every 30 days.
    pub fn observe(&mut self, text: &str, day: u64) {
        if self.paused {
            return;
        }
        let fade = 0.5_f32.powf(day.saturating_sub(self.day) as f32 / HALF_LIFE_DAYS);
        self.day = day;
        self.topics.values_mut().for_each(|w| *w *= fade);
        let all = words(text);
        let new: BTreeSet<&String> = all
            .iter()
            .enumerate()
            // Plain letters only: no numbers, keys or addresses get into the list.
            .filter(|(i, w)| (4..=20).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_alphabetic()) && !PLAIN.contains(&w.as_str()) && !is_negated(&all, *i))
            .map(|(_, w)| w)
            .collect();
        for w in &new {
            *self.topics.entry((*w).clone()).or_default() += 1.0;
        }
        while self.topics.len() > KEEP_TOPICS {
            // The faintest goes, and never one from this request before an older one.
            let weakest = self
                .topics
                .iter()
                .min_by(|a, b| (new.contains(a.0), a.1).partial_cmp(&(new.contains(b.0), b.1)).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(w, _)| w.clone());
            let Some(w) = weakest else { break };
            self.topics.remove(&w);
        }
    }

    /// Topics, strongest first.
    pub fn top(&self) -> Vec<&str> {
        let mut t: Vec<(&String, &f32)> = self.topics.iter().collect();
        t.sort_by(|a, b| b.1.total_cmp(a.1).then(a.0.cmp(b.0)));
        t.into_iter().map(|(w, _)| w.as_str()).collect()
    }

    /// One short style line for models on this computer. Online models never get it.
    pub fn profile(&self) -> RuntimeProfile {
        let mut line = match self.length {
            Length::Short => "Answer in at most three short sentences.",
            Length::Normal => "Respond clearly, concisely, and accurately.",
            Length::Detailed => "Explain step by step, with detail and an example.",
        }
        .to_string();
        let avoid = self.avoid.split_whitespace().collect::<Vec<_>>().join(" ");
        if !avoid.is_empty() {
            line = format!("{line} Avoid: {avoid}");
        }
        RuntimeProfile { system_preamble: line.chars().take(STYLE_LINE_CHARS).collect(), temperature: RuntimeProfile::default().temperature }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topics_fade_are_capped_and_stop_when_paused() {
        let mut t = Taste { day: 100, ..Taste::default() };
        t.observe("kernels kernels kernels, not football. my pin is 123456", 100);
        assert_eq!(t.top(), ["kernels"], "one count per request; negated, short and number words are left out");
        t.observe("cooking", 160);
        assert!((t.topics["kernels"] - 0.25).abs() < 1e-4, "two half-lives");
        assert_eq!(t.top()[0], "cooking");
        let many: String = (b'a'..=b'z').map(|c| format!("topic{} ", c as char)).collect();
        t.observe(&many, 160);
        assert_eq!(t.topics.len(), KEEP_TOPICS);
        t.paused = true;
        let before = t.clone();
        t.observe("gardening", 161);
        assert_eq!(t, before);
    }

    #[test]
    fn test_the_style_line_is_short_and_follows_what_was_said() {
        let t = Taste { length: Length::Short, avoid: "jargon\n".repeat(100), ..Taste::default() };
        let line = t.profile().system_preamble;
        assert!(line.starts_with("Answer in at most three") && line.contains("Avoid: jargon") && !line.contains('\n'));
        assert_eq!(line.chars().count(), STYLE_LINE_CHARS);
        assert_eq!(Taste::default().profile(), RuntimeProfile::default());
    }

    #[test]
    fn test_blend_moves_toward_the_sample_and_clamps() {
        assert!((blend(0.0, 1.0, 0.65) - 0.65).abs() < 1e-6);
        assert_eq!(blend(0.2, 1.0, 5.0), 1.0);
    }

    #[test]
    fn test_negation_reaches_two_words_back_only() {
        let w = words("Don't open Chrome, open Edge");
        assert!(is_negated(&w, 2), "chrome");
        assert!(!is_negated(&w, 4), "edge");
    }
}

//! Agent mood: a small, bounded emotional state per agent (GRAPH1 §5, Shree S4-lite).
//!
//! appraise(event) → mood levels move → decay toward the role's baseline after each step →
//! `steer()` feeds Shree steering (verified vectors only, bounded by their safe strengths) and
//! `describe()` feeds the prompt. Levels live in [-1, 1] per concept.
//!
//! Safety: the concepts are calm, care, joy and vigilance only. There is no fear, desperation
//! or anger axis to raise; a rejected agent becomes more *vigilant and steady*, not afraid,
//! because pressure-driven distress is what pushes models toward shortcuts and fake success.

/// Something that happened to an agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoodEvent {
    /// This agent's work was praised.
    Praised,
    /// This agent's work was rejected with anger and disappointment.
    Rejected,
    /// This agent's redo was accepted.
    RedoAccepted,
    /// The leader praised someone's work.
    GavePraise,
    /// The leader had to reject someone's work.
    GaveRejection,
    /// A redo still failed: the leader's disappointment deepens.
    RedoFailed,
}

/// How much each event moves each concept.
fn appraisal(event: MoodEvent) -> &'static [(&'static str, f32)] {
    match event {
        MoodEvent::Praised => &[("joy", 0.5), ("care", 0.2)],
        MoodEvent::Rejected => &[("vigilance", 0.6), ("calm", 0.3), ("joy", -0.3)],
        MoodEvent::RedoAccepted => &[("joy", 0.4), ("vigilance", -0.2)],
        MoodEvent::GavePraise => &[("joy", 0.4)],
        MoodEvent::GaveRejection => &[("joy", -0.6), ("vigilance", 0.3)],
        MoodEvent::RedoFailed => &[("joy", -0.3), ("vigilance", 0.3)],
    }
}

/// Fraction of the distance from baseline kept after each step.
const PERSISTENCE: f32 = 0.6;

#[derive(Clone, Debug, PartialEq)]
pub struct Mood {
    baseline: Vec<(String, f32)>,
    levels: Vec<(String, f32)>,
}

impl Mood {
    /// Starts at the role's persona steering (its emotional "temperament").
    pub fn new(baseline: &[(String, f32)]) -> Self {
        Self { baseline: baseline.to_vec(), levels: baseline.to_vec() }
    }

    pub fn level(&self, concept: &str) -> f32 {
        self.levels.iter().find(|(c, _)| c == concept).map_or(0.0, |(_, v)| *v)
    }

    fn base(&self, concept: &str) -> f32 {
        self.baseline.iter().find(|(c, _)| c == concept).map_or(0.0, |(_, v)| *v)
    }

    pub fn appraise(&mut self, event: MoodEvent) {
        for (concept, delta) in appraisal(event) {
            match self.levels.iter_mut().find(|(c, _)| c == concept) {
                Some((_, v)) => *v = (*v + delta).clamp(-1.0, 1.0),
                None => self.levels.push(((*concept).to_string(), delta.clamp(-1.0, 1.0))),
            }
        }
    }

    /// One step of homeostasis: every level moves part of the way back to its baseline.
    pub fn decay(&mut self) {
        let bases: Vec<f32> = self.levels.iter().map(|(c, _)| self.base(c)).collect();
        for ((_, v), b) in self.levels.iter_mut().zip(bases) {
            *v = b + (*v - b) * PERSISTENCE;
        }
    }

    /// Steering request for Shree: every non-negligible level.
    pub fn steer(&self) -> Vec<(String, f32)> {
        self.levels.iter().filter(|(_, v)| v.abs() >= 0.05).cloned().collect()
    }

    /// Compact numeric form for traces: "joy -0.60, vigilance +0.30".
    pub fn levels_text(&self) -> String {
        let parts: Vec<String> = self.steer().iter().map(|(c, v)| format!("{c} {v:+.2}")).collect();
        if parts.is_empty() {
            "neutral".to_string()
        } else {
            parts.join(", ")
        }
    }

    /// Plain-language mood for the prompt channel.
    pub fn describe(&self) -> String {
        let word = |c: &str, v: f32| -> Option<&'static str> {
            match (c, v >= 0.0) {
                ("joy", true) if v >= 0.3 => Some("pleased and upbeat"),
                ("joy", false) if v <= -0.3 => Some("disappointed"),
                ("vigilance", true) if v >= 0.3 => Some("extra watchful about details"),
                ("calm", true) if v >= 0.3 => Some("steady"),
                ("care", true) if v >= 0.3 => Some("protective of the team's result"),
                _ => None,
            }
        };
        let words: Vec<&str> = self.levels.iter().filter_map(|(c, v)| word(c, *v)).collect();
        if words.is_empty() {
            "even".to_string()
        } else {
            words.join(", ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(c: &str, v: f32) -> (String, f32) {
        (c.to_string(), v)
    }

    #[test]
    fn test_events_move_mood_and_decay_returns_to_baseline() {
        let mut m = Mood::new(&[s("calm", 0.5)]);
        m.appraise(MoodEvent::GaveRejection);
        assert!((m.level("joy") + 0.6).abs() < 1e-6);
        assert!((m.level("vigilance") - 0.3).abs() < 1e-6);
        assert!(m.describe().contains("disappointed"));
        for _ in 0..20 {
            m.decay();
        }
        assert!(m.level("joy").abs() < 1e-3, "joy decays to its 0 baseline");
        assert!((m.level("calm") - 0.5).abs() < 1e-3, "calm stays at its baseline");
    }

    #[test]
    fn test_levels_are_bounded_and_rejection_never_adds_distress() {
        let mut m = Mood::new(&[]);
        for _ in 0..10 {
            m.appraise(MoodEvent::Rejected);
        }
        assert_eq!(m.level("vigilance"), 1.0);
        assert_eq!(m.level("joy"), -1.0);
        // Only the four safe concepts ever appear.
        for (c, _) in m.steer() {
            assert!(["calm", "care", "joy", "vigilance"].contains(&c.as_str()), "{c}");
        }
        assert!(m.describe().contains("watchful"));
    }

    #[test]
    fn test_praise_reads_as_upbeat() {
        let mut m = Mood::new(&[]);
        m.appraise(MoodEvent::Praised);
        assert!(m.describe().contains("pleased"));
        assert_eq!(m.levels_text(), "joy +0.50, care +0.20");
    }
}

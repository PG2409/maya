//! System 2, the big model, here or elsewhere: when a code fix may go to it, and how its answers are kept.
//! System 1, the model on this computer, always tries first. Every send still goes through the gateway.

use super::extract::{extract, ExtractError};
use super::{Board, Role, Thinking};
use crate::maya::board::run::Places;
use crate::maya::swarm::{AWAY_BUDGET, LOCAL_TRIES};
use std::time::Duration;

/// Answers of System 2 that one goal run may ask for.
pub(crate) const ROUNDS: u32 = 2;
/// A second local try is worth it only when the first check was quicker than this.
const QUICK: Duration = Duration::from_secs(30);

/// Said when a code step has no model on this computer.
pub const HERE_FIRST: &str = "Code is fixed by the model on this computer first, and none is loaded. Choose one on the Models page, or pick an online model for this step.";

/// What is known after a result of the code step was refused.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    /// `cargo test` refused a fix made here. A model's opinion never counts.
    pub checks_failed: bool,
    /// Refused results of this step so far.
    pub tries: u32,
    /// How long the first `cargo test` took.
    pub first_took: Duration,
    /// The first fix failed other tests than the code did before it.
    pub new_error: bool,
    pub locked: bool,
    /// Something the packet needs is confidential.
    pub confidential: bool,
    pub provider: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    /// Another try on this computer, if one is left.
    Local,
    /// To the big model: the one on this computer first, else one elsewhere.
    System2,
    /// It would have gone to System 2, but it may not leave. It stays here, and the person is told why.
    LocalQueue(&'static str),
    /// There is no System 2 to ask.
    Unavailable(&'static str),
}

pub struct System2;

impl System2 {
    pub fn route(f: &Facts) -> Route {
        if !f.checks_failed {
            Route::Local
        } else if f.locked {
            Route::LocalQueue("Offline Lock is on, so this stays on this computer.")
        } else if f.confidential {
            Route::LocalQueue("The code is confidential, so this stays on this computer.")
        } else if !f.provider {
            Route::Unavailable("No online model can be used, so only the model on this computer tried.")
        } else if f.tries < LOCAL_TRIES && f.first_took < QUICK && f.new_error {
            Route::Local
        } else {
            Route::System2
        }
    }

    /// Said when the big model on this computer can't start: the way online, if the work may leave.
    pub fn offer(locked: bool, confidential: bool) -> &'static str {
        if locked || confidential { "" } else { " If this work is not confidential, an online model such as Ling-3.3-flash can do it instead." }
    }

    /// The place that is System 2: the big model on this computer, then a Ling-3.3 model, else the first that can be used.
    pub fn place(places: &Places, down: &[Thinking]) -> Option<Thinking> {
        if let Some(here) = places.system2.as_ref().filter(|t| places.allowed(t) && !down.contains(t)) {
            return Some(here.clone());
        }
        let mut away = places.away.iter().filter(|t| places.allowed(t) && !down.contains(t));
        let ling = |t: &&Thinking| matches!(t, Thinking::Online { model, .. } | Thinking::MyServer { model, .. } if model.to_ascii_lowercase().contains("ling-3.3"));
        away.clone().find(ling).or_else(|| away.next()).cloned()
    }

    /// Whether anything the code step would send to `to` is confidential. What can't be told counts as yes.
    pub fn is_confidential(b: &Board, to: &Thinking) -> bool {
        match extract(b, "write", to, AWAY_BUDGET) {
            Ok(v) => v.nodes.iter().any(|n| n.confidential),
            Err(ExtractError::TooBig { .. }) => false,
            Err(_) => true,
        }
    }
}

/// Whether this goal writes code. All its steps stay here unless the person placed one elsewhere.
pub fn is_code(b: &Board) -> bool {
    b.tasks.values().any(|t| t.role == Some(Role::Coder))
}

/// Who made an answer: one from a smaller copy of a model must never pass for the API's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Api,
    /// A model someone runs themselves, whose size and quality are not known.
    Quant,
}

impl Source {
    pub fn of(to: &Thinking) -> Self {
        if matches!(to, Thinking::Online { .. }) { Self::Api } else { Self::Quant }
    }
}

/// Names one exact question: the scrubbed text, the whole file, the last failure and the model.
pub fn answer_key(packet: &str, file: &str, trace: &str, to: &Thinking, source: Source) -> String {
    let hash = |s: &str| crate::convert::sha256_digest(s.as_bytes());
    // Each part is hashed first, so words can't move from one part to the next.
    hash(&[packet, file, trace, &format!("{to:?}"), &format!("{source:?}")].map(hash).join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_code_leaves_only_when_every_condition_holds() {
        let yes = Facts { checks_failed: true, tries: 1, first_took: Duration::from_secs(5), new_error: false, locked: false, confidential: false, provider: true };
        assert_eq!(System2::route(&yes), Route::System2);
        assert_eq!(System2::route(&Facts { checks_failed: false, tries: 9, ..yes }), Route::Local, "without a failed cargo test it never leaves");
        assert!(matches!(System2::route(&Facts { locked: true, ..yes }), Route::LocalQueue(w) if w.contains("Offline Lock")));
        assert!(matches!(System2::route(&Facts { confidential: true, ..yes }), Route::LocalQueue(w) if w.contains("confidential")));
        assert!(matches!(System2::route(&Facts { provider: false, ..yes }), Route::Unavailable(_)));
        // A second local try: only after a quick first one that got somewhere.
        let better = Facts { new_error: true, ..yes };
        assert_eq!(System2::route(&better), Route::Local);
        assert_eq!(System2::route(&Facts { first_took: QUICK, ..better }), Route::System2, "a slow check is not run twice");
        assert_eq!(System2::route(&Facts { tries: 2, ..better }), Route::System2);
    }

    #[test]
    fn test_the_online_model_is_offered_only_for_what_may_leave() {
        assert!(System2::offer(false, false).contains("Ling-3.3-flash"));
        assert_eq!((System2::offer(true, false), System2::offer(false, true)), ("", ""));
    }

    #[test]
    fn test_an_answer_is_found_only_for_exactly_the_same_question() {
        let to = |p: &str, m: &str| Thinking::Online { provider: p.into(), model: m.into() };
        let key = answer_key("p", "f", "t", &to("k", "m"), Source::Api);
        assert_eq!(key, answer_key("p", "f", "t", &to("k", "m"), Source::Api));
        for other in [
            answer_key("p2", "f", "t", &to("k", "m"), Source::Api),
            answer_key("p", "f2", "t", &to("k", "m"), Source::Api),
            answer_key("p", "f", "t2", &to("k", "m"), Source::Api),
            answer_key("p", "f", "t", &to("k", "m2"), Source::Api),
            answer_key("p", "f", "t", &to("k", "m"), Source::Quant),
            answer_key("pf", "", "t", &to("k", "m"), Source::Api),
        ] {
            assert_ne!(key, other);
        }
    }
}

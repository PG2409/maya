//! Indra (mirror) / Varuna (complement, default) runtime profile builder (`B-2`).

use crate::maya::bhav::{BhavMode, BhavState};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Router {
    Indra,
    #[default]
    Varuna,
}

impl Router {
    pub fn parse(s: &str) -> Self {
        // "match" is the app's word; "indra" is kept for the command line.
        let s = s.trim();
        if s.eq_ignore_ascii_case("match") || s.eq_ignore_ascii_case("indra") {
            Self::Indra
        } else {
            Self::Varuna
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Indra => "indra",
            Self::Varuna => "varuna",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeProfile {
    pub system_preamble: String,
    pub temperature: f32,
}

/// Computes `RuntimeProfile` from `&BhavState` (`B-2`).
///
/// `Neutral` mode (or `alpha == 0`) produces an identical profile for `Indra` and `Varuna`.
pub fn runtime_profile(bhav: &BhavState, router: Router) -> RuntimeProfile {
    let alpha = bhav.alpha();
    if bhav.mode == BhavMode::Neutral || alpha <= 1e-4 {
        return RuntimeProfile {
            system_preamble: "Respond clearly, concisely, and accurately.".to_string(),
            temperature: 0.2,
        };
    }

    let stressed = bhav.fast.is_stressed();
    let low_valence = bhav.fast.vad[0] <= -0.20;
    let high_valence = bhav.fast.vad[0] >= 0.30;

    match router {
        Router::Indra => {
            if stressed {
                RuntimeProfile {
                    system_preamble: "Match the user's urgency directly; prioritize immediate triage and fast actionable steps.".to_string(),
                    temperature: (0.25 + 0.15 * alpha).clamp(0.0, 1.0),
                }
            } else if low_valence {
                RuntimeProfile {
                    system_preamble: "Acknowledge the difficulty earnestly and work through the problem step by step.".to_string(),
                    temperature: 0.2,
                }
            } else if high_valence {
                RuntimeProfile {
                    system_preamble: "Respond with brisk, collaborative momentum and creative clarity.".to_string(),
                    temperature: (0.3 + 0.2 * alpha).clamp(0.0, 1.0),
                }
            } else {
                RuntimeProfile {
                    system_preamble: "Respond clearly, concisely, and accurately.".to_string(),
                    temperature: 0.2,
                }
            }
        }
        Router::Varuna => {
            if stressed {
                RuntimeProfile {
                    system_preamble: "Maintain a calm, steady, structured tone; break the solution into small, verifiable steps.".to_string(),
                    temperature: (0.15 - 0.10 * alpha).clamp(0.0, 1.0),
                }
            } else if low_valence {
                RuntimeProfile {
                    system_preamble: "Provide grounded, encouraging, and practical guidance with clear next actions.".to_string(),
                    temperature: 0.15,
                }
            } else if high_valence {
                RuntimeProfile {
                    system_preamble: "Channel momentum into disciplined, well-tested, and concise engineering output.".to_string(),
                    temperature: 0.15,
                }
            } else {
                RuntimeProfile {
                    system_preamble: "Respond clearly, concisely, and accurately.".to_string(),
                    temperature: 0.2,
                }
            }
        }
    }
}

/// Shree steering for the model's reply (B6b): `(concept, multiplier)` pairs for
/// `ShreeProfile::steering_for`, scaled by Bhav's weight α.
///
/// Varuna complements the user's state (stressed → calm model, low mood → caring model).
/// Indra mirrors, but only positive states: anxiety and sadness are never steered *into* the
/// model (GRAPH1 §5.4: fear and desperation are never steered up); Indra relies on the prompt there.
pub fn runtime_steer(bhav: &BhavState, router: Router) -> Vec<(String, f32)> {
    let alpha = bhav.alpha();
    if bhav.mode == BhavMode::Neutral || alpha <= 1e-4 {
        return Vec::new();
    }
    let stressed = bhav.fast.is_stressed();
    let low_valence = bhav.fast.vad[0] <= -0.20;
    let high_valence = bhav.fast.vad[0] >= 0.30;
    match router {
        Router::Varuna if stressed => vec![("calm".to_string(), alpha)],
        Router::Varuna if low_valence => vec![("care".to_string(), alpha)],
        Router::Indra if high_valence && !stressed => vec![("joy".to_string(), alpha)],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::bhav::read_text;

    #[test]
    fn test_runtime_steer_complements_and_never_mirrors_distress() {
        assert!(runtime_steer(&BhavState::neutral(), Router::Varuna).is_empty());
        let mut stressed = BhavState::active(read_text("I am anxious and stressed"), 0.9, 1.0);
        stressed.observe_text("I am anxious and stressed");
        let v = runtime_steer(&stressed, Router::Varuna);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].0, "calm");
        assert!(v[0].1 > 0.0, "Varuna steers toward calm");
        assert!(
            runtime_steer(&stressed, Router::Indra).is_empty(),
            "Indra must not steer anxiety into the model"
        );
    }

    #[test]
    fn test_neutral_identical_for_indra_and_varuna() {
        let st = BhavState::neutral();
        assert_eq!(
            runtime_profile(&st, Router::Indra),
            runtime_profile(&st, Router::Varuna)
        );
    }

    #[test]
    fn test_active_stressed_indra_differs_from_varuna() {
        let mut st = BhavState::active(read_text("I am anxious and stressed"), 0.9, 1.0);
        st.observe_text("I am anxious and stressed");
        let p_indra = runtime_profile(&st, Router::Indra);
        let p_varuna = runtime_profile(&st, Router::Varuna);
        assert_ne!(p_indra.system_preamble, p_varuna.system_preamble);
        assert!(p_varuna.system_preamble.contains("calm"));
        assert!(p_varuna.temperature < p_indra.temperature);
    }
}

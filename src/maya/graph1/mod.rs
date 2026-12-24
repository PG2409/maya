//! Graph1: governed multi-agent task graphs (`GRAPH1_ROADMAP.md` §0–§5).

pub mod bench;
pub mod graph;
pub mod ledger;
pub mod code_team;
pub mod mood;
pub mod reputation;
pub mod review_bench;
pub mod roles;
pub mod run;

use crate::maya::shree::ShreeProfile;
use crate::server::OpenAiChatMessage;
use crate::local_model::LocalModel;
use crate::tefq_engine::TefqGenerateConfig;

/// Minimal completion interface implemented by both `TefqMoeEngine` and deterministic `FakeAgent`.
pub trait Agent {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String>;

    /// Sets the emotional steering for the following `complete` calls: `(concept, multiplier)`
    /// pairs from a role's `PersonaSpec.steer`; empty = steering off. Agents without a verified
    /// Shree profile ignore it.
    fn set_persona(&mut self, _steer: &[(String, f32)]) -> Result<(), String> {
        Ok(())
    }

    /// True when `set_persona` with these concepts actually changes the model
    /// (a Shree profile in which at least one of them passed every gate).
    fn steering_available(&self, _concepts: &[&str]) -> bool {
        false
    }
}

/// Agent sharing the one loaded model.
pub struct EngineAgent<'a> {
    pub engine: &'a mut dyn LocalModel,
    pub temperature: f32,
    pub total_tokens: usize,
    /// Verified emotion vectors for this model (from `sri shree`).
    pub profile: Option<ShreeProfile>,
    /// Research/demo only: also apply vectors that failed a Shree gate (still bounded by their
    /// measured safe strengths). Off by default.
    pub allow_unverified: bool,
    /// Ends an answer in the middle once it is set.
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl<'a> EngineAgent<'a> {
    pub fn new(engine: &'a mut dyn LocalModel, temperature: f32) -> Self {
        Self {
            engine,
            temperature,
            total_tokens: 0,
            profile: None,
            allow_unverified: false,
            stop: None,
        }
    }

    /// Attaches a Shree profile after checking it was measured on this model type.
    pub fn with_profile(mut self, profile: ShreeProfile) -> Result<Self, String> {
        if profile.model_type != self.engine.model_type() {
            return Err(format!(
                "Shree profile is for '{}' but the model is '{}'",
                profile.model_type,
                self.engine.model_type()
            ));
        }
        self.profile = Some(profile);
        Ok(self)
    }
}

impl Agent for EngineAgent<'_> {
    fn set_persona(&mut self, steer: &[(String, f32)]) -> Result<(), String> {
        let steering = self
            .profile
            .as_ref()
            .map(|p| p.steering_terms(steer, self.allow_unverified))
            .unwrap_or_default();
        self.engine.set_steering(steering)
    }

    fn steering_available(&self, concepts: &[&str]) -> bool {
        self.profile.as_ref().is_some_and(|p| {
            p.vectors
                .iter()
                .any(|v| (v.passed || self.allow_unverified) && concepts.contains(&v.concept.as_str()))
        })
    }

    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        let msgs = [
            OpenAiChatMessage {
                role: "system".to_string(),
                content: system.to_string(),
            },
            OpenAiChatMessage {
                role: "user".to_string(),
                content: user.to_string(),
            },
        ];
        let cfg = TefqGenerateConfig {
            max_tokens: (max_tokens as usize).clamp(1, 2048),
            greedy: self.temperature <= 1e-6,
            temperature: self.temperature.max(0.0),
            seed: 42,
        };
        let res = match &self.stop {
            None => self.engine.chat(&msgs, None, &cfg, None)?,
            Some(stop) => {
                let stopped = || stop.load(std::sync::atomic::Ordering::Relaxed);
                let res = self.engine.chat(&msgs, None, &cfg, Some(&mut |_: &str| !stopped()));
                if stopped() {
                    // Half an answer must not count as one.
                    return Err("Stopped. Start it again to carry on.".into());
                }
                res?
            }
        };
        self.total_tokens += res.generated_count;
        Ok(res.text)
    }
}

/// Deterministic scripted agent for unit tests.
pub struct FakeAgent {
    pub responses: std::collections::VecDeque<String>,
    pub seen_prompts: Vec<(String, String)>,
}

impl FakeAgent {
    pub fn new(responses: Vec<&str>) -> Self {
        Self {
            responses: responses.into_iter().map(str::to_string).collect(),
            seen_prompts: Vec::new(),
        }
    }
}

impl Agent for FakeAgent {
    fn complete(&mut self, system: &str, user: &str, _max_tokens: u32) -> Result<String, String> {
        self.seen_prompts
            .push((system.to_string(), user.to_string()));
        self.responses
            .pop_front()
            .ok_or_else(|| "FakeAgent exhausted scripted responses".to_string())
    }
}

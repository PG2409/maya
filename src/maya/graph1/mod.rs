//! Graph1: governed multi-agent task graphs (`GRAPH1_ROADMAP.md` §0–§5).

pub mod bench;
pub mod graph;
pub mod ledger;
pub mod roles;
pub mod run;

use crate::server::{format_chat_prompt, OpenAiChatMessage};
use crate::tefq_engine::{TefqGenerateConfig, TefqMoeEngine};

/// Minimal completion interface implemented by both `TefqMoeEngine` and deterministic `FakeAgent`.
pub trait Agent {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String>;
}

/// Engine-backed agent sharing one loaded `TefqMoeEngine`.
pub struct EngineAgent<'a> {
    pub engine: &'a mut TefqMoeEngine,
    pub temperature: f32,
    pub total_tokens: usize,
}

impl<'a> EngineAgent<'a> {
    pub fn new(engine: &'a mut TefqMoeEngine, temperature: f32) -> Self {
        Self {
            engine,
            temperature,
            total_tokens: 0,
        }
    }
}

impl Agent for EngineAgent<'_> {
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
        let prompt = format_chat_prompt(&msgs, &self.engine.manifest.model_type);
        let cfg = TefqGenerateConfig {
            max_tokens: (max_tokens as usize).clamp(1, 2048),
            greedy: self.temperature <= 1e-6,
            temperature: self.temperature.max(0.0),
            seed: 42,
        };
        let res = self.engine.generate(&prompt, &cfg)?;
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

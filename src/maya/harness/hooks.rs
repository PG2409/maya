//! Harness² layer 4: control-loop hooks, run around every model call, plus the step trace that the
//! evolution loop reads. Hooks are code, not prompt text: on a 1B-active model, prompt rules gave
//! 0/20 compliance where a code gate gave 100% (docs/graph1_bench.md).

use crate::maya::graph1::Agent;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

/// Short replies such as "NONE" legitimately repeat; only longer repeats count as a loop.
pub const MIN_LOOP_CHARS: usize = 20;
pub const CHARS_PER_TOKEN: usize = 3;

/// One hook. Every variant is plain data, so evolved hooks never contain runnable code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HookSpec {
    /// Pre-step: stops the run after too many model calls, too much time or too many tokens.
    StepWatchdog { max_steps: usize, max_wall_s: u64, max_total_tokens: usize },
    /// Pre-step: refuses a call whose prompt plus answer would not fit the model's context.
    ContextGuard { context_tokens: usize },
    /// Pre-step: caps the answer length of these roles.
    MaxTokens { roles: Vec<String>, max_tokens: u32 },
    /// Post-step: a role that repeats one of its earlier replies gets one retry with this note.
    LoopBreaker { note: String },
    /// Post-step: replies of these roles must contain a fenced code block, else one retry with the note.
    FencedCode { roles: Vec<String>, note: String },
}

impl HookSpec {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::StepWatchdog { .. } => "step_watchdog",
            Self::ContextGuard { .. } => "context_guard",
            Self::MaxTokens { .. } => "max_tokens",
            Self::LoopBreaker { .. } => "loop_breaker",
            Self::FencedCode { .. } => "fenced_code",
        }
    }
}

/// One model call as the harness saw it. Holds sizes and hashes, not the prompt or reply text.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Step {
    pub step: usize,
    pub role: String,
    pub prompt_chars: usize,
    pub reply_chars: usize,
    pub ms: u64,
    /// Hash of the normalised final reply: the same reply to a new prompt for one role is a stalled loop.
    pub reply_hash: u64,
    /// Same prompt, same reply is just greedy decoding, not a loop.
    #[serde(default)]
    pub prompt_hash: u64,
    pub fenced: bool,
    /// What hooks did ("loop_breaker: retry", "context_guard: abort ...").
    pub events: Vec<String>,
}

/// A skill's playbook, appended to the system prompt of the roles it names.
#[derive(Clone, Debug, PartialEq)]
pub struct SkillText {
    pub id: String,
    pub roles: Vec<String>,
    pub text: String,
}

/// The agent making a call, read from its system prompt ("Role: LEADER", "You are coder-1, ...").
pub fn agent_name(system: &str, fallback: &str) -> String {
    if let Some(role) = system.split("Role: ").nth(1).and_then(|r| r.split_whitespace().next()) {
        let lower = role.to_lowercase();
        let mut c = lower.chars();
        return c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default();
    }
    if let Some(rest) = system.split("You are ").nth(1) {
        let rest = rest.strip_prefix("the ").unwrap_or(rest);
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '-').collect();
        if !name.is_empty() && name != "one" {
            return name;
        }
    }
    fallback.to_string()
}

/// "coder" matches coder-1 and coder-2; "*" matches every role; otherwise names compare case-insensitively.
pub fn role_matches(roles: &[String], name: &str) -> bool {
    let n = name.to_lowercase();
    roles.iter().any(|r| {
        let r = r.to_lowercase();
        r == "*" || n == r || n.strip_prefix(r.as_str()).is_some_and(|rest| rest.starts_with('-'))
    })
}

pub fn reply_hash(reply: &str) -> u64 {
    let norm: String = reply.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    norm.hash(&mut h);
    h.finish()
}

/// Wraps any `Agent` with skills and hooks and records a trace. Hook stops come back as an
/// `Err("harness ...")` from `complete`, which ends the run like any other model error.
pub struct HookedAgent<'a> {
    inner: &'a mut dyn Agent,
    hooks: Vec<HookSpec>,
    skills: Vec<SkillText>,
    start: Instant,
    tokens: usize,
    pub trace: Vec<Step>,
}

impl<'a> HookedAgent<'a> {
    pub fn new(inner: &'a mut dyn Agent, hooks: Vec<HookSpec>, skills: Vec<SkillText>) -> Self {
        Self { inner, hooks, skills, start: Instant::now(), tokens: 0, trace: Vec::new() }
    }

    /// Rough count of generated tokens so far (reply chars / 3), retries included.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    fn stop(&mut self, role: String, prompt_chars: usize, why: String) -> Result<String, String> {
        self.trace.push(Step { step: self.trace.len() + 1, role, prompt_chars, events: vec![why.clone()], ..Step::default() });
        Err(format!("harness {why}"))
    }
}

impl Agent for HookedAgent<'_> {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        let role = agent_name(system, "Maya");
        let mut sys = system.to_string();
        for s in self.skills.iter().filter(|s| role_matches(&s.roles, &role)) {
            sys.push_str("\n\n");
            sys.push_str(&s.text);
        }
        let prompt_chars = sys.len() + user.len();
        let mut max = max_tokens;
        for h in &self.hooks {
            if let HookSpec::MaxTokens { roles, max_tokens: cap } = h {
                if role_matches(roles, &role) {
                    max = max.min(*cap);
                }
            }
        }
        for h in self.hooks.clone() {
            match h {
                HookSpec::StepWatchdog { max_steps, max_wall_s, max_total_tokens } => {
                    let over = self.trace.len() >= max_steps || self.start.elapsed() >= Duration::from_secs(max_wall_s) || self.tokens >= max_total_tokens;
                    if over {
                        let why = format!(
                            "step_watchdog: stopped after {} steps, {} s, ~{} tokens",
                            self.trace.len(),
                            self.start.elapsed().as_secs(),
                            self.tokens
                        );
                        return self.stop(role, prompt_chars, why);
                    }
                }
                HookSpec::ContextGuard { context_tokens } => {
                    let need = prompt_chars / CHARS_PER_TOKEN + max as usize + 64;
                    if need > context_tokens {
                        let why = format!("context_guard: prompt needs ~{need} of {context_tokens} tokens");
                        return self.stop(role, prompt_chars, why);
                    }
                }
                _ => {}
            }
        }

        let t0 = Instant::now();
        let mut events = Vec::new();
        let mut reply = self.inner.complete(&sys, user, max)?;
        let prompt_hash = reply_hash(&format!("{sys}\n{user}"));
        let repeated = reply.len() >= MIN_LOOP_CHARS && self.trace.iter().any(|s| s.role == role && s.reply_hash == reply_hash(&reply) && s.prompt_hash != prompt_hash);
        // At most one retry per step, from the first post-step hook that objects.
        let retry = self.hooks.iter().find_map(|h| match h {
            HookSpec::LoopBreaker { note } if repeated => Some(("loop_breaker", note.clone())),
            HookSpec::FencedCode { roles, note } if role_matches(roles, &role) && !reply.contains("```") => Some(("fenced_code", note.clone())),
            _ => None,
        });
        if let Some((id, note)) = retry {
            events.push(format!("{id}: retry"));
            self.tokens += reply.len() / CHARS_PER_TOKEN;
            reply = self.inner.complete(&format!("{sys}\n\n{note}"), user, max)?;
        }
        self.tokens += reply.len() / CHARS_PER_TOKEN;
        self.trace.push(Step {
            step: self.trace.len() + 1,
            role,
            prompt_chars,
            reply_chars: reply.len(),
            ms: t0.elapsed().as_millis() as u64,
            reply_hash: reply_hash(&reply),
            prompt_hash,
            fenced: reply.contains("```"),
            events,
        });
        Ok(reply)
    }

    fn set_persona(&mut self, steer: &[(String, f32)]) -> Result<(), String> {
        self.inner.set_persona(steer)
    }

    fn steering_available(&self, concepts: &[&str]) -> bool {
        self.inner.steering_available(concepts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    fn coder_sys() -> &'static str {
        "You are coder-1, a careful Python developer."
    }

    #[test]
    fn test_names_and_role_matching() {
        assert_eq!(agent_name(coder_sys(), "x"), "coder-1");
        assert_eq!(agent_name("You are the Inspector of a team", "x"), "Inspector");
        assert_eq!(agent_name("Plan things. Role: PLANNER", "x"), "Planner");
        assert!(role_matches(&["coder".into()], "coder-2") && !role_matches(&["coder".into()], "coderx"));
        assert!(role_matches(&["*".into()], "Leader") && role_matches(&["inspector".into()], "Inspector"));
    }

    #[test]
    fn test_skills_reach_only_their_roles_and_hooks_retry_once() {
        let mut fake = FakeAgent::new(vec!["no fence here", "```python\nx = 1\n```", "fine"]);
        {
            let hooks = vec![HookSpec::FencedCode { roles: vec!["coder".into()], note: "Use one fenced block.".into() }];
            let skills = vec![SkillText { id: "s".into(), roles: vec!["coder".into()], text: "RULE: check empty input.".into() }];
            let mut h = HookedAgent::new(&mut fake, hooks, skills);
            assert!(h.complete(coder_sys(), "fix it", 100).unwrap().contains("```"));
            assert_eq!(h.trace[0].events, ["fenced_code: retry"]);
            assert!(h.trace[0].fenced);
            h.complete("You are the Inspector of a team", "review", 100).unwrap();
            assert!(h.trace[1].events.is_empty());
        }
        let prompts: Vec<&str> = fake.seen_prompts.iter().map(|(s, _)| s.as_str()).collect();
        assert!(prompts[0].contains("RULE: check empty input.") && prompts[1].ends_with("Use one fenced block."));
        assert!(!prompts[2].contains("RULE"), "the Inspector does not get the coder's skill");
    }

    #[test]
    fn test_watchdog_context_guard_and_loop_breaker() {
        let mut fake = FakeAgent::new(vec!["the same long answer here", "The same   long answer here", "a new answer"]);
        let hooks = vec![
            HookSpec::StepWatchdog { max_steps: 2, max_wall_s: 60, max_total_tokens: 10_000 },
            HookSpec::ContextGuard { context_tokens: 400 },
            HookSpec::LoopBreaker { note: "Try something different.".into() },
        ];
        let mut h = HookedAgent::new(&mut fake, hooks, Vec::new());
        h.complete(coder_sys(), "go", 100).unwrap();
        assert_eq!(h.complete(coder_sys(), "go on", 100).unwrap(), "a new answer", "a repeat is retried once");
        assert_eq!(h.trace[1].events, ["loop_breaker: retry"]);
        let e = h.complete(coder_sys(), "go", 100).unwrap_err();
        assert!(e.starts_with("harness step_watchdog"), "{e}");
        let mut fake2 = FakeAgent::new(vec!["x"]);
        let mut h2 = HookedAgent::new(&mut fake2, vec![HookSpec::ContextGuard { context_tokens: 400 }], Vec::new());
        assert!(h2.complete(coder_sys(), &"y".repeat(1200), 100).unwrap_err().contains("context_guard"));
        assert!(h2.complete(coder_sys(), "short", 100).is_ok());
        let mut fake3 = FakeAgent::new(vec!["NONE", "NONE"]);
        let mut h3 = HookedAgent::new(&mut fake3, vec![HookSpec::LoopBreaker { note: "n".into() }], Vec::new());
        h3.complete(coder_sys(), "a", 10).unwrap();
        h3.complete(coder_sys(), "b", 10).unwrap();
        assert!(h3.trace[1].events.is_empty(), "a short repeated reply is not a loop");
    }
}

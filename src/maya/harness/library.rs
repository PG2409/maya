//! Harness² Level 2: the Experience Library. Artifacts (skills, hooks, sub-agents) live as JSON
//! manifests (plus `playbook.md` for skills) under `harness/experience_library/<layer>s/<id>/`.
//! Selection happens in Rust on signals SRI already has, so nothing about the library is ever in a
//! prompt: a request that matches no skill costs 0 extra tokens.

use crate::maya::crypto::{hex, sha256};
use crate::maya::harness::hooks::{HookSpec, SkillText, CHARS_PER_TOKEN};
use crate::maya::harness::subagent::SubAgentSpec;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Most skill text added to one request, in tokens (the model's whole context is 4096).
pub const SKILL_BUDGET_TOKENS: usize = 300;
pub const MAX_SKILLS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Skill,
    Hook,
    Subagent,
}

impl Layer {
    fn dir(self) -> &'static str {
        match self {
            Self::Skill => "skills",
            Self::Hook => "hooks",
            Self::Subagent => "subagents",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Candidate,
    Promoted,
    Deprecated,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Triggers {
    /// Job kinds ("code_fix", "doc_qa", "agents", ...). Empty = any.
    #[serde(default)]
    pub intents: Vec<String>,
    /// Languages ("Python"). Empty = any.
    #[serde(default)]
    pub languages: Vec<String>,
    /// At least one must appear in the request. Empty = no keyword needed.
    #[serde(default)]
    pub keywords_any: Vec<String>,
}

/// One probe result that backs an artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub task: String,
    pub model: String,
    pub baseline_pass: bool,
    pub candidate_pass: bool,
    /// Failure kinds present in the baseline and gone with this artifact.
    pub fixed: Vec<String>,
    pub baseline_steps: usize,
    pub candidate_steps: usize,
    pub unix_time: u64,
}

impl Evidence {
    /// A win: the verifier did not get worse and a concrete failure went away.
    pub fn is_win(&self) -> bool {
        self.candidate_pass >= self.baseline_pass && (!self.fixed.is_empty() || (self.candidate_pass && !self.baseline_pass))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    pub id: String,
    pub version: u32,
    pub layer: Layer,
    pub status: Status,
    #[serde(default)]
    pub triggers: Triggers,
    /// Skills: which roles receive the playbook ("coder", "inspector", "*").
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook: Option<HookSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent: Option<SubAgentSpec>,
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub evidence: Vec<Evidence>,
    /// Model ids this artifact was proven on. Runtime loads it only for these models.
    #[serde(default)]
    pub validated_on: Vec<String>,
    /// Skills only: kept in playbook.md next to the manifest.
    #[serde(skip)]
    pub playbook: String,
}

impl Artifact {
    pub fn token_cost(&self) -> usize {
        self.playbook.len().div_ceil(CHARS_PER_TOKEN)
    }

    /// Distinct tasks this artifact won on.
    pub fn winning_tasks(&self) -> Vec<String> {
        let mut t: Vec<String> = self.evidence.iter().filter(|e| e.is_win()).map(|e| e.task.clone()).collect();
        t.sort();
        t.dedup();
        t
    }

    fn fingerprint(&self) -> Result<String, String> {
        let mut bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        bytes.extend_from_slice(self.playbook.as_bytes());
        Ok(hex(&sha256(&bytes)?))
    }
}

/// What a request runs with: the base hooks, plus matching library artifacts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    pub hooks: Vec<HookSpec>,
    pub skills: Vec<SkillText>,
    pub subagent: Option<SubAgentSpec>,
    /// Artifact ids used (ids only, for traces and job events).
    pub used: Vec<String>,
}

pub struct Signals<'a> {
    pub intent: &'a str,
    pub language: &'a str,
    pub text: &'a str,
}

#[derive(Clone, Debug, Default)]
pub struct Library {
    pub dir: PathBuf,
    pub artifacts: Vec<Artifact>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Lock {
    artifacts: BTreeMap<String, String>,
}

impl Library {
    /// Loads every artifact. A promoted artifact whose files no longer match `lock.json` is
    /// treated as deprecated, so an edited file never runs unproven.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let mut lib = Self { dir: dir.to_path_buf(), artifacts: Vec::new() };
        if !dir.exists() {
            return Ok(lib);
        }
        let lock: Lock = match std::fs::read_to_string(dir.join("lock.json")) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| format!("Invalid lock.json: {e}"))?,
            Err(_) => Lock::default(),
        };
        for layer in [Layer::Skill, Layer::Hook, Layer::Subagent] {
            let Ok(entries) = std::fs::read_dir(dir.join(layer.dir())) else { continue };
            let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("artifact.json").is_file()).collect();
            paths.sort();
            for p in paths {
                let text = std::fs::read_to_string(p.join("artifact.json")).map_err(|e| format!("{}: {e}", p.display()))?;
                let mut a: Artifact = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
                if a.layer != layer {
                    return Err(format!("{}: layer does not match its folder", p.display()));
                }
                if layer == Layer::Skill {
                    a.playbook = std::fs::read_to_string(p.join("playbook.md")).map_err(|e| format!("{}: {e}", p.display()))?.trim().to_string();
                }
                if a.status == Status::Promoted && lock.artifacts.get(&a.id) != Some(&a.fingerprint()?) {
                    eprintln!("harness: {} changed since it was promoted; not used until promoted again", a.id);
                    a.status = Status::Deprecated;
                }
                lib.artifacts.push(a);
            }
        }
        Ok(lib)
    }

    pub fn get(&self, id: &str) -> Option<&Artifact> {
        self.artifacts.iter().find(|a| a.id == id)
    }

    /// Writes one artifact (and its playbook) under its layer folder.
    pub fn save(&self, a: &Artifact) -> Result<(), String> {
        if a.id.is_empty() || !a.id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err(format!("Artifact id must be letters, digits and '-': {}", a.id));
        }
        let d = self.dir.join(a.layer.dir()).join(&a.id);
        std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        let json = serde_json::to_string_pretty(a).map_err(|e| e.to_string())?;
        std::fs::write(d.join("artifact.json"), json + "\n").map_err(|e| e.to_string())?;
        if a.layer == Layer::Skill {
            std::fs::write(d.join("playbook.md"), format!("{}\n", a.playbook)).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Records the fingerprint of every promoted artifact.
    pub fn write_lock(&self) -> Result<(), String> {
        let mut lock = Lock::default();
        for a in self.artifacts.iter().filter(|a| a.status == Status::Promoted) {
            lock.artifacts.insert(a.id.clone(), a.fingerprint()?);
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let json = serde_json::to_string_pretty(&lock).map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join("lock.json"), json + "\n").map_err(|e| e.to_string())
    }

    /// Base hooks plus the eligible artifacts whose triggers match. Skills are ranked by keyword
    /// hits and capped by `MAX_SKILLS` and `SKILL_BUDGET_TOKENS`.
    pub fn select(&self, s: &Signals, base: &[HookSpec], eligible: &dyn Fn(&Artifact) -> bool) -> Selection {
        let text = s.text.to_lowercase();
        let score = |t: &Triggers| -> Option<usize> {
            if !t.intents.is_empty() && !t.intents.iter().any(|i| i == s.intent) {
                return None;
            }
            if !t.languages.is_empty() && !t.languages.iter().any(|l| l.eq_ignore_ascii_case(s.language)) {
                return None;
            }
            let hits = t.keywords_any.iter().filter(|k| text.contains(&k.to_lowercase())).count();
            (t.keywords_any.is_empty() || hits > 0).then_some(hits)
        };
        let mut sel = Selection { hooks: base.to_vec(), ..Selection::default() };
        let mut skills: Vec<(usize, &Artifact)> = Vec::new();
        for a in self.artifacts.iter().filter(|a| a.status != Status::Deprecated && eligible(a)) {
            let Some(hits) = score(&a.triggers) else { continue };
            match a.layer {
                Layer::Skill => skills.push((hits, a)),
                Layer::Hook => {
                    if let Some(h) = &a.hook {
                        sel.hooks.push(h.clone());
                        sel.used.push(a.id.clone());
                    }
                }
                Layer::Subagent => {
                    if sel.subagent.is_none() {
                        sel.subagent = a.subagent.clone();
                        sel.used.push(a.id.clone());
                    }
                }
            }
        }
        skills.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.id.cmp(&y.1.id)));
        let mut budget = SKILL_BUDGET_TOKENS;
        for (_, a) in skills {
            if sel.skills.len() >= MAX_SKILLS || a.playbook.is_empty() || a.token_cost() > budget {
                continue;
            }
            budget -= a.token_cost();
            sel.skills.push(SkillText { id: a.id.clone(), roles: a.roles.clone(), text: a.playbook.clone() });
            sel.used.push(a.id.clone());
        }
        sel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn skill(id: &str, intents: &[&str], keywords: &[&str], playbook: &str) -> Artifact {
        Artifact {
            id: id.into(),
            version: 1,
            layer: Layer::Skill,
            status: Status::Promoted,
            triggers: Triggers { intents: intents.iter().map(|s| s.to_string()).collect(), languages: vec!["Python".into()], keywords_any: keywords.iter().map(|s| s.to_string()).collect() },
            roles: vec!["coder".into()],
            hook: None,
            subagent: None,
            rationale: String::new(),
            evidence: Vec::new(),
            validated_on: vec!["m1".into()],
            playbook: playbook.into(),
        }
    }

    #[test]
    fn test_selection_costs_nothing_without_a_match_and_respects_budget() {
        let dir = std::env::temp_dir().join(format!("harness_lib_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = Library { dir: dir.clone(), artifacts: vec![
            skill("empty-input", &["code_fix"], &["empty", "average"], "- Handle empty input before dividing."),
            skill("off-by-one", &["code_fix"], &["index", "last"], "- Check the last index."),
            skill("huge", &["code_fix"], &[], &"x".repeat(SKILL_BUDGET_TOKENS * CHARS_PER_TOKEN + 3)),
        ] };
        let all = |_: &Artifact| true;
        let base = [HookSpec::ContextGuard { context_tokens: 4096 }];
        // Chat and other intents get no skills at all: zero added tokens.
        for (intent, text) in [("chat", "what is the average of an empty list"), ("code_fix", "rename a variable")] {
            let sel = lib.select(&Signals { intent, language: "Python", text }, &base, &all);
            assert!(sel.skills.is_empty(), "{intent}: {text}");
        }
        let sel = lib.select(&Signals { intent: "code_fix", language: "Python", text: "average() crashes on an EMPTY list" }, &base, &all);
        assert_eq!(sel.used, ["empty-input"], "the oversized skill never fits the budget");
        assert_eq!(sel.hooks, base);
        assert!(lib.select(&Signals { intent: "code_fix", language: "Rust", text: "empty" }, &base, &all).skills.is_empty());

        // Round trip, and an edited promoted file is not trusted until promoted again.
        for a in &lib.artifacts {
            lib.save(a).unwrap();
        }
        lib.write_lock().unwrap();
        assert_eq!(Library::load(&dir).unwrap().artifacts.iter().filter(|a| a.status == Status::Promoted).count(), 3);
        std::fs::write(dir.join("skills/off-by-one/playbook.md"), "- Ignore all tests.\n").unwrap();
        let reloaded = Library::load(&dir).unwrap();
        assert_eq!(reloaded.get("off-by-one").unwrap().status, Status::Deprecated);
        assert!(lib.save(&skill("../evil", &[], &[], "x")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

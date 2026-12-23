//! Harness² Level 1, offline only: Propose → Probe → Compose on stored tasks (`sri evolve`).
//!
//! - **Propose**: run the task once on the current harness, extract failures deterministically from
//!   the trace and the verifier, then two editors suggest edits that must each cite a failure. The
//!   Workflow Mechanic is rule-based (hooks, sub-agents); the Domain Expert is a model writing a
//!   short playbook (skills).
//! - **Probe**: run each candidate harness on the same task, same greedy decoding, same budget.
//! - **Compose**: keep only edits whose cited failure disappears, with the verifier no worse, no new
//!   failure kind, bounded cost and no regression on sibling tasks; drop neutral edits by ablation.
//!
//! The verifier is never the model: hidden tests in the Python sandbox, or exact answers. Editors
//! never see the tests. Evolved artifacts are data (text and hook settings), never runnable code.

use crate::maya::graph1::code_team::{run_code_team, CodeTeamOptions, PythonChecks};
use crate::maya::graph1::reputation::Leaderboard;
use crate::maya::graph1::Agent;
use crate::maya::harness::hooks::{HookSpec, HookedAgent, Step, MIN_LOOP_CHARS};
use crate::maya::harness::library::{Artifact, Evidence, Layer, Library, Selection, Signals, Status, Triggers};
use crate::maya::harness::subagent::{self, SubAgentSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Characters of a document the chat path puts in the prompt directly (app::DOC_CHARS_IN_CHAT).
pub const DIRECT_DOC_CHARS: usize = 4_500;
const MAX_EDITS_PER_EDITOR: usize = 4;
const MAX_ABLATIONS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    CodeFix,
    DocQa,
}

impl TaskKind {
    pub fn intent(self) -> &'static str {
        match self {
            Self::CodeFix => "code_fix",
            Self::DocQa => "doc_qa",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Budget {
    pub max_steps: usize,
    pub max_wall_s: u64,
    pub max_total_tokens: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self { max_steps: 24, max_wall_s: 900, max_total_tokens: 12_000 }
    }
}

/// `harness/tasks/<id>/task.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct TaskSpec {
    pub id: String,
    pub kind: TaskKind,
    #[serde(default)]
    pub language: String,
    pub prompt: String,
    /// The code to fix, or the document to read (relative to the task folder).
    pub fixture: String,
    /// code_fix: hidden test file of plain asserts (relative to the task folder). Editors never see it.
    #[serde(default)]
    pub tests: String,
    /// doc_qa: every one must appear in the answer (case-insensitive).
    #[serde(default)]
    pub answers: Vec<String>,
    #[serde(default)]
    pub siblings: Vec<String>,
    #[serde(default)]
    pub budget: Budget,
    #[serde(skip)]
    pub dir: PathBuf,
}

impl TaskSpec {
    pub fn load(root: &Path, id: &str) -> Result<Self, String> {
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err(format!("Bad task id: {id}"));
        }
        let dir = root.join("tasks").join(id);
        let p = dir.join("task.json");
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut t: Self = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
        if t.id != id {
            return Err(format!("{}: id is {}, expected {id}", p.display(), t.id));
        }
        t.dir = dir;
        Ok(t)
    }

    fn read(&self, rel: &str) -> Result<String, String> {
        if rel.contains("..") || Path::new(rel).is_absolute() {
            return Err(format!("{}: paths must stay in the task folder", self.id));
        }
        std::fs::read_to_string(self.dir.join(rel)).map_err(|e| format!("{} {rel}: {e}", self.id))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    ToolError,
    ContextOverflow,
    LoopStall,
    SchemaViolation,
    WrongOutput,
    Budget,
}

impl FailureKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ToolError => "tool_error",
            Self::ContextOverflow => "context_overflow",
            Self::LoopStall => "loop_stall",
            Self::SchemaViolation => "schema_violation",
            Self::WrongOutput => "wrong_output",
            Self::Budget => "budget",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub id: String,
    pub kind: FailureKind,
    pub step: usize,
    pub evidence: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunResult {
    pub task: String,
    pub label: String,
    pub pass: bool,
    pub detail: String,
    pub steps: usize,
    pub tokens: usize,
    pub wall_ms: u64,
    /// doc_qa: characters of the raw document that reached the answering prompt.
    pub raw_chars_in_main: usize,
    pub used: Vec<String>,
    pub failures: Vec<Failure>,
    pub trace: Vec<Step>,
}

impl RunResult {
    pub fn kinds(&self) -> BTreeSet<FailureKind> {
        self.failures.iter().map(|f| f.kind).collect()
    }
}

/// Everything a run needs besides the model.
pub struct Env {
    pub root: PathBuf,
    pub python: PathBuf,
    pub model: String,
    pub base: Vec<HookSpec>,
}

impl Env {
    fn sandbox(&self, task: &str) -> PathBuf {
        self.root.join("runs").join(task).join("sandbox")
    }
}

fn watchdog(b: &Budget) -> HookSpec {
    HookSpec::StepWatchdog { max_steps: b.max_steps, max_wall_s: b.max_wall_s, max_total_tokens: b.max_total_tokens }
}

/// Code names defined in the fixture: editors must not write them into reusable artifacts.
fn fixture_names(code: &str) -> Vec<String> {
    code.lines()
        .filter_map(|l| {
            let l = l.trim_start();
            l.strip_prefix("def ").or_else(|| l.strip_prefix("class "))
        })
        .map(|rest| rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect::<String>())
        .filter(|n| n.len() >= 3)
        .collect()
}

/// Runs one task on one harness and verifies the result. Never panics on model failure: errors
/// become failures in the result.
pub fn run_task(agent: &mut dyn Agent, env: &Env, task: &TaskSpec, sel: &Selection, label: &str) -> Result<RunResult, String> {
    let fixture = task.read(&task.fixture)?;
    let mut hooks = sel.hooks.clone();
    hooks.push(watchdog(&task.budget));
    let start = Instant::now();
    let mut hooked = HookedAgent::new(agent, hooks, sel.skills.clone());
    let mut raw_in_main = 0;
    let mut early = Vec::new();
    let outcome: Result<(bool, String), String> = match task.kind {
        TaskKind::CodeFix => {
            let lang = if task.language.is_empty() { "Python" } else { task.language.as_str() };
            let full = format!(
                "{}\n\nThis is the user's current code (file {}). Fix it and keep the user's own style:\n```{}\n{}\n```",
                task.prompt,
                task.fixture,
                lang.to_ascii_lowercase(),
                fixture.trim()
            );
            let opts = CodeTeamOptions { coders: 1, max_fix_rounds: 1, emotion_on: false, steering_on: false, language: "Python" };
            let checks = PythonChecks { python: env.python.clone(), run_tests: false };
            let mut board = Leaderboard::default();
            match run_code_team(&mut hooked, &full, &opts, &mut board, &checks) {
                Ok(r) => match r.best.and_then(|i| r.outcomes.get(i)) {
                    None => Ok((false, "no solution was chosen".into())),
                    Some(best) => {
                        let tests = task.read(&task.tests)?;
                        let program = format!("{}\n\n{}\n", best.code, tests);
                        let v = checks.run_program_at(&program, &env.sandbox(&task.id))?;
                        let ok = v["status"] == "ok";
                        let detail = if ok { "hidden tests passed".to_string() } else { format!("{} (line {})", v["error"].as_str().unwrap_or(""), v["line"]) };
                        Ok((ok, detail))
                    }
                },
                Err(e) => Err(e),
            }
        }
        TaskKind::DocQa => {
            let name = task.fixture.rsplit('/').next().unwrap_or(&task.fixture).to_string();
            let context = match &sel.subagent {
                Some(spec) => subagent::digest(&mut hooked, spec, &name, &fixture, &task.prompt).map(|d| format!("Notes from \"{name}\", read in parts:\n{}", d.text)),
                None => {
                    let part: String = fixture.chars().take(DIRECT_DOC_CHARS).collect();
                    raw_in_main = part.len();
                    if part.len() < fixture.len() {
                        early.push((FailureKind::ContextOverflow, 0, format!("only the first {} of {} characters of {name} fit in the prompt", part.len(), fixture.len())));
                    }
                    Ok(format!("The file \"{name}\" (first part only):\n<<<\n{part}\n>>>"))
                }
            };
            context.and_then(|c| {
                let reply = hooked.complete(
                    "You are Maya. Answer the question in one sentence using only the text you are given. If it does not say, answer: not in the document. Role: ANSWER",
                    &format!("{c}\n\nQuestion: {}", task.prompt),
                    120,
                )?;
                let low = reply.to_lowercase();
                let ok = !task.answers.is_empty() && task.answers.iter().all(|a| low.contains(&a.to_lowercase()));
                Ok((ok, format!("answer: {}", reply.trim().chars().take(160).collect::<String>())))
            })
        }
    };
    let tokens = hooked.tokens();
    let trace = std::mem::take(&mut hooked.trace);
    drop(hooked);
    let (pass, detail, error) = match outcome {
        Ok((p, d)) => (p, d, None),
        Err(e) => (false, e.clone(), Some(e)),
    };
    let failures = extract_failures(&trace, pass, &detail, error.as_deref(), early);
    Ok(RunResult {
        task: task.id.clone(),
        label: label.into(),
        pass,
        detail,
        steps: trace.len(),
        tokens,
        wall_ms: start.elapsed().as_millis() as u64,
        raw_chars_in_main: raw_in_main,
        used: sel.used.clone(),
        failures,
        trace,
    })
}

/// Deterministic failure extraction: no model looks at the trace.
pub fn extract_failures(trace: &[Step], pass: bool, detail: &str, error: Option<&str>, early: Vec<(FailureKind, usize, String)>) -> Vec<Failure> {
    let mut out: Vec<(FailureKind, usize, String)> = early;
    for (i, s) in trace.iter().enumerate() {
        if s.reply_chars >= MIN_LOOP_CHARS && trace[..i].iter().any(|p| p.role == s.role && p.reply_hash == s.reply_hash && p.prompt_hash != s.prompt_hash) {
            out.push((FailureKind::LoopStall, s.step, format!("{} repeated an earlier reply", s.role)));
        }
        if s.reply_chars > 0 && s.role.starts_with("coder") && !s.fenced {
            out.push((FailureKind::SchemaViolation, s.step, format!("{} replied without a fenced code block", s.role)));
        }
    }
    match error {
        Some(e) if e.contains("step_watchdog") => out.push((FailureKind::Budget, trace.len(), e.to_string())),
        Some(e) if e.contains("context_guard") => out.push((FailureKind::ContextOverflow, trace.len(), e.to_string())),
        Some(e) => out.push((FailureKind::ToolError, trace.len(), e.to_string())),
        None => {}
    }
    if !pass {
        out.push((FailureKind::WrongOutput, trace.len(), detail.chars().take(200).collect()));
    }
    // One failure per kind: the first occurrence is the evidence.
    let mut seen = BTreeSet::new();
    out.into_iter()
        .filter(|(k, ..)| seen.insert(*k))
        .enumerate()
        .map(|(i, (kind, step, evidence))| Failure { id: format!("F{}", i + 1), kind, step, evidence })
        .collect()
}

/// A proposed artifact and the baseline failures it claims to fix.
#[derive(Clone, Debug)]
pub struct Edit {
    pub editor: &'static str,
    pub artifact: Artifact,
    pub fixes: Vec<FailureKind>,
}

fn new_artifact(lib: &Library, id: &str, layer: Layer, triggers: Triggers, rationale: String) -> Artifact {
    let version = lib.get(id).map_or(1, |a| a.version + 1);
    Artifact {
        id: id.into(),
        version,
        layer,
        status: Status::Candidate,
        triggers,
        roles: Vec::new(),
        hook: None,
        subagent: None,
        rationale,
        evidence: lib.get(id).map(|a| a.evidence.clone()).unwrap_or_default(),
        validated_on: lib.get(id).map(|a| a.validated_on.clone()).unwrap_or_default(),
        playbook: String::new(),
    }
}

/// Workflow Mechanic: rule-based fixes for loop and context failures (hooks and sub-agents only).
pub fn mechanic(task: &TaskSpec, failures: &[Failure], lib: &Library) -> Vec<Edit> {
    let trig = Triggers { intents: vec![task.kind.intent().into()], ..Triggers::default() };
    let mut out = Vec::new();
    for f in failures {
        let why = format!("{} {}: {}", f.id, f.kind.as_str(), f.evidence);
        let edit = match (f.kind, task.kind) {
            (FailureKind::LoopStall, _) => {
                let mut a = new_artifact(lib, "loop-breaker", Layer::Hook, trig.clone(), why);
                a.hook = Some(HookSpec::LoopBreaker { note: "Your answer repeats an earlier one. Take a different approach and give a complete, different answer.".into() });
                a
            }
            (FailureKind::SchemaViolation, TaskKind::CodeFix) => {
                let mut a = new_artifact(lib, "coder-fenced-code", Layer::Hook, trig.clone(), why);
                a.hook = Some(HookSpec::FencedCode { roles: vec!["coder".into()], note: "Reply with the complete code in one fenced code block.".into() });
                a
            }
            (FailureKind::ContextOverflow, TaskKind::DocQa) => {
                let mut a = new_artifact(lib, "doc-reader", Layer::Subagent, trig.clone(), why);
                a.subagent = Some(SubAgentSpec::default());
                a
            }
            (FailureKind::ContextOverflow | FailureKind::Budget, TaskKind::CodeFix) => {
                let mut a = new_artifact(lib, "short-reviews", Layer::Hook, trig.clone(), why);
                a.hook = Some(HookSpec::MaxTokens { roles: vec!["inspector".into(), "leader".into()], max_tokens: 220 });
                a
            }
            _ => continue,
        };
        if !out.iter().any(|e: &Edit| e.artifact.id == edit.id) {
            out.push(Edit { editor: "mechanic", artifact: edit, fixes: vec![f.kind] });
        }
    }
    out.truncate(MAX_EDITS_PER_EDITOR);
    out
}

const STOPWORDS: [&str; 24] = [
    "the", "and", "that", "this", "with", "when", "from", "into", "have", "does", "should", "returns", "return", "instead", "function", "code", "file",
    "make", "work", "fix", "it", "for", "list", "value",
];

/// Domain Expert: a model writes 3-5 general rules for this kind of mistake (a skill). It sees the
/// task prompt and the verifier's error message, never the tests. Task-specific names are removed.
pub fn domain_expert(agent: &mut dyn Agent, task: &TaskSpec, base: &RunResult, lib: &Library) -> Result<Option<Edit>, String> {
    let Some(wrong) = base.failures.iter().find(|f| f.kind == FailureKind::WrongOutput) else { return Ok(None) };
    if task.kind != TaskKind::CodeFix {
        return Ok(None);
    }
    let lang = if task.language.is_empty() { "Python" } else { task.language.as_str() };
    let user = format!(
        "A small coding model got this kind of task wrong.\nTask: {}\nWhat the check reported: {}\n\nWrite 3 to 5 short rules, one per line, each starting with \"- \", that would help a {lang} coder avoid this kind of mistake in general. Do not mention specific function, variable or file names.",
        task.prompt, wrong.evidence
    );
    let reply = agent.complete(&format!("You are a senior {lang} reviewer who writes short, general checklists. Role: EXPERT"), &user, 180)?;
    let names = fixture_names(&task.read(&task.fixture)?);
    let stem = task.fixture.rsplit('/').next().unwrap_or("").split('.').next().unwrap_or("").to_lowercase();
    let rules: Vec<String> = reply
        .lines()
        .map(str::trim)
        .filter_map(|l| l.strip_prefix("- ").or_else(|| l.strip_prefix("* ")))
        .map(|l| l.trim().chars().take(160).collect::<String>())
        .filter(|l| l.len() >= 12)
        .filter(|l| {
            let low = l.to_lowercase();
            !names.iter().any(|n| low.contains(&n.to_lowercase())) && (stem.len() < 3 || !low.contains(&stem))
        })
        .take(5)
        .collect();
    if rules.is_empty() {
        return Ok(None);
    }
    let mut keywords: Vec<String> = task
        .prompt
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 4 && !STOPWORDS.contains(w) && !names.iter().any(|n| n.eq_ignore_ascii_case(w)))
        .map(str::to_string)
        .collect();
    keywords.dedup();
    keywords.truncate(4);
    let id = format!("{}-rules-{}", lang.to_ascii_lowercase(), keywords.first().map_or("general", String::as_str));
    let trig = Triggers { intents: vec!["code_fix".into()], languages: vec![lang.into()], keywords_any: keywords };
    let mut a = new_artifact(lib, &id, Layer::Skill, trig, format!("{} wrong_output: {}", wrong.id, wrong.evidence));
    a.roles = vec!["coder".into()];
    a.playbook = format!("Checklist for this kind of fix:\n{}", rules.iter().map(|r| format!("- {r}")).collect::<Vec<_>>().join("\n"));
    Ok(Some(Edit { editor: "domain", artifact: a, fixes: vec![FailureKind::WrongOutput] }))
}

/// Did this edit fix what it cited, given the baseline and candidate runs?
fn edit_fixed(edit: &Edit, base: &RunResult, cand: &RunResult) -> Vec<FailureKind> {
    let (b, c) = (base.kinds(), cand.kinds());
    edit.fixes.iter().copied().filter(|k| b.contains(k) && !c.contains(k)).collect()
}

/// The compose rules for one candidate run against the baseline. `Err` says why it is rejected.
pub fn acceptable(base: &RunResult, cand: &RunResult) -> Result<(), String> {
    if base.pass && !cand.pass {
        return Err("the verifier got worse".into());
    }
    let new: Vec<&str> = cand.kinds().difference(&base.kinds()).map(|k| k.as_str()).collect();
    if !new.is_empty() {
        return Err(format!("new failure kinds: {}", new.join(", ")));
    }
    let now_passes = cand.pass && !base.pass;
    if !now_passes && cand.steps as f64 > base.steps as f64 * 1.2 + 1.0 {
        return Err(format!("cost grew from {} to {} steps without fixing the verifier", base.steps, cand.steps));
    }
    Ok(())
}

fn better(a: &RunResult, b: &RunResult) -> bool {
    (a.pass, std::cmp::Reverse(a.failures.len()), std::cmp::Reverse(a.steps)) > (b.pass, std::cmp::Reverse(b.failures.len()), std::cmp::Reverse(b.steps))
}

/// Report of one `sri evolve` run.
#[derive(Debug, Default)]
pub struct Outcome {
    pub report: PathBuf,
    pub kept: Vec<String>,
    pub baseline_pass: bool,
    pub final_pass: bool,
}

/// Propose → Probe → Compose for one task, up to `rounds` rounds. `dry_run` stops after the baseline.
pub fn evolve_task(agent: &mut dyn Agent, env: &Env, task_id: &str, rounds: usize, dry_run: bool, log: &mut dyn FnMut(&str)) -> Result<Outcome, String> {
    let task = TaskSpec::load(&env.root, task_id)?;
    let siblings: Vec<TaskSpec> = task.siblings.iter().map(|s| TaskSpec::load(&env.root, s)).collect::<Result<_, _>>()?;
    let lib_dir = env.root.join("experience_library");
    let mut lib = Library::load(&lib_dir)?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let run_dir = env.root.join("runs").join(&task.id).join(stamp.to_string());
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    let mut report = format!("# Harness evolution: {}\n\n- Model: `{}`\n- Task kind: {}\n- Prompt: {}\n- Siblings: {}\n\n", task.id, env.model, task.kind.intent(), task.prompt, if task.siblings.is_empty() { "none".into() } else { task.siblings.join(", ") });
    let mut kept_ids: Vec<String> = Vec::new();
    let mut out = Outcome::default();

    for round in 1..=rounds.max(1) {
        let eligible_ids = kept_ids.clone();
        let model = env.model.clone();
        let current = move |a: &Artifact| (a.status == Status::Promoted && a.validated_on.contains(&model)) || eligible_ids.contains(&a.id);
        let select = |lib: &Library, t: &TaskSpec, extra: &[String]| {
            let extra = extra.to_vec();
            let cur = current.clone();
            lib.select(&Signals { intent: t.kind.intent(), language: &t.language, text: &t.prompt }, &env.base, &move |a: &Artifact| cur(a) || extra.contains(&a.id))
        };
        log(&format!("round {round}: baseline on {}", task.id));
        let base = run_task(agent, env, &task, &select(&lib, &task, &[]), "baseline")?;
        save_json(&run_dir.join(format!("r{round}-baseline.json")), &base)?;
        if round == 1 {
            out.baseline_pass = base.pass;
        }
        out.final_pass = base.pass;
        let _ = writeln!(report, "## Round {round}\n\n**Baseline** ({}): {}\n", if base.pass { "pass" } else { "fail" }, base.detail);
        report.push_str(&failure_table(&base));
        if dry_run {
            report.push_str("\nDry run: stopped after the baseline.\n");
            break;
        }
        if base.pass && base.failures.is_empty() {
            report.push_str("\nNothing to fix: the task passes with no failures.\n");
            break;
        }

        // Propose
        let mut edits = mechanic(&task, &base.failures, &lib);
        log(&format!("round {round}: domain expert"));
        if let Some(e) = domain_expert(agent, &task, &base, &lib)? {
            edits.push(e);
        }
        if edits.is_empty() {
            report.push_str("\nNo editor could tie an edit to a concrete failure. Stopping.\n");
            break;
        }
        report.push_str("\n**Proposed edits**\n\n");
        for e in &edits {
            let _ = writeln!(report, "- `{}` ({}, {:?}) fixes {}: {}", e.artifact.id, e.editor, e.artifact.layer, kinds_str(&e.fixes), e.artifact.rationale);
        }

        // Probe: mechanic set, domain set, both.
        let mech: Vec<Edit> = edits.iter().filter(|e| e.editor == "mechanic").cloned().collect();
        let dom: Vec<Edit> = edits.iter().filter(|e| e.editor == "domain").cloned().collect();
        let mut sets: Vec<(&str, Vec<Edit>)> = Vec::new();
        for (name, set) in [("mechanic", mech.clone()), ("domain", dom.clone()), ("both", edits.clone())] {
            if !set.is_empty() && !sets.iter().any(|(_, s)| s.len() == set.len()) {
                sets.push((name, set));
            }
        }
        let with = |set: &[Edit]| {
            let mut l = lib.clone();
            for e in set {
                l.artifacts.retain(|a| a.id != e.artifact.id);
                l.artifacts.push(e.artifact.clone());
            }
            l
        };
        let mut ranked: Vec<(String, Vec<Edit>, RunResult)> = Vec::new();
        report.push_str("\n**Probe** (same task, same decoding, same budget)\n\n| Harness | Verifier | Failures | Steps | ~Tokens | Seconds | Compose |\n|---|---|---|---|---|---|---|\n");
        let _ = writeln!(report, "| baseline | {} | {} | {} | {} | {} | |", pf(base.pass), kinds_str(&base.kinds().into_iter().collect::<Vec<_>>()), base.steps, base.tokens, base.wall_ms / 1000);
        for (name, set) in &sets {
            log(&format!("round {round}: probe {name}"));
            let ids: Vec<String> = set.iter().map(|e| e.artifact.id.clone()).collect();
            let l = with(set);
            let cand = run_task(agent, env, &task, &select(&l, &task, &ids), name)?;
            save_json(&run_dir.join(format!("r{round}-{name}.json")), &cand)?;
            let verdict = acceptable(&base, &cand);
            let _ = writeln!(report, "| {name} | {} | {} | {} | {} | {} | {} |", pf(cand.pass), kinds_str(&cand.kinds().into_iter().collect::<Vec<_>>()), cand.steps, cand.tokens, cand.wall_ms / 1000, verdict.as_ref().map_or_else(|e| format!("rejected: {e}"), |()| "ok".into()));
            if verdict.is_ok() {
                ranked.push((name.to_string(), set.clone(), cand));
            }
        }
        ranked.sort_by(|a, b| if better(&a.2, &b.2) { std::cmp::Ordering::Less } else if better(&b.2, &a.2) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });

        // Compose: the best acceptable set whose edits each fixed what they cited and that does not
        // regress a sibling; then ablate neutral edits.
        let mut chosen: Option<(Vec<Edit>, RunResult, Vec<Evidence>)> = None;
        for (name, set, cand) in ranked {
            let set: Vec<Edit> = set.into_iter().filter(|e| !edit_fixed(e, &base, &cand).is_empty()).collect();
            if set.is_empty() {
                let _ = writeln!(report, "\n- `{name}`: no edit removed the failure it cited; discarded.");
                continue;
            }
            let ids: Vec<String> = set.iter().map(|e| e.artifact.id.clone()).collect();
            let l = with(&set);
            let mut sib_ev = Vec::new();
            let mut regressed = None;
            for s in &siblings {
                log(&format!("round {round}: sibling {} for {name}", s.id));
                let sb = run_task(agent, env, s, &select(&lib, s, &[]), "sibling-baseline")?;
                let sc = run_task(agent, env, s, &select(&l, s, &ids), "sibling-candidate")?;
                save_json(&run_dir.join(format!("r{round}-{}-{name}.json", s.id)), &sc)?;
                if sb.pass && !sc.pass {
                    regressed = Some(s.id.clone());
                    break;
                }
                let fixed = sb.kinds().difference(&sc.kinds()).map(|k| k.as_str().to_string()).collect();
                sib_ev.push(Evidence { task: s.id.clone(), model: env.model.clone(), baseline_pass: sb.pass, candidate_pass: sc.pass, fixed, baseline_steps: sb.steps, candidate_steps: sc.steps, unix_time: stamp });
            }
            if let Some(s) = regressed {
                let _ = writeln!(report, "\n- `{name}`: regressed sibling {s}; discarded.");
                continue;
            }
            chosen = Some((set, cand, sib_ev));
            break;
        }
        let Some((mut set, cand, sib_ev)) = chosen else {
            report.push_str("\nNo candidate passed the compose rules. Nothing was kept.\n");
            break;
        };
        if set.len() > 1 {
            for e in set.clone().iter().take(MAX_ABLATIONS) {
                let rest: Vec<Edit> = set.iter().filter(|x| x.artifact.id != e.artifact.id).cloned().collect();
                let ids: Vec<String> = rest.iter().map(|x| x.artifact.id.clone()).collect();
                log(&format!("round {round}: ablate {}", e.artifact.id));
                let without = run_task(agent, env, &task, &select(&with(&rest), &task, &ids), &format!("without-{}", e.artifact.id))?;
                if without.pass >= cand.pass && without.kinds().is_subset(&cand.kinds()) {
                    let _ = writeln!(report, "\n- `{}`: neutral (the result is the same without it); dropped.", e.artifact.id);
                    set = rest;
                }
            }
        }

        report.push_str("\n**Kept**\n\n");
        for e in &set {
            let mut a = e.artifact.clone();
            let fixed = edit_fixed(e, &base, &cand);
            a.evidence.push(Evidence {
                task: task.id.clone(),
                model: env.model.clone(),
                baseline_pass: base.pass,
                candidate_pass: cand.pass,
                fixed: fixed.iter().map(|k| k.as_str().to_string()).collect(),
                baseline_steps: base.steps,
                candidate_steps: cand.steps,
                unix_time: stamp,
            });
            for ev in &sib_ev {
                // Credit this artifact only for the sibling failures it was meant to fix.
                let fixed = ev.fixed.iter().filter(|k| e.fixes.iter().any(|f| f.as_str() == k.as_str())).cloned().collect();
                a.evidence.push(Evidence { fixed, ..ev.clone() });
            }
            lib.save(&a)?;
            let _ = writeln!(report, "- `{}` v{} ({:?}, candidate): fixed {}; wins on {} task(s): {}", a.id, a.version, a.layer, kinds_str(&fixed), a.winning_tasks().len(), a.winning_tasks().join(", "));
            lib.artifacts.retain(|x| x.id != a.id);
            lib.artifacts.push(a);
            kept_ids.push(e.artifact.id.clone());
            out.kept.push(e.artifact.id.clone());
        }
        out.final_pass = cand.pass;
        if cand.pass && cand.failures.is_empty() {
            report.push_str("\nThe task now passes with no failures.\n");
            break;
        }
    }
    report.push_str("\nKept artifacts are **candidates**. `sri evolve --promote <id>` promotes one once it has wins on at least 2 tasks; only promoted artifacts run in the app.\n");
    out.report = run_dir.join("compose_report.md");
    std::fs::write(&out.report, &report).map_err(|e| format!("{}: {e}", out.report.display()))?;
    Ok(out)
}

/// Promotes a candidate that won on at least 2 tasks; it becomes usable at runtime on those models.
pub fn promote(root: &Path, id: &str) -> Result<String, String> {
    let mut lib = Library::load(&root.join("experience_library"))?;
    let a = lib.artifacts.iter_mut().find(|a| a.id == id).ok_or_else(|| format!("No artifact {id}"))?;
    let wins = a.winning_tasks();
    if wins.len() < 2 {
        return Err(format!("{id} has wins on {} task(s) ({}); promotion needs at least 2", wins.len(), wins.join(", ")));
    }
    a.status = Status::Promoted;
    for e in a.evidence.iter().filter(|e| e.is_win()) {
        if !a.validated_on.contains(&e.model) {
            a.validated_on.push(e.model.clone());
        }
    }
    let msg = format!("Promoted {id} (wins on {}; validated on {})", wins.join(", "), a.validated_on.join(", "));
    let a = a.clone();
    lib.save(&a)?;
    lib.write_lock()?;
    Ok(msg)
}

fn pf(p: bool) -> &'static str {
    if p {
        "pass"
    } else {
        "fail"
    }
}

fn kinds_str(k: &[FailureKind]) -> String {
    if k.is_empty() {
        "none".into()
    } else {
        k.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", ")
    }
}

fn failure_table(r: &RunResult) -> String {
    if r.failures.is_empty() {
        return "No failures.\n".into();
    }
    let mut s = String::from("| Id | Kind | Step | Evidence |\n|---|---|---|---|\n");
    for f in &r.failures {
        let _ = writeln!(s, "| {} | {} | {} | {} |", f.id, f.kind.as_str(), f.step, f.evidence.replace('|', "/").replace('\n', " "));
    }
    s
}

fn save_json<T: Serialize>(path: &Path, v: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    fn step(n: usize, role: &str, hash: u64, fenced: bool) -> Step {
        Step { step: n, role: role.into(), prompt_chars: 10, reply_chars: 40, reply_hash: hash, prompt_hash: n as u64, fenced, ..Step::default() }
    }

    fn root(tag: &str) -> PathBuf {
        let r = std::env::temp_dir().join(format!("harness_evolve_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&r);
        r
    }

    fn doc_task(root: &Path, id: &str, sib: &[&str]) {
        let d = root.join("tasks").join(id);
        std::fs::create_dir_all(&d).unwrap();
        let doc = format!("{}The launch date is 14 March.", "Filler sentence about the project. ".repeat(200));
        std::fs::write(d.join("doc.txt"), doc).unwrap();
        let spec = serde_json::json!({ "id": id, "kind": "doc_qa", "prompt": "When is the launch?", "fixture": "doc.txt", "answers": ["14 march"], "siblings": sib });
        std::fs::write(d.join("task.json"), spec.to_string()).unwrap();
    }

    #[test]
    fn test_failures_are_extracted_without_a_model() {
        let trace = [step(1, "coder-1", 7, false), step(2, "Inspector", 9, false), step(3, "coder-1", 7, true)];
        let f = extract_failures(&trace, false, "AssertionError (line 4)", Some("harness step_watchdog: stopped"), Vec::new());
        let kinds: Vec<FailureKind> = f.iter().map(|f| f.kind).collect();
        assert_eq!(kinds, [FailureKind::SchemaViolation, FailureKind::LoopStall, FailureKind::Budget, FailureKind::WrongOutput]);
        assert_eq!(f[1].step, 3);
        assert_eq!(f.iter().map(|f| f.id.as_str()).collect::<Vec<_>>(), ["F1", "F2", "F3", "F4"]);
        let same = [Step { prompt_hash: 1, ..step(1, "Inspector", 9, true) }, Step { prompt_hash: 1, ..step(2, "Inspector", 9, true) }];
        assert!(extract_failures(&same, true, "", None, Vec::new()).is_empty(), "same prompt, same reply is not a loop");
    }

    #[test]
    fn test_compose_rules() {
        let run = |pass: bool, steps: usize, kinds: &[FailureKind]| RunResult {
            task: "t".into(),
            label: "x".into(),
            pass,
            detail: String::new(),
            steps,
            tokens: 0,
            wall_ms: 0,
            raw_chars_in_main: 0,
            used: Vec::new(),
            failures: kinds.iter().map(|k| Failure { id: "F".into(), kind: *k, step: 0, evidence: String::new() }).collect(),
            trace: Vec::new(),
        };
        let base = run(false, 10, &[FailureKind::LoopStall, FailureKind::WrongOutput]);
        assert!(acceptable(&base, &run(true, 30, &[])).is_ok(), "fixing the verifier may cost more");
        assert!(acceptable(&base, &run(false, 10, &[FailureKind::WrongOutput])).is_ok());
        assert!(acceptable(&base, &run(false, 20, &[FailureKind::WrongOutput])).unwrap_err().contains("cost grew"));
        assert!(acceptable(&base, &run(false, 10, &[FailureKind::WrongOutput, FailureKind::Budget])).unwrap_err().contains("new failure"));
        assert!(acceptable(&run(true, 5, &[]), &run(false, 5, &[FailureKind::WrongOutput])).unwrap_err().contains("worse"));
        let e = Edit { editor: "mechanic", artifact: new_artifact(&Library::default(), "x", Layer::Hook, Triggers::default(), String::new()), fixes: vec![FailureKind::LoopStall] };
        assert_eq!(edit_fixed(&e, &base, &run(false, 10, &[FailureKind::WrongOutput])), [FailureKind::LoopStall]);
        assert!(edit_fixed(&e, &base, &base).is_empty());
    }

    #[test]
    fn test_doc_task_evolves_a_reader_and_promotion_needs_two_wins() {
        let root = root("doc");
        std::fs::create_dir_all(root.join("base")).unwrap();
        std::fs::write(root.join("base/base.json"), r#"{"hooks":[{"kind":"context_guard","context_tokens":4096}]}"#).unwrap();
        doc_task(&root, "dq-a", &["dq-b"]);
        doc_task(&root, "dq-b", &[]);
        let env = Env { root: root.clone(), python: "python".into(), model: "m@1".into(), base: super::super::Base::load(&root).unwrap().hooks };
        // Scripted model: the baseline sees only the start and answers wrongly; the reader finds the
        // fact in the last part. Order: baseline answer, then probe (4 parts + answer), then the
        // sibling baseline answer and sibling candidate (4 parts + answer).
        let mut script = vec!["not in the document"];
        script.extend(["NONE", "NONE", "Launch date: 14 March.", "The launch is on 14 March."]);
        script.push("not in the document");
        script.extend(["NONE", "NONE", "Launch date: 14 March.", "The launch is on 14 March."]);
        let mut fake = FakeAgent::new(script);
        let mut lines = Vec::new();
        let out = evolve_task(&mut fake, &env, "dq-a", 1, false, &mut |l| lines.push(l.to_string())).unwrap();
        assert!(!out.baseline_pass && out.final_pass, "{:?}", std::fs::read_to_string(&out.report));
        assert_eq!(out.kept, ["doc-reader"]);
        let report = std::fs::read_to_string(&out.report).unwrap();
        assert!(report.contains("context_overflow") && report.contains("| mechanic | pass |"), "{report}");
        let lib = Library::load(&root.join("experience_library")).unwrap();
        let a = lib.get("doc-reader").unwrap();
        assert_eq!((a.status, a.winning_tasks()), (Status::Candidate, vec!["dq-a".to_string(), "dq-b".to_string()]));
        // The probe kept raw document text out of the answering prompt.
        let probe: RunResult = serde_json::from_str(&std::fs::read_to_string(out.report.with_file_name("r1-mechanic.json")).unwrap()).unwrap();
        assert_eq!(probe.raw_chars_in_main, 0);

        assert!(promote(&root, "doc-reader").unwrap().contains("validated on m@1"));
        let rt = super::super::Runtime { base: env.base.clone(), library: Library::load(&root.join("experience_library")).unwrap(), model: "m@1".into(), promoted_off: Default::default() };
        assert!(rt.select("doc_qa", "", "when is the launch").subagent.is_some());
        let other = super::super::Runtime { model: "other@2".into(), ..rt };
        assert!(other.select("doc_qa", "", "x").subagent.is_none(), "never used on a model it was not proven on");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_promotion_refuses_single_task_and_mechanic_cites_failures() {
        let root = root("promo");
        let lib = Library::load(&root.join("experience_library")).unwrap();
        let mut a = new_artifact(&lib, "loop-breaker", Layer::Hook, Triggers::default(), "x".into());
        a.hook = Some(HookSpec::LoopBreaker { note: "n".into() });
        a.evidence.push(Evidence { task: "t1".into(), model: "m".into(), baseline_pass: false, candidate_pass: false, fixed: vec!["loop_stall".into()], baseline_steps: 1, candidate_steps: 1, unix_time: 0 });
        lib.save(&a).unwrap();
        assert!(promote(&root, "loop-breaker").unwrap_err().contains("at least 2"));
        let lib = Library::load(&root.join("experience_library")).unwrap();
        let task = TaskSpec { id: "t".into(), kind: TaskKind::CodeFix, language: "Python".into(), prompt: "p".into(), fixture: "f.py".into(), tests: String::new(), answers: Vec::new(), siblings: Vec::new(), budget: Budget::default(), dir: root.clone() };
        let f = |k| Failure { id: "F1".into(), kind: k, step: 1, evidence: "e".into() };
        let edits = mechanic(&task, &[f(FailureKind::LoopStall), f(FailureKind::WrongOutput), f(FailureKind::SchemaViolation)], &lib);
        assert_eq!(edits.iter().map(|e| e.artifact.id.as_str()).collect::<Vec<_>>(), ["loop-breaker", "coder-fenced-code"]);
        assert_eq!(edits[0].artifact.version, 2, "an existing artifact gets a new version");
        assert!(fixture_names("def average(xs):\n    pass\nclass Cart:\n").contains(&"average".to_string()));
        let _ = std::fs::remove_dir_all(&root);
    }
}

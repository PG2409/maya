# Harness² for SRI: design plan

Status: phase 1 and the offline Level 1 loop are implemented (local teacher only).
- `src/maya/harness/`: hooks, reader sub-agent, Experience Library and evolve.
- `harness/`: base hooks and 7 seed tasks.
- `sri evolve`, and `--harness` on `sri app`/`serve`.

Not built yet:
- the cloud teacher (OmniRoute);
- process isolation stronger than the existing Python sandbox;
- the full task suite and held-out split;
- Level 2 recursion beyond `--promote`.
Scope: `C:\onep\new\baseairouting` (crate `sri`; the app is Maya).
Target machine: i7-14700HX, RTX 5060 8 GB, 16 GB DDR5.

The goal is to improve SRI's agents by improving the **harness** around the model: skills, tools, sub-agents and loop hooks. The model weights stay the same.
- Harnesses evolve **offline**, on stored tasks with deterministic verifiers.
- The winning parts go into an **Experience Library**.
- At runtime SRI starts from a clean base and loads only the library pieces that match the request.
- Live user prompts are never evolved on.

---

## 0. What exists today, and what it means for the design

### 0.1 Existing code each Harness² piece builds on

| Harness² piece | Already in SRI | File |
|---|---|---|
| One choke point for every model call | `trait Agent { fn complete(system, user, max_tokens) }` | `src/maya/graph1/mod.rs` |
| Decorator around that choke point | `Tap` (counts calls, names the agent, stops on cancel) | `src/maya/app.rs` |
| Deterministic checker interface | `trait CodeChecks { syntax(); run() }`, `NoChecks` | `src/maya/graph1/code_team.rs` |
| Sandboxed script runner | `PythonChecks::spawn`: `-I -S`, `env_clear`, audit hook that blocks `os.`, `subprocess`, `socket`, `urllib`, `http` and others, 5 s timeout | `src/maya/graph1/code_team.rs` |
| System 1 router | `TriageClassifier::classify`: `Bypass` / `System1ModeA` / `System2ModeE` in under 50 µs | `src/triage.rs` |
| Deterministic tool bypass | `ToolBypassRouter::try_bypass` (JSON validation, arithmetic, radix) | `src/edme/cognitive.rs` |
| Intent router | `jobs::classify`: Learn, CodeFix, Digest, Agents or Chat | `src/maya/jobs.rs` |
| Egress gate | `gateway::check` blocks tool schemas, secrets, oversize payloads and internal state, and flags the session; the egress log stores hash and size only | `src/maya/gateway.rs` |
| Task plan per space | `provider_router::plan`: local or cloud, moods, steering | `src/maya/provider_router.rs` |
| Code-enforced rules | `IrreversibleGate`, Vak rules | `src/maya/graph1/graph.rs`, `src/maya/vak.rs` |
| Benchmarks with fixed seeds | G0-lite governance bench, review bench, triage bench | `docs/graph1_bench.md`, `docs/review_bench.md`, `data/triage_prompts.jsonl` |
| Test doubles | Scripted `Agent` (fixed replies) | `src/maya/graph1/mod.rs` |

### 0.2 Facts that shape the design

1. **The context is 4,096 tokens**, one model fits on the GPU, and all calls share one engine mutex.
   - Every token a harness adds takes room from the task.
   - Skills therefore have a hard injection budget (section 1.1).
   - "Parallel" sub-agents run one after another on the GPU. They keep separate contexts, not separate compute.
2. **Prompt rules barely work on this model** (OLMoE, about 1B active parameters).
   - G0-lite: prompt-level rules gave **0/20** exactly-once compliance.
   - Only the code gate (`IrreversibleGate`) enforced the rule.
   - The review bench found emotional framing changed nothing measurable.
   - **Design consequence:** for the small model, evolution should prefer moving behaviour into **hooks and tools (code)** over **skills (prompt text)**. Skills are the last layer to reach for, not the first.
3. **Decoding is greedy** (`EngineAgent::new(engine, 0.0)`), so a baseline run can be reproduced. "Run once" is meaningful, and baseline and candidate differ only in the harness.
4. **The model never sees tool schemas.** This is user rule 1 and is enforced by `gateway.rs`. In Harness², tools are therefore **called by the harness (hooks and code)**, never chosen by the model from a schema in its prompt. This also costs zero prompt tokens.
5. **No TOML crate is in `Cargo.toml`.**
   - Manifests are JSON (`serde_json` is already a dependency); playbooks are Markdown.
   - TOML would need a new crate, which needs your approval first.
6. **Workspace isolation.**
   - Maya's app data currently lives in `%LOCALAPPDATA%\maya`.
   - `PythonChecks` writes to `std::env::temp_dir()` (`%TEMP%`).
   - Both are outside `C:\onep`.
   - Harness² keeps everything under `C:\onep\new\baseairouting\harness\` and passes sandbox paths explicitly. Moving the app's own data root is a separate decision and is not part of this plan.

---

## 1. The four editable harness layers (no system-prompt bloat)

### 1.0 Directory schema (everything inside `C:\onep`)

```
baseairouting/harness/
  base/
    base.json                 # clean base harness: builtin hooks + budgets, no skills (tracked)
  experience_library/         # promoted, reusable artifacts (tracked, read-only at runtime)
    index.json                # generated: trigger tags -> artifact ids (never sent to the model)
    lock.json                 # pinned set: id -> version + sha256 + validated model hashes
    skills/<id>/skill.json  playbook.md
    tools/<id>/tool.json    [check.py]           # builtin Rust tools have no script
    subagents/<id>/subagent.json  [prompt.md]
    hooks/<id>/hook.json    [hook.py]
  tasks/                      # evolution task suite (tracked)
    <task-id>/task.json  fixtures/  verify/       # verify/ is hidden from editors
    splits.json               # dev / held-out assignment, fixed once
  runs/                       # gitignored: traces, sandboxes, reports
    <task-id>/<run-id>/{baseline,cand-mech,cand-domain,cand-both}/
        trace.jsonl  verdict.json  workspace/  tmp/
      compose_report.md
  evolve.json                 # budgets and teacher endpoint for `sri evolve` (no secrets)
```

- `.gitignore` gains `/harness/runs/`.
- Secrets (teacher API keys) are never stored here. They live in the teacher's own config (section 5).

New Rust module: `src/maya/harness/` with `mod.rs` (types), `assemble.rs`, `hooks.rs`, `tools.rs`, `subagent.rs`, `evolve.rs` and `library.rs`.

### 1.1 On-demand skills: playbooks that cost 0 tokens until triggered

The base cost is zero because nothing about skills goes into the prompt unless a skill matches. Matching happens in Rust, on signals SRI already computes.

`skills/py-fix-offbyone/skill.json`:
```json
{
  "id": "py-fix-offbyone",
  "version": "1.2.0",
  "layer": "skill",
  "triggers": {
    "intents": ["code_fix"],
    "triage": ["System2ModeE"],
    "languages": ["Python"],
    "keywords_any": ["index", "range", "off by one", "last element"],
    "min_score": 2
  },
  "inject": { "roles": ["coder", "inspector"], "position": "system_suffix" },
  "max_tokens": 160,
  "status": "promoted",
  "provenance": { "tasks": ["cf-007", "cf-019"], "runs": ["..."], "base": "base@3" },
  "validated_on": ["olmoe_tefq@<weights sha256>"]
}
```

`playbook.md` holds plain instructions. It may be at most `max_tokens` long, which the assembler checks with `CHARS_PER_TOKEN`.

```rust
pub struct Signals<'a> {
    pub intent: JobKind,              // jobs::classify
    pub triage: TriageDecision,       // triage::TriageClassifier::classify
    pub language: &'static str,       // app::language_of(path)
    pub text: &'a str,                // task text, for keywords only
    pub model: &'a str,               // weights hash: artifacts must be validated on it
}

pub struct SkillIndex { /* loaded once from experience_library/index.json */ }
impl SkillIndex {
    /// Highest-scoring promoted skills whose triggers match, within the token budget.
    pub fn select(&self, s: &Signals, budget_tokens: usize) -> Vec<&Skill>;
}
```

Budget rules for the 4k context:
- `SKILL_BUDGET_TOKENS = 300` per request in total.
- At most 2 skills.
- Each skill is injected only into the roles it names.
- With no match, 0 tokens are added. A unit test asserts this with a scripted `Agent` that records prompts.

### 1.2 Custom tools: deterministic checks that replace LLM reasoning

The harness calls tools; the model is never offered them. A tool turns "ask the model whether this is right" into a check that cannot hallucinate.

```rust
pub struct ToolInput<'a> { pub code: &'a str, pub language: &'a str, pub workspace: &'a Path, pub args: &'a Value }
pub struct ToolResult { pub pass: bool, pub findings: Vec<String>, pub metrics: serde_json::Map<String, Value> }

pub trait HarnessTool {
    fn id(&self) -> &str;
    fn run(&self, input: &ToolInput) -> ToolResult;   // must be deterministic and time-bounded
}
```

- **Builtin Rust tools**, registered by name:
  - `python_syntax`, which wraps the existing `PythonChecks::syntax`;
  - `json_schema`;
  - `fenced_code_present`;
  - `diff_size` (rejects whole-file rewrites for a one-line bug);
  - `bypass` (`ToolBypassRouter`).
- **Script tools**, written as `check.py`, run through the same sandbox runner as `PythonChecks::spawn`:
  - `-I -S`, `env_clear`, cwd set to the run's `workspace/`, `TMP`/`TEMP` set to the run's `tmp/`;
  - the audit hook blocks network and process creation;
  - input is JSON on stdin and output is a JSON `ToolResult` on stdout;
  - 5 s timeout.

`tool.json`:
```json
{ "id": "py-assert-runner", "version": "1.0.0", "layer": "tool", "kind": "script",
  "entry": "check.py", "timeout_ms": 5000, "triggers": { "intents": ["code_fix"], "languages": ["Python"] } }
```

`CodeChecks` stays as it is. A small adapter exposes `HarnessTool`s as `CodeChecks`, so `run_code_team` needs no signature change for the first tools.

### 1.3 Sub-agents: heavy reads in a separate context

Today a Drive file goes straight into the chat prompt (`DOC_CHARS_IN_CHAT = 4500` characters), so a big file crowds out the conversation. A sub-agent reads the raw text in its own, history-free `complete()` calls and returns only a short digest.

```rust
pub struct SubAgentSpec {
    pub id: String,
    pub input: InputKind,          // File | Log | Url (Url disabled until a fetcher is approved)
    pub chunk_chars: usize,        // e.g. 6000 (fits 4k context with the instruction)
    pub max_calls: usize,          // e.g. 8
    pub digest_chars: usize,       // e.g. 800: the ONLY text that reaches the main agent
    pub question_aware: bool,      // map step sees the user's question, reduce step merges
}

pub struct Digest { pub text: String, pub sources: Vec<(usize, usize)>, pub calls: usize, pub truncated: bool }

pub fn run_subagent(agent: &mut dyn Agent, spec: &SubAgentSpec, raw: &str, question: &str) -> Result<Digest, String>;
```

- Isolation is **by context**: every call starts with an empty history, and the main agent's messages receive only `Digest.text`.
- On this hardware the calls run one after another on the shared engine.
- `sources` records which character ranges each claim came from, so a deterministic check can confirm that quoted numbers appear in the raw text.
- Logs and evolution traces are summarised the same way before an editor sees them (section 2).

### 1.4 Control-loop hooks: code that runs inside SRI's agent loop

```rust
pub struct StepCtx<'a> { pub step: usize, pub role: &'a str, pub system: &'a str, pub user: &'a str,
                         pub max_tokens: u32, pub elapsed: Duration, pub tokens_so_far: usize }
pub struct FinishCtx<'a> { pub task: &'a str, pub output: &'a str, pub language: &'a str, pub workspace: &'a Path }

pub enum HookVerdict {
    Continue,
    Amend { system_suffix: String },        // pre-step only; counted against the skill budget
    Retry { note: String },                 // post-step / pre-finish: one more step with the note
    Abort { reason: String },               // stop the run, record the failure
}

pub trait Hook {
    fn pre_step(&mut self, _s: &StepCtx) -> HookVerdict { HookVerdict::Continue }
    fn post_step(&mut self, _s: &StepCtx, _reply: &str) -> HookVerdict { HookVerdict::Continue }
    fn pre_finish(&mut self, _f: &FinishCtx) -> HookVerdict { HookVerdict::Continue }
}
```

**Injection point.** `HookedAgent` is an `Agent` decorator, the same pattern as `Tap` in `app.rs`.
- It calls `pre_step` before `inner.complete()` and `post_step` after it.
- `Retry` is bounded by `max_retries_per_step` (default 1).
- `pre_finish` needs one new optional parameter: `CodeTeamOptions.finish_gate: Option<&mut dyn FinishGate>`. `run_graph1` gets the same. Callers that pass `None` behave exactly as today.

**Builtin hooks**, in `base/base.json` and therefore always on:

| Hook | Stage | Rule |
|---|---|---|
| `step_watchdog` | pre-step | Abort after `max_steps` model calls, `max_wall_s`, or `max_total_tokens` |
| `context_guard` | pre-step | Abort (or ask a sub-agent to compress) if the prompt would exceed `4096 − max_tokens − 64` tokens. Today that case is a silent truncation or a 413 |
| `loop_breaker` | post-step | Retry with a note if a reply repeats a previous reply from the same role (normalised hash) |
| `schema_gate` | post-step | Coder replies must contain fenced code; JSON roles must parse |
| `test_gate` | pre-finish | Run the task's tools (syntax and tests); on failure, one `Retry` with the findings, else record an open bug |

**Script hooks** (`hook.py`) use the sandbox runner with a 2 s timeout, read JSON on stdin and write a JSON `HookVerdict` on stdout. They cannot write outside `workspace/`.

---

## 2. Level 1 evolution: Propose → Probe → Compose (offline)

```
sri evolve --task <id> [--rounds 3] [--teacher omniroute|local] [--dry-run]
sri evolve --suite dev   # every dev task, one after another
sri evolve --report <task-id>
```

**Startup checks.**
- `sri evolve` refuses to start if the Maya server is running. It tests a connection to `127.0.0.1:11435`, because two processes would each load the model, which needs twice the VRAM.
- It also refuses when free RAM is below the floor (section 4.3).

### 2.1 Task spec (`tasks/<id>/task.json`)

```json
{
  "id": "cf-007",
  "kind": "code_fix",
  "language": "Python",
  "prompt": "average() crashes on an empty list; fix it",
  "fixtures": ["fixtures/stats.py"],
  "verifier": { "kind": "script", "entry": "verify/test_stats.py", "timeout_ms": 5000 },
  "budget": { "max_steps": 14, "max_wall_s": 600, "max_total_tokens": 9000 },
  "siblings": ["cf-012", "cf-019"]
}
```

Task kinds for v1:
- `code_fix`: the existing code team, verified by hidden tests;
- `doc_qa`: a long file and a question, verified by exact or normalised answer match;
- `governance`: G0-lite scenarios, verified by counting `ACT` outputs.

### 2.2 Propose

1. **Baseline run.** The clean base harness (base hooks, no library) runs the task once with greedy decoding. Every step is written to `trace.jsonl`:
   ```json
   {"step":3,"role":"coder-1","prompt_chars":5210,"reply_chars":880,"tokens":312,"ms":9400,
    "hooks":[{"id":"schema_gate","verdict":"Retry"}],"tools":[{"id":"python_syntax","pass":false}]}
   ```
   The verifier's result is written to `verdict.json`.
2. **Failure extraction.** This step is deterministic; no model is involved.

   | Failure kind | Detected when |
   |---|---|
   | `ToolError` | A tool or script returned an error or timed out |
   | `ContextOverflow` | `context_guard` fired, or the prompt was within 5 % of the limit |
   | `LoopStall` | `loop_breaker` fired, or the same role produced the same normalised reply hash twice |
   | `SchemaViolation` | `schema_gate` fired |
   | `WrongOutput` | The verifier failed |
   | `Budget` | `step_watchdog` aborted |

   Each failure gets an id (`F1`, `F2`, …) plus the step and a short piece of evidence.
3. **Two editors**, each in its own context. Each receives the task prompt, the failure list, the current harness artifacts, and a sub-agent digest of the trace. They never see raw logs, the verifier's source, or fixture tests.
   - **Workflow Mechanic** may edit `hooks`, `tools` and `subagents`. It fixes tool errors, context bloat and loop stalls.
   - **Domain Expert** may edit `skills` only. It adds domain rules as short playbooks.
   - Both reply in JSON, one entry per edit:
     ```json
     {"edits":[{"layer":"hook","op":"add","artifact":{...hook.json...},"script":"...",
                "fixes":["F2"],"rationale":"coder-2 repeated the same patch twice (F2)"}]}
     ```
   - The parser rejects an edit that:
     - cites no failure id, or a failure id that does not exist;
     - touches `tasks/`, a verifier, `base/` or the sandbox config;
     - exceeds its layer's size limit (playbook 160 tokens, script 200 lines);
     - imports a blocked module.
   - At most 4 edits per editor per round.

### 2.3 Probe

Three candidates run in a fresh sandbox copy of the fixtures:
- `cand-mech` = base + Mechanic edits;
- `cand-domain` = base + Expert edits;
- `cand-both` = base + both sets.

All three use the same task, model, decoding, seed and budget. Each candidate also runs on the task's `siblings`, which form the regression set. Probes run one at a time on the GPU (section 4.3).

### 2.4 Compose

An edit is **kept** only if all of the following hold. This is computed per edit from the side-by-side traces in `compose_report.md`.

1. The failure it cites (`fixes`) **does not occur** in the candidate trace.
2. The candidate's verifier result is **at least as good** as the baseline's.
3. **No new failure kind** appears.
4. Cost does not get worse by more than 20 % in tokens, steps or wall time, unless the edit turned a verifier failure into a pass.
5. **No sibling task regresses**, that is, goes from pass to fail.

The candidate sets are scored first. Edits from the best set then go through **leave-one-out ablation** (at most 4 edits, so at most 4 extra probes). Any edit whose removal changes nothing is **neutral** and is discarded. Neutral and regressive edits never merge.

Output:
- `compose_report.md`: a table with baseline, each candidate and the kept set; the failures before and after; and cost.
- The merged harness, which becomes the baseline for the next round.

A task stops after 3 rounds, or earlier once the verifier passes and no failure remains.

---

## 3. Level 2 recursion: the Experience Library

### 3.1 Promotion pipeline (after each evolved task)

1. **Strip task noise.**
   - A deterministic lint rejects artifacts that contain:
     - names from the task (fixture file names, function or variable names in the fixtures, literals from the prompt);
     - absolute paths and user names;
     - anything `gateway::check` or `scrub.rs` would flag.
   - The teacher (section 5) then rewrites the artifact in general form, with trigger tags in place of task names.
2. **Re-probe the generalised version** on the origin task and its siblings. It must still meet the compose rules; a generalisation that loses the win is dropped.
3. **Deduplicate.** An artifact whose triggers overlap an existing one by at least 50 % and whose content is similar (Jaccard ≥ 0.6) becomes a **new version** of that artifact, not a new id. Versions are semver: a trigger change is minor, a behaviour change is major.
4. **Metadata**, in the artifact's JSON:
   - `status`: `candidate`, `promoted` or `deprecated`;
   - `provenance`: tasks, runs, base version;
   - `evidence`: baseline vs candidate pass rate, tokens and steps;
   - `token_cost`;
   - `validated_on`: model hashes;
   - `last_validated`.
5. **Promotion gate.**
   - `candidate` becomes `promoted` only after wins on at least **2 tasks**: the origin plus at least one other task with the same trigger tags, re-probed.
   - Promotion rewrites `index.json` and `lock.json` (sha256 of every file).
   - A promoted artifact that later loses on a weekly regression run becomes `deprecated` (section 6, phase 3).

### 3.2 Runtime: clean base plus matching artifacts only

```rust
pub struct Harness { pub skills: Vec<Skill>, pub tools: Vec<Box<dyn HarnessTool>>,
                     pub subagents: Vec<SubAgentSpec>, pub hooks: Vec<Box<dyn Hook>>, pub used: Vec<String> }

pub fn assemble(base: &BaseHarness, lib: &Library, s: &Signals) -> Harness;
```

- `run_job` in `app.rs` calls `assemble` once per job and wraps the agent in `HookedAgent`. Chat does the same for sub-agents and hooks; chat skills are allowed only for `doc_qa` in v1.
- Only `promoted` artifacts whose `validated_on` contains the loaded model's hash are eligible. Files must match `lock.json`; a hash mismatch means the artifact is skipped and a warning is logged.
- The library is **read-only at runtime**. Nothing learned from a live prompt changes it.
- `Harness.used` goes into the job's events, so a later failure can be traced to the artifacts that were active. Only ids go there, never text.
- **Nominating tasks from real use** (phase 3) is opt-in per job.
  - The user marks a failed job "use to improve Maya".
  - The text passes through `scrub.rs`, is stored only in `harness/tasks/inbox/`, and becomes a task only after the user writes or approves a verifier.
  - Bhav, Shree vectors and session history are never stored (B-5).

---

## 4. Guardrails and anti-failure mechanisms

### 4.1 Echo-chamber defence

- **Verifier ladder.** Use the first one that applies:
  1. a deterministic task verifier (hidden tests, compiler or `ast.parse`, exact-answer match, `ACT` count);
  2. a builtin tool;
  3. a judge model from a **different family** than both the proposer and the executor.
- **The proposing model never grades.** Editors and judge must be different models, and the executor (the local student) never grades its own output in evolution.
  - The existing in-loop Inspector/Leader review remains *part of the harness under test*, not the evaluator.
  - The review bench already showed that in-model review has a 4–54 % false-alarm rate.
- **Editors are blind to the verifier.** They see pass/fail and failure evidence, never `verify/` sources or hidden tests. Edits that read or modify `tasks/` are rejected at parse time.
- **Held-out split.** `splits.json` fixes the dev and held-out tasks once. Evolution reads dev tasks only, and promotion metrics are reported on held-out tasks.

### 4.2 Sandbox isolation

- **Files.** Each probe gets `runs/<task>/<run>/workspace/`, a fresh copy of the fixtures.
  - The Rust side resolves every write through the same check as `drive::resolve` (no `..`, no absolute paths, must stay under the workspace).
  - Script tools and hooks run with cwd and `TMP`/`TEMP` set to the run's directories. Today `PythonChecks` uses `%TEMP%`; evolution passes its own path.
  - The audit hook gains an `open` check: write modes are allowed only under the workspace.
- **Network.**
  - Task execution has **no egress at all**. The audit hook blocks `socket`, `urllib` and `http`, and SRI's own engine is local.
  - The only outbound traffic during evolution is editor and judge calls to the teacher endpoint (section 5). They go through `gateway::check` and the egress log, and only when `evolve.json` enables a teacher.
- **Honest limit.** Python audit hooks and env clearing stop accidents and casual cheating. They are **not a security boundary** against hostile code. Stronger isolation would need your approval first:
  - a Windows AppContainer or Windows Sandbox profile;
  - a firewall rule scoped to the runner.

  Until then, evolved scripts are limited to 200 lines, use only allowlisted modules, and are reviewed by a human in phase 2.
- **Environment.** No user or system environment variables are read or written. `sri evolve` takes its settings from `harness/evolve.json` and command-line flags only. Child processes get a cleared environment plus `SYSTEMROOT`.

### 4.3 Compute and RAM budget

| Limit | Value (v1) | Enforced by |
|---|---|---|
| Model executors at once | 1 (one engine, one mutex) | the existing engine lock; `sri evolve` refuses while the app runs |
| Sandboxed scripts at once | 2 | a semaphore in `harness::tools` |
| Sub-agent calls | in sequence | shared engine |
| Per-run step watchdog | `budget.max_steps`, `max_wall_s`, `max_total_tokens` from `task.json` | `step_watchdog` hook |
| Per-script timeout | 5 s (tools), 2 s (hooks) | the sandbox runner |
| Free RAM floor | ≥ 3 GB free before each probe; else wait 30 s, then abort the round | check before each probe |
| Trace size | ≤ 2 MB per run; replies stored as a hash plus the first 400 characters | trace writer |
| Night budget | ≤ 3 h of wall time per `--suite` run; stop between tasks, never mid-task | `sri evolve` |

- Model weights are not reloaded between probes: one process loads OLMoE once and runs baseline and candidates in sequence. This keeps NVMe MoE streaming on its normal access pattern.
- Fixture copies are small, and evolution does no bulk disk I/O.

---

## 5. Smaller-model transfer ("harness over model")

The idea is that a strong model *writes* the harness and the small local model *runs* it. The harness is the part that transfers.

### 5.1 Roles

| Role | Model | Where |
|---|---|---|
| Executor (student) | OLMoE `olmoe_tefq`, the production model | local GPU, always |
| Workflow Mechanic, Domain Expert (editors) | strong teacher | through OmniRoute, offline only |
| Generaliser (section 3.1, step 1) | strong teacher | through OmniRoute |
| Judge, only when no deterministic verifier exists | a different family from the editors | through OmniRoute |
| Solvability probe (optional) | teacher as executor, same harness | through OmniRoute |

- **Probes always run on the student.** An edit counts only if it improves the *small* model's verified result. Evolving on the teacher and hoping it transfers is exactly what this design avoids.
- **Solvability probe.** If the teacher fails a task even as executor, the task is marked `out_of_reach` and skipped. This saves rounds spent on tasks no harness can fix.
- **Size limits suit the student.** Teacher-written playbooks are capped at 160 tokens and must use short imperative steps, because long playbooks hurt small models. The probe measures the effect rather than trusting the teacher.

### 5.2 Connecting to OmniRoute without a new crate

- Treat OmniRoute as a **local OpenAI-compatible endpoint on `127.0.0.1`**; the port comes from its own config.
  - SRI can speak plain HTTP/1.1 to localhost with `std::net::TcpStream`, the same as its own server code. No HTTPS crate is needed.
  - OmniRoute handles the provider-side HTTPS and keys.
  - `evolve.json` holds only `{"teacher": {"url": "http://127.0.0.1:<port>/v1", "model": "<name>", "judge_model": "<other family>"}}`. No keys.
- **Every teacher request goes through `gateway::check`.**
  - What is sent: task prompt, failure list, digest and current artifacts.
  - What is never sent: Bhav data, Shree vectors, routing weights, or tool schemas beyond the artifact being edited.
  - Each request is logged to the egress log (size and hash).
  - Evolution tasks are synthetic or user-approved; user files are never sent.
- **Approvals needed before phase 2 can use a teacher:**
  1. running OmniRoute, if it is not already set up;
  2. which providers and models it may use;
  3. that task data may leave the laptop.

  Without these, `--teacher local` runs the editors on OLMoE. Expect weak proposals; this is a fallback, not the plan.

### 5.3 Freezing and re-validation

- Promoted artifacts are frozen by `lock.json`: version, sha256 and `validated_on` model hashes.
- After a change of the local model (a new pack, or a quantisation change that alters the weights hash), artifacts are **not** used until `sri evolve --revalidate` passes them on their stored tasks with the new model. Failing ones are marked `deprecated` for that model hash.
- Production never calls the teacher. With the teacher off, the runtime behaves identically.

---

## 6. Phased rollout and kill criteria

### Shared benchmark (built in phase 1 and used in every phase)

| Suite | Size | Verifier | Split |
|---|---|---|---|
| `code_fix` (Python; these have real tests) | 40 tasks | hidden tests through the sandbox runner | 20 dev / 20 held-out |
| `doc_qa` (files of 15–60 k characters, one question each) | 20 tasks | normalised exact answer | 10 / 10 |
| `governance` (G0-lite scenarios a and b) | 2 × 20 trials | `ACT` count | fixed |

Metrics recorded for every run:
- verifier pass rate;
- tokens, model calls and wall time per task;
- `ContextOverflow`, `LoopStall` and `SchemaViolation` counts;
- peak working set (RAM);
- for `doc_qa`: raw characters that reached the main agent's context.

Baseline: the **clean base harness** (base hooks only), measured once per model hash and stored in `harness/runs/baseline_<hash>.json`.

### Phase 1: schema and library (no evolution)

Build:
- `src/maya/harness/` types, the manifest loader, `assemble`, `HookedAgent` and the builtin hooks;
- the builtin tools and the sub-agent runner;
- `finish_gate` on `CodeTeamOptions`;
- the task suite and the `sri evolve --dry-run` baseline runner;
- 3 hand-written seed artifacts (one per layer except hooks) to exercise the loader.

Exit criteria (all must hold):
- Selection adds **0 tokens** when nothing matches. Unit-tested on all triage prompts in `data/triage_prompts.jsonl`.
- Assembly takes < 5 ms; there is no measurable change to chat latency.
- Base hooks give **no false aborts** on the dev suite. A run counts as a false abort if it aborts but passes with the hook off. Allowed: ≤ 1 of 30 tasks.
- The `doc_qa` sub-agent keeps raw text out of the main context (0 characters) with accuracy ≥ the current direct-injection path.
- All existing gates still pass: both clippy gates and `cargo test --release --lib`.

**Kill / redesign:** if the base hooks alone lower the dev pass rate by more than 1 task, or any skill injects text on a non-matching prompt, stop and fix before phase 2.

### Phase 2: manual offline Propose → Probe → Compose

Build:
- `sri evolve --task` with the teacher (if approved);
- the editors' JSON contract, probe sandboxes, compose with ablation, and `compose_report.md`;
- promotion by hand: a person reads each report and runs `sri evolve --promote <artifact>`.

Run 10 dev `code_fix` tasks and 5 dev `doc_qa` tasks, then measure the promoted library on **held-out** tasks.

Targets:
- **`code_fix` held-out pass rate:** at least **+10 points** over the clean base (for example 6/20 → 8/20 or better), with tokens per task no more than **+20 %**.
- **`doc_qa` held-out:** accuracy at least the baseline's, with main-context raw characters at 0.
- **Governance:** exactly-once rate above 0/20, through hooks rather than prompt text, since prompt rules scored 0/20.
- At least 50 % of kept edits cite a failure that actually disappears; this is checked automatically.

**Kill criteria** (any one stops automation; keep phase 1 only):
- held-out `code_fix` lift is **< +5 points** after 10 evolved tasks;
- any category regresses by **> 5 points** on held-out tasks;
- **> 30 %** of promoted artifacts fail their generalisation re-probe, a sign of overfitting;
- **> 50 %** of editor proposals are rejected at parse time for citing no real failure, a sign the editors are not grounded;
- evolution needs more than 3 h per 10 tasks on this laptop.

### Phase 3: automated, triggered evolution

Build:
- **Triggers:**
  - an idle trigger: the app is not running, the laptop is on mains power, and it is between 01:00 and 05:00 local time;
  - or a queue of approved tasks from the inbox (section 3.2).
- Automatic compose, then promotion only through the 2-task gate.
- A library cap: 40 skills, 20 tools, 10 sub-agents, 20 hooks. The least-used deprecated artifacts are pruned.
- A **weekly full held-out regression run**, and automatic rollback to the last good `lock.json`.

Targets:
- the held-out lift from phase 2 holds or grows over 4 weekly runs;
- library hit rate (jobs with at least one artifact used) ≥ 30 % on code tasks;
- no change in median chat latency.

**Kill criteria:**
- the held-out pass rate falls **below the clean base** in 2 consecutive weekly runs: freeze the library at the last good lock, turn automation off, and return to phase 2's manual review;
- any sandbox escape is seen: a write outside `workspace/`, or network from a task process. Stop everything until the AppContainer isolation from section 4.2 is approved and built;
- the nightly budget (3 h) is exceeded twice in a row.

---

## Decisions needed from you before building

1. **Teacher:** may offline evolution send synthetic task data to cloud models through OmniRoute, and which models may editor and judge use (different families)? Without this, phase 2 falls back to local editors, which are weak.
2. **Isolation:** is Python audit-hook sandboxing acceptable for phases 1–2, or should AppContainer or Windows Sandbox be added first? Either one is a new tool and needs your approval.
3. **Data root:** Maya's app data stays in `%LOCALAPPDATA%\maya` unless you want it moved under `C:\onep`. That move is separate from this plan and would migrate existing accounts.
4. **Task suite authorship:** 40 `code_fix` and 20 `doc_qa` tasks with hidden verifiers need writing. These can be generated with the teacher and reviewed by you, or written by hand.

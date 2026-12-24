# Agent Space Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Turn Maya's Goals page into a live space where several workers share a job, the user sees and steers every step, and nothing irreversible happens without the user's OK.

**Architecture:** The existing goal engine (`swarm::run` over the append-only board file) stays the one place where work happens. Worker identity and the action log are new board events. Stopping, pausing and human edits go through one shared `Control`, because only the running thread writes a board file. A model may *propose* tool calls and plans; code decides whether they are carried out.

**Tech Stack:** Rust, vanilla JS, no new crates.

**Spec:** the owner's "AI-native multi-agent space" brief, with the five changes they approved on 2026-12-24 (below).

**Executed by:** Claude Code, natively in one session, at the owner's request. Not pushed. Restore point: `refs/restore/before-agent-space`.

## Global Constraints

- Work only inside `C:\onep\new\baseairouting`. Never push. Commit nothing.
- No new crates, models or tools.
- Never weaken: the content security policy, request limits, login limits, account isolation, the sandbox, Drive path checks.
- No `eval` and no `new Function`. Text goes in with `textContent`.
- Internal names (Bhav, Neel, Vak, Neelvak, Shree, Indra, Varuna, Graph1) never appear in the UI.
- Known limits are marked `shortcut: <the limit>, <when to upgrade>`. `unwrap` and `expect` in tests only.
- Old goal files must still load: board events are only ever added.
- The five approved changes: the Goals page *becomes* the Agent Space; no terminal tool; MCP last; plain permission records, not signed tokens; screen, mouse and keyboard still ask every time.

## The weak-planner risk (phase 5)

Small models plan badly: rules in the prompt got 0 of 20 followed on the 1B model where a check in code got 100% (`docs/graph1_bench.md`), and OLMoE approves wrong work. So planning is built to be harmless when it is bad:

1. **It is optional.** The standard plan is the default. The user picks "Let the model plan it".
2. **The model must qualify.** A model on this computer plans only if it passes the checker's exam (`swarm::exam`, 3 known-wrong answers). Otherwise the standard plan is used at once and the page says why.
3. **It proposes only the middle.** It may name 1 to 4 preparation steps (read or research). Code always adds the final "write" and the "check", so no plan can skip the check, pick a tool, or send anything.
4. **Code validates:** known agents, unique plain ids, known dependencies, no cycles (`TaskGraph::validate_and_build`), 300 characters a step.
5. **One try, then the standard plan.** No retry loop.
6. **Phases 1 to 4 don't use it.** If it never works well on this computer, nothing else is lost.

## Review Focus

- A human edit arrives while the step that made that text is running again: the edit survives, and the worker redoes its step from it.
- Maya is closed between "approved" and "sent": the message is not sent twice; the user is asked again.
- The approved text is edited before it is sent: the old OK no longer counts.
- A model names a file outside the list it was given (`../secret`): it is refused and logged, and the best real match is read.
- A paused step is the only one left: the goal ends its run as paused instead of holding a thread.

---

### Task 0: Limit "Run code"
**Files:** `src/maya/app.rs` (`project_run`), `src/maya/graph1/code_team.rs` (`run_program`)
- [x] Test: an ordinary account on a server that isn't on this computer gets 403 from `/api/project/run`; the same account on this computer doesn't.
- [x] Test: a program that allocates 2 GB ends with an error, not a result.
- [x] `project_run(app, ctx, body)`: refused unless `app.local_files || is_admin(app, ctx)`. `run_program` holds its child in a Windows job with a memory limit (`MEMORY_LIMIT` = 768 MB) that also ends its children.

### Task 1: Workers, permissions, file locks, action log
**Files:** create `src/maya/tools.rs`, `src/maya/supervise.rs`; modify `board/mod.rs`, `swarm.rs`, `app/goals.rs`, `app.rs`

**Produces:**
- `board::WorkerNode { agent_id, owner_user_id, workspace_kind, role, task, allow: Vec<Tool>, ask: Vec<Tool>, expires_at: u64 }`, `Event::Worker(WorkerNode)`, `Board::workers`
- `board::Action { worker, task, tool: Tool, target, decision: Decision, key }`, `Event::Action(Action)`, `Board::actions`
- `tools::Tool { FindFiles, ReadFile, RunTests, FindVideos, ChangeFile, PostMessage, SaveFile, Edit }`, `tools::Decision { Allowed, Asked, Approved, Started, Done, Failed, Refused }`
- `tools::decide(&WorkerNode, Tool, now: u64) -> Decision`: expired or unlisted is `Refused`, `ask` is `Asked`
- `supervise::Leases::{take(path, holder, for_ms), free(holder), holder(path)}` over the existing `Claim`
- `Thinker::lease(&mut self, path: &str) -> Result<(), String>`

- [x] Test 1 of the brief: two reading steps overlap in time; two goals that change the same file: the second is refused with the file's name and nothing is written; after the first ends, or its lease runs out, the second gets it.
- [x] Test 3 of the brief: a worker allowed to draft only: `PostMessage` is `Asked`, `SaveFile` it wasn't given is `Refused`, anything after `expires_at` is `Refused`.
- [x] Every started step has a `Worker` record; tests and videos are logged as actions. An old goal file still loads.
- [x] Apply is refused while another goal holds the file.

### Task 2: Stop and supervise
**Files:** `supervise.rs`, `swarm.rs`, `graph1/mod.rs` (`EngineAgent::watch`), `goals.rs`, `app.rs`, `desktop.rs`, `main.rs`

**Produces:** `supervise::Control { stopped, hold, release, cancel, is_held, halted(step), beat(step, text), live(step), edits }`; `swarm::run(store, places, thinker, &Control, limits)`; `AppState::stop_all(user: Option<&str>)`; `POST /api/stop-all`; `Outcome::Paused`

- [x] Test 4 of the brief: a five-step goal fails at step 3; run again, steps 1 and 2 are not asked again.
- [x] Test 5 of the brief: a writer that gives the same refused result twice moves to another model if there is one, and otherwise the goal pauses and says it was repeating itself.
- [x] A held step doesn't start, the others do, and the goal ends as `Paused`. Stopping in the middle of an answer leaves the step waiting, not failed.
- [x] `Ctrl+Alt+Esc` stops goals, jobs, chat answers and computer control of everyone on this computer. The page's Stop all stops only the signed-in person's work.

### Task 3: The Agent Space page
**Files:** `goals.rs` (`live`, `result`, `edit`, `steer`), `swarm.rs` (`edit`), `hud.rs`, `ui/*`, `tests/ui_shell.js`

**Produces:** `GET /api/goals/{id}/live` (event stream of the goal's view), `GET .../steps/{step}/result`, `POST .../steps/{step}/{pause|resume|cancel|edit}`

- [x] Test 6 of the brief: an edit makes a new version; the step that read the old one redoes its work and reads the new one; an edit based on an old version is refused.
- [x] Test 7 of the brief: no internal names, no made-up data, hostile text shown as text, every earlier page test still passes.
- [x] Each step shows its agent, place, file lock, share of the text, time, words so far, and how long it has been quiet. Double-clicking the status pill shrinks it to `∞`; a click brings it back.

### Task 4: Tools and the two new workers
**Files:** `recipes.rs` (`Recipe::Files { then }`), `swarm.rs` (`look`, `act`), `goals.rs`, `ui/*`

**Produces:** `Role::Retriever`, `Role::Action`; steps `look` → `write` → `check` → `send`; `Thinker::find_files`, `read_file`, `carry_out`; `POST .../steps/{step}/decide { key, allow }`

- [x] The retriever's file list comes from code. The model picks from it; a bad pick is logged and not read, and when no pick is usable the best matches are read.
- [x] Test 2 of the brief again, on files: unrelated files stay out, and a confidential one never goes to an unapproved online model.
- [x] Nothing is posted or saved before the user's OK for exactly that text. Started but never finished: asked again, never repeated.

### Task 5: Plans proposed by a model
**Files:** create `src/maya/planner.rs`; modify `goals.rs`, `ui/*`
**Produces:** `planner::{SHAPE, view(text, sections), parse(reply) -> Result<Vec<Part>, String>, steps(parts, text)}`
- [x] Bad plans are refused: unknown agent, cycle, unknown dependency, five steps, no JSON. Each falls back to the standard plan and the goal still runs to a checked answer.
- [x] A model that fails the exam is never asked for a plan.

### Task 6: Learning, with the user's OK
**Files:** create `src/maya/skills.rs`; modify `goals.rs`, `ui/*`
**Produces:** `skills::{load, keep, remove, record}` in `<space>/skills.json`; `POST /api/goals/{id}/keep`, `DELETE /api/plans/{id}`
- [x] Only a model's plan whose result passed its check the first time can be kept, and only by the user. Each later use is counted as passed or not.

### Task 7: Tools for other apps on this computer (MCP)
**Files:** create `src/maya/app/connect.rs`; modify `app.rs`, `server.rs`, `ui/*`
**Produces:** `POST /mcp` (JSON-RPC, version 2026-07-28: `server/discover`, `tools/list`, `tools/call`; `initialize` and `ping` for apps of 2025-06-18 and 2025-11-25), `POST /api/connect { on }`
- [x] Off until the user turns it on in Settings, which shows a key once. Only on this computer. Read-only: `find_files`, `read_file` in the user's own Drive. Every call is logged.

### Gates after each task
`cargo test --release --offline --lib`, both clippy gates, `node --check ui/app.js`, `node tests/ui_shell.js`; the integration tests at the end.

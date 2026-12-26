# Antigravity prompt: the rest of Maya v2

Paste the whole block under "PROMPT" into Antigravity. It is written to stand alone.
The plan it follows is `docs/superpowers/plans/2026-12-25-maya-v2-execution.md`; what is already done is in
`docs/superpowers/plans/2026-12-25-maya-v2-progress.md`.

## PROMPT

You are continuing work on Maya (Rust crate `sri`, branch `maya/v0.1-demo`) in `C:\onep\new\baseairouting`. Work only in that folder.

### Read first, in this order
1. `docs/superpowers/plans/2026-12-25-maya-v2-execution.md`: sections 1 (Decisions), 2 (Rules), 3 (Checks), then the tasks named below.
2. `docs/superpowers/plans/2026-12-25-maya-v2-progress.md`: one line per finished task, including what was skipped.
3. The code you are about to change, and every caller of it, before you edit.

### What is already finished (do not redo)
- Milestone 1 (Tasks 1 to 5): `app.rs` split into `src/maya/app/*.rs`; typed `Refusal`/`Status`; `ui/app.js` split into `ui/parts/*.part` (served joined by `APP_JS` in `app.rs`); `services.rs`.
- Pictures and video (Tasks 19, 20): the plus button, previews, refusal notices, borrowing a picture model, Whisper fallback for sound, `/v1` media (25 MiB for signed-in callers only, 2 at once, `src/maya/media.rs`, 40-megapixel limit).
- Task 14 (gateway): `Caller`, `authorize`, `Cleared`, `SECRET_n` redaction, **Send Redacted** card, `EgressEntry` extra fields, `test_only_the_gateway_reaches_the_internet`.
- Task 15 (Offline Lock): `OfflineLock`, `may_unlock`, `switch_lock`, `offline_lock.jsonl`, `POST /api/offline`, `sri offline`, header switch in both windows, `online::Stoppable`.
- Restore points exist: `refs/restore/v2-task-15-done`, `v2-pictures-done`, `v2-milestone-1-done`.

### What is left, in this order
**Step 3 (Milestone 3), rest:**
- **Task 13, one spine.** First only move code, no behaviour change, QUICK. Then recipes `agents`, `code_fix`, `doc`; keep office approvals and old `pending_approvals.json`; `dispatch.rs` for `classify`, `time_budget`, `parse_playlist`; computer control writes a worker record and holds one `desk` lease; `harness/evolve.rs` stays a hand-run command. Port each test of removed files whose promise still holds; list the others in PROGRESS with the reason.
- **Task 16, abilities and what to do without a model.** `ModelCapability` from the model's files (not its name), `OfflinePolicy` on `TaskNode` (`#[serde(default)]` = `RunLocal`), `Places::choose` takes what is needed. The two buttons **Send this media online once** and **Retry online once**: the server decides (`media_online: { to, key }`), personal accounts only, lock off, run mode allows it, no model here can take it (or it is busy), the user has a key for a model ticked as able; one press, one message, never remembered. Goals, agents, `/v1`, connected apps and Maya's own screen pictures never get them. Rules for the key, sizes (2 pictures or 8 frames plus one clip, 4 MiB), EXIF refusal and the log line are in the plan. Cheapest quick place for quick steps, change place only on timeout/429/5xx, 400/401 stop with their reason.
- **Task 17, carry on after the connection returns.** `Wait::At`/`Wait::Online`, `Decision::NeedsReview`, `key_of(...)`; `Started` is written before the action; after a crash look first (post by key, file by hash); buttons "It happened" / "Do it again"; retry only while something waits (lock goes off, then 1, 5, 15 min, then every 15); capability passes through `WorkerNode` (random id, end time).
- **Task 18, see and steer.** Side panel groups: On this computer, Online, Waiting for the internet, Needs review; Pause, Cancel, Approve; both windows; Approve sends the key the user saw. Then FULL, restore point `refs/restore/v2-milestone-3-done`, **stop and report**.

**Left over from Tasks 14 and 15 (finish these inside the Task 13/17 work, they touch the same code):**
- A goal step that finds a secret is refused ("Not sent: it held a password or key."), not held for the person. Make it wait with the same Send Redacted card; steps that do not depend on it go on; Cancel ends it with that text.
- A second different find stops the goal; add the page for it: "Paused: this goal tried to send a password or key twice" with **Continue** (count starts at 0 again; only the user can continue, never `later.rs` or a restart) and **Stop**. Move the count from `secret_finds.jsonl` to a board event (old boards must still load).
- Add a test for a passkey sign-in with the lock on, then unlock on the page.

**Step 4 (Milestone 4):**
- **Task 21, desktop control on real apps.** Only with the owner watching. Never press Send in a real app and never send a real message in a test. Approval card with Approve / Edit / Cancel; an edited text needs a new Approve; the approval expires. Microphone-off test.
- **Task 22, code page.** Per-hunk Apply/Reject, `RustChecks`, panels (read the task text).

**Step 5 (Milestone 5):** Task 23 (look and layout; colors `#000000`, `#0D1117`, `#E6EDF3`, `#58A6FF`), Task 24 (office file permission table), Task 25 (proof and `docs/MAYA_V2_REPORT.md`, README/STATUS update, list leftovers, never delete them).

**Step 6 (Milestone 2, speed, last):** save `target/speed/before-milestone-2.exe` first, then Tasks 6 to 12 with the keep rule (at least 10% and above the noise on "tokens/s, all questions", same text, OLMoE no more than 3% slower, memory up by at most 200 MB) and `docs/PARETO.md`. Use `docs/superpowers/plans/2026-12-25-maya-v2-speed.py`. Never compare single runs.

### Rules that always hold
- Never run `git checkout`, `restore`, `reset`, `stash` or `clean`. The tree holds the owner's uncommitted work. Do not commit and do not push unless the owner says so in chat.
- Before each task: make its restore point (temporary index, `git write-tree`, `commit-tree`, `update-ref refs/restore/v2-task-N`). The recipe is in section 3 of the plan.
- No new crates, npm packages, models, tools or downloads. No `cargo clean`. Do not stop programs you did not start.
- Do not weaken the CSP, request limits, login limits, account separation, the sandbox, or Drive path checks. No `eval` or `new Function` in `ui`. Show text with `textContent`.
- Internal names (Bhav, Neel, Vak, Neelvak, Shree, Indra, Varuna, Graph1) never appear in the UI or in server replies (`test_no_codename_reaches_the_user` checks this).
- Old files must still load: `#[serde(default)]`, board events are only added.
- `unwrap`/`expect` only in tests. A shortcut is written `shortcut: <the limit>, <when to upgrade>`.
- Tests first for each bullet, and each test must fail before the code and pass after. Never delete, skip or loosen a test to get past it.
- Test data goes in temp folders and test accounts, never in the owner's `%LOCALAPPDATA%\Maya`.
- From the `oil-ui` skill read only `SKILL.md`; run none of its scripts.

### Checks (from the plan, section 3)
- After every task, QUICK: `cargo test --offline --workspace`, `cargo clippy --offline --workspace --all-targets -- -D warnings`, `cargo clippy --offline --workspace --lib --bin sri -- -D clippy::unwrap_used -D clippy::expect_used`, `node tests/ui_shell.js`.
- At the end of each milestone, FULL: the same in `--release` with `SRI_REQUIRE_GPU=1 SRI_REQUIRE_MODELS=1 SRI_REQUIRE_PYTHON=1` and `SRI_PYTHON` set to the Python path. One timing test (`test_a_dead_program_is_started_again`) can fail once when the machine is busy; run it alone before calling it broken.
- After every task add one line to the progress file: task, what changed, test counts, numbers measured, decisions and what they cost if wrong, what was not checked.
- Stop and report when a check still fails after two different fixes, when the code does not match the plan, or when a step needs something the rules forbid. At each milestone end, stop and report and wait for the owner.

### How to report
End each report with what you skipped or did not check, and any risk the owner must know. Say "not checked" for anything you could not run (a real browser, a live model, a real app).

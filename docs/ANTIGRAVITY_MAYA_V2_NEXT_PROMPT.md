# Antigravity prompt: fix the gaps from the Task 13 / 16 audit, then carry on

Paste the block under "PROMPT". It follows `docs/ANTIGRAVITY_MAYA_V2_REMAINING_PROMPT.md`; all rules and checks there still hold.

## What the audit found (Claude, 25 Dec, on the tree as you left it)

Checked and true: workspace tests 453 passed, 0 failed, 4 ignored; both Clippy commands clean; `node tests/ui_shell.js` 77 ok; `dispatch.rs`, `board/graph.rs`, `board/run.rs` exist; restore points `v2-task-13` and `v2-task-16` exist; the named tests exist and pass.

Not true yet, although the report says done:
1. **Task 13 is a move, not a spine.** `recipes::agents`, `code_fix` and `doc` are called only from their own tests. Real jobs still run through `jobs.rs`, `app/job_routes.rs` and `graph1/run.rs`; 11 places outside `jobs.rs` still use `jobs::`. Nothing was retired. The plan wants those four old files gone (`jobs.rs`, `job_routes.rs`, `graph1/run.rs`, `graph1/bench.rs`) once their promises are ported.
2. **Task 16 is not wired.** `models::capability` and `Places::choose_for` are used only in tests, so no goal ever asks what a model can do, and `OfflinePolicy` is never read by the loop.
3. **`DeskLease` guards one route only** (`/api/control`). The plan also wants each computer task to write a worker record and its actions to a board.
4. Missing tests from Task 13: a code fix survives closing Maya and goes on where it was; each of the three kinds gives the page what it needs; Stop ends each within 1 s.
5. No FULL release run, and no restore point for the end of the work, so none of this is proven under the real models.

## PROMPT

Continue in `C:\onep\new\baseairouting` on branch `maya/v0.1-demo`. Read `docs/superpowers/plans/2026-12-25-maya-v2-execution.md` (sections 1 to 3 and Tasks 13, 16, 17, 18) and `docs/superpowers/plans/2026-12-25-maya-v2-progress.md` first. Make a restore point `refs/restore/v2-task-13b` before you start. Work in this order, tests first, QUICK after each item, one progress line per item.

### A. Finish Task 13 for real
1. Route the three job kinds through the spine. `app/job_routes.rs` handlers for agents, code fix and doc must create their board with `recipes::agents`, `recipes::code_fix(plan_only)` and `recipes::doc` and run them with `board::run`. The page gets the same JSON fields as before (`ui/parts/agents.part` and `code.part` must not change behaviour).
2. Write the missing tests first: (a) a code fix survives closing Maya and goes on at the same step; (b) each kind returns what the page needs; (c) Stop ends each kind within 1 s.
3. Keep office approvals: same pages, same limits (5 per person, 50 in all); an old `pending_approvals.json` must still load (add a test with an old-format file).
4. Then retire `jobs.rs`, `app/job_routes.rs`, `graph1/run.rs` and `graph1/bench.rs`. First list every test in them. Port each test whose promise still holds. List the others in PROGRESS with the reason. Update `main.rs` (`graph1::bench` and `graph1::run` are used there at about lines 878 to 970): keep any command a person can still run, or remove it and say so in PROGRESS and the README. Move `url_encode`, `classify`, `time_budget`, `parse_playlist` users to `dispatch` directly and delete the re-exports.
5. Computer control: each task also writes a worker record and its actions to a board and holds the one `desk` lease. Test: a second computer task is refused while one runs, and the lease ends with the task, also after Stop, also if the task panics.
6. `harness/evolve.rs` stays a hand-run command. Keep the test that nothing in the running app can start it or change a model file.

### B. Wire Task 16 (it is only a library today)
1. Call `models::capability` where the goal loop picks a place, so `Places::choose_for` is used in production. Cover every place that chooses a model: goals, agents, code fix, doc.
2. Read `OfflinePolicy` in the loop. Tests first, one per policy, with the online place unreachable: `RunLocal` runs here and the step shows "Done on this computer"; `QueueUntilOnline` waits and the rest of the goal goes on; `DegradeWithNotice` gives a smaller result that starts by saying what is missing.
3. A missing ability is named for the person ("No model here can see pictures. Add UI-TARS on the Models page."). Search the code for "I cannot open" and "cannot see your screen" and make sure no such answer covers offline mode or a missing ability.
4. Give `ThinkError` a case for 400 and 401 from a provider: stop with its reason, do not change place. Change place only after a timeout, 429 or 5xx.
5. Cheapest quick place for quick steps (find, sort, short check), strongest for hard ones. Office: independent steps alternate between the providers the administrator allowed. Test with 2 providers and 4 separate steps: 2 each; the final step gets only the outputs it needs.

### C. Leftovers from Tasks 14 and 15
1. A goal step that finds a secret waits for the person with the same **Send Redacted** / **Cancel** card as chat; steps that do not depend on it go on. Cancel ends that step with "Not sent: it held a password or key." Nothing sends by itself.
2. Move the count of finds from `secret_finds.jsonl` to a board event (old boards must load). The same step with the same text counts once. The second different find pauses the whole goal: no new step starts, online steps under way are dropped. The page shows "Paused: this goal tried to send a password or key twice" with **Continue** (count starts at 0; only the user can continue, never `later.rs` or a restart) and **Stop**. An unclosed key counts too.
3. Test: a passkey sign-in with Offline Lock on, then unlock on the page.

### D. Task 16, the two media buttons
Do these after A to C, as written in the plan: the server answers `/api/chat` with `media_online: { to, key }` only for a personal account, lock off, run mode allowing online, no model here able (or free), and a key for a model ticked as able. One press sends this message only. `key` stands for the exact text, media, person and place, for 10 minutes and one use, kept in memory. Limits: 2 pictures or 8 frames plus one clip, 4 MiB; the page redraws pictures; the server refuses media with an EXIF block. Log line has size and hash only. "Retry online once" stands under an answer a model here gave about media. Write all the tests the plan lists for both buttons (office 403, lock 403, second use asks again, goals/agents/`/v1`/connected apps/screen pictures never get one, confidential gets none).

### E. Tasks 17 and 18
As in the plan: `Wait::At`/`Wait::Online`, `Decision::NeedsReview`, `key_of`, `Started` before the action, look first after a crash, retry backoff, capability pass in `WorkerNode`; then the grouped side panel (On this computer, Online, Waiting for the internet, Needs review) with Pause, Cancel, Approve in both windows.

### F. Close Milestone 3
Run FULL (release, `SRI_REQUIRE_GPU=1 SRI_REQUIRE_MODELS=1 SRI_REQUIRE_PYTHON=1`, `SRI_PYTHON` set). Make `refs/restore/v2-milestone-3-done`. Then stop and report.

### How to report
Say for each item: done and tested, done but not tested, or not done. List anything a real browser, a live model or a real app would still have to confirm. Do not call a library function "wired" unless production code calls it.

# Blueprint Progress

- Task 1 (`29b9133`): Baseline GATES passed (504 tests passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 37 `ui_shell.js` checks ok); created `.graphifyignore` and ran `graphify update .` (143 files, `three.module.min.js` removed). Ruling: accepted Version 2 plan (`2026-12-24 05:15`) as active spec — low cost if wrong since `18eac5a` preserves Version 1.
- Task 2 (`2ba1ccb`): Added `join_steps`, `"open microsoft edge and "` in `VIA_BROWSER`, `app_then_task`, and `desktop_offer` fallback for `app_then_task` + `find_app`; 4 new tests pass; GATES passed (508 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 37 `ui_shell.js` ok).
- Task 3 (`e573f74`): Added `src/maya/grants.rs`, `remembers`/`auto` proposal flags, `/api/grants` & `/api/grants/forget`, `Allow` card hint + auto-decide, and Settings "Opens without asking" list; updated `computer.rs` & `README.md`; GATES passed (511 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 38 `ui_shell.js` ok). Ruling: added `desktop_run` test hook on `AppState` (default `computer::run`) so `app.rs` tests exercise full `desktop_decide` grant persistence without spawning Explorer — reversible 2-line struct field, zero production behavior change.
- Task 4 (`33af33a`): Extracted `decode_audio` in `app.rs`, added `AUDIO_NOTE`, `last_message_audio`, audio forwarding to `app.look`, and 400 `"This model can't hear sound clips"` when model lacks ears; GATES passed (512 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 38 `ui_shell.js` ok).
- Task 5 (`090ae39`): Added `Gguf: Clone`, `LlamaServer.source`, `revive` in `local_model.rs`, live-verified revive on `ui-tars-1.5-7b-gguf` (PID 25992 -> 41592), measured `--ctx-checkpoints` default vs `0` (`4883.2` vs `4977.8` MiB working set, identical `391 | 782 | 772`, kept default) in `docs/STATUS.md`; GATES passed (513 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 38 `ui_shell.js` ok).
- Task 6 (`9a9c2dd`): Switched GPU KV cache to F16 (`kv_append_f16`, `attn_decode_gqa_f16`, `GpuKvCache` `CudaSlice<u16>`, `MAX_CONTEXT=32_768`, deleted `_f32` KV pair); `kernels_ptx_parity` (11/11) and `tefq_engine_parity` (OLMoE + Qwen3 token-exact) pass; measured speeds in `docs/PARETO.md` (OLMoE writes 105.86/111.32 vs 110.72/113.31; Qwen3 writes 17.22/22.42 vs 13.08/19.11); GATES passed (513 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 38 `ui_shell.js` ok).
- Task 7 (`c002723`): Removed Learn view (`view-learn`, `VIEWS.learn`, `learn-form`, personal `"learn"` feature), pointed chat "Open the plan" button to Goals, set Ask Maya greeting to `"Ask me anything."`, and added persistent `#mic-switch` (`maya_mic` in `localStorage`); GATES passed (513 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 40 `ui_shell.js` ok).
- Task 8 (`Phase 1 accepted`): Owner accepted Phase 1. Full GATES passed with `SRI_REQUIRE_GPU=1`, `SRI_REQUIRE_MODELS=1`, `SRI_REQUIRE_PYTHON=1` (`SRI_PYTHON=C:\Users\Parth\AppData\Local\Python\bin\python.exe`) — 513 passed, 4 ignored, 0 failed; clippy clean; `ui/app.js` and 40 `ui_shell.js` ok; rebuilt release `sri.exe`; updated `README.md`, `docs/STATUS.md`, and code graph.

## Phase 2 (written by Claude Code at the owner's request)

- Task 9: `GET /v1/models` lists every installed model with `loaded`; `/v1/chat/completions` answers with the model it names (`maya` = whichever is in use), an unknown name gets 404, and each answer says which model gave it. `POST /api/models/unload`, "Free its memory after this many minutes" and loading again at the next question. Live: OLMoE to Qwen3-30B in 15 s; the card went from 6492 MiB to 92 MiB after unloading; loaded again in 9 s; `gpt-9` gave 404.
  - Ruling: the plan's `Current/Other/Unknown` became `Any/Model/Unknown`, because "whichever is in use" may be none. Cost if wrong: names only.
  - Ruling: a switch made by another app does not change the model for the next start. Cost if wrong: the owner chooses again after a restart.
  - Ruling: plain `serve` without the app lists only its own model and answers 404 for others. Cost if wrong: such a server can't switch.
  - Ruling: another app can't switch the model while a goal is working (409), as the goal would stop. Cost if wrong: that app has to try again later.
- Task 10: download by repository, then variant, with every part checked, room checked first, stopping and going on, and deleting only what Maya downloaded. A dropped connection is tried again as long as data still arrives (added after the live check stalled). Live with a 0.2 GB model: stopped at 60 MB, went on asking only for the rest, checked, used, deleted.
  - Ruling: `check_room` has no `copies` parameter; converting checks its own room. Cost if wrong: none seen, both are tested.
  - Ruling: downloads of single files of other types are gone, and `Fetch::head` with them. Cost if wrong: such a file has to be fetched by hand.
- Task 11 (**not finished**): `launch_args` has today's arguments, with a test. A: 0.84 tokens a second (kept). B `--cpu-moe --moe-cache-mib 4096`: 0.40, rejected. C `-t 8` was stopped after its warm-up because the computer ran low on memory; D and E were not run. UI-TARS is unchanged (23.4).
  - Ruling: keep today's settings until C, D and E are measured. Cost if wrong: DeepSeek may be slower than it could be.
- Task 12: "Runs on the graphics card / Uses the card and memory / Reads from the disk", and the speed of the last answer of 16 tokens or more in `speeds.json` (no text). Live: OLMoE 112.4, Qwen3-30B 22.3, DeepSeek 0.91 tokens a second.
  - Ruling: speeds are noted in one wrapper around both engines (`Timed`) instead of after each kind of answer. Cost if wrong: one small struct.
- Task 13: a Models page (In use, Installed, Download, Use Maya from other apps), and `model = "maya"` in `deskdive.example.toml`. Opened in a real browser, also at 420 pixels: no sideways scrolling, no script errors.
- Task 14: a goal can be left with a bigger model, now or at a time, for at most 8 hours and 30 calls, on this computer only. Live with DeepSeek: 12 minutes from its loading to the result, the answer was right, and OLMoE was in use again 11 s later.
  - Ruling: no `later_back.json`; `setup.json` keeps the owner's model all the time, so a restart brings it back. Cost if wrong: none seen.
  - Ruling (replaced on the same day, see below): if no model was in use before, the big one stays in use. Cost if wrong: it holds memory until the owner changes it.
  - Ruling: any unfinished goal of one's own can be left, in an office only by an administrator. Pause ends a step in the middle. The result is never applied by itself. Cost if wrong: one more press.
  - Ruling: while a big model works, nobody can delete a model, so the earlier one is there afterwards. Cost if wrong: deleting waits.
- Task 15: `sri list` and `sri pull <owner/name> [variant]`, README, STATUS, gates (`docs/audits/gates-2026-12-24/`). Step 5 (the owner watching) is open.
  - Ruling: `sri pull` is refused if any account has "No internet at all". Cost if wrong: that setting has to be changed first.
- Final review: self-review (the harness starts other agents only when the owner asks). Findings: `docs/audits/AUDIT_2026-12-24_BLUEPRINT.md`.
- Gates on the final code: 525 passed, 0 failed, 4 ignored, with the three `SRI_REQUIRE_*` settings; both clippy runs clean; `ui/app.js` and 41 `ui_shell.js` checks ok.

## Fixes after the audit (Claude Code, at the owner's request)

- Every open bug of the audit and 12 new ones: section 9 of `docs/audits/AUDIT_2026-12-24_BLUEPRINT.md`, each with its test.
- Ruling: after a big model's goal its memory is freed when no model was in use before. The model stays chosen and loads again at the next question. Cost if wrong: that question waits for the loading.
- Ruling: Delete waits for a running answer to end before it removes a model. Cost if wrong: deleting takes longer.
- Ruling: Maya deletes its own llama.cpp logs from the temporary folder after a day. Cost if wrong: an old log is gone.
- `sri pull` ends quietly when its output is closed, long scrolling goes on, and the old research code is gone (the owner asked for all three).
- Ruling: scrolling counts as a loop only when the screen stays the same. Cost if wrong: on a page with a moving picture Maya scrolls on, up to the 15 steps of a task.
- Ruling: the Ollama router commands (`sri route`, `solve`, `remember`, `teach` ...) stay. They work and save the user's own notes, so they are no research code. Cost if wrong: about 1,500 lines and two packages more than needed.
- Ruling: `results.csv`, `docs/PARETO_SIMULATED.md`, `demo-moe-schur/`, `sri-prefix-storage/` and `data/` stay: they are results and data, not code. Cost if wrong: a few old files.
- Ruling: Task 11 C to E not run with 4.6 GB of memory free and the owner's programs open. Cost if wrong: DeepSeek may be slower than it could be.
- Final review: self-review.
- Gates: 428 passed (535 before the research code and its 108 tests went), 0 failed, 4 ignored, with the three `SRI_REQUIRE_*` settings; both clippy runs clean; `ui/app.js` and 50 `ui_shell.js` checks ok.

## Agent space (Claude Code, at the owner's request)

- Phases 0 to 7 of `2026-12-24-agent-space-plan.md` are built, each with its tests. Restore point from before: `refs/restore/before-agent-space`.
- Ruling: MCP follows its current version (2026-07-28, no handshake) and also serves apps of the two versions before. Cost if wrong: about 20 lines.
- Ruling: a request given up by Stop is charged at its maximum. Cost if wrong: the spending record is a little too high.
- Fixed: page tests failed now and then on a busy computer, because they waited a fixed time. Under the same load 4 of 12 runs failed before and none after.
- Open: `test_stopping_refusals_and_broken_answers` failed twice in full runs and never in 50 tries to repeat it. A crash of llama.cpp in the middle of an answer now gives the plain message, which may or may not have been the cause; the test prints the error if it comes back.
- Gates: 445 passed, 0 failed, 4 ignored (`tefq_engine_parity` with the real models, run before the last change to the planning prompt); both clippy runs clean; `ui/app.js` and 55 `ui_shell.js` checks ok.

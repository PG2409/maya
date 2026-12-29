# Two-Model Architecture RFC

Status: Mode A approved by the owner on 2026-12-27. Phase 2a built on 2026-12-27 (section 8), not committed. No call to a real Ling API has been made yet.
Labels: **measured** = run on this machine; **read** = from the code or a web page; **estimate** = arithmetic only.

## 1. Decisions

| Item | Decision |
|---|---|
| Disk mode | **A**: Qwen3.5-9B local (System 1) + Ling-3.3-flash over an API (System 2) |
| Local Ling | Deferred to Phase 2c |
| `olmoe_tefq` (4.2 GB) | Kept as the TEFQ test fixture |
| `ui-tars-1.5-7b-gguf` (6.04 GB) | Kept until the owner's live check on real apps passes |
| Deleting models | Nothing yet |
| Idea 1, verifier first | **Included.** System 1 tries first; `RustChecks` decides |
| Idea 2, hedged call | **Rejected.** Code never goes online before System 1 has failed |
| Idea 3, plan only | **Changed.** System 2 returns compact, line-anchored unified diffs, not prose plans |
| Idea 4, stable prefix | **Included.** Project prefix first, delta last |
| Idea 5, night shift | Deferred to Phase 2c |
| Idea 6, answer cache | **Included.** Key: scrubbed packet + exact file hashes + error trace + model ID |

## 2. Models

**System 1, Qwen3.5-9B** (read): `Qwen3.5-9B-Q4_K_M.gguf` 5,680,522,464 bytes, `mmproj-F16.gguf` 918,166,080 bytes.
The card has 8,151 MiB; 1.5 GB stays free. Weights and picture reader together push 9 of 33 layers off the card at 16K (measured, section 7), so the reader should stay off the card.

**System 2, Ling-3.3-flash** (read, web): 560B parameters, 25B active, 512 routed experts with 8 active.
- API (DeepInfra page): model `inclusionAI/Ling-3.3-flash`, OpenAI-compatible, $0.30 in / $0.90 out / $0.06 cached in per 1M tokens, 262,144 tokens of context, `reasoning_effort="none"` turns thinking off. The page shows a "Zero retention" badge; its policy was not read.
- Local files need the `ling-3.3` branch of `XylolabsInc/llama.cpp`: IQ2_S 171.0 GB, IQ3_M 255.2 GB.

## 3. Escalation flow (Phase 2a)

1. System 1 makes the fix locally.
2. `RustChecks` runs `cargo test --offline` on a copy of the project.
3. Passed: done, nothing leaves the computer.
4. Failed once: `System2::route` (`board/system2.rs`) decides.
   - A second local try only if the first test run took under 30 s and gave a new error, not one the unchanged file already had.
   - Lock OFF and no confidential node: API, through `gateway` (scrubbed, `Send Redacted`, egress log).
   - Lock ON, any confidential node or no provider: stays local, with a notice. It never falls back to the API.
   - `cargo test` ran out of time: the goal stops. That is not a failed test, so nothing is sent.
5. Packet, in this order so the provider can cache the front: rules and reply shape, stable project context, file regions, then the failing trace.
6. System 2 replies with one unified diff (Rust files). A diff that doesn't match the file exactly, at its line or in exactly one other place, is refused.
7. System 1's side applies it and `RustChecks` judges it. At most two answers per task. The API keeps no memory between calls, so the second sends the same front again with the new failure added at the end.

**Answer cache:** a hit needs the same scrubbed packet, file hash, trace, model ID and source (`Api` or `Quant`). A cached diff is judged by `RustChecks` like a new one, and dropped if it is refused.

## 4. Keep-rules (`docs/PARETO.md`)

- Verifier first: share of tasks System 1 solves alone, and System 2 calls per solved task. If System 1 solves under 30%, review the design.
- Diff replies: output tokens per solved task, and the share of diffs that apply cleanly.
- Stable prefix: cached input tokens the provider reports on the second call.
- Answer cache: a hit makes no network call.

## 5. Phase 2c, deferred (all estimates)

- Up to about 7 GB of experts per token from NVMe: roughly 0.5-1 token/s. Reading a prompt touches nearly every expert, so long packets cost minutes.
- Idea: keep System 1 on the card, run Ling on processor and disk, and suspend its process when the user returns.
- The drafter needs 4 GB of card memory and makes each pass read more experts, so it is expected to lose here. Test: 20 prompts, 256 tokens, temperature 0, cold and warm, median of 5; keep at 10% or more gain with 4.5 GB RAM free.

## 6. Disk (measured sizes; nothing deleted)

All model folders: about 402.9 GB. Free on C: 118.8 GB on 2026-12-26.

| Mode | Keeps | About |
|---|---|---|
| A | Qwen3.5-9B, Whisper, Kokoro | 8.6 GB (12.8 GB with `olmoe_tefq`) |
| B | A + Ling IQ2_S | 180 GB |
| C | A + Ling IQ3_M | 264 GB |

Tests that need old packs: `src/server.rs:1285` and `tests/tefq_engine_parity.rs:43` (`olmoe_tefq`), `tests/tefq_engine_parity.rs:161` and `tests/prompt_memory_live.rs:31` (`qwen3_30b_tefq`). A GGUF is not a TEFQ pack, so they can't be pointed at Qwen3.5.

## 7. Pre-check results (2026-12-27)

**1. Failing `control.rs` tests: fixed 2026-12-27.** Both came from uncommitted edits made after `116f344` (library then: 480 passed, 2 failed). Library now: 486 passed, 0 failed, 5 ignored; no existing test was changed.
- `test_task_loop_ends_right` (`control.rs:2557`): the new "no progress on the last 3 steps" rule counts any three steps without progress, so scrolling down and up on a still page ends in a question, not at the step limit.
- `test_final_clicks_stop_at_the_gate_and_typed_words_can_be_sent_later` (`control.rs:2198`): the new "no editable field" rule refuses typing when the list holds only words read off the picture. Some chat apps look like that, so this is a real loss for users too.
- Typing: the rule now applies only when the app names its controls.
- Stalls: three steps in a row that change nothing still pause the task. Turning the scroll direction starts that count again.
- Loops: a task that goes back and forth between the same two *different* screens pauses after 3 rounds (6 steps), whatever the steps are. The picture is left out of the comparison, because a blinking cursor would make every screen new.
- **Limit:** scrolling down and up on a page that never moves still runs to the 15-step limit. `test_task_loop_ends_right` asks for exactly that (15 steps, `OutOfSteps`), so no loop limit under 15 steps can cover this case without changing the test.

**2. Routing rule** (as found before Phase 2a; section 8 has what was built). Lines 54-59 of `provider_router.rs` stay as they are: the first try is always local, and `test_only_chat_goes_online_and_only_when_asked` keeps saying so. Goals don't use that table. They choose in `Places::choose_for` (`board/run.rs:53`), which already goes online in Hybrid after two refusals. For a project code fix it needs a stricter rule. A step may leave only when all of these hold:
- `RustChecks` itself failed the local change (not a model's opinion) `LOCAL_TRIES` times;
- Offline Lock is off;
- no context node the step needs is confidential;
- a provider is set up.

Otherwise it stays here with a notice. Gaps this closes:
- `RunMode::Hybrid => here.or(away)` (`run.rs:90`) sends the first try online when no local model is loaded or it can't be reached.
- Refusals by a model count the same as test failures.
- A needed confidential file blocks the online try and ends the goal; it should stay local.
- The file-picking step can send file names online first.

`gateway::authorize_scrubbed` is not changed. It still checks the lock and confidential nodes on every send.

**3. Local model** (measured, `C:\onep\tools\llama\llama-server.exe`, build 12806, `--fit-target 1536`, one run each):

| Setup | KV | Layers on card | Card in use | Tokens/s |
|---|---|---|---|---|
| Text 8K | 256 MiB | 33/33 | 5,394 MiB | 44.8 |
| Text 16K | 512 MiB | 32/33 | 5,534 MiB | 39.4 |
| Text 32K | 1,024 MiB | 29/33 | 5,606 MiB | 26.1 |
| Reader on card, 16K (Maya today) | 512 MiB | 24/33 | 5,512 MiB | 16.0 |
| Reader on processor, 16K | 512 MiB | 32/33 | 5,534 MiB | 40.4 |
| Reader on processor, 32K | 1,024 MiB | 29/33 | 5,606 MiB | 26.0 |

Each setup also has 50 MiB of recurrent state. `--no-mmproj-offload` makes text 2.5 times as fast at 16K, but a click from a picture takes about 12 s (4 tries) instead of about 4 s.

Click test, 20 made-up windows rendered in Edge, with known targets:

| | UI-TARS-1.5-7B | Qwen3.5-9B |
|---|---|---|
| Pixel click from the picture | 35/40, 3.3 s | 37/40, 4.0 s |
| Maya's own way: item number from the list, unnamed icons | 0/20, 6.3 s | 18/20, 5.5 s |

UI-TARS mostly answers with pixel positions where Maya asks for a number, and Maya refuses those. Counting positions that land on the right item gives it 2/20. The pixel scores are too close to call. Limit: these are not real desktop apps.

**Also found:** with `CARGO_TARGET_DIR` set, `RustChecks` runs at the same time share one build folder and can pass broken code (4 of 4 runs of the project tests failed; 3 of 3 passed without it). It decides escalation, so Phase 2a must give each check its own build folder first. **Fixed 2026-12-27:** each run sets `CARGO_TARGET_DIR` and `CARGO_BUILD_BUILD_DIR` to a folder inside its own copy.

## 8. Phase 2a as built (2026-12-27)

| Part | Where |
|---|---|
| Routing: `Local`, `Online`, `LocalQueue`, `Unavailable` | `board/system2.rs`, used by `board/run.rs` |
| Hybrid no longer sends a code step online by itself, nor the file picking or the check | `Places::for_goal`, `Places::choose_for` |
| A step the person placed online is honoured only with the lock off and nothing confidential | the existing checks in `gateway`, kept |
| Stable front of the packet, new failures last | `board/extract.rs` |
| Diffs, matched exactly | `project::diff_in`, `project::apply_diff` |
| Answer cache, 200 answers per space, removed with the goal | `board/store.rs` |
| Pictures stay here: goals carry text only | no picture type exists in the packet |
| Picture reader on the processor for Qwen3.5-9B | `local_model.rs`, `own_args` |
| No picture sent when every control on the screen is named | `control.rs`, `list_says_all` |

Limits:
- **Online mode still runs code goals online.** It is the person's own setting that nothing runs on this computer, and two existing tests require it. The local-first rule covers Hybrid mode.
- Diffs are asked for only on Rust files, because `cargo test` is the only judge here. Other files get the full-code shape.
- Counts of tries are lost with a restart. Code then stays on this computer longer, never shorter.
- Not measured: the keep-rules in section 4 (share solved locally, clean diffs, cached input tokens). They need real goals and a provider key.
- Phase 2c: only the `Quant` mark in the cache key exists. No fork was built and nothing was downloaded. Since 2026-12-29 the local System 2 is Inkling 2 Mini, not Ling: `System2::place` takes it first, `borrow_model` loads it for one answer.

Measurements for System 1 are in [PARETO.md](PARETO.md#two-model-engine-system-1-2026-12-27).

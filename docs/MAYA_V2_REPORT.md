# Maya v2: report (26 December 2026, overnight run)

Written by Claude from this tree. Everything below was run unless it says "not checked" or `PENDING OWNER LIVE CHECK`. Final restore point: `refs/restore/v2-overnight-done`. Nothing was committed or pushed.

## Before and after

| | Start of v2 (25 Dec) | Before Milestone 2 | Final |
|---|---|---|---|
| Tests (release FULL, GPU + models + python required) | 476 passed (reported) | 459 lib + all suites | **530 passed, 0 failed, 6 ignored** (live measurement tests) |
| Page checks (`tests/ui_shell.js`) | 68 | 81 | **82** |
| Real-browser layout checks (`tests/ui_layout.js`) | none | none | **all pass** (new) |
| Clippy (`-D warnings` all targets; no `unwrap`/`expect` in product code) | clean | clean | **clean** |
| `app.rs` | 8,134 lines | about 1,450 + 7 route files | same; plus `auth.rs`, `chat.rs`, `tests.rs` |
| `ui/app.js` | 4,724 lines | 11 `.part` files | same |
| Speed OLMoE, tokens/s | 113.63 (baseline.exe, this machine today) | 113.22 | 112.02 (-1.4%, inside the 3% noise) |
| Speed Qwen3-30B, tokens/s | 19.46 / 20.33 | 19.24 / 20.53 | 20.30 / 20.01 (inside the noise) |
| First word after a fresh start, Maya chat, 30B | 2.65 s | 2.65 s | **0.51 s (-81%)**, same tokens |
| Card peak (30B / OLMoE) | 6460 / 4252 MiB | same | same |

Noise floor is about 3%, and the third exe in a run reads 5 to 8% slow, so every comparison was also run in the reverse order. Full tables: `docs/PARETO.md`. Honest summary: **the engine is not faster through `sri serve`**. The only kept speed gain is the first word after a fresh start.

## Milestone 2: kept and removed

| Task | What | Numbers (30B, 3 rounds) | Decision |
|---|---|---|---|
| 6 | race test for evicting and refilling while kernels run; one diagnostic line when CUDA cannot be used | no race found | **kept** |
| 7 | `--fit-target 1536`, no fixed `-ngl` (except `-ngl 0` on force-CPU), real `LlamaServer::check()` | tests pass | **kept** |
| 8 | AVX2 Q6_K kernel (`matvec_q6_k_avx2_range`, matches scalar within 1e-4) | gate ratio 0.67 / 0.54 / 0.48 (at most 0.7 passes) | kernel **kept**; |
| 8 | RAM experts run on the processor, in the engine | -9% (4 threads), -50% (8 threads) | **removed** (keep rule needs no loss) |
| 9 | draft tokens from existing text, batched check | -19%, then -14% after skipping 1-token drafts; disk MB/token +22 to 30% | **removed** (draft copy: `target/draft.rs.removed`) |
| 10 | early guess of the next layer's experts | -21%, then -8% with the 4 surest | **removed** |
| 11 | fixed opening saved to `prompt_memory.bin` (`src/kv_file.rs`) | first word 2.65 -> 0.51 s (-81%), same tokens; through `serve` -0% | **kept** |
| 12 | `inspect::loops_by_design`; looped plan refused for models not built to loop; hide filter removed | tests pass | **kept** |

`prompt_memory.bin` holds only the fixed opening text (never a name, taste, chat or user text). A damaged, short, foreign or other-model file is deleted and ignored. Not measured through `sri serve`: the `/v1` route adds its own opening, so the file does not apply there.

## Phase A (the Task 13 gap)

- Irreversible-step gate restored on the board path: an agents job whose task has a destructive word and no approval ends with `needs_approval:true` before any model call, and runs once only after the page sends `approved:true`. Test: `spine_tests::test_an_irreversible_task_stops_for_approval_before_any_model_call_and_runs_once_approved`.
- `run_code_team` is **not** a worker under `board/run.rs`: it has its own loop (coders, inspector, bug court); plugging it in would be a second loop inside the first and break Stop, resume and the check step. It stays for the `code-team` command. A code-fix job is one pass plus one check.

## Verification matrix

| Point | Passing test / proof |
|---|---|
| (a) evict and refill while kernels run | `test_evicting_and_refilling_while_kernels_run_keeps_every_expert_whole` (`tests/tefq_store_tiering.rs`) |
| (b) experts on the processor or the card | `live_warm_expert_processor_or_card`; gate passed, in-engine speed said no, **not in the product** |
| (c) drafting | built, tested, removed on the numbers; **not in the product** |
| (d) early fetch | built, tested, removed on the numbers; its 60% rule is **not in the product** |
| (e) looped plan only for looped models | `test_the_looped_plan_is_rejected_with_a_plain_reason_for_a_model_not_built_to_loop`, `test_only_models_built_to_loop_are_looped_by_design`, `tests/budget_and_ap_enforcement.rs` |
| (f) the lock blocks everything outgoing | `gateway` tests, `test_offline_lock_*`, `online::Stoppable` |
| (g) confidential refused in the gateway | gateway tests, `test_only_the_gateway_reaches_the_internet` |
| (h) nothing sent twice | `test_nothing_is_sent_without_an_ok_for_exactly_that_text` |
| (i) pictures and video on both routes | chat tests, `test_a_large_request_needs_the_key_and_only_two_are_read_at_once`, `test_a_model_that_cannot_see_says_so_instead_of_getting_a_note` |
| (j) screen actions wait for OK | desktop tests (Approve, Edit, Cancel, expiry); real-app trial `PENDING OWNER LIVE CHECK` |
| (k) no codenames; no overlapping cards | `test_no_codename_reaches_the_user`; `test_page_layout_in_a_real_browser` (`tests/ui_layout.js`: 12 step cards, 0 overlaps, 4 viewports) |
| (l) secrets: Send Redacted, unclosed key block blocked | `test_send_redacted_goes_once_and_the_message_enters_the_chat_only_then`, scrub and gateway tests |
| (m) media online only by the one-use button, personal account, lock off | `test_media_goes_online_only_with_the_one_use_button_for_a_personal_account_with_the_lock_off`, `test_media_with_a_camera_block_or_too_big_never_goes_online` |
| (n) lock and unlock audited | gateway `may_unlock` tests, `offline_lock.jsonl` |
| (o) goal paused after the second secret | `secret_finds` test, Continue / Stop page |
| Task 24 confidential files | `test_a_confidential_team_file_leaves_by_no_road_for_a_member_and_never_online_for_an_admin` |
| Task 24 sign-in | `test_email_code_and_passkey_sign_in_work_with_the_offline_lock_on_and_off` |
| Task 12 hardening of the prompt file | `kv_file` tests (3), engine test `test_the_fixed_opening_is_saved_once_and_read_back_after_a_fresh_start_with_the_same_answer` |

## Task 23 (real browser)

Headless Edge over CDP against the real app (temp account, own `LOCALAPPDATA`). It found a real bug (the page scrolled at 1280x720, 440x620 and 200% zoom); fixed in `ui/app.css`. Now checked at 1280x720, 1920x1080, 440x620 and 200% zoom: no page scroll, nothing sticking out, a 305-character file name, 12 step cards with no overlap, a 4,000-word streamed answer whole and scrolling only in the chat log, prompt marks jump back, sidebar collapse remembered, no placeholder text, no internal names. Colours: #000000, #0D1117, #E6EDF3, #58A6FF; contrast 6.2 to 17.8 (needs 4.5). The test skips (exit 0) with no Edge.

## PENDING OWNER LIVE CHECK

- Task 21 trials on the real desktop: Edge, YouTube, e-mail, WhatsApp.
- The real microphone mute.
- A real `Ctrl+Alt+Esc`.
- The real `∞` double-click fold, and the side panel in the second window.
- Any real provider or live model through the two media buttons or a held secret.

## Not done

- `project::RustChecks` is tested but no goal step calls it yet.
- Per-provider ability ticks: online providers count as text-only.
- Code team is not a worker on the board (see Phase A); a code-fix job is one pass plus one check.
- Processor experts, drafting and early fetch were tried and removed (numbers above).
- Connected apps and `/v1` have no road to the Team folder: by construction, and the Task 24 test checks it.
- "Fastest" provider is not measured; cheapest is by the typed price.

## Leftovers that may be unneeded (nothing was deleted)

- Old plans in the main folder (KB): `AGENT_PROMPTS` 30, `AUDIT_REPORT` 22, `DESIGN` 3, `futur` 11, `GRAPH1_ROADMAP` 18, `HARNESS2_SRI_PLAN` 32, `IMPLEMENTATION_PLAN` 44, `MAYA_BUILD_ROADMAP` 42, `MAYA_ROADMAP` 34, `MAYA_SPECIES_CATALOG` 11, `SHREE_ROADMAP` 16, `SRI_MASTER_ROADMAP` 170, `sri_maya_product_overview` 9. (`README` 89 KB is live.)
- `Recording 2026-12-25 122733.mp4` 88 MB (yours, untracked).
- `target/release/sri.old.exe` 20 MB, `sri-before-repair.exe` 20 MB, `jev.exe` 19 MB.
- `target/speed/*.exe`: 12 files, 23 MB each (this work). `target/` in total is about 43 GB.
- Original model downloads beside the converted ones: `olmoe-1b-7b` 17,219 MB (converted `olmoe_tefq` 4,020 MB), `qwen3-30b-a3b` 17,698 MB (converted `qwen3_30b_tefq` 17,702 MB), `deepseek-v4.1-flash` 174,260 MB.
- `shree_atlas/` 336 MB (untracked); `docs/` 6.3 MB.
- `refs/restore/` points (small).

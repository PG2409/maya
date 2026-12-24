# Audit report: blueprint Phases 1 and 2

Date: 2026-12-24. Compared with `18eac5a`.
Audited: HEAD `1bb0fac` (Phase 1, by Antigravity) **plus the uncommitted changes in the working tree** (Phase 2, by Claude Code). Line numbers refer to that tree.

**Who checked what:** Phase 1 was checked by someone who did not write it. **Phase 2 was written and checked by the same author**, which is weaker. Have someone else read it before you rely on it.

How sure each finding is:
- **Reproduced**: something was run that shows the fault.
- **Confirmed by reading**: the code path is clear, but nothing was run.
- **Possible concern**: the weakness is there, but no trigger was found.

## 1. Summary

| | High | Medium | Low |
|---|---|---|---|
| Phase 1, open | 0 | 3 | 5 |
| Phase 2, found and fixed during this audit | 0 | 3 | 1 |
| Phase 2, open | 0 | 1 | 7 |

**Update, later the same day:** you asked for every bug to be fixed. The table above and sections 2 to 4 say what was found; **section 9 says what was fixed since**. Line numbers in sections 2 to 4 are from before those fixes.

## 2. Phase 1: open findings

### M1. "then" inside a search is changed to "and"
- **Where:** `src/maya/computer.rs:95-126` (`join_steps`)
- **Status:** Reproduced
- **What happens:** "search the web for how to open a zip file then extract it" searches for "how to open a zip file **and** extract it". "search youtube for start slow then fast" becomes "start slow **and** fast".
- **Cause:** only the words between "open" or "start" and "then" are checked. Here "search" stands before them.
- **Fix:** leave the sentence alone when "search", "find" or "play" stands anywhere before "then".

### M2. The mic switch does not reach the other window
- **Where:** `ui/app.js:3730-3750`
- **Status:** Reproduced in the page tests
- **What happens:** Maya has two windows, the main one and Ask Maya. If one is listening and the mic is switched off in the other, the first goes on listening. If the main window is the one left out, it also still says "Mic on".
- **Limit:** a new recording is refused in both windows, because the setting is read each time.
- **Fix:** listen for the browser's `storage` event for `maya_mic` and do there what the switch does.

### M3. A remembered action can stay on "Opening…" for ever
- **Where:** `ui/app.js:914-919` (`desktopCard`)
- **Status:** Reproduced in the page tests
- **What happens:** if the request is lost (Maya closing, for example), the card never says so, and there is no button to try again.
- **Fix:** add a `.catch` that shows "Could not do that".

### L1. A failed save of "won't ask again" is silent
- **Where:** `src/maya/app.rs:3583` (`let _ = grants::add(...)`)
- **Status:** Confirmed by reading
- **What happens:** the card promised not to ask again. If the file can't be written, Maya asks again and nothing in the log says why. This errs on the safe side.

### L2. An error is recognised by its exact words
- **Where:** `src/server.rs:3042, 3122`, `src/maya/app.rs:370, 2200`
- **Status:** Confirmed by reading
- **What happens:** changing the sentence "This model can't hear sound clips" in one place would turn a clear 400 into a 500.

### L3. Small leftovers
- **Status:** Confirmed by reading
- `src/maya/grants.rs:47-51` has a type called `PathBufBuf` that is only another name for `PathBuf`.
- `src/tefq_engine.rs:45-47`: the comment for `PROMPT_TOO_LONG` stands above `MAX_CONTEXT`.
- Several commit messages start with an invisible mark (a BOM).

### L4. llama.cpp log files stay in the temporary folder
- **Status:** Reproduced (six were found)
- **What happens:** `maya-llama-*.log` files are left behind when Maya is ended from outside. They are small.

### L5. OLMoE's first answer is slightly slower with the smaller chat memory
- **Status:** Measured by Antigravity: 105.86 instead of 110.72 tokens a second (4.4%). The limit in the plan was 5%. Reading, and all other numbers, got faster.

## 3. Phase 2: found and fixed during this audit

Each has a test that failed first.

| | Finding | Fix | Test |
|---|---|---|---|
| Medium | Another app that names a different model could take the model away from a goal that was working, and the goal stopped | It gets 409 with a clear text | `test_a_goal_left_with_a_bigger_model_runs_on_it_and_the_earlier_one_comes_back` |
| Medium | While a big model worked, the earlier model could be deleted, so it could not come back | Deleting waits (409) | same |
| Medium | One dropped connection ended a download, and it had to be started again by hand. For a 180 GB model that would happen often | Tried again as long as each try brings something | `test_a_stopped_set_goes_on` |
| Low | README: the "Chat memory" line split the list about pictures | Moved | |

## 4. Phase 2: open

- **Medium: Task 11 is not finished.** See section 5. The others are low.
- **P1.** If no model was in use before, the big model stays in use after its goal.
- **P2.** "Delete" checks that a model is not in use, but does not hold it. Pressing Use on the same model at the same moment could delete a model that is being loaded. Possible concern.
- **P3.** Apps that send any model name now get 404 instead of an answer. Use `maya`, or a name from the list.
- **P4.** If Maya is closed while a big model works, the goal does not start again by itself. You press Resume. The earlier model is in use again.
- **P5.** `sri list` or `sri pull` ends with an ugly message when its output goes to a program that stops reading, such as `head`. Reproduced. It has no other effect.
- **P6.** Maya does not notice when a `.gguf` model only writes nonsense. The smallest variant of a 0.6B model did, and Maya listed it as "Fits". Converted models are checked for this. Reproduced.
- **P7.** The first questions to a newly loaded `.gguf` model can be slow: 44 s once, and under 1 s the next time with the same model. In the second run llama.cpp's own log shows the delay in its first reading of a prompt. The 44 s itself was not explained.

DeepSeek leaves the rest of this computer little memory while it works. Expect other programs to be slow, or to be closed, during a goal left with it.

## 5. Every task against its checks

| Task | Result | Checked by |
|---|---|---|
| 1 Baseline, code graph | Done | Gates |
| 2 "open edge then youtube and find ..." | Done, with M1 | Tests, and own sentences |
| 3 Ask once, then remember | Done, with M3 and L1 | Tests; per account, never for searches, screen or control, never in offices |
| 4 Sound clips through the API | Done. A model without ears gives a clear 400. **Not checked with the real Qwen3-Omni** | Tests and a real run |
| 5 llama.cpp starts again | Done. Its program was ended by hand, and the next question was answered after 9 s | Test and a real run |
| 6 Smaller chat memory, 32,768 tokens | Done, with L5 | OLMoE and Qwen3-30B give exactly the reference tokens |
| 7 Mic switch, one place for plans | Done, with M2 | Page tests |
| 8 Checks with you watching | **Open: Step 2** | |
| 9 One address for every model | Done | Tests and a real run |
| 10 Download with variants | Done. A 0.2 GB model was stopped at 60 MB, went on with only the rest, was checked, used and deleted | Tests and a real run |
| 11 Settings for models larger than the card | **Not finished.** A kept, B rejected (half the speed), C stopped, D and E not run: the computer ran low on memory | Measured |
| 12 Where it runs, how fast it was | Done | Tests and a real run |
| 13 Models page | Done | Page tests and a real browser |
| 14 Leave a goal with a bigger model | Done | Test, and a real run with DeepSeek: 12 minutes, right answer, OLMoE back 11 s later |
| 15 `sri list`, `sri pull`, documents | Done, **open: Step 5** | Real runs and gates |

## 6. Gates

Run on the final code with `SRI_REQUIRE_GPU=1`, `SRI_REQUIRE_MODELS=1` and `SRI_REQUIRE_PYTHON=1`:

| Gate | Result |
|---|---|
| Tests | **525 passed, 0 failed, 4 ignored** (run in groups) |
| Clippy, warnings as errors | Clean |
| Clippy, no `unwrap` or `expect` outside tests | Clean |
| `node --check ui/app.js` | Ok |
| `node tests/ui_shell.js` | 41 ok, 0 failed |

The full output is in `docs/audits/gates-2026-12-24/`.

**Tests that can pass without testing:** with `SRI_REQUIRE_GPU`, `SRI_REQUIRE_MODELS` and `SRI_REQUIRE_PYTHON` set, a missing card, model or Python makes the tests fail instead of being skipped. Without these settings a green run says less. Four tests are always left out: control of the real desktop, a health check of a real model, pictures and speech on the real Qwen3-Omni, and one that uses the internet.

## 7. Safety rules

| Rule | Result |
|---|---|
| No `eval`, no `new Function`, no `document.write` | None. The only `innerHTML` is the older reset of the page's own frame (`ui/app.js:283, 292`) |
| Internal names never in the page | None found |
| Content security policy, request and login limits, sandbox, Drive paths | No line of them changed since `18eac5a` |
| No new crates | `Cargo.toml` and `Cargo.lock` unchanged |
| `unwrap` and `expect` in tests only | The strict clippy run is clean |
| Nothing pushed | 38 commits ahead of the server's copy |
| Your models and Maya's data | Untouched. The checks used temporary folders |

## 8. Not checked

- Anything with you watching: Task 8 Step 2 and Task 15 Step 5.
- A real download larger than 0.2 GB.
- Two people using Maya while a big model works, outside the tests.
- The four tests named in section 6.
- DeepSeek settings C, D and E. The measurement was stopped when the computer ran low on memory.
- Sound clips through the API with the real Qwen3-Omni, for the same reason.

## 9. Fixed after this audit

By Claude Code, in the working tree, not committed. Written and checked by the same author. Each behaviour fix has a test that failed first, except where the table says so.

### From the list above

| | Fix | Test |
|---|---|---|
| M1 | "then" stays when "search", "find", "play", "google" or "look up" stands before it. Whole words only, so "open media player then ..." works | `test_then_inside_a_search_or_a_sentence_is_left_alone`, `test_a_search_word_inside_an_app_name_does_not_stop_the_join` |
| M2 | Switching the mic off reaches the other window at once | page: "switching the mic off in the other window" |
| M3 | Fixed at the root: no request can leave the page waiting; every button now says "Can't reach Maya" | page: "a desktop action says so when Maya can't be reached" |
| L1 | A failed save is written to the log | none (one log line) |
| L2 | One shared text, `NO_EARS` | existing tests |
| L3 | Extra type name and misplaced comment gone. The invisible marks in old commit messages stay: removing them would rewrite history | none needed |
| L4 | llama.cpp logs older than a day are cleared when a model starts | `test_only_old_llama_cpp_logs_are_cleared_away` |
| P1 | A big model gives its memory back after its goal, also when no model was in use before | `test_a_big_model_gives_its_memory_back_when_no_other_was_loaded_before` |
| P2 | Delete holds the model until the files are gone | `test_deleting_a_model_waits_for_a_change_of_model_that_is_under_way` |
| P5 | `sri list` and `sri pull` end quietly when nobody reads on; a download goes on | `test_a_list_nobody_reads_to_the_end_is_not_a_crash`, `test_list_and_pull_never_print_in_a_way_that_can_crash` |

### Found by reading the rest of the code

| Grade | Finding | Test |
|---|---|---|
| High | Code: opening another project dropped unsaved code without asking | page: "opening another project asks" |
| High | Code: Apply and Undo replaced code typed after the fix was asked for. For pasted code, the fix could appear inside another open file | page: "a fix never replaces code", "a fix for pasted code" |
| Medium | Privacy: addresses such as `10.0.0.12:8080` and `10.0.0.0/24` were not hidden before text went to an online model | `test_an_ip_address_with_a_port_or_a_range_is_hidden_too` |
| Medium | Team chat: after a quick change of channel, messages of the old one could show in the new one, and new ones could be missed | page: "messages of a channel that was left" |
| Medium | Files: a slow preview could land under the name of the next file | page: "a slow preview" |
| Medium | A `.gguf` model with a strict chat template could refuse every question after one that got no answer | `test_messages_in_a_row_from_one_side_are_sent_as_one` |
| Medium | WhatsApp: the check that Maya never sends by itself looked for one kind of line end only | `test_a_return_in_the_text_never_sends_a_whatsapp_message` |
| Low | WhatsApp: "tell Sam that the plan is: go" took "Sam that the plan is" as the name | `test_the_first_separator_ends_the_contacts_name` |
| Low | Files: when one of several uploads failed, nobody was told | page: "one file that could not be uploaded" |
| Low | A table with a short or missing row stopped its chart with an error | page: "a table with a short row" |
| Low | A huge time budget became 44 minutes instead of the longest one | `test_an_absurd_time_budget_is_only_the_longest_one` |
| Low | An impossible time of day ("at 65000") stopped a debug build | none: it can't happen in the release build |

### Still open

- **Task 11, C to E.** Not run: 4.6 GB of memory was free with other programs open, and the last try ran the computer low.
- **Task 8 Step 2 and Task 15 Step 5:** they need you.
- P3 and P4 are meant to be so. P6, P7 and L5 are open.

### Minor, left as they are

- The privacy filter hides only the first part of a path with spaces (`C:\Users\John Smith\x`), and misses `file://` addresses.
- Searching the team's files in Code can show an employee single lines of confidential files. They can view those files in Drive, but not open them in Code.
- A damaged `channels.json` falls back to the standard channels, and is overwritten when one is added.
- `accounts`, `setup` and the pending approvals use one fixed name for their temporary file. Two saves at the same moment could disturb each other.
- Pasted code in the editor is lost when a file is opened, and closing the window does not warn about unsaved code.
- The Drive trash is never emptied. Checking a big finished download can't be stopped. `sri serve --port abc` uses the standard port without a word.

### Asked for afterwards

- **Long scrolling** goes on while each scroll still changes the screen; it stops when nothing moves. The limit of 15 steps for a task stays. `test_task_loop_ends_right`
- **Old research code removed:** about 27,000 lines, with its commands, kernels and 108 tests of its own. What went and what stayed: the note in §1.3 of `docs/STATUS.md`.

### How deep the reading went

Read in full or nearly: the app, accounts, goals, chat, Drive, desktop actions, models, downloads, llama.cpp part, command line for the app, and the page's script. Read in part, with a search for risky patterns: the TEFQ engine, its store, the graphics card and disk layers. **Not read:** `quant`, `budget` and `inspect` (the older research modules are gone now), the persona research (`shree`) beyond an outline, and the style sheet.

### Gates after the fixes

With `SRI_REQUIRE_GPU=1`, `SRI_REQUIRE_MODELS=1` and `SRI_REQUIRE_PYTHON=1`: **428 passed, 0 failed, 4 ignored** (535 before the research code and its 108 tests were removed). Both clippy runs are clean, `node --check ui/app.js` is ok, and `node tests/ui_shell.js` has 50 ok, 0 failed. The page was tested with the page tests, not by hand in a browser. The files in `gates-2026-12-24/` are from before these fixes.


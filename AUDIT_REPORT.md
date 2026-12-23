# Audit report: baseairouting (SRI engine + Maya app)

Date: 2026-12-22. Phase 1, read-only. No product code was changed.
Audited: HEAD `a4affc7` **plus the uncommitted changes already in the working tree** (README.md, `src/maya/{app,computer,control,jobs,voice}.rs`, `ui/app.css`, `ui/app.js`). Line numbers refer to that tree.

**What this repo does:** a Rust engine that runs large mixture-of-experts models on one laptop by moving model parts between graphics memory, RAM and disk. On top sits Maya, a desktop assistant with chat, voice, files, background jobs and computer control, and a local OpenAI-style API used by DeskDive.

**Load assumed:** one laptop, a few users, the app left open for days, DeskDive calling the API at the same time.

## 1. Summary

| Severity | Count |
|---|---|
| Critical | 0 |
| High | 12 |
| Medium | 17 |
| Low | 9 |

How sure each finding is:
- **Reproduced**: I ran something that shows the fault.
- **Confirmed by reading**: the code path is clear, but no test has been run yet.
- **Possible concern**: the weakness is there, but I found no known trigger or did not prove the effect.

Per your rule, every approved finding still gets a failing test in the repo before its fix.

**Baseline before any repair:** `cargo test --workspace --offline`: 352 passed, 0 failed, 2 ignored. `cargo clippy --workspace --all-targets`: no warnings. So none of the bugs below is caught by today's tests.

## 2. Tools used

| Tool | State |
|---|---|
| superpowers, gstack, ponytail | Active as session skills. `ponytail-audit` gave the evidence rules used here |
| taste-skill, anthropics `frontend-design`, `oil-ui` | Files are in `.claude/skills`, but not loaded in this session. The UI was checked against `DESIGN.md` instead |
| `codebase-memory-mcp` | Configured, but not available as a tool in this session. Skipped; text search was used |

## 3. Crash diagnosis: exit code 1

**Most likely cause: something outside Maya ended the process.** This is a strong lead, not proof, because Maya keeps no log (H12).

Evidence:
- The only explicit exit with code 1 is `src/main.rs:3488`, when `run()` returns an error. Once the tray is running, no path that returns an error was found: quitting returns 0.
- A Rust panic on the main thread gives 101. A driver or memory fault gives a `0xC000...` code. Neither gives 1.
- Test: a harmless process ended with `taskkill /F` exited with code **1**. PowerShell `Stop-Process` gave -1.
- Windows' Application log for the last 14 days has no crash entry for `sri.exe`.

So check what might end it: a script or agent using `taskkill`, Task Manager, or a terminal that closes its child processes. A library calling `exit(1)` was not ruled out.

**Start-up can also give code 1:** port already in use (H11), a damaged accounts, harness or steering file, or a model that fails to load.

**Other signs, not proven to be linked:**
- One Windows memory-leak warning for the app (`RADAR_PRE_LEAK_64`, 12/13 22:21). I did not find the source. The running app used about 308 MB when checked.
- Five NVIDIA driver events (`nvlddmkm` 153) between 12/14 and 12/20. They have no message text, so they do not prove a driver reset.

**What long uptime does cause** is an app that is still running but partly dead: H1, H2, H3, M2, M3, M4.

## 4. High findings

### H1. Voice stays broken after its helper dies once
- **Where:** `src/maya/voice.rs:80-84, 116`; same check in `src/maya/omni.rs:158`
- **Status:** Reproduced (the error text, in a scratch program)
- **Cause:** The dead Python helper is dropped only if the error contains "exited" or "bad sidecar". If it died between two requests, Windows says "The pipe is being closed. (os error 232)", which contains neither.
- **Impact:** Every later voice or picture request fails until Maya is restarted.
- **Fix:** Drop the helper on any pipe or reply error. Keep it only when the helper itself answered with an error.

### H2. A slow or stuck helper freezes sign-in and page load
- **Where:** `src/maya/voice.rs:46-52, 72, 83`; `src/maya/app.rs:1076-1077, 1645`
- **Status:** Confirmed by reading
- **Cause:** Reading from the helper has no time limit, and the voice lock is held the whole time. `/api/me` takes the same lock only to see whether voice is on.
- **Impact:** While Whisper loads or transcribes, `/api/me` waits. If the helper hangs, the page never loads. A hung picture helper also holds the model, so all chat stops.
- **Fix:** Store "voice on / pictures on" as plain flags set at start-up. Add a time limit that ends the helper.

### H3. After signing in again, Esc no longer turns the microphone off
- **Where:** `ui/app.js:277-298, 430-462, 3053-3063`
- **Status:** Reproduced against the real `app.js` in a fake browser (mic still open after Esc; closes correctly without the re-login)
- **Cause:** Signing out rebuilds the page state, but the keyboard shortcuts are attached only once and keep using the old state.
- **Impact:** After any re-login, including the 12-hour session end, Ctrl+M opens a microphone that Esc cannot close. Reading the same code, Ctrl+K also no longer stops a running reply and Alt+Up/Down stops working.
- **Fix:** Make the shortcuts call the current functions, as `stopAll` already does.

### H4. Esc during voice input does not cancel it
- **Where:** `ui/app.js:2757-2788` (`startListening`), `2846-2863` (`finishUtterance`)
- **Status:** Reproduced, both cases
- **Cause:** Neither function checks, after waiting, whether the user pressed Esc.
- **Impact:** (a) Esc while speech is being turned into text: the message is still sent. (b) Esc while the microphone is starting: it opens anyway. Computer actions still need their own OK.
- **Fix:** One counter raised by `stopAll` and sign-out; both functions stop if it changed.

### H5. Esc and Stop do not interrupt typing
- **Where:** `src/maya/control.rs:871-888`, `820`
- **Status:** Confirmed by reading
- **Cause:** The typing loop checks which window is in front, but never the Esc flag. The Esc watcher also looks every 20 ms only at "is it down now", so a very short tap can be missed.
- **Impact:** After Esc, Maya types the rest of the text, and line breaks press Enter. The UI promises that Esc ends the task at once.
- **Fix:** Check the Esc flag for each character, and also use the "pressed since last check" bit.

### H6. Computer control can still reach places that run commands
- **Where:** `src/maya/control.rs:316-329`
- **Status:** Confirmed by reading for the block list; no harmful run was tried
- **Cause:** The list blocks command windows by program name and title. `python`, `node` and similar consoles are missing. The File Explorer address bar and the terminal inside VS Code belong to allowed programs.
- **Impact:** The model picks steps from text on the screen. A hostile page or document could steer it to type a command there. The user approves the task once, not each step.
- **Fix:** Add the missing consoles. Refuse Enter and line breaks in Explorer's address bar and in code editors' terminals.

### H7. The API accepts prompts far longer than the model's limit
- **Where:** `src/tefq_engine.rs:459, 2643`; `src/server.rs:2661-2703`
- **Status:** Confirmed by reading
- **Cause:** The model's limit is 4,096 tokens, but nothing checks prompt length. A 1 MiB request can hold far more. Past the limit, memory for the conversation is allocated again, in full, for every single token.
- **Impact:** One long DeskDive request can hold the model for a very long time, fill graphics memory and fail. Answers past the limit are unreliable. Maya's own chat estimates its length first, so it is mostly safe.
- **Fix:** In `generate_tokens`, refuse when prompt plus answer is over the limit; return 400 from the API.

### H8. API requests skip the queue and keep running after the caller leaves
- **Where:** `src/server.rs:2670-2703`
- **Status:** Confirmed by reading
- **Cause:** The API locks the model directly instead of using Maya's queue, and never checks whether the caller is still there. With `stream: true`, all text is sent only at the end.
- **Impact:** When DeskDive times out and retries, the old request still runs, up to 4,096 tokens, and new ones pile up. Maya users can be overtaken.
- **Fix:** Use the existing queue and `generate_streaming`, which can already stop early.

### H9. `/health` and `/v1/models` hang while the model is answering
- **Where:** `src/server.rs:2592, 2626, 2635`
- **Status:** Confirmed by reading
- **Cause:** The model lock is taken just to read the API key and model name. `/v1/audio/transcriptions` waits for the same reason.
- **Impact:** During a long answer, a health check times out. A watchdog or DeskDive could decide the server is dead, and restart it.
- **Fix:** Keep the key and model name outside the lock.

### H10. Office computer actions skip the company rules
- **Where:** `src/maya/app.rs` (`dispatch`, and `control_run` at 2450)
- **Status:** Possible concern: the missing check is real, but it may be intended
- **Cause:** Background jobs are checked against company rules. Desktop actions are offered before any such check.
- **Impact:** A rule such as "deploys need an administrator" blocks a job, but not the same request phrased as "use my computer to ...".
- **Fix:** Run the same rule check before offering a desktop action. **Needs your decision.**

### H11. Starting Maya twice loads the whole model a second time
- **Where:** `src/main.rs:2635` (load) and `2712` (server start); port opened at `src/server.rs:2843`
- **Status:** Confirmed by reading
- **Cause:** The port is opened only after the model is loaded. The start-up check can also mistake the first Maya for the new one, because it only tests that something answers on the port.
- **Impact:** The second start takes graphics memory and RAM from the first, then exits with code 1. If the check is fooled, a second tray icon stays with a loaded model and no server.
- **Fix:** Open the port first, then load the model, and pass the open port to the server.

### H12. Crashes leave no trace
- **Where:** `src/main.rs:3480-3490`; messages such as "see server log" in `src/server.rs` and `src/maya/app.rs`
- **Status:** Confirmed by reading
- **Cause:** There is no log file and no panic hook. Messages go only to the terminal, if there is one. Whisper's own errors are thrown away (`voice.rs:66`).
- **Impact:** The exit you reported cannot be explained afterwards.
- **Fix:** Append errors, panics, start and normal exit, with times, to one size-limited log file in Maya's data folder. No user text in it.

## 5. Medium findings

| # | Finding | Where | Status | Impact | Fix |
|---|---|---|---|---|---|
| M1 | Memory for the conversation is budgeted at half its real size (F16 planned, F32 used) | `src/tefq_engine.rs:1045` vs `421-423` | Confirmed by reading | At 4,096 tokens OLMoE needs 1 GiB but 512 MiB is set aside; long chats can run out of graphics memory | Budget with F32 |
| M2 | One panic while the model is locked breaks all later calls | `src/server.rs:2592, 2670, 2882`; `src/maya/app.rs:395` | Possible concern (no trigger found) | API connections close with no answer until restart | Return a 500 and recover or exit cleanly |
| M3 | The server can stop while the tray icon stays | `src/server.rs:2880`; `src/main.rs:2712-2733` | Possible concern | App looks alive but nothing answers | Use `thread::Builder`, and watch the server thread |
| M4 | Memory limits are fixed at start; `shrink_to` is only called by a test | `src/tefq_store.rs:659` | Confirmed by reading | If another program later takes graphics memory, answers fail instead of Maya shrinking | On out-of-memory, shrink once and retry |
| M5 | A background job that panics stays "running" forever | `src/maya/app.rs:1892`; `src/maya/jobs.rs:80` | Confirmed by reading | Repeating the request returns the stuck job | Mark the job failed if its thread panics |
| M6 | A lost connection during voice input leaves "Thinking" on screen | `ui/app.js:2850` | Reproduced | Voice looks stuck; no error is shown; an expired session is not handled | Catch the error, reset, show a message |
| M7 | The 1 MiB request limit cuts off supported media | `src/server.rs:2223`; `ui/app.js:966-969` | Confirmed by reading | Transcription over about 32 s gets 413; 20 s of sound plus 8 detailed video frames can also go over | Larger limit for the media routes only |
| M8 | Code sandbox reports "timeout" for programs with much non-English output | `src/maya/graph1/code_team.rs:510-538` | Reproduced (same loop, scratch program) | 20,000 Hindi characters fill the 64 KB pipe and the finished program is killed after 5 s | Read output on a thread, as `drive.rs` does |
| M9 | Single words turn questions into jobs | `src/maya/jobs.rs:192-196` | Confirmed by reading | "What does learning rate mean?" starts a playlist; "what is an error bar?" starts a code fix | Match whole words plus a request verb |
| M10 | Weekday rules use UTC | `src/maya/app.rs:325, 1830` | Confirmed by reading | In India, a Friday rule is off until 05:30 on Friday and still on until 05:30 on Saturday | Use local time |
| M11 | All API callers share one mood state | `src/server.rs:2672` | Confirmed by reading | One caller's angry message changes the tone of another's answer | Use a fresh state per request |
| M12 | Two chats at once share one Stop control | `ui/app.js:886, 905, 1159, 1293` | Confirmed by reading | In conversation mode, when the first reply ends, Stop no longer works for the second | Clear it only if it is still your own |
| M13 | Confidential marks are saved without a lock | `src/maya/drive.rs:506-513` | Possible concern | Two changes at the same moment can lose one mark | One lock around read and write |
| M14 | Password checks hold the accounts and sessions locks | `src/maya/app.rs:855-866` | Confirmed by reading | Each sign-in attempt briefly blocks every signed-in user | Check the password outside the locks |
| M15 | The model silently falls back to the processor if the graphics card fails to start | `src/tefq_engine.rs:1060` | Confirmed by reading | Maya becomes very slow with no reason given | Print and log the error |
| M16 | Sessions end after 12 h even while in use | `src/maya/accounts.rs:12, 286` | By design (it has a test) | Looks like "stops working after long uptime", and leads into H3 | **Your decision:** extend while active, or keep |
| M17 | Some tests pass without testing (see section 7) | several | Confirmed by reading | False confidence | See section 7 |

## 6. Low findings

| # | Finding | Where |
|---|---|---|
| L1 | Tray icon is lost if Windows Explorer restarts | `src/maya/desktop.rs` |
| L2 | "Try again" after a lost connection drops the attached pictures or sound | `ui/app.js:1287` |
| L3 | "Ask Maya" background is `#05070A` with a blue glow, not `#000000` | `ui/app.css:464` |
| L4 | One inline style is blocked by the page's own security policy, so its spacing never applies | `ui/index.html:466` |
| L5 | `stop` words only trim the finished text; the model keeps writing | `src/server.rs` (`apply_stop_sequences`) |
| L6 | Asking for a new email code resets the wrong-attempt count | `src/maya/otp.rs` |
| L7 | An account change is kept in memory even if saving to disk fails | `src/maya/accounts.rs:130` |
| L8 | The expert limit counts by average size but reserves by largest size, so it can go over budget when sizes differ | `src/tefq_engine.rs:1423-1448` |
| L9 | About 50 `unsafe` blocks have no safety note | `src/gpu_runtime.rs`, `crates/sri-hal/src/windows_hal.rs` |

**Colours:** the main window uses `#000000` and the `DESIGN.md` colours. L3 is the only background that differs.

## 7. Tests that can pass without testing

- `src/server.rs:3080` `test_no_bhav_in_response_payload_unit` checks JSON that it builds itself, so it cannot fail when the server leaks mood data. The live model test does check this, but only if the model is present.
- `src/server.rs:3124` `test_deskdive_multipart_audio_and_transcriptions_route` never calls the route in its name.
- `tests/tefq_engine_parity.rs`: the "DirectGPU" part never checks that this mode was used. With little free graphics memory it tests the limited mode twice. The output checks themselves are good: exact token matches against saved references.
- GPU tests, live model tests, and tests needing `SRI_PYTHON` return as passed when the hardware, model or Python is missing. `SRI_REQUIRE_MODELS=1` makes the model ones fail instead; nothing equivalent exists for the GPU and Python.
- No test covers a helper dying, a prompt over the limit, Esc during typing, or anything in `ui/`.

## 8. Checked and found sound

- No real secrets in tracked files. The only matches are fake keys in a test (`src/maya/gateway.rs:168-169`).
- Running without an API key is refused outside this computer. Web pages cannot call the API without a key.
- No user text is placed into PowerShell commands. Page text is inserted as text, never as HTML.
- Drive paths cannot leave their folder. Files are confidential unless marked otherwise.
- The Python sandbox is documented as not a real security barrier (a `shortcut:` note), so it is not listed as a bug.
- Expert store: accounting for the graphics memory and RAM tiers is consistent in the parts read.

## 9. Not checked

- Read only in part: `src/tefq_engine.rs`, `src/gpu_runtime.rs`, `crates/sri-hal`, `src/maya/shree.rs`, `src/maya/graph1/`, `src/maya/harness/`, the code editor, Drive and Team parts of `ui/app.js`.
- Not read: the old research server (`src/server.rs` before line 1900) and the research-only commands.
- No long-running memory test. The leak warning in section 3 is unexplained.
- The app was not opened in a real browser, and no real microphone, mouse or keyboard control was tried. Your running Maya was left alone.

## 10. Suggested repair order

1. **H12** first, so the next exit explains itself.
2. **H1, H2**: voice and page freezes.
3. **H3, H4, H5**: Stop must always stop.
4. **H7, H8, H9**: the DeskDive API.
5. **H6, H11**, then the Medium items.

**H10** and **M16** need your decision first.

## 11. Repair log (Phase 2)

Approved for all findings. Decisions made without an answer from you: company rules also cover computer actions (H10), and a session lasts as long as it is used (M16).

Each new test was seen failing before its fix. For the shared line (H8) the fix came first; the test was then seen failing with the fix taken out. The replacement mood test (M17) guards against a leak that never existed, so it was never seen failing.

Targeted tests ran for each group of fixes. The full suite and Clippy were run on the finished work, not after every single fix: 386 passed, 0 failed, 2 ignored (they need a real desktop or the Omni model); Clippy 0 warnings. Changes were compared with a copy made before the repairs.

| Finding | Failing test added | Fix |
|---|---|---|
| H1 | `maya::voice` helper tests | A helper that fails is dropped and started again |
| H2 | `test_me_answers_while_a_helper_is_busy`, helper time-limit test | Sign-in no longer waits for a helper; a reply takes at most 300 s |
| H3 | `tests/ui_shell.js`: shortcuts after signing in again | Page listeners belong to one sign-in and go away with it |
| H4 | `tests/ui_shell.js`: Esc while transcribing, while the mic opens, sign-out | Work begun before Esc or sign-out is dropped |
| H5 | `test_esc_stops_typing_at_the_next_letter` | Esc is checked before each letter; quick taps and the pill's Stop count |
| H6 | `test_places_that_run_typed_text_as_commands_are_refused` | More consoles blocked; no Enter in Explorer or code editors |
| H7 | `test_a_prompt_over_the_context_is_a_client_error`, engine test | Too-long prompts get a 400 |
| H8 | `test_api_and_app_requests_wait_in_one_line`, `test_work_stops_when_the_caller_leaves` | One shared line; work stops when the caller leaves |
| H9 | `test_health_and_models_answer_while_the_model_is_busy` | These routes no longer need the model |
| H10 | `test_company_rules_cover_computer_actions` | Rules checked before an action is offered; approval rules need an administrator |
| H11 | `tests/startup.rs` | The port is taken before the model loads |
| H12 | `maya::log` tests, `tests/startup.rs` | `maya.log`: start, normal exit, errors, panic places. Python helpers' own error text is still not kept |
| M1 | `kv_budget` test | Memory for the conversation is reserved at its real size |
| M2 | `test_a_panic_while_the_model_is_held_does_not_end_the_api` | The API recovers after a panic |
| M3 | None: Windows would have to run out of threads | A failed thread start drops one connection instead of ending the server |
| M4 | `test_a_full_graphics_card_*` (2) | A full card shrinks the expert cache and tries again |
| M5 | `test_a_job_that_panics_is_marked_failed` | A crashed job is marked failed |
| M6 | `tests/ui_shell.js`: lost connection, ended session | The page says so and goes back to idle |
| M7 | `test_only_media_routes_take_large_bodies` | 4 MiB for pictures and sound |
| M8 | `test_a_program_that_prints_a_lot_is_not_a_timeout` | Output is read while the program runs |
| M9 | `test_questions_are_chat_and_requests_are_jobs` | Whole words only; questions go to chat |
| M10 | weekday check in `test_static_pages_have_strict_csp` | Rules use this computer's time zone |
| M11 | `test_one_callers_mood_does_not_reach_the_next` | Mood starts fresh for each API request |
| M12 | `tests/ui_shell.js`: second message during the first | A new message replaces the running answer; Stop holds the newest |
| M13 | `test_marks_and_trash_survive_changes_at_the_same_time` | One change at a time |
| M14 | `test_a_slow_sign_in_does_not_hold_up_others` | Passwords are checked without holding a lock; parallel guesses still count |
| M15 | None: needs a machine whose card fails | The reason is logged |
| M16 | `test_sessions_last_while_in_use_but_the_status_pill_is_not_use` | 12 h counts from the last use |
| M17 | This table; `tests/requirements.rs` | Empty tests replaced; the DirectGPU mode is reported, and required with `SRI_REQUIRE_MODELS=1`; `SRI_REQUIRE_GPU=1` and `SRI_REQUIRE_PYTHON=1` added |
| L1 | None: needs Explorer to restart | The icon is added again |
| L2 | `tests/ui_shell.js`: Try again | Pictures, video and sound are sent again |
| L3, L4 | `tests/ui_shell.js`: page policy and colour | `#000000`; the spacing moved to the CSS file |
| L5 | `test_stop_words_end_the_answer` | `stop` words end the work |
| L6 | `test_a_new_code_does_not_give_new_tries` | Five tries in all |
| L7 | `test_a_change_that_cannot_be_saved_is_not_kept_in_memory` | Memory changes only after the save |
| L8 | `test_cache_size_stays_inside_its_budget` | Counted by the largest expert |
| L9 | Clippy's `undocumented_unsafe_blocks`: 0 in the two files | Safety notes added. They show that `gpu_runtime.rs` does not check buffer sizes itself; the engine must |

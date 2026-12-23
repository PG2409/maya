# Six-Prompt Blueprint: Checked Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take what is still missing from the six-prompt blueprint and build it in small phases, without redoing finished work or weakening a safety rule.

**Architecture:** Nothing is rebuilt. Maya keeps its board, orchestrator, run modes and approval cards. Phase 1 fixes what is wrong today; later phases add the overlay, live status, personal connectors and office pages on top.

**Tech Stack:** Rust (crate `sri`), CUDA and PTX, plain HTML/CSS/JS in `ui/`, WinHTTP. No new crates.

**Spec:** the six-prompt blueprint of 2026-12-24 (pasted by the owner), read against `docs/AI_NATIVE_SWARM_PROMPT.md`.

**Status:** waiting for the owner's approval. No product code has been changed.

- **Part A:** what the blueprint asks for, against what the code does.
- **Part B:** the phases.
- **Part C:** Phase 1, step by step. Later phases get their own Part C when the phase before is accepted.

---

# Part A: The blueprint against the code

Checked on 2026-12-24 on branch `maya/v0.1-demo`, including the 42 changed files that are not committed. "By reading" means no test was run for it.

## Prompt 1: audit defects

| Blueprint says | What is true | Plan |
|---|---|---|
| Kernel can run before its upload finishes | **Already safe.** `cudarc` records an event on every buffer and makes the next stream wait for it. `test_a_kernel_never_sees_its_weights_change` (`src/gpu_runtime.rs`) covers this case | Nothing |
| Evicted buffer reused too early | **Already fixed**, uncommitted, in `download_u8_len_async_into_vec`. The same test covers it | Commit it |
| `-ngl` missing for large models | **Out of date.** The installed llama.cpp (build 12806) defaults to `-ngl auto` and `--fit on`, which measure the free memory. A number of our own would switch that off | Nothing |
| `--ctx-checkpoints 0` prevents corruption | **Not confirmed.** The default is 32 per slot. No source found explains the corruption claim | Measure (Task 5) |
| `LlamaServer::check()` does nothing | True but harmless: `start()` waits for `/health` first. **The real gap:** if the program dies later, every answer fails until the model is switched | Task 5 |
| Sound is ignored by `/v1/chat/completions` | **True.** It is dropped without a word | Task 4 |
| `CUDA_ERROR_NO_DEVICE` | **Not happening now.** `nvidia-smi` shows Maya on the RTX 5060. The reason and a retry button already exist | Nothing |
| Whisper fixed to English | **Already fixed**: the language is detected | Nothing |
| Pictures limited to 512 x 512 | **Already changed**: from 512 x 512 up to 1024 x 1024 | Nothing |
| 4 MiB limit for media | True. No case was found that needs more | Leave |
| Chat memory in F32, 16,384 tokens | **True** | Task 6 |
| Split `tefq_engine.rs` and `app.rs` | True: 4,154 and 6,671 lines | Not now: a large move with no visible gain, on top of uncommitted work |
| The code graph holds third-party code | **True**: 1,002 files | Task 1 |

## Prompt 2: DeepSeek-V4.1-Flash in Maya's own engine

**Recommendation: don't build it.** The model already runs here through llama.cpp.

The architecture facts in the blueprint are right. The model's `config.json` confirms 40 layers, Engram at layers 1 and 14, four KV source layers, `hc_mult` 4 and `sqrtsoftplus`.

| Question | Answer |
|---|---|
| Speed today | 0.8 tok/s reading, 1.2 tok/s writing (`docs/PARETO.md`) |
| What limits it | The disk. Each token uses 6 experts in each of 40 layers, about 2.2 GB at this quantisation. The SSD was measured at 2.59 to 3.83 GB/s, so about 1.2 to 1.7 tok/s with nothing cached |
| Best case for our own engine | An estimate: 2 to 4 tok/s, if about half the experts are found in memory. Still too slow to talk to |
| Room to convert it | The expert files are 72 GB and drive C: has 50 GB free |
| Cost | New attention, routing, residual streams and Engram lookup, each with its own reference tests |
| Better way to use it | Online or Hybrid mode with a key: several providers host this model, and Maya already speaks their API |

The parts that help other models stay: a smaller chat memory (Task 6), and an honest "reads from disk" label with the expected speed (Phase 2). Converting multi-part files waits until a model needs it.

## Prompt 3: computer use, two-speed agents, supervision

| Blueprint says | What is true | Plan |
|---|---|---|
| "open edge then youtube and find vyuk" is refused | **True, by reading.** "open edge **and** ..." is understood; "**then**" is not, so the text goes to the chat model | Task 2 |
| Act at once | Today every action needs **Allow once**. The owner's own brief says never to weaken that | **Decision 1** (Task 3) |
| Fast agents plus deep agents | The fast path exists as fixed rules and needs no model. Two local models at once don't fit 8 GB next to the 30B; switching took 12 s | Rules, then the local model, then online in Hybrid |
| Typed graph, smallest subgraph, leases, limits, evidence | **Built** (`src/maya/board/`, `swarm.rs`) | Nothing |
| Supervisor | Loop breaker, run limits, off-limits windows and a check before each step exist | Phase 3 fills gaps |
| `Ctrl+Alt+Esc` stops everything | Esc stops computer control. No key also stops goals and jobs | Phase 2 |

## Prompt 4: interface

| Blueprint says | What is true | Plan |
|---|---|---|
| Black theme, prompt jumper, scrolling panes, running list | **Built** | Check only |
| Leaderboard and Privacy tabs, internal names | **Already gone** from the pages | Nothing |
| Remove Learn | Still there | Task 7. Learning plans stay, under Goals and in chat |
| Remove the "Try ..." example | Still in the small window (`ui/app.js:373`) | Task 7 |
| Mic on/off switch | Missing. In conversation mode the mic opens again by itself | Task 7 |
| Infinity pill that shrinks to a button | Missing | Phase 2 |
| Models page | Download, resume, fit and switching exist inside Settings | Phase 2: its own page |
| Code page is one text box | **Not so**: explorer, tabs, outline, search, changes, tests, plan and agents exist. Missing: colours and accepting single changes | Phase 2 |
| Terminal in the Code page | Missing | **Left out**: it runs any command, which the safety rules block elsewhere |

## Prompt 5: personal apps

Taste, coding style, spoken replies and talking over Maya are built. Missing: Gmail and Calendar. YouTube works with the user's key. **Instagram is left out:** there is no official API for personal accounts.

## Prompt 6: office

Emailed codes, passkeys, confidential files with a download log, channels, meeting notes, company rules, approvals, agent teams and routing by task with small envelopes are built. Missing: a project page that joins a folder, a channel and goals, and an operations overview. Emotions stay with the agents only, never with people.

---

# Part B: Phases

Each phase ends with every gate green and the owner's OK.

| Phase | Builds | Needs from the owner | You can see at the end |
|---|---|---|---|
| **1. Fix what is wrong** | Part C | Decisions 1 to 3 | "open edge then youtube and find vyuk" works; mic switch; longer chats in the same memory |
| **2. Overlay and pages** | Infinity pill that shrinks and grows on double-click; `Ctrl+Alt+Esc` stops all work; Models page with disk speed label; code colours; accept or reject single changes | A look at the pill before it is built | The small always-on-top button, and one key that stops everything |
| **3. Live two-way status** | Short spoken and written updates while a goal runs; each worker's place, action and stop button; missing supervisor checks | Nothing | No silence between asking and the answer |
| **4. Personal apps** | Gmail (read, and drafts only), Calendar (read), as cards. Sending always asks | A Google Cloud OAuth client made by the owner | "Summarise my unread mail and draft replies" |
| **5. Office** | Project page; operations overview | Which office workflow matters most | One project with its files, talk and goals in one place |

**Main risks**

| Risk | What we do |
|---|---|
| 42 changed files are not committed | Task 1 makes a restore point first |
| The smaller chat memory changes answers | Reference answers must match exactly; otherwise it is not merged |
| Google limits apps that read mail | Start Phase 4 with a one-account trial before building the page |
| C: is 95% full | No model downloads or conversions in any phase |

## Decisions for the owner

1. **May harmless actions run without Allow once?** Recommended: yes, for personal accounts only, and only for opening a folder, an app, a website or a YouTube search that the user asked for in full. Reading the screen and using the mouse or keyboard still ask. If no, skip Task 3.
2. **Drop the native DeepSeek engine?** Recommended: yes, for the reasons in Part A.
3. **May the current work be committed as a restore point?** Recommended: yes. Nothing is pushed.

---

# Part C: Phase 1

## Global Constraints

- Work only inside `C:\onep\new\baseairouting`. Never push. Commit only if Decision 3 is yes; otherwise leave the work uncommitted and go on.
- No new crates, models or tools.
- Never stop a program you didn't start. A running Maya locks `sri.exe` and holds graphics memory: ask the owner to close it.
- Never weaken: the content security policy, request limits, login limits, account isolation, the sandbox, Drive path checks.
- No `eval` and no `new Function`. Text goes in with `textContent`.
- Internal names (Bhav, Neel, Vak, Neelvak, Shree, Indra, Varuna, Graph1) never appear in the UI.
- Known limits are marked `shortcut: <the limit>, <when to upgrade>`.
- `unwrap` and `expect` in tests only.

**CARGO** `<args>` means, in PowerShell:

```powershell
$r='c:\onep\new\baseairouting'; $env:CARGO_HOME="$r\.cargo"; $env:RUSTUP_HOME="$r\.rustup"; $env:PATH="$r\.cargo\bin;$r\.toolchain\winlibs\mingw64\bin;$env:PATH"; Set-Location $r; cmd /c "`"$r\.cargo\bin\cargo.exe`" <args> --offline 2>&1"
```

**GATES** (every task ends with all five passing):

1. `CARGO test --release --workspace`, with `$env:SRI_REQUIRE_GPU='1'`
2. `CARGO clippy --workspace --all-targets -- -D warnings` (put `--offline` before `--`)
3. `CARGO clippy --workspace --lib --bin sri -- -D clippy::unwrap_used -D clippy::expect_used` (same)
4. `node --check ui/app.js`
5. `node tests/ui_shell.js`

**CHECKPOINT** means: run GATES, then commit with the given message if commits are approved. Messages end with the agent's attribution line.

## Review Focus

1. "then" inside a search ("open edge and search for if then else") stays part of the search (Task 2).
2. An ordinary sentence with "open" and "then" stays chat (Task 2).
3. A harmless action in a flagged session is blocked, not run (Task 3).
4. A sound clip sent to a model that can't hear gets a clear answer, not silence (Task 4).
5. The mic is switched off while Maya is speaking in conversation mode: it stays off afterwards (Task 7).

## Files

| File | Change |
|---|---|
| `.graphifyignore` (new) | Keeps third-party code out of the code graph |
| `src/maya/computer.rs` | Joined steps, app plus task, harmless actions |
| `src/maya/app.rs` | Offers, `auto`, sound decoding, features list |
| `src/server.rs` | Sound in `/v1/chat/completions` |
| `src/local_model.rs` | Restart after llama.cpp dies |
| `src/gpu_runtime.rs`, `src/kernels.ptx`, `src/tefq_engine.rs` | F16 chat memory |
| `ui/index.html`, `ui/app.js`, `ui/app.css`, `tests/ui_shell.js` | Learn page, hint, mic switch, harmless actions |

---

### Task 1: Baseline, restore point, clean graph

**Files:** Create `.graphifyignore`.

- [ ] **Step 1:** Ask the owner to close Maya. Run GATES on the tree as it is. Write down the number of passing tests. Expected: 0 failed. If anything fails, stop and report it.
- [ ] **Step 2:** If Decision 3 is yes, commit the changed files as `Restore point before the blueprint work`. Stage by name. Include `src/local_model.rs`, `AUDIT_REPORT.md` and the new files in `docs/`. Leave out `.claude/`, `shree_atlas/` and `skills-lock.json`.
- [ ] **Step 3:** Create `.graphifyignore` with these lines: `.claude/`, `node_modules/`, `target/`, `shree_atlas/`, `docs/graph/`, `graphify-out/`.
- [ ] **Step 4:** Run `C:\onep\graphify\.venv\Scripts\graphify.exe update .` Expected: `graphify-out/GRAPH_REPORT.md` lists far fewer than 1,002 files, and `three.module.min.js` is gone from it.
- [ ] **Step 5:** CHECKPOINT `Keep third-party code out of the code graph`.

### Task 2: "Open this, then do that"

**Files:** Modify `src/maya/computer.rs` (`parse`, `VIA_BROWSER`), `src/maya/app.rs` (`desktop_offer`). Test in both files.

**Interfaces, produces:**
- `fn join_steps(text: &str) -> String` in `computer.rs`: turns the first " then " or " and then " into " and ", only when an opener ("open ", "go to ", "launch ", "start ") comes before it and no " and ", "search", "find" or "play" stands between them.
- `pub fn app_then_task(text: &str) -> Option<(String, String)>`: the app's name and the whole task, for "open <app> and <anything>". `None` when the app's name fails `app_name_ok`.

- [ ] **Step 1: Write the failing tests in `computer.rs`**

```rust
#[test]
fn test_steps_joined_by_then_are_one_request() {
    for t in [
        "open edge then youtube and find vyuk",
        "open edge then youtube and search vyuk",
        "open edge and then go to youtube and search for vyuk",
        "open microsoft edge then youtube and find vyuk",
    ] {
        assert_eq!(parse(t), Some(Action::YouTube("vyuk".into())), "{t}");
    }
    assert_eq!(parse("open notepad then type hello"), Some(Action::Control("open notepad and type hello".into())));
}
#[test]
fn test_then_inside_a_search_or_a_sentence_is_left_alone() {
    assert_eq!(parse("open edge and search for if then else"), Some(Action::Search("if then else".into())));
    assert_eq!(parse("what happens if I open a file then close it"), None);
}
#[test]
fn test_an_app_and_a_task_are_split() {
    assert_eq!(app_then_task("open spotify then play lofi"), Some(("spotify".into(), "open spotify and play lofi".into())));
    assert_eq!(app_then_task("open spotify"), None);
    assert_eq!(app_then_task("open C:\\x.exe and run it"), None);
}
```

- [ ] **Step 2:** Run `CARGO test --release --lib computer`. Expected: the first and third tests fail.
- [ ] **Step 3:** Implement `join_steps` and use it in `parse` right after the spelling repair. Add `"open microsoft edge and "` to `VIA_BROWSER`. Implement `app_then_task` on the joined text, after the same polite openers are removed.
- [ ] **Step 4:** In `desktop_offer`, when no action was found, use `app_then_task(text)`: if `find_app` knows the app, offer `Action::Control(task)`. Otherwise it stays chat. Look up the whole name first, so "Snip and Sketch" still opens.
- [ ] **Step 5: Add to `app.rs` tests**: `POST /api/desktop` with `{"text":"open edge then youtube and find vyuk"}` answers 200, and `summary` contains `Search YouTube for “vyuk”`.
- [ ] **Step 6:** CHECKPOINT `Understand "open this, then do that"`.

### Task 3: Harmless actions run at once (only if Decision 1 is yes)

**Files:** Modify `src/maya/computer.rs`, `src/maya/app.rs` (`new_proposal`), `ui/app.js` (`desktopCard`). Test in `computer.rs`, `app.rs`, `tests/ui_shell.js`.

**Interfaces, produces:**
- `pub fn is_harmless(a: &Action) -> bool`: true for `Folder`, `App`, `Url`, `Installed`, `YouTube`; false for `Search`, `News`, `Screen`, `Control`.
- The proposal JSON gets `"auto": true` when the action is harmless, the account is personal and the session is not flagged. Otherwise the field is absent.

- [ ] **Step 1: Write the failing tests**
  - `computer.rs`, `test_only_opening_things_is_harmless`: one assertion for each of the nine variants above.
  - `app.rs`, `test_harmless_actions_are_marked_for_personal_accounts_only`: "open downloads" has `auto == true` for a personal account. The field is absent for an office account, and for "use my computer to open notepad".
  - `app.rs`, same test: a session flagged after the offer gets `status == "blocked"` from `/api/desktop/decide`.
  - `tests/ui_shell.js`: a reply with `auto: true` posts one decide request with `allow: true` and shows no Allow button. A reply without it shows the button and posts nothing.
- [ ] **Step 2:** Run them. Expected: fail.
- [ ] **Step 3:** Implement. The page still calls `/api/desktop/decide`, so the action log, the run-once rule, the company rules and the egress log keep working.
- [ ] **Step 4:** Update the first line of `computer.rs` and the Allow once sentence in `README.md`.
- [ ] **Step 5:** CHECKPOINT `Open what a personal user asks for without a second question`.

### Task 4: Sound through the API

**Files:** Modify `src/server.rs` (`last_message_images`, `extract_openai_content_value`, the `/v1/chat/completions` route), `src/maya/app.rs` (`decode_media`). Test in both files.

**Interfaces, produces:**
- `pub(crate) fn decode_audio(list: &[String]) -> Result<Vec<Vec<u8>>, &'static str>` in `app.rs`, taken out of `decode_media` with the same checks (one clip, WAV only).
- `fn last_message_audio(body: &[u8]) -> Vec<String>` in `server.rs`: `input_audio.data` of the last message.
- `const AUDIO_NOTE: &str = "[sound clip attached; this model can't hear it]"`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn test_sound_in_the_newest_message_is_found() {
    let part = json!({ "type": "input_audio", "input_audio": { "data": "UklGRg==", "format": "wav" } });
    let new = json!({ "messages": [{ "role": "user", "content": [part, { "type": "text", "text": "what is this?" }] }] });
    assert_eq!(last_message_audio(new.to_string().as_bytes()), ["UklGRg=="]);
    let old = json!({ "messages": [new["messages"][0], { "role": "user", "content": "and now?" }] });
    assert!(last_message_audio(old.to_string().as_bytes()).is_empty());
    assert!(extract_openai_content_value(&new["messages"][0]["content"]).contains(AUDIO_NOTE));
}
```

  Also, with a test app whose model takes media: a clip that is not WAV answers 400, and two clips answer 400.
- [ ] **Step 2:** Run `CARGO test --release --lib tefq_server`. Expected: fail to compile.
- [ ] **Step 3:** Implement. The route calls `app.look(turns, images, audio, ...)` when there are pictures or sound. When the model takes media, both notes are removed from the last message, as `IMAGE_NOTE` is today.
- [ ] **Step 4:** If the model itself refuses sound (UI-TARS has no ears), answer 400 with `This model can't hear sound clips`, not 500.
- [ ] **Step 5:** CHECKPOINT `Sound clips reach the model through the API`.

### Task 5: llama.cpp comes back after it dies

**Files:** Modify `src/local_model.rs`. Test in the same file.

**Interfaces, produces:**
- `LlamaServer` gets `source: Option<(Gguf, bool)>` (files, `force_cpu`), set by `start`. `Gguf` derives `Clone`.
- `fn revive(&mut self) -> Result<(), String>`: if the program has ended and `source` is set, start it again once and replace `self`. Called first in `chat`.

- [ ] **Step 1: Write the failing test** `test_a_dead_program_is_started_again`: take `stand_in`, wait for its child to end, set `source` to a `Gguf` whose file doesn't exist, and call `chat`. The error must not contain `doesn't answer`, which shows that a restart was tried. The existing stand-in tests keep `source: None` and pass unchanged.
- [ ] **Step 2:** Run `CARGO test --release --lib local_model`. Expected: the new test fails.
- [ ] **Step 3:** Implement `revive`. Write one line to `maya.log` with `last_error()` before restarting.
- [ ] **Step 4: Check by hand** with `ui-tars-1.5-7b-gguf`: end only the `llama-server` that this Maya started, then ask again. Expected: an answer after a reload.
- [ ] **Step 5: Measure `--ctx-checkpoints`.** With the same model, send the same three-turn chat (greedy) with `0` and with the default. Note RAM use and whether the answers are the same. Pass `0` only if it saves RAM or changes a wrong answer. Write the numbers in `docs/STATUS.md` either way.
- [ ] **Step 6:** CHECKPOINT `Start llama.cpp again if it stops`.

### Task 6: Chat memory in half the space

**Files:** Modify `src/kernels.ptx`, `src/gpu_runtime.rs`, `src/tefq_engine.rs`. Test in `tests/kernels_ptx_parity.rs` and `src/tefq_engine.rs`.

F16 instead of the blueprint's Q8: it halves the memory with one conversion instruction and no scales to keep. Q8 is the next step if this is not enough. Qwen3-30B needs about 3.2 GB for 16,384 tokens today; F16 gives 32,768 tokens in the same space.

**Interfaces, produces:**
- PTX entries `kv_append_f16` and `attn_decode_gqa_f16`: the same parameters as the `_f32` ones, with the cache pointers to 16-bit floats. Queries, scores and outputs stay F32.
- `GpuKvCache.k` and `.v` become `CudaSlice<u16>` (F16 bits, so no new crate).
- `GPU_KV_DTYPE = KvDtype::F16`, `MAX_CONTEXT = 32_768`.

- [ ] **Step 1:** Before any change, write down the speeds of OLMoE and Qwen3-30B with the two questions from `docs/PARETO.md`.
- [ ] **Step 2:** Read NVIDIA's PTX ISA pages for `cvt` (f16 rounding and `.sat`) and `ld.global.b16`. Don't write these from memory.
- [ ] **Step 3: Write the failing parity test** `test_attn_decode_gqa_f16_ptx_parity`: the same shapes as `test_attn_decode_gqa_f32_ptx_parity`, against a CPU reference whose cache was rounded to F16. Tolerance 1e-3 relative. Include batch 1, a batch above 1, and an append that starts in the middle.
- [ ] **Step 4:** Run `CARGO test --release --test kernels_ptx_parity`. Expected: the new test fails because the kernel is missing.
- [ ] **Step 5:** Add the two kernels and their wrappers, switch `GpuKvCache`, and delete the `_f32` pair if nothing else uses it.
- [ ] **Step 6:** Change `test_kv_budget_covers_what_the_gpu_cache_uses` to count `size_of::<u16>()`.
- [ ] **Step 7: The deciding check.** With `$env:SRI_REQUIRE_MODELS='1'`, run `CARGO test --release --test tefq_engine_parity`. Expected: OLMoE and Qwen3 give exactly the reference tokens. **If one token differs, stop and report. Don't edit the reference files.**
- [ ] **Step 8:** Repeat Step 1 and add the new speeds to `docs/PARETO.md`. If writing is more than 5% slower, report it before going on.
- [ ] **Step 9:** CHECKPOINT `Keep the chat memory in F16 and read up to 32,768 tokens`.

### Task 7: Learn page, hint, mic switch

**Files:** Modify `ui/index.html`, `ui/app.js`, `ui/app.css`, `src/maya/app.rs` (`me`). Test in `tests/ui_shell.js` and `app.rs`.

**Interfaces, produces:**
- `#mic-switch`: a button beside the orb with the words `Mic on` or `Mic off` and `aria-pressed`. The choice is kept in `localStorage` as `maya_mic` (`on` or `off`; `on` if missing). The small window is the same page, so it gets the switch too.

- [ ] **Step 1: Write the failing tests in `tests/ui_shell.js`**
  - `index.html` has no `view-learn`, and the greeting shown in the small window is exactly `Ask me anything.` (the source writes its quotes as `\u201c`, so test the page, not the file's text).
  - Mic off while listening: the tracks are stopped and nothing is sent.
  - Mic off, then the orb or Ctrl+M: `getUserMedia` is not called and `#voice-state` says `Mic is off`.
  - Mic off while Maya speaks in conversation mode: when she finishes, the mic stays closed.
  - Mic off, sign out, sign in: still off.
- [ ] **Step 2:** Run `node tests/ui_shell.js`. Expected: fail.
- [ ] **Step 3:** Add the switch. `startListening` returns at once when it is off, before asking for the microphone. Switching off uses the same path as Esc for the microphone, but lets Maya finish her sentence.
- [ ] **Step 4:** Remove the Learn page, its `VIEWS` entry and its form code. The button under a learning plan in chat opens Goals at that plan. Keep "How I learn" in Settings: learning plans still use it.
- [ ] **Step 5:** Remove `"learn"` from the personal `features`. `POST /api/goals` with `kind: "learn"` keeps working.
- [ ] **Step 6:** Set the small window's greeting to `Ask me anything.`
- [ ] **Step 7:** CHECKPOINT `Mic switch, and one place for learning plans`.

### Task 8: Accept Phase 1

- [ ] **Step 1:** Run GATES once more with `SRI_REQUIRE_GPU`, `SRI_REQUIRE_MODELS` and `SRI_REQUIRE_PYTHON` set to `1`.
- [ ] **Step 2: With the owner watching**, on the real app:
  - Say and type "open edge then youtube and find vyuk". YouTube opens with the results.
  - Say "use my computer to open notepad and type hello". It asks first, then types. Esc stops it.
  - Switch the mic off in both windows.
- [ ] **Step 3:** Update `README.md` and `docs/STATUS.md`: what was built, what was measured, what was not checked.
- [ ] **Step 4:** CHECKPOINT `Phase 1 accepted`. Stop, and wait for the owner's OK before Phase 2.

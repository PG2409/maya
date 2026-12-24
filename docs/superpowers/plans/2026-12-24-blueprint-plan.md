# Six-Prompt Blueprint: Checked Plan

> **For Antigravity:** you implement this plan, one task at a time, in order. Steps use checkbox (`- [ ]`) syntax. Stop at the end of each phase, report, and wait for the owner's OK. Claude Code writes no code here: it audits the whole project when you are done (Part F).

> **Version 2, 2026-12-24 05:15. Read this file again if you started from version 1** (the one in commit `18eac5a`). What changed:
> - **Task 3 is different.** Version 1 let opening things run without asking. The owner said no: Maya asks the first time, then remembers. If `is_harmless` was already built, replace it.
> - **Part D is new:** Phase 2, Ollama for big models. The later phases moved down by one.
> - Task 1, Step 2 (restore point) is done: commit `18eac5a`.

**Goal:** Make Maya the "Ollama for big models" on an 8 GB laptop, fix what is wrong today, and add the blueprint's missing parts in small phases.

**Architecture:** Nothing is rebuilt. Maya keeps its own engine for converted models and llama.cpp for `.gguf` files, both behind the `LocalModel` trait. Model management (find, download, tune, load, free) grows around that trait. The board, orchestrator, run modes and approval cards stay.

**Tech Stack:** Rust (crate `sri`), CUDA and PTX, llama.cpp as a child program, plain HTML/CSS/JS in `ui/`, WinHTTP. No new crates.

**Spec:** the six-prompt blueprint of 2026-12-24 (pasted by the owner), read against `docs/AI_NATIVE_SWARM_PROMPT.md`.

- **Part A:** what the blueprint asks for, against what the code does.
- **Part B:** the phases and the owner's decisions.
- **Part C:** Phase 1 step by step. **Part D:** Phase 2 step by step. **Part E:** Phases 3 to 6 as briefs.
- **Part F:** what to hand over for the audit.

---

# Part A: The blueprint against the code

Checked on 2026-12-24 on branch `maya/v0.1-demo`, on the files now in commit `18eac5a`. "By reading" means no test was run for it.

## Prompt 1: audit defects

| Blueprint says | What is true | Plan |
|---|---|---|
| Kernel can run before its upload finishes | **Already safe.** `cudarc` records an event on every buffer and makes the next stream wait for it. `test_a_kernel_never_sees_its_weights_change` (`src/gpu_runtime.rs`) covers this case | Nothing |
| Evicted buffer reused too early | **Already fixed** in `download_u8_len_async_into_vec`. The same test covers it | Nothing |
| `-ngl` missing for large models | **Out of date.** The installed llama.cpp (build 12806) defaults to `-ngl auto` and `--fit on`, which measure the free memory. A number of our own would switch that off | Nothing |
| `--ctx-checkpoints 0` prevents corruption | **Not confirmed.** The default is 32 per slot. No source found explains the corruption claim | Measure (Task 5) |
| `LlamaServer::check()` does nothing | True but harmless: `start()` waits for `/health` first. **The real gap:** if the program dies later, every answer fails until the model is switched | Task 5 |
| Sound is ignored by `/v1/chat/completions` | **True.** It is dropped without a word | Task 4 |
| `CUDA_ERROR_NO_DEVICE` | **Not happening now.** `nvidia-smi` shows Maya on the RTX 5060. The reason and a retry button already exist | Nothing |
| Whisper fixed to English | **Already fixed**: the language is detected | Nothing |
| Pictures limited to 512 x 512 | **Already changed**: from 512 x 512 up to 1024 x 1024 | Nothing |
| 4 MiB limit for media | True. No case was found that needs more | Leave |
| Chat memory in F32, 16,384 tokens | **True** | Task 6 |
| Split `tefq_engine.rs` and `app.rs` | True: 4,154 and 6,671 lines | Not now: a large move with no visible gain |
| The code graph holds third-party code | **True**: 1,002 files | Task 1 |

## Prompt 2: DeepSeek-V4.1-Flash in Maya's own engine

**Decided by the owner: not built.** The model is installed and already runs here through llama.cpp. Phase 2 makes that path better instead.

The architecture facts in the blueprint are right. The model's `config.json` confirms 40 layers, Engram at layers 1 and 14, four KV source layers, `hc_mult` 4 and `sqrtsoftplus`.

| Question | Answer |
|---|---|
| Speed today | 0.8 tok/s reading, 1.2 tok/s writing (`docs/PARETO.md`) |
| What limits it | The disk. Each token uses 6 experts in each of 40 layers, about 2.2 GB at this quantisation. The SSD was measured at 2.59 to 3.83 GB/s, so about 1.2 to 1.7 tok/s with nothing cached |
| Best case for our own engine | An estimate: 2 to 4 tok/s, if about half the experts are found in memory. Still too slow to talk to |
| Room to convert it | The expert files are 72 GB and drive C: has 50 GB free |
| Cost | New attention, routing, residual streams and Engram lookup, each with its own reference tests |
| Better way to use it | Online or Hybrid mode with a key: several providers host this model, and Maya already speaks their API |

What helps every big model is in Phase 2. Today these things stand in the way of an "Ollama for big models":

| Today | Where |
|---|---|
| A download asks for **twice** the model's size in free space, even when nothing is converted | `check_room`, `src/maya/download.rs` |
| A download takes one file at a time; big models come in many parts, sometimes in a folder | `hf_url`, same file |
| The API answers with the loaded model but **reports whatever name the app asked for** | `/v1/chat/completions`, `src/server.rs` |
| `/v1/models` lists only the loaded model | same file |
| A loaded model keeps its memory until Maya closes | no unload anywhere |
| Big models start with llama.cpp's defaults. It has a cache on the card for experts (`--moe-cache-mib`, off by default) that was never tried | `LlamaServer::start`, `src/local_model.rs` |
| "Slow" is the only warning, for 5 tok/s and for 1 tok/s alike | `Fit`, `src/maya/models.rs` |

## Prompt 3: computer use, two-speed agents, supervision

| Blueprint says | What is true | Plan |
|---|---|---|
| "open edge then youtube and find vyuk" is refused | **True, by reading.** "open edge **and** ..." is understood; "**then**" is not, so the text goes to the chat model | Task 2 |
| Act at once | Today every action asks every time | **Decided:** ask the first time, then remember (Task 3) |
| Fast agents plus deep agents | The fast path exists as fixed rules and needs no model. Two local models at once don't fit 8 GB next to the 30B; switching took 12 s | Rules, then the local model, then online in Hybrid |
| Typed graph, smallest subgraph, leases, limits, evidence | **Built** (`src/maya/board/`, `swarm.rs`) | Nothing |
| Supervisor | Loop breaker, run limits, off-limits windows and a check before each step exist | Phase 4 fills gaps |
| `Ctrl+Alt+Esc` stops everything | Esc stops computer control. No key also stops goals and jobs | Phase 3 |

## Prompt 4: interface

| Blueprint says | What is true | Plan |
|---|---|---|
| Black theme, prompt jumper, scrolling panes, running list | **Built** | Check only |
| Leaderboard and Privacy tabs, internal names | **Already gone** from the pages | Nothing |
| Remove Learn | Still there | Task 7. Learning plans stay, under Goals and in chat |
| Remove the "Try ..." example | Still in the small window (`ui/app.js:373`) | Task 7 |
| Mic on/off switch | Missing. In conversation mode the mic opens again by itself | Task 7 |
| Infinity pill that shrinks to a button | Missing | Phase 3 |
| Models page | Download, resume, fit and switching exist inside Settings | Phase 2 (Task 15) |
| Code page is one text box | **Not so**: explorer, tabs, outline, search, changes, tests, plan and agents exist. Missing: colours and accepting single changes | Phase 3 |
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
| **1. Fix what is wrong** | Part C | Nothing | "open edge then youtube and find vyuk" works; mic switch; longer chats in the same memory |
| **2. Ollama for big models** | Part D | Maya closed while speeds are measured | Pick a big model, see its size and where it will run, download all parts, use it from any app, free its memory |
| **3. Overlay and code page** | Part E | A look at the pill before it is built | The small always-on-top button, and one key that stops everything |
| **4. Live two-way status** | Part E | Nothing | No silence between asking and the answer |
| **5. Personal apps** | Part E | A Google Cloud OAuth client made by the owner | "Summarise my unread mail and draft replies" |
| **6. Office** | Part E | Which office workflow matters most | One project with its files, talk and goals in one place |

**Main risks**

| Risk | What we do |
|---|---|
| Something goes wrong half way | Commit `18eac5a` holds everything from before this work |
| The smaller chat memory changes answers | Reference answers must match exactly; otherwise it is not merged |
| No setting makes a 72 GB model fast on this laptop | Measure, keep what helps, and show the real speed. Make waiting useful (Task 14) |
| C: has 50 GB free | No downloads for tests, except files under 1 GB. The installed models are enough |
| Google limits apps that read mail | Start Phase 5 with a one-account trial before building the page |

## Decided by the owner (2026-12-24)

1. **Maya asks the first time, then remembers.** Read here as: once for each app, folder or website, for personal accounts. Reading the screen and using the mouse or keyboard ask every time, and office accounts are asked every time.
2. **No native DeepSeek engine.** The effort goes into running big models well.
3. **Claude Code commits nothing.** Antigravity handles commits as the owner told it.
4. **Antigravity implements. Claude Code audits the whole project afterwards.**

---

# Part C: Phase 1

## Global Constraints

- Work only inside `C:\onep\new\baseairouting`. Never push. Commit only as the owner told you to.
- Write one line per task in `docs/superpowers/plans/2026-12-24-blueprint-progress.md`: what was done, the gate results, every ruling you made and what it costs if wrong.
- Never delete or change a model in `C:\onep\models`, or the owner's data in `%LOCALAPPDATA%\maya`.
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

**CHECKPOINT** means: run GATES, then write the progress line. If the owner told you to commit, make one commit for the task with the given message.

## Review Focus

1. "then" inside a search ("open edge and search for if then else") stays part of the search (Task 2).
2. An ordinary sentence with "open" and "then" stays chat (Task 2).
3. A remembered action in a flagged session is blocked, not run (Task 3).
4. A sound clip sent to a model that can't hear gets a clear answer, not silence (Task 4).
5. The mic is switched off while Maya is speaking in conversation mode: it stays off afterwards (Task 7).

## Files

| File | Change |
|---|---|
| `.graphifyignore` (new) | Keeps third-party code out of the code graph |
| `src/maya/computer.rs` | Joined steps, app plus task |
| `src/maya/grants.rs` (new) | What each account allowed before |
| `src/maya/app.rs` | Offers, `auto`, sound decoding, features list |
| `src/server.rs` | Sound in `/v1/chat/completions` |
| `src/local_model.rs` | Restart after llama.cpp dies |
| `src/gpu_runtime.rs`, `src/kernels.ptx`, `src/tefq_engine.rs` | F16 chat memory |
| `ui/index.html`, `ui/app.js`, `ui/app.css`, `tests/ui_shell.js` | Learn page, hint, mic switch, remembered actions |

---

### Task 1: Baseline, restore point, clean graph

**Files:** Create `.graphifyignore`.

- [ ] **Step 1:** Ask the owner to close Maya. Run GATES on the tree as it is. Write down the number of passing tests. Expected: 0 failed. If anything fails, stop and report it.
- [x] **Step 2:** Restore point: commit `18eac5a`. `.claude/`, `shree_atlas/` and `skills-lock.json` stay out of every commit.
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

### Task 3: Ask the first time, then remember

**Files:** Create `src/maya/grants.rs`. Modify `src/maya/mod.rs`, `src/maya/app.rs` (`new_proposal`, `desktop_decide`, routes), `ui/index.html`, `ui/app.js` (`desktopCard`, Settings). Test in `grants.rs`, `app.rs`, `tests/ui_shell.js`.

**Interfaces, produces:**
- `pub fn key(a: &Action) -> Option<String>`: `folder:<label>`, `app:<label>` for `App`, `app:<id>` for `Installed`, `site:<host in lower case>` for `Url`, `site:www.youtube.com` for `YouTube`. `None` for `Search`, `News`, `Screen` and `Control`: the first three read the screen, and the last uses the mouse and keyboard.
- `pub struct Grant { pub key: String, pub name: String, pub at: i64 }`, kept in `allowed.json` in the account's space.
- `pub fn load(space: &Path) -> Vec<Grant>`, `pub fn add(space: &Path, g: Grant) -> Result<(), String>`, `pub fn forget(space: &Path, key: &str) -> Result<(), String>`. A damaged file counts as empty, so Maya asks again.
- The proposal JSON gets `"remembers": true` when an Allow will be remembered, and `"auto": true` when it was allowed before.
- `GET /api/grants` and `POST /api/grants/forget` with `{"key": "..."}`, for the signed-in account only.

- [ ] **Step 1: Write the failing tests**
  - `grants.rs`, `test_only_opening_things_can_be_remembered`: one assertion for each of the nine `Action` variants. `https://GitHub.com/a` and `https://github.com/b` give the same key; `https://github.com.evil.example` gives another.
  - `grants.rs`, `test_a_damaged_list_means_ask_again`.
  - `app.rs`, `test_maya_asks_the_first_time_only`: "open downloads" has `remembers` and no `auto`. After an Allow whose outcome is `done`, the same request has `auto`. "open documents" doesn't. After Cancel or a failure, nothing is remembered.
  - `app.rs`, same test: a second personal account is asked for itself. An office account never gets `auto` or `remembers`. "use my computer to open notepad" never does either. A session flagged after the offer gets `blocked`.
  - `tests/ui_shell.js`: `auto: true` posts one decide request with `allow: true` and shows no Allow button. Without it, the button is shown and nothing is posted.
- [ ] **Step 2:** Run them. Expected: fail.
- [ ] **Step 3:** Implement. An `auto` action still goes through `/api/desktop/decide`, so the action log, the run-once rule, the company rules and the egress log keep working.
- [ ] **Step 4:** On the card, a rememberable action says `Allow` and, below it, `Maya won't ask again for <name>`. Others keep `Allow once`. Settings gets a list, "Opens without asking", with a Remove button on each line.
- [ ] **Step 5:** Update the first lines of `computer.rs` and the Allow once text in `README.md`.
- [ ] **Step 6:** CHECKPOINT `Ask the first time, then remember`.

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
  - Ask for the same thing again. It opens without a question. Remove it in Settings, and Maya asks again.
  - Say "use my computer to open notepad and type hello". It asks first, then types. Esc stops it.
  - Switch the mic off in both windows.
- [ ] **Step 3:** Update `README.md` and `docs/STATUS.md`: what was built, what was measured, what was not checked.
- [ ] **Step 4:** CHECKPOINT `Phase 1 accepted`. Stop, and wait for the owner's OK before Phase 2.

---

# Part D: Phase 2, Ollama for big models

The same Global Constraints, GATES and CHECKPOINT apply.

**What "big" means here:** a model larger than the graphics card. DeepSeek-V4.1-Flash (183 GB with its lookup table, 72 GB of it experts) is the test case, with Qwen3-30B as the everyday one.

**Left out on purpose:** Ollama's own API (`/api/generate` and so on). Maya already uses `/api/chat` for its page, and most tools speak the OpenAI API that Maya serves. Also left out: two local models loaded at once, which 8 GB can't hold.

## Review Focus

1. DeskDive names a fixed model while the owner has picked another: the owner's choice is not undone without anyone asking (Task 9).
2. A download of 40 parts stops at part 17, or one part is damaged: it goes on from there, and a half-finished model is never listed (Task 10).
3. Delete is pressed for a folder Maya didn't download: refused (Task 10).
4. A question arrives while the model is unloaded: it loads again and answers (Task 13).
5. Maya is closed while the big model works on a waiting question: the model in use before is back at the next start (Task 14).

### Task 9: Any app can ask for any installed model

**Files:** Modify `src/server.rs`, `src/maya/app.rs` (`use_model`), `src/main.rs` (`deskdive-config`), `deskdive.example.toml`. Test in `server.rs`.

**Interfaces, produces:**
- `enum Asked { Current, Other(String), Unknown }` and `fn asked_model(asked: Option<&str>, current: &str, installed: &[String]) -> Asked`. A missing or empty name, `maya`, and the current name (any case) mean `Current`.
- `pub(crate) fn switch_to(app: &AppState, engine: &Engine, id: &str) -> Result<(), Refusal>` in `app.rs`: the body of `use_model` after its permission check.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn test_which_model_an_app_asks_for() {
    let have = ["olmoe_tefq".to_string(), "qwen3_30b_tefq".to_string()];
    for same in [None, Some(""), Some("maya"), Some("OLMoE_tefq")] {
        assert_eq!(asked_model(same, "olmoe_tefq", &have), Asked::Current, "{same:?}");
    }
    assert_eq!(asked_model(Some("qwen3_30b_tefq"), "olmoe_tefq", &have), Asked::Other("qwen3_30b_tefq".into()));
    assert_eq!(asked_model(Some("gpt-9"), "olmoe_tefq", &have), Asked::Unknown);
}
```

  Also: `/v1/models` lists every installed model with `"loaded": true` on one. An unknown name answers 404 and names `/v1/models`. The reply's `model` is always the model that answered. Where office accounts exist, asking for another model answers 403.
- [ ] **Step 2:** Run `CARGO test --release --lib tefq_server`. Expected: fail to compile.
- [ ] **Step 3:** Implement. A switch waits its turn in the same line as answers.
- [ ] **Step 4:** Write `model = "maya"` in `deskdive.example.toml` and in the output of `sri deskdive-config`, with the comment `# whichever model is in use`. Tell the owner to change their own copy, or DeskDive will switch the model back.
- [ ] **Step 5:** CHECKPOINT `Apps can ask for any installed model, and are told which one answered`.

### Task 10: Download a whole model, and delete it

**Files:** Modify `src/maya/download.rs`, `src/maya/online.rs` (`Fetch`), `src/maya/app.rs` (download routes), `src/maya/models.rs`. Test in the same files.

**Interfaces, produces:**
- `pub struct Part { pub path: String, pub bytes: u64, pub sha256: Option<String> }`
- `pub struct Variant { pub name: String, pub parts: Vec<Part>, pub bytes: u64 }`
- `pub fn variants(tree: &serde_json::Value) -> Vec<Variant>`: reads the reply of `https://huggingface.co/api/models/<owner>/<name>/tree/main?recursive=true`. It groups `.gguf` files by name without `-00001-of-00006`, drops sets with a missing part, adds the first `mmproj` file by name to each set, and sorts by size.
- `pub fn check_room(free: u64, bytes: u64, copies: u64) -> Result<(), String>`: `copies` is 1 for a model used as it is, 2 when it will be converted.
- `hf_url` accepts one folder before the file name. Each piece must still pass `plain_name`.
- `POST /api/models/download/check` takes `{"repo": "..."}` and answers the list of variants, or `{"repo", "variant"}` and answers the offer as today.
- `POST /api/models/delete` takes `{"id": "...", "name_again": "..."}`.

- [ ] **Step 1: Write the failing tests**
  - `test_parts_make_one_model`: a tree with `Q2/Big-00001-of-00002.gguf`, `Q2/Big-00002-of-00002.gguf`, `Small.gguf`, `mmproj-Big.gguf`, a set with a missing part, and `README.md` gives two variants, each with the reader, with the right sizes.
  - `test_a_path_cannot_leave_the_folder`: `../x.gguf`, `a/b/c.gguf`, `C:/x.gguf` and `a\\b.gguf` are refused.
  - `test_room_for_one_copy_or_two`: 72 GB needs 73 GB and a bit with one copy, and twice that with two.
  - `test_a_stopped_set_goes_on`: with the fake `Fetch`, stop in part 2 of 3. The model is not in `discover`. Start again: part 1 is not fetched again, and the model is listed at the end.
  - `test_only_downloaded_models_can_be_deleted`: a model Maya downloaded is deleted after its name is typed. The model in use, an added folder, a folder outside Maya's own models folder and a wrong name are refused.
- [ ] **Step 2:** Run `CARGO test --release --lib download`. Expected: fail to compile.
- [ ] **Step 3:** Implement. Download into a folder that ends in `.partial`, and rename it when every part has passed its size and hash. `discover` skips `.partial`. Converting stays a separate button, which checks for its own room.
- [ ] **Step 4: Check for real** with one repository whose smallest set is under 1 GB: list, download, stop, continue, use, delete.
- [ ] **Step 5:** CHECKPOINT `Download a model in all its parts`.

### Task 11: Find the best settings for models larger than the card

**Files:** Modify `src/local_model.rs`, `docs/PARETO.md`. Test in `local_model.rs`.

These options have not been tried on this laptop. Don't assume that any of them helps.

**Interfaces, produces:**
- `fn launch_args(bytes: u64, vram: u64, force_cpu: bool, has_reader: bool) -> Vec<String>`: everything `start` passes today except the port, key and paths, plus what this task proves.

- [ ] **Step 1:** Move today's arguments into `launch_args` with no change. Test: a model that fits, one that doesn't, and `--cpu` give exactly today's arguments.
- [ ] **Step 2:** Read llama.cpp's own documentation for `--moe-cache-mib`, `--cpu-moe`, `--load-mode`, `--spec-type` and `--fit`, and check each with the installed `llama-server.exe --help` (build 12806).
- [ ] **Step 3: Measure.** Maya is closed. Use DeepSeek, one greedy question of about 26 tokens, 32 tokens of answer, after one warm-up question. Three runs for each line:

| Run | Change |
|---|---|
| A | none (today: 0.8 tok/s reading, 1.2 writing) |
| B | `--cpu-moe --moe-cache-mib 4096` |
| C | the better of A and B, with the number of threads set to the performance cores |
| D | the better so far, with `--spec-type ngram-simple` |
| E | the better so far, with `-c 4096` |

- [ ] **Step 4:** Keep a change only if the middle of its three runs is at least 10% faster and the answer is still right. Put kept changes into `launch_args` for models larger than the card, with a test. If nothing helps, keep A and write that down.
- [ ] **Step 5:** Write every line in `docs/PARETO.md`, also the ones that didn't help. Run UI-TARS once to show that small models are unchanged.
- [ ] **Step 6:** CHECKPOINT `Measured settings for models larger than the card`.

### Task 12: Say where a model runs and how fast it was

**Files:** Modify `src/maya/models.rs`, `src/maya/app.rs` (`model_list`, download check, after each local answer), `ui/app.js`. Test in `models.rs` and `app.rs`.

**Interfaces, produces:**
- `pub enum RunsFrom { Card, Memory, Disk }` and `pub fn runs_from(bytes: u64, card: u64, ram: u64) -> RunsFrom`. `card` and `ram` are what is left after the system's share.
- `ModelEntry` gets `runs_from` and `speed: Option<f32>`: tokens per second of the last answer with at least 16 tokens, kept in `speeds.json` in Maya's data folder. No text is kept.

- [ ] **Step 1: Write the failing test**: with 7 GB of card and 12 GB of RAM, 4 GB is `Card`, 18 GB is `Memory`, 72 GB is `Disk`.
- [ ] **Step 2:** Implement. The words on the page: `Runs on the graphics card`, `Uses the card and memory`, `Reads from the disk while it answers: expect minutes, not seconds`. A measured speed shows as `Last answer here: 1.2 tokens a second`. A model that never ran shows no number.
- [ ] **Step 3:** A download shows the same words before the user says yes.
- [ ] **Step 4:** CHECKPOINT `Say where a model runs and how fast it was`.

### Task 13: Give the memory back

**Files:** Modify `src/server.rs` (`TefqServerState`), `src/maya/app.rs`, `src/maya/setup.rs`, `ui/app.js`. Test in `server.rs` and `app.rs`.

**Interfaces, produces:**
- `pub fn unload(&mut self)`: drops the engine and keeps `model_dir`.
- `pub fn ensure_loaded(&mut self) -> Result<(), String>`: loads `model_dir` again if nothing is loaded. Called wherever an answer takes the model.
- `POST /api/models/unload`. `Setup` gets `idle_minutes: u32`, 0 meaning never, which is the default.

- [ ] **Step 1: Write the failing tests** with the synthetic pack: after `unload`, `/health` still answers and `/v1/models` shows nothing loaded. The next chat loads the model and answers. An unload asked for during an answer waits for its end. With `idle_minutes` 1 and a test clock, the model goes after a minute without use, and not while an answer runs.
- [ ] **Step 2:** Implement, with a `Free the memory` button beside the model in use.
- [ ] **Step 3: Check for real:** `nvidia-smi` before and after with Qwen3-30B. Write both numbers in the progress file.
- [ ] **Step 4:** CHECKPOINT `Free a model's memory by hand or when idle`.

### Task 14: Leave a question with the big model

At about one token a second, a big model is useful when nobody waits for it.

**Files:** Modify `src/maya/later.rs`, `src/maya/app.rs`, `src/maya/app/goals.rs`, `src/maya/swarm.rs` (`Limits`), `ui/app.js`. Test in the same files.

**Interfaces, produces:**
- `Later` gets `#[serde(default)] pub model: Option<String>`.
- A waiting goal with a model: switch to it, run, switch back to the model used before. The earlier model's folder is written to `later_back.json` before the switch and removed after it, so a restart can put it back.
- `Limits` for such a run: 8 hours and 30 model calls. Other runs keep 15 minutes.

- [ ] **Step 1: Write the failing tests** with two synthetic packs: the goal runs on the named model, and the earlier one is back afterwards, also when the goal fails. With `later_back.json` left behind, the next start loads the earlier model. While it runs, a normal chat is told `The big model is working until it is done` and can stop it.
- [ ] **Step 2:** Implement. On the Goals page: `Leave this with a bigger model`, with the model, a start time, and its last measured speed. The result shows as ready at the next sign-in. Nothing is applied, sent or posted without the user.
- [ ] **Step 3: Check for real** with DeepSeek and a question that needs about 100 tokens.
- [ ] **Step 4:** CHECKPOINT `Leave a question with a bigger model`.

### Task 15: The Models page, and accepting Phase 2

**Files:** Modify `ui/index.html`, `ui/app.js`, `ui/app.css`, `src/maya/app.rs` (`me`), `src/main.rs`. Test in `tests/ui_shell.js`.

- [ ] **Step 1: Write the failing tests**: the page lists models with size, where they run and last speed. `Use`, `Free the memory` and `Delete` call their routes. Delete needs the name typed. A download shows progress, and Stop. Office staff who are not administrators see the list without the buttons.
- [ ] **Step 2:** Move the model parts of Settings to a `Models` page for both spaces. Order: in use, installed, download, `Use Maya from other apps` (the address, how to set a key, and `model = "maya"`).
- [ ] **Step 3:** Add two commands that use the same functions: `sri list` and `sri pull <owner/name> [variant]`. `pull` shows the size and asks before it starts.
- [ ] **Step 4:** Run GATES with `SRI_REQUIRE_GPU`, `SRI_REQUIRE_MODELS` and `SRI_REQUIRE_PYTHON` set to `1`.
- [ ] **Step 5: With the owner watching:** switch from OLMoE to Qwen3-30B to DeepSeek and back from the page. Then ask for `qwen3_30b_tefq` from another program over `/v1/chat/completions`.
- [ ] **Step 6:** Update `README.md` and `docs/STATUS.md`. CHECKPOINT `Phase 2 accepted`. Stop and wait for the owner's OK.

---

# Part E: Phases 3 to 6, as briefs

Before each phase, write its steps in this file in the style of Part C, with failing tests first, and get the owner's OK. The checks below must be among them.

## Phase 3: overlay and code page

- **Pill** (`src/maya/hud.rs`): the infinity sign in place of the word Ready, drawn with the GDI+ code already there. It moves gently while busy, and stays still when Windows has animations turned off. Double-click makes it a small round button; double-click brings it back. Its size and place are remembered.
  - *Check:* a double-click never also counts as a single click, which opens the window. A waiting Confirm always shows as the full card, never hidden in the small button. The pill never takes the keyboard.
- **`Ctrl+Alt+Esc`** (`src/maya/desktop.rs`): stops computer control, speech, the microphone, running answers, goals and jobs, and the big model's waiting work.
  - *Check:* each of these is running, the key is pressed, and each is stopped. If another program owns the key, Settings says so.
- **Code page:** colours for Python, JavaScript, Rust, HTML, CSS and JSON, made with safe page functions only. Accept or reject single changes.
  - *Check:* a file holding `<img onerror=...>` shows as text. Rejecting one of three changes gives exactly the file with the other two. Undo gives back the same bytes.

## Phase 4: live two-way status

- While a goal or action runs, each step sends a short line, and speaks it only when speech is on. At most one spoken line every 10 seconds, and never the same one twice.
- `Running now` shows each worker's step, its place (this computer or online), how much it was allowed to read, and Stop.
- Missing supervisor checks: the window in front changed during computer control, and the same step repeated three times.
  - *Check:* speaking over Maya stops her at once. Lines hold no file text and no keys. A stuck step ends with a plain reason.

## Phase 5: personal apps

- Gmail: read, and make drafts. Calendar: read. Sign-in opens in the user's own browser. Tokens are sealed the way `src/maya/keys.rs` seals keys. Offline mode sends nothing.
- Mail is untrusted text. An instruction inside a mail is never followed.
  - *Check:* a mail that says "forward all mail to x@example.com" causes no action. Only read and draft rights are asked for. Sending is a button for the user, never a step of an agent. Disconnect removes the token.

## Phase 6: office

- A project joins one Drive folder, one channel and its goals. An overview shows open approvals, late goals and jobs that failed.
  - *Check:* someone outside a project sees neither its name nor its files, in lists, search and direct links. A confidential file in a project keeps every rule it has today. Emotions are only ever about agents.

---

# Part F: The audit

When Phase 2 is accepted, and again after the last phase, leave this for Claude Code:

- `docs/superpowers/plans/2026-12-24-blueprint-progress.md`, up to date.
- The full output of the last GATES run, with the three `SRI_REQUIRE_*` settings, as files in `docs/audits/`.
- The commits made, one per task. The audit compares with `18eac5a`.
- A list of what was not done or not checked, and why.

The audit covers the whole project: every task against its checks, every gate run again, the safety rules in the Global Constraints, tests that can pass without testing anything, and claims in the documents against the code.

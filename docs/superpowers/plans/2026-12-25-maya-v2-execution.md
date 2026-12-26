# Maya v2 Execution Plan

> **For Antigravity agents:** do the tasks one at a time, in the order this file lists them (section 1, "Order"). Task numbers are names, not the order. Tick each `- [ ]` when its check has passed, not before. The prompts to start with are in [ANTIGRAVITY_MAYA_V2_PROMPT.md](../../ANTIGRAVITY_MAYA_V2_PROMPT.md).

**Goal:** Turn Maya into one tidy, fast and trustworthy desktop product: big files split, faster big models, one agent engine, one guarded way online, pictures and video that work, and a finished look.

**Architecture:** Nothing is rewritten from zero. `src/maya/app.rs` and `ui/app.js` are split without changing behaviour. The goal engine (`swarm::run` over `board/`, watched by `supervise.rs`) becomes the only engine for agent work. Everything that leaves the laptop needs a pass that only `gateway.rs` can make. Every speed idea is measured and is removed if it doesn't pay.

**Tech stack:** Rust 2021 (crate `sri`, workspace with `crates/sri-hal`), CUDA through `cudarc`, llama.cpp's `llama-server.exe`, plain HTML/CSS/JS built in with `include_str!`. No npm and no build step.

**Checked against:** commit `34be072` plus the owner's uncommitted changes, 25 Dec 2026. Line numbers are from that day: search by name, not by number.

---

## 1. Decisions

The owner can change a line here before the task that uses it starts.

| Topic | Setting |
|---|---|
| Order | 1. Milestone 1 (Tasks 1 to 5). 2. Pictures and video (Tasks 19, 20). 3. Milestone 3 (Tasks 13 to 18). 4. Milestone 4 (Tasks 21, 22). 5. Milestone 5 (Tasks 23 to 25). 6. Milestone 2, speed (Tasks 6 to 12), last. Stop for the owner after each step |
| Pictures, video and sound online | They stay on this computer, for every account. Office accounts: never online. Offline Lock on: never online. Personal accounts with the lock off, for media that isn't confidential, get two buttons: "Send this media online once" when no model on this computer can take the media or it is busy, and "Retry online once" under an answer a model here gave about media. Each press counts once and is never remembered |
| Who may switch Offline Lock off | The person who switched it on, or an administrator: on the page when signed in, or with `sri offline off` and their password. On a computer with no administrator: only the person who switched it on. Any account may, in the same two ways, only when there is no administrator and the lock file is damaged or that person's account is gone. Every switch on and off is written to an audit log |
| A password, token or key in a message going online | Nothing is sent. The page shows the exact text that would leave, with `SECRET_1`, … in it, and waits for "Send Redacted" or "Cancel". A key block without its closing line is blocked, with no button to send it. Every find is logged. A chat message with a secret doesn't flag the session. A goal that does it twice is paused |
| Left out | A fixed `-ngl`, chat memory read from disk 2 layers ahead, and inner looping (sections 5 and 6) |
| Commits | None, unless the owner says so in the chat. Never push |
| Free terminal for agents | No. A test runner with an output panel only (decided 24 Dec) |

## 2. Rules for every task

- Work only in `C:\onep\new\baseairouting`. No new crates, npm packages, models or tools. No downloads.
- The working tree holds the owner's uncommitted work, including the new file `src/maya/whisper.py`. Never run `git checkout`, `git restore`, `git reset`, `git stash` or `git clean`.
- Never weaken the page security policy (CSP), request limits, login limits, account separation, the code sandbox or the Drive path checks.
- No `eval` and no `new Function` in `ui/`. Text goes into the page with `textContent`.
- `Bhav`, `Neel`, `Vak`, `Neelvak`, `Shree` and `Graph1` never appear in the page or in a server reply.
- Old files must still load: goals, chats, `later.json`, `pending_approvals.json`. New fields get `#[serde(default)]`; board events are only ever added.
- `unwrap` and `expect` only in tests. Mark a known limit as `shortcut: <the limit>, <when to upgrade>`.
- Smallest complete change. Look for an existing helper first. Comments say why, not what.
- From `oil-ui`, read `SKILL.md` only. Run none of its scripts or update commands.
- Behaviour changes start with a failing test. Moves (Tasks 2 to 5, 13) need no new test, but every existing test must survive.
- Never run `cargo clean`: the builds to compare with are in `target/speed`.
- Don't stop programs you didn't start. If Maya is open, ask the owner to close it, because it locks `sri.exe`.
- Keep test data apart: use a temporary folder and test accounts, never the owner's `%LOCALAPPDATA%\Maya`.

## 3. Checks

**QUICK**, after every task (PowerShell, from the project folder):

```powershell
$env:SRI_REQUIRE_GPU='1'
cargo test --offline --workspace
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo clippy --offline --workspace --lib --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
Get-ChildItem ui\*.js | ForEach-Object { node --check $_.FullName; if (-not $?) { throw $_.Name } }
node tests/ui_shell.js
```

**FULL**, at the end of every step in section 1: QUICK, then

```powershell
$env:SRI_REQUIRE_MODELS='1'; $env:SRI_REQUIRE_PYTHON='1'
$env:SRI_PYTHON='C:\Users\Parth\AppData\Local\Python\bin\python.exe'
cargo test --release --offline --workspace
```

**SPEED**, when a task says so. Close other programs that use the graphics card first.

```powershell
python docs/superpowers/plans/2026-12-25-maya-v2-speed.py --model C:/onep/models/qwen3_30b_tefq --exe OLD.exe --exe target/release/sri.exe --rounds 3
```

For OLMoE add `--tokens 256`: its short answers are too quick to measure well. The number that decides is **tokens/s, all questions**. Before the first use, compare a build with a copy of itself: that difference is the noise, and a gain must be larger than it.

Copy the release build from before the task to `target/speed/before-task-N.exe` and use it as `OLD.exe`. That shows what one task did. What all of Milestone 2 did is measured against `target/speed/before-milestone-2.exe`, and what the whole project did against `target/speed/baseline.exe`. With three `--exe` the script prints three columns and no percentages.

**RESTORE POINT**, before every task. It saves your files under a private name and changes no branch:

```powershell
$env:GIT_INDEX_FILE = "$PWD\.git\restore-index"
git read-tree HEAD
git add -A -- src ui tests crates docs harness Cargo.toml Cargo.lock README.md
$t = git write-tree; $c = git commit-tree $t -p HEAD -m "Before task N"
Remove-Item Env:GIT_INDEX_FILE; Remove-Item .git\restore-index
git update-ref refs/restore/v2-task-N $c
```

At the end of a milestone make one more, named `refs/restore/v2-milestone-N-done` (after Task 20: `refs/restore/v2-pictures-done`). The reviewer compares the two. To look at an old version of a file: `git show refs/restore/v2-task-N:src/maya/app.rs`. Only the owner decides to put one back; the prompt "Safe restore" shows how.

**PROGRESS**, after every task: add one line to `docs/superpowers/plans/2026-12-25-maya-v2-progress.md`: task, what changed, test counts, numbers measured, decisions made and what they cost if wrong, what was not checked.

**Stop and report** when a check still fails after two different fixes, when the code doesn't match this plan, or when a step needs something these rules forbid. Never delete, skip or loosen a test to get past it.

## 4. Starting numbers

Checked on 25 Dec with the owner's uncommitted changes, debug build: 476 tests passed, 0 failed, 4 ignored (they need a live model or screen); both Clippy commands clean; `node tests/ui_shell.js` passed with 68 checks. The release build with `SRI_REQUIRE_MODELS` and `SRI_REQUIRE_PYTHON` (FULL) was not run that day, so Task 1 runs it.

| Model | First word, fresh start | First word, later | Tokens/s, questions 1 / 2 / 3 | Disk per token | Card peak |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 6.0 to 6.6 s | 0.6 to 0.9 s | 11 to 13 / 14 to 19 / 18 to 23 | 15 to 50 MB | 6.5 GB |
| OLMoE 1B-7B | 1.4 s | 0.1 s | 97 / 99 / 99 | 0 | 4.2 GB |

Two runs of the 30B and one of OLMoE, with a browser and an IDE open. The same build differed by up to 35% between the two runs, so never compare single runs: only runs taken in turns, as SPEED does. For the 30B, one token took 54 to 87 ms: experts 35 to 65, attention 15, disk 9 to 17 (partly at the same time). In a separate 48-token run, 38% of expert lookups were in RAM and had to be copied to the card.

## 5. Already true: don't build these again

- **Both CUDA races from the brief are closed.** `cudarc` waits on every buffer's events, and `gpu_runtime::tests::test_a_kernel_never_sees_its_weights_change` proves it on the card.
- **llama.cpp chooses `-ngl` itself** from the free card memory. A fixed `-ngl` would switch that off.
- 1.5 GB card and 4.4 GB RAM reserves, 4 KiB expert packs, sparse expert reads, F16 chat memory up to 32,768 tokens.
- File leases, `HumanEdit`, the exact-once record in `swarm::act`, 1 local plus 4 online steps side by side, stalled or repeated work stops.
- The folding ∞ sign, `Ctrl+Alt+Esc`, one microphone switch for all windows, Maya's windows hidden from screen pictures.
- No `Learn`, `Leaderboard` or `Privacy` tabs.
- `prefix_kv.rs`, `triage`, `ToolBypassRouter` and `SpectralRouter` were removed on 24 Dec. Don't bring them back; the tasks below build the behaviour.

## 6. Not built, and why

- **Chat memory read from disk 2 layers ahead:** Qwen3 and OLMoE read all of it for every token (about 3 GB at 32,768 tokens). Skipping parts changes answers. MLA and CSA2 need models trained for them.
- **A draft model or MTP head:** Qwen3-30B has no such head, and a draft model would take about 1 GB from the experts. Task 9 drafts without extra memory.
- **Inner looping:** Maya's engine runs no looped model. Task 12 only makes sure it is never offered.
- **8-bit chat memory:** helps only long chats and changes answers. Needs the owner's OK and its own plan.
- **Email, code pushing and deleting as goal tools:** they don't exist today. The safety rules in Task 17 cover any side effect added later.

## 7. Review focus

Most likely to hurt a person using Maya. The task in brackets owns the test.

1. One person signs out, another signs in: nothing of the first person's chat, files or goals is left in the page (Task 4).
2. Offline Lock is on and an account needs an emailed code to sign in: the person gets a clear way out, not an endless wait (Task 15).
3. Maya closes between "sending" and "sent": it is never sent a second time by itself (Task 17).
4. A picture is asked about while a goal is using the model: the goal keeps its model and the person is told why (Task 19).
5. A path with a space or a secret at the end of a line is hidden completely in the preview and in what is sent (Task 14).
6. A message holds a password: nothing leaves before "Send Redacted", and after "Cancel" the text is back in the box and nowhere else (Task 14).
7. Media was sent online once: the next message asks again, and an office account never gets either button, also not by calling the server directly (Task 16).
8. An agent keeps running into a password while nobody is there: the goal is paused after the second time and stays paused after a restart (Task 14).

---

# Step 1 (Milestone 1): Split the big files, same behaviour

### Task 1: Baseline
- [ ] Ask the owner to close Maya. Create the progress file. Make RESTORE POINT 1.
- [ ] Run QUICK, then FULL, and compare with section 4. If a number differs, write down why before going on.
- [ ] `cargo build --release --offline`, copy the result to `target/speed/baseline.exe`, run the speed script for both models with `--rounds 3`, and write the numbers down. This is the "before" column of the last report, and Milestone 2 at the very end still needs it: write the file's SHA-256 into PROGRESS too.
- [ ] Save the list of test names: `cargo test --offline --lib -p sri -- --list > target/tests-before.txt`

### Task 2: Split `src/maya/app.rs` (8,134 lines)
**Files:** modify `src/maya/app.rs`; create the files below in `src/maya/app/`, beside `goals.rs` and `connect.rs`. The `_routes` endings avoid clashes with `crate::maya::{models, desktop, drive}`.

| New file | Functions that move (the section comments in `app.rs` mark them) |
|---|---|
| `auth.rs` | sign in, accounts, password, email codes, passkeys, `me` |
| `chat.rs` | `ChatReq` to `seeing_model`, saved chats, `online_chat`, taste, voice and microphone routes, `scrub_preview` |
| `model_routes.rs` | models, setup, downloads, converting, run mode, keys, spending, `retry_gpu`, `hardware`, `EngineQueue` and `acquire_*` |
| `desktop_routes.rs` | proposals, screen looks, computer control, `DeskHost`, `hud_report`, action history |
| `drive_routes.rs` | drive and project routes, including the drive code now inside `handle`; profile and style scan |
| `office_routes.rs` | channels, rules, private terms, team status, approvals |
| `job_routes.rs` | jobs, dispatch, own agents (mostly removed in Task 13) |

`app.rs` keeps `AppState`, `Ctx`, `Refusal`, the HTTP helpers, `authorize` and the route table `handle`.

- [ ] Move one file at a time and run `cargo test --offline --lib -p sri` after each. Only visibility (`pub(super)`), `use` lines and `mod` lines may change.
- [ ] Each test moves with the code it tests. Shared test helpers go to `app/test_help.rs` (`#[cfg(test)]`).
- [ ] What `server.rs`, `main.rs` and `goals.rs` use keeps its path through `pub(crate) use`.
- [ ] Check: the last part of every test name in `target/tests-before.txt` still exists exactly as often, `app.rs` is under 1,500 lines, and no new file is over 1,800 lines with its tests.
- [ ] QUICK, PROGRESS.

### Task 3: Services and typed refusals
**Files:** `src/maya/app.rs`, `src/maya/app/*.rs`, `src/server.rs`, `src/main.rs`

**Produces:**
- `AppState { auth: Arc<AuthService>, voice: Arc<VoiceService>, models: Arc<ModelService>, goals: Arc<GoalService>, desktop: Arc<DesktopService>, … }`. Each holds the fields its file uses. Settings that `main.rs` fills in at start (`mail`, `omni_dir`, `node`, `harness`, `verified_emotions`, `local_files`, `origin`) stay on `AppState`.
- `pub(crate) enum Status { BadRequest, Unauthorized, Forbidden, NotFound, Conflict, TooLarge, UnsupportedMedia, TooManyRequests, Internal, BadGateway, Unavailable }` with `line(self) -> &'static str` giving today's exact text (`"404 Not Found"`)
- `pub(crate) struct Refusal { pub status: Status, pub body: Value }`
- `refuse(status: Status, msg: &str) -> Refusal`

- [ ] Test first: `test_every_status_has_its_http_line`.
- [ ] Add a missing status to the enum when the code uses one. Status codes and messages sent to the page stay the same, letter for letter.
- [ ] Don't change the order in which locks are taken.
- [ ] QUICK, PROGRESS.

### Task 4: Split `ui/app.js` (4,724 lines)
**Files:** modify `ui/index.html`, `ui/app.js`, `app.rs` (`handle`, `include_str!`), `tests/ui_shell.js`; create `ui/state.js`, `shell.js`, `chat.js`, `code.js`, `agents.js`, `models.js`, `drive.js`, `voice.js`, `hud.js`.

**Why it is delicate:** almost everything is inside `initShell()`, which runs again at sign-out so that nothing of the last person stays behind. That must remain true.

**Produces:**
- `state.js`: `export const S = { token, me, pendingUnsent, … }`, the helpers (`$`, `el`, `api`, `stream`, dialogs) and `export const bus = new EventTarget()`.
- Every other module: `export function mount(app)`. Its variables live inside `mount`, so each sign-in gets fresh ones. What others need goes on `app`, for example `app.sendChat = sendChat`.
- `shell.js`: `export function initShell()` builds `app = { bound: new AbortController() }` and mounts the modules. Listeners on `document`, `window` and `bus` use `{ signal: app.bound.signal }`.
- `app.js`: 3 to 20 lines that import `initShell` and call it. `index.html` loads it with `type="module"`.
- `bus` carries news several modules care about: `signed-in`, `mic`, `mode`, `lock`, `goal`. Direct calls go through `app`.

- [ ] Change the loader in `tests/ui_shell.js` first: it joins the real files in mount order, strips `import`/`export`, and gives each `mount` a test-only way in. `w.run(code, module)` names the module. All checks keep what they assert; only how they reach a name may change.
- [ ] Test first: `signing out leaves nothing of the last person`: sign in as A, add a chat message, an open file and a goal, sign out, sign in as B; none of A's text is in any element or variable, and old listeners don't fire.
- [ ] Move one module at a time in the order above and run `node tests/ui_shell.js` after each.
- [ ] Add a check that fails when a served `ui/*.js` file contains `eval(` or `new Function`.
- [ ] In a real browser: sign in, chat, Code, Drive, Models, Goals, Settings, sign out, and `?quick=1`. The console shows no error and no CSP message.
- [ ] QUICK, PROGRESS.

### Task 5: Private engines and no codenames
**Files:** `src/maya/mod.rs`, new `src/maya/services.rs`, new `src/maya/lab.rs`, `src/main.rs`, `src/server.rs`, `app/*.rs`, `tests/ui_shell.js`

**Produces:**
- `services::PolicyService` over `vak` and `neel`: `check(facts) -> Verdict`, `rules()`, `save_rules()`, `decisions(limit)`, `team_graph()`
- `services::PreferenceService` over `shree`, `mood` and `reputation`: `concepts()`, `steering_for(task)`, `note_result(…)`
- `lab::run(command: &str, args: &[String]) -> Option<Result<(), String>>`: the research commands now in `main.rs` (`shree`, `feel`, `code-team`, `review-bench`, `graph1-bench`, `graph1`, `evolve`). `main.rs` is another crate, so without this the modules can't be private.

- [ ] Make `neel`, `vak`, `shree`, `graph1::mood` and `graph1::reputation` `pub(crate)`. Routes use only the two services. No trait unless there are two implementations.
- [ ] Test first: `test_no_codename_reaches_the_user` calls every GET route as an office and as a personal account and searches the replies and all `ui/` files, ignoring case, for whole words `bhav|neel|vak|neelvak|shree|graph1`. Extend the existing `test_renamed_routes_and_replies_carry_no_internal_names`. Name real exceptions in the test (a user's own text, a file path in the project).
- [ ] FULL, PROGRESS. **STOP: report Milestone 1 and wait for the owner.**

---

# Step 2: Pictures and video in chat

### Task 19: Pictures and video in chat
**Files:** `ui/chat.js`, `ui/index.html`, `app/chat.rs`, `omni.rs`, `voice.rs`, `whisper.py`

**Why it fails today:** the owner's model (`qwen3_30b_tefq`) reads only text, so `me.pictures` is false: ＋ is hidden, and paste and drop do nothing without a word. `me.pictures` also stays old after a model change. Any video with sound fails on UI-TARS, because `look()` returns `NO_EARS`. A picture without text isn't sent. Third pictures and unreadable files vanish.

- [ ] Page tests first: ＋ is always there; paste and drop work in both windows for png, jpg, webp, mp4, webm and mov; each file shows a preview with type, size, progress and Remove; each refusal says which file and why; a picture without text is sent with "What is in this picture?"; removing during preparation cancels it.
- [ ] Server test first: with a text-only model, a picture borrows the smallest local model that can see (`seeing_model`, `switch_held`, as for screen looks), answers, and brings the first model back, also after an error or Stop. The reply names the model that looked.
- [ ] When borrowing isn't possible (a goal is running, not allowed, none installed), the message says exactly that, and the text and the pictures stay in the box.
- [ ] Sound with a model that can't hear: Whisper turns it into text with times, language found automatically. Without Whisper the video still works, and the answer starts with "I looked at the pictures; the sound was left out, because …".
- [ ] Video: up to 8 frames spread over the whole film, at most 768×768, with their times in the prompt. A film without a known length (some webm) is played to its end once to find it. Up to 10 minutes or 25 MiB; beyond that, say so.
- [ ] Nothing of a picture, video or sound is written to disk or a log. The one exception is Whisper's temporary file, which is deleted also after an error or Stop. Test it.
- [ ] Everything in this task stays on this computer. In Online mode a message with media says "Pictures, video and sound stay on this computer" and offers the button "Use the model on this computer" for this message. Test: the online transport stand-in is never called with media, for personal and office accounts.
- [ ] Don't build "Send this media online once" or "Retry online once" here: the gateway and the lock don't exist yet. Task 16 adds them. Keep the reason why no model here could answer as its own value (`no_model`, `busy`, `not_allowed`), because Task 16 needs it.
- [ ] Live, in a real browser with a test account: a photo, a screenshot with text, a 10-second mp4 with speech and a silent webm. Ask each picture on `ui-tars-1.5-7b-gguf` and on `qwen3.5-9b-gguf`. Write down answers, time and memory, and recommend the default.
- [ ] QUICK, PROGRESS.

### Task 20: The same for other apps (`/v1`)
**Files:** `src/server.rs`, new `src/maya/media.rs`

- [ ] `MEDIA_MAX_BODY_BYTES` becomes 25 MiB, but only when the request's headers carry a valid session or key, or no key is set and the caller is this computer. Check before reading the body. Others keep 1 MiB. At most 2 such requests at a time; a third gets 503. Change the text "exceeds 4 MiB limit".
- [ ] Tests first: a 20 MiB body without a valid key gets 401 with at most 1 MiB read; with a key it is read; 26 MiB gets 413; a slow sender is cut off after the present time limit.
- [ ] `image_url`, `input_audio` and `video_url` (data addresses only, never a web address) go through the same code as `/api/chat`. A model that can't see gets borrowed as in Task 19, or 400 with the reason. The silent `IMAGE_NOTE` and `AUDIO_NOTE` for the last message go away; for older messages they stay.
- [ ] `media::video_frames(bytes, python) -> Result<Vec<(f32, Vec<u8>)>, String>`: cv2 in a child process, memory and time limits like the sandbox, a temporary file with a random name that is always deleted. Test: no file is left after success, a broken file, a timeout and Stop.
- [ ] Decode limits before decoding: a picture may have at most 40 million pixels.
- [ ] Test: the same picture and the same video give the model the same frames through both routes.
- [ ] `/v1` never sends media online and never offers to, because nobody is there to press a button. When no model here can answer, it gives 400 with the reason, or 503 when the model is busy.
- [ ] FULL, PROGRESS, restore point `refs/restore/v2-pictures-done`. **STOP: report pictures and video and wait.**

---

# Step 3 (Milestone 3): One engine for agents, one way online

### Task 13: One spine
**Files:** move `graph1/graph.rs` types to `board/graph.rs`; move the loop (`run`, `begin`, `act`, `look`, `run_beside`, `finish`, `give_up`, `Places`, `Limits`, `Outcome`) from `swarm.rs` to `board/run.rs`; modify `recipes.rs`, `app/goals.rs`, `ui/agents.js`, `code.js`, `drive.js`, `lab.rs`. Remove `jobs.rs`, `app/job_routes.rs`, `graph1/run.rs`, `graph1/bench.rs`.

- [ ] First only move, with no change in behaviour. QUICK.
- [ ] Add recipes for the three job kinds: `agents`, `code_fix` (with `plan_only`) and `doc`. `recipes::picture` already covers most of `doc`. A code fix ends as "waits for Apply", as today. `code_team::run_code_team` stays a worker, because `harness/evolve.rs` uses it.
- [ ] Office approvals stay: the same pages, the same limits (5 per person, 50 in all), and an old `pending_approvals.json` still loads.
- [ ] `jobs.rs` also holds `classify`, `time_budget` and `parse_playlist`. They stay, in new `src/maya/dispatch.rs`.
- [ ] Tests first: a code fix survives closing Maya and goes on where it was; each of the three kinds gives the page what it needs; Stop ends each within 1 s.
- [ ] Port every test of the removed files whose promise still holds. List the others in PROGRESS with the reason.
- [ ] Computer control keeps its own observe-act-check loop, but each task writes a worker record and its actions to a board and holds one `desk` lease. Test: a second computer task is refused while one runs, and the lease ends with the task, also after Stop.
- [ ] `harness/evolve.rs` stays a command run by hand. Test: nothing in the running app can start it or change a model file.
- [ ] QUICK, PROGRESS.

### Task 14: One gateway
**Files:** `src/maya/gateway.rs`, `online.rs`, `scrub.rs`, `board/extract.rs`, `app/goals.rs`, `app/chat.rs`, `download.rs`

**Produces:**
```rust
pub struct Caller { pub owner_user_id: String, pub workspace_kind: AccountKind, pub agent_id: String,
                    pub privacy_tier: PrivacyTier, pub token_budget: usize, pub online_allowed: bool }
pub enum PrivacyTier { Normal, StaysHere }
pub enum GatewayError { OfflineLocked, NotAllowed(String), Confidential(String), OverBudget { asked: usize, most: usize },
                        NeedsRedactionOk { preview: String, key: String }, UnclosedKey, Flagged(FlagReason), NotRecorded(String) }
/// Proof that the checks passed. Only `authorize` can make one.
pub struct Cleared { /* private: payload, map, node_ids, redacted_bytes */ }
/// `ok` is the key of the preview the user accepted with "Send Redacted", if any.
pub fn authorize(caller: &Caller, to: &Thinking, nodes: &[&ContextNode], payload: &str, terms: &[String], ok: Option<&str>) -> Result<Cleared, GatewayError>
```
- [ ] `online::send` and `ask_local`, and the path from `goals.rs` and `chat.rs` to the model on this computer, take a `Cleared` instead of text. For a model on this computer `authorize` checks budget and caller and changes no text.
- [ ] Order for anything leaving: lock, run mode, `online_allowed`, confidential or `StaysHere` nodes, budget, secrets (a key block without its end stops here), names and paths, size, "Send Redacted" if a secret was found, log. The log line is written before sending, as today.
- [ ] Tests first, confidential: a confidential node is refused here even when `extract` is bypassed; `Policy::AllowedProviders` and `ConfidentialProviders` are obeyed; a flagged session sends nothing.
- [ ] Tests first, `scrub`: `C:\Users\My Name\x.txt`, `"D:\a b\c d.pdf"`, `\\server\My Share\f.docx` and a path at the end of a sentence are hidden completely, and the words after them stay.
- [ ] Tests first, finding secrets: `scrub.rs` turns `password=hunter2`, `api_key: abc…`, `ghp_…`, `sk-…`, `AKIA…`, a bearer token and a whole private key block into `SECRET_1`, …. `Scrubbed` gains `secrets: usize` and `unclosed_key: bool`. Secrets are not in `map`, so an answer never gets one put back.
- [ ] Tests first, nothing by itself: with a secret found and no `ok`, `authorize` gives `NeedsRedactionOk` and the transport stand-in is never called. This holds for chat, goal steps and video searches. `preview` is byte for byte the text that would be sent.
- [ ] `key` stands for the preview, the person and the place it goes to. The server keeps it in the session, not in a file, for 10 minutes and one use. Tests: a changed message, another model, another person, a second use and an old key each give a new preview and send nothing.
- [ ] Chat page: a card shows the preview as plain text and the name of the provider, with **Send Redacted** and **Cancel**. Cancel puts the text back in the box. The message enters the history and saved chats only after it was sent (`online_chat` adds it before sending today). Page tests for both buttons, Escape as Cancel, and both windows.
- [ ] Goals: the step waits for the user with the same card, and steps that don't depend on it go on. Cancel ends that step with "Not sent: it held a password or key." A goal that runs while nobody is there waits; it never sends by itself.
- [ ] Tests first, twice in one goal: the second find pauses the whole goal. No new step starts, and online steps under way are dropped. The page says "Paused: this goal tried to send a password or key twice", with **Continue** and **Stop**. An unclosed key counts too. The same step with the same text counts once, however often its card is shown. The count is a board event, so it survives a restart. Only the user can continue, never `later.rs` or a restart, and the count then starts again at 0.
- [ ] A key block without its closing line gives `UnclosedKey`: "This looks like part of a private key, so it can't be sent. Remove it and try again." No preview and no way to send it. Test it with a made-up `ok` too.
- [ ] `gateway::check` runs again on the redacted text. A marker followed by `SECRET_n` passes (`password=SECRET_1`); a marker with any other value blocks the message like an unclosed key.
- [ ] A secret in a person's chat message doesn't flag the session, or "Send Redacted" could never work. In a goal it counts towards the pause above instead. Internal state and tool calls still flag the session.
- [ ] Every find is logged when it is found, also when the user then cancels, and for an unclosed key. Test: found, then cancelled, leaves one line. If it can't be logged, no preview is shown and nothing can be sent (`NotRecorded`).
- [ ] `EgressEntry` gains `redacted_bytes`, `secrets` (how many, and which kinds, such as "API key"), `verdict` (`sent`, `sent_after_review`, `waiting_for_review`, `blocked`) and `agent`, with defaults, so old logs load. The log never holds the secret or the preview.
- [ ] Test `test_only_the_gateway_reaches_the_internet`: outside `online.rs`, no source file uses `WinHttp`, `WinInet`, `TcpStream::connect`, `Invoke-WebRequest` or `curl`, except a named list: loopback in `local_model.rs`, sign-in mail in `otp.rs`, and tests.
- [ ] Pictures, video and sound still can't leave at all: `Cleared` holds text only. Task 16 adds the one exception, after the lock exists.
- [ ] QUICK, PROGRESS.

### Task 15: Offline Lock
**Files:** `gateway.rs`, `online.rs`, `otp.rs`, `computer.rs`, `app.rs`, `app/chat.rs`, `app/goals.rs`, `app/auth.rs`, `main.rs`, `ui/index.html`, `ui/hud.js`

**Produces:**
- `gateway::OfflineLock(Arc<AtomicBool>)`: `load(root)`, `is_on()`, `set(root, on, by)`. File `offline_lock.json` `{ on, by, at }`. A damaged file means on; a missing file means off.
- Who may unlock, in one function used by the page and the command: `may_unlock(lock, account, accounts) -> bool`. The person who locked: yes. An administrator: yes. Anyone else: only when no account on this computer is an administrator **and** the file is damaged or the account in `by` no longer exists.
- Audit log `offline_lock.jsonl` in Maya's data folder, one line for each switch: `{ unix_time, on, by, from }`, with `from` = `page` or `command`. `by` is the account id.
- `online::WinHttp { lock: OfflineLock }`. Not a global: tests run side by side.
- `POST /api/offline { on }`; `/api/me` has `offline: { on, by_me, may_unlock }`; `sri offline on|off|status`

- [ ] Test first: with the lock on, prompts, video searches, downloads, `sri pull`, opening a website, a web search and the sign-in mail are all refused before any address lookup. Check it with a transport that panics when it is used, and check the real `http::request` with an `https://` address. Servers on this computer still work.
- [ ] Test first: switching it on during an online answer frees the caller within 1 s, and nothing of that answer is used. `goals.rs::Watched` does this for goals; use it for chat too. A download stops and keeps its part file.
- [ ] Finished steps stay. Waiting steps go to "waits for the internet" (Task 17). Nothing is tried again while the lock is on.
- [ ] An account that needs an emailed code sees: "Offline Lock is on, so no code can be sent. The person who switched it on, or an administrator, can run `sri offline off` on this computer with their password, and then start Maya again."
- [ ] `sri offline off` asks for a name and password (`accounts::read_password`, `AccountStore::verify`), needs no emailed code, and follows the same rule as the page. On the page, whoever may not unlock gets 403.
- [ ] Tests first for `may_unlock`, by page and by command. Only personal accounts: the locker can, a second account can't, and it can once the locker's account is gone or the file is damaged. With an administrator: the locker and the administrator can, and with a damaged file only the administrator. A wrong password never can.
- [ ] Passkeys: every account has a password (`AccountStore::add` requires one, and a passkey is only added to an account that is signed in), so the command works for everybody. Whoever signs in with a passkey can also unlock on the page, because a passkey needs no internet. If the account also has emailed codes, the sign-in stops at the code, so that person uses the command and the password. Test: a passkey sign-in with the lock on, then unlock on the page. Keep it so: a test that an account can't be made without a password.
- [ ] Tests first, audit log: each switch on and off, by page and by command, adds exactly one line. If the line can't be written, switching off is refused; switching on still works, with an error in Maya's own log.
- [ ] Test first, media: with the lock on, nothing with a picture, video or sound reaches the transport, for personal and office accounts.
- [ ] A switch in the header of both windows. The existing live feed (`mic_live`) carries the state, so both change within 1 s.
- [ ] The page says it honestly: "Maya stays offline. Other programs, and websites already open, are not affected."
- [ ] QUICK, PROGRESS.

### Task 16: What a model can do, and what to do without it
**Files:** `models.rs`, `board/graph.rs`, `board/run.rs`, `recipes.rs`, `app/goals.rs`; for media also `gateway.rs`, `online.rs`, `keys.rs`, `app/chat.rs`, `ui/chat.js`

**Produces:**
- `ModelCapability { vision, video, hearing, tool_calling, reasoning: bool, max_context: usize }` and `models::capability(dir) -> ModelCapability`, from the model's files, not its name. Online models: what the user ticked when adding the key; unknown means no.
- `OfflinePolicy { RunLocal, QueueUntilOnline, DegradeWithNotice }` on `TaskNode`, `#[serde(default)]` = `RunLocal`
- `Places::choose` also takes `need: &ModelCapability` and never returns a model that lacks something needed.

- [ ] Tests first, one per policy, online place unreachable: `RunLocal` runs here and the step shows "Done on this computer"; `QueueUntilOnline` waits and the rest of the goal goes on; `DegradeWithNotice` gives a smaller result that starts by saying what is missing.
- [ ] Test first: a missing ability is named ("No model here can see pictures. Add UI-TARS on the Models page."). Search the code for "I cannot open" and "cannot see your screen" and make sure no such answer covers offline mode or a missing ability.
- [ ] **"Send this media online once"** (`gateway.rs`, `online.rs`, `app/chat.rs`, `ui/chat.js`). It needs Tasks 14, 15 and 19. The server decides, not the page: `/api/chat` answers with `media_online: { to, key }` only when the account is personal, the lock is off, the run mode allows online, no model on this computer can take the media (none can see or hear it, or it is busy), and the user has a key for a model ticked as able to.
- [ ] The button names what goes and where ("2 pictures go to <label>") and says "Maya can't hide names or passwords inside a picture or recording." One press sends this message only. `key` stands for the exact text, media, person and place, for 10 minutes and one use. No setting, no "always", nothing saved.
- [ ] `Cleared` can hold media only with that key. At most 2 pictures or 8 frames plus one sound clip, 4 MiB in all; the 32 KiB limit for text stays. The page sends pictures redrawn, as today, so a photo's place and camera data don't go along; the server refuses media with an EXIF block here. The log line has size and hash, never the media.
- [ ] If the text also holds a secret, "Send Redacted" is asked as well.
- [ ] Tests first: an office account and the lock each get 403 even with a made-up key; the next message, a retry and a second use ask again; no "Send this media online once" while a model here can answer; closing the message sends nothing; goals, agents, `/v1`, connected apps and Maya's own screen pictures never get either button and never send media; text or media marked confidential or `StaysHere` gets neither.
- [ ] **"Retry online once"** stands under an answer that a model on this computer gave about a picture, video or sound, for when it misread small text or a chart. Same conditions as above, except that a model here did answer. The answer's last event carries `media_online`, and the rules for the key, sizes, log and warning are the same.
- [ ] It sends the question and its media again, and nothing else: not the first answer, not earlier messages. The page keeps the media in memory only, so after a reload, a sign-out or in a saved chat the button is gone. The first answer stays, and the new one comes below it with the provider's name.
- [ ] Tests first, retry: only under answers about media from a model here, not under an online answer; none for office accounts, with the lock on or in Offline mode; switching the lock on removes a button already on the page, and the server refuses its key; two presses send once; a key that ran out sends nothing and gives a new button; an online error leaves the first answer in place.
- [ ] Quick steps (find, sort, short check) prefer the cheapest quick place, hard ones the strongest. Change place only after a timeout, 429 or 5xx. A 400 or 401 stops with its reason: give `ThinkError` a case for it.
- [ ] Office: steps that don't depend on each other alternate between the providers the administrator allowed. With one provider nothing changes. Test with 2 providers and 4 separate steps: 2 each, and the final step gets only the outputs it needs.
- [ ] QUICK, PROGRESS.

### Task 17: Carry on after the connection returns
**Files:** `later.rs`, `board/run.rs` (`act`, `key_of`), `tools.rs`, `app/goals.rs` (`run_due`), `ui/agents.js`

**Produces:** `Later.wait: Wait` with `Wait::At` (default) and `Wait::Online`; `Decision::NeedsReview`; `key_of(goal_id, step, tool, target, text)`.

- [ ] Reading steps without confidential text wait by themselves. Steps with a side effect always wait for the user.
- [ ] Only while something waits: try again when the lock goes off, then after 1, 5 and 15 minutes, then every 15. One goal per person at a time, oldest first.
- [ ] `Started` is written before the action, as today. After a crash or a lost connection, look first: a post by its key in the channel, a saved file by its hash. Found means `Done`. Not certain means `NeedsReview`, with the buttons "It happened" and "Do it again".
- [ ] Tests first: closed right after `Started` → the action's stand-in is called at most once in all; the connection drops after the server got it → `NeedsReview`, no second send; the same goal run twice → one post; an old board with old keys → asks once more instead of sending again; the wait survives a restart.
- [ ] Capability passes: extend `WorkerNode` with a random id and an end time per step instead of new signed tokens. Test: a finished step's worker can't use a tool any more.
- [ ] QUICK, PROGRESS.

### Task 18: See and steer it
**Files:** `ui/agents.js`, `ui/index.html`, `ui/app.css`, `app/goals.rs`

- [ ] The side panel groups work as **On this computer**, **Online**, **Waiting for the internet** and **Needs review**, with Pause, Cancel and Approve where they apply, in both windows.
- [ ] Page tests: each group shows its goals; Approve sends the key the user saw; a changed text can't be approved with the old key; the keyboard reaches every button and each has a name.
- [ ] A model on this computer and two online stand-ins work at the same time; with too little free memory a second local model isn't started and the page says why.
- [ ] FULL, PROGRESS. **STOP: report Milestone 3 and wait.**

---

# Step 4 (Milestone 4): Desktop and code

### Task 21: Desktop control on real apps
**Files:** `control.rs`, `computer.rs`, `app/desktop_routes.rs`, `ui/chat.js`

- [ ] **With the owner watching.** Try these and write down what happened: open Edge and YouTube; "open an email draft to me@example.com saying hi", then "send it"; a WhatsApp message to a contact the owner names, stopped at the approval; "what is on my screen?" with Maya in front; fold ∞ by double click and open it again; microphone off while speaking; `Ctrl+Alt+Esc` during typing.
- [ ] For each one that fails: a failing test with the recorded screen data, then the fix.
- [ ] The approval card has **Approve**, **Edit** and **Cancel**. Edit changes the exact words; the changed text needs a new Approve (`Gate` carries its key). Tests: Cancel leaves the draft and sends nothing; an old approval doesn't cover an edited text; the approval ends after its time.
- [ ] Never send a real message in a test. The owner presses the last button.
- [ ] Microphone test: switched off, the browser's tracks are stopped, a transcription under way is dropped, and Windows shows no microphone use.
- [ ] QUICK, PROGRESS.

### Task 22: Code page
**Files:** `ui/code.js`, `ui/app.css`, `project.rs`, `graph1/code_team.rs`, `app/drive_routes.rs`

- [ ] Tabs, file tree, outline, search and a diff exist. Add **Apply** and **Reject** for each changed part. Tests: applying part 2 of 3 changes only that part; a file changed since then is refused; Undo gives back the exact bytes.
- [ ] `project::RustChecks { cargo: PathBuf }`: `cargo test --offline` in the chosen folder. It runs the project's own code, so it has the same permission and first-time question as the Python tests, its own memory limit (4 GB) and 5 minutes. Tests: a failing test shows its name; Stop ends all child processes.
- [ ] Test runs show command, output and exit code in the bottom panel. No free typing of commands.
- [ ] The right panel shows the goal's agents, their steps, which files they hold, and test results, from the same data as Task 18.
- [ ] If the user edits a held file, the agent stops at once and starts again from the user's text (`HumanEdit`). Test it from the page's side.
- [ ] FULL, PROGRESS. **STOP: report Milestone 4 and wait.**

---

# Step 5 (Milestone 5): Finish and prove

### Task 23: Look and layout
**Files:** `ui/app.css`, `ui/index.html`, `ui/*.js`. First read `SKILL.md` in `.claude/skills/frontend-design`, `.claude/skills/design-taste-frontend` and `.claude/skills/oil-ui`. Only read: run no script from them.

- [ ] Colours as variables only: page `#000000`, raised panels `#0D1117`, text `#E6EDF3`, accent `#58A6FF`. Text contrast at least 4.5:1.
- [ ] The page itself never scrolls; each pane scrolls alone. Sidebar opens and closes with mouse and keyboard and is remembered.
- [ ] Step cards are in normal flow. Test in a real browser at 1280×720, 1920×1080, 440×620 (Ask Maya) and 200% zoom, with long names and 12 steps: no two cards overlap and nothing is cut off. Compare their rectangles in script, and look at the screenshots too.
- [ ] A 4,000-word answer arrives whole; reading up in the chat isn't pulled down; the jump marks for earlier prompts work.
- [ ] No sample data: every empty page says what it is for and offers one next step.
- [ ] Speed and quality in plain words: for each model "Fast, simple answers" or "Slower, better answers" with the measured speed on this computer.
- [ ] QUICK, PROGRESS.

### Task 24: Office files and sign-in
- [ ] Extend `test_step2_drive_permission_table_all_cells` with every way out of a confidential file: download, preview, raw, project, chat, goals, connected apps, `/v1` and online. All are refused for members; online is refused for administrators too, and so is all media online for every office account.
- [ ] Emailed codes and passkeys still work (existing tests), with the lock on and off.
- [ ] QUICK, PROGRESS.

### Task 25: Proof and report
This comes before the speed milestone, so the report is finished in two parts: here everything but speed, and in Task 12 the rest.

- [ ] FULL, then the speed script with 3 rounds: `target/speed/baseline.exe` against today's build, both models. Nothing so far should change speed. If "tokens/s, all questions" fell by more than 3% and more than the noise, find the cause first.
- [ ] Write `docs/MAYA_V2_REPORT.md`: before and after for every number in section 4, and what was not checked. Mark points (a) to (e) "open until Milestone 2".
- [ ] Name the test that proves each point of the brief, now (f) to (o) and in Task 12 (a) to (e):

| Point | Task |
|---|---|
| (a) no race while reading and evicting | 6 |
| (b) processor faster than copying for RAM experts | 8, or the numbers that say no |
| (c) checking drafts together reads less from disk, same text | 9 |
| (d) early fetching stops under 60% precision | 10 |
| (e) looping refused for normal models | 12 |
| (f) the lock blocks everything outgoing | 15 |
| (g) confidential refused in the gateway | 14 |
| (h) nothing sent twice | 17 |
| (i) pictures and video on both routes | 19, 20 |
| (j) screen pictures without Maya's window, actions wait for OK | 21 |
| (k) no codenames, no overlapping cards | 5, 23 |
| (l) a secret never leaves without "Send Redacted"; an unclosed key block never leaves | 14 |
| (m) media online only once, by a press on one of the two buttons, never for office accounts or with the lock on | 15, 16 |
| (n) every lock and unlock is in the audit log, and only the right person can unlock | 15 |
| (o) a goal is paused after the second secret | 14 |

- [ ] Update `README.md` and `docs/STATUS.md`. List old plans in the main folder, `target/release/sri*.exe` leftovers and original model downloads that may be unneeded, with sizes. **Delete nothing.**
- [ ] PROGRESS. **STOP: report Milestone 5 and wait.**

---

# Step 6 (Milestone 2): A faster engine, or no change

This comes last, on the finished product. Do this before Task 6:

- [ ] `cargo build --release --offline`, copy the result to `target/speed/before-milestone-2.exe` and write its SHA-256 into PROGRESS. This file is never replaced during the milestone.
- [ ] Check that `target/speed/baseline.exe` still has the SHA-256 written down in Task 1. If it is gone or different, stop and report.
- [ ] Run the speed script with 3 rounds, `baseline.exe` against `before-milestone-2.exe`, both models, and write the numbers down. The difference belongs to Milestones 1, 3, 4, 5 and the pictures, not to this one.

**The keep rule for Tasks 8 to 11.** Run SPEED with 3 rounds against the build before the task. Keep the change only if "tokens/s, all questions" of the 30B (for Task 11: the first word after a fresh start) improves by at least 10% and by more than the noise, `same text every time: True` is printed, OLMoE is not more than 3% slower, and neither memory peak grows by more than 200 MB. Otherwise take the code out again and write the numbers in `docs/PARETO.md`. A removed idea with numbers is a finished task.

### Task 6: Prove there are no races, and say why the card is missing
**Files:** `src/tefq_store.rs` (tests), `src/tefq_engine.rs` (`gpu_hint` callers), `src/maya/log.rs`

- [ ] Test: `test_evicting_and_refilling_while_kernels_run_keeps_every_expert_whole`. A store that holds 2 experts on the card, 200 rounds over 6 experts with known bytes, a long kernel queued before each eviction (see `keep_busy` in `gpu_runtime.rs`). Every result equals the processor's. It must pass on today's code. If it fails, that is a real bug: stop and report.
- [ ] When the card can't be used, write one log line: the CUDA error, the driver version, whether `nvcuda.dll` loads, and whether the laptop is on battery. The page keeps its present wording.
- [ ] QUICK, PROGRESS.

### Task 7: llama.cpp start and health
**Files:** `src/local_model.rs`

- [ ] Test first: `launch_args(...)` holds `--fit-target 1536` when the card is used and never `-ngl`, except `-ngl 0` with `force_cpu`.
- [ ] Test first, with a small stand-in server: `check()` fails when `/health` isn't 200, when the program has ended, and when one token doesn't arrive within 120 s.
- [ ] `LlamaServer::check()`: `/health`, then one answer with `max_tokens = 1`. For a model that doesn't fit in card plus RAM, ask only `/health`, because one token can take minutes. Correct the comment that explains today's empty check.
- [ ] Measure UI-TARS before and after. If it is more than 5% slower, report it and ask the owner whether the larger reserve is worth it.
- [ ] QUICK, PROGRESS.

### Task 8: Run RAM experts on the processor
**Files:** `src/quant.rs`, `src/tefq_engine.rs` (`forward_step_gpu_prof`)

**Why:** a RAM expert is about 3 MB and is copied to the card for every use. The result it gives is 8 KB.

- [ ] Half of the 30B's experts store `W2` as Q6_K, which has only a slow kernel (`matvec_q6_k_scalar_range`). Test first, then add `matvec_q6_k_avx2_range` with the same signature shape as `matvec_q4_k_avx2_range`: equal to the scalar result within 1e-4 relative on random rows, including the first and last row.
- [ ] Timing test `#[ignore] live_warm_expert_processor_or_card`: one real expert, 200 times each way, median in µs: (a) copy to the card and run there, (b) run on the processor and send the result. Pin the workers with `core_affinity` to the ids in `HardwareProfile::p_core_physical_ids`; try 4, 6 and 8 threads.
- [ ] **Gate:** go on only if (b) takes at most 0.7 times (a). Otherwise write the numbers down and close the task.
- [ ] Build it in: read the expert input back once per layer, start the card's experts, run RAM experts on the pool meanwhile, upload the summed result once and add it. Reading a prompt (`prefill_gpu`) stays as it is.
- [ ] The text must match the old build. Rounding can differ between card and processor: if a greedy answer changes, report it as a failed keep rule. Don't loosen the check.
- [ ] Keep rule, QUICK, PROGRESS.

### Task 9: Draft from the text already there
**Files:** new `src/draft.rs`, `src/tefq_engine.rs` (`generate_tokens`, `prefill_gpu`)

**Produces:** `pub fn propose(tokens: &[u32], most: usize) -> &[u32]`: finds the last earlier place where the newest 3 tokens (else 2) occur and returns up to `most` tokens that followed.

- [ ] Tests first: a repeated phrase is proposed; no match gives an empty slice; never reads past the end; 1 or 2 tokens in all don't panic.
- [ ] `prefill_gpu` can return the logits of every token in the batch, not only the last. Test: they equal those of single steps.
- [ ] Check up to 4 drafted tokens in one batch. Accept each only if the normal choice (`sample_next_token` with the same random state) picks the same token; then cut the chat memory back to what was accepted. So the output equals normal decoding for every temperature.
- [ ] Depth goes to 1 when fewer than 40% of the last 32 drafted tokens were accepted, and back up after 64 normal tokens.
- [ ] Measure with the speed script and with one request to edit a 60-line function, where drafts help most. Keep it if the edit is at least 20% faster and the normal questions are not more than 3% slower. This replaces the 10% rule for this task.
- [ ] QUICK, PROGRESS.

### Task 10: Fetch the next layer's experts early
**Files:** `src/tefq_engine.rs`, `src/tefq_store.rs` (`prefetch_to_warm`)

- [ ] Predict layer `l+1` by running its router on the state after layer `l`'s attention. When the gap between the K-th and the next expert is under 0.08, predict that one too. The prediction only places experts; the model's own router always decides which run.
- [ ] Tests first: a wrong prediction changes no output; precision is counted as "predicted and used" over "predicted"; under 60% over the last 512 predictions switches it off for 2,048 tokens.
- [ ] Disk time is at most 10 to 20% of a token, so this may well fail the keep rule. That is fine.
- [ ] Keep rule, QUICK, PROGRESS.

### Task 11: Keep the fixed start of the prompt across restarts
**Files:** `src/tefq_engine.rs`, new `src/kv_file.rs`

- [ ] Only the fixed part that is the same for everybody (`IDENTITY`) may be saved. Never a user's text, name, taste or chat.
- [ ] File `prompt_memory.bin` in the model folder: format number, hash of `manifest.json`, the token ids, the F16 rows, a checksum. Written to a temporary file, then renamed.
- [ ] Tests first: a damaged, shortened or foreign file is ignored and removed, not an error; the answer is the same with and without the file; a changed `IDENTITY` makes it invalid.
- [ ] Keep rule (first word after a fresh start), QUICK, PROGRESS.

### Task 12: Looping only for looped models
**Files:** `src/inspect.rs`, `src/budget.rs` (plan `tefq_looped_moe_bsm`), `src/maya/models.rs`

**Produces:** `inspect::loops_by_design(meta) -> bool`, from metadata that says so, never from the file name.

- [ ] `tests/budget_and_ap_enforcement.rs` checks the looped plan today: give its model the looped metadata where the test is about that plan.
- [ ] Tests first: for Qwen3, OLMoE and a file without the metadata, the planner lists the looped plan under `rejected` with a plain reason. A looped model gets it only if it fits in card plus RAM.
- [ ] Remove the special filter in `models.rs` that hides this plan today.
- [ ] FULL, then the speed script with 3 rounds and three `--exe`: `target/speed/baseline.exe`, `target/speed/before-milestone-2.exe` and the final build, both models. Update `docs/PARETO.md`.
- [ ] Finish `docs/MAYA_V2_REPORT.md`: the numbers of all three builds, with the gain of Milestone 2 and the change from everything before it as two separate columns, points (a) to (e), and each idea of this milestone with kept or removed and why. Update `README.md` and `docs/STATUS.md` if a kept idea changes what they say.
- [ ] PROGRESS. **STOP: the owner reviews.** Claude Code then audits the whole change against this file.

---

## 8. Afterwards

In this order, each with its own plan: a test on a second Windows computer; a signed installer; follow-up questions about an earlier picture; longer videos split where the scene changes; choosing online models by measured results.

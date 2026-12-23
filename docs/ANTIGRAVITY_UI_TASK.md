# Task for Antigravity: secure Maya, then rebuild its interface

You are working in `c:\onep\new\baseairouting`, a Rust crate named `sri`. The product is **Maya**: a local AI app for office and personal use. This file is the whole brief. Line numbers refer to commit `a67abea`, so find the function by name if a line has moved.

**Do the steps in order. Stop after each step, report, and wait for the owner's OK before the next one.** Step 0 is security and comes before any visual work.

## 1. Rules

1. **Install nothing without asking the owner.** This covers models, crates, npm packages, fonts and tools. React, Tailwind, Tauri and any HTTPS client are not approved.
2. Do not push. Do not commit secrets, `.env` files or model files (`*.gguf`, `*.tefq`, `*.safetensors`).
3. Leave `shree_atlas/`, `.claude/` and `skills-lock.json` alone. Stop only processes you started. Other Python jobs on this machine belong to another project.
4. Never weaken an existing check: the strict content security policy, request size limits, login rate limit, account isolation, Python sandbox, or "Allow once" for desktop actions.
5. Mood data stays on the laptop and in memory. Never log it, save it or send it out.
6. Never send tool schemas, routing weights or internal agent data to the browser.
7. Internal names must never reach the user: Bhav, Neel, Vak, Shree, Indra, Varuna, Graph1.
8. Never show a feature that does not work. Leave it out until it is real. No sample data, fake files or demo text.
9. Keep changes small and reuse existing helpers. Comment only the why. Mark a known limit as `shortcut: <limit>, <when to upgrade>`.
10. Design guidance is in `.claude/skills/frontend-design`, `design-taste-frontend` and `oil-ui`. **Read only each `SKILL.md`. Run no script, hook, update check or API call from those folders.** This brief wins where they disagree.
11. Do not delete or change anything in the owner's real data folder, `%LOCALAPPDATA%\maya`.

## 2. How the app is built

| Part | Where |
|---|---|
| Interface | `ui/index.html`, `ui/app.js`, `ui/app.css`. Plain files with no build step, compiled in with `include_str!`, so rebuild to see a change. |
| HTTP server | `src/server.rs` (1 MiB request limit) |
| Routes and permissions | `src/maya/app.rs`, function `handle` |
| Files and confidential marks | `src/maya/drive.rs` |
| Accounts, email codes | `src/maya/accounts.rs`, `src/maya/otp.rs` |
| Background jobs | `src/maya/jobs.rs` |
| Desktop actions | `src/maya/computer.rs` |
| Team chat, rules, team status | `src/maya/hub.rs`, `vak.rs`, `neel.rs` |

- One account has one type, office or personal. The server enforces it.
- There is one local model on one GPU, so agents take turns. Never claim they run at the same time.
- Chat history lives in the server session and is lost on restart.

### Build and test (PowerShell; cargo is not on PATH)

```powershell
$r='c:\onep\new\baseairouting'; $env:CARGO_HOME="$r\.cargo"; $env:RUSTUP_HOME="$r\.rustup"
$env:PATH="$r\.cargo\bin;$r\.toolchain\winlibs\mingw64\bin;$env:PATH"; Set-Location $r
$env:SRI_PYTHON='<full path to python.exe>'
$cargo="$r\.cargo\bin\cargo.exe"
& $cargo test --release --offline --lib
& $cargo clippy --workspace --all-targets --offline -- -D warnings
& $cargo clippy --workspace --lib --bin sri --offline -- -D clippy::unwrap_used -D clippy::expect_used
& $cargo build --release --offline
```

Baseline: 237 library tests pass (measured at `4f08028`; `a67abea` changed only the interface). Stop your own running `sri.exe` before building, because Windows locks the file.

### Run a test copy that never touches real data

```powershell
$env:LOCALAPPDATA="$env:TEMP\maya-test"
.\target\release\sri.exe user add --kind office --name emp            # asks for a password
.\target\release\sri.exe user add --kind office --name boss --admin
.\target\release\sri.exe user add --kind personal --name p1
.\target\release\sri.exe serve --ui --port 11436 --model C:\onep\models\olmoe_tefq --shree C:\onep\models\olmoe_tefq\shree_profile_v3.json
```

Use a new terminal for this, since it changes `LOCALAPPDATA`. If replies are very slow, check `nvidia-smi`: another program may be using the GPU.

---

## 3. Step 0: close the security holes

Items 1 to 6 and 8 were reproduced by running the code. Item 7 was found by reading it. For each one, **write the failing test first**, then fix it. Use the helpers already in the `app.rs` tests (`app`, `call`, `sign_in`). `test_team_files_confidential_until_admin_says_otherwise` is the pattern to copy.

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | Through Code, "Folder on this computer", any user can open Maya's own data folder. An employee read and edited a confidential file. A personal user read an office file and `accounts.json` with its password hashes. | `project_base` in `app.rs` accepts any folder | Compare canonical paths. Refuse a folder that is inside `app.root`, equals it, or contains it. Message: "Choose a more specific folder. Maya's own data can't be opened here." |
| 2 | The coding style scan takes a folder path too | `scan_style` in `app.rs` calls `style::collect_sources` directly | Use the same shared check as item 1 |
| 3 | `shared/SECRET.txt` bypasses the mark on `shared/secret.txt`: download and edit both returned 200 | Marks are matched by exact text, but Windows ignores letter case | Build the key from the file's real (canonical) path relative to the drive, then lowercase it. This should also cover Windows short names such as `SECRET~1.TXT`. Treat existing marks the same way. If two marks collide, confidential wins. |
| 4 | An employee can upload a file named `.maya-meta.json` and unlock team files | `.maya-meta.json` and `.trash` are not reserved names | Refuse `.trash` and any name starting with `.maya-`, in any letter case, for every user-supplied path: list, read, upload, new folder, write, trash, flag |
| 5 | An employee can delete a confidential file by deleting the shareable folder around it | The trash route checks only the named item | For non-admins, refuse if anything inside is confidential. Message: "This folder holds confidential files. Ask an administrator to delete it." |
| 6 | Any employee can replace or empty the company rules | `vak_save` has no admin check | Admin only, 403 otherwise |
| 7 | Any employee can change the private terms list | `terms_save` has no admin check | Admin only, 403 otherwise. Hide the edit controls for non-admins. |
| 8 | Home reads the user's mood while "Read my mood" is off | `runCommand` in `ui/app.js` (line 531) always sends `bhav: true` | Send the real setting everywhere, including voice. It stays off by default. |

Check every caller of `project_base`: tree, file, locate, write and search.

**Done when**
- Items 1 to 7 each have a test that failed before the fix and passes now. Include `accounts.json`, a parent of the data folder, different letter case and a short name if the disk supports them.
- For item 8, the request sent from Home carries the user's setting.
- Ordinary project folders still open, admins can still do everything they could before, and all old tests pass.

**Known limit, do not hide it:** these rules apply inside Maya. Anyone using the same Windows login can open the data folder in File Explorer. Encryption would be a separate decision for the owner.

---

## 4. Step 1: design tokens, shell, scrolling and reliable chat

**Design idea: a black desk with one blue light.** Blue marks only the main action, keyboard focus and whatever is working right now.

### Tokens (replace every literal colour and one-off size in `app.css`)

| Token | Value | Use |
|---|---|---|
| `--bg` | `#000000` | Canvas, rail, chat, editor |
| `--surface-1` | `#0D1117` | Prompt bar, side panels |
| `--surface-2` | `#161B22` | Selected row, the user's messages, menus |
| `--surface-3` | `#21262D` | Hover on raised items, dialogs |
| `--line` / `--line-strong` | `#21262D` / `#30363D` | Dividers / input borders |
| `--ink` / `--muted` | `#E6EDF3` / `#8B949E` | Primary / secondary text |
| `--accent` | `#58A6FF` | Main action, focus, live |
| `--ok` / `--warn` / `--bad` | `#3FB950` / `#D29922` / `#F85149` | Passed / needs you / failed, always with a word |

- Type: Segoe UI Variable at 12, 14, 16, 20 and 28 px. Cascadia Code for code only.
- Spacing: 4, 8, 12, 16, 24, 32. Rows are 36 px, or 28 px in the file tree.
- Corners: 6 px for controls, 10 px for panels. Only Send and voice are round.
- Sentence case everywhere. Remove every `text-transform: uppercase`.
- Use dividers for lists, not cards. Motion is 120 to 160 ms, only when something opens or changes, and none under `prefers-reduced-motion`.
- Do not use `#6E7681` for text. It is too faint on selected rows.

Write these tokens, the scroll rule and the word list in section 8 into a new `DESIGN.md` at the repo root. If it and the code disagree later, raise the conflict; do not silently merge them.

### Shell

```
┌─ rail 252 ─────────┬─ stage ──────────────────────────────────────┐
│ ◆ Maya          ‹  │ Title                            Details  ⋯  │
│ Office ▾           ├──────────────────────────────────────────────┤
│ + New chat         │                                           ─  │
│                    │   Chat │ Files │ Canvas │ Code            ━  │
│ Files              │   (only this area scrolls)                ─  │
│ Chat               │                                           ↑  │
│ Code               │                                 prompt jumper│
│ Canvas             │                                              │
│ Team               │ ┌ Maya wants to open Downloads ────────────┐ │
│                    │ │ Expires in 52 s     Don't allow  Allow   │ │
│ Running now      2 │ └──────────────────────────────────────────┘ │
│ ● Coder 1   0:42 ■ │ ┌──────────────────────────────────────────┐ │
│ ○ Inspector  next  │ │ Ask Maya                    +   ◉   ↑/■  │ │
│                    │ └──────────────────────────────────────────┘ │
│ History            │                                              │
│ ● On this laptop   │                                              │
│ Name            ⚙  │                                              │
└────────────────────┴──────────────────────────────────────────────┘
```

This is the target after step 3. In step 1 build the frame and keep the current pages inside it. Leave out parts that do not exist yet, such as History.

- **Scrolling:** the shell is `height: 100dvh; overflow: hidden`. Each pane uses `min-height: 0; overflow: auto; overscroll-behavior: contain`. The page itself never scrolls. Today Drive scrolls the whole centre, and below 860 px the whole page scrolls because of the `max-width: 860px` block in `app.css`.
- **Composers** stay at the bottom of their pane. Today the Hub composer floats mid-page because `.msgs` is capped at `52vh`.
- **Sidebar:** one attribute, `data-rail="open|closed|overlay"`. Under 860 px it opens over the content. Set it before first paint from a small script file; the content policy blocks inline scripts. Keep Ctrl+B, the saved choice and the focus handling.

### Chat reliability (`sendChat`, `stream`, `poll`, `refreshJobs`, `newTask` in `app.js`)

- Clean up on every path, so Send always comes back. On a lost connection keep the partial reply and say "Connection lost. Your message is kept." with a Try again button. Treat a stream that ends without `done` the same way.
- While a reply runs, Send becomes **Stop**, using `AbortController`. Enter must not send a second message.
- `lock_engine` in `app.rs` waits for the model without a limit and never notices that the user left. Make the wait send regular updates and stop when the client is gone. `generate_streaming` in `src/tefq_engine.rs` also ignores a closed connection while it reads the prompt; add a check there.
- While waiting, show "Waiting, 1 ahead". After 20 seconds without progress, add "This is taking longer than usual. Another program may be using the GPU."
- **New chat** must clear the server history and mood state too. Add a small authenticated route, for example `POST /api/chat/reset`. Today it clears only the screen.
- `poll` and `refreshJobs` stop for good after one failed request. Retry with increasing delays, and show "Reconnecting".

**Done when**
- At 1440×900, 1280×760 and 820×900, on every page with long content, `document.documentElement.scrollHeight === innerHeight` and only the intended pane scrolls.
- The sidebar does not flicker on reload.
- Stop works during waiting, reading and writing. Killing the server mid-reply leaves chat usable after it restarts and the user signs in again.
- After New chat, the server sends none of the earlier messages to the model. Cover this with a test.

---

## 5. Step 2: login and files

### Login
1. Name and password, or passkey. Then one six-digit field that accepts paste, with the masked address and a resend timer.
2. First run, when no account exists: "Create the first account". Allow it only from this computer and only while the account list is empty, and check both on the server.
3. An expired session returns to login with "Your session ended. Sign in again."
4. Add change password in Settings. It requires the current password and ends that user's other sessions.
5. If an account needs an emailed code but Gmail is not configured, explain that and who can fix it. Never skip the code.

Gmail uses `SRI_SMTP_USER` and `SRI_SMTP_PASS`, which the owner sets. Never ask for them, print them or store them. Real delivery has not been tested yet; ask the owner to try it.

### File hub

```
┌ My files ───┬ Team folders / Plans      Search   New   Upload ┬ Preview ───┐
│ Team folders│ Name              Access        Changed   Size  │ budget.csv │
│ Trash       │ budget.csv        Confidential  Today     12 KB │ (view only)│
│             │ notes.md          Team          Mon        3 KB │ Ask Maya   │
└─────────────┴─────────────────────────────────────────────────┴────────────┘
```

Add rename, move, search, restore from trash, and preview for images and PDF. Marks must follow a file when it, or a folder above it, is renamed, moved or restored. Replace the browser's `prompt()`, `confirm()` and `alert()` boxes with in-app dialogs that trap focus and close with Escape. Uploads stop at 1 MB because of the server limit; ask the owner before raising it.

| Action | Not confidential | Confidential, employee | Confidential, admin |
|---|---|---|---|
| Preview | Yes | View only, with the viewer's name shown | Yes |
| Edit | Yes | No | Yes |
| Download | Yes | No | Yes, recorded |
| Open in Code | Yes | No | Yes |
| Rename or move | Yes | No | Yes |
| Delete | Yes | No, including its parent folder | Yes |

Today edit and download are blocked for admins too, so those two admin cells are a change. New team files stay confidential by default. Hide blocked actions, but always enforce them on the server. Do not claim that copying or screenshots are impossible.

**Done when** every cell in the table has a server test.

---

## 6. Step 3: office and personal work

**Navigation.** Office: Files, Chat, Code, Canvas, Team. Personal: Chat, Code, Learn, Files. Hub becomes Team. Agent team moves into Running now and Chat. Team & rules and My profile move to Settings. Personal Home merges into Chat.

**Office/Personal switcher.** It switches accounts by signing in to the other one. It must not be a toggle inside one login, because that would weaken the separation.

**Chat history.** Save it on this laptop inside the account's own folder, with open, rename and delete. Never save mood data with it. *This default came from the audit. Confirm it with the owner before building.*

**Canvas, for people who don't code.** Pick a file, then Chart, Table, Timeline or Flow diagram. The source stays on the left and the visual on the right. The model returns a small JSON description; check it on arrival and draw it with the app's own SVG code. Never insert model output as HTML. Chart numbers come from the file, not the model, and each visual links to the rows it used.

**Team.** Channels and projects on the left, messages in the middle, composer at the bottom. Add unread marks and mentions. A meeting summary is a message with Decisions, Actions (owner and date) and a link to the transcript. Never invent an owner or date; write "not stated".

**Company rules.** Replace "Edit rules (JSON)" with a form: title, when it applies, block or ask.

**Code**

```
┌ Files ──────┬ login.py ● ──────────────┬ Agents ────────────┐
│ ▾ src       │ 12 - if pw == saved:     │ ✓ Found the file   │
│   login.py  │ 12 + if check(pw, h):    │ ● Coder 1    0:42  │
│   users.py  │                          │ ○ Coder 2    next  │
│ ▸ tests     │      Discard   Apply     │ ○ Inspector        │
│             ├──────────────────────────┤                    │
│             │ Changes  Tests  Output   │ ┌────────────────┐ │
│             │ 6 passed, 1 failed       │ │ Describe a bug │ │
│             │ ✗ test_empty_password    │ └────────────────┘ │
└─────────────┴──────────────────────────┴────────────────────┘
```

Use a real folder tree. Show tests as passed and failed with names. Rename Terminal to **Output**, because it is not a shell. Running model-written code stays opt-in and sandboxed. Nothing changes on disk until Apply, and Undo must keep working.

**Personal start.** A greeting, the prompt bar and a voice button, with no examples. Running tasks appear above the prompt bar only while they exist.

**Learn.** Links are YouTube searches, so label them "Search YouTube". Do not call them checked videos.

**Done when** each flow works from start to finish on a fresh account, by mouse and by keyboard.

---

## 7. Step 4: voice, live agents and the desktop bridge

- **Voice:** show Listening, Thinking or Speaking in words, with one caption line. Spoken replies stay within two sentences and Escape stops them. Replace the deprecated `ScriptProcessor` with an `AudioWorklet` file.
- **Running now:** agent name, task, elapsed time, Stop. ● means working and ○ means queued. A failed job says why in plain words.
- **Prompt jumper:** keep the right-edge ticks. Add Alt+↑ and Alt+↓.
- **Status line:** "On this laptop", "Waiting, 1 ahead" or "Waiting for your OK". Never a model name or speed.
- **Desktop actions:** keep the rules as they are: exact action shown, Allow once, 60 second expiry, a newer request replaces the old one, no "always allow". **Do not focus either button automatically**, so an Enter meant for a message cannot answer the request. Add a history page in Settings from the user's own `actions.jsonl`.

**Done when** live updates recover after the connection drops and returns, and the history lists allowed and refused actions.

### Step 5: do not start
These need separate approval: cloud connection, YouTube API, website bug hunting, agents that hand work between employees, and a screen overlay or global hotkey.

---

## 8. Remove and rename (do each with the step that touches it)

**Remove**
- `/api/leaderboard` and `done["leaderboard"]`. Keep `leaderboard.json` and its Rust code, because the agents use it.
- The Standing and Friction columns in Team mood. Show only conflicts that need a person.
- The "Privacy preview" heading in the Inspector. The content becomes "What would be sent", shown only beside a working cloud option.
- `tok/s`, "Reply shaped by", "agents have moods, emotion steering on", and `[MOOD]`, `[COACHING]` and `[INDEXER]` log lines.
- Both "for example" hints (`app.js` lines 891 and 1030) and the coding style tip.
- Alt+number labels in the sidebar. Keep the shortcuts and show them in tooltips.

**Rename.** Change the server, interface and tests together. Keep names of files already on disk, so existing data still loads.

| Now | Becomes |
|---|---|
| `/api/neel`, `neel-*` | `/api/team-status`, `team-*` |
| `/api/vak`, `vak-*` | `/api/rules`, `rules-*` |
| "Invalid vak.json" | "The company rules file is damaged" |
| `bhav`, `varuna`, `indra`, `verified_emotions` in requests and replies | `read_mood`, `balance`, `match`; drop `verified_emotions` |
| `chat-bhav`, `insp-bhav` | `chat-mood`, `details-mood` |
| Inspector (the side panel) | Details. The Inspector agent keeps its name. |
| "OLMoE on this laptop", "Auto-route…" | "On this laptop" |

**Done when** a search of `ui/` and of every server reply finds none of the names in rule 7.

---

## 9. Report after each step

1. What works now, and how you checked it.
2. Test and clippy results, copied from the output. Say so plainly if something fails.
3. Anything skipped, any risk, and any decision the owner needs to make.

Commit each step separately on the current branch, with a short message and your own attribution line. Do not push.

**Start with step 0 only.**

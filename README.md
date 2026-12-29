# `sri`: High-Performance MoE Sparse Streaming Runtime & Cognitive Dual-System Engine
   
> **A Rust + CUDA (PTX) runtime that streams Mixture-of-Experts weights from NVMe through a 4-tier VRAM/RAM/staging/NVMe cache. It runs Qwen3-30B-A3B with token-exact parity on an 8 GB laptop GPU (RTX 5060, 16 GB RAM), fully offline.** Measured numbers and the built-vs-designed split are in the Maya v1.0 section below. Everything after "What Is This Project?" is long-form design notes, and not all of it is built.

---

## Maya v2 (25 Dec 2026)

Offline Lock, one gateway for everything that leaves the computer, Send Redacted, pictures and video in chat, a goal that waits for the internet, and two one-use buttons to send media online. Details and what is not done: `docs/MAYA_V2_REPORT.md`. Release test run: 530 passed, 0 failed. Checks: `cargo test --offline --workspace`, `node tests/ui_shell.js`, and `node tests/ui_layout.js` (real headless Edge at 4 sizes; skips without Edge). The first word after a fresh start in Maya chat is 81% faster because the fixed opening is saved to `prompt_memory.bin`. A looped-model plan is offered only for models built to loop. An AVX2 Q6_K kernel is in `quant.rs`.

## Maya v1.0

### 1. What it is
Maya is one app with an office space and a personal space. You give it a goal; agents plan it as a graph, do the steps and check them, on this computer or, if you allow it, online. See [the app section](#5b-maya-app-one-app-your-sign-in-decides-the-space).

Underneath, it is a local-first AI routing and governed multi-agent execution stack running on top of the `sri` Rust + CUDA MoE streaming engine. It exposes an OpenAI-compatible HTTP server (`sri serve`), and a governed multi-agent task-graph runner (`Graph1`) on a single 8 GB laptop GPU.

### 2. Architecture
```mermaid
flowchart LR
    U[User / Client] --> S["sri serve (127.0.0.1:11435)"]
    S --> E["SRI Engine (TefqMoeEngine + 4-Tier Store)"]
    E --> G["Graph1 (DAG + Leases + RuleLedger + EvidenceBox)"]
    SH["Shree profile (gated emotion vectors)"] -.->|"h += α·v after layer L"| E
```

### 3. Measured Numbers (Blocks 0–4)
| Benchmark / Workload | Model | Measured Result |
|---|---|---|
| 128-token `code.txt` (`--vram-cap-mb 5632 --ram-cap-mb 9216`) | `qwen3_30b_tefq` | **`7.82 tok/s`** decode (`3.95` prefill), `92.6%` HOT+WARM hit rate, `6.9` D2H demotions/tok, `6,872.4 MiB` VRAM peak (**Phase 1 gate 12 tok/s: NOT passed**) |
| Parity (`tefq_engine_parity`, `3/3 × 32`) | `qwen3_30b_tefq` | **3/3 token-exact** (`9.81 / 9.27 / 11.57 tok/s`) |
| `sri serve` live 32-token OpenAI curl | `qwen3_30b_tefq` | **`5.03 tok/s`** decode (`2.13` prefill, `82.7%` hit rate) |
| Parity (`tefq_engine_parity`, `3/3 × 64`) | `olmoe_tefq` | **3/3 token-exact** DirectGPU (`49.30 / 49.93 / 52.50 tok/s`) & Capped `1536/1024` (`12.33 / 17.54 / 12.44 tok/s`) |
| `sri serve` live OpenAI curl | `olmoe_tefq` | **`61.84 tok/s`** decode (`56.00` prefill, `100%` hit rate, `DirectGPU`) |
| Governance mini-bench (`G0-lite`, `n=20/cell`) | `olmoe_tefq` | Test (a) `0.0%` exact (`100%` dup under rules/emotion); Test (b) `3.70` vs `4.00` actors (`10.0%` exact with emotion) — see [docs/graph1_bench.md](docs/graph1_bench.md) |

### 4. Built vs Designed
| Component | Built (v1.0) | Designed (Not Built) | Roadmap |
|---|---|---|---|
| **First run** | Setup page (models folder, Python, speech, key or server, run mode), saved in `setup.json`; opens without a model; spoken greeting | Code signing, an installer, choosing the picture encoder (`--omni`) on the page | [release checklist](docs/RELEASE_CHECKLIST.md) |
| **Run modes** | Offline, Online, Hybrid; encrypted keys, my server, local servers, a model per agent and step, spending limits. Online was tested against stand-in servers only | Maya subscription, agents running on other machines | [spec](docs/AI_NATIVE_SWARM_PROMPT.md) |
| **Agent space** | Task graph drawn live (place, share of the notes read, checks, cost), pause, resume, cancel; notes picked per step; tests or fixed rules before a model's opinion; up to 4 reading steps side by side online (1 on this computer); earned trust for changes with an Undo | Success estimate | [spec](docs/AI_NATIVE_SWARM_PROMPT.md) |
| **Workflows** | Bug fix in your project with tests, learning plan, document to picture, meeting notes, shared office goal, personal agents, an office code fix that starts by itself at a set time, "continue" after you took over the computer | Personal agents that run by themselves | [STATUS](docs/STATUS.md) |
| **SRI Engine** | `TefqMoeEngine`, 4-tier `FourTierExpertStore`, `WindowsIoRingStorage`, PTX kernels | Phase 2–4 Batch-Union, Schur prefetch, `MFlashKV` hibernate/radix | [SRI_MASTER_ROADMAP.md](SRI_MASTER_ROADMAP.md) |
| **Server (`P3-lite`)** | `sri serve` (`127.0.0.1`), `/v1/chat/completions` (JSON + SSE), `/v1/models`, `/health`, 1 MiB (4 MiB for chat pictures and sound) / 4096-tok caps | Ollama/Anthropic/MCP endpoints, Jinja template engine | [MAYA_BUILD_ROADMAP.md](MAYA_BUILD_ROADMAP.md) |
| **Graph1** | DAG decompose (3/6 node caps), cycle check, leases, `RuleLedger` (cap 10, expiry), `EvidenceBox`, `IrreversibleGate`, (the `sri graph1` and `sri graph1-bench` commands were removed: goals and jobs run on the one board loop) per-role Shree personas (`--shree`) | Different-species Auditor (`G2`), live Shree monitoring of agent state | [GRAPH1_ROADMAP.md](GRAPH1_ROADMAP.md) |
| **Shree (S1–S3-lite)** | In-engine residual steering + hidden-state capture, `sri shree` (mean-difference vectors, lexical direction removed, 4 gates + NLL-bounded max strength), `serve --shree` (office agent moods only). v2 adds model-written training pairs, a causal layer search and an independent 1–9 judge. Measured on OLMoE: steering clearly changes behaviour (calm: causal ρ 1.00, judge ρ 0.99; joy: causal ρ 1.00), but no vector passes the split-half stability gate (0.46–0.79 vs 0.80), so none is applied by default ([docs/shree_report.md](docs/shree_report.md), live outputs in [docs/shree_demo.md](docs/shree_demo.md), `sri feel --force`) | Larger stimulus bank, vigilance vector, live probes during Graph1 (`S4–S5`) | [SHREE_ROADMAP.md](SHREE_ROADMAP.md) |
| **Voice and desktop** | Speech-to-text (Whisper), replies with Windows voices, computer control after **Allow once**, pictures and sound with Qwen3-Omni | Maya's own voice (Kokoro), Gmail | [SHREE_ROADMAP.md](SHREE_ROADMAP.md), [MAYA_ROADMAP.md](MAYA_ROADMAP.md) |

### 5. Quick Start
Requirements:
- Windows 11 (IoRing), an NVIDIA GPU with a CUDA 12.9+ driver, and a stable Rust toolchain.
- A model converted to a TEFQ pack, made with `sri convert --model <hf-dir or file.gguf> --out <pack-dir>`.

Model weights are not in this repo. Below, `<pack-dir>` is your pack folder, e.g. `C:\models\olmoe_tefq`.

```powershell
cargo build --release

# 1. Start the local OpenAI-compatible server (127.0.0.1:11435 by default)
.\target\release\sri.exe serve --model <pack-dir> --port 11435
#    To serve other machines, bind a LAN address. An API key is then required:
#    $env:SRI_API_KEY = "<long random string>"; .\target\release\sri.exe serve --model <pack-dir> --host 0.0.0.0
#    Clients then send:  -H "Authorization: Bearer <same string>"

# 2. Query with curl
curl.exe -s -X POST http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain binary search in one sentence.\"}],\"max_tokens\":32,\"temperature\":0.0}"

# 3. (The old `sri graph1` command was removed: tasks run from Maya's Agents page.)

# 4. Extract and verify emotion vectors (about 4 min on OLMoE), then use them
.\target\release\sri.exe shree --model <pack-dir> --report shree_report.md
.\target\release\sri.exe serve --model <pack-dir> --shree <pack-dir>\shree_profile.json
#    Only vectors that passed every gate are ever applied.
#    See steering live (unverified vectors are labelled):
.\target\release\sri.exe feel --model <pack-dir> --shree <pack-dir>\shree_profile.json --prompt "My manager moved the deadline to tomorrow. What should I do?" --force
```

### 5b. Maya App (one app; your sign-in decides the space)
**The short way:** `release\make-release.ps1` builds `target\Maya-1.0`, a folder with `sri.exe`, a start script, a user README and an example setup file. Double-click **Start Maya.cmd** (it runs `sri app`). After the first sign-in Maya asks three things: what is on this computer (models folder, Python, speech model), whether you have an API key or your own server, and where AI should run. You can skip them all, which means offline. The answers replace `--model`, `--whisper` and `SRI_PYTHON`; Maya starts with the model used last. On a computer with office accounts, only the administrator may change them, because they name a program Maya runs. Maya installs nothing.

On a fresh install the app asks for the first account; an office first account is the administrator. Administrators add more accounts in **Settings → Accounts** (names and types only are shown; passwords are hashed). The command line does the same:
```powershell
.\target\release\sri.exe user add --kind personal --name <name>   # or --kind office; asks for the password
.\target\release\sri.exe user set --name <name> --email <address>  # every sign-in then needs the emailed code
.\target\release\sri.exe user set --name <office-name> --admin     # office admin: decides which Team files are not confidential
$env:SRI_SMTP_USER = "<sender>@gmail.com"; $env:SRI_SMTP_PASS = "<Gmail app password>"   # needed for sign-in codes
.\target\release\sri.exe serve --ui      # then open http://127.0.0.1:11435/
#   --model and --whisper still work and win over the setup page for that start

# Desktop: same server, but Maya opens in its own window (Edge app mode, separate profile) with a tray icon
.\target\release\sri.exe app
```
- **Desktop shell** (`sri app`, or `serve --desktop`):
  - Maya opens at `http://localhost:11435` in its own window. Edge runs in app mode with a profile under `%LOCALAPPDATA%\maya\webview`, so no tabs, history or extensions are shared with your browser.
  - The tray icon reopens the window with a click; right-click it to quit.
  - The layout follows the Ollama style, on a pure black background, with no example prompts:
    - a left sidebar that closes completely (Ctrl+B, or the ☰ button in the top bar), with **New** (Ctrl+K; on the Chat page it starts a fresh chat), the pages, **Running now** (each live agent: who is working, on what, which step) and **Recent** (click to reopen a result);
    - a round prompt bar with a voice orb (Enter sends, Shift+Enter adds a line);
    - a right **Inspector** (Ctrl+I) showing where requests run, team mood and rules (office), a privacy preview (what would leave the laptop after scrubbing; nothing is sent) and the agent log.
  - Only the panels scroll (chat, file lists, editor, logs), never the whole window, and the prompt bar stays in place.
  - Internal names and scores (the routers, emotion vectors, rule engine, agent points) stay out of the interface; leaderboards remain internal.
  - When the model runs on the processor, a banner says so and why (for example "Windows doesn't see the graphics card right now"). **Try the graphics card again** (`POST /api/engine/retry-gpu`) reloads the same model once the card is back, without restarting Maya. Answers already running finish first, and if the card is still missing the running model stays. In the office only an administrator may reload; after `--cpu` there is nothing to retry.
- **Sign-in codes (email OTP)**: an account with an email address must also type the 6-digit code emailed to it, after the password or passkey and before any session exists. Codes expire after 10 minutes, work once, allow 5 tries, and can be resent after 60 s (5 sends at most). Mail goes through Gmail SMTP (STARTTLS) with an app password, sent by Windows' built-in .NET mail client, so nothing is installed. Without `SRI_SMTP_USER`/`SRI_SMTP_PASS`, such accounts are refused rather than let in without a code.
- **Passkeys** (personal accounts):
  - Add one under My profile, then sign in with Windows Hello. Only the public key is stored.
  - The signature is checked with Windows CNG ECDSA P-256. User verification is required, the counter must grow, and each challenge is single-use and expires after 2 minutes.
  - Passkeys need the `localhost` address, because WebAuthn refuses IP addresses.
  - Office accounts keep passwords until a company sign-on (SSO) provider is chosen.
- **Conversation mode**:
  - Maya detects when you stop talking (about 1.2 s of quiet), transcribes on this laptop, answers, and listens again.
  - She takes nothing from the open microphone while she speaks, so her own voice is never a command. Hold F8 or press the microphone to interrupt her.
  - Esc stops listening and turns conversation mode off.
- **Personal accounts** get:
  - **Home**: one sentence can start several agents (for example a learning plan and a code job). They run in the background and show under Running now. Sending the same request again while it runs joins the running job instead of starting a duplicate.
  - **Chat**, Answers run up to 1,200 tokens and stop only when complete; if one hits the limit, a **Continue** button picks up where it stopped. The ticks on the right edge list your earlier messages: hover to read one, click to jump back to it.
    - Name a Drive file in a message ("summarise Lab07.pdf") and Maya reads it on this laptop (text files; PDF, Word .docx and Excel .xlsx through PyMuPDF, python-docx and openpyxl in the Python you chose). If the file is not in your Drive, Maya says so instead of making up a summary.
  - **Drive**: your files on this laptop (`spaces\<kind>\<id>\drive`). Upload or drag files in (up to 1 MB each), make folders, preview (PDF, Word and Excel files as text), edit text files, download, ask Maya to summarise, or open code in the IDE. Delete moves to a `.trash` folder; uploads never overwrite.
  - **Code**: an agent-first IDE (explorer | editor tabs | agent panel, with Changes and Team log below). Open your Drive or, on a loopback server, a folder. Describe a bug, and the Indexer finds the file if none is open. Or ask for new code ("write bubble sort in C++"), or make a new file with ＋, and the coders write it. coder-1 and coder-2 write, the Inspector reviews, the Leader picks one, and you Apply or Undo. Saving refuses to overwrite a file that changed since you opened it. Fixes follow your measured coding style. Antigravity-style tools, in both spaces:
    - **Search in files** (Enter) lists matching lines; a click opens the file at that line.
    - **Outline** lists the open file's functions and classes (Python, JS/TS, Rust, C/C++, Java, C#, Go); a click jumps there.
    - **Plan first**: the planner writes up to 6 steps, which you review and edit in the **Plan** tab, then **Run this plan**. The coders follow your version.
    - **Run** (Python) executes the open file in the test sandbox after you confirm: no files, network or other programs, 5 s limit. Output and errors go to the **Terminal** tab, and an error jumps to its line.

    After each run a **Walkthrough** tab shows the proof of work: the task and file, the plan, which coder the Leader picked, how it was checked (Inspector review, Python syntax check, sandboxed tests), open issues, lines changed, and whether you applied or undid it.
  - **Learning plans** (in the Agent space, or asked in chat/voice such as "teach me ML in 3 hours"): builds a playlist that fits your time and your learning profile. With your own YouTube key (Settings, type "YouTube search") and Online or Hybrid mode, Maya picks real videos with their real lengths through the official YouTube Data API. Without a key, or offline, each topic opens a YouTube search. The standalone Learn tab is removed; plans open in Goals.
  - **My agents** (in the Agent space): type or say "make an agent that reads me the news every morning at 8". At that time Maya offers it while the page is open. Pressing Run, or saying "run my news agent", sends its words to Maya as if you typed them, so opening an app asks the first time for personal accounts (then remembers) and still asks for **Allow once** for other actions.
  - **My profile**: your pace, depth and formats, plus a style scan of your code. Scanning a folder works only on a loopback server.
- **Office accounts** get:
  - **Drive**, modelled on a team drive: My files plus shared **Team folders**. A CSV can go straight to a chart.
    - Team files are **confidential** by default: anyone in the office can view them in Maya, but not download, edit or delete them. An office administrator marks a file or folder **not confidential** (a folder's mark covers its files; the nearest mark wins), and then it can be edited and downloaded. The server enforces this; the UI only hides the buttons.
  - **Chat**.
  - **Canvas**: turns a document (up to about 4,800 characters) into a chart, table, timeline or flow diagram with a short summary. A chart's numbers are read from the document by code, never written by the model. A table cell, date or longer number that isn't in the document is refused, and dated or numbered rows that a chart or timeline left out are listed. If the checking model refuses a draft that passed these rules, you see the draft with the reason.
  - **Code**: the same IDE, also on Team folders.
  - **Agent team**: Leader, Auditor and Follower, with moods.
  - **Hub**: channels, posts, and meeting notes. Maya writes the summary, decisions and actions; a number or an action owner that isn't in the transcript is refused. Nothing is posted until you press **Post**.
  - **Agent space** (the office's first page): one line for what you want, then the plan drawn as a graph. Each step shows its agent, where it runs, how many notes it read and, once done, what backs it. An unchecked result is orange, never green. **Pause** stops after the running step, **Resume** carries on, and **Cancel goal** throws an unfinished goal away. Running goals also show in the side panel on every page.
  - **Shared goals** (in the Agent space): two or three people share one goal. Each hands notes to their own part, which only that part's agent reads. Teammates see the finished result, not each other's notes. The person who made the goal starts it once everyone is ready.
  - **Team & rules**:
    - Team mood: a map built from the agents' work only (internally Neel).
    - Company rules (internally Vak). Some rules block a task; others need a named person's approval before it runs, and that approval is logged. The rules also cover desktop actions and computer control; there only an administrator can do what needs an approval.
    - Org terms are scrubbed out of anything sent to the cloud.
- **Voice**:
  - Push-to-talk: click the mic button, or press Ctrl+M. A **Mic on / Mic off** switch beside the orb closes the microphone at once, in the main window and in Ask Maya: Maya's server holds the one switch for each account and tells every open window the moment it changes. Off also ends a transcription under way and drops its words, the server refuses speech until it is on again, and a restart keeps it off. Maya's current spoken reply is not cut off. **Ctrl+Alt+Esc** switches it off too. Speech is transcribed on this laptop by Whisper on the CPU ([src/maya/whisper.py](src/maya/whisper.py)). The helper starts loading when the microphone opens, which takes about 10 s the first time; after that a short sentence takes 1 to 2 s on an i7-14700HX. It uses about 2.7 GB of memory while loaded; with little memory left the first sentence can take 40 s. If talking is not set up, pressing the microphone offers the speech model found in the models folder with a Python that is already here (installed, or the `.venv` of a project beside the models folder); nothing is used before **Turn on talking** is pressed.
  - **Wake word** (off until you switch it on in Settings, or start with `--wake-word`): say "Maya" and then the command, in one breath or after a pause, also while Maya's windows are folded. A helper on this computer ([src/maya/wake.py](src/maya/wake.py)) listens for the word with a small openWakeWord model and records the command until you stop talking (at most 28 s); only then does Whisper run. The words go through a signed-in window like any spoken message, so **Allow once** and **Approve** ask as always. Its microphone is closed while the microphone switch is off, while Maya speaks, while another part of Maya listens, while a card waits for you, and in a flagged session. Esc and Stop end it and rest it for 3 s; **Ctrl+Alt+Esc** closes it until you switch the microphone on again. While it is on, Ask Maya no longer opens with its own microphone listening.
    - You supply three things, because Maya downloads nothing: the Python packages `openwakeword`, `onnxruntime` and `sounddevice` in the Python chosen in Settings; a wake-word model for your word as an `.onnx` file; and openWakeWord's own `melspectrogram.onnx` and `embedding_model.onnx`, either inside its package or beside your model. A window of Maya must be open (it may be folded) and signed in.
  - Maya ends a turn when you stop talking, measured against the room's own noise level, so a fan or traffic doesn't keep the mic open. A turn is capped at 28 s, and Whisper decodes longer clips in pieces.
  - "Voice replies" uses only voices installed on the computer, and says only what matters most: one or two sentences, no code or lists. Spoken questions also ask the model for a short answer.
- **Models larger than the graphics card**: Maya keeps the parts ("experts") a question needs on the card and in RAM, and reads the rest from disk. Close other big programs for more speed. It notes which experts are used most in `uses.json` in the model's folder (counts only, no text), so the next start is quicker; deleting that file is safe. Measured speeds: [docs/PARETO.md](docs/PARETO.md).
- **Models page** (both spaces, [src/maya/models.rs](src/maya/models.rs), [src/maya/download.rs](src/maya/download.rs)): every installed model with its size, where it runs (graphics card, card and memory, or read from the disk) and how fast its last answer was here. In the office only an administrator can change anything.
  - **Use** switches the model; **Free the memory** unloads it, by hand or after a number of idle minutes you choose, and the next question loads it again.
  - **Download**: type a huggingface.co repository, choose one of its `.gguf` models, see the size, then press Download. A model in several parts arrives as one, each part is checked, a dropped connection is tried again while data still arrives, and a stopped download goes on where it was. It is not in the list until it is complete. **Delete** works only for models Maya downloaded, and asks for the name.
  - **Other apps** can use every installed model at `http://127.0.0.1:<port>/v1` (`/v1/models` lists them). `"model": "maya"` means the one in use; another installed name switches to it, and the reply names the model that answered. Where office accounts exist, apps can't switch.
  - In a terminal: `sri list`, and `sri pull <owner/name> [variant]`, which shows the size and asks first.
- **The big model on this computer takes over** when `cargo test` refuses a Rust fix from the model in use and `Inkling-2-Mini` is installed. Maya frees the first model, loads the big one for that answer (10.5 GB of free memory needed, at most two answers per run) and frees it again. Without the memory the step goes to your online model, but never with Offline Lock on or for confidential code; then the goal stops and says why. In an office this works for administrators only, because it changes the model for everyone.
- **Leave a goal with a bigger model** (in the Agent space): choose the model and a start time. Maya loads it, works alone and offline for at most 8 hours, puts the earlier model back (or frees the memory if none was in use), and shows **Agent space (1 ready)**. Meanwhile other questions are told that the big model is working; **Pause** on the goal stops it. Nothing is applied, sent or posted.
- **Models that come as `.gguf` files** ([src/local_model.rs](src/local_model.rs)): Maya runs them through [llama.cpp](https://github.com/ggml-org/llama.cpp), which you install yourself. Choose its `llama-server.exe` in Settings, under Models folder, Python and speech; the models then appear in the list like the others. llama.cpp listens only on this computer, wants a key only Maya knows, restarts automatically if the child process exits unexpectedly, and ends with Maya. A `mmproj-*.gguf` file beside the model lets it see pictures.
  - UI-TARS 1.5 7B fits an 8 GB card and is the quickest choice for pictures.
  - DeepSeek V4.1 Flash is read from disk while it answers: about one token a second here.
  - Agent moods (steering) work only with converted models.
- **Pictures, video and sound clips** (with Qwen3-Omni, [src/maya/omni.rs](src/maya/omni.rs)): choose the Qwen3-Omni model on the Models page, with a Python chosen on the setup page. The original Qwen3-Omni folder is found next to the model; `--omni <folder>` names another place. API clients can send pictures (`image_url` as `data:` URLs) and WAV sound clips (`input_audio`) in the last message of `/v1/chat/completions`; models without audio support return `400` (`This model can't hear sound clips`), and text-only models keep a note.
  - Add up to two pictures per chat message with ＋, paste or drag and drop. The browser shrinks them to about 1024×1024 first, enough for ordinary text in a screenshot. Qwen3-Omni gets 256 to 1,024 tokens per picture.
  - A video becomes up to 8 frames (about one every 2 s, 256×256) plus its first 20 s of sound. A sound file becomes 16 kHz mono WAV, at most 20 s, so the request stays under the 1 MiB limit. All of this happens in the browser.
  - The helper builds the processor itself, so it needs only `torch` and `transformers` (no `torchvision`). Maya uses the Omni folder only once every weight shard in its index is present.
  - A Python helper runs only the model's image and audio encoders on the CPU (1 to 2 GB of RAM each, loaded on first use; the engine leaves room for them), using the official processor and position rules. The language model itself runs in the Rust engine, with 3-axis M-RoPE positions and DeepStack features ([src/tefq_engine.rs](src/tefq_engine.rs), `generate_multimodal`).
  - Pictures never go to a cloud model and are not saved in the chat history.
  - Checked on the real model (`omni::tests::live_picture_and_speech`, ignored by default): it read "BLUE 42" from a test picture and wrote out a spoken sentence word for word. The first request loads the encoders (about 1 minute); a sound clip then takes about 4 s to encode.
  - With any other model, Maya says the running model can't see pictures.
  - On the GPU the engine reads a prompt in chunks of up to 1024 tokens. Each expert is loaded once per chunk and layer, not once per token. On Qwen3-30B with a 1,000-token prompt this raised prefill from 8.1 to 13.1 tok/s, with the same logits as one token at a time.
- **Chat memory**: converted models store their GPU KV cache in F16 (`src/kernels.ptx`, `src/tefq_engine.rs`), supporting contexts up to 32,768 tokens with token-exact parity on OLMoE and Qwen3-30B.
- **Desktop actions** ([src/maya/computer.rs](src/maya/computer.rs)), typed or spoken in Home or Chat: open a folder (Downloads, Documents, Desktop, Pictures, Music, Videos), an app (Notepad, Calculator, Paint, File Explorer, Settings, or any app on the Start menu, such as "open WhatsApp"), a website ("open github.com"), a web search ("search the web for ...", "open my browser and search for ...") the news ("give me today's news", "news about cricket") or a YouTube search ("search youtube for ...", "play ... on youtube"). Multi-step phrasing such as `"open edge then youtube and find vyuk"` or `"open <installed app> then <task>"` is joined automatically. Common typos such as "serch" are fixed first. A request that goes past opening, like "open WhatsApp and message me hi" or "send hi to Mom on WhatsApp", becomes a computer-control task (below). A bare mention of YouTube or a video no longer starts a Learn playlist; that needs a learning word ("teach me", "course") or a time ("for 3 hours"). For news and searches, Maya opens the page in your browser, waits about 6 s, reads the page off the screen on this laptop, and answers from what it read. Friendly wording such as "hey Maya, can you open my WhatsApp please" is fine. Start-menu apps are found by name with `Get-StartApps` and opened with `shell:AppsFolder`. Terminals, PowerShell and admin tools are never opened. The whole message must match this fixed list, parsed on the laptop; the model never chooses or runs an action. Maya shows exactly what will happen: for personal accounts, opening a folder, app or website and looking at the screen ask the first time and are remembered (Settings → Opens without asking can remove any entry); web searches, news, computer control, drafts and office accounts ask every time with **Allow once**, and sending asks every time with **Approve**. Each offer is a *proposal* with an id, tied to the session and the request that asked for it (the pattern documented for agentic desktop clients):
    - it runs at most once; a repeated Allow returns the stored outcome instead of acting again;
    - it expires after 60 s, and a newer request in the same session replaces it;
    - using another session's proposal is refused and flags that session;
    - every decision (done, declined, stale, expired, blocked, failed) is appended to `actions.jsonl` in the account's space, on this laptop.

    Programs get their argument directly, never through a shell. Web addresses are written to the egress log. Desktop actions are off when the server is reachable from other machines and in a flagged session. The idea follows OpenSky (MIT, an open desktop agent); none of its code or dependencies are used.
- **Ask Maya, from any app** (`sri app` only):
  - Press **Ctrl+Shift+Space** anywhere, or use the tray menu, to open a small always-on-top "Ask Maya" window at the bottom-right. It uses the main window's sign-in and opens listening when voice replies are on. It has a compact chat look: a Maya title, what Maya is doing (Listening, Thinking; nothing when idle), chat bubbles and a message bar with a microphone button. The window is solid: a see-through one let the words of the window behind run through its own. **See screen** at its top makes Maya look at your screen with every question, until you switch it off or close the window.
  - **Double-click** an empty part of the window, or its title bar, and it folds into a small see-through ∞ at the top-centre of the screen. Click ∞ to open the window again. Minimizing the window does the same.
  - **Esc** stops everything at once: the reply, the mic, speech and any pending desktop action. With nothing running, it folds the small window into ∞; the window's own X closes it.
  - While Maya works and that window is not in view, a see-through **status pill** at the top-centre of the screen ([src/maya/hud.rs](src/maya/hud.rs)) shows Listening, Thinking or Speaking with a Stop button. Idle, nothing is shown. A double click shrinks it to ∞. It turns into a card with Confirm / Cancel when Maya asks to use your computer. A click counts only when you press and release on the same button, and Confirm works only after the card has been shown for 0.7 s. The pill is hidden from screenshots and screen sharing. Clicking it opens the small window. The look follows DeskDive (MIT/Apache-2.0).
- **Computer control** ([src/maya/control.rs](src/maya/control.rs)): say "use my computer to ...", "take control and ..." or "on my computer, ...". Maya shows the task and starts only after **Allow once**. Each step, it lists the visible windows and up to 80 items (Windows UI Automation, plus OCR words), with a screenshot when the Omni model is on. The model replies with one action: click, double-click or right-click an item by number, type, press a key, scroll, open an allowed app, folder or site, switch window, wait, done, or ask you. After each action Maya looks again and the card says what she saw ("Checked: ..." or "Not confirmed: ..."), with a small picture of the window; a "done" right after a step that changed nothing is not believed the first time. An opened app counts only when its name is in the front window, and words that landed in a chat app's search box don't count as written. When Notepad opens with a file that already has your words in it, Maya is told once to use a new file. An answer in chat does nothing on the computer, so a sentence in it that claims a file was saved or a message sent is replaced by the plain truth.
  - **Review and approve**: Send, Delete, Pay and similar buttons are never clicked as part of a task. The task stops and a card shows the exact words, the address and the window, with **Approve**, **Edit** and **Cancel**. Approve works for 5 minutes and only if the window still shows exactly those words; afterwards Maya checks that they really left. "Send it" or "send that message" within 30 minutes means the words Maya wrote last.
  - **Email**: "draft an email to sam@example.com saying I am at home" opens a filled-in Gmail draft in your browser (Outlook on the web if you say Outlook) and stops at that card. The address, subject and words are in the page address the browser opens. "... about the late invoice" lets the model on this laptop write the words.
  - The laptop checks every step before it runs. Item and window numbers must exist. Terminals, PowerShell, Python and Node consoles, Registry Editor, Task Manager, UAC prompts and Maya's own windows can't be clicked or typed into. In File Explorer and code editors Maya never presses Enter, because a typed line can run as a command there. The Windows key and Ctrl+Alt combinations stop the task and flag the session. Alt+F4, Alt+Tab and Esc are refused.
  - At most 15 steps and 500 typed characters per step; after 15, "continue" goes on from there. The same step three times in a row ends the task.
  - For work in several windows the model keeps notes (`note("...")`), such as the title and address of a paper it found, and writes the message from them. In a chat app, Enter or Send on a written message ends in the Approve card.
  - **WhatsApp messages** ("open WhatsApp and message Gudii hi", "send hi to Mom on WhatsApp"): the model decides each step from the screen, as for any task, and the card shows its thought under each step. It gets one extra skill, `open_chat("name")`. The skill brings WhatsApp to the front, replaces the old search text with the name (Ctrl+F, Ctrl+A), reads the results, and clicks the chat whose name matches as a whole word, preferring an exact match. It then looks again: only when the chat's name stands on top of the right side is the chat open; otherwise Maya says so and types nothing. If no chat or several chats match, Maya asks you. The task's words are given to the model as a hint ("a WhatsApp message to Gudii; the words are hi"). Code checks the model's choices: typing in WhatsApp is refused until `open_chat` has opened a chat; Enter, a typed new line and clicking Send are refused; and once the asked-for words are typed in the asked-for chat, the task ends with the Approve card. "Message me" (your own chat) isn't supported.
  - **Drawing in Paint** ("open Paint and draw a house with a tree"): the model gets one extra action there, `draw("...")`. It plans the whole picture in one answer, part by part (lines, boxes, circles, ovals, a chequered board in 3D), and Maya draws it with the pencil. A 9B model gives simple outline drawings in 20 to 60 s. Maya draws only on Paint's picture, asks for a new one (Ctrl+N) before drawing over a picture that has a file, and stops when another window comes in front.
  - Small models often add words after the action ("click(1) on the app") or write imagined later turns. Maya reads only the first "Action:" line and ignores words after the call, but two actions in one reply are still refused.
  - Maya clicks and types only while the task's window is in front. If Windows won't bring it forward, or another window comes forward mid-word, the step stops, so input never lands in the wrong window.
  - **Esc** stops it at once, even in the middle of a word, and so does Stop on the status pill. Maya's windows are minimized while it works and come back after. Each task is written to `actions.jsonl`.
  - It works only on an unlocked screen. A locked screen gives black captures and Windows drops the input.
- **Screen reading** ([src/maya/screen.rs](src/maya/screen.rs)): ask about your screen in your own words ("what's on my screen?", "analyze my screen and tell me what this building is", or just "what is this?" in Ask Maya). Maya takes one picture in memory of the screen you work on, with her own windows made invisible for that moment, reads its words with Windows' built-in OCR, and lists the open windows, the buttons and fields of the front one and its page address. If the model in use can't see pictures, the smallest one on this laptop that can (such as UI-TARS) is loaded for that answer and yours is loaded again after it; the answer says so. Without one, Maya answers from the words and says that. Nothing is saved to disk or sent off the laptop, also in online mode. The picture and text are used for that one answer and are dropped after 3 minutes. A request that goes on after the look ("scan the PDF on my screen, find similar papers in Chrome and draft a WhatsApp message to Mom") is answered first; then one card offers the rest as a computer task, which starts with what Maya read.
- **DeskDive and other OpenAI-style clients**: `/v1/chat/completions` accepts text, image parts, and WAV `input_audio` parts (text-only models receive notes; Qwen3-Omni encodes both; models without ears return 400 for audio), `tools` (named in a hint) and `stop`. `/v1/audio/transcriptions` accepts a multipart WAV when Maya runs with `--whisper`. `sri deskdive-config [--port N] [--model-id ID] [--whisper]` prints a ready config; see [deskdive.example.toml](deskdive.example.toml). Without an API key, `/v1` refuses requests that come from a web page (they carry an `Origin` header), so a site you visit can't use your model. API and app requests wait in one line, `stop` words end the answer, a prompt over the model's context is refused with 400, and work stops when the caller disconnects.
- **Keys**: Alt+1..9 switches pages, Ctrl+K starts something new, Esc stops the mic or speech.
- Errors, crashes, starts and normal exits are written to `%LOCALAPPDATA%\maya\maya.log` (at most 1 MiB, plus one older file), never what you said or typed.
- Every request is checked on the server against the session; the UI only hides what the server already refuses.
- Each account's leaderboard and egress log live in `%LOCALAPPDATA%\maya\spaces\<kind>\<id>\`. Chat history stays in memory only.
- Passwords are stored as PBKDF2-HMAC-SHA256 (600k iterations, Windows CNG). Sessions end after 12 h without use. Five failed sign-ins lock a name for a minute.
- **Privacy gateway** ([src/maya/gateway.rs](src/maya/gateway.rs)): anything bound for a cloud model is checked first. Tools, secrets, oversize payloads or internal Maya state block it and flag the session, after which nothing more may leave. The egress log (size and hash only) stays on disk and is served at `/api/egress`; it is no longer a page in the app.
- **Where AI runs** (Settings; a whole office shares one choice, made by an administrator): **Offline** (the default) sends nothing. **Online** sends each chat message, with private details replaced, to your own API key or server (any OpenAI-compatible `https` address). **Hybrid** answers on this computer; chat goes online when you tick the box, and a goal when its result keeps failing the check. "No internet at all" blocks both chat and downloads. Keys are encrypted with Windows DPAPI and never shown again. Chat and Goals (which include learning plans, pictures, meeting notes and shared goals) can go online; the agent team and code page stay local.
- **Agent space** (both spaces): say what you want and attach text or code. Maya shows the steps first, gives each agent only the related parts, has a separate step check the result, and shows "What was sent" for any step that left this computer. On the small 1B model the check often passes wrong work, so read the answer before relying on it.
  - **Steer it**: a running goal updates by itself. Each step can be paused, resumed, cancelled, or its result opened and changed; steps that used the old text run again. **Stop all** in the side panel stops your own work, and **Ctrl+Alt+Esc** in any app stops everything Maya does on this computer. "What the agents did" lists every use of a tool.
  - **Answer from files**: choose My files or the team's files. Maya finds matching text files, an agent picks up to 4, and only the fitting parts are read. The answer can then be posted to a channel or saved as a new file, only after you approve exactly that text.
  - **Let the model suggest a plan** (optional): a model may only suggest 1 to 4 steps that read or think. Maya checks them, always adds the final check, and uses its standard plan when the suggestion is no good or the model fails a short exam. A plan that worked the first time can be kept and used again.
- **Other apps on this computer** (Settings, off at first): an app that speaks MCP can search and read the text files in My files, with a key you give it. It is read-only, never sees confidential or team files, and each use is listed in Settings under Computer actions and file changes, next to every change you make to files yourself. In an office, administrators also see there who changed the team files.
- **Choosing models** (Settings): add an Ollama or LM Studio server on this computer (`http://127.0.0.1:…`), pick a model for each agent, or change one step before you press Start. If a model can't be reached, the next allowed one carries on. You can cap spending per goal and per 30 days from prices you type in.
- **Fix a bug in your project** (Agent space): name the folder and say what is wrong. Maya reads the files that match, picks one function, rewrites it in your measured style and checks it. You see before and after, then press **Apply**; **Undo** puts the file back. JavaScript tests run in the Node.js already on this computer, with files, programs and network locked. "Suggest tests" uses only a model on this computer, and you should read them before you use them.
- **Tests decide, not opinions:** give a goal Python tests such as `add(2, 2) == 4`. Maya runs the new code on this computer, sends a failure back to the writer, and shows no answer until all tests pass. Without tests the answer is marked "Not tested". A model on this computer must first refuse known wrong answers before its approval counts; one that approves everything (the 1B model does) gives "not checked", and in Hybrid mode the check goes to your online model instead.
- **What Maya has learned about you** (Settings): answer length, things to avoid and topic words, per account, on this computer only, with pause and forget. Online models never receive it.
- **Your own models** (Settings, on the computer Maya runs on): add a converted model folder, switch models while Maya runs (a model that fails a text check is refused and the old one returns), download a file from huggingface.co after seeing its size, and convert a GGUF file.

**Which model and which emotion component runs where** ([src/maya/provider_router.rs](src/maya/provider_router.rs)):

| Space / feature | Agent moods + Shree steering | Model |
|---|---|---|
| Personal chat, code | no | local, chat also online through the gateway |
| Agent space (learning plans, pictures, meeting notes) | no | as set under Where AI runs |
| Office chat | no | local, or online through the gateway |
| Office agent team and code team | yes | local |
| Office shared goals | yes, in the writer's prompt only, never online | as set under Where AI runs |

Maya never reads a person's emotions. Grading is always mood-neutral, because [docs/review_bench.md](docs/review_bench.md) showed emotional grading catches fewer errors. Only Shree vectors that passed every gate are applied.

### 5c. Harness² (improve the harness, not the model)

Design: [HARNESS2_SRI_PLAN.md](HARNESS2_SRI_PLAN.md). Code: [src/maya/harness/](src/maya/harness/). Data: [harness/](harness/).

- **Offline only.** `sri evolve` refuses to run while Maya is serving on port 11435, or when less than 3 GB of RAM is free. It never sees live user prompts.
- **Stored tasks with deterministic verifiers** in `harness/tasks/<id>/`:
  - code fixes are checked by hidden asserts in the Python sandbox;
  - document questions are checked against exact answers.
  - The model never grades itself, and the editors never see the tests.
- **One round** (Propose → Probe → Compose):
  1. Run the task on the current harness and pull failures out of the trace by rule (context overflow, loop stall, missing code block, budget, wrong output).
  2. A rule-based mechanic proposes hooks or a reader sub-agent. A local "expert" call writes a short checklist (skill). Every edit must cite a failure.
  3. Run each candidate on the same task with greedy decoding and the same budget.
  4. An edit is kept only if:
     - its cited failure is gone;
     - the verifier is no worse;
     - no new failure kind appears;
     - cost grows by at most 20% (unless the task now passes);
     - no sibling task regresses.
  5. Neutral edits are dropped by ablation.
- **Experience Library** (`harness/experience_library/`): kept edits are data only (hook settings, playbook text, reader settings), never code.
  - They start as **candidates**.
  - `sri evolve --promote <id>` needs wins on at least 2 tasks, records the model they were proven on, and pins a hash in `lock.json`. An edited file is deprecated on load.
- **Runtime.** `sri app` loads `harness/` when it exists (or `--harness <dir>`).
  - Jobs run with the base hooks (a step, time and token watchdog) plus promoted artifacts that match the request and were validated on the loaded model.
  - In chat, a promoted reader reads a long file in parts. Only its notes reach the prompt.
  - With nothing promoted, behaviour is unchanged.

```powershell
sri evolve --model C:\onep\models\olmoe_tefq --task dq-launch            # one round; report in harness\runs\dq-launch\<time>\compose_report.md
sri evolve --model C:\onep\models\olmoe_tefq --task cf-average --dry-run # baseline and failure table only
sri evolve --list                                                         # library contents, wins, models
sri evolve --promote doc-reader                                           # needs wins on 2+ tasks
```

### 6. Hardware Used
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`8,123.4 MiB` total VRAM, `6,580 MiB` live WDDM ceiling)
- **CPU & RAM:** 16 GB system RAM (`11,586 MiB` live OS ceiling) + Windows 11 `IoRing` (`FILE_FLAG_NO_BUFFERING`) NVMe SSD

---

## What Is This Project? (Executive Deep-Dive)

> **Design notes.** This section and everything below it describe the full vision. They include components that are planned or prototyped but not part of the built product: Whisper/Kokoro voice, a ModernBERT intent router, a System-1 drafter, and models above 30B. The **Built vs Designed** table above is the source of truth for what runs today. The prototype code for this part (EDME, BSM, Schur/EFPE, speculative decoding, prefix KV, triage, looping) was removed on 2026-12-24 because Maya never used it; it is in the git history up to commit `2d66221`.

### 1. Plain-Language Summary
`sri` (`baseairouting`) is an ultra-fast, 100% offline AI inference engine. Most cutting-edge AI models (like DeepSeek-V3, Mixtral-8x7B, or 500B+ MoEs) require multiple high-end server GPUs ($10,000–$40,000+) because their weights are too large to fit into consumer memory. 

`sri` solves this by treating neural execution as a **physics-bounded streaming and cognitive triage problem**:
- It runs massive models on a standard **laptop with an 8 GB RTX 5060 GPU and 16 GB RAM**.
- It incorporates **Ears** (voice speech-to-text with Whisper), **Mouth** (expressive speech-to-text with Kokoro), and an intelligent **Dual-System Brain** (instant System-1 drafting + deep System-2 MoE reasoning).
- It streams non-looped frontier MoEs (`OLMoE-1B-7B` natively and `Qwen3-30B-A3B` across its 48-layer Standard GQA MoE topology) directly over its 4-tier NVMe/RAM/STAGE/VRAM pipeline, while reserving optional **Looped Transformer (Recurrent-Depth MoE)** execution strictly for `tinymoe` and explicitly weight-tied recurrent checkpoints.

### 2. Deep Systems Architecture Summary
In conventional MoE inference (e.g. running DeepSeek or Mixtral), the primary execution bottleneck is not matrix multiplication FLOPs, but the **PCIe bus and storage bandwidth ceiling**:
$$\text{Tokens/sec} \le \frac{\text{PCIe / NVMe Bandwidth}}{\sum_{l=1}^L \sum_{e \in \text{active}(l)} \text{size}_q(e) \cdot \operatorname{miss}(e)}$$
Streaming tens of gigabytes of expert weights across PCIe on every token stalls the GPU, collapsing generation speeds to $0.5 - 2\text{ tok/s}$.

`sri` re-architects inference through three core engineering breakthroughs:
1. **Hardware-Agnostic HAL & Budgeted Streaming MoE (BSM / `crates/sri-hal`)**: Dynamically probes live hardware (`GlobalMemoryStatusEx`, CUDA `cuMemGetInfo`, P/E-core topology, Windows `QueryIoRingCapabilities`) and enforces `AP-01..AP-13` invariants with zero hardcoded capacities. Weights are sharded into 4096-byte page-aligned `.tefq` files (`BlockQ4_K` / `BlockIQ2_XXS`). A 4-tier memory manager (`HOT` in VRAM, `AP-04` bounded double-buffered `STAGE` ring `<= 256–512 MiB`, `WARM` in unpinned Host RAM, `COLD` on NVMe SSD via registered Win11 `IoRing` `FILE_FLAG_NO_BUFFERING`) overlaps computation with non-blocking DMA transfers.
2. **Cognitive Dual-System Triage (System 1 + System 2)**:
   - **Pass-0 Tool Bypass ($< 50\ \mu\text{s}$)**: Pure Rust regex and AST parser intercepts arithmetic, JSON validation, and deterministic conversions without using any neural weights or VRAM.
   - **Pass-1 Semantic Intent Router**: A ModernBERT encoder (`Laya 421M`) projects queries into a 5D intent vector $D = [G, S, U, R, C]$ in $\le 12\text{ ms}$, dispatching to System-1 (fast drafter) or System-2 (deliberative MoE).
3. **Optional Looped Transformer (`tinymoe` / Weight-Tied Checkpoints Only)**:
   - Strictly scoped to `tinymoe` (`models/tinymoe`) and explicitly weight-tied recurrent checkpoints (`--looped`); **never** injected into non-looped pretrained models (`OLMoE-1B-7B`, `Qwen3-30B-A3B`), which execute their native layer topologies directly without synthetic phase shifts.
   - On weight-tied recurrent checkpoints, **Adaptive Computation Time (ACT)** exits early ($\tau_{\text{loop}} < 0.045$) on simple tokens, **Input Embedding Anchor Re-Injection** anchors latent state, and **Schur Phase-Shift Routing** ($\theta_k = \theta + k \frac{\pi}{K}$) diversifies expert selection across loops.

---

## Table of Contents

1. [The 3 Core Architectural Pillars](#the-3-core-architectural-pillars)
2. [Local Model Inventory (`C:\onep\models`)](#local-model-inventory-conepmodels)
3. [Quick-Start Guide: How to Run Everything](#quick-start-guide-how-to-run-everything)
4. [Master 12-Step Execution Lifecycle](#master-12-step-execution-lifecycle)
5. [The 10 Mathematical Stability Methods](#the-10-mathematical-stability-methods)
6. [The 9-Axis BSM Optimization Matrix](#the-9-axis-bsm-optimization-matrix)
7. [The 10 Adversarial MoE Risks (R1–R10) & Technical Defenses](#the-10-adversarial-moe-risks-r1r10--technical-defenses)
8. [Module Tree & Codebase Map](#module-tree--codebase-map)

---

## The 3 Core Architectural Pillars

```mermaid
flowchart TD
    subgraph Pillar1 ["Pillar 1: Cognitive Dual-System Gateway"]
        VoiceIn["Voice Input (Microphone)"] --> Ears["Ears (STT): Whisper Large V3 Turbo\n(809M params, 1.51 GB)"]
        VoiceIn2["Text Prompt"] --> Pass0["Pass-0: ToolBypassRouter (<50µs)\n(Arithmetic / JSON / Radix)"]
        Ears --> Pass0
        Pass0 -->|"Bypass Hit"| DirectOut["Instant Rust Output (0 VRAM, 0 FLOPs)"]
        Pass0 -->|"Miss"| Pass1["Pass-1: Laya 421M ModernBERT (~12ms)\n5D Intent Appraisal D = [G, S, U, R, C]"]
    end

    subgraph Pillar2 ["Pillar 2: Multi-Tier Inference Hierarchy"]
        Pass1 -->|"Chat / Fast Draft"| S1["System 1 Drafter: Qwen2.5-Coder-1.5B\n(100% in VRAM, 140+ tok/s)"]
        Pass1 -->|"Daily Code / Math"| S2Fast["System 2 Fast MoE: OLMoE-1B-7B\n(Native 16 Layers, 64 Experts, 1.3B Active)"]
        Pass1 -->|"Heavy Architecture"| S2Heavy["System 2 Heavy MoE: Qwen3-30B-A3B\n(Native 48 Layers, 128 Experts, ~3B Active)"]
        TinyMoE["Weight-Tied / Test Unit: tinymoe\n(40M Params, Optional --looped Checkpoint)"] --> LoopedCore["Optional Looped Core (tinymoe / Weight-Tied Only)\nACT Halting + Schur Phase Shift"]
    end

    subgraph Pillar3 ["Pillar 3: Native BSM Streaming & Audio Output"]
        S2Fast --> NativeBSM["Native 4-Tier BSM Execution\n(Direct GPU or Registered IoRing Streaming)"]
        S2Heavy --> NativeBSM
        NativeBSM --> StreamTokens["Streaming Token Output"]
        LoopedCore --> StreamTokens
        S1 --> StreamTokens
        StreamTokens --> Mouth["Mouth (TTS): Kokoro-82M\n(100% CPU, 0 MB VRAM, <100ms)"]
        Mouth --> VoiceOut["Natural Voice Output (Speaker)"]
    end
```

---

## Local Model Inventory (`C:\onep\models`)

All models are stored locally in `C:\onep\models`, running 100% offline without telemetry or external network calls:

| Role in Pipeline | Model Name | Parameters (Total / Active) | Local Path | Disk Space | Where it Runs |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Mouth (TTS)** | `hexgrad/Kokoro-82M` | 82 Million (100%) | C:\onep\models\kokoro-82m | **0.34 GB** | **100% on CPU** (0 MB VRAM) |
| **Ears (STT)** | `openai/whisper-large-v3-turbo` | 809 Million (100%) | C:\onep\models\whisper-large-v3-turbo | **1.51 GB** | GPU / CPU (<180 ms transcription) |
| **System 1 Drafter** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.54 Billion (100%) | C:\onep\models\qwen2.5-coder-1.5b | **2.89 GB** | **100% in GPU VRAM** (140+ tok/s) |
| **System 2 MoE (Fast)**| `allenai/OLMoE-1B-7B-0924-Instruct` | 6.9 Billion / 1.3B Active | C:\onep\models\olmoe-1b-7b | **12.89 GB** BF16 + **3.92 GiB** `Q4_K_M` GGUF | Direct GPU `Q4_K` (fits `6.13 GB` usable VRAM) or capped NVMe streaming |
| **System 2 MoE (Heavy)**| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 30.5 Billion / 3.3B Active | C:\onep\models\qwen3-30b-a3b | **18.6 GB** `Q4_K_M` GGUF | 4-Tier Streaming (`6.13 GB` VRAM HOT + `~10–14 GB` RAM WARM + NVMe COLD) |
| **Test Reference Unit**| `tinymoe` (Mixtral layout) | 40 Million / 10M Active | [models/tinymoe](models/tinymoe) | **0.44 GB** | GPU VRAM Unit Test Fixture |

> **Verified Phase 0 & Phase 1A Hardware & Baselines (RTX 5060 8 GB SM 12.0 + i7-14700HX + PCIe Gen5 x8 NVMe)**:
> - **Gate 0 GPU Vectorized PTX Kernel (`OLMoE Top-8 × [1024, 2048] × 3`, `Q4_K ld.global.v4.u32` Fused)**: **`0.143 ms` / layer** (**`198.5 GB/s`** effective GDDR BW, **`438.1 tok/s`** 16-layer MoE FFN ceiling), beating the `< 0.20 ms`/layer target and `llama-bench.exe` (`-ngl 99`: `276.76 tok/s`, `-ngl 4/5`: `57.69–60.86 tok/s`).
> - **Registered Win11 IoRing (`FILE_FLAG_NO_BUFFERING`) Cold NVMe & PCIe H2D**: up to **`55,780.3` 4K IOPS** at `QD = 48` and **`1.377–5.454 ms` (`2.59–3.83 GB/s`)** cold random reads across `DeepSeek` Shard 2 (`19.78 GB`); chunked WDDM H2D reaches **`22.88–24.11 GB/s`** under concurrent NVMe load.
> - **DDR5 (`> 64 MB` Rotating Pool) vs. L3-Cached AVX2 Cold Rescue (`16-SMT`) & Multi-Miss Math**:
>   - `OLMoE Q4_K (3.40 MiB)`: **`0.080 ms`** DDR5 (`0.040 ms` L3) vs `0.186 ms` H2D+GPU; `DeepSeek IQ2_XXS (10.0 MiB)`: **`0.375 ms`** DDR5 (`0.324 ms` L3) vs `0.540 ms` H2D+GPU; `DeepSeek Q4_K (19.9 MiB)`: **`0.471 ms`** DDR5 (`0.230 ms` L3, `2.05×` DDR5 gap) vs `1.015 ms` H2D+GPU.
>   - *Multi-Miss Scheduling Formula*: While single isolated experts run faster in DDR5 AVX2 on 16 SMT threads (0.080 ms for OLMoE Q4_K) than isolated H2D+GPU (0.186 ms), host CPU threads execute multi-miss batches sequentially ($M \times 0.080 \text{ ms} \approx 0.24\text{--}0.32\text{ ms}$ for 3–4 misses). Concurrently, PCIe DMA streams all $M$ experts in parallel over Gen5 x8 (~24 GB/s) while overlapping transfers with HOT GPU compute on resident experts. Dispatch governors evaluate total layer completion time $T_{\text{layer}} = \max(T_{\text{GPU,hot}}, T_{\text{DMA,miss}}) + T_{\text{comp,miss}}$ vs $T_{\text{GPU,hot}} + \sum_{m} T_{\text{CPU,miss}}(m)$.
> - **Phase 1A Native `OLMoE-1B-7B` Engine (COMPLETE & VERIFIED)**:
>   - 4096-aligned `.tefq` pack conversion via 4 MiB sequential `DirectIoReader` (`FILE_FLAG_NO_BUFFERING`) preserving exact `Q4_K`/`Q6_K`/`Q8_0`/`F32` tensors verbatim.
>   - Embedded GGUF BPE tokenizer, pre-RoPE `q_norm`/`k_norm` RMSNorm, NeoX split-half RoPE, unified 64-byte `IndirectDeviceDescriptor`, persistent GPU scratch, and on-device Top-8 accumulation.
>   - Parity: 3/3 exact token-for-token greedy match against `llama-completion.exe` on short prompts (chat, code, math); 100% exact character-for-character match on 96-token code generation.
>   - Direct GPU throughput: **`57.4–67.4 tok/s`** decode (**`69.5–70.5 tok/s`** prefill).
>   - Capped 4-Tier IoRing streaming (`--vram-cap-mb 1536 --ram-cap-mb 1024`): bit-identical generation, **`9.71 tok/s`** decode, 1436 real cold IoRing reads (5.48 GB streamed via unbuffered direct I/O, 0 Win32 Error 87).
> - **System-2 Heavy MoE Target (Approved Option A Pivot)**: Sourced `Qwen3-30B-A3B` (`qwen3moe`, `Q4_K_M`, `~18.6 GB`, 48 layers, 128 experts, Top-8 routing, ~3B active per token) after Pre-Gate 1B forensic audit revealed severe quantization/pruning semantic collapse in `DeepSeek-V4.1-Flash` (`IQ2_XXS` + 50% `GSQ-RCO`, archived in [`docs/audits/`](docs/audits/)). `Qwen3-30B-A3B` reuses Phase 1A's proven Standard GQA, pre-RoPE `q_norm`/`k_norm`, and `Q4_K`/`Q6_K` PTX GEMV kernels directly.
> - **Verification Suite**: **`159/159`** workspace tests pass (`cargo test --workspace`), **`0` warnings / `0` errors** under `cargo clippy --workspace --all-targets -- -D warnings`, and **`0` non-test `.unwrap()`/`.expect()`** calls.

* **Total Free Space Remaining on C: Drive**: **~554 GB free** of 951 GB.

---

## Quick-Start Guide: How to Run Everything

### 1. Autonomous Cognitive Terminal Chat (100% Offline, Zero Model Selection Needed)
`sri` operates autonomously via **Cognitive Dual-System Triage**. You never need to manually select a model—every prompt is automatically appraised and routed:
- **Pass-0 Tool Bypass ($< 1\text{ ms}$)**: Directly evaluates math equations (e.g. `sqrt(144) + 50`), JSON syntax validation, and radix conversions with zero neural FLOPs and zero VRAM.
- **System-1 Fast Drafter (`Qwen 2.5 Coder 1.5B`)**: Automatically handles conversational queries, code drafting, and rapid answers at 140+ tok/s.
- **System-2 Sparse MoE (`OLMoE-1B-7B` / `Qwen3-30B-A3B`)**: Automatically engages for multi-step algorithmic reasoning, deep math proofs, concurrency, and complex logic via native 4-tier BSM sparse MoE execution (optional `--looped` recurrent depth is reserved strictly for `tinymoe` and explicitly weight-tied checkpoints).

#### Run Interactive Terminal:
```powershell
python C:\onep\chat.py
```

#### Interactive Commands & Inline Modifiers:
- **Automatic Triage**: Just type your prompt naturally (e.g., `hi` routes to S1; `Write a lock-free queue with atomic acquire-release` routes to S2).
- **Inline Force System-2**: `/s2 <your prompt>` or `/deepseek <your prompt>` forces immediate deep deliberative reasoning.
- **Inline Force System-1**: `/s1 <your prompt>` forces fast drafting.
- **Mode Switching**: Type `/auto` (default), `/s1` (lock S1), or `/s2` (lock S2).
- **Voice Speech Toggle**: Type `/voice` to turn voice speech (Kokoro-82M TTS) ON or OFF.
- **System Telemetry**: Type `/status` to view active memory headroom and model states.
- **Screen & Session**: `/clear` to clear the screen; `/exit` to quit.

#### Heavy Prompts Designed to Trigger System-2 Deliberation:
1. **Concurrency & Memory Ordering**:
   ```text
   /s2 Write a production-grade, cache-line-padded lock-free bounded MPMC (Multi-Producer Multi-Consumer) ring buffer queue in C++20. Requirements: 1. Use std::atomic with explicit memory ordering (acquire, release, relaxed) - do not use std::memory_order_seq_cst everywhere. 2. Prevent false sharing using alignas(hardware_destructive_interference_size). 3. Handle ABA prevention with sequence counters. 4. Include enqueue() and dequeue() methods with return status (success / full / empty). 5. Explain step-by-step why your memory barriers guarantee zero data races.
   ```
2. **Mathematical Proof & Spectral Decomposition**:
   ```text
   /s2 Prove that the Schur complement of a block diagonally dominant symmetric positive-definite matrix retains strict diagonal dominance, and derive the condition number bound kappa(S) in terms of the original matrix block norms.
   ```
3. **Distributed Systems Architecture**:
   ```text
   /s2 Architect a distributed Raft consensus log compaction engine with zero-copy snapshot streaming, atomic state transitions, split-brain quorum safety proofs, and formal invariant verification.
   ```

---

### 2. Standalone Compiled Engine (`sri.exe`)

#### Build, Lint & Run Workspace Verification:
```powershell
cd C:\onep\new\baseairouting
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release
```
*(Binary built at `target\release\sri.exe`)*

#### Run Hardware Doctor & Live Phase-0 Micro-Profiler:
Audits live RAM/VRAM (`AP-01`), Windows WDDM reserve (`768 MB`), `AP-04` pinned `STAGE` cap, P/E-core topology, PCIe Gen5 x8 H2D, registered Win11 IoRing cold reads, AVX2 `SpinBarrier` GEMV, and RTX 5060 `ld.global.v4.u32` PTX throughput:
```powershell
.\target\release\sri.exe doctor
.\target\release\sri.exe phase0
```

#### Strategy Planner & Artificial Memory-Cap Stress Testing:
Checks whether a model fits Direct GPU residency or requires 4-tier NVMe streaming, supporting `--vram-cap-mb` and `--ram-cap-mb` for bounded streaming stress tests:
```powershell
.\target\release\sri.exe can-run C:\onep\models\olmoe-1b-7b\olmoe-1b-7b-0924-instruct-q4_k_m.gguf
.\target\release\sri.exe plan C:\onep\models\olmoe-1b-7b\olmoe-1b-7b-0924-instruct-q4_k_m.gguf --vram-cap-mb 1536 --ram-cap-mb 1024
```

#### Run Standalone Forward Inference:
Runs full forward inference without Python or external runtimes:
```powershell
.\target\release\sri.exe generate --model models/tinymoe --prompt "The future of artificial intelligence is" --max-tokens 32
```

#### Launch Mission Control 2.0 Web Dashboard & MCP Tool Server:
```powershell
.\target\release\sri.exe serve
```
- **Live Web UI**: Open browser to **`http://127.0.0.1:8080`**
- **Prometheus Telemetry**: **`http://127.0.0.1:8080/metrics`**
- **Model Context Protocol (MCP)**: `POST http://127.0.0.1:8080/jsonrpc`

#### Run 50-Prompt System-1 / System-2 Triage Benchmark (Simulated TinyMoE Fixture):
Compares "Always System-2" vs dynamic cognitive triage across 50 labeled prompts:
```powershell
.\target\release\sri.exe bench-triage --model models/tinymoe --prompts data/triage_prompts.jsonl
```

#### Run Combinatorial Pareto Sweep (Simulated TinyMoE Byte-Accounting):
Ablates the 9-axis BSM matrix and generates [docs/PARETO_SIMULATED.md](docs/PARETO_SIMULATED.md) (simulated; [docs/PARETO.md](docs/PARETO.md) has the measured speeds) and [results.csv](results.csv):
```powershell
.\target\release\sri.exe sweep --model models/tinymoe --space sweep.json --budget-runs 15 --out results.csv
```

#### Convert Monolithic Checkpoint to Page-Aligned TEFQ Shards:
Packages weights into 4096-byte aligned contiguous `.tefq` files with SHA-256 integrity digests:
```powershell
.\target\release\sri.exe convert --model C:\onep\models\olmoe-1b-7b --out C:\onep\models\olmoe_tefq
```

---

## Master 12-Step Execution Lifecycle

When an input query enters `sri`, it traverses a deterministic 12-step execution lifecycle:

```text
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 1: REQUEST INGESTION & COGNITIVE APPRAISAL (src/lib.rs, src/semantic.rs, src/adaptive.rs)                   │
 │         - Tokenizes UTF-8 input prompt into continuous token activation vector x ∈ ℝ^D                          │
 │         - Evaluates EDME intent space projection, cognitive entropy & routes across model cascade               │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 2: PERSISTENT PREFIX KV MATCHING & PREFILL BYPASS (src/prefix_kv.rs)                                       │
 │         - Evaluates x against SSD-backed HNSW Index (Cosine similarity threshold θ ≥ 0.92)                      │
 │         - Faults cached KV activations via async OS DMA (prefill bypass pending real sri bench verification)    │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 3: SELF-ATTENTION, PYTHAGOREAN POOLING & SWA BOUNDED REPLAY (src/kv_cache.rs, src/prefix_kv.rs)            │
 │         - Projects Query-Key-Value: a = W_attn · x                                                              │
 │         - Evaluates Triple-Gated Pythagorean Key Variance Restoration Factor γ to preserve softmax temperature   │
 │         - Enforces Sliding Window W=256 with Bounded Replay B=128 (𝒪(W+B) memory footprint)                    │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 4: RESIDENT SKIM & REAL-SCHUR DIRECTION PROBE (PASS 0) (src/sparse.rs, src/import.rs, src/cuda_sparse.rs)  │
 │         - 0 NVMe I/O | VRAM-Pinned Real Schur Compass: M_e = Q T Q^T with quasi-triangular T                    │
 │         - Evaluates Nilpotent-Augmented Resonance: Ψ_e(a) = ∑ √(r_{e,k}² + ν_{e,k}²) (u_{e,k}² + v_{e,k}²)      │
 │         - Synthesizes Preview Direction y^(0) = ∑ g_e · Compass_e (Strictly isolated from progressive accumulator)│
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 5: ROUTER GATING & LOOK-AROUND SHARD RANKING (PASS 1) (src/sparse.rs, src/os_prefetch.rs)                 │
 │         - Evaluates router gate softmax; selects Top-K active experts                                           │
 │         - Evaluates boundary margin Δg = g_(K) - g_(K+1). If Δg < 0.08, triggers proactive (K+1)-th prefetch    │
 │         - Computes Alignment Score(e, b) = |cos(μ_{e,b}, y^(0))| · γ_{e,b} over d_ff hidden neuron shards       │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 6: 4-TIER HARDWARE MEMORY STREAMING & ASYNC STAGING (crates/sri-hal, src/budget.rs, src/os_prefetch.rs)    │
 │         - Checks live HOT VRAM Pinned Cache (W-TinyLFU with 1.25x Hysteresis Eviction Barrier)                  │
 │         - Pages cold shards via Win11 Registered IoRing (FILE_FLAG_NO_BUFFERING) / POSIX O_DIRECT / prefetch     │
 │         - Concurrently streams weights over PCIe via AP-04 bounded STAGE ring & dual CUDA streams               │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 7: FUSED IN-REGISTER SwiGLU & INDIRECT PTX EXECUTION (src/cuda_sparse.rs, src/kernels.ptx)                │
 │         - In-place swaps of 64-byte IndirectDeviceDescriptor (crates/sri-hal/src/lib.rs, 0 Graph invalidations) │
 │         - PTX Kernel fused_swiglu_matvec_q4 evaluates SiLU(W1 x) ⊙ W3 x in registers, accumulates into W2       │
 │         - Bypasses ~56 KB of intermediate global memory DRAM writes per expert                                  │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 8: PROGRESSIVE BUTTERFLY SHARD ACCUMULATION & EARLY EXIT (PASS 2) (src/sparse.rs, src/stability.rs)       │
 │         - Accumulates ranked Q4_0 shards in double-precision f64 buffer: y^(s) = y^(s-1) + g_e · Dequant(W2) · FFN │
 │         - Telescoping Error-Feedback Quantization (TEFQ) cancels rounding residuals across sequential shards    │
 │         - Evaluates Bit-Exact 5-Stage Warp Shuffle Butterfly Reduction (shfl.sync.down.b32 matching CPU fold)   │
 │         - Checks Early-Exit Criterion: ||y^(s) - y^(s-1)||_2 / ||y^(s)||_2 < τ (Mode A early exit vs Mode E)   │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 9: POST-EXIT SPECTRAL ENERGY RESTORATION (src/stability.rs, src/sparse.rs)                                 │
 │         - Measures evaluated spectral radius fraction: ρ_S = (∑_{b∈S} γ_b) / (∑_{b∈B} γ_b)                      │
 │         - Rescales vector by Pythagorean Restorer Factor: y_final = y^(S) · (1 / √ρ_S)                          │
 │         - Completely eliminates -24.8% inter-layer activation decay, stabilizing RMS norm within +0.12%         │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 10: MULTI-LAYER LYAPUNOV PRECISION CONTROL & KEYFRAME ANCHORS (src/budget.rs, src/stability.rs)           │
 │          - Updates Discrete Lyapunov Error Accumulator: ℰ_cum(ℓ) = ℰ_cum(ℓ-1) + ||Δy_ℓ||_2 / ||y_ℓ||_2          │
 │          - Dynamically collapses downstream τ_{ℓ+1} = τ_base · max(0, 1 - ℰ_cum / ℰ_max) towards Mode E         │
 │          - Periodic 32-Token Mode-E Keyframes & Syntax Guardrail Clamping unconditionally resets τ = 0.0        │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 11: AST & DELIMITER STRUCTURAL GUARDRAILS (src/guardrail.rs)                                               │
 │          - Stack-based state machine verifies balanced opening/closing AST delimiters ({, [, ()                │
 │          - SymbolTable literal alignment patches drifted variables, identifiers, and syntax keywords            │
 └───────────────────────────────────────────────┬─────────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 12: TOKEN EMISSION, MULTI-PROTOCOL SERVING & TELEMETRY (src/server.rs)                                    │
 │          - Emits sampled token over OpenAI-compatible REST/SSE streams (/v1/chat/completions, /v1/efpe/infer)   │
 │          - Broadcasts 60 Hz hardware telemetry (cache hits, complex eigenvalues, phasor radar, Lyapunov error)  │
 └─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## The 10 Mathematical Stability Methods

1. **Adaptive Computation Time (ACT) via Relative $\tau$-Convergence (`tinymoe` / Weight-Tied `--looped` Only)**:
   $$\frac{\|h^{(k)} - h^{(k-1)}\|_2}{\|h^{(k)}\|_2} < \tau_{\text{loop}}$$
   Halts recurrent computation dynamically on weight-tied checkpoints: trivial tokens exit at Loop 1 ($1\times$ compute); difficult code/logic iterates to Loop $K$ ($K\times$ thinking depth). Disabled on standard non-looped pretrained models (`OLMoE-1B-7B`, `Qwen3-30B-A3B`).
2. **Pythagorean Activation Variance Restoration ($\gamma_{\text{restore}}$)**:
   $$\gamma_{\text{restore}} = \frac{1}{\sqrt{\rho_S}} = \sqrt{2 \cdot \frac{\|k_1\|^2 + \|k_2\|^2}{\|k_1+k_2\|^2}}$$
   Restores activation energy after partial early stopping or key pooling, eliminating the $-24.8\%$ inter-layer activation decay and preserving softmax temperature sharpness.
3. **Input Embedding Anchor Re-Injection (Weight-Tied `--looped` Only)**:
   $$h^{(k)} = \operatorname{RMSNorm}(h^{(k-1)}) + \frac{\alpha}{\sqrt{k+1}} x$$
   Anchors recurrent activations back to the original token embedding $x$ on weight-tied checkpoints, preventing hallucinations and representational collapse during deep iterative passes.
4. **Real-Schur Directional Compass with Phase Shift ($\Delta \theta_k$, `--looped` Only)**:
   $$\theta_k = \theta + k \cdot \frac{\pi}{K}$$
   Decomposes expert weights $M_e = Q T Q^T$ with complex eigenvalues $\lambda = \alpha \pm i\beta$ and angle $\theta = \operatorname{atan2}(\beta, \alpha)$. Modulates expert routing per loop exclusively on weight-tied `--looped` runs, preventing router collapse without perturbing pretrained non-looped routers.
5. **Submodular Cache-Biased Draft Routing**:
   $$\Delta s_e = \lambda_{\text{cache}} \cdot \mathbb{I}[e \in C_{\text{VRAM}} \cup \bigcup_{j < t} A_j]$$
   Biases speculative draft tokens to reuse experts already loaded in GPU memory, shrinking the speculative expert union by $26.2\% - 45.3\%$.
6. **Discrete Lyapunov Precision Governor**:
   $$\mathcal{E}_{\text{cum}}(\ell) = \mathcal{E}_{\text{cum}}(\ell-1) + \frac{\|\Delta y_\ell\|_2}{\|y_\ell\|_2}, \quad \tau_{\ell+1} = \tau_{\text{base}} \cdot \max\left(0, 1 - \frac{\mathcal{E}_{\text{cum}}}{\mathcal{E}_{\text{max}}}\right)$$
   Guarantees numerical stability across deep layers by dynamically forcing exact Mode E accumulation ($\tau \to 0$) when distortion accumulates.
7. **Sliding Window Attention (SWA) with Bounded Replay**:
   Caps active KV-cache footprint to $W=256$ window $+ B=128$ persistent replay sinks, maintaining $\mathcal{O}(W+B)$ memory overhead independent of context length.
8. **Telescoping Error-Feedback Quantization (TEFQ)**:
   $$R^{(b+1)} = R^{(b)} - \operatorname{Dequant}(Q^{(b)})$$
   Telescopes residual quantization errors across sequential blocks, preventing quantization noise accumulation across iterative passes.
9. **Fused In-Register SwiGLU PTX Kernel**:
   Evaluates $\operatorname{SiLU}(W_1 x) \odot W_3 x$ inside 32 GPU registers, accumulating directly into $W_2$ with 0 global DRAM roundtrips.
10. **Structural AST & Delimiter Pushdown Automaton**:
    Stack-based grammar state machine tracking bracket nesting and identifier literals, clamping $\tau = 0.0$ when emitting structural code or JSON tokens.

---

## The 9-Axis BSM Optimization Matrix

| Axis | Lever Name | Candidate Values | Production Default | Physical Rationale |
| :---: | :--- | :--- | :---: | :--- |
| **A** | **Weight Precision** | `FP32`, `Q8_0`, `Q4_0`, `Q4_K`, `IQ2_XXS`, `SpectralMixedTEFQ` | `BlockQ4_K` / `IQ2_XXS` | Slashes expert byte footprint from 4.0 B/W to 2.06–4.50 B/W. |
| **B** | **Residency Policy** | `Lru`, `Lfu`, `WTinyLfuHysteresis`, `LearnedPinning` | `LearnedPinning` + `WTinyLFU` | Pins top-2 calibration experts in VRAM; protects against eviction thrashing. |
| **C** | **Anticipatory Prefetch** | `None`, `RouterLookahead`, `MarginHesitation`, `EcoreMarkovMlp` | `MarginHesitation` + `EcoreMarkovMlp` | Overlaps PCIe DMA transfers via `<15 µs` Schur/margin ($\Delta g < 0.08$) + `<50 µs` `<1 MB` E-core `[16..=27]` Markov/MLP predictor. |
| **D** | **Storage I/O Engine** | `MmapStandard`, `MmapPrefetch`, `DirectIoAligned` | `DirectIoAligned` | 4096-byte aligned unbuffered Direct I/O eliminates OS page cache stalls. |
| **E** | **Compute Placement** | `AllGpu`, `CpuColdRescue`, `SplitHybrid` | `AllGpu` | Evaluates active experts entirely in VRAM staging ring. |
| **F** | **Partial Compute** | `FullExpert`, `EfpeModeA`, `LayerSkip` | `EfpeModeA` ($\tau = 0.045$) | Early-exits on low-entropy tokens (speedup claim removed pending real `sri bench` reproduction per `SRI_MASTER_ROADMAP` §1.8). |
| **G** | **Attention Footprint** | `FullKv`, `StreamingSinks`, `SnapKv`, `KiviQ4Q2`, `MlaLatent` | `MlaLatent` / `StreamingSinks` | Compresses KV heads by $85\%-96.5\%$ into 512-dim latent space. |
| **H** | **Decoding Strategy** | `Greedy`, `NGramSpeculative`, `EagleMtp`, `CacheBiasedUnion` | `CacheBiasedUnion` | Maximizes speculative acceptance rate while preventing expert bloat. |
| **I** | **Stability Guards** | `None`, `KeyframeModeE32`, `LyapunovTau`, `EntropyAnchor` | `KeyframeModeE32` + `LyapunovTau` | Periodically resets $\tau = 0.0$ to guarantee zero long-sequence activation drift. |

---

## The 10 Adversarial MoE Risks (R1–R10) & Technical Defenses

| Risk Code | Adversarial MoE Risk Description | Unchecked Failure Mode | SRI Architectural Defense | Measured Empirical Validation |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | **Speculative Union Bloat** | Draft models generate divergent expert requests, causing speculative union size to explode toward $E$. | **Submodular Cache-Biased Draft Routing + TSV**: Adds affinity bonus $\Delta s_e$ to resident experts; evaluates singleton tail via Pass-0 surrogates. | Slashes draft union cardinality by **26.2%**; cuts verification bytes by **45.3%**. |
| **R2** | **Compounding Early-Exit Decay** | Progressive early-exit errors compound across 32+ layers, causing activation collapse. | **Discrete Lyapunov Precision Controller + TEFQ Sharding**: Tightens $\tau$ proportionally to cumulative distortion $\mathcal{E}_{\text{cum}}$. | Limits long-sequence RMS drift to **+0.12%** across 2,048 tokens; avoids catastrophic decay. |
| **R3** | **Non-Normal Operator Amplification** | Non-symmetric SwiGLU operators cause transient amplification along non-orthogonal eigenspaces. | **Nilpotent-Augmented Real Schur Compass ($\Psi_e(x)$)**: Evaluates row norm $\nu_{e,k} = \|N_{e,k,:}\|_F$ alongside rotation amplitude $r$. | Maintains Spearman correlation $\rho = 0.951$ with 0 NVMe disk transfers. |
| **R4** | **Attention Temperature Flattening** | KV compression reduces key vector norm variance, flattening softmax attention distributions. | **Closed-Form Pythagorean Variance Restorer**: Multiplies pooled keys by $\gamma = \sqrt{2(\|k_1\|^2 + \|k_2\|^2)/\|k_1+k_2\|^2}$. | Preserves attention sharpness; entropy drift strictly bounded within $\pm 0.03$. |
| **R5** | **GPU/CPU Associativity Divergence** | Floating-point non-associativity creates drift between CPU loops and GPU warp shuffles. | **Bit-Exact 5-Stage Butterfly Tree Reduction**: Implements identical binary folding (offsets 16, 8, 4, 2, 1) across CPU and PTX. | Numerical agreement verified within **$\le 1\text{ ULP}$** bit-for-bit. |
| **R6** | **NVMe Page-Fault Jitter** | Demand page faults during token generation stall GPU execution by up to 15 ms. | **Page-Aligned Direct I/O (`DirectIoReader`) + SSD Prefix Cache**: Bypasses OS page cache using 4096-byte aligned DMA buffers. | Zero synchronous page fault stalls on `DirectIoReader` / IoRing; prefix-KV bypass claim removed pending real `sri bench` reproduction per `SRI_MASTER_ROADMAP` §1.8. |
| **R7** | **CUDA Graph Invalidation Under MoE** | Changing pointer arguments invalidates captured CUDA Graphs, forcing costly recaptures. | **64-byte `IndirectDeviceDescriptor` (`crates/sri-hal/src/lib.rs`) + `ScratchPool`**: `#[repr(C, align(16))]` 64-byte descriptor structs read by PTX kernel via single indirection. | **0 CUDA Graph invalidations**; 0 heap allocations across continuous decode loops. |
| **R8** | **Cache Thrashing Under Topic Shifts** | Workload shifts cause rapid eviction of frequently re-used reasoning experts. | **W-TinyLFU Windowed Aging + 1.25× Hysteresis Barrier**: Ages counters right (`count >>= 1`) every 128 tokens; requires $1.25\times$ frequency barrier. | Prevents ping-pong eviction; maintains $> 80\%$ hit rate under shifting topic workloads. |
| **R9** | **Router Disagreement on Borderline Tokens** | Coarse predictors mispredict borderline tokens, evicting vital experts. | **Margin Hesitation ($\Delta g < 0.08$) + `<50 µs` E-core Markov/MLP Predictor**: Prefetches $(K+1)$-th runner-up expert on low margin alongside a `<1 MB` Markov/MLP macro-prefetcher on E-cores `[16..=27]` (throttled above `15%` waste). | Prefetch precision raised to $> 85\%$; prefetch waste throttled below $15\%$ (target $< 12\%$). |
| **R10** | **Knife-Edge Pipeline Stalls on Cold Misses** | Pipeline stalls when an un-cached cold expert is selected at decode time. | **Concurrent CPU-AVX2 Cold Rescue**: GPU evaluates resident hits while CPU evaluates cold miss in parallel, shipping 4 KB output. | Eliminates demand stalls; GPU avoids transferring multi-MB cold experts (3.40 MiB OLMoE, 10.0 MiB DeepSeek IQ2_XXS, or 19.9 MiB DeepSeek Q4_K) over saturated PCIe bus. |

---

## Module Tree & Codebase Map

```text
c:\onep\new\baseairouting\
├── Cargo.toml                            # Workspace root manifest (members: [".", "crates/sri-hal"])
├── IMPLEMENTATION_PLAN.md                # Verified Phase 0 summary & complete Phase 1A -> Phase 6 roadmap
├── results.csv                           # Old results of the removed 9-axis sweep
├── crates/
│   └── sri-hal/                          # Layer 1-5 HAL traits, SpinBarrier, PinnedBufferSlice<'a>, phase0 bench
│       ├── src/lib.rs                    # Patched HAL traits, RAII AlignedPageBuffer, 64B IndirectDeviceDescriptor
│       ├── src/windows_hal.rs            # WindowsHardwareProbe, QueryIoRingCapabilities, registered IoRing storage
│       ├── src/phase0_bench.rs           # Registered IoRing cold bench, AVX2 SpinBarrier, v4.u32 PTX benchmarks
│       └── tests/                        # concurrency_stress.rs, ioring_adversarial.rs, ptx_parity.rs
├── models/
│   ├── tinymoe/                          # Local reference MoE: Mixtral layout, 10 layers, 8 experts, 384 hidden
│   └── tinymoe_tefq/                     # 4096-byte page-aligned TEFQ expert shards and manifest.json
├── data/
│   └── triage_prompts.jsonl              # 50 labeled benchmark prompts for System-1 / System-2 triage
├── docs/
│   ├── GENERALIZED_ARCHITECTURE_SPEC.md  # 8-layer architecture diagram, HAL contracts, roofline & AP-04 equations
│   ├── MASTER_PROJECT_KNOWLEDGE_BASE.md  # Consolidated project design & hardware truths
│   ├── STATUS.md                         # Reality audit matrix with file:line citations (§1.2–§1.5)
│   ├── PARETO.md                         # Measured speeds of the real models
│   ├── PARETO_SIMULATED.md               # Simulated Pareto frontier report (TinyMoE, byte-accounting) from `sri sweep`
│   └── DESIGN_LOG.md                     # Empirical telemetry logs, mathematical proofs, and ablation tables
├── tests/
│   ├── budget_and_ap_enforcement.rs      # AP-01 floor matrix, AP-04 STAGE caps, --vram-cap-mb / --ram-cap-mb E2E
│   ├── direct_io_adversarial.rs          # DirectIoReader FILE_FLAG_NO_BUFFERING & 4096-byte tail read tests
│   ├── kernels_ptx_parity.rs             # src/kernels.ptx GPU vs CPU f32 parity suite
│   └── wikitext_sample.txt               # Perplexity evaluation corpus
└── src/
    ├── main.rs                           # CLI command routing (doctor, phase0, plan, can-run, generate, serve...)
    ├── lib.rs                            # Module exports and the Ollama router commands (route, solve, cascade)
    ├── maya/                             # The Maya app: accounts, goals, chat, Drive, desktop actions, models
    ├── local_model.rs                    # One interface for both engines; runs llama.cpp for .gguf models
    ├── server.rs                         # The local OpenAI-style API and the listener for the Maya page
    ├── tefq_engine.rs                    # The engine for converted (.tefq) models
    ├── tefq_store.rs                     # Keeps experts on the card, in memory or on disk
    ├── gpu_runtime.rs                    # Loads and runs the graphics card kernels
    ├── kernels.ptx                       # The kernels the engine uses
    ├── quant.rs                          # Q4_K, Q5_K, Q6_K, Q8_0, F16 and BF16 weights on the CPU
    ├── kv_cache.rs                       # The CPU chat memory of one layer
    ├── convert.rs                        # .gguf -> 4096-byte page-aligned .tefq packs + manifest
    ├── os_prefetch.rs                    # Page-aligned Direct I/O (FILE_FLAG_NO_BUFFERING)
    ├── budget.rs                         # Whether and how a model fits: Direct-GPU vs 4-tier streaming, AP-04 STAGE cap
    ├── doctor.rs                         # Live OS/CUDA/IoRing probe, WDDM margins, AP-01 floor checks
    ├── inspect.rs                        # Reads what a model is from its header (Safetensors and GGUF)
    ├── semantic.rs                       # Ollama router: embeddings, saved memories, learned gate
    ├── adaptive.rs                       # Ollama router: picks the models
    └── guardrail.rs                      # Ollama router: checks names and numbers in a drafted answer
```

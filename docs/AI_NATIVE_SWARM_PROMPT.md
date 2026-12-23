# Prompt: Maya v1.0 — one app, two spaces, three run modes, an AI-native agent swarm and graph-first routing (4 weeks)

Paste everything below the line into Claude Code, opened in `c:\onep\new\baseairouting`.

---

## 0. Your role and the goal

You are a principal systems architect and senior Rust and web engineer working in `c:\onep\new\baseairouting` (Rust crate `sri`, product name **Maya**, project name **baseairouting**). Maya is a local-first assistant: a Rust + CUDA mixture-of-experts engine, a local OpenAI-style server, and a web app in `ui/` (plain HTML, CSS and JS compiled in with `include_str!`; no TypeScript, no npm, no build step). The test laptop has an RTX 5060 with 8 GB of graphics memory, 16 GB RAM and Windows 11.

**Ship Maya v1.0 in 4 weeks as one app.** The user signs in, and the account decides the space: **Office** or **Personal**. Underneath both spaces sits one **AI-native agent swarm architecture** (the core shift: the software runs the work, not a chat widget on top of old screens):

1. **Central intelligence service.** Models (on this computer, on the user's own server, or online) and a router that picks one per task. Routing happens in software, by task. Maya does not depend on any single AI company.
2. **A swarm of specialised agents.** Each agent has one narrow job.
3. **An orchestration layer.** It turns a goal into a task graph and hands the steps to agents. Agents never message each other; they meet only on the **board** (section 4.7).
4. **A continuous governance loop.** It watches every agent live and learns which approaches work. It never learns its way past a safety rule.

**Three run modes, chosen by the user** (section 4.2):
- **Offline:** models downloaded to this computer, limited by its hardware.
- **Online:** no downloads. The user gives their own API key, or uses their own server. No hardware limit. (A Maya subscription with our own AI models and online support is future scope, not v1.0.)
- **Hybrid:** both. The router picks per step: this computer first, online when needed.

In every mode the **home** stays on the user's side: the board, the orchestrator, the governor, the router, the taste profile and every tool action (files, tests, the desktop). Only an agent's *thinking* (its model call) can move online, and it sees only its envelope.

**Graph first.** Every goal, task and piece of context is stored as a typed graph in the home. For each step, only the smallest subgraph that step's agent needs goes to its model (section 4.4).

**Mottos:**
- "The model suggests; the home decides."
- "Agents learn how; code decides what is allowed."
- "Send the smallest graph that does the job."
- "Thinking can move; the home stays."

**Emotions belong to the office agents only** (section 4.11). Maya never reads or stores a person's emotions. In the personal space Maya remembers **taste and habits** instead (section 4.12).

## 1. Read before you change anything

- `README.md` (Built vs Designed table, section 5b), `docs/STATUS.md`, `docs/REBUILD_PROMPT.md`, `AUDIT_REPORT.md` (38 findings, all fixed with tests)
- `src/maya/app.rs` (routes, `AppState`, `EngineQueue`, jobs, approvals, proposals, `retry_gpu`, `cloud_chat`), `src/server.rs` (`TefqServerState`, `/v1`, `SRI_API_KEY`), `src/main.rs` (`app`/`serve` start-up; today's only cloud switch is `MAYA_CLOUD_PROVIDER`)
- `src/maya/graph1/` (`graph.rs` with `TaskGraph`/`TaskNode`/`Claim`/`IrreversibleGate`, `ledger.rs`, `code_team.rs`, `run.rs`, `mood.rs`, `roles.rs`, `reputation.rs`, `review_bench.rs`, `bench.rs`, and `mod.rs` with the `Agent` trait), `src/maya/harness/`
- `src/maya/{jobs,computer,control,provider_router,gateway,scrub,vak,neel,drive,hub,style,bhav,profile,shree,accounts,crypto}.rs`. `crypto.rs` calls Windows' bcrypt.dll directly; use the same pattern for DPAPI.
- `src/triage.rs`, `src/guardrail.rs` (`PdaGrammarMasker`, `EntropyKeyframePolicy`), `src/semantic.rs` (HNSW `MemoryIndex`), `src/budget.rs`, `src/doctor.rs` (`DoctorEngine`, `DoctorReport`), `crates/sri-hal`, `src/tefq_engine.rs`
- `ui/index.html`, `ui/app.js` (everything lives inside `initShell()`), `ui/app.css`, `tests/ui_shell.js`
- `docs/graph/` is a map of the code (made by graphify), not task storage.

Then write a short **audit note**. It must cover:
- what you will reuse and what you will replace;
- **the exact file for each new module**;
- anything in this prompt that the code contradicts.

Wait for my OK before you start Week 1.

## 2. The product

### 2.1 One app, sign-in first
- **Sign-in page** (exists): password, emailed 6-digit code, passkeys. Keep it clean: Maya's name, one form, a clear error line.
- **First run asks what the user has, then plans with it.** Three short questions:
  - models on this computer (or download one, with its size shown first);
  - an API key (which provider);
  - your own server.

  The Doctor (section 4.6) checks this computer and recommends a mode: Offline if nothing online was given, Hybrid if a model fits and a key or server was given, Online if no model fits. The user can skip every question and change everything later in Settings.
- **Ask again only when needed.** Maya never asks for a key up front. When a step needs something the user hasn't given, Maya asks at that moment (section 4.2).
- **After sign-in, voice is on.** The microphone is ready (Whisper on this computer, or online speech-to-text in Online mode if the user allows it), Maya greets you in one short spoken sentence, and you can talk or type. Esc stops listening and speaking at once.
- The account kind decides the space; the server checks it on every request, and the UI only hides.
- Look: the black Ollama-style shell that exists today (`#000000`, one accent colour, only the panels scroll).

### 2.2 Office space
- **Office data stays in the office space.**
  - Documents and all information live under the office space folders. Team files are confidential by default (exists in `drive.rs`).
  - Nothing leaves except a minimal envelope (section 4.4) to an approved model. Confidential nodes go only to a provider an admin approved for confidential data.
  - An admin chooses the company's run mode, its API keys and its allowed providers. Employees use them without seeing the keys.
- **Documents to pictures for non-coders.** Any document (txt, md, csv, PDF, Word, Excel) becomes a chart, table, timeline or flow diagram plus a short summary. The Canvas does this today for txt, md and csv; DocWorker takes over.
- **A coder interface like Antigravity.** The Code page (explorer, tabs, search, outline, plan first, Apply or Undo) gets autonomous tasks run by the Coder and the Auditor.
- **Meetings, team chat, group projects:**
  - an online meeting recording or transcript becomes decisions and action items posted to a channel;
  - Slack-like channels (`hub.rs`);
  - group projects: a shared Drive folder plus a channel plus goals that the whole team can see.
- **No monopoly for any AI company.** The router picks a model per task type. Steps of one company workflow are split across providers, and each provider sees only one small envelope, so no AI company can rebuild the company's workflow or know-how.
- **Every employee has their own agents** (exists as "<employee>/coder-1" and similar). They coordinate with other agents, including other employees' agents, only on the board: shared goals, leases and evidence. These agents carry emotions (section 4.11).
- **Company logic (Vak)** decides what agents may do and who must approve. The goal is that agents run whole workflows by themselves, while a named person still approves anything that can't be undone or that leaves the company.

### 2.3 Personal space
- **Clean and easy:** talk first, a few big actions, no clutter.
- **Make an agent by talking:** "Every morning, give me the cricket news." Maya saves it as a named personal agent (a saved goal with its recipe, settings and where it runs) that you can run by voice, edit or delete.
- **User story 1 (no coding):** you sign in, press the mic and say "open YouTube and find me short videos that explain all of ML in 3 hours".
  - Agents run at the same time: one searches and ranks videos, one builds the plan to fit 3 hours, and one opens YouTube after **Allow once**.
  - Your taste shapes the result (section 4.12): calm and step by step, or a fast learner; your favourite video length; channels you liked before.
- **User story 2 (coding, Antigravity-style):** you are building your own website and hit a bug.
  - Agents read the whole project (compacted into context nodes), pinpoint the bug with evidence, and fix it in **your** coding style (measured by `style.rs`).
  - They write test cases and run them (opt-in, sandboxed), and you Apply or Undo.
- **Both stories work in all three run modes.** Section 4.7 walks through story 2 in Hybrid mode.
- **Compaction and hardware tuning:** the code and documents become small context nodes. Each step's context budget comes from its model's context length and, on this computer, from its memory (`ResolvedBudget`), so the work fits the hardware.
- **Local first.** By default most work runs on this computer. When a step truly needs a bigger model, only that step's minimal subgraph goes out.

## 3. What already exists: reuse it, don't rebuild it

| Area | Already built | Missing |
|---|---|---|
| Spaces and sign-in | Accounts (office/personal), PBKDF2 passwords, emailed codes, passkeys, separate space folders, admin, sessions that last while used | First-run mode chooser; voice greeting; personal agents |
| Central intelligence | SRI engine (OLMoE, Qwen3-MoE, Qwen3-Omni packs), GPU with processor fallback and a visible reason plus **Try the graphics card again**, `provider_router::plan`, `gateway.rs` (check, log, flag), `scrub.rs`, `budget.rs`, `doctor.rs`, `triage.rs`, `guardrail.rs` | Model list, switching, downloads, a model per task type, hardware panel |
| Run modes | The local engine; `MAYA_CLOUD_PROVIDER` as an on/off cloud switch; `SRI_API_KEY` on the server side; CNG crypto in `crypto.rs` | The first-run questions, the mode setting, encrypted API keys, the API-key and "My server" providers, asking at the right time, a placement for each agent and step, spend caps |
| Graph | `graph1::graph::TaskGraph`/`TaskNode` (cycle rejection, `Claim` leases, `IrreversibleGate`), `EvidenceBox`, `RuleLedger` | Context and policy nodes, typed edges, versions, a graph saved on disk, the extractor, the envelope, the board's patch and merge rules |
| Agents | Code team, `PythonChecks`, computer control with guards and `open_chat`, desktop actions, Learn (Curator), Digest (Scribe), Doc (Analyst), long-text reader (`harness/subagent.rs`), Canvas charts, `sri doctor` | One shared agent shape; the Doctor agent; web fetching for research |
| Orchestration and governance | Jobs, `EngineQueue`, harness hooks (`LoopBreaker`, watchdog, context guard), Allow once, approval cards, Vak rules, session flagging, egress log, `sri evolve`, reputation | Recipes, check-step rule, plan preview, permission tickets, limits, checkpoints, self-healing reroute, learning which recipe works |
| Office agent emotions | `mood.rs`, `roles.rs` personas, `shree.rs` verified steering for agents, `neel.rs` team graph from agent work, `review_bench.rs` | Moods for agents working across employees |
| Personal taste | `style.rs` (stated learning preferences, coding style measured locally) | Habits learned from actions, learning pace, a page to see and forget it |
| User emotions (to remove) | `bhav.rs` reads the user's text; Indra/Varuna in `profile.rs` shape replies to the user's mood; "read my mood" in chat | Week 1 removes these (section 5) |

## 4. Architecture

```
┌─ HOME: the user's space (this computer; for a company, its own Maya host) ─────────┐
│ Sign-in ─► Office | Personal                     voice · text · a file · code      │
│ Orchestrator ─► BOARD = Task & Context Graph + event log (one sequencer)           │
│ Governor   leases · tickets · limits · checks · approvals · checkpoints · learning │
│ Doctor     hardware · network · provider health       Taste      Egress log        │
│ Agents     Leader · Coder · Auditor · Researcher · Desktop · Doc                   │
│            (+ each employee's team, with moods, in the office)                     │
│            each reads a VIEW (its minimal subgraph) and writes a PATCH             │
│ Tools      files · tests · parsing · desktop = Tier 0, always here                 │
└───────────────────────────────┬────────────────────────────────────────────────────┘
                                │ Router: by task and run mode; health weights; self-healing
            ┌───────────────────┴───────────────────────┐
   Tier 1: your own models                    Tier 2: other companies' models
   SRI engine / local server (this computer)  your API keys (Maya subscription: future)
   My server (your own machine, /v1 + key)
   Everything that leaves this computer goes through the gateway: scrub → check → log → flag
```

### 4.1 Central intelligence service
- **Model list** (`src/maya/models.rs`, stored in `%LOCALAPPDATA%\maya\models.json`). Packs are found automatically.
  - Each entry has: id, label, kind, size, model type, price per 1,000 tokens (online), and a **Fits / Slow / Won't fit** badge from `ConstraintStrategyPlanner::can_run` (this computer only).
  - The kinds are `pack`, `local_server`, `my_server` and `api_key`.
  - Clients send only ids from this list, never a path or a URL.
- **One model interface, three implementations.** Extend the existing `graph1::Agent` trait (add streaming); don't add a second trait.
  1. **The SRI engine.**
  2. **Plain HTTP to a model server on 127.0.0.1** (Ollama, LM Studio, llama.cpp), reusing `ollama_request` and `read_http` from `src/lib.rs`.
  3. **HTTPS, OpenAI-compatible,** through Windows' WinHTTP (the `Win32_Networking_WinHttp` feature of the existing `windows-sys`, no new crate; ask me before you enable it). It is used for My server and API-key vendors (and later the Maya subscription). These differ only in URL, key and model list, and every call goes through `gateway.rs`.
- **Switching models while running.** Wait for the engine line to empty, drop the old model first (an 8 GB card holds one model), then load the new one. If the load fails, load the old one again. The harness, the picture setup and the agent emotion profile belong to one model and move with it.
- **Downloads** (Offline and Hybrid). The user picks a Hugging Face repository and file. Maya shows the exact size and asks first. The download can resume and its hash is checked; a mixture-of-experts GGUF is converted with `convert`. The **model health check** must pass before use: `TefqMoeEngine::analyze_text` scores `tests/wikitext_sample.txt`, and a very high score means a broken model, which is refused.
- **A model per task type,** set in Settings: chat, code, check, research, desktop, documents.
- **Hardware layer.** `GET /api/hardware` reports GPU, graphics memory, RAM, CPU, disk, current device and recent tokens per second (from `doctor.rs` and `sri-hal`). Loading takes its memory limits and context length from `ResolvedBudget`. Models never run hardware commands.

### 4.2 Run modes: Offline, Online, Hybrid

| Mode | The user provides | Thinking runs on | Limited by | What leaves this computer |
|---|---|---|---|---|
| Offline | Downloaded models (size shown, asked first) | This computer | Its hardware (Fits / Slow / Won't fit) | No model call, ever |
| Online | An API key, or their own server | The chosen online providers | Cost and network; no hardware limit | Only RoutingEnvelopes |
| Hybrid | Both | This computer first, online when a step needs it | Both | Only envelopes, only for the steps that need them |

- **Offline is strict.** The gateway refuses every model call that would leave this computer, and a test proves it.
  - Tools that need the internet by nature (web search, opening YouTube) still work, with a ticket.
  - A **"No internet at all"** switch blocks those too.
  - If a step needs more than this computer can run, Maya uses the best model that fits and labels the result "made with a smaller model", or pauses and asks. It never goes online on its own.
- **Online needs no model on this computer.** The engine is not loaded, which saves memory. Tier 0 (files, tests, parsing, the desktop) still runs here, because the data is here.
- **API keys.**
  - Entered in Settings and encrypted with Windows DPAPI (`CryptProtectData`/`CryptUnprotectData` from crypt32.dll, declared the way `crypto.rs` declares bcrypt; no new crate). They are stored in the account's space and read only by the gateway.
  - The UI shows only the last 4 characters. Keys never appear in a response, a log, an envelope or the board.
  - In the office only admins add keys.
- **Asking at the right time.** A step may need something the user hasn't given: a bigger model than fits, a key, or a server. Then the goal doesn't fail and doesn't go online by itself. The plan preview shows the choices for that step:
  - use the smaller model on this computer;
  - add an API key, or use My server (in Offline mode this changes the mode, so Maya says so);
  - skip the step.

  Maya can remember the answer for that agent as a stated taste item, so it asks once, not every time.
- **Maya subscription: future scope, not in v1.0.** It means our own AI models plus online support, for users who don't want to manage keys. v1.0 shows nothing about it. When it comes:
  - it is one more provider kind on the same HTTPS implementation, with the same gateway and envelope rules, so nothing in this design changes;
  - all of a subscriber's envelopes would pass through one party, so Maya Cloud must keep none of them. Plan that before launch.
- **My server ("your own space").**
  - A machine the user owns (a GPU box or a cloud computer they rent) running `sri serve` or any OpenAI-compatible server, with an API key, reached over HTTPS.
  - It counts as **your own** (Tier 1) for routing, and an admin may approve it for confidential office data. It still goes through the gateway, because it leaves this computer.
- **Spend.** A `PolicyNode` caps cost per goal and per month. Before an online goal starts, the plan shows its estimated cost. At the cap, Maya stops and asks.
- **Changing mode while goals run.** Finished steps stay, running steps finish where they are, and pending steps get a new placement.
- **Losing the network in Hybrid.** The Doctor notices. The router moves pending steps to this computer, and the UI says "Offline now, using this computer". In Online mode with no local model, the goal pauses and says why.

### 4.3 Task & Context Graph (the board's content, stored in the home)
Replace flat chat histories and whole-file prompt dumps with a typed graph per goal.

- **Node types.** Extend `graph1::graph::TaskNode`; don't make a second task type.
  - **`GoalNode`:** the user's intent (voice, text, document or code), with the space, the user and the time.
  - **`TaskNode`:** one executable step (`retrieve`, `analyze`, `patch_code`, `run_test`, `visualize_doc`, `desktop_action`, …). It holds:
    - status (`pending`, `running`, `verified`, `failed`, `stale`);
    - the owner lease (`Claim`) and the agent role;
    - the step budget, `irreversible` and its idempotency key (both exist);
    - its **placement**, planned and actual (section 4.6).
  - **`ContextNode`:** a compact artifact. Examples: a code symbol or chunk, a document section, a meeting decision, a taste item, a verified tool output, a review. It holds:
    - a source (path and range, or URL), a content hash and a size in tokens;
    - a `confidential` flag and its text (stored in the home only);
    - a **version**.

    Context nodes never change in place. A change is a new node that `SUPERSEDES` the old one.
  - **`PolicyNode`:** deterministic rules. Examples: confidential or not, approval gates, token, graphics-memory and spend caps, allowed providers, Vak rules.
- **Edge types:**
  - `DEPENDS_ON`: task → task;
  - `REQUIRES_CONTEXT`: task → context;
  - `CONSTRAINED_BY`: task → policy;
  - `PRODUCED_BY`: context → the task that made it;
  - `SUPERSEDES`: new version → old version;
  - `REVIEWS`: review → the node it checks.
- **Storage:** append-only JSON lines in the account's space.
  - `%LOCALAPPDATA%\maya\spaces\<kind>\<user>\goals\<id>.jsonl` holds the goal's events (node added, status changed, edge added, patch rejected). Each event has a sequence number from the home.
  - Replaying the file rebuilds the graph, so **this file is both the board and its checkpoint journal**.
  - Context nodes reused across goals (the project index, taste items) live in `context.jsonl` in the same space.
  - `shortcut:` JSON lines, read whole; move to SQLite (a new crate, so ask me first) when one space holds more than about 50,000 nodes.
- `TaskGraph::validate_and_build` (cycle rejection) runs on every new or changed plan. It gains one rule: **every work step has a check step**.

### 4.4 Minimal subgraph extractor: send only what is needed
Before any step's agent thinks, a **deterministic** extractor runs in the home, with zero model calls. It runs for local agents too, which also keeps prompts small for small models.
1. **Anchor** on the task step.
2. **Bounded walk.** Take only:
   - its direct `REQUIRES_CONTEXT` nodes;
   - the verified outputs of the tasks it `DEPENDS_ON`, one hop back;
   - its `PolicyNode` constraints;
   - the top-K other context nodes, ranked by hops plus relevance, within the step's token budget. Relevance comes from `semantic::MemoryIndex` when an encoder is set up, otherwise from word overlap (`shortcut:`).

   Only the newest version of each node is used.
3. **Lens.** Drop every node kind the agent's role may not see (section 4.6). Example: the Auditor never gets the Coder's reasoning.
4. **Privacy:**
   - **Personal:** whole repositories, personal files and the taste profile stay in the home. Thinking that runs outside this computer gets only the minimal, scrubbed subgraph, with placeholders that map back in the home.
   - **Office:** `PolicyNode` boundaries hold. Confidential nodes never go to a provider that isn't approved for them. Independent subgraphs of one workflow go to different providers by task type, with a cap per provider per goal (`shortcut:` 2), so no provider receives the whole company workflow.
5. **RoutingEnvelope:** the extracted subgraph serialised deterministically (sorted keys). It holds only:
   - the step's objective;
   - the minimal context nodes;
   - the constraints;
   - the shape of the reply expected.

   It never holds tool schemas, routing weights, keys, emotion data or the taste profile. The egress log records its hash, size and node ids, never its text.

### 4.5 Router: three tiers, the run mode, self-healing
Evaluate every task step at its boundary.
- **Tier 0, code only (no model), always in the home:** local code, syntax-tree parsing, file operations, test runs, `computer::parse`, and the bypass in `triage.rs`.
- **Tier 1, your own models**, in three steps up:
  1. the small model alone;
  2. the small model plus a check step, with its reply forced into one-line JSON by `guardrail::PdaGrammarMasker`;
  3. the big model.

  "Your own" means this computer, or My server.
- **Tier 2, other companies' models:** your API keys. A step reaches Tier 2 only when its difficulty, its number of dependent steps, or low confidence from Tier 1 calls for it. It gets the RoutingEnvelope only.
- **The run mode limits the tiers:**
  - **Offline:** Tier 0 and Tier 1 on this computer.
  - **Online:** Tier 0, My server and Tier 2.
  - **Hybrid:** everything, going up only as needed.

  The user's choices for each agent (section 4.6) narrow this further.
- **Signals for going up a tier:**
  - the `triage.rs` classifier;
  - uncertainty (`guardrail::EntropyKeyframePolicy`, plus the average probability of the chosen tokens added to the generate result);
  - a reply that doesn't parse;
  - a failed check;
  - the task type and urgency.
- **Self-healing.** Keep health weights for each provider and tool: average latency, failures and cost. When one fails, retry the step on the next healthy, allowed placement **without restarting the graph**; finished steps are never redone. After 3 failures in a row, skip that provider for 5 minutes (`shortcut:` constants).

### 4.6 Where each agent runs
An agent is three things:
- **a role;**
- **its thinking:** a model;
- **its hands:** tools.

An "online agent" means its thinking is online. Its hands and its memory stay in the home: the board, files, tests and desktop control never move online.

**Placement.** Every step records `Placement`, planned before it runs and actual after, on its `TaskNode`:
- `thinking`: one of
  - `None`, for Tier 0;
  - `ThisComputer(model)`;
  - `MyServer(id, model)`;
  - `Online { provider, model }`, through the user's API key;
- `hands`: always `Home`.

The graph view shows both values.

| Role | Job | Thinking, Offline | Thinking, Online | Thinking, Hybrid (Auto) | Its lens: what it may see |
|---|---|---|---|---|---|
| Leader | Picks the recipe, fills details, may propose a custom graph | Big local model | Online | Local; online for a custom graph or a long goal | The goal, recipe list, step results, taste lines (only when its thinking is local) |
| Coder | Writes patches | Local | Online | Small local, then big local, then online | The bug, the symbols involved, style rules, test output, reviews of its patch |
| Auditor | Checks work, passes or fails it | Tier 0 checks plus a local model in check mode | Tier 0 plus an online model from a different vendor than the worker's | Tier 0 always; the review uses a different model than the worker's | The objective, the output under review, check results. Never the worker's reasoning |
| Doctor | Hardware, network and provider health; suggests placements | Code only (a small local model may word its advice) | The same, always local | The same | Numbers only (memory, temperature, speed, health weights). Never task content |
| Researcher | Searches, ranks, reads | Local, plus web tools | Online, plus web tools | Ranks titles locally; reads long pages online if needed | The question, the titles, the chosen pages |
| Desktop | Operates apps on the screen | Local | Local by default. Screen pictures go online only with "Allow for this goal", and never for office confidential screens | Local | The current screen and the step |
| Doc | Summaries and charts | Local | Online | Local; online for big documents | Only the document parts it needs |

The orchestrator, governor, extractor and router are code, not agents. They are the home.

- **Auditors are independent.** When more than one model is available, the Auditor's model must differ from the model of the step it checks (in Online, a different vendor too). In Offline with only one model, it uses the check-mode prompt plus Tier 0 checks, and the step's card says "checked by the same model".
- **The user decides where agents run:**
  - **Settings → "Where AI runs":** the mode, plus a table of agents. Each agent has Auto, This computer, My server or Online (my key). Choices the mode doesn't allow are greyed out with the reason.
  - **For each goal, a plan preview** shows a placement chip on every step, and the estimated cost of the online ones. The user can change a step's placement before Start. The preview appears when a goal will send anything online or cost money, or when "Always show the plan first" is on; otherwise the goal starts at once.
  - **Office:** the admin's allowed providers limit every employee's choices.

### 4.7 The board: where agents meet and how they change the graph
Agents never message each other. The only meeting place is the **board**: the goal's Task & Context Graph and its event log, held by the home. This is the same whether an agent thinks on this computer, on My server or online.

1. **Read: a view through a lens.** Before a step runs, the extractor builds its agent's view: the minimal subgraph (section 4.4), filtered by the role's lens. Each node in the view carries its version.
   - Agents thinking on this computer get the view as Rust values.
   - Agents thinking elsewhere get it as the RoutingEnvelope.
2. **Write: a patch, never a direct edit.** The agent's reply is parsed (masker plus Rust checks) into a `GraphPatch`. A patch holds its task id, its lease id, the node versions it read, and a short list of operations. Which operations a role may use:
   - **`AddContext`** (any agent, for its own task): a new context node, `PRODUCED_BY` its task.
   - **`Supersede`** (only the task that produced the node, or a revise task for it): a new version of a node.
   - **`AddReview`** (Auditor): pass or fail, reasons and evidence, `REVIEWS` the target. It never edits the target.
   - **`ProposeTasks`** (Leader): new task nodes and edges, checked by `validate_and_build`.
   - **`NeedContext`** (any agent): asks for more by a query. The extractor decides what to add, within the budget.
   - **`SuggestPlacement`** (Doctor): move a pending step to another allowed placement.
   - **`Signal`** (any agent): blocked, or needs approval. In the office it can also be a mood signal, which stays on the board and never goes into an envelope.

   Status changes (`pending → running → verified | failed`) are never part of a patch. Only the governor sets them.
3. **Merge: the governor, one patch at a time.** The home is the only sequencer. Patches are applied in arrival order, and each event gets the next sequence number and is written to the goal file before anyone is told. A patch is applied only if:
   - its lease is still valid;
   - every operation is allowed for the role and its ticket;
   - every new context node passed its check (verified write-back);
   - the versions it read are still the newest.

   Otherwise it is rejected with a reason, and the reason goes into the agent's next try. Because there is one home, there is no distributed merge: agents thinking online only return patches.
4. **Why two agents can't clash:**
   - **One writer per node.** A context node is written only by the task that produces it, and a task only by its lease holder.
   - **Nothing changes in place.** A change is a new version; the old one stays for undo and audit.
   - **Shared things have leases.** Files and desktop windows already do (`shortcut:` one lease per file; per symbol later).
   - **Claims are compare-and-set.** The governor moves status that way, so two agents can't both claim a step.
5. **Stale work.** When a node gets a new version, any running step that read the old version gets its patch rejected as `stale`. It runs again with a fresh view, which counts as a retry. Finished steps stay finished, and their check step runs again; that is cheap, because it is Tier 0.
6. **Disagreement.** The Coder and the Auditor never edit each other's work. A failed review makes the orchestrator add a revise step for the Coder, with the review as `REQUIRES_CONTEXT`. After 2 failed rounds, the step goes up a tier, or Maya asks the user. In the office, moods shape how a review is worded, never its verdict.
7. **Planning on the board.**
   - The Leader's plan is itself a patch (`ProposeTasks`), with a placement hint on each step.
   - The router and the Doctor fill in placements, within the mode and the user's choices. The user sees the plan preview and can change it.
   - A step becomes ready when its `DEPENDS_ON` inputs are verified, and ready steps run at the same time. Calls to this computer's model share the one-GPU queue. Online calls run in parallel up to a limit (`shortcut:` 4).
8. **Office: several employees' teams on one goal.**
   - Each team works on its own branch of the graph.
   - It sees only its own nodes, plus nodes another team marked as shared with it (a `PolicyNode` check).
   - Handoffs between teams are shared context nodes, never messages.
9. **Watching it live.** Every board event goes to the UI over server-sent events. The graph shows which agent made which node and the edges along which data flowed. Each step that left this computer has **"Show what was sent"**: the home rebuilds the envelope from the recorded node ids and checks its hash against the egress log, so no copy is stored.

**Worked example (user story 2, Hybrid mode):**
1. The goal "fix the login bug on my site" arrives. The Leader, thinking on the big local model, picks the fix-a-bug recipe: index → find → patch → test → review.
2. **index**, Tier 0 in the home: the project becomes symbol nodes (say 412), stored in the home only.
3. **find**, the Coder on the small local model. Its view is the bug text plus the 6 most relevant symbols. Its patch: `AddContext` "suspect: `checkToken` in auth.js, because …".
4. **patch:** the small local model fails the check twice (its diff doesn't apply). The router goes up to Tier 2 with an envelope of 3 symbols plus your style rules, scrubbed. The graph shows "sent 3 of 412 notes". The diff comes back, the governor checks that it applies, and it becomes "patch v1".
5. **test**, Tier 0 in the home: your tests run in the sandbox, and the exit code becomes a node.
6. **review**, the Auditor on the local model (not the online model the Coder used). Its view is the objective, patch v1 and the test result. It writes `AddReview`: pass.
7. You see Apply or Undo. The online vendor saw 3 functions, not your project.

### 4.8 Agents (the swarm)
- **One shape:** role, a short list of actions, a permission ticket, limits, a placement. Inputs are a view; outputs are a patch.
- Replies are one-line JSON (for example `{"do":"click","item":3}`), forced into shape by the masker and checked field by field in Rust.

| Agent | Built from | Hands back |
|---|---|---|
| Coder (CodeWorker) | `code_team.rs`, the Code page | A diff plus the file version it applies to, in the user's measured style |
| Auditor (VerifyWorker) | `PythonChecks`, the project's test runner, `review_bench.rs` | Command, exit code, output hash and a review. **Cheap checks first:** parse, then lint, then tests, then a model review, stopping at the first failure |
| Researcher (ResearchWorker) | Learn (Curator), `subagent.rs` | URL, quoted sentence, fetch time and page hash. It ranks many results from their titles, reads only the best few, and fetches only allowlisted sites |
| Desktop (DesktopWorker) | `control.rs`, `computer.rs`, `open_chat` | The screen before and after each action. **Pair mode:** Esc takes over; "continue" plans the rest from the screen as it is now |
| Doc (DocWorker) | Digest (Scribe), Doc (Analyst), Canvas charts, `subagent.rs` | A summary with references to the parts used, plus chart, table, timeline or flow data |
| Doctor | `doctor.rs` (`DoctorEngine`), `sri-hal`, router health weights | Hardware and network numbers, a recommended run mode at first run, and `SuggestPlacement` patches. Never task content |
| Leader | `graph1` leader role, recipes | `ProposeTasks` patches |

In the office, each employee's agent team (leader, coders, auditor) is a group of these agents with moods (section 4.11).

### 4.9 Orchestrator
- **Recipes, not free planning:**
  - fix a bug: index → find → patch → test → review;
  - learning plan: search → rank → fit to the time → open;
  - desktop task: plan → act step by step → confirm on screen;
  - document to picture: read in parts → summarise → build the visual → check against the source;
  - meeting: transcribe → decisions and action items → post to the channel.

  The intent classifier (`jobs::classify`, `computer::parse`) picks the recipe, and the Leader only fills in details. A bigger model may propose a custom graph, and `validate_and_build` decides whether it is used. On the 1B model, rules in prompts were obeyed 0 of 20 times, while checks in code held 20 of 20 (`docs/graph1_bench.md`).
- **Jobs become recipes.** Agents, CodeFix, Learn, Digest and Doc move over, then the old job path is deleted.
- **Scheduling:**
  - work that needs no model runs in parallel threads;
  - calls to this computer's model wait in `EngineQueue`: your own chat first, then checks, then the rest; "urgent" or "asap" goes first;
  - steps are grouped by model, so the plan swaps models rarely;
  - online calls run in parallel up to the limit.
- **API**, behind the session:
  - goals: `POST /api/goals {text, preview}` returns `{goal, recipe, graph, placements, cost}`, and `POST /api/goals/<id>/start {placements}` starts it;
  - `GET /api/goals`, `GET /api/goals/<id>?after=N` (events after sequence N);
  - `POST /api/goals/<id>/pause`, `/resume`, `/cancel`;
  - `POST /api/goals/<id>/steps/<step>/approve`, `/deny`, and `GET /api/goals/<id>/steps/<step>/sent`;
  - run mode: `GET`/`POST /api/run-mode`, `GET`/`POST /api/placement`;
  - keys: `POST /api/keys` (write only; it returns only the last 4 characters), `DELETE /api/keys/<id>`;
  - personal agents: `GET`/`POST /api/agents`, `POST /api/agents/<id>/run`.

### 4.10 Governor: the continuous loop
- **Board merges:** the governor applies or rejects every patch (section 4.7).
- **Leases:** one owner per step and per file being edited.
- **Permission tickets** come from the recipe, the space and the user's settings, never from model output: `ReadFolder`, `WriteDraft`, `Net(sites)`, `DesktopPropose`, `RunChecks` (opt-in), `CloudSend(provider)`, `Export` (always asks). Rust checks them on every action. Breaking a ticket flags the session. Models never see tickets.
- **Limits** are charged inside `EngineQueue`, plus the spend cap. `shortcut:` constants: 15 actions per step, 5 minutes per step, 12 steps per goal.
- **Watching:**
  - the harness hooks;
  - a stall detector (no new verified node in N actions);
  - drops in confidence;
  - the Doctor's alerts (memory full, too hot, network down, provider failing).

  The response is to retry once, change the placement, go up a tier, or pause and tell the user.
- **Long goals.** The estimated success is the product of each step's pass rate (from the agent scorecard, built on `neel.rs` counts). Below 80%, Maya adds checks, splits the goal, or asks before starting. Finished steps shrink to their verified nodes.
- **Identity and provenance.** Every action records the agent, the run id, the owner, the recipe, the ticket and the placement, in the goal file and `actions.jsonl`.
- **Earned trust.** An agent-and-model pair that passes the check bench (`review_bench.rs`, plain condition) and has 20 clean runs needs fewer confirmations, for undoable actions only. One failed check takes the trust away.
- **Approvals.** These need Allow once or a named approver (Vak):
  - irreversible actions;
  - exports;
  - sending messages;
  - confidential office files;
  - office data going online.
- **Checkpoints and verified write-back.** The board is saved after every event. A model's output becomes a context node only after it is checked: reply shape, the diff applies, the test exit code. Agents write files to a draft folder, which is applied only after checks and approval; cancel throws it away.
- **Learning, inside limits:**
  - recipe variants and placements are preferred by checked pass rate, changing only when the win holds on both halves of the history (split-half check, as in `shree.rs`);
  - `sri evolve` improves each agent's playbook offline;
  - permissions, approvals, run-mode limits and privacy rules are never learned.

### 4.11 Emotions: office agents only
- **Kept, office only:**
  - agent moods (`mood.rs`: calm, care, joy, vigilance; no fear or anger axis);
  - role personas (`roles.rs`);
  - Shree steering of agents with verified vectors only (`shree.rs`, `sri shree`). Steering works only when the agent thinks on this computer's SRI engine; online agents get the persona in words only;
  - the Neel team graph, built from agent work and never from people (`neel.rs`);
  - the error-catch bench (`review_bench.rs`);
  - company logic and rules (Vak).
- **What moods do:** they shape how agents give feedback to each other and coordinate across employees' teams.
- **Grading stays neutral.** Moods never change a verdict; `docs/review_bench.md` showed emotional grading catches fewer errors.
- **Never:**
  - reading an employee's or user's emotions;
  - emotion data leaving the home or going into an envelope;
  - emotion names in the interface.

### 4.12 Taste and habits (personal, and each office person privately)
- **One taste profile per account,** built by extending `style.rs`, stored as `taste.json` and as taste context nodes.
- **Stated:** answer length, language mix, formality, topics, **learning pace** (calm and step by step, or fast and dense), longest video, favourite apps and sites, working hours, things to avoid, and the preferred run mode.
- **Learned from actions, never from feelings:**
  - goals and when they are run;
  - accepted or declined proposals and patches;
  - "Try again", "shorter" and "more detail" follow-ups;
  - skipped or finished videos;
  - apps and sites opened through Maya;
  - models and placements chosen;
  - top goal keywords;
  - coding style.
- **Two parts of `bhav.rs` move here before it is deleted:**
  - its fast and slow moving averages (`blend_ema`), so a new interest shows quickly without erasing long-term preferences;
  - its negation-aware word scan, so "not this one" and "don't open Chrome" read correctly. It keeps the negation logic and drops the emotion words.
- **Counts and labels only,** no message text. They fade (`shortcut:` 30-day half-life), and each list keeps its top 20.
- **Use in planning:**
  - it fills recipe details and orders suggestions by what you accept;
  - `RuntimeProfile` (from `profile.rs`, now fed by taste) turns it into max tokens, one style line of 200 characters or fewer, and temperature;
  - the style line goes only to models running on this computer or My server. Online models get the plain request.
- **Control:** a page "What Maya has learned about you" with edit, forget, forget all and pause learning. Taste never leaves the home and never goes into a Tier 2 envelope. In the office, admins can't read anyone's taste.

### 4.13 UI
- **Sign-in page,** then the first-run mode chooser (once), then voice on with a short spoken greeting.
- **Home is a goal bar plus the live Task Graph.** Each step shows:
  - its agent and its **placement chip** (code only, this computer, my server, or online with the provider's name);
  - **how much context was cut** ("sent 3 of 41 notes") and "Show what was sent";
  - a limit bar and, online, the cost so far;
  - evidence chips;
  - pause, resume and cancel.

  Approvals and the plan preview appear inside the graph.
- **Active agents panel** (from "Running now"): every running agent, its step, where it thinks, and pause or cancel.
- **More pages:**
  - **Settings → Where AI runs:** the mode, the agent table, API keys (last 4 characters only), My server, spend caps, "No internet at all";
  - **Models:** Use, Download with the size shown first, Remove with a confirmation;
  - **This computer:** the Doctor's report and advice;
  - "What Maya has learned about you";
  - the personal "My agents" list.
- **Office:** Canvas, Code, Team (channels, meetings, group projects), Agent team.
- **Internal names never appear in the interface:** Bhav, Shree, Indra, Varuna, Neel, Vak, Neelvak, Graph1, Harness². Plain labels only, and no demo content.

## 5. Release plan: 4 weeks, stop after each week for my check

**Week 1: foundations**
- **Remove the user-emotion parts:**
  - `bhav.rs`, after moving `blend_ema` and the negation scan into the taste code;
  - the emotion state kept in each session (`accounts.rs`);
  - the Indra/Varuna branches of `profile.rs`, keeping `RuntimeProfile` for taste;
  - `Plan.bhav` and `Plan.reply_steering` in `provider_router.rs`;
  - reply steering from the user's mood on `/v1` and in chat;
  - the "read my mood" option and the Inspector's tone row.

  Keep every office agent emotion part. Done when a whole-word search of `src/` and `ui/` for `bhav`, `indra`, `varuna` and `read_mood` finds nothing, and the agent mood tests still pass.
- **Central intelligence and run modes:**
  - the model list with its five kinds and the three model implementations;
  - switching, downloads (after my WinHTTP OK) and the health check;
  - `/api/hardware`;
  - the first-run questions, the run-mode setting, DPAPI-encrypted keys, and the API-key and My server clients (a stub server in tests);
  - the `Placement` type.
- **Graph:** node and edge types with versions, the JSON-lines store with sequence numbers and replay, the extractor with lenses, and the RoutingEnvelope.
- Tests:
  - unrelated nodes never reach the envelope;
  - confidential nodes are blocked from unapproved providers;
  - the envelope stays inside its token budget;
  - the Auditor's lens never contains the Coder's reasoning;
  - replay rebuilds the same graph with the same sequence numbers;
  - **Offline mode sends nothing:** a stub online server receives zero requests while a whole goal runs;
  - a key never appears in an API response, a log, an envelope or the board;
  - a client can't pass a path or a URL;
  - a download waits for consent and checks its hash;
  - a broken model fails the health check.

**Week 2: router, board, governor, taste**
- Build:
  - the three-tier router limited by the run mode, with self-healing and the masker in sampling;
  - confidence in the generate result;
  - `GraphPatch`, the role operation rules and the governor merge (stale rejection, the revise loop);
  - recipes, the check-step rule, the plan preview with placements and cost, and asking at the right time;
  - the Doctor agent with network-loss fallback;
  - scheduling, tickets, limits and spend caps;
  - the success estimate, identity and provenance;
  - checkpoints with verified write-back and drafts;
  - the goals, run-mode, placement and keys APIs;
  - the taste profile with its page.
- Tests:
  - a failed step reroutes to an allowed fallback and keeps every finished step;
  - two agents can't claim the same step;
  - a patch based on an old version is rejected as stale and the step re-runs with a fresh view;
  - an Auditor patch that edits the Coder's node is refused;
  - the Auditor's model differs from the worker's when two models exist;
  - a network drop in Hybrid moves pending steps to this computer and keeps finished ones;
  - Online mode with a confidential node and no approved provider pauses instead of sending;
  - a step that needs a missing key or a bigger model pauses with the choices, and nothing is sent until the user picks an online choice;
  - the spend cap stops a goal and asks;
  - Tier 0 requests call no model;
  - a masked reply always parses;
  - a graph without a check step is refused;
  - an action outside its ticket is refused and flags the session;
  - limits stop an agent;
  - a goal resumes after a restart;
  - cancel throws the draft away;
  - two agents never own the same file;
  - the taste tests: fading, caps, forget, pause, the 200-character line, never in a Tier 2 envelope, never visible to another account.

**Week 3: agents and the real workflows**
- Personal story 1 (the YouTube ML plan in 3 hours) and story 2 (website bug fixed in your style, with tests).
- Personal agents created by voice.
- Office:
  - a document turned into a chart for a non-coder;
  - an autonomous code task;
  - a meeting turned into a channel post;
  - two employees' agent teams, with moods, finishing one shared goal on the board.
- Also: pair mode, cheap checks first, earned trust.
- Done when:
  - each flow passes in **Offline** on the real OLMoE pack;
  - each flow passes in **Hybrid** and **Online** against the stub online server (and against a real provider if I give you a key);
  - each flow has a test with `FakeAgent` and stub hosts;
  - trust never skips approval for an irreversible action.

**Week 4: interface and release**
- Sign-in polish, the first-run mode chooser and the voice greeting.
- Home with the live Task Graph (placement chips, context cut, Show what was sent, cost), Active agents, Settings → Where AI runs, Models, This computer, the taste page, My agents.
- `tests/ui_shell.js` cases for the graph, the plan preview, placement changes, pause and cancel, approvals, and keys showing only the last 4 characters.
- A first-run setup screen (Python, models folder, voice) instead of command-line flags and `SRI_PYTHON`.
- A release folder (`sri.exe`, README, start script, example config), an updated README Built vs Designed table, and a release checklist.
- Done when all gates pass and you ran every Week 3 flow by hand.

**Out of scope for v1.0:**
- the Maya subscription and Maya Cloud: our own models, online support and billing (future scope; section 4.2 says how it fits in later);
- remote agent runners (an agent's whole loop running on another machine while the laptop sleeps; the view and patch rules above already allow it later);
- employees connecting from other computers to a shared office host (v1.0: one office host machine; network access over HTTPS later);
- an agent-facing web interface (Maya keeps only its existing `/v1` API);
- updating model weights;
- two models on the GPU at once;
- free agent chatter;
- tool schemas for any model;
- code signing.

**If you fall behind, cut in this order:**
1. custom graph proposals;
2. earned trust (keep identity and provenance);
3. the My server provider kind (keep API keys);
4. personal agents created by voice (keep saved goals);
5. group-project goals.

Never cut these:
- the three run modes;
- the graph store and the extractor;
- the board's patch and merge rules;
- the router and the governor;
- the two personal stories.

## 6. Hard rules (never break these)

- "Do not pass the whole tool set to Maya: use the API to pass it, and flag the user."
  - Do not expose full internal tool schemas or raw routing weights to the client interface.
  - Transmit only sanitized state vectors and task payloads through the secure API gateway.
  - Flag the user session immediately if policy violations, anomalous drift, or unauthorized tool calls occur.
- Offline means no model call leaves this computer, and a test proves it. Thinking may move online; the board, files, tests, desktop control and taste never do.
- Ask for online access (a key, a server) only when the user chooses it or a step needs it. Never go online on your own.
- API keys are encrypted in the home, read only by the gateway, and sent only to their own provider. They are never shown in full, logged, or put in an envelope.
- Emotions belong to the office agents only. Maya never reads, infers or stores the emotions of users or employees. Agent emotion data never leaves the home and never changes grading.
- Never install or download a model, package, crate or tool without asking first. Confirm the model and its size before every download. Never delete models unless I say so. No new crates; HTTPS only through WinHTTP in the existing `windows-sys`, after my OK.
- Human in the loop: Allow once or a named approver for anything that touches the computer, sends a message, leaves the home, costs money past the cap, or can't be undone. Esc stops everything at once. Running model-written code is opt-in and sandboxed.
- Work only inside `c:\onep\new\baseairouting`. Don't touch global settings, `$HOME` or system environment variables. Don't stop programs you didn't start.
- Never commit secrets, keys, `.env` files, model files (`*.gguf`, `*.tefq`, `*.safetensors`) or personal data. `shree_atlas/`, `.claude/` and `skills-lock.json` are not yours. Commit only when I ask; never push. Commit messages end with your attribution line.
- Smallest complete change: reuse existing code, add no speculative layers, comment only the why, and mark known limits with `shortcut: <the limit>, <when to upgrade>`. Every risky branch (parsers, permissions, privacy, keys, merges, data writes) gets a test that fails without the fix.

## 7. Toolchain and gates

`cargo` is not on PATH. In PowerShell:

```
$r='c:\onep\new\baseairouting'; $env:CARGO_HOME="$r\.cargo"; $env:RUSTUP_HOME="$r\.rustup"; $env:PATH="$r\.cargo\bin;$r\.toolchain\winlibs\mingw64\bin;$env:PATH"; Set-Location $r; cmd /c "`"$r\.cargo\bin\cargo.exe`" <cmd> --offline 2>&1"
```

A running Maya locks `sri.exe`: ask me before stopping one you didn't start. Every week must pass:
- `test --release --offline --workspace`
- `clippy --workspace --all-targets --offline -- -D warnings`
- `clippy --workspace --lib --bin sri --offline -- -D clippy::unwrap_used -D clippy::expect_used`
- `node --check ui/app.js` and `node tests/ui_shell.js`

Start Maya for manual checks with `SRI_PYTHON` set:
`sri app --model <models>\olmoe_tefq --shree <models>\olmoe_tefq\shree_profile_v3.json --whisper <models>\whisper-large-v3-turbo`
(`--shree` serves the office agents' moods only.)

## 8. How to report after each week

In plain, short sentences:
1. What works now, and how you proved it (test names, manual steps).
2. What you skipped, and why.
3. Any risk I must know about.
4. Anything you need me to decide.

Then stop and wait for my OK before the next week.

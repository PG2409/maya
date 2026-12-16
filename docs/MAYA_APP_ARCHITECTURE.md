# Maya App: Architecture (Step 1) and Core Schemas (Step 2)

Scope: the unified Office and Personal app on top of `baseairouting` (crate `sri`).
Steps 3 (scaffolding) and 4 (UI wireframes) come after these two are agreed.

Status legend: **built** = in `ab5c542` and tested; **next** = buildable with what is installed;
**needs OK** = needs a download or an outside account the user must approve.

## 0. Ground truth (what already exists)

| Piece | File | Status |
|---|---|---|
| Local MoE engine, real token streaming | `src/tefq_engine.rs` (`generate_streaming`) | built |
| One server for the API and the app, with session sign-in | `src/server.rs`, `src/maya/app.rs` | built |
| Accounts (office, personal), PBKDF2 via Windows CNG, 12 h sessions, lockout | `src/maya/accounts.rs`, `src/maya/crypto.rs` | built |
| Which model and emotion component runs where | `src/maya/provider_router.rs` (`plan`) | built |
| Privacy gateway: checks, session flagging, egress log | `src/maya/gateway.rs` | built (cloud send off) |
| Bhav (user emotions, memory only), Varuna/Indra | `src/maya/bhav.rs`, `src/maya/profile.rs` | built |
| Shree (model emotions): calm, care, joy verified | `src/maya/shree.rs`, `shree_profile_v3.json` | built |
| Agents: Graph1, code team, moods, leaderboard, evidence court, sandbox | `src/maya/graph1/*` | built |
| Web UI (plain JS, strict CSP) | `ui/` | built (light theme) |

## 1. System architecture

### 1.1 Diagram

```mermaid
flowchart TB
  subgraph Client["Client: browser now, Tauri shell later"]
    UI["Workspace UI: Office (Canvas + IDE + Hub) / Personal (Companion)"]
    MIC["Voice: push-to-talk WebAudio capture, local TTS playback"]
  end

  subgraph Core["sri process on 127.0.0.1 (Rust)"]
    AUTH["Auth gateway: accounts, sessions, workspace = account kind"]
    ROUTER["Software router (baseairouting): plan() + RoutingEnvelope + subtask split"]
    subgraph OFFICE["Office plane"]
      OAG["Employee agents: Graph1 + code team, moods + Shree"]
      NEEL["Neel graph: agent morale, tone, conflict"]
      VAK["Vak graph: SOP rules, dependencies, precedent"]
      HUB["Hub: channels, threads, boards, meeting notes"]
    end
    subgraph PERSONAL["Personal plane"]
      DISP["Ephemeral agent dispatcher"]
      BHAV["Bhav (memory only) + Varuna/Indra"]
      STYLE["UserStyleProfile: learning + coding style"]
      IDX["Repo indexer + code team + sandbox"]
    end
    SCRUB["Subgraph scrubber: minimal context, pseudonymise identifiers"]
    GATE["Privacy gateway: check, flag session, egress log (hash only)"]
    ENGINE["Local engine: OLMoE / Qwen3 TEFQ + Shree steering"]
  end

  STT["STT sidecar: whisper-large-v3-turbo (Python, torch)"]
  CLOUD["Cloud LLMs: one provider per subtask"]
  STORE[("%LOCALAPPDATA%\\maya\\spaces\\office|personal\\id")]

  UI --> AUTH --> ROUTER
  MIC --> STT --> ROUTER
  ROUTER --> OFFICE
  ROUTER --> PERSONAL
  OAG --> ENGINE
  DISP --> ENGINE
  IDX --> ENGINE
  NEEL <--> OAG
  VAK <--> OAG
  BHAV --> DISP
  STYLE --> DISP
  OFFICE --> SCRUB
  PERSONAL --> SCRUB
  SCRUB --> GATE --> CLOUD
  OFFICE --- STORE
  PERSONAL --- STORE
```

### 1.2 Separation between Office and Personal (enforced, not cosmetic)

1. **Identity.** The workspace is the account's `kind`, fixed when the account is created. The server derives it from the session on every request (`app.rs::authorize`). No request field can select a workspace.
2. **Data.** Each account has its own root, `spaces/<kind>/<random id>/`, built only from the session (`accounts::space_dir`). No endpoint accepts a path to another space. This is tested in `test_spaces_are_isolated`.
3. **Models and emotions.** `provider_router::plan` is the single table. A task outside an account's plane is refused with 403 before the engine is touched (`test_login_and_kind_decide_features`).
4. **Egress.** Both planes leave the machine only through `scrubber → gateway`. Their limits differ:
   - Office may use cloud for subtasks marked `sanitized_cloud`.
   - Personal is local-only by default. Escalation needs a per-request consent, and only the scrubbed subgraph goes out.
5. **Workspace switching.** A user with both an office and a personal identity signs in to each separately (two sessions, two tokens). The switcher swaps the active token; it never merges data.

### 1.3 Tech stack

| Layer | Choice | Why | Status |
|---|---|---|---|
| Core and orchestration | Rust `sri` (existing) | The engine, Shree, Bhav and agents are already Rust. One process, no IPC to the model. | built |
| HTTP and app API | Hand-rolled HTTP/1.1 in `server.rs` + SSE | Already hardened (size caps, timeouts, bind policy); no framework needed for one local user base | built |
| Frontend | Plain HTML/JS now. **React + Vite** once the IDE and canvas panes arrive. | The IDE and canvas need components (split panes, diff view, node graph). Plain JS stays maintainable only up to the chat and team views. | React: **needs OK** (npm) |
| Desktop shell | **Tauri 2** (Rust), wrapping the same UI | Same language as the core; smaller than Electron; gives OS key storage and global hotkeys | **needs OK** |
| Local inference | `TefqMoeEngine`: OLMoE (55 tok/s) for chat and agents; Qwen3-30B-A3B (about 5 tok/s) for hard coding steps | Already on disk and measured | built |
| Speech-to-text | `whisper-large-v3-turbo` in a Python sidecar (`transformers`), spoken to over a localhost pipe | Model is on disk and torch/transformers are installed, so nothing to download | next |
| Text-to-speech | Browser `speechSynthesis` with local Windows voices now; **Kokoro-82M** later | Windows voices run offline. Kokoro is on disk but needs the `kokoro` pip package. | Kokoro: **needs OK** |
| Wake word | Push-to-talk first (hotkey + mic button). A wake word needs an always-on detector model. | Push-to-talk adds no download and no always-on mic | wake word: **needs OK** |
| Cloud LLM gateway | One `Provider` adapter per vendor behind `gateway::check`, OpenAI-compatible JSON over HTTPS | Keeps vendors swappable (zero lock-in) | **needs OK** (HTTPS client crate + API keys) |
| Office SSO (OIDC) | OIDC code flow; ID-token signatures verified with Windows CNG (RSA/ECDSA) | Avoids a JWT crate, but fetching the provider's keys needs HTTPS | **needs OK** (HTTPS + an IdP) |
| Personal passkey | WebAuthn on `localhost`; ES256 verified with CNG | Browsers allow passkeys on localhost | next (bigger task) |
| Code index | Tree-sitter-free first pass: file walk + per-language regex outline; then `graphify` (already in the workspace) for call graphs | No new parser crates | next |
| Storage | JSON/JSONL per space (existing pattern) | Enough for one machine; move to SQLite when the hub needs queries | next |

**GPU budget (RTX 5060, 6.5 GB usable).**
- OLMoE uses about 4.1 GB, and Whisper turbo in fp16 about 1.6 GB. Together that is 5.7 GB, too tight to run beside steering and the KV cache.
- **Decision:** run Whisper on the CPU (i7-14700HX). Short push-to-talk clips transcribe in about real time.
- Qwen3-30B and OLMoE cannot both be loaded. The router swaps models per task and queues requests (`lock_engine` already queues).

### 1.4 What the design can and cannot promise

- **Zero moat.** Splitting a workflow across vendors and pseudonymising identifiers makes reconstruction much harder. It cannot be guaranteed: a single subtask still reveals what it contains. The router therefore records which provider saw which subtask, so the exposure per vendor can be measured and shown.
- **Replacing humans.** The local 1B grader still misses about 29% of wrong answers (`docs/review_bench.md`). Autonomy is therefore gated by Vak `approval` thresholds, and high-stakes actions always need a human.
- **Neel and privacy.** Rule B-5 says Bhav never leaves the laptop. Neel therefore models **agent** states (Shree moods, praise, rejections, dissents) and only **aggregated, opt-in** team signals, never an individual employee's emotions (see 2.2).

## 2. Core schemas

TypeScript interfaces are the wire contract for the UI. Each section names the Rust type that owns the data. Rust `serde` field names match these exactly (snake_case).

### 2.1 `RoutingEnvelope`: one task, split into routed subtasks

```ts
type Workspace = "office" | "personal";
type PrivacyTier =
  | "local_only"        // never leaves the machine (default for personal, Bhav, Shree, code)
  | "sanitized_cloud"   // may go to a cloud model after scrubbing + gateway check
  | "approval_cloud";   // as above, but each send needs the user's click
type TaskKind = "chat" | "agent_team" | "code_fix" | "doc_pipeline" | "media_curation" | "meeting_digest";
type ProviderId = "local:olmoe" | "local:qwen3_30b" | `cloud:${string}`;   // e.g. "cloud:vendor_a"

interface RoutingEnvelope {
  id: string;                       // random 128-bit hex
  workspace: Workspace;             // from the session, never from the client
  task_kind: TaskKind;
  privacy_tier: PrivacyTier;        // the strictest tier of any subtask
  created_unix: number;
  subtasks: SubTask[];              // a DAG via depends_on
  split_policy: SplitPolicy;
  budget: { max_latency_ms: number; max_cost_usd: number };
}

interface SubTask {
  id: string;                       // "s1", "s2", ...
  capability: "reason" | "code" | "summarize" | "extract" | "classify" | "transcribe" | "search";
  depends_on: string[];
  privacy_tier: PrivacyTier;
  provider: ProviderId;             // chosen by the router, shown to the user
  payload: ScrubbedPayload;         // the only content that can leave
  emotion: EmotionUse;              // which emotion components apply (local providers only)
}

interface ScrubbedPayload {
  task: string;                     // pseudonymised instruction
  context: string[];                // minimal subgraph slices, pseudonymised
  // Placeholder -> real value. Stays on this machine; used to restore the answer.
  // Never serialised into an outbound request (no field for it in gateway::Outbound).
  local_map_ref: string;
}

interface SplitPolicy {
  max_subtasks_per_provider: number;     // e.g. 1 for sanitized_cloud workflows
  adjacent_dependents_differ: boolean;   // s2 depends on s1 => different providers
  local_for: Array<"emotion" | "personal_data" | "source_code" | "credentials">;
}

interface EmotionUse {
  bhav: boolean;              // read the user's emotions (personal chat only)
  reply_steering: boolean;    // Varuna/Indra + Shree on the reply
  agent_moods: boolean;       // office agents only
  mood_steering: boolean;     // agent moods as Shree vectors (verified only)
}
```

Rules:
- `EmotionUse` is today's `provider_router::Plan` without its provider field.
- Any subtask with an `EmotionUse` flag set, personal data or source code is forced to `local_only`.
- The router rejects an envelope whose subtask assignment breaks `SplitPolicy`. The rejection is a hard error, not a warning.
- Owner: `src/maya/provider_router.rs`. `Plan` grows into `RoutingEnvelope`, and `SubTask.payload` is converted to `gateway::Outbound` at the gateway.

**Scrubber (minimal subgraph extraction).**
- Take only the nodes the subtask needs: the function, its direct callers and callees, and the types it uses. Never the whole file set.
- Replace identifiers (company, product, people, hostnames, emails, paths, function and class names) with stable placeholders (`ORG_1`, `FN_3`), and keep the map locally.
- Restore the placeholders in the answer locally. The gateway then runs its existing checks, which fail closed: secrets, oversize, internal state and tools all flag the session.

Example (office, 3 subtasks, 2 vendors and local):

```json
{
  "id": "9f2c41e07a1b4c3d8e5f60718293a4b5",
  "workspace": "office",
  "task_kind": "doc_pipeline",
  "privacy_tier": "sanitized_cloud",
  "created_unix": 1797408000,
  "split_policy": { "max_subtasks_per_provider": 1, "adjacent_dependents_differ": true,
                    "local_for": ["emotion", "personal_data", "source_code", "credentials"] },
  "budget": { "max_latency_ms": 60000, "max_cost_usd": 0.05 },
  "subtasks": [
    { "id": "s1", "capability": "extract", "depends_on": [], "privacy_tier": "local_only",
      "provider": "local:olmoe",
      "payload": { "task": "List the revenue figures per region in this sheet.", "context": ["<sheet rows>"], "local_map_ref": "m1" },
      "emotion": { "bhav": false, "reply_steering": false, "agent_moods": false, "mood_steering": false } },
    { "id": "s2", "capability": "reason", "depends_on": ["s1"], "privacy_tier": "sanitized_cloud",
      "provider": "cloud:vendor_a",
      "payload": { "task": "Which REGION_2 trend needs attention, given these numbers?", "context": ["REGION_1 +4%, REGION_2 -11%, REGION_3 +2%"], "local_map_ref": "m2" },
      "emotion": { "bhav": false, "reply_steering": false, "agent_moods": false, "mood_steering": false } },
    { "id": "s3", "capability": "summarize", "depends_on": ["s2"], "privacy_tier": "sanitized_cloud",
      "provider": "cloud:vendor_b",
      "payload": { "task": "Write a 3-line summary for leadership.", "context": ["<restored s2 answer, re-scrubbed>"], "local_map_ref": "m3" },
      "emotion": { "bhav": false, "reply_steering": false, "agent_moods": false, "mood_steering": false } }
  ]
}
```

### 2.2 `NeelGraph`: affective and behavioural state of the office agent team

```ts
type Concept = "calm" | "care" | "joy" | "vigilance";     // Shree concepts; never fear

interface NeelGraph {
  org_id: string;
  updated_unix: number;
  nodes: NeelNode[];
  edges: NeelEdge[];
  conflicts: ConflictBranch[];
  team_signals: TeamSignal[];        // aggregated human signals, opt-in only
}

interface NeelNode {
  id: string;                        // "agent:ravi/coder-1" or "team:billing"
  kind: "agent" | "team";
  owner_employee_id?: string;        // which employee's digital twin this agent is
  mood: Partial<Record<Concept, number>>;   // graph1::mood::Mood levels, -1..1
  standing: number;                  // reputation::Leaderboard points
  counts: { praised: number; rejected: number; dissents: number; false_alarms: number; missed_intent: number };
}

interface NeelEdge {
  from: string; to: string;          // agent -> agent (or team)
  interactions: number;
  tone: number;                      // -1 (hostile) .. 1 (supportive), from review outcomes
  friction: number;                  // 0..1: share of rejections + dissents between the pair
  last_event: "praise" | "reject" | "redo_accepted" | "redo_failed" | "dissent" | "bug_confirmed" | "false_alarm";
}

interface ConflictBranch {
  id: string;
  task_id: string;
  parties: string[];                 // node ids
  cause: "dissent" | "repeated_rejection" | "intent_mismatch" | "false_alarms";
  urgency: number;                   // 0..1 (deadline proximity from Vak)
  resolution?: "leader_ruling" | "redo" | "human_escalation";
}

interface TeamSignal {
  team_id: string;
  window_days: number;
  morale: number;                    // -1..1
  sample_size: number;               // must be >= 5 to be stored at all (k-anonymity)
  opted_in_members: number;
}
```

Rules:
- Built only from data the agents already produce: `Mood`, `WorkEvent`, Graph1 dissents and evidence-court results.
- Individual employee Bhav never enters Neel (B-5).
- `TeamSignal` exists only when members opt in and at least 5 contribute.
- Neel informs the Leader's mood words and Shree steering. It never changes a grade, because grading stays mood-neutral.
- Owner: new `src/maya/neel.rs`, fed from `graph1::run` and `code_team` outcomes. Stored at `spaces/office/<org>/neel.json`.

### 2.3 `VakGraph`: logical and operational rules of the company

```ts
interface VakGraph {
  org_id: string;
  version: number;                   // bumped on every rule change; decisions cite it
  rules: VakRule[];
  dependencies: { from: string; to: string; kind: "requires" | "blocks" | "precedes" }[];
  decisions: DecisionRecord[];
}

interface VakRule {
  id: string;                        // "R-deploy-friday"
  title: string;
  when: Condition;                   // deterministic, evaluated locally
  then: "allow" | "deny" | "require_approval" | "route_local";
  severity: "low" | "medium" | "high" | "critical";
  approvers: string[];               // employee ids or roles
  source: string;                    // SOP document + section
}

type Condition =
  | { all: Condition[] } | { any: Condition[] } | { not: Condition }
  | { field: "task_kind" | "privacy_tier" | "day_of_week" | "amount_usd" | "touches" | "irreversible";
      op: "eq" | "neq" | "gt" | "lt" | "in" | "contains"; value: string | number | boolean | string[] };

interface DecisionRecord {
  id: string;
  task_id: string;
  vak_version: number;
  branch_options: { id: string; summary: string; precedent_weight: number }[];  // 0..1
  chosen: string;
  decided_by: "agents" | "human";
  approver?: string;
  outcome?: "success" | "failure" | "rolled_back";   // feeds precedent_weight
  decided_unix: number;
}
```

Rules:
- Vak runs **before** any agent acts. `deny` stops the task. `require_approval` pauses it in the UI.
- `critical` severity always needs a human, whatever the configured thresholds say.
- Graph1's existing `approve_irreversible` flag becomes a Vak rule with `field: "irreversible"`.
- `precedent_weight` is the smoothed success rate of past decisions on similar branches.
- Owner: new `src/maya/vak.rs`, with pure evaluation and table tests for every `Condition` operator.

### 2.4 `UserStyleProfile`: learning preferences and coding style

```ts
interface UserStyleProfile {
  user_id: string;
  workspace: Workspace;
  learning: LearningProfile;
  coding: CodingStyle;
  updated_unix: number;
}

interface LearningProfile {
  pace: "fast" | "steady" | "step_by_step";
  depth: "intuition" | "first_principles" | "formal";
  format: Array<"video" | "text" | "diagram" | "code">;
  max_session_minutes: number;
  avoid: string[];                   // e.g. ["fluff", "long intros"]
  // Each field records whether the user stated it or Maya inferred it (and the user confirmed).
  provenance: Record<string, "stated" | "inferred_confirmed">;
}

interface CodingStyle {
  languages: Record<string, LanguageStyle>;   // key: "python", "typescript", ...
  sampled_files: number;
  confidence: number;                // 0..1, from agreement across sampled files
}

interface LanguageStyle {
  naming: { functions: Case; variables: Case; types: Case; constants: Case };
  indent: { kind: "spaces" | "tabs"; width: number };
  quotes: "single" | "double" | "mixed";
  max_line: number;                  // 95th percentile line length
  docstrings: "none" | "short" | "google" | "numpy" | "jsdoc";
  comment_density: number;           // comment lines / code lines
  type_hints: "none" | "partial" | "full";
  error_handling: "exceptions" | "result_values" | "early_return";
  test_framework?: "pytest" | "unittest" | "jest" | "vitest" | "cargo_test";
  imports: "top_grouped" | "top_flat" | "local";
}
type Case = "snake" | "camel" | "pascal" | "kebab" | "upper_snake";
```

Rules:
- `CodingStyle` is measured locally by scanning the user's repo. It records statistics, not code, and lives at `spaces/personal/<id>/style.json`.
- The code team's prompt gets a 5-line style summary built from it. That generalises the live run where the fix kept the user's names.
- `LearningProfile` holds only preferences the user stated or confirmed. Raw Bhav affect (`AffectVector`) is never stored in it; Bhav stays in memory per B-5.
- The media-curation agent reads `pace`, `depth`, `format` and `max_session_minutes` to filter and order videos.
- Owner: new `src/maya/style.rs`, with a scanner over `.py`, `.ts`, `.js` and `.rs` files.

## 3. Decisions the user needs to make before Step 3

1. **Frontend:** stay on plain JS, or move to React + Vite (npm install)?
2. **Desktop shell:** Tauri 2, a crate plus its CLI (download)?
3. **Cloud:** which vendors, and approval to add an HTTPS client crate? Keys come from environment variables only.
4. **Office sign-in:** which identity provider for SSO (Microsoft Entra, Google, Okta), or local accounts for now?
5. **Voice:** Whisper on CPU via the installed transformers (no download) now; install `kokoro` for nicer TTS?
6. **YouTube:** use the YouTube Data API (cloud, needs a key; it gives durations for the 3-hour budget), or open search results in the browser without a key?
7. **Neel:** confirm that it models agents plus opt-in aggregated team morale, never individual employees.

# MAYA Product Roadmap: Bhav at the Center

**Date:** 2026-12-13

**Scope:**
- **This document:** the product roadmap for **Maya** (single user) and **Neelvaak** (organizations).
- **Engine details:** [SRI_MASTER_ROADMAP.md](SRI_MASTER_ROADMAP.md). That covers memory budgets, expert streaming, tiers, benchmarks (§3–§5) and Appendices C–E. This document references it and does not repeat it.

**Names:**
- **Maya:** the product.
- **SRI:** the engine (crate `sri`).
- **Bhav:** the emotional model.
- **Indra:** the router for the current state.
- **Varuna:** the router for the greater goal.
- **Neelvaak:** Neel + Vak, the organization product.

**Status (git, 2026-12-13):** P0 (rename) and P1.0 (live WDDM caps, `c5eee30`) are done. Everything below is not started.

---

## 1. The Bhav-Center Rule

Bhav is the spine of Maya, not a feature on top of it. Five rules make that hard to undo:

| # | Rule | How it is enforced |
|---|---|---|
| **B-1** | Every turn produces a `BhavState` before any routing decision | The daemon request pipeline is `ingest → Bhav → triage → Indra/Varuna → match → context scope → execute`. No other order exists in code. |
| **B-2** | No component can decide without Bhav | Every decision API takes `&BhavState` in its signature: `plan(task, &BhavState)`, `select_model(.., &BhavState)`, `stakes(.., &BhavState)`, `scope_context(.., &BhavState)`. Removing Bhav breaks compilation, not just behavior. |
| **B-3** | Bhav's influence scales with **measured reliability**. It is never removed by an engineering gate. | Routing scores use `capability + α · affect_term`, where `α = reliability × user_weight`. A failed quality gate lowers `reliability` and starts an improvement sprint. It never deletes Bhav. |
| **B-4** | A user privacy pause does not change the pipeline's shape | Pause sets `BhavMode::Neutral`: Bhav still emits a state (neutral prior, reliability 0), so every component runs the same code path. Delete wipes stored history; the next turn starts again from the cold-start prior. |
| **B-5** | Bhav data never leaves the laptop | Raw vectors never go into `GatewayPayload` or any context sent to an external model (§4). The only affect-derived thing that can leave is a persona prompt the user has read and approved. |

**Why B-3 and B-4 are written this way.** Emotion inference from text is noisy (published classifiers reach only ~0.46 macro-F1 on 28 emotions and ~0.64 on 6 Ekman groups). Bhav therefore has to earn influence through measurement, never by assumption. That is how Bhav stays central without a weak early version making bad decisions.

### 1.1 The one contract everything consumes

```rust
pub struct BhavState {
    pub turn_id: u64,
    pub motive: TaskMotive,          // m_t: affect + motive for THIS task, with evidence spans
    pub model: EmotionalModel,       // E_u: fast mood + slow trait + volatility, per context (work/personal)
    pub shift: Option<MoodShift>,    // CUSUM-detected change since last turn
    pub reliability: f32,            // 0..1, from calibration (§7), drives α
    pub mode: BhavMode,              // Active | Neutral (user paused) | ColdStart (first ~20 turns)
}
pub struct AffectVector { pub plutchik: [f32; 8], pub ekman: [f32; 6], pub dyads: [f32; 8], pub panksepp: [f32; 7], pub confidence: f32 }
```

The full definitions of `TaskMotive`, `EmotionalModel`, the Plutchik → Ekman projection, the wheel dyads, the Panksepp motive layer and sensitive-dimension handling are in SRI_MASTER_ROADMAP.md, Appendix E.2.

### 1.2 What Bhav drives (consumers)

| Consumer | What it reads from Bhav | Effect |
|---|---|---|
| Tier 1A triage | `motive`, `shift` | Intent confidence. Emotionally charged input → stakes up. |
| **Stakes classifier** | anger/fear intensity, `shift` | High stakes when an irreversible action meets a charged state (Appendix E.3) |
| **Indra** | `motive` + mood | Greedy plan that fits the current state; model whose profile **mirrors** it |
| **Varuna** | trait + Goal Registry | Goal-optimal plan; model whose profile **complements** it (angry user → calm, high-trust model) |
| Option presentation | `reliability`, stakes | Low stakes: Varuna runs, Indra offered. High stakes: both shown, Varuna recommended. |
| **Model matching** | target profile vs. `E_llm` | Capability first, affect second (Appendix E.5) |
| Persona | trait + style fingerprint | Drafts in the user's voice, user-approved |
| **Engine knobs** (new) | urgency, focus, frustration | See below |
| Context Scope (§4) | — (B-5) | Bhav is **excluded** from external context by construction |
| Sleep (P8) | Verified history + confirmations | Recalibrates Bhav heads, Panksepp head, preference model |

**Engine knobs driven by Bhav.** These connect the emotional model to the SRI engine. Each is measured, never assumed:

| Bhav signal | Engine action | Metric that must improve |
|---|---|---|
| **Urgency**: high anticipation/fear, short rapid turns | Low-latency path: Tier 1B or speculative decoding, refinement skipped unless stakes are high, domain pin-set prewarm (I2) | Time-to-useful-answer; regret not worse |
| **Focus / calm**: high trust, low arousal, long messages | Deeper Varuna: up to 3 refinement passes, bigger context budget | Loop quality delta (SRI D.5) |
| **Frustration**: rising anger+disgust, repeated re-asks | Escalate to a stronger model earlier, shorter answers, show what changed | Re-ask rate ↓ |
| **Mood shift** + new intent | Residency TRANSITION state (SRI D.2) plus pin-set prewarm | Domain-switch cold-miss burst ↓ |

---

## 2. Product Flow (what the user experiences)

```
install Maya ─► onboarding (privacy choices, Goal Registry, optional voice) ─► Bhav ColdStart prior
      │
every turn:  input (text | voice | point) ─► BHAV ─► triage ─► Indra plan + Varuna plan (Tier 1B, cheap)
      │                                                         │
      │                                     stakes ─► OptionSet ─► user (or low-stakes default = Varuna)
      │                                                         │
      │                        model match (local first) ─► CONTEXT SCOPE ─► execute (SRI tiers / external w/ consent)
      │                                                         │
      └──── learning: choices, regret, "did I read this right?", evidence ledger ─► Bhav + preference update
```

---

## 3. Architecture (Maya on top of SRI)

```
┌──────────────────────────── Maya app (UI, voice, point, connectors) ─────────────────────────────┐
│ Mission Control · Bhav panel · OptionSet cards · Goal Registry · Context preview (dev mode)      │
└───────────────▲──────────────────────────────────────────────────────────────▲───────────────────┘
                │ sanitized summaries only (rule 1)                             │ user choices
┌───────────────┴──────────────── SRI daemon (persistent, local) ──────────────┴───────────────────┐
│  ┌────────────── BHAV (spine) ───────────────┐                                                    │
│  │ affect heads · motive head · E_u filter   │──► BhavState ──┬──► Triage (Needle 3 / logistic)   │
│  │ shift detector · calibration · DPAPI store│                ├──► Indra ─┐                        │
│  └───────────────────────────────────────────┘                ├──► Varuna ┴► Stakes ─► OptionSet   │
│                                                               ├──► Model match (E_llm, local)     │
│                                                               └──► Engine knobs                    │
│  Tool registry (handles only, rule 1) · SessionFlag · Evidence ledger · Consent tokens            │
│  CONTEXT SCOPE: L0 minimum-necessary (all users) · L1 graph scope (developer opt-in)              │
│  SRI engine tiers: T0 tools · T1B writer · T2 streamed MoE (HOT/WARM/STAGE/COLD) · T3 gateway     │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Context Scope: each model gets only the context it needs

**Your requirement:** when one model is called (for example a ChatGPT model), only the context that model needs goes to it. Different models get different context. A graph-based "maximum needed context" mode exists as a **developer-only, opt-in** option.

### 4.1 Level 0: minimum-necessary context (always on, all users)

Every model call goes through `ContextBuilder`. Nothing calls a model with raw history.

| Destination | Allowed by default | Never allowed |
|---|---|---|
| Local Tier 1B / Tier 2 | Task, last N turns (N from config), files and selection the user pointed at, retrieved chunks (SRI D.1), persona prompt | — |
| **External model** (ChatGPT, Claude, DeepSeek, …) **with a consent token** | **Task text + only the items the plan step needs**, an approved persona prompt, and files the user explicitly included | Bhav vectors (B-5), full history, Goal Registry, emails not referenced by the task, other connectors' data, tool schemas (rule 1) |
| A plan step in a multi-model plan | Only that step's inputs and the previous step's **output**, not the whole conversation | Other steps' private inputs |

Each call produces a `ContextManifest` (§4.3) that is written to the evidence ledger. The user can always ask "what did you send?".

### 4.2 Level 1: developer graph scope (opt-in)

**Turning it on:**
- **Config:** `[context] developer_graph_scope = true` (default `false`).
- **Per call:** `sri ask --scope graph`, or the Antigravity bridge's "Scoped send" command.
- It is offered only when a graphify graph exists for the active repository.

**Graph source.** graphify output for the repository: `graphify-out/graph.json` in the repo, or `C:/onep/graphs/<project>/graph.json`.
- Format: networkx node-link JSON. The current file for this repo has 1,688 nodes and 3,763 links.
- Nodes carry `source_file`, `source_location` and `community`.
- Link relations: `calls` 992, `contains` 766, `references` 704, `imports_from` 569, `method` 556, `case_of` 163, `implements` 7.

**Freshness gate.** The graph records `built_at_commit`.
- If that differs from `git HEAD` for files in scope, Maya rebuilds the graph incrementally (the graphify workflow) before scoping, or falls back to file-level scope with a warning.
- **Update 2026-12-13:** the canonical graph is now `graphify-out/graph.json` in the repo (1,817 nodes, 3,948 edges, 136 communities, built at `c5eee30` with graphify 0.9.104). `C:/onep/graphs/baseairouting/graph.json` is the old pre-rename snapshot; don't use it.
- **Freshness gate fix:** `built_at_commit` alone is not enough. The 2026-12-13 graph says `c5eee30`, but it already contains *uncommitted* files (`src/quant.rs`, `src/gpu_runtime.rs`). The gate must compare a content hash of the source files (tracked + untracked) against the hash recorded at build time, not only the commit id.

**Algorithm (deterministic, ≤ 50 ms target on a ~2k-node graph):**

```
1. Anchors   ← PointTarget (file:line → node whose source_file/source_location span contains it)
               ∪ symbols named in the task (Needle 3 extraction → match norm_label)
               ∪ top-k retrieval hits mapped to nodes
2. Required  ← anchors (full body) ∪ direct callees' + referenced types' SIGNATURES
               ∪ the containing impl/struct signature ∪ tests that call an anchor (names + bodies if small)
3. Expand    ← weighted BFS from anchors:
               calls (both directions) w=1.0 depth≤2 · references/implements w=0.8 depth≤1
               method/contains w=0.6 (signature only) · imports_from w=0.3 (signature only)
               score(n) = w(rel) · 0.5^depth · (1.2 if same community as anchor)
4. Pack      ← budget B = min(model_ctx · 0.6, policy_cap[destination]) tokens
               always include Required; then add Expand items by score/token (greedy knapsack),
               each as Full | Signature | Summary (Summary = Tier 1B 1-line doc, local only)
5. If Required > B: tell the developer and offer (a) a larger-context model (Varuna's choice), (b) splitting the task
6. Emit ContextManifest; in dev mode show a preview before sending to an EXTERNAL model
```

**Different models get different scopes.** B depends on the model's context window and the destination policy, so the same task sends:
- a tight scope to a small local model,
- a wider one to a large-context frontier model,
- and never anything outside the computed scope.

```rust
pub struct ContextItem     { node_id: String, file: PathBuf, lines: Range<u32>, mode: ItemMode /*Full|Signature|Summary*/,
                             tokens: u32, reason: Reason /*Anchor|Required|Expand{rel,depth,score}*/ }
pub struct ContextManifest { destination: ModelId, scope: ScopeLevel /*L0|L1Graph*/, items: Vec<ContextItem>, total_tokens: u32,
                             excluded_nodes: u32, graph_commit: String, head_commit: String, sha256: [u8; 32], consent: Option<ConsentToken> }
```

### 4.3 Context Scope metrics and gates

| Metric | Target |
|---|---|
| Tokens sent per coding task vs. full-file / full-history baseline | ≥ 70% fewer |
| Task success (pass@1 on the dev task set) vs. the full-context baseline | Within 2 points. Otherwise raise depth or B, and fall back to file-level scope. |
| Out-of-scope leak audit (manifest vs. actual payload bytes) | 0 items outside the manifest |
| Scoping latency | ≤ 50 ms p50 |
| Stale-graph sends | 0 (the freshness gate must catch every one) |

---

## 5. Phased Roadmap (one timeline, Bhav first)

There are four tracks:
- **E** = SRI engine (phase details in the master roadmap).
- **B** = Bhav.
- **M** = Maya product.
- **N** = Neelvaak.

Bhav starts **now**. It is a CPU classifier in its own module and does not depend on engine work.

| ID | Track | Scope | Depends on | Effort | Exit gate |
|---|---|---|---|---|---|
| **B0** | Bhav | `BhavState` contracts, `src/maya/bhav.rs`, neutral and cold-start Bhav, DPAPI store, pipeline order (B-1) and `&BhavState` signatures (B-2) | — | 1 week | 100% of daemon turns carry a `BhavState` (Neutral at first) |
| P1 | Engine | One engine + Qwen3-30B-A3B + tiering fixes | P1.0 ✅ | 3–4 weeks | Master roadmap P1 |
| **B1** | Bhav | Plutchik heads (GoEmotions mapped), Ekman projection, dyads, confidence; embeddings from Tier-1B hidden state until Needle 3 lands | B0 | 2 weeks | Macro-F1 measured and recorded, which sets the initial `reliability` |
| P2 | Engine | Envelope, config, governor, orchestrator (+ VNNI probe, WSL check) | P1 | 2.5 weeks | Master roadmap P2 |
| **B2** | Bhav | `E_u` fast/slow filter, volatility, CUSUM `MoodShift`, per-context models, **Bhav panel** (view, correct, pause, delete), "did I read this right?" | B1 | 2 weeks | Next-turn mood Brier beats persistence; panel works with pause → Neutral |
| P3 | Engine | Real daemon, OpenAI/Ollama/Anthropic/MCP, exact prefix KV fix, KV hibernate | P2 | 3–4 weeks | Master roadmap P3 + D.1 |
| **M0** | Maya | **Context Scope L0**: `ContextBuilder`, per-destination policy, `ContextManifest`, rule-1 tool handles, `SessionFlag` | P3, B0 | 1.5 weeks | Leak audit 0. Unauthorized handle calls 100% flagged. |
| ⭐ **Maya Alpha** | — | Local chat and writing, Bhav panel live, every turn Bhav-routed (α small) | B2, P3, M0 | — | Dogfood 2 weeks |
| P5 | Engine | System 1 tiers, Needle 3 front, speculative, guards, refinement loop | P3 | 4.5–5.5 weeks | Master roadmap P5 + D.3/D.5 |
| **B3** | Bhav | Panksepp motive head (trained on confirmations), motive composition ("affection 40 / lust 30 / protecting 30"), sensitive-dimension rules | B2 + ≥ 200 confirmations | 1.5 weeks | Motive agreement on confirmations ≥ 60% |
| **M1** | Maya | Goal Registry, **Indra + Varuna planners**, stakes classifier, OptionSet UI, preference model (λ ≤ 0.5) | P5, B2 | 2–3 weeks | Regret lower with Varuna-default (K-E3) |
| **B4** | Bhav | **Engine knobs** (§1.2): urgency, focus, frustration, shift → prewarm | M1, P5 | 1 week | Each knob beats knob-off on its metric, or its weight → 0 |
| **B6a** | Bhav | Bhav runtime profile v1: prompt + sampler, Indra mirror / Varuna complement, shown in panel (§9.2) | M1 | 1 week | Tone A/B ≥ 55% vs. Neutral, capability Δ ≤ 1 point |
| ⭐ **Maya Beta** | — | Gmail triage + drafts, Indra/Varuna options, Bhav-driven routing | M1, B3, B4, Gmail part of P7 | — | — |
| P7 | Engine | Voice + point agent, Antigravity bridge, permission gate, Tier 3 gateway, connectors | P5 | 5–7 weeks | Master roadmap P7 |
| **T0** | Maya | Theta spike (§9.1) | — | 0.5 week | Licence OK, plus coverage or VRAM fit |
| **B6b** | Bhav + Engine | Activation-steering hook in SRI + tone-vector bank (§9.2). **Now delivered by Shree S2–S3**: the vectors are Shree's verified vectors. | P5, B6a, S2 | (inside S3) | Per vector: the same gates as B6a |
| **S0–S5** | Shree | Read the *model's* functional emotions: stimulus bank, probe, steering check, sandbox, composition, safety monitor ([SHREE_ROADMAP.md](SHREE_ROADMAP.md)). S0, S1 and S4 can start now. | see SHREE §5 | ≈ 8.5 weeks (net +5) | SHREE §5 gates |
| **M2** | Maya | `E_llm` probe battery (local + frontier), capability-first matching, persona prompts, local matching of the signed profile table, **+ T1 Theta Model Atlas** (§9.1) | P7, B2, T0 | 3–4 weeks | K-E4 win rate ≥ 55%, else α_match → 0 (Bhav stays) |
| **M3** | Maya | **Context Scope L1 (developer graph scope)**: freshness gate, anchors from `PointTarget`, BFS + knapsack, preview, per-step scopes | M0, P7 (`PointTarget`) | 2 weeks | §4.3 gates |
| B5 | Bhav | Voice prosody (personal profile only, opt-in, off in work profile) | P7 voice, B2 | 1–2 weeks | Prosody adds ≥ 3 points macro-F1 over text-only, else unused |
| ⭐ **Maya 1.0** | — | Full single-user product | M2, M3, P7 | — | §7 release gates |
| P4 | Engine | Colibrì-beyond streaming, residency policy (D.2), gguf-inplace | P1 | 5.5 weeks | Master roadmap P4 (can run in parallel if a second developer exists) |
| P6 | Engine | Architecture breadth, long-context KV split | P4 | 5–7 weeks | Master roadmap P6 |
| P8 | Engine + Bhav | Sleep consolidation, including **Bhav recalibration** and Needle fine-tune during sleep | P5, B2 | 3.5–4.5 weeks | Master roadmap P8 |
| N0–N3 | Neelvaak | Legal review, Vak, Neel graph with branch learning, pilot tenant | Maya 1.0 | 10–14 weeks | K-N1/K-N2 (Appendix E.9) |

**Calendar estimate (one developer, sequential):**
- To **Maya Alpha**: ≈ 16–19 weeks (B0, P1, B1, P2, B2, P3, M0).
- To **Maya Beta**: + ≈ 10–12 weeks.
- To **Maya 1.0**: + ≈ 10–14 weeks, so ≈ 36–45 weeks in total. With §9 added (B6a, T0, B6b, T1): ≈ 40–50 weeks. **With Shree S0–S5 (net +5 weeks): ≈ 45–55 weeks.**
- P4, P6 and P8 (performance, breadth, sleep) come after 1.0. Together that is +14–17 weeks.
- With a second developer on P4 in parallel from week ~6, Maya 1.0 ships with streaming at ≥ 18 tok/s instead of P1's ≥ 12 tok/s.
- Neelvaak is a separate track.

**Why this order:** it puts Bhav and the product loop ahead of raw speed. P1's 12 tok/s on Qwen3-30B is enough for Alpha and Beta, because most turns are handled by System 1 and Tier 1B.

---

## 6. Neelvaak Track (organizations)

The full design is in master roadmap Appendix E.9.

| Phase | Scope | Gate |
|---|---|---|
| N0 | Legal review of the EU AI Act (Article 5(1)(f), emotion inference in the workplace), GDPR, India DPDP; consent flows; per-tenant encryption | Written sign-off before any customer data |
| N1 | **Vak**: decision records, objectives and constraints, candidate solutions with logical scores and evidence | Vak advisory output on 30 historical decisions |
| N2 | **Neel**: graph of consenting decision-makers (self-reviewed profiles in the Bhav vector space), conflict branches per problem, multiplicative-weights update from **observed** decisions | K-N1: beats majority and founder-only baselines on held-out decisions |
| N3 | Pilot: side-by-side Neel "likely choice" vs. Vak "logical choice" vs. disagreement flag; outcome tracking updates Vak | K-N2 after 30 decisions |

---

## 7. Release Gates and Metrics

| Area | Metric | Alpha | Beta | 1.0 |
|---|---|---|---|---|
| **Bhav presence** | Turns with a `BhavState` | 100% | 100% | 100% |
| Bhav quality | Macro-F1 (Plutchik-mapped), user "read right" agreement | Measured | ≥ 0.55 / ≥ 60% | ≥ 0.64 / ≥ 70% |
| Bhav reliability → α | α follows calibration (never hand-set) | ✓ | ✓ | ✓ |
| Indra/Varuna | Regret rate, alternate-option open rate on high-stakes turns | — | Varuna-default regret < Indra-default | Same, ≥ 10% open rate |
| Model match | Blind A/B win rate vs. capability-only | — | — | ≥ 55% |
| Bhav tone profile (§9.2) | Tone A/B vs. Neutral; capability Δ | — | ≥ 55%; ≤ 1 point | Same, plus steering |
| Context Scope | Leak audit, tokens saved, pass@1 delta | L0 leak 0 | L0 leak 0 | L1: −70% tokens, Δpass@1 ≥ −2 |
| Privacy | Packet-capture egress with Tier 3 off | 0 | 0 | 0 |
| Rule 1 | Unauthorized handle calls flagged | 100% | 100% | 100% |
| Engine | Master roadmap §5 rows for the phases included | P1/P3 | + P5 | + P7 |

---

## 8. Risks and What Happens When a Gate Fails

| Risk | Response (Bhav is **never** removed; B-3) |
|---|---|
| Bhav misreads emotions (noisy text) | `reliability` drops, so α drops automatically. Sprint: more confirmations, a better embedding source (Needle 3, then a fine-tuned head), per-user calibration. |
| Users find emotional readings intrusive | Bhav panel defaults to plain-language summaries, LUST and other sensitive dimensions hidden, one-tap pause (Neutral mode, B-4) |
| Indra/Varuna options feel like friction | Low-stakes tasks already auto-run Varuna. If the alternate is opened < 10% of the time, collapse it to a one-line link. |
| Affect matching picks worse models | Impossible by design (capability first). If A/B shows no gain, α_match → 0 while Bhav keeps driving stakes, knobs and planning. |
| Graph scope drops needed context | Required set always included. Δpass@1 gate. Automatic fallback to file-level scope. |
| Stale graph | Freshness gate blocks the send and triggers an incremental rebuild |
| Persona or emotional data leaks | Allowlist `GatewayPayload`, B-5, packet-capture CI, `SessionFlag` on any egress without consent |
| Neelvaak legal exposure | N0 legal review is a hard gate. No voice or camera affect, consented profiles only. |

**Not decided yet (owner's call):**
- Whether Maya Alpha ships before P4 streaming performance (this plan says yes).
- Whether to staff a second developer for P4 in parallel.

---

## 9. Theta, MSA2/MFlashKV and other user-side tools (added 2026-12-13)

### 9.1 What Theta can and cannot do (checked against its README)

Theta, from Weight Space Labs (`pip install wsl-theta`, code MIT), comes in three sizes: 200M, 1B and 3B parameters. It encodes a PyTorch model's weights into latents and decodes them back. The API is `WeightSpacePipeline.encode / decode`. It was trained on 50,000 open-weight models. A `theta-embeddings` dataset ships precomputed vectors for those models.

**Weights do not hold "emotions" that can be pulled out.** A model's tone comes from its behaviour (prompt, sampling, activations), not from a readable emotion field in its weights. Theta's own results also rule out decoding weights to reconfigure a model:
- Reconstruction top-1 averages 55.0% (Theta-3B) against 77.7% for the original networks.
- ViT-S on ImageNet reconstructs at 0.8% (30.6% after refinement).
- The largest language model it was tested on is GPT-2 with 6 layers × 128 hidden size. Its loss went from 4.75 to 6.49.
- Nothing has been reported at the scale of a 30B MoE.
- The README states no support for LoRA adapters, no VRAM figures, no weight license, and no results for predicting model properties.

**Decision:** Theta is used **only** as (a) a map of models for matching and (b) a speed-up for training Bhav's own small heads. Emotion-based configuration uses the runtime methods in §9.2. **Bhav stays at the center either way (B-1).**

| ID | Use of Theta | Where | Gate (fallback if it fails) |
|---|---|---|---|
| **T0** | Spike: install `wsl-theta` in a Python sidecar; check which of our candidate open models are already in `theta-embeddings`; measure encode VRAM and time on the RTX 5060; read the model cards for the weight license | Before M2 | Licence acceptable **and** (dataset covers ≥ 5 candidates **or** encoding fits in 8 GB) → else drop T1 |
| **T1** | **Model Atlas**: each open-weight candidate model gets a Theta vector. Its affect and capability profile (`E_llm`) is first estimated from its k nearest already-probed neighbours, then confirmed by a short probe. This makes adding a new local model cheaper. Closed frontier models have no weights, so they always go through the full probe battery. | Inside M2 | On held-out models, the kNN-predicted `E_llm` beats a "same model family" baseline (Spearman ρ higher by ≥ 0.1) → else Theta is used only for a "similar models" list |
| **T2** | **Bhav head personalisation**: per-user recalibration of the Plutchik and Panksepp heads (small MLPs, the kind of network Theta was tested on). It is run as latent optimisation during sleep (P8). The README reports 1.23–1.46× fewer steps than Adam on average, and 2.8× in its best case. | Inside P8 | Reaches the same per-user macro-F1 in fewer steps than Adam, **and** the decoded head is never worse on validation than the current head → else plain Adam |

Theta runs locally and sees only model weights, never user data. B-5 is unchanged.

### 9.2 Configuring the model to the user's emotion (the right mechanism)

Bhav's `BhavState` drives a **Bhav runtime profile** each turn. Indra *mirrors* the user's state; Varuna *complements* it. For example, when frustration is high:
- Indra gives a fast, direct answer.
- Varuna gives calm, step-by-step guidance, offering fewer options.

| Layer | What it changes | Local models | External models | Phase |
|---|---|---|---|---|
| Prompt | Persona and style instruction | ✓ | Only a fixed, emotion-free style phrase ("concise, step-by-step"), never a Bhav vector (§4.1). Off in the work profile. | B6a |
| Sampler | Temperature, length cap, reasoning effort, how early to escalate | ✓ | Reasoning-effort and length options only | B6a |
| **Activation steering** | A tone vector added to the residual stream at a middle layer. Strength = α × the Indra/Varuna choice. Vectors are built from **public** contrastive prompts, never from user text. | ✓ (an SRI forward-pass hook) | ✗ | B6b |
| Experts | Pre-warm the experts this tone/task usually uses | ✓ | ✗ | B4 (exists) |

Rules:
- Steering changes **tone, not facts**.
- The panel always shows the active profile (for example "Tone: calm · Varuna"), and one tap turns it off. Turning it off sets the profile to Neutral; it does not remove Bhav.
- Each layer is gated separately (§7). A layer that fails has its weight set to 0.

### 9.3 MiniMax Sparse Attention 2 (MSA2) and MFlashKV

MSA2 (arXiv 2612.07395, 2026-12-04) is the attention used in **every layer of MiniMax-M4**. M4 has 2.74T parameters, and its weights have not been released (no date or license). We cannot run M4 on the laptop, so we use the paper's **ideas**:

| MSA2 idea | Maya use | Phase | Gate |
|---|---|---|---|
| Two-layer lookahead | Prefetch KV blocks and experts two layers ahead (already D.1 / P4) | P3, P4 | Master roadmap |
| Low-precision index scoring + top-k block selection | **Long memory (Mode A)**: keep FP8 index keys per 16-token block in RAM and the full KV on NVMe; fetch only the top-k blocks a query needs. Qwen3 was trained dense, so this is approximate and **Mode E (full KV) stays the default**. | P6 (long-context KV split) | Long-context retrieval and needle tests within 2 points of full KV, else Mode E only |
| MFlashKV SSD KV engine | **Instant resume**: every conversation's KV is hibernated to NVMe; reopening it does not re-run prefill. Long documents fit on 8 GB VRAM. | P3 (D.1) | Resume time-to-first-token ≤ 20% of re-prefill |

The vendor's figures (4× smaller KV than M3; 4.48× faster prefill and 8.00× faster decode than MSA) are not ours. We measure our own on Qwen3.

### 9.4 Other tools from `options`, ranked for the user app

All figures come from video transcripts and the vendors' own claims. Each tool enters only through a bake-off against what we already have.

| Rank | Tool (transcript #) | Maya use | Phase |
|---|---|---|---|
| 1 | **Antigravity offline agents** that use OpenAI-compatible local servers (#42) | Point Antigravity's offline mode at Maya's OpenAI-compatible endpoint (already in P3). This gives a local coding agent with Bhav and Context Scope, with no extra code. | P3 acceptance test |
| 2 | **Hermes-style skill documents** (#141) | After a hard task succeeds, write a skill doc. Sleep (P8) merges these docs into memory. | P8 |
| 3 | **Liquid D1 3B (open-weight, decides in one forward pass)** (#37) | Candidate for the stakes classifier and Indra/Varuna triage | M1 bake-off vs. the current System 1 |
| 4 | Visual document retrieval, 4.5B with 128-dim vectors (#61) | Search Gmail PDFs and attachments, then send only the matching pages (Context Scope L0). It is 8.5 GB, so it needs quantisation or RAM offload. | P7 option |
| 5 | Voice-ready small models: Nemotron 3.5 Bolt E2B (#1), LFM3 audio (#24) | Voice-stack candidates | P7 bake-off |
| 6 | MiniCPM-V 4.7 lookahead expert streaming (#30) | A competitor to compare SRI streaming against (same idea, on a phone) | P4 benchmark |
| — | Not used: Extropic Z1T (#52, hardware not available), Zuna EEG (#159), weight decoding per emotion (§9.1) | — | — |

### 9.5 Roadmap changes

New rows for the §5 table:
- **B6a** Bhav runtime profile v1 (prompt + sampler, Indra mirror / Varuna complement, panel display). Depends on M1. 1 week.
- **T0** Theta spike. 0.5 week, before M2.
- **B6b** Activation steering hook in SRI plus a tone-vector bank. Depends on P5 and B6a. 2 weeks.
- **T1** Model Atlas inside M2. +1 week.
- **T2** Bhav latent optimisation inside P8. +0.5 week.

**Calendar:** Maya 1.0 moves from ≈ 36–45 weeks to **≈ 40–50 weeks** (+4.5 weeks: B6a, T0, B6b, T1). T2 comes after 1.0.

New §7 gates:
- **Bhav tone profile:** blind A/B tone preference ≥ 55% against the Neutral profile, and capability regression ≤ 1 point on the eval suite.
- **Steering:** the same two gates per vector. Any vector that fails is removed from the bank.

### 9.6 Best results, in order

1. **B6a: prompt and sampler profile driven by Bhav.** This is the biggest change users will notice. It is cheap and runs on every model, external models included (as an emotion-free style phrase).
2. **Instant resume with MFlashKV (P3).** This makes Maya feel like it remembers.
3. **Antigravity offline mode → Maya's OpenAI endpoint.** It needs almost no work.
4. **B6b: steering on local models.** This gives deeper tone control than prompts.
5. **T1: Theta Model Atlas.** This makes adding new local models cheaper.
6. **T2: Theta for personalising Bhav's heads.** This is research and depends on its gate.

**Rejected:** decoding new weights per emotion with Theta. Its own numbers rule it out (§9.1).

Sources:
- Theta README: https://raw.githubusercontent.com/weightspacelabs/theta/main/README.md
- MSA2 paper: https://alphaxiv.org/abs/2612.07395
- `options` transcripts #1, #24, #30, #37, #42, #52, #61, #141, #159


---

## 10. Shree (the model-side mirror of Bhav)

Shree reads **functional emotions from ML models**. It works in three modes:
- white-box: activation vectors, checked by steering;
- black-box: sandbox behaviour;
- weights only: a Theta-like prediction from the weights.

Its output uses Bhav's `AffectVector`, extended with `vad`, so the user and the model share one emotion space. It supplies M2's model-side `E_llm`, B6b's tone vectors, a live safety monitor (which raises `SessionFlag`) and B4's expert map.

Bhav stays at the center: Shree never reads the user. The full spec is in [SHREE_ROADMAP.md](SHREE_ROADMAP.md).

---

## 11. Species catalog (models and tools from `options`)

Each AI lab is treated as a species: a shared core of LLM abilities plus traits specific to that lab. Shree measures each species' functional Panksepp-analogue profile and uses it as a prior. A new model from a known lab inherits that prior, then a probe measures its own deviation.

The local picks, external escalation menu, patterns, security tests and rejects are in [MAYA_SPECIES_CATALOG.md](MAYA_SPECIES_CATALOG.md).

---

## 12a. Graph1 (emotional multi-agent layer, added 2026-12-15)

[GRAPH1_ROADMAP.md](GRAPH1_ROADMAP.md) has the full spec.
- Graph1 breaks a request into a task graph with one owner per node.
- Agents get Leader / Follower / Auditor role cards. Shree's emotional drivers (responsibility, group care, security, curiosity, diligence) make agents *want* to contribute.
- The daemon enforces rules, leases and exactly-once execution.
- Bhav rules hold: the planner takes `&BhavState`, and Bhav data never enters an agent's context.

## 12. Build order

The build order (what to do next, by module and model, with task IDs for agents) is in [MAYA_BUILD_ROADMAP.md](MAYA_BUILD_ROADMAP.md).

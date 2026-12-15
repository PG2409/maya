# MAYA Build Roadmap: modules, models, phases

> **Status:** 2026-12-15 (§1 state refreshed; §12 Graph1; §13 12-hour sprint).
> **Purpose:** this file sets the build order. It says what to build next, which module it belongs to and which model each part uses. Every task has an ID you can give to `@coder`, and every phase has an exit gate.
> **Detail lives in:**
> - [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md): Phase 1 file-level spec.
> - [SRI_MASTER_ROADMAP.md](SRI_MASTER_ROADMAP.md): engine phases P0–P8 and their gates.
> - [MAYA_ROADMAP.md](MAYA_ROADMAP.md): Bhav rules, Context Scope, Indra/Varuna.
> - [SHREE_ROADMAP.md](SHREE_ROADMAP.md): reading model emotions.
> - [MAYA_SPECIES_CATALOG.md](MAYA_SPECIES_CATALOG.md): why each model was picked.
> - [GRAPH1_ROADMAP.md](GRAPH1_ROADMAP.md): governed multi-agent task graphs with emotional contribution drivers.
> - [AGENT_PROMPTS.md](AGENT_PROMPTS.md): copy-paste prompts per task (§8 is the 12-hour sprint).
>
> **Order rule:** when the docs disagree on *order*, this file wins. IMPLEMENTATION_PLAN's flowchart runs P1 → P8 in a straight line. Maya moves P4, P6 and P8 to after Maya 1.0 (see Stage 5).

---

## 1. Where you are now

| Item | State | Evidence |
|---|---|---|
| P0: jev → SRI rename | ✅ Done | `cb9139b`, `ebb02c1` |
| P1A: OLMoE baseline (57–67 tok/s direct, 9.71 tok/s capped) | ✅ Done | IMPLEMENTATION_PLAN baseline |
| P1.0: `ResolvedBudget`, live WDDM caps, `cuMemGetInfo` probe | ✅ Done | `c5eee30` (branch `sri/phase1-engine`). `@coder` reported **168/168 tests, 0 clippy warnings**, and no hardcoded 768 / 64 MiB reserves. `sri doctor` live values: **VRAM ceiling 6,580 MiB, RAM ceiling 11,586 MiB, WDDM OS reserve 1,543 MiB, OS RAM reserve 4,506 MiB**. The OLMoE direct/capped parity run was started; its result isn't in the screenshot, so re-run it once P1-A compiles. |
| P1 spec: `@planner` mapped Phase 1 (Tasks 1.0–1.6, `TefqMoeEngine` + `tefq_store.rs` + Qwen3-30B-A3B) into IMPLEMENTATION_PLAN.md | ✅ Written (uncommitted edit to IMPLEMENTATION_PLAN.md) | The Qwen3-Coder GGUF was verified on Hugging Face (size only, not downloaded) |
| P1 Batch A: Tasks 1.1 + 1.2 | ✅ Committed | `46ae579` |
| Tasks 1.0, 1.3–1.6: Qwen3 pack + fixtures, 4-tier store, `TefqMoeEngine` (replaces `olmoe.rs`), feature gating, `sri lab`, parity suites | ✅ Committed | `b03b509`, `7d3ba1d`, `979c76a`, `c410068`, `e8b063b` |
| Results (2026-12-14) | **190/190 tests, 0 clippy warnings, 0 import cycles.** OLMoE 3/3 × 64 exact (52.3–53.1 tok/s direct, 8.6–14.4 tok/s capped). **Qwen3 3/3 × 32 exact at 5.00 tok/s** (92.4% HOT+WARM hit rate, 14,332 D2H demotions in 128 tokens). | Graph `e8b063b`: 1,953 nodes, 4,318 edges, 147 communities |
| **Phase 1 gate (Qwen3 ≥ 12 tok/s)** | ❌ **Phase 1 gate: NOT passed (7.82 tok/s)** — `128`-tok `code.txt` (`--vram-cap-mb 5632 --ram-cap-mb 9216`): `7.82 tok/s` decode (`3.95` prefill), `92.6%` HOT+WARM hit rate (`57.2%` HOT + `35.4%` WARM), `6.9` D2H demotions/token (`887` total, down 16x from `14,332`), `6,872.4 MiB` VRAM peak (`SRI_PROFILE=1`). Parity: `Qwen3 3/3 × 32` (`9.27–11.57 tok/s`), `OLMoE 3/3 × 64` Direct (`49.3–52.5 tok/s`) & Capped (`12.3–17.5 tok/s`). | `tefq_engine.rs`, `tefq_store.rs`, `gpu_runtime.rs`, `quant.rs` |
| Real chat server | ⬜ `server.rs` `/v1/chat/completions` still runs the research-only `SparseModel` demo. The real engine is reachable only through `sri generate`. | `src/server.rs:1543`, `src/main.rs:2125` |
| Maya, Bhav, Shree, Graph1 | ⬜ Design only. `src/maya/` does not exist. | MAYA, SHREE, SPECIES, GRAPH1 docs |

**Fastest route to a demo:** the 12-hour sprint in §13.

**Model choice to confirm in Task 1.0:**
- The verified download is **Qwen3-*Coder*-30B-A3B-Instruct** (Q4_K_M, 18,556,689,568 bytes).
- It is the same `qwen3moe` architecture, so the engine work is identical.
- It is tuned for code. Maya's chat and Gmail turns would do better on the general **Qwen3-30B-A3B-Instruct-2507** Q4_K_M.
- **Recommendation:**
  - Use Coder for the Phase 1 parity gates, because the fixtures are coding prompts.
  - Add the general Instruct model as a second pack in P3. The engine runs both.

---

## 2. System map: 4 layers

```
┌─ L4  MAYA APP ──────────────────────────────────────────────────────────────────────────────┐
│ Mission Control UI · Bhav panel · OptionSet cards · Goal Registry · Context preview        │
│ Voice (ASR/TTS) · Point agent (UIA) · Connectors: Gmail, Antigravity                         │
└───────────────▲─────────────────────────────────────────────────────────────────────────────┘
                │ sanitized state + task payloads only (rule 1)
┌─ L3  MAYA BRAIN (src/maya/) ────────────────────────────────────────────────────────────────┐
│ BHAV (spine) → Triage → Indra / Varuna → Stakes → OptionSet → Model match → Context Scope   │
│ Tool handles · SessionFlag · Consent tokens · Evidence ledger · Runtime profile (tone)       │
└───────────────▲─────────────────────────────────────────────────────────────────────────────┘
                │ one call shape: run(model_id, ContextPacket, RuntimeProfile)
┌─ L2  SRI ENGINE (src/, crates/sri-hal) ─────────────────────────────────────────────────────┐
│ Tier 0 rules/decider · Tier 1A Needle · Tier 1B small LM · Tier 2 streamed MoE · Tier 3 API │
│ tefq_engine · tefq_store (HOT/WARM/STAGE/COLD) · gpu_runtime+PTX · quant · KV/prefix/hibern. │
└───────────────▲─────────────────────────────────────────────────────────────────────────────┘
                │ activations / steering hook (Shree), packs (convert)
┌─ L1  SIDECARS (Python, local, optional) ─────────────────────────────────────────────────────┐
│ shree/ (probe, sandbox) · bhav training (GoEmotions) · theta (Atlas) · TimesFM (slow forecast)│
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Model registry: what each model does

**Status key:**
- ✅ in use
- 🟡 chosen, not wired yet
- 🧪 bake-off candidate, must win its slot
- ⏭ after 1.0

All picks outside the first two rows start with **V0**: check the weights, licence and size on Hugging Face (numbers from SPECIES are video claims).

### 3.1 Engine models (L2)

| Model | Tier / role | What it does in Maya | Runs on | Module | Phase | Status |
|---|---|---|---|---|---|---|
| **OLMoE-1B-7B** Q4_K_M | Regression reference | **Not user-facing.** Proves every engine change keeps exact greedy output and speed (57 / 9.7 tok/s). | GPU direct + capped | `tefq_engine`, `tests/tefq_engine_parity.rs` | P1 → forever | ✅ |
| **Qwen3-Coder-30B-A3B** Q4_K_M | **Tier 2 (main brain)** | Hard reasoning and coding: Varuna plans, point-agent code edits, long answers. 128 experts, top-8, streamed from NVMe. | SRI 4-tier streaming (VRAM ≤ 6.58 GiB, RAM ≤ 11.48 GiB) | `tefq_store`, `tefq_engine` | P1 | 🟡 |
| **Qwen3-30B-A3B-Instruct-2507** Q4_K_M | Tier 2 (general) | Chat, writing, email drafts. Same engine, second pack. | Same | Same | P3 | 🟡 |
| **Needle 3** (9–29 MB) | **Tier 1A** | Intent + tool-call extraction in milliseconds ("send email to X" → structured call) | CPU | `triage.rs` | P5 | 🧪 (Windows support unknown) |
| **Liquid D1 3B / LFM3 1.7B** | **Tier 0 decider** + stakes | Yes/no and class decisions in one forward pass: is this risky? Indra or Varuna? Approve this tool call? | GPU or CPU, ~1 GB | `triage.rs`, `maya/stakes.rs` | P5 / M1 | 🧪 vs. Needle and the logistic baseline |
| **Tier 1B small LM**: SparkX 2.6 4B, K2 Horizon 7B or Qwen3.5-4B (Ollama Modelfile already in `C:\onep\models`) | **Tier 1B (fast writer)** | Quick answers, Indra/Varuna *plan sketches*, speculative drafter for Tier 2, Bhav encoder later | GPU, fits 8 GB at 4-bit | `tefq_engine` (dense path) or sidecar | P5 | 🧪 (one winner) |
| **Frontier APIs**: Opus 5.5 / Fable 5.2, GPT-6 Sol, Gemini 4 Neon, DeepSeek V4.1 Flash | **Tier 3** | Only when the user says so. **Advisor mode**: they return a plan; the local model does the work. | Internet, consent token | `maya/gateway.rs` | P7a | 🟡 |
| **Qwen4-35B-A3B** | Next Tier 2 | Replaces Qwen3 once its "engram" memory table can sit in RAM or SSD | SRI + new arch | `tefq_engine` arch | P6 | ⏭ |
| **Nemotron 3 Nano Omni 30B-A3B** | Perception | Screens, images, audio, documents for the point agent | SRI + Mamba-hybrid | arch + `point/` | P6 → P7b | ⏭ |

### 3.2 Bhav models (L3, all local, user data never leaves)

| Model | What it does | Size / place | Phase | Status |
|---|---|---|---|---|
| **Bhav encoder** (start: Qwen3.5-0.8B hidden state; later: the Tier 1B winner or Needle) | Turns each user message into an embedding | CPU sidecar → Rust | B1 | 🟡 |
| **Bhav affect heads** (tiny MLPs) | Embedding → Plutchik 8 → Ekman 6 projection, 8 dyads, **VAD 3**, confidence. Trained on GoEmotions (mapped), then calibrated per user. | < 5 MB, CPU, < 5 ms | B1 | 🟡 |
| **E_u filter** (math, no model) | Fast mood + slow trait (Kalman-style), CUSUM `MoodShift` | CPU | B2 | 🟡 |
| **Panksepp motive head** (tiny MLP) | Why the user wants this: SEEKING / CARE / FEAR … for the task | CPU | B3 | 🟡 (needs ≥ 200 confirmations) |
| **Voice prosody head** | Adds emotion from tone of voice (personal profile only, opt-in) | CPU | B5 | ⏭ (optional) |

### 3.3 Shree models (reading the *model's* functional emotions)

| Model | What it does | Phase | Status |
|---|---|---|---|
| **Shree-Probe** (linear directions, no training run) | Reads emotion directions from a local model's activations; verified by steering | S1–S3 | 🟡 |
| **Shree composition** (logistic regression) | Basic scores + context → complex states (desperation, resignation …) | S5 | 🟡 |
| **Theta-200M / 1B** (Weight Space Labs) | Atlas: predicts an unprobed model's profile from its weights; speeds up Bhav head training | T0 → T1 / T2 | 🧪 |

### 3.4 Senses and tools (L4)

| Model / tool | What it does | Phase | Status |
|---|---|---|---|
| **Speech → text**: whisper.cpp (large-v3-turbo, MIT) as baseline; **LFM3 audio** (#24) as challenger | Voice input, meeting notes, voice-memo transcripts | P7b | 🟡 / 🧪 |
| **Nemotron 3.5 Bolt E2B** (speech mode) | Fast spoken replies | P7b | 🧪 |
| **Text → speech**: Kokoro-82M (Apache-2.0) as baseline; LFM3 audio / Bolt E2B speech mode as challengers | Spoken replies, read-aloud of emails and PDFs | P7b | 🟡 / 🧪 |
| **Image → text**: **SenseNova Loop 9B** (#19, 5.6 GB 4-bit) as primary; Gemma 4 12B (#105) / Phi-4 Reasoning Vision 15B (#151) as challengers | Photos, screenshots, handwriting, charts → text or JSON | P7a | 🧪 |
| **PDF → text**: text-layer extraction in Rust (no model) first; scanned pages are rendered to images, then image → text | Gmail attachments, documents | P7a | 🟡 |
| **Video / audio files → text**: Nemotron 3 Nano Omni (#127) | Video understanding | P6 → | ⏭ |
| **Windows UIA** (no model) | Point agent: what is under the cursor or selected | P7b | 🟡 |
| **Tens EV 4.5B** | Searches PDFs and attachments as images; sends only the matching pages | P7b | 🧪 |
| **SenseNova Loop 9B** | Invoices and receipts in email → JSON | P7b | 🧪 |
| **TimesFM 2.5** | Slow-level forecast of the expert working set and the user's daily rhythm (fast level = EWMA/CUSUM) | P4 / P8 | ⏭ |

---

## 4. Module catalog

**Kind key:** E = engine, M = Maya brain, S = Shree, A = app.

| ID | Module | Files | Purpose | Uses models | Inputs → outputs | Depends on | Phase |
|---|---|---|---|---|---|---|---|
| E1 | **HAL** | `crates/sri-hal/src/*` | Platform: IoRing, direct I/O, `ModelSpec`, `ModelAdapter` | — | — | — | P0/P1 🟡 |
| E2 | **Convert / inspect** | `src/convert.rs`, `src/inspect.rs` | GGUF → TEFQ 4 KiB-aligned expert packs; reads model metadata | All GGUF models | `.gguf` → `*.tefq` + `manifest.json` | E1 | P1 🟡 |
| E3 | **Quant** | `src/quant.rs` | CPU dequantise and matvec (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, IQ2/3) | — | bytes → f32 | — | P1 🟡 |
| E4 | **GPU runtime** | `src/gpu_runtime.rs`, `src/kernels.ptx` | CUDA kernels: matvec, RMSNorm, RoPE, GQA attention, SwiGLU, async D2H | — | device buffers | E3 | P1 🟡 |
| E5 | **Expert store** | `src/tefq_store.rs` | HOT/WARM/STAGE/COLD exclusive tiering, O(log n) LRU, async demotion | Tier 2 models | (layer, expert) → resident pack | E1, E4 | P1 ⬜ |
| E6 | **Engine** | `src/tefq_engine.rs` (replaces `olmoe.rs`) | Forward pass for qwen3moe and olmoe; tokenizer; generate | OLMoE, Qwen3 | tokens → tokens + telemetry | E2–E5 | P1 ⬜ |
| E7 | **Budget / doctor** | `src/budget.rs`, `src/doctor.rs` | Memory envelope, hardware probe | — | hardware → `ResolvedBudget` | — | ✅ |
| E8 | **Config / governor / orchestrator** | `src/config.rs`, `src/governor.rs`, `src/orchestrator.rs` (new) | `~/.sri/config.toml`; threshold governor; which models are loaded | All | config + load → slot decisions | E6, E7 | P2 |
| E9 | **Daemon + KV** | `src/server.rs`, `src/kv_cache.rs`, `src/prefix_kv.rs`, `src/kv_hibernate.rs` (new) | `/v1/*` OpenAI / Ollama / Anthropic / MCP API; exact prefix KV (fixes the cosine-reuse bug); **instant resume** (KV saved to NVMe, MFlashKV-style) | Tier 2 | HTTP → stream | E6, E8 | P3 |
| E10 | **System 1** | `src/triage.rs`, `src/speculative.rs`, `src/guardrail.rs`, `src/stability.rs`, `src/ngram_memory.rs` | Tier 0/1A/1B routing, speculative decoding, guards, refinement loop | Needle 3, D1/LFM3, Tier 1B | request → tier + draft | E9 | P5 |
| E11 | **Prefetch / residency** | `src/os_prefetch.rs`, `src/adaptive.rs` | Lookahead, W-TinyLFU, batch-union, residency hysteresis | Tier 2 | router traces → prefetch | E5 | P4 |
| E12 | **Arch breadth** | `src/tefq_engine.rs` + new arch files | Engram table, Mamba-hybrid, MLA/DeltaNet, long-context sparse KV (MSA2 ideas, Mode A) | Qwen4, Nemotron | — | E6 | P6 |
| E13 | **Sleep** | `src/sleep.rs` (new) | Overnight: domain pins, router MLP, relayout, Bhav recalibration, skill docs | All | logs → updated models | E10 | P8 |
| M1 | **Bhav** | `src/maya/bhav.rs`, `bhav_heads.rs`, `bhav_store.rs` | `BhavState` each turn (B-1 … B-5); DPAPI-encrypted store; pause/delete | Bhav encoder + heads | message → `BhavState` | — | B0–B3 |
| M2 | **Triage + stakes** | `src/maya/stakes.rs` | Stakes = irreversible action × charged state × uncertainty | D1 / logistic | (task, `&BhavState`) → stakes | M1, E10 | M1 |
| M3 | **Planners** | `src/maya/goals.rs`, `indra.rs`, `varuna.rs`, `options.rs`, `preference.rs` | Goal Registry; Indra (now-state plan) vs. Varuna (goal plan); OptionSet; learns preference | Tier 1B (sketch), Tier 2 (deep) | (task, `&BhavState`) → `OptionSet` | M1, M2 | M1 |
| M4 | **Runtime profile** | `src/maya/runtime_profile.rs` | Tone: prompt + sampler (B6a) + steering (B6b); Indra mirrors, Varuna complements | Any | `&BhavState` → `RuntimeProfile` | M1, M3, S | B6a / B6b |
| M5 | **Model match** | `src/maya/matching.rs` | Capability first, affect second; uses Shree profiles + species prior + Atlas | All | (step, `&BhavState`) → `model_id` | M1, S | M2 |
| M6 | **Context Scope** | `src/maya/context_scope.rs` | L0 minimum-necessary per destination; L1 developer graph scope (graphify); `ContextManifest` | — | (step, model) → `ContextPacket` | M5 | M0 / M3 |
| M7 | **Gateway + safety** | `src/maya/gateway.rs`, `tools.rs`, `session_flag.rs` | Tier 3 calls with consent; tool **handles** only (rule 1); `SessionFlag` on violations | Frontier APIs | `ContextPacket` → answer | M6 | M0 / P7a |
| S1 | **Shree sidecar** | `shree/` (Python): `stimuli/`, `probe.py`, `sandbox/` | Builds and verifies emotion vectors; sandbox behaviour tests | Local models; APIs on request | model → `ShreeProfile` | E9 hook | S0–S4 |
| S2 | **Shree runtime** | `src/shree/reading.rs`, `steer.rs` | Live `ShreeReading`; steering hook; safety monitor | Local Tier 2 / 1B | activations → reading | E6 hook | S3 / S5 |
| A1 | **Mission Control UI** | per SRI P3 | Chat, Bhav panel, OptionSet, context preview | — | — | E9 | P3 → |
| A2 | **Connectors** | `src/connectors/gmail.rs`, `antigravity.rs` | Gmail triage and drafts; Antigravity local backend and point bridge | — | — | M7 | P7a / P7b |
| A3 | **Voice + point** | `src/voice/`, `src/point/` | ASR/TTS; UIA pointer target | Whisper, TTS, Bolt E2B | — | E10 | P7b |
| A6 | **Control Center** | UI + `src/skills/` (new) | Skills (SKILL.md, evals, signing, permissions), Models, Media, Connectors, Automations, Privacy, Developer tabs | — | user actions → config / skills store | E9, M7 | Stages 2–4 (§11.3) |
| A7 | **Media I/O** | `src/media/` (new), implements `SensoryBridge` | PDF/image → text (P7a); speech in and out (P7b) | SenseNova 9B, whisper.cpp / LFM3, Kokoro, EV | file/audio → text, text → audio | E8 governor (VRAM hand-off), M6 | P7a / P7b (§11.4) |
| R1 | **ruflo interop** | docs + PermissionGate config | ruflo uses Maya as its Ollama provider; Maya uses ruflo MCP via handles | — | — | E9, M7 | Stage 4 (§11.2) |

---

## 5. Phases in build order

Each phase has a goal, its tasks (IDs to give an agent), the models involved and an exit gate. Effort assumes one developer (plus agents).

### Stage 1: Engine core + Bhav/Shree foundations (now → ~week 8)

| ID | Goal | Tasks | Models | Exit gate | Effort |
|---|---|---|---|---|---|
| **P1-A** | Finish Batch A | Fix the 6 compile errors found on 2026-12-13: **(1)** `src/olmoe.rs:1237-1238`: `FusedSwigluArgs` now takes `CudaView<u8>`, so pass `slice.as_view()` (or `.slice(..)`) instead of `&CudaSlice<u8>`. **(2)** `src/model.rs:1407, 1486, 1797`: add `token_types`, `padding_token_id`, `chat_template` to the `GgufTokenizerMetadata` literals (or `..Default::default()`). **(3)** `src/model.rs:1784`: add the 5 new `GgufArchMetadata` fields. Then clippy clean and commit "Phase 1 Batch A". | — | `cargo test --workspace` green, clippy `-D warnings` clean | 0.5–1 day |
| **P1-1.0** | Golden data | Download the Qwen3 GGUF to `C:\onep\models\qwen3-30b-a3b\`; write `tests/prompts/{chat,code,math}.txt`; generate the OLMoE and Qwen3 greedy fixtures; Pre-Gate 1B with llama-cli and llama-bench | OLMoE, Qwen3-Coder | 3/3 coherent, baseline recorded | 1–2 days |
| **P1-B** | Expert store | Task 1.3: break the model↔olmoe cycle, `kv_cache.rs`, `tefq_store.rs`, tiering tests | — | `tests/tefq_store_tiering.rs`: 0 redundant cold reads, HOT/WARM disjoint | 1 week |
| **P1-C** | One engine | Task 1.4: `tefq_engine.rs` (Qwen3 tokenizer, per-head QK-norm, top-k renormalisation, mixed dtypes, GPU attention path) | OLMoE, Qwen3 | Unit tests pass | 1.5 weeks |
| **P1-D** | Gating + parity | Tasks 1.5 + 1.6: `research` feature, `sri lab`, parity suites; graphify update | OLMoE, Qwen3 | **Phase 1 gate:** GRAPH_REPORT shows no import cycles; token-exact 3/3 (both models), OLMoE ≥ 57 / 9.7 tok/s, **Qwen3 ≥ 12 tok/s**, VRAM ≤ **6,580** MiB (the live ceiling, which is 4 MiB below the 6,584 reference, so the lower value is the gate), RAM ≤ 11,479 MiB (reference; live allows 11,586) | 1 week |
| **B0** ∥ | Bhav skeleton | `BhavState` / `AffectVector` (+ `vad`) contracts; `src/maya/bhav.rs`; Neutral and cold-start mode; DPAPI store | — | Unit tests; Neutral state on every call | 1 week |
| **S0** ∥ | Shree data | Stimulus bank v1 (Plutchik 8 + VAD + agent states), frozen and versioned; sandbox specs | — | Person reviews 100% of it | 1 week |
| **B1** | Bhav reads text | Encoder + heads trained on GoEmotions (Python), exported to Rust; macro-F1 measured | Qwen3.5-0.8B encoder | Macro-F1 recorded → initial `reliability` | 2 weeks |

∥ = can run in parallel with P1. These tasks touch different files: `src/maya/`, `shree/`, and only one `pub mod` line in `lib.rs`.

### Stage 2: Runtime → ⭐ Maya Alpha (~weeks 8–19)

| ID | Goal | Tasks | Models | Exit gate | Effort |
|---|---|---|---|---|---|
| **P2** | Config + governor | `config.toml`, ThresholdGovernor, SlotOrchestrator, VNNI probe, WSL check | Tier 2 | SRI P2 gate | 2.5 weeks |
| **B2** | Bhav over time | E_u fast/slow filter, CUSUM shift, **Bhav panel** (view / correct / pause / delete) | Bhav | Mood Brier beats persistence; pause → Neutral | 2 weeks |
| **P3** | Real daemon | `/v1/*` OpenAI, Ollama, Anthropic and MCP; exact prefix-KV fix; **KV hibernate / instant resume**; second Tier 2 pack (Instruct-2507); Mission Control UI; **Antigravity offline → Maya endpoint** acceptance test | Qwen3 ×2 | SRI P3 gate; resume time-to-first-token ≤ 20% of re-prefill | 3–4 weeks |
| **M0** | Safe context | `ContextBuilder` L0, per-destination policy, `ContextManifest`, tool handles (rule 1), `SessionFlag` | — | Leak audit 0; unauthorised handle calls 100% flagged | 1.5 weeks |
| ⭐ **Alpha** | — | Local chat + writing, Bhav panel live, every turn routed through Bhav | — | 2 weeks of daily use | — |

### Stage 3: Brain → ⭐ Maya Beta (~weeks 19–31)

| ID | Goal | Tasks | Models | Exit gate | Effort |
|---|---|---|---|---|---|
| **P5** | System 1 | Tier 0/1A/1B routing; **bake-offs:** Needle 3 vs. D1 vs. logistic (Tier 0/1A), SparkX vs. K2 Horizon vs. Qwen3.5-4B (Tier 1B); speculative decoding; guards; refinement loop | Needle 3, D1/LFM3, Tier 1B | SRI P5 gate; one winner per slot | 4.5–5.5 weeks |
| **S1–S2** ∥ | Shree v0 | Python probe on the Tier 1B winner: layer sweep, tests (a)(b)(d), then steering test (c), `max_safe_strength` | Tier 1B | ≥ 6/8 Plutchik vectors verified | 2.5 weeks |
| **B3** | Motives | Panksepp head trained on confirmations; motive mix | Bhav | Agreement ≥ 60% | 1.5 weeks |
| **M1** | Indra / Varuna | Goal Registry, both planners, stakes (D1 bake-off), OptionSet UI, preference model, **advisor mode** for Tier 3 | Tier 1B, Tier 2, D1 | Varuna-default regret < Indra-default | 2–3 weeks |
| **B4 + B6a** | Bhav drives the engine and tone | Engine knobs (urgency, focus, frustration, shift → prewarm); runtime profile (prompt + sampler) | All | Each knob beats "off"; tone A/B ≥ 55%, capability Δ ≤ 1 point | 2 weeks |
| **P7a** | Gmail + gateway | Gmail connector (triage + drafts); PermissionGate; Tier 3 gateway with consent + cost-per-task cap; **Gmail prompt-injection red-team suite** | Frontier APIs | Injection suite 100% blocked; 0 egress without consent | 2 weeks |
| ⭐ **Beta** | — | Gmail triage + drafts, Indra/Varuna options, Bhav-driven routing | — | — | — |

### Stage 4: Senses + matching → ⭐ Maya 1.0 (~weeks 31–50)

| ID | Goal | Tasks | Models | Exit gate | Effort |
|---|---|---|---|---|---|
| **P7b** | Voice + point | ASR, TTS bake-off (+ Bolt E2B), UIA point agent, Antigravity bridge, job-object sandbox; optional EV retrieval and SenseNova extraction | Whisper, TTS, Bolt E2B, EV, SenseNova | SRI P7 gate | 3–5 weeks |
| **S3** | Shree in SRI | Activation capture + **steering hook** in `tefq_engine`; repeat S1–S2 on Qwen3-30B (**this delivers B6b**) | Qwen3 | Same gates on Qwen3 | 1.5 weeks |
| **S4** ∥ | Sandbox | Fear / anger / surprise / trust / resignation tests; Panksepp-analogue **species profile** | Local models; APIs on request | 95% CI width ≤ 10 points | 2 weeks |
| **S5** | Live monitor | Composition, `ShreeReading`, safety monitor → `SessionFlag` | Local | Precision ≥ 0.8 | 1.5 weeks |
| **T0** | Theta spike | Licence, coverage, VRAM on the RTX 5060 | Theta | Go / no-go for T1 | 0.5 week |
| **M2** | Model matching | Capability probe battery + Shree profiles + species prior (+ Theta Atlas if T0 says go) | All | Blind A/B ≥ 55% vs. capability-only | 3–4 weeks |
| **M3** | Developer graph scope | L1: freshness gate, anchors from `PointTarget`, BFS + knapsack, preview | — | −70% tokens, Δpass@1 ≥ −2 points, leaks 0 | 2 weeks |
| **B5** | Voice emotion (optional) | Prosody head, opt-in, personal profile only | Bhav | +3 points macro-F1, else unused | 1–2 weeks |
| ⭐ **Maya 1.0** | — | Full single-user product | — | MAYA §7 release gates | — |

### Stage 5: After 1.0

| ID | Goal | Models | Effort |
|---|---|---|---|
| **P4** | Streaming speed: lookahead, W-TinyLFU, batch-union, residency policy, `gguf-inplace` | Tier 2 | 5.5 weeks |
| **P6** | Arch breadth: **Qwen4-35B-A3B** (engram) first, then Nemotron (Mamba-hybrid), ternary; long-context split + MSA2-style sparse KV (Mode A) | Qwen4, Nemotron | 5–7 weeks |
| **P8** | Sleep: consolidation, Bhav recalibration, skill docs (Hermes pattern), Theta T2 | All | 3.5–4.5 weeks |
| **S6 / S7** | Shree-Attrib (emotion neurons and experts → prewarm); Shree-Atlas | Local, Theta | 4–5 weeks |
| **N0–N3** | Neelvaak (legal review first) | Vak / Neel | 10–14 weeks |

**Calendar (one developer):**
- Alpha ≈ week 20.
- Beta ≈ week 35.
- **Maya 1.0 ≈ week 52–62.** This includes the §8 and §11 additions: evidence ledger, morning brief, phone approval, Control Center, Media I/O, ruflo interop. The earlier 45–55 did not include them.
- A second developer on P4 from about week 6 lets 1.0 ship at ≥ 18 tok/s instead of 12.

---

## 6. Parallel lanes for agents

Lanes that do not edit the same files can run at the same time:

| Lane | Phases | Touches |
|---|---|---|
| Engine | P1-B → P1-C → P1-D → P2 → P3 → P5 → S3 | `src/*.rs` engine files, `crates/sri-hal` |
| Bhav | B0 → B1 → B2 → B3 → B4 | `src/maya/bhav*.rs`, `training/bhav/` |
| Shree | S0 → S1 → S2 → S4 | `shree/` (Python) |
| Maya brain | M0 → M1 → M2 → M3 | `src/maya/*` except the bhav files |
| App | Mission Control, P7a, P7b | UI, `src/connectors/`, `src/voice/`, `src/point/` |

**Shared files** (`src/lib.rs`, `Cargo.toml`, `src/main.rs`): only one lane edits them at a time. Merge after each phase gate.

---

## 7. Next actions (in order)

1. **P1-A:** fix the 6 compile errors listed in Stage 1, run the tests and both clippy configurations, and commit Batch A. Use small commits so a quota stop loses less work.
2. **P1-1.0:** download Qwen3-Coder Q4_K_M (18.56 GB) to `C:\onep\models\qwen3-30b-a3b\`. Create the prompts and fixtures, and run Pre-Gate 1B.
3. **P1-B:** give Task 1.3 to `@coder` as its own batch (store + tiering tests only).
4. **B0 and S0 in parallel:** neither needs the engine.
5. **P1-C, then P1-D.** Phase 1 is done when the 12 tok/s Qwen3 gate passes.

---

## 8. Additions so nothing from later requests is lost

These items came from requests made after the implementation run and were not yet in §5. They are placed here:

| ID | Item | Where it goes | Effort | Gate |
|---|---|---|---|---|
| **M0+** | **Evidence ledger**: every model call's `ContextManifest`, consent token and answer source, so "what did you send?" can be answered | Inside M0 (Stage 2) | +0.5 week | 100% of calls logged |
| **A4** | **Morning brief**: local summary of Gmail (+ Calendar connector) with a **sources view**; Bhav picks the timing and tone | Stage 4, after P7a | 1–1.5 weeks | Opened ≥ 50% of days in dogfood |
| **A5** | **Phone approval**: permission-gate requests sent to the phone (Telegram/WhatsApp bridge, Hermes pattern); one tap to allow or deny | Stage 4, inside P7b (optional) | 1 week | No action runs without an approval record |
| **P6+** | **Self-summarisation** of long agent context before it overflows | Stage 5, P6 | inside P6 | Long-task pass rate not worse |
| **X1** | **Mixture of agents** for high-stakes Varuna answers (2–3 models + aggregator), opt-in, cost shown first | Stage 5 | 1.5 weeks | Beats single best model on Maya's hard-task set by ≥ 5 points |
| **X2** | **World-model preview**: Varuna predicts "what happens if I run this" before risky actions | Stage 5, research | — | Prediction accuracy measured before any use |
| **X3** | **CLM scorer** (Contrastive-LM on a Qwen3-8B encoder) as a candidate answer re-ranker | Stage 5, research | — | Blocked: vLLM is Linux-only. Revisit through WSL in P2's WSL check. |
| **X4** | **imro concept catalog** (~440 ideas) | Tracked in SRI_MASTER_ROADMAP Appendix C, not scheduled one by one | — | Pulled in only when a phase gate needs one |

---

## 9. Coverage check: every request since the implementation run

| Your request | Where it is in this build plan |
|---|---|
| Audit + SRI master roadmap, Ollama-like local runtime, System 1 router, NVMe-streamed MoE | Stages 1–2 (P1, P2, P3), §3.1 Tier 2, E5–E9 |
| imro plan | §8 X4 (detail in SRI_MASTER_ROADMAP App. C) |
| CLM + Needle 3 | Needle 3: Tier 1A, P5 bake-off. CLM: §8 X3 |
| v3 brief: MFlashKV vs Graph RAG, stable expert placement, AirLLM bottlenecks, TimesFM, sleep, voice, connectors, local-first | MFlashKV: P3 instant resume. Placement and AirLLM: P4. TimesFM: §3.4. Sleep: P8. Voice: P7b. Connectors: P7a/P7b. Local-first: Tier 3 consent only |
| Maya / Bhav / Indra / Varuna / Neelvaak; Krishna and kundali removed | M1–M3, B0–B5, Stage 5 N0–N3 |
| Security rule 1: don't pass whole tools to Maya; use the API; flag the user | M0 (handles, `SessionFlag`), M7 |
| Bhav at the center | B0 first (Stage 1); every decision module takes `&BhavState` (§4) |
| Context abstraction per model; developer-only graphify option | M0 (L0, all users), M3 (L1, developer opt-in) |
| Theta for emotions + MSA2 / MFlashKV | T0/T1/T2; B6a/B6b; P6 sparse KV; P3 resume |
| Shree (read the model's emotions) | S0–S7, S3 steering hook in the engine |
| Species catalog from `options` | §3 model registry, bake-offs in P5 / M1 / P7b, §8 A4/A5/X1/X2 |
| Modules + models + phases from the current state | §1–§7 of this file |
| ruflo; skills/settings section; text↔voice, image/PDF → text; best models from `options`; fix problems; use the latest graph | §11 (R1, A6 Control Center, A7 Media I/O, §3.4 models, §11.5 fixes, `graphify-out/graph.json`) |

---

## 10. Small-batch prompts for your agents

> **Superseded by [AGENT_PROMPTS.md](AGENT_PROMPTS.md):** the full prompt pack with the agent contract and every phase. P1-A below is done.

Each prompt fits one batch, so a quota stop loses at most one batch. Run `cargo test --workspace` before every commit.

1. **P1-A:**
   > "Fix the 6 compile errors from Phase 1 Batch A. (1) `src/olmoe.rs:1237-1238`: pass `CudaView<u8>` (`.as_view()`) into `FusedSwigluArgs`. (2) `src/model.rs:1407, 1486, 1797`: add the new `GgufTokenizerMetadata` fields. (3) `src/model.rs:1784`: add the new `GgufArchMetadata` fields. Do not change behaviour. Run `cargo test --workspace` and both clippy commands from IMPLEMENTATION_PLAN §Verification 2. Commit as `feat(phase1): batch A — HAL ModelSpec/Adapter, qwen3moe GGUF, quant.rs, PTX kernels`."
2. **P1-1.0:**
   > "Do IMPLEMENTATION_PLAN Task 1.0 only: prompts, OLMoE fixture, download Qwen3-Coder Q4_K_M to `C:\onep\models\qwen3-30b-a3b\`, Pre-Gate 1B, Qwen3 fixture. Do not touch `src/`."
3. **P1-B:**
   > "Do IMPLEMENTATION_PLAN Task 1.3 only (`kv_cache.rs` move, `model.rs` cycle break, `src/tefq_store.rs`) plus `tests/tefq_store_tiering.rs` from Task 1.6. Don't create `tefq_engine.rs` yet."
4. **P1-C:**
   > "Do IMPLEMENTATION_PLAN Task 1.4 only: `src/tefq_engine.rs` replacing `src/olmoe.rs`, with its unit tests from Task 1.6 §3."
5. **P1-D:**
   > "Do IMPLEMENTATION_PLAN Tasks 1.5 and 1.6 (§1, §2, §4), then run the full Phase 1 exit gate and report every number."
6. **B0** (parallel):
   > "Create `src/maya/mod.rs` and `src/maya/bhav.rs` with the `BhavState`, `AffectVector` (+ `vad: [f32;3]`) and `BhavMode` contracts from MAYA_ROADMAP §1.1. Neutral and ColdStart constructors, unit tests. Add only `pub mod maya;` to `lib.rs`."
7. **S0** (parallel):
   > "Create `shree/stimuli/` per SHREE_ROADMAP §3.1 as versioned JSONL, plus `shree/README.md`. No Rust changes."

---

## 11. Update 2026-12-13 (2): ruflo, Control Center, Media I/O, problem fixes

### 11.1 What Maya can do today with voice, images and PDFs

**Nothing yet.** The checks:
- The HAL has a `SensoryBridge` **trait** with four methods: `poll_vad_speech`, `speak_async`, `read_accessibility_tree`, `capture_screen_on_change` ([crates/sri-hal/src/lib.rs:819](crates/sri-hal/src/lib.rs#L819)).
- **No code implements it.**
- No speech-to-text, text-to-speech, OCR, image or PDF code exists anywhere in `src/` or `crates/`.

These are now scheduled as the **Media I/O** module (A7, below). The models are in §3.4.

### 11.2 ruflo: interoperate, don't embed

What ruflo is, per its README (MIT):
- An agent meta-harness for Claude Code and Codex, formerly Claude Flow.
- A Node/TypeScript runtime plus some Rust/WASM.
- 98 agents, 30 skills, 27 hooks, AgentDB vector memory, an MCP server (`npx -y ruflo@latest mcp start`), multi-provider routing including Ollama.
- About 84k stars. Its benchmarks and "89% routing accuracy" figure are self-reported.

| Option | Verdict | Why |
|---|---|---|
| Embed ruflo inside Maya | ❌ | It would add a second router that ignores Bhav (breaks B-1/B-2). It needs a Node runtime and has optional cloud parts. `init` writes into project folders. Mods run with your account's permissions (conflicts with rule 1 and local-first). |
| **ruflo → Maya as a model provider** | ✅ | ruflo already supports Ollama. Maya's P3 daemon serves an Ollama/OpenAI-compatible API, so ruflo swarms can run on Maya's local models with **no Maya code**. |
| **Maya → ruflo MCP as an optional tool source** | ✅ developer opt-in | Connected through PermissionGate, exposing **only allow-listed handles** (rule 1), never ruflo's full tool list |
| **Copy ruflo patterns** | ✅ | (1) **PII action per trust level**, BLOCK / REDACT / HASH / PASS, built into M0's `ContextBuilder` policy. (2) **Permission levels** read / write / manage / full with ask / auto, default read + ask, used in PermissionGate. (3) **SKILL.md skill format**, so skills can be imported (Control Center). (4) **Signed-install verification** (`ruflo verify`-style), used for skill signing. (5) Hooks (pre/post tool events), used in the Control Center. |

**Phase R1** (Stage 4, developer opt-in, 1 week):
- ruflo-on-Maya acceptance test.
- MCP handle allowlist.
- **Gate:** 0 tools reachable outside the allowlist; every call flagged or approved.

### 11.3 Control Center: one place for skills and everything else (module A6)

A single section in Mission Control. Every tab writes to `~/.sri/config.toml` or the signed skills store, never to the project.

| Tab | What the user can do | Built in |
|---|---|---|
| **Skills** | Create, edit, import (**SKILL.md format**: Claude Code / ruflo / Hermes skills), **test with evals** before enabling, version, enable or disable, set per-skill permissions (read / write / manage / full; ask / auto). Imported skills are signed locally after review; no marketplace auto-install. | Stage 3 (after M1) |
| **Models** | See installed models and which tier/slot each fills (§3); download, remove, pin; bake-off results; Shree profile per model | Stage 2 (list), Stage 4 (profiles) |
| **Media** | Voice on/off, wake word, input language, TTS voice; image/PDF reading on/off | Stage 4 |
| **Connectors** | Gmail, Calendar, Antigravity, ruflo MCP: connect, scopes, disconnect | Stage 3–4 |
| **Automations** | Scheduled jobs (morning brief, inbox triage), hooks (pre/post tool), approvals to phone | Stage 4 |
| **Privacy and safety** | Bhav panel (view, correct, pause, delete); external-API consent and **cost cap per task**; PII policy; evidence ledger ("what did you send?"); `SessionFlag` history | Stage 2 |
| **Developer** | Context Scope L1 graph scope (off by default), graph freshness, research features | Stage 4 |

**Phase A6:**
- Stage 2: Privacy and Models tabs (0.5 week, inside P3).
- Stage 3: Skills tab with eval runner (1.5 weeks).
- Stage 4: remaining tabs (inside A4, A5, P7b, R1).
- **Gate:** a skill cannot be enabled without passing its own eval set. Imported skills run only with the permissions the user granted.

### 11.4 Media I/O (module A7, implements `SensoryBridge` + a `MediaIo` trait)

| Capability | Pipeline (all local) | Phase | Gate |
|---|---|---|---|
| **PDF → text** | Rust text-layer extraction → if a page has no text, render it → image → text. Long PDFs: Tens EV retrieval picks pages first. | P7a (Stage 3) | Text-layer PDFs: exact text. Scans: character error rate measured. |
| **Image → text** | SenseNova Loop 9B (4-bit, 5.6 GB, loaded on demand while Tier 2 cedes VRAM through the governor) → text or JSON (invoices → JSON) | P7a | Bake-off vs. Gemma 4 12B on Maya's image set |
| **Speech → text** | VAD → whisper.cpp (baseline) or LFM3 audio | P7b | Word error rate ≤ the baseline's; latency ≤ 1 s for a 5 s clip |
| **Text → speech** | Kokoro-82M (baseline) or LFM3 / Bolt E2B | P7b | Time to first audio ≤ 300 ms; user preference A/B |
| **Screen → text** | UIA accessibility tree first (no model); vision fallback | P7b | — |
| **Video → text** | Nemotron 3 Nano Omni | P6 → after 1.0 | — |

**Rules for media:**
- Extracted text goes through **Bhav** (prosody only with opt-in, B5) and **Context Scope**. Only the needed spans go to any model, and raw files never go to an external API unless the user includes them.
- **Media v1** (PDF + image, 1.5 weeks) joins P7a, because Gmail attachments need it for Beta.
- **Media v2** (speech in and out, `SensoryBridge` implementation) is part of P7b.

### 11.5 Problems found and fixed in this update

| Problem | Fix |
|---|---|
| Docs pointed at the stale graph (`906b986`, pre-rename) | The canonical graph is now `graphify-out/graph.json` (1,817 nodes / 3,948 edges / 136 communities, `c5eee30`). MAYA §4.2 and SRI master §1 are updated. |
| The freshness gate trusted `built_at_commit`, but the graph already includes uncommitted files | The gate now compares a source-content hash (MAYA §4.2) |
| The graph shows **import cycles** `model.rs ↔ olmoe.rs` and `convert.rs → model.rs → olmoe.rs → convert.rs` | Already the target of Task 1.3 (P1-B). **Added to P1-D's gate:** GRAPH_REPORT "Import Cycles" must be empty after `graphify update .` |
| `SensoryBridge` exists with no implementation | Scheduled as A7 (P7a / P7b) |
| No user-facing place for skills or settings | A6 Control Center |
| Calendar omitted the §8 additions | Recalculated: Maya 1.0 ≈ week 52–62 |
| **Batch A compile errors (6)** | **Fixed 2026-12-13** after you lifted the no-code rule. Committed since then (HEAD `c410068`). |

### 11.6 Updated phase placement

| Stage | New items |
|---|---|
| Stage 2 | A6 Privacy + Models tabs (inside P3); M0 adds the PII action table (BLOCK / REDACT / HASH / PASS) |
| Stage 3 | **Media v1** (PDF + image) inside P7a, +1.5 weeks; **A6 Skills tab**, +1.5 weeks |
| Stage 4 | **Media v2** (speech, `SensoryBridge`) inside P7b; **R1 ruflo interop**, +1 week; remaining A6 tabs |
| Stage 5 | Video → text with Nemotron Omni (P6) |

### 11.7 More small-batch prompts

8. **Media v1:**
   > "Create `src/media/mod.rs` with a `MediaIo` trait (`pdf_to_text`, `image_to_text`) and a Rust PDF text-layer extractor with tests on 3 sample PDFs. Do not add model inference yet. Feature-gate it behind `media`."
9. **A6 skeleton:**
   > "Add a `skills` store: parse SKILL.md (front-matter + body) into a `Skill` struct with permissions, version and signature fields. Add an eval-runner stub, and unit tests. No UI."
10. **R1:**
    > "Write `docs/ruflo_interop.md` and an integration test showing ruflo's Ollama provider calling Maya's `/api/chat`. Add the MCP handle allowlist to the PermissionGate config. Do not vendor ruflo."

---

## 12. Update 2026-12-15: Graph1 (governed multi-agent task graphs)

Full spec: [GRAPH1_ROADMAP.md](GRAPH1_ROADMAP.md). Graph1 does three things:
- breaks a big request into a **task graph** with exactly one owner per node;
- gives every agent a **role card** (Leader / Follower / Auditor), with a persona from **Shree** vectors;
- makes the daemon enforce resources, rule caps, exactly-once execution and leader failover.

It answers the five failures in Anthropic's *political economy of multi-agent governance* (commons, rule proliferation, coordination, cascades, free riding).

| ID | Stage | Needs | Effort |
|---|---|---|---|
| **G0** harness + control baselines | End of Stage 2 | P3 | 1.5 weeks |
| **G1** core + prompt-only personas + Control Center graph view | Stage 3, after M1 and B4 + B6a | M0, M1, B6a | 3 weeks |
| **G2** Emotional steering: Shree contribution drivers per agent + live read-compare-nudge loop + different-species Auditor | Stage 4 | S3, S5, M2 | 2–2.5 weeks |
| **G3** ruflo followers, Neelvaak scale | Stage 5 | R1, N0 | — |

**Calendar:** Maya 1.0 moves to ≈ weeks 58–68. To keep 52–62, move G2 to Stage 5.

---

## 13. 12-hour sprint: Maya v0.1 demo (2026-12-15)

The full plan is about 60 weeks. The sprint builds a thin, honest, end-to-end slice. The prompts are in [AGENT_PROMPTS.md](AGENT_PROMPTS.md) §8.

| Block | Hours | Builds | Roadmap item it starts |
|---|---|---|---|
| 0 | 0–1 | Commit current throughput work with measured tok/s | P1-D (gate stays open if < 12) |
| 1 | 1–3.5 | `sri serve`: real OpenAI-compatible server on `TefqMoeEngine` | P3 (lite) |
| 2 | 3.5–5 | `src/maya/`: Bhav (lexicon reader), Indra/Varuna runtime profile | B0, B6a (lite) |
| 3 | 5–8 | Graph1 core: DAG, owners, leases, exactly-once, RuleLedger, EvidenceBox, emotional role framing, `sri graph1` | G1 |
| 4 | 8–10 | Governance mini-bench: 2 of the article's tests × 3 conditions | G0 (lite) |
| 5 | 10–11.25 | README "Built vs designed", architecture, demo script | — |
| 6 | 11.25–12 | Gates, graphify, tag `v0.1-demo` | — |

After the sprint, return to Stage 1 order: the P1 12 tok/s gate, then B1, S0.

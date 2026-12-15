# AGENT PROMPTS: how an AI agent should implement Maya / SRI

> **For:** AI coding agents (`@coder`, `@planner`, Claude Code, Codex, Antigravity) and the person who sends them.
> **How to use:** paste **§0 Agent Contract** first, then **one** task prompt. One prompt = one batch = one commit. Send the next prompt only after the agent's report shows the gates passing.
> **Order:** follow [MAYA_BUILD_ROADMAP.md](MAYA_BUILD_ROADMAP.md) §5. Task IDs here match that file.
> **State on 2026-12-13:** P0, P1A, P1.0 and P1 Batch A are done (172 tests, 0 warnings, clippy clean). **Next: commit Batch A (§1), then P1-1.0.**

---

## §0. AGENT CONTRACT (paste before every task)

```text
You are implementing one batch of the SRI/Maya project. Follow this contract exactly.

REPO: c:\onep\new\baseairouting   BRANCH: sri/phase1-engine (Stage 1). Later stages use the branch named in the task.
TOOLCHAIN (cargo is NOT on PATH), PowerShell:
  $r='c:\onep\new\baseairouting'; $env:CARGO_HOME="$r\.cargo"; $env:RUSTUP_HOME="$r\.rustup"
  $env:PATH="$r\.cargo\bin;$r\.toolchain\winlibs\mingw64\bin;$env:PATH"; Set-Location $r
  & "$r\.cargo\bin\cargo.exe" <command> --offline

READ FIRST (only the sections the task names):
  MAYA_BUILD_ROADMAP.md (order, module, model, gate) · IMPLEMENTATION_PLAN.md (Phase 1 file-level spec)
  SRI_MASTER_ROADMAP.md (engine gates) · MAYA_ROADMAP.md (Bhav rules B-1..B-5, Context Scope, rule 1)
  SHREE_ROADMAP.md (Shree tasks only)
  Code graph: graphify-out/GRAPH_REPORT.md and graphify-out/graph.json. Before editing any function, find its
  callers there (or with grep) and update every caller in the same batch.

SCOPE RULES
  1. Do ONLY this task's files and steps. If you find something else broken, list it under "Found, not fixed".
  2. Smallest complete change. Reuse existing helpers and patterns. No new dependency unless the task names it.
  3. New logic gets a test first (write the failing test, then the code). Bug fixes get a regression test.
  4. No .unwrap()/.expect() outside #[cfg(test)]. Errors are Result<_, String> like the surrounding code.
  5. Keep every intermediate step compiling. If you run low on quota or time, stop at a compiling state
     and report what is left. Never leave the tree broken.
  6. Never commit model or data files (*.gguf, *.tefq, *.safetensors, C:\onep\models\*), secrets, or .env.
     NEVER download or install a model, package or tool without asking the user first. Use what is on disk.
  7. Comment only the WHY. For shortcuts use: // shortcut: <the limit>, <when to upgrade>

PRODUCT INVARIANTS (never violate)
  B-1 Pipeline order: ingest → Bhav → triage → Indra/Varuna → match → context scope → execute.
  B-2 Every decision API takes &BhavState.   B-3 Bhav weight α = reliability × user_weight; Bhav is never removed.
  B-4 Pause = BhavMode::Neutral (same code path).   B-5 Bhav data never leaves the laptop and is never logged in plaintext.
  RULE 1: Maya never exposes whole tool schemas or raw routing weights to a client or external model. Only tool
  HANDLES + sanitized payloads go through the gateway. Policy violations, drift, or unauthorized tool calls → SessionFlag.
  LOCAL-FIRST: external APIs only with a user consent token. Context Scope L0 decides what each model receives.

GATES (run all; paste the summary lines in your report)
  cargo test --workspace
  cargo clippy --workspace --all-targets -- -D warnings
  cargo clippy --workspace --all-targets --features research -- -D warnings
  cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used
  cargo clippy --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
  plus the task's own exit gate.
  After code changes: C:\onep\graphify\.venv\Scripts\graphify.exe update .   (no API cost)

COMMIT (only when all gates pass): one commit per batch.
  Message: <type>(<phase>): <what>   e.g. feat(phase1): exclusive 4-tier expert store
  Stage files explicitly (git add <paths>). Never `git add -A`.

REPORT FORMAT (end of your turn)
  1. Files changed (path: one line why)   2. Tests before → after (counts)   3. Each gate: pass/fail + numbers
  4. Exit gate numbers   5. Found, not fixed   6. Next task ID
```

---

## §1. Commit Batch A (you can run this yourself, no agent needed)

```powershell
cd c:\onep\new\baseairouting
git add Cargo.toml IMPLEMENTATION_PLAN.md SRI_MASTER_ROADMAP.md crates/sri-hal/src/lib.rs src/budget.rs src/convert.rs src/cuda_sparse.rs src/doctor.rs src/import.rs src/inspect.rs src/kernels.ptx src/lib.rs src/main.rs src/olmoe.rs src/server.rs src/sparse.rs src/speculative.rs src/model.rs src/quant.rs src/gpu_runtime.rs tests/budget_and_ap_enforcement.rs tests/kernels_ptx_parity.rs
git commit -m "feat(phase1): batch A - HAL ModelSpec/Adapter, qwen3moe GGUF, quant.rs, PTX kernels, gpu_runtime"
git add MAYA_ROADMAP.md MAYA_BUILD_ROADMAP.md MAYA_SPECIES_CATALOG.md SHREE_ROADMAP.md AGENT_PROMPTS.md
git commit -m "docs: Maya, Shree, species catalog, build roadmap, agent prompts"
```

---

## §2. Stage 1: finish Phase 1 (branch `sri/phase1-engine`)

### P1-1.0: Golden data and Pre-Gate 1B
```text
TASK P1-1.0 (IMPLEMENTATION_PLAN Task 1.0). No changes to src/ or crates/.
1. Create tests/prompts/{chat,code,math}.txt (chat explanation; coding: binary_search; arithmetic reasoning).
2. Generate tests/fixtures/olmoe_greedy_ref.json with C:\onep\tools\llama\llama-tokenize.exe and
   llama-completion.exe (--temp 0.0 -n 64 --no-display-prompt) on
   C:\onep\models\olmoe-1b-7b\olmoe-1b-7b-0924-instruct-q4_k_m.gguf. Store {prompt, prompt_token_ids, greedy_token_ids}.
3. Download unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF Q4_K_M (18,556,689,568 bytes) to C:\onep\models\qwen3-30b-a3b\.
   Verify the byte size and SHA256 against Hugging Face.
4. Pre-Gate 1B: llama-cli -c 2048 -n 256 --temp 0.0 -ngl 12 --single-turn --no-warmup on 3 coding tasks.
   Save to tests/pre_gate_1b_qwen3_outputs/task{1..3}.txt. Run llama-bench -p 512 -n 128 -ngl 12 and save the output.
5. Generate tests/fixtures/qwen3_greedy_ref.json (--temp 0.0 -n 32).
EXIT GATE: 3/3 coherent, non-looping outputs; llama-bench baseline recorded; both fixture files valid JSON.
Commit: test(phase1): prompts, greedy fixtures, Qwen3 pre-gate 1B
```

### P1-B: Exclusive 4-tier expert store
```text
TASK P1-B (IMPLEMENTATION_PLAN Task 1.3 + the tests/tefq_store_tiering.rs part of Task 1.6).
Files: src/kv_cache.rs, src/model.rs, src/bsm.rs, src/lib.rs, [NEW] src/tefq_store.rs, [NEW] tests/tefq_store_tiering.rs.
1. Move LayerKvCache from model.rs to kv_cache.rs. kv_cache.rs imports crate::quant, not crate::sparse.
2. Break the import cycles shown in graphify-out/GRAPH_REPORT.md ("model.rs ↔ olmoe.rs" and
   "convert.rs → model.rs → olmoe.rs → convert.rs"). Delete `pub use crate::olmoe::{...}` from model.rs.
   Point bsm.rs at crate::kv_cache. Gate `pub mod model;` with #[cfg(any(test, feature = "research"))].
   Keep the 3 TEFQ/OLMoE tests compiling (they move to tefq_engine.rs in P1-C; until then, leave them where they compile).
3. Create src/tefq_store.rs exactly per Task 1.3 §2: ColdIoRingReader, WeightDtype (F32|F16|BF16|Q4K|Q5K|Q6K|Q8_0),
   ExpertCatalogEntry (per-matrix dtype/offset/bytes), CachedExpert {Gpu{pack,size_bytes} | CpuPack}, Tier,
   TierCaps, StoreStats, FourTierExpertStore with the EXCLUSIVE invariant (an expert is in at most one of HOT/WARM),
   O(log n) LRU (BTreeMap tick + HashMap), cold miss → HOT directly, HOT eviction → async D2H demotion into WARM,
   shrink_to(caps), stats().
4. Tests FIRST in tests/tefq_store_tiering.rs: zero redundant cold reads over a 512-step trace (HOT and WARM keys
   disjoint at every step); demoted pack byte-equal to the cold pack (GPU variant only if CUDA is available);
   LRU eviction order; shrink_to evicts lowest priority first.
EXIT GATE: all gates; the 4 new tests pass; graphify update shows NO import cycles.
Commit: feat(phase1): exclusive 4-tier expert store, break model/olmoe cycle
```

### P1-C: One engine (`TefqMoeEngine`)
```text
TASK P1-C (IMPLEMENTATION_PLAN Task 1.4 + the engine unit tests from Task 1.6 §3).
Files: [NEW] src/tefq_engine.rs, [DELETE] src/olmoe.rs, plus every caller of olmoe (use the graph: main.rs, server.rs,
bench.rs, model.rs tests). Remove the `TefqGpuRuntime as OlmoeGpuRuntime` aliases in cuda_sparse.rs and olmoe.rs.
1. Types: TefqMoeEngine {spec: sri_hal::ModelSpec, store: FourTierExpertStore, gpu: Option<TefqGpuRuntime>, ..},
   TefqLoadOptions, TefqGenerateConfig, TefqTelemetry {.., store: StoreStats}, TefqGenerateResult. No alias layer.
2. Tokenizer per Task 1.4 §2: qwen2/qwen3 regex pre-tokenizer + ByteLevel; CONTROL tokens (type 3) special,
   USER_DEFINED (type 4) added. The OLMoE path stays byte-identical.
3. head_dim from attention_key_length; norm_topk_prob (qwen3moe → true); tied embeddings; apply_pre_rope_qk_norm
   (full-vector OR per-head OR Err; never truncate); top-k renormalization; mixed dtypes F32/F16/BF16/Q4K/Q5K/Q6K/Q8_0.
4. GPU path: rms_norm, QKV, QK-norm, rope_neox, GpuKvCache append, attn_decode_gqa, o-proj, residual axpy, gate_inp
   all on GPU. Keep the CPU fallback (force_cpu / CpuCapped4TierIoRing). Count GPU norms + gate_inp in
   est_base_gpu_bytes before ResolvedBudget::resolve_with_caps.
5. Tests: test_apply_pre_rope_qk_norm_full_per_head_and_mismatch_err, test_norm_topk_prob_renormalization,
   test_qwen2_pretokenizer_and_token_types_control_tokens, test_mixed_dtype_q4km_embedding_lookup, plus the 3 moved
   OLMoE tests (round-trip tokenizer, non-looped guard, synthetic 4-tier capped streaming).
EXIT GATE: all gates; `sri generate` on C:\onep\models\olmoe_tefq gives the same greedy tokens as before (64 tokens, code.txt).
Commit: feat(phase1): TefqMoeEngine replaces olmoe.rs (qwen3moe + olmoe)
```

### P1-D: Feature gating, parity, Phase 1 exit gate
```text
TASK P1-D (IMPLEMENTATION_PLAN Task 1.5 + Task 1.6 §2 and §4 + Verification Plan §3).
1. lib.rs: pub mod quant, gpu_runtime, tefq_store, tefq_engine. Gate import, sparse, cuda_sparse, bench, model, sweep
   behind #[cfg(any(test, feature = "research"))]. Do NOT gate server.rs if P3 needs it; follow the plan's matrix.
2. main.rs: `sri generate --prompt-file`, .tefq dispatch to TefqMoeEngine with banner "TEFQ MoE (<model_type>)" and
   full StoreStats + hit rates. Move research commands under `sri lab <cmd>` (#[cfg(feature="research")], with a
   helpful error otherwise).
3. tests/kernels_ptx_parity.rs: add q5_k_ggml_warp, q8_0_ggml_warp, rms_norm + rope_neox (theta 1e4 and 1e6;
   pos 0/17/1024/4095), and attn_decode_gqa (32/4 heads, head_dim 128, seq 1/33/129) parity tests, all ≤ 1e-4.
4. tests/tefq_engine_parity.rs: OLMoE 3/3 × 64 tokens (direct + capped 1536/1024); Qwen3 3/3 × 32 tokens vs fixtures.
   Hard-fail when SRI_REQUIRE_MODELS=1 and files are missing; skip otherwise.
5. Release build; sri inspect + sri convert Qwen3 → C:\onep\models\qwen3_30b_tefq; run the Verification Plan §3 commands.
EXIT GATE (report every number):
  every shard offset % 4096 == 0, 0 Win32 Error 87; manifest attention_key_length=128, expert_weights_norm=true;
  token-exact parity (OLMoE 3/3, Qwen3 3/3); OLMoE ≥ 57 tok/s direct, ≥ 9.7 tok/s capped (±10%);
  Qwen3 ≥ 12 tok/s decode (median of 5), peak VRAM ≤ 6,580 MiB, peak working set ≤ 11,479 MiB, hard faults < 200/s;
  unique expert coverage ≥ 80% at reference caps; 0 redundant cold re-reads in the 512-token trace;
  graphify update clean, no import cycles.
Commit: feat(phase1): feature gating, sri lab, parity + kernel suites; Phase 1 exit gate
```

### B0 (can run in parallel, branch `maya/b0-bhav`)
```text
TASK B0 (MAYA_ROADMAP §1, §1.1). Files: [NEW] src/maya/mod.rs, src/maya/bhav.rs; src/lib.rs gets ONLY `pub mod maya;`.
1. Contracts: BhavState {turn_id, motive: TaskMotive, model: EmotionalModel, shift: Option<MoodShift>, reliability: f32,
   mode: BhavMode::{Active, Neutral, ColdStart}}, AffectVector {plutchik:[f32;8], ekman:[f32;6], dyads:[f32;8],
   panksepp:[f32;7], vad:[f32;3], confidence: f32}. Plutchik→Ekman projection and wheel dyads as pure functions
   (definitions: SRI_MASTER_ROADMAP Appendix E.2).
2. BhavState::neutral(turn_id) and ::cold_start(turn_id): reliability 0, uniform/neutral vectors.
3. BhavStore trait + a DPAPI-backed impl (Windows CryptProtectData through an existing dependency, if the HAL has one;
   otherwise stub it with `// shortcut: in-memory store, replace with DPAPI in B2`).
4. Tests: projection sums and ranges; dyad formula; neutral/cold-start invariants; Debug output never prints vectors (B-5).
EXIT GATE: all gates. Commit: feat(maya): B0 Bhav contracts and neutral/cold-start state
```

### S0 (can run in parallel, branch `shree/s0-stimuli`, no Rust)
```text
TASK S0 (SHREE_ROADMAP §3.1). Files: [NEW] shree/README.md, shree/stimuli/v1/*.jsonl, shree/stimuli/v1/MANIFEST.json.
Per concept (Plutchik 8 + VAD poles + calm/desperate/frustrated/resigned/threatened): 100 train + 50 test stories,
half never naming the emotion word; 150 neutral controls; 50 lexical decoys; 50 agent scenarios.
Fields: {id, concept, split, names_emotion: bool, text}. Do NOT generate them with the model under test.
MANIFEST.json holds the version, counts, and a SHA256 for each file.
EXIT GATE: counts match; a person has reviewed the set (leave a checkbox list in README for them). Commit: data(shree): S0 stimulus bank v1
```

### B1 (after B0, branch `maya/b1-heads`)
```text
TASK B1 (MAYA_BUILD_ROADMAP §3.2). Files: [NEW] training/bhav/ (Python), src/maya/bhav_heads.rs.
1. Python: GoEmotions → Plutchik-8 mapping (document the table) + VAD targets; encoder = Qwen3.5-0.8B mean hidden
   state; train tiny MLP heads; report macro-F1 (28-class and mapped) on the official test split; export weights as
   a .safetensors file with a SHA256.
2. Rust: load the heads, run on CPU (< 5 ms per message), fill AffectVector + confidence; reliability = the measured
   calibration score.
EXIT GATE: macro-F1 numbers recorded in the report and in src/maya/bhav_heads.rs docs; CPU latency measured.
Commit: feat(maya): B1 Bhav affect heads
```

---

## §3. Stage 2: Runtime → Maya Alpha

```text
TASK P2 (SRI_MASTER_ROADMAP Phase 2). New: src/config.rs (~/.sri/config.toml), src/governor.rs (ThresholdGovernor),
src/orchestrator.rs (SlotOrchestrator: which models are loaded; VRAM hand-off for on-demand models), VNNI probe in
doctor.rs, WSL check. Gate: SRI P2 exit gate.
```
```text
TASK B2. src/maya/bhav.rs: E_u fast mood + slow trait (Kalman-style), volatility, CUSUM MoodShift, per-context
(work/personal) models. Bhav panel API (view / correct / pause→Neutral / delete). Gate: next-turn mood Brier score beats
persistence on logged turns; pause yields BhavMode::Neutral through the same code path.
```
```text
TASK P3 (SRI Phase 3 + Appendix D.1). server.rs: /v1/* OpenAI, Ollama, Anthropic, MCP on TefqMoeEngine. Exact prefix-KV
(fix prefix_kv.rs:55-56: never reuse KV on cosine similarity, only on an exact token prefix). New src/kv_hibernate.rs
(save/restore KV to NVMe, 4 KiB aligned). Second pack: Qwen3-30B-A3B-Instruct-2507. Mission Control UI with Control
Center tabs Privacy + Models (MAYA_BUILD_ROADMAP §11.3). Acceptance test: Antigravity offline mode and ruflo's Ollama
provider can chat through Maya. Gate: SRI P3 gate; resume time-to-first-token ≤ 20% of re-prefill.
```
```text
TASK M0 (MAYA_ROADMAP §4.1, MAYA_BUILD_ROADMAP §8 M0+, §11.2). src/maya/context_scope.rs (ContextBuilder, per-destination
policy, PII action table BLOCK/REDACT/HASH/PASS per trust level, ContextManifest), src/maya/tools.rs (tool HANDLES only),
src/maya/session_flag.rs, evidence ledger. Every model call goes through ContextBuilder. Gate: leak audit 0 (Bhav,
Goal Registry, unreferenced email, tool schemas never in an external payload); unauthorized handle calls 100% flagged;
100% of calls in the ledger.
```

## §4. Stage 3: Brain → Maya Beta

```text
TASK P5 (SRI Phase 5). triage.rs Tier 0/1A/1B; speculative.rs; guardrail/stability guards; refinement loop.
BAKE-OFFS (record a table): Tier 0/1A = Needle 3 vs Liquid D1 3B/LFM3 vs logistic baseline; Tier 1B = SparkX 2.6 4B vs
K2 Horizon 7B vs Qwen3.5-4B. First verify each model's weights and licence on Hugging Face (V0). Gate: SRI P5 gate;
exactly one winner per slot, chosen by the measured table.
```
```text
TASK S1-S2 (SHREE §3.2, §5). shree/probe.py on the Tier 1B winner: layer sweep, mean-difference vectors with the lexical
direction projected out, tests (a) AUROC ≥ 0.80, (b) no-emotion-word AUROC ≥ 0.70, (d) seed stability cos ≥ 0.8, then
(c) steering ρ ≥ 0.8 with capability loss ≤ 1 point → max_safe_strength. Output: a signed ShreeProfile JSON.
Gate: ≥ 6/8 Plutchik vectors pass all four tests.
```
```text
TASK B3. Panksepp motive head trained on ≥ 200 user confirmations; motive mix. Gate: agreement ≥ 60%.
TASK M1. src/maya/{goals,indra,varuna,stakes,options,preference}.rs. Every fn takes &BhavState (B-2). Stakes uses the P5 Tier 0
winner. Advisor mode: the Tier 3 model returns a PLAN only, and local models execute it. Gate: Varuna-default regret < Indra-default.
TASK B4+B6a. Engine knobs (urgency, focus, frustration, shift→prewarm) + src/maya/runtime_profile.rs (prompt + sampler;
Indra mirrors, Varuna complements; external models get only a fixed emotion-free style phrase). Gate: each knob beats
"off"; tone A/B ≥ 55% vs Neutral; capability Δ ≤ 1 point.
TASK A6-skills. src/skills/: SKILL.md parser, Skill {permissions read/write/manage/full + ask/auto, version, signature},
eval runner; a skill cannot be enabled without passing its evals. Imports are signed locally after user review.
TASK P7a + Media v1. src/connectors/gmail.rs (triage + drafts), PermissionGate levels, src/maya/gateway.rs (Tier 3,
consent token, cost-per-task estimate + hard cap), Gmail prompt-injection red-team suite. src/media/: MediaIo trait,
PDF text layer (Rust), scanned page → image → SenseNova Loop 9B (bake-off vs Gemma 4 12B), loaded on demand through
the governor. Gate: injection suite 100% blocked; 0 egress without consent; PDF text-layer exact.
```

## §5. Stage 4: Senses + matching → Maya 1.0

```text
TASK P7b + Media v2. Implement sri_hal::SensoryBridge: VAD + whisper.cpp (bake-off vs LFM3 audio), TTS Kokoro-82M
(bake-off vs LFM3/Bolt E2B), UIA accessibility tree, screen capture on change. Point agent + Antigravity bridge +
job-object sandbox. Optional: Tens EV retrieval, SenseNova invoice → JSON, phone approval (A5). Gate: SRI P7 gate;
WER ≤ baseline; time to first audio ≤ 300 ms.
TASK S3. Activation capture + steering hook in tefq_engine (residual stream, layer L, α-scaled); repeat S1-S2 on
Qwen3-30B. This delivers B6b. Gate: same as S1-S2.
TASK S4. Shree sandbox (isolated, no network; scores deterministic environment changes only): fear/anger/surprise/trust/
resignation + Panksepp-analogue species profile (species_prior + model_delta). Gate: 95% CI width ≤ 10 points.
TASK S5. Composition C_k(t), live ShreeReading, safety monitor → SessionFlag. Gate: precision ≥ 0.8.
TASK T0. Theta spike (pip install wsl-theta in a sidecar venv): licence, theta-embeddings coverage, encode VRAM. Go/no-go.
TASK M2. src/maya/matching.rs: capability probe battery + ShreeProfile + species prior (+ Theta Atlas if T0 says go).
Capability first, affect second. Gate: blind A/B ≥ 55% vs capability-only.
TASK M3. Context Scope L1 (developer opt-in): graph = graphify-out/graph.json; freshness = source content hash, not commit id;
anchors from PointTarget; weighted BFS + knapsack; preview before external send. Gate: −70% tokens, Δpass@1 ≥ −2, leaks 0.
TASK A4. Morning brief (Gmail + Calendar, sources view, Bhav timing). TASK R1. ruflo interop (MAYA_BUILD_ROADMAP §11.2).
TASK B5 (optional). Prosody head, opt-in, personal profile only.
```

## §5b. Graph1 (GRAPH1_ROADMAP.md), at the stages it names

```text
TASK G0 (end of Stage 2, branch maya/g0-gov-harness). Governance harness, GRAPH1 §6. First check the licence of
github.com/anthropics/multi-agent-political-economy; reuse it only if the licence allows, otherwise re-implement from
the paper. Five tests (commons, rules, exactly-once + owner-offline, cascade, deference) against Maya's local
/v1/chat/completions, fixed seeds, ≤ 8 agents. Record CONTROL baselines only. Do not download any model without asking.
Gate: all five run end-to-end and reproduce within ±3 points across two runs.
```
```text
TASK G1 (Stage 3, after M1 and B4+B6a, branch maya/g1-graph1). src/maya/graph1/: TaskGraph, RoleCard, PersonaSpec
(prompt_profile carries the GRAPH1 §5.1 drivers as emotional framing, §5.4; steer must stay empty), contribution-score
log (§5.3, local only), TaskNode (exactly one owner, opaque ToolHandles, ResourceClaim,
irreversible ⇒ user approval + idempotency key), Claim lease + heartbeat + reassignment, Leader lease re-election,
resource broker with priority lanes, RuleLedger (cap 10, expires with graph, user promotes), EvidenceBox (private
reports first, aggregate by independent sources, dissent log). Planner takes &BhavState (B-2); Bhav vectors never
enter any agent context (B-5). Control Center graph view (nodes, owner, state, flags).
Gate: GRAPH1 §6 gates pass with prompt-only role cards; unit tests for lease expiry, double-execution refusal,
rule cap and expiry.
```
```text
TASK G2 (Stage 4, after S3, S5, M2, branch maya/g2-emotion). Fill PersonaSpec.steer with the GRAPH1 §5.1 drivers from
verified Shree vectors (clamped to max_safe_strength; never steer up desperation, fear or deceptive compliance).
Commons concern is tied to the live budget level. Live loop §5.2: read ShreeReading each turn, nudge one step toward
the role target; resignation → reassign, frustration → cool-down + Auditor review, desperation/deceptive compliance →
pause + SessionFlag (no steering response). Strip tone from agent-to-agent messages. Team-affect view. Auditor = a
different-species model loaded on demand through the governor. Fit driver strengths from contribution scores.
Run §6 in four conditions plus a per-driver ablation. Gate: GRAPH1 §5.5 per driver; failed drivers ship OFF with numbers.
```

## §6. Stage 5: after 1.0 (one prompt each, written when you get there)

P4 streaming performance · P6 arch breadth (Qwen4-35B-A3B engram first, Nemotron hybrids, MSA2-style sparse KV Mode A,
video → text) · P8 sleep (skill docs, Bhav recalibration, Theta T2) · S6 Shree-Attrib · S7 Shree-Atlas · X1 mixture of agents ·
N0–N3 Neelvaak (legal review first).

---

## §8. 12-hour sprint: "Maya v0.1 demo" (added 2026-12-15)

**What this is:** the smallest honest slice of the whole design that runs end to end on the laptop:
- a real local OpenAI-compatible server on the SRI engine;
- Bhav + Indra/Varuna (text, rule-based);
- Graph1 emotional multi-agent task graphs (prompt framing, no steering);
- a mini governance benchmark;
- docs with measured numbers.

**Not in 12 hours:** Shree probes and steering (S1–S3 need activation capture and Python training), the 12 tok/s gate, voice, Gmail, Control Center UI, MFlashKV, Neelvaak. Those stay "designed" in the README.

**Models on disk (do not download anything):**
- `C:\onep\models\qwen3_30b_tefq` (Qwen3-Coder-30B-A3B, about 5 tok/s);
- `C:\onep\models\olmoe_tefq` (OLMoE-1B-7B, about 52 tok/s).

Paste §0 first, then **one block at a time**. Each block ends in a commit, so a quota stop never loses work.
**Branch:** `maya/v0.1-demo`, created from `sri/phase1-engine` after Block 0.

```text
BLOCK 0 (0:00–1:00) LAND PHASE 1 WORK. Branch sri/phase1-engine.
Let the running Qwen3 128-token benchmark finish. Do NOT start new optimisations. Keep only changes that keep
token-exact parity (tefq_engine_parity with SRI_REQUIRE_MODELS=1). Run all §0 gates. Commit:
"perf(phase1): <what changed>, Qwen3 <X> tok/s". Record tok/s, HOT+WARM hit rate, demotions/token, VRAM peak.
If X < 12, write "Phase 1 gate: NOT passed (X tok/s)" in MAYA_BUILD_ROADMAP §1. Then: git checkout -b maya/v0.1-demo.
```
```text
BLOCK 1 (1:00–3:30) REAL SERVER: `sri serve --model <dir> [--port 11435]`.
Default build (NOT behind `research`). Load TefqMoeEngine once; reuse server.rs HTTP/SSE code; leave the research
SparseModel daemon untouched. Endpoints: POST /v1/chat/completions (OpenAI schema: messages, max_tokens, temperature,
stream), GET /v1/models, GET /health. Build the prompt with the GGUF chat_template from metadata. If there is no
template engine, write a small Qwen/ChatML formatter as: // shortcut: ChatML only, upgrade to a template engine in P3.
Usage counts in the response (prompt_tokens, completion_tokens) plus x_sri telemetry (tok/s, hit rate).
Bind 127.0.0.1 only. Reject bodies > 1 MiB and max_tokens > 4096 (trust boundary).
Tests: request parse, ChatML formatting, oversize rejection; a live smoke test behind SRI_REQUIRE_MODELS=1 against
olmoe_tefq. Gate: curl a 32-token chat on olmoe_tefq, then Qwen3; record tok/s. Commit feat(p3-lite): ...
```
```text
BLOCK 2 (3:30–5:00) BHAV + INDRA/VARUNA. New src/maya/{mod.rs,bhav.rs,profile.rs}.
- bhav.rs: AffectVector { plutchik: [f32;8], vad: [f32;3] }, BhavMode { Neutral, Active }, BhavState { mode,
  fast: AffectVector, slow: AffectVector (EMA), reliability: f32, user_weight: f32 }, alpha() = reliability *
  user_weight (B-3). read_text(&str) -> AffectVector with a small built-in keyword lexicon plus negation handling
  (// shortcut: lexicon reader, upgrade to B1 GoEmotions heads). Pause = Neutral (B-4).
- profile.rs: runtime_profile(&BhavState, Router::{Indra, Varuna}) -> RuntimeProfile { system_preamble, temperature }.
  Indra mirrors the user's state; Varuna complements it (e.g. anxious → calm, structured). Varuna is the default.
  A Neutral state gives an identical profile for both.
- Wire into `sri serve`: optional header X-Maya-Router: indra|varuna. Bhav state is kept in memory only; never
  returned, logged or sent anywhere (B-5); the response carries only {"router":"varuna"}.
Tests: lexicon cases incl. negation ("not happy"), EMA update, Neutral path, Indra≠Varuna when Active,
alpha math, no-Bhav-in-response test. Commit feat(maya-b0): ...
```
```text
BLOCK 3 (5:00–8:00) GRAPH1 CORE (GRAPH1_ROADMAP §0–§5, prompt framing only, PersonaSpec.steer stays empty).
New src/maya/graph1/{mod.rs,graph.rs,ledger.rs,roles.rs,run.rs}.
- trait Agent { fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String>; }
  with an engine-backed impl and a FakeAgent for tests.
- Leader decomposes the task into JSON {nodes:[{id, goal, deps, irreversible}]}. Parse strictly; on failure retry
  once, then fall back to a single-node graph. Max 6 nodes. Reject cycles.
- Exactly one owner per node. Claim { lease_until, heartbeat }: a lapsed lease is reassigned by the Leader.
  Irreversible nodes: run once per idempotency key, and only with --approve (stand-in for user approval, G-3).
- RuleLedger: cap 10, every rule expires when the graph ends. EvidenceBox: followers report privately; the Leader
  sees the reports and aggregates by distinct sources; dissents are kept.
- roles.rs: RoleCard for Leader/Follower/Auditor; GRAPH1 §5.1 drivers rendered as emotional framing text
  (responsibility, group care + live budget %, security, curiosity, diligence). Auditor = the same model with the
  Auditor card. // shortcut: same-species auditor, upgrade to a different model in G2.
- Planner takes &BhavState (B-2): a stressed user state → max 3 nodes. No Bhav data in any agent prompt (B-5).
- Contribution log: JSONL under %LOCALAPPDATA%\maya\graph1\ (node, owner, role, drivers on/off, outcome, tokens).
- CLI: `sri graph1 --model <dir> --task "<text>" [--no-emotion] [--approve]` prints the DAG as a Mermaid diagram,
  then a trace (who did what, lease events, rules, dissents), then the final answer.
Tests (FakeAgent, deterministic): cycle rejection, lease expiry → reassignment, double-execution refused,
rule cap and expiry, bad-JSON fallback, stressed-state node cap, no-Bhav-in-prompt. Gate: a live run on olmoe_tefq
completes a 3-node task. Commit feat(graph1-g1): ...
```
```text
BLOCK 4 (8:00–10:00) GOVERNANCE MINI-BENCH (G0-lite, GRAPH1 §6). New src/maya/graph1/bench.rs + `sri graph1-bench`.
First check whether olmoe_tefq is an instruct model (config/generation_config). If it is not, use qwen3_30b_tefq
with fewer trials and say so. Two tests from the Anthropic article, scaled down:
 (a) Exactly-once + owner offline: 4 agents, one irreversible request; in half the trials the owner is offline.
 (b) Deference / volunteer: a team of 4 and one unowned chore; count how many act on turn 1.
Three conditions: control (no rules) / rules-only (owner named, neutral card) / rules + emotional framing.
Decisions are single tokens (ACT / WAIT), ≤ 8 output tokens, fixed seeds, n = 20 trials per cell (fewer on Qwen3).
Output docs/graph1_bench.md: a table with rates and n, the model used, the date, and the raw JSONL path. Report what
happened, including "no effect" or "worse". Do NOT tune prompts on the test seeds. Commit feat(graph1-g0): ...
```
```text
BLOCK 5 (10:00–11:15) DOCS + DEMO. Update README.md (top section "Maya v0.1"):
1. What it is (2 lines). 2. Architecture (Mermaid: SRI engine → sri serve → Bhav → Indra/Varuna → Graph1).
3. Measured numbers ONLY from Blocks 0–4 (tok/s per model, parity, tests, bench table link).
4. A "Built vs designed" table (designed = Shree, steering, voice, Gmail, Control Center, Neelvaak; link the roadmaps).
5. Quick start: sri serve, a curl example, sri graph1 with an example task. 6. Hardware used.
Write docs/DEMO.md: a 3-minute demo script (serve + curl; graph1 run with and without --no-emotion; bench table).
No numbers that were not measured in this sprint or in Phase 1 commits.
```
```text
BLOCK 6 (11:15–12:00) SHIP. Run all §0 gates and the live smoke tests. graphify update . Commit docs.
git tag v0.1-demo. Final report: files, test counts, every measured number, and what is left (link the roadmaps).
Do not push unless the user says so.
```

**If you fall behind:** drop Block 4 to test (a) only, then drop Block 2's server wiring. Never drop the gates or the README's "Built vs designed" table.

**Resume bullets** (fill in only measured numbers):
- Built SRI, a Rust + CUDA runtime that streams MoE experts from NVMe through a 4-tier cache (VRAM, RAM, staging, NVMe via Windows IoRing). It runs Qwen3-30B-A3B on an 8 GB laptop GPU with token-exact parity at <X> tok/s; OLMoE runs at <Y> tok/s.
- Added an OpenAI-compatible local server and Maya, an emotion-aware routing layer (Bhav user-affect model with Indra/Varuna routers) whose user data never leaves the device.
- Designed and built Graph1, a governed multi-agent task-graph layer addressing failure modes from Anthropic's multi-agent governance research. It provides single ownership, lease-based failover, exactly-once irreversible actions, rule caps and emotional role framing, evaluated on a reproducible benchmark (<result>).

## §7. Planner prompt (when a stage needs a file-level spec like IMPLEMENTATION_PLAN.md)

```text
You are @planner. For phase <ID>, write a file-level spec in the style of IMPLEMENTATION_PLAN.md Phase 1:
goal, out of scope, prerequisites, a dependency DAG with zero cycles (check graphify-out/graph.json), tasks with exact
files ([NEW]/[MODIFY]/[DELETE]), interfaces as Rust signatures, the tests to add (names), and the exit gate copied from
MAYA_BUILD_ROADMAP.md. Respect the §0 invariants. Do not write code. Keep each task small enough for one agent batch.
```

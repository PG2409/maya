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

## §6. Stage 5: after 1.0 (one prompt each, written when you get there)

P4 streaming performance · P6 arch breadth (Qwen4-35B-A3B engram first, Nemotron hybrids, MSA2-style sparse KV Mode A,
video → text) · P8 sleep (skill docs, Bhav recalibration, Theta T2) · S6 Shree-Attrib · S7 Shree-Atlas · X1 mixture of agents ·
N0–N3 Neelvaak (legal review first).

---

## §7. Planner prompt (when a stage needs a file-level spec like IMPLEMENTATION_PLAN.md)

```text
You are @planner. For phase <ID>, write a file-level spec in the style of IMPLEMENTATION_PLAN.md Phase 1:
goal, out of scope, prerequisites, a dependency DAG with zero cycles (check graphify-out/graph.json), tasks with exact
files ([NEW]/[MODIFY]/[DELETE]), interfaces as Rust signatures, the tests to add (names), and the exit gate copied from
MAYA_BUILD_ROADMAP.md. Respect the §0 invariants. Do not write code. Keep each task small enough for one agent batch.
```

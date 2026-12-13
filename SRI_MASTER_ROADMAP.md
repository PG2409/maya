# SRI Master Roadmap: Reality Audit, Architecture and Phased Execution Plan

> **Project:** SRI (formerly `jev` / `baseairouting`). Repo: `c:\onep\new\baseairouting`
> **Audit date:** 2026-12-10. Audited against the working tree, which has uncommitted changes in more than 20 files relative to HEAD `906b986`.
> **Rule followed:** No source, Cargo, or test file was changed. This document is the only file written.
> **Verified test baseline (run today with the repo-local toolchain, `cargo test --workspace --offline`):**
> **160 passed, 0 failed, 0 ignored.** Breakdown: 124 lib + 5 `budget_and_ap_enforcement` + 2 `direct_io_adversarial` + 6 `kernels_ptx_parity` + 8 `jev-hal` lib + 4 `concurrency_stress` + 9 `ioring_adversarial` + 2 `ptx_parity`. Debug build took 52 s and lib tests took 117 s.

### How agents should read the whole project

- **Whole-project code graph (update 2026-12-13):** the current graph is `graphify-out/graph.json` (1,817 nodes, 3,948 edges, 136 communities, built at `c5eee30`), with `graphify-out/GRAPH_REPORT.md`, `graph.html` and `baseairouting-callflow.html`. The older snapshot below is kept for history. `C:/onep/graphs/baseairouting/graph.json` has 1,688 nodes, 3,763 edges and 92 communities. Its summary is `C:/onep/graphs/baseairouting/GRAPH_REPORT.md`. Load it before refactors to get callers, callees, import cycles and god nodes.
  **Staleness warning:** the graph was built from commit `906b9864`, but the working tree has uncommitted edits. Run `graphify update .` (no API cost) before trusting the edges.
- **Future-context documents (read in this order):**
  1. `IMPLEMENTATION_PLAN.md`: current gate status, the Phase 1B Qwen3 specification, and the failed DeepSeek Pre-Gate record.
  2. `futur.md`: the Budgeted Streaming MoE (BSM) method, the 9-axis lever table, and the rule "a number counts only if a command reproduces it".
  3. `attendence.txt`: concept inventory (Schur compass, EFPE, TEFQ, Lyapunov, W-TinyLFU, Colibrì, OverflowML lessons). `future.txt` is its long-form companion.
- **Ground truth beats docs.** `docs/STATUS.md` and `docs/PARETO.md` overstate maturity; §1.8 lists each correction.

### Corrections to the brief, based on measured physics

| Brief says | Code or measurement says | Roadmap uses |
|---|---|---|
| PCIe ≈ 15.75 GB/s | Measured H2D is **22.88–24.11 GB/s** under concurrent NVMe load (PCIe Gen5 x8, `IMPLEMENTATION_PLAN.md` Gate 0) | The value probed at startup. The planner never assumes a fixed number. |
| DDR5 ≈ 89.6 GB/s | Theoretical peak. A measured AVX2 expert sweep moves 3.40 MiB in 0.080 ms ≈ **44.6 GB/s effective** (16 SMT threads) | The measured `PayloadBenchmark` value |
| CPU rescue returns "4 KB vectors" | Output size is `hidden × 4 B`: **8 KiB** for hidden 2048 in f32, or 4 KiB in f16 | 8 KiB in f32 (f16 return is optional) |
| "48-byte indirect descriptors" | Retired. `IndirectDeviceDescriptor::BYTE_SIZE = 64` (`crates/jev-hal/src/lib.rs:536`) | 64 B, 16-byte aligned |
| "Locked host RAM staging ≈ 9.0 GB" | Page-locking 9 GB on a 16 GB WDDM machine starves the OS and WDDM paging. AP-04 already caps pinned memory at `min(512 MiB, 0.08·free_ram)` | Only the **stage ring is pinned (≤ 512 MiB)**. The 9 GB WARM tier is ordinary committed memory. |
| MLA/DSA "up to 57× KV compression" | Only models *trained* with MLA (DeepSeek family) get this. Qwen3-30B-A3B uses GQA 8:1, which is already 96 KiB per token. MLA cannot be retrofitted without retraining. | MLA/DSA only through the architecture adapter (Phase 6) |
| Qwen3.6-35B-A3B as a near-term target | It is a hybrid **Gated DeltaNet + gated attention** model (40 layers, 256 experts plus 1 shared). It needs new recurrent-state kernels (`IMPLEMENTATION_PLAN.md` §Start Gate). | Phase 6. Phase 1 targets **Qwen3-30B-A3B** (`qwen3moe`). |
| DeepSeek-V4.1-Flash as a benchmark model | The only local artifact (IQ2_XXS, 50% pruned, 182.72 GB) **failed Pre-Gate 1B on 3 of 3 tasks** and is 11.6× host RAM | Stretch goal only, gated by a quality pre-gate (Phase 8) |
| Kompact actors on E-cores | `kompact` is used only by the legacy Ollama router (`src/adaptive.rs:5`) | Plain `std::thread` pinned with `core_affinity`. Drop the dependency. |
| 60 Hz telemetry | VRAM probing spawns `nvidia-smi` per call (`windows_hal.rs:416-450`), which costs tens of ms per spawn | `cuMemGetInfo` on the hot path. NVML is loaded dynamically for temperatures. |
| CPU temperature monitoring | Windows has no reliable user-mode CPU temperature API. WMI thermal zones need admin rights and are often wrong. | A **throttle proxy**: current MHz vs. max MHz from `CallNtPowerInformation(ProcessorInformation)` |

---

## 1. Executive Reality Audit

> **Before anything else:** the core is not in version control. `crates/` (the whole HAL), `src/olmoe.rs` (the only real engine) and three integration-test files are **untracked** in git. Phase 0 starts by committing them.

### 1.1 Ten facts the roadmap is built on

1. **Only one real text-generation engine exists:** `TefqOlmoeEngine` (`src/olmoe.rs`, 1,606 lines). It is reached only through `jev generate` on a `.tefq` pack, and it has **zero unit tests**. Its Phase 1A parity (3/3 greedy matches against `llama-completion.exe`) was checked by hand and is not a regression test.
2. **The daemon serves a demo, not a model.** `jev serve` and `jev mcp` load `SparseModel` (`src/server.rs:178-206`). `/v1/chat/completions` hashes the prompt into a sine vector (`server.rs:334`) and returns the prompt's first 16 whitespace words (`server.rs:378`) with FFN telemetry attached. **It generates no text.** The "OpenAI-compatible" claim is false today.
3. **Eight of the eight audited HAL traits have zero implementations:** `ModelOrchestrator`, `SensoryBridge`, `AgentRuntime`, `SkillSandbox`, `MoEStreamer`, `SpeculativeDrafter`, `HardwareGovernor` and `ModelAdapter`. `ComputeBackend` has none either. `DeterministicPermissionGate` is implemented but has no tests and no callers.
4. **Four engines compete** (`TefqOlmoeEngine`, `CausalMoEModel`, `BsmEngine`, `SparseModel`). Only the first streams real quantized experts from NVMe.
5. **The real engine uses none of the advanced machinery.** `olmoe.rs` imports only `convert`, `cuda_sparse` (GPU runtime), `sparse` (quant references), `model::LayerKvCache` and `doctor`. EDME prefetch, speculative decoding, KIVI, MLA, prefix KV, stability guards, triage and guardrails are not on the generation path.
6. **Tiering in the real engine loses coverage.** When a GPU-resident expert is evicted from HOT, it is **dropped**: only `CpuPack` entries demote to WARM (`olmoe.rs:406-410`). Promotion removes the expert from WARM (`olmoe.rs:453`). Each promotion does three synchronous H2D copies plus a sync (`olmoe.rs:380-394`). Cold reads block the layer, with no lookahead overlap.
7. **Phase 1B (Qwen3) has not started in code.** `head_dim = hidden_size / num_heads` (`olmoe.rs:761`) is wrong for Qwen3, which has head_dim 128 with 32 heads and hidden 2048. Top-k renormalization is missing (`olmoe.rs:1439`). Attention runs as scalar CPU loops (`olmoe.rs:1371-1397`).
8. **Several headline benchmarks are simulations.**
   - `bench-colibri` runs a PRNG (`bench.rs:288`, `XorShift64::new(1337)`), not the Colibrì binary.
   - The `PARETO.md` "NVMe MB/token" figures come from `BsmCacheManager` byte bookkeeping over an in-RAM f32 TinyMoE (`bsm.rs:563-564`).
   - `edme-simulate` uses synthetic 40 MB experts and a fake authoritative router `(l*3) % experts` (`main.rs:636, 675`).
9. **Two correctness hazards are already live in the daemon path:**
   - **Prefix KV is reused on approximate HNSW cosine similarity ≥ 0.85** (`server.rs:358`). KV reuse is only valid on an exact token-prefix match.
   - **`SymbolGuardrail::verify_and_patch`** (`guardrail.rs:149`) silently rewrites identifiers in model output using Levenshtein distance.
10. **Memory envelopes are hardcoded and below spec.** The WDDM reserve is a 768 MiB constant (`doctor.rs:78`), and RAM headroom is 1 GiB in many places in `budget.rs`. The brief requires 1.5 GiB VRAM and 4.5 GiB RAM. The engine's KV reserve is a 64 MiB literal (`olmoe.rs:998`).

### 1.2 Reality inventory: Production-Wired

Definition: on the live CLI or daemon path **and** backed by tests that execute it.

| Module | Key symbols | Evidence | Gaps |
|---|---|---|---|
| `crates/jev-hal/src/windows_hal.rs` | `WindowsIoRingStorage`, `WindowsHardwareProbe`, `query_ioring_capabilities`, `probe_cpu_efficiency_topology` | Cold path in `olmoe.rs:239`, plus `doctor`. 9 `ioring_adversarial` and 4 `concurrency_stress` tests | VRAM read via `nvidia-smi` subprocess. No VNNI, thermal, AC-power or NVMe-throughput probe. |
| `crates/jev-hal/src/lib.rs` (core) | `AlignedPageBuffer`, `PinnedStagingBuffer`, `stage_sub_chunks`, `HardwareProfile`, `StorageBackend`, `HardwareProbe`, `IndirectDeviceDescriptor` (64 B) | `stage_sub_chunks` used in the `olmoe.rs` batch stage. 6 unit tests | `HardwareProfile` lacks throughput and thermal fields |
| `src/convert.rs` + `src/os_prefetch.rs` | `convert_gguf_to_tefq_shards`, `DirectIoReader`, `StreamingManifest` | `jev convert` produced `C:\onep\models\olmoe_tefq`. 3+2+2 tests | No Qwen3 metadata (`attention_key_length`, `expert_weights_norm`, `token_type`). Import cycle `convert → model → olmoe → convert`. |
| `src/inspect.rs` | `GgufInspector`, `ArchitectureRegistry`, `HfRemoteProbe` | `jev inspect`, `/v1/plan`. 3 tests | `head_dim = hidden/32` hardcoded (`inspect.rs:909`) |
| `src/doctor.rs` | `DoctorEngine` | `jev doctor`, `/v1/doctor`. 3 tests | 768 MiB reserve constant. DeepSeek default shard path hardcoded (`doctor.rs:524`). |
| `src/budget.rs` (planner only) | `ConstraintStrategyPlanner`, `PlanResult`, `CanRunResult` | `jev plan` and `can-run`. 7+5 tests | **The engine never consumes its plans.** More than 15 literal reserves (lines 255, 290, 329, 370, 442, 495, 536, 602, 781). |
| `src/cuda_sparse.rs` (`OlmoeGpuRuntime` half) + `src/kernels.ptx` | `matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace` | Used by `olmoe.rs`. 6 `kernels_ptx_parity` and 2 `ptx_parity` tests. All 18 kernel names the code loads exist among the 19 PTX `.entry` points; only `matblock_q4` is never loaded (the futur.md missing-kernel gap is closed). | No Q5_K kernel. No RMSNorm, RoPE or attention kernels. No CUDA Graphs on the live path. |
| ⚠ `src/olmoe.rs` | `TefqOlmoeEngine`, `FourTierExpertStore`, `ColdIoRingReader`, `build_tokenizer_from_gguf_metadata` | Live through `jev generate` (`main.rs:1902+`). **0 tests.** | Wired but untested. All defects from §1.1 items 6 and 7. |
| ⚠ `crates/jev-hal/src/phase0_bench.rs` | `Phase0Calibration`, `PayloadBenchmark::evaluate_multi_miss_layer_latency` | `jev phase0`. **0 tests** of its own. | It is a measurement tool, and its rescue decision formula is never consumed by the engine. |

### 1.3 Reality inventory: Tested-Isolated

Definition: implemented with unit or synthetic tests, but not on the primary inference or serving loop.

| Module | Key symbols | Tests | Why isolated | Decision |
|---|---|---|---|---|
| `src/model.rs` | `CausalMoEModel`, `TransformerBlock::forward_with_loop`, `generate_looped`, `eval_perplexity` | 7 (HF parity on TinyMoE skips if fixtures are absent) | f32 safetensors, TinyMoE only. Used by `generate` (non-tefq), `chat`, `eval-ppl`, `sweep`, `bsm`. | Becomes the **test-only reference oracle** (Phase 1) |
| `src/bsm.rs` | `RunConfig` (9 axes), `BsmCacheManager` (W-TinyLFU, learned pinning), `BsmEngine` | 4 | Simulated tiers over the f32 model | Keep the `RunConfig` enums. Port W-TinyLFU into `tefq_store`. Delete `BsmEngine` (Phase 4). |
| `src/sweep.rs` | `run_sweep`, `compute_pareto_front` | 2 | Runs `CausalMoEModel` + BSM | Retarget to the real engine (Phase 4) |
| `src/sparse.rs` (`SparseModel` half) | `SparseModel::forward_efpe`, mapped Q4/Q8/IQ2 matrices | 17 | EFPE layer demo used only by the daemon | Split: quant references move to `src/quant.rs`; EFPE moves under the `research` feature |
| `src/cuda_sparse.rs` (`CudaSparseExecutor` half) | `forward_hybrid`, `forward_schur_hybrid`, `forward_ncm_level_hybrid` | 1 | Serves `SparseModel` only | Behind the `research` feature |
| `src/import.rs` | Schur/SVD/NCM decomposition, `compute_spectral_importance` | 14 | Research CLI demos | Behind the `research` feature. Schur compass gets **no live role until it beats router lookahead** (Phase 4 kill test). |
| `src/kv_cache.rs` | `MlaAttentionEngine`, `KiviBlock`, `SnapKvFilter`, sink buffer, Pythagorean pooling | 10 | No engine calls them | MLA in Phase 6. KIVI optional and quality-gated. |
| `src/prefix_kv.rs` | `PrefixKvStore` (HNSW), `PagedRadixAttentionTree` | 4 | Store used by the demo daemon. Radix tree is test-only. | Radix becomes the **exact** KV index. HNSW is used for retrieval hints only (Phase 6). |
| `src/speculative.rs` | `SubmodularRouter`, `TierSplitVerifier`, `SpeculativeBreakEvenGovernor`, `EagleMtpDrafter` | 8 | `spec-bench` synthetic. `EagleMtpDrafter` has **pseudo-random weights and no loader** (`speculative.rs:465+`). | Keep the governor and verifier logic. Delete the random drafter (Phase 5). |
| `src/stability.rs` | `KeyframeAnchorPolicy`, `PythagoreanActivationRestorer`, `FullStackAblationEngine` | 4 | Daemon demo plus a synthetic ablation | Keyframe and restorer wired into real decode (Phase 5). Delete the ablation engine. |
| `src/guardrail.rs` | `SymbolGuardrail`, `PdaGrammarMasker`, `EntropyKeyframePolicy` | 3 | Daemon demo and Ollama `hybrid_solve` | PDA masker for tool-call JSON. Guardrail becomes **report-only** (Phase 5). |
| `src/budget.rs` (controllers) | `LyapunovPrecisionController`, `PcieRooflineGovernor`, `ChunkedPrefillScheduler` | in the 7 | Lyapunov used only by the daemon demo | Lyapunov in Phase 5 (approximate modes only). Chunked prefill in Phase 4. |
| `src/edme/*` | `EdmeEngine`, `PrefetchController`, `ActivationTraceCollector`, `SpectralRouter`, `AdaptiveResidencyManager`, `ExecutionGuard`, `TimesFmForecaster` | 11 | `edme-simulate` with synthetic experts and router | Wire `PrefetchController` and `ActivationTraceCollector` in Phase 4. `TimesFmForecaster` is **not** Google's TimesFM; it is a small hand-written attention forecaster. Rename it `TrajectoryForecaster` in P1. It must beat a 1st-order Markov predictor on recorded traces, or it is deleted. Real TimesFM is used at session granularity instead (Appendix C.5). |
| `src/edme/cognitive.rs` + `src/triage.rs` | `ToolBypassRouter`, `CognitiveDirectionEngine`, `LayerSkipController`, `TriageClassifier` | 6+1 | Wired only to `chat` and `bench-triage` on TinyMoE. Appraisal is keyword markers with fixed thresholds (`triage.rs:62`). | Becomes Tier 0/1A, calibrated (Phase 5) |
| `src/ngram_memory.rs` | `NgramMemoryStore` | 3 | **Zero references outside its own file** | Repurpose as a zero-VRAM prompt-lookup drafter in Phase 5, or delete at the end of Phase 5 |
| `src/semantic.rs`, `src/adaptive.rs`, `src/lib.rs` (`cascade`, `hybrid_solve`, `solve`, `App`) | `MemoryIndex`, `KompactRouter`, Ollama HTTP | 2+2+1 | The original Ollama-routing product (`route`, `solve`, `cascade`) | Move to `legacy` behind a feature. Reuse its HTTP helper pattern for the Tier 3 gateway. Drop `kompact`. |
| `crates/jev-hal` `LockFreeTelemetryBus`, `SpinBarrier` | | `concurrency_stress` | Not used by the engine (SpinBarrier is used only by phase0) | SpinBarrier for the CPU rescue pool (Phase 4). Telemetry bus feeds SSE (Phase 3). |

### 1.4 Reality inventory: Trait/Stub Only (`crates/jev-hal/src/lib.rs`)

| Trait / type | Line | Concrete impls | Callers | Gap | Phase that implements it |
|---|---|---|---|---|---|
| `ModelOrchestrator` | 721 | **0** | Only as `&dyn` inside the `AgentRuntime` signature | Stringly-typed `role: &str` and no lease or RAII. Nothing enforces mutually exclusive slots. | P2: `SlotOrchestrator` with a typed `SlotRole` and `SlotLease` |
| `HardwareGovernor` | 333 | **0** | none | `GovernorState` and `MemoryBudgets` are plain data only | P2: `ThresholdGovernor` with hysteresis |
| `ModelAdapter` | 659 | **0** | none | `ModelSpec` lacks `head_dim` and `norm_topk_prob` | P1: `GgufMoeAdapter`. P6: MLA and DeltaNet adapters. |
| `MoEStreamer` | 671 | **0** | none | `forward_batch_union` has no backing engine | P5: implemented by `TefqMoeEngine` |
| `SpeculativeDrafter` | 682 | **0** | none | The only drafter has random weights | P5: `SmallModelDrafter` and `NgramDrafter` |
| `SensoryBridge` | 756 | **0** | none | No audio, UIA or screen capture | P7: `WinSensoryBridge` with a Whisper sidecar and UIA |
| `AgentRuntime` | 747 | **0** | none | No tool loop | P7 |
| `SkillSandbox` | 743 | **0** | none | No isolation primitive | P7: Job Object plus path jail |
| `ComputeBackend` | 622 | **0** | none | Duplicates the concrete `OlmoeGpuRuntime` | **Delete** in P1. One CUDA runtime does not need a trait. Re-add only when a second backend exists. |
| `PermissionGate` / `DeterministicPermissionGate` | 727/764 | 1 | **none** | **No tests.** Not consulted anywhere. | P7: wired into every tool call, plus a test matrix |

### 1.5 Reality inventory: Duplicate/Competing Paths, reconciled

| Path | What it really is | Real weights? | Streams from NVMe? | Generates text? | Verdict |
|---|---|---|---|---|---|
| `src/olmoe.rs` `TefqOlmoeEngine` | GGUF→TEFQ Q4_K/Q6_K engine with 4-tier store and IoRing cold path | ✅ OLMoE-1B-7B | ✅ (synchronous) | ✅ | **The SRI engine.** Rename to `TefqMoeEngine` in `src/tefq_engine.rs`. Store goes to `src/tefq_store.rs`. GPU runtime goes to `src/gpu_runtime.rs`. |
| `src/model.rs` `CausalMoEModel` | f32 safetensors decoder with HF parity on TinyMoE. Also hosts looped and recurrent code. | TinyMoE only | ❌ (in RAM) | ✅ (toy) | **Test oracle only.** Move `LayerKvCache` into `kv_cache.rs` to break the `model ↔ olmoe` cycle. Looping stays lab-only until Phase 6 L1. |
| `src/bsm.rs` `BsmEngine` | `CausalMoEModel` plus a byte-accounting cache simulator | TinyMoE | ❌ (simulated) | ✅ (toy) | **Delete** after porting W-TinyLFU and learned pinning into `tefq_store` (P4). Keep the `RunConfig` enums in `src/run_config.rs`. |
| `src/sparse.rs` `SparseModel` (+ `CudaSparseExecutor`) | Single-FFN-layer EFPE/Schur demo over synthetic manifests | ❌ (demo or imported single layer) | partial (mmap) | ❌ | **Research island.** Remove from the daemon in P3. Keep behind `--features research`. |

Import cycles to break in Phase 1 (from the graph report): `model.rs ↔ olmoe.rs`, and `convert.rs → model.rs → olmoe.rs → convert.rs`.

### 1.6 Hardcoded memory assumptions (each must become config- or probe-derived)

| Location | Literal | Problem | Replace with |
|---|---|---|---|
| `doctor.rs:78` | `WINDOWS_WDDM_RESERVE_BYTES = 768 MiB` | The brief requires ≥ 1.5 GiB | `os_reserve_vram_mb` (§3.6 formula) |
| `budget.rs:255, 602, 781, 838` | `ram_free − 1 GiB` | The brief requires ≥ 4.5 GiB | `os_reserve_ram_mb` |
| `budget.rs:290, 329, 536` | 2 GiB, 1 GiB, 4 GiB host runtime | Guessed constants | Measured process base plus model header |
| `budget.rs:370, 442, 492` | Hot caps 4 GiB and 3 GiB | Arbitrary ceilings | `hot_cap = vram_ceiling − runtime_buffers` |
| `budget.rs:102, 495, 498` | KV 1.5–8 GiB | Not derived from `layers × kv_heads × head_dim × ctx` | `kv_bytes(spec, ctx, dtype)` |
| `olmoe.rs:998` | `kv_reserve = 64 MiB` | Too small for Qwen3 at 4K context (384 MiB) | `kv_bytes(...)` |
| `olmoe.rs:980, 990` | Stage 256 MiB | Fine as AP-04 default, but duplicated | `ResolvedBudget.stage_bytes` |
| `bsm.rs:223` | `free_ram − 2 GiB` | Third different reserve rule | Single `ResolvedBudget` |
| `sweep.json` | `vram 3584 / ram 8192 / stage 640` | 640 MiB stage violates AP-04 (≤ 512) | Removed. The sweep reads the config. |
| `main.rs:585-586` | 10 GiB VRAM / 24 GiB RAM defaults in `edme-simulate` | Larger than the reference machine | The probe |
| `inspect.rs:909` | `head_dim = hidden/32` | Wrong for every non-32-head model | GGUF `{arch}.attention.key_length` |
| `windows_hal.rs:416-450` | `nvidia-smi` subprocess | Too slow for a 60 Hz governor | `cuMemGetInfo` plus NVML (dynamic load) |

### 1.7 Untested integration boundaries (each gets a test in the phase that wires it)

1. `jev generate` → `TefqOlmoeEngine::load` → `FourTierExpertStore` → IoRing: **no test.** (P1: `tests/tefq_engine_parity.rs` and `tests/tefq_store_tiering.rs`)
2. Tokenizer from GGUF metadata → token IDs vs. `llama-tokenize.exe`: **no test.** (P1 fixture)
3. Planner (`budget.rs`) → engine caps: **no connection at all.** (P2)
4. HTTP `/v1/*` → engine: today it reaches a demo. (P3 protocol tests)
5. Permission gate → any action: **never consulted.** (P7)
6. Converter → `> 4 GiB` offsets for an 18.6 GB pack: unverified. (P1 sparse-file test)
7. CPU rescue vs. GPU numerics on the live path: the butterfly parity is tested only on kernels. (P4)

### 1.8 Dead-code and consolidation decisions, plus doc truth fixes

| Action | Target | Phase |
|---|---|---|
| **Delete** | `bench.rs::run_bench_colibri` (simulated); `EagleMtpDrafter` random-init; `FullStackAblationEngine`; `edme-simulate` CLI; `ComputeBackend` trait; `BsmEngine`; the sine-vector `infer` path in `server.rs`; the hardcoded DeepSeek path in `doctor.rs:524` | P1–P5 |
| **Move (no rewrite)** | Quant reference functions from `sparse.rs` to `src/quant.rs`; `LayerKvCache` to `kv_cache.rs`; `RunConfig` enums to `src/run_config.rs`; `OlmoeGpuRuntime` to `src/gpu_runtime.rs` (`TefqGpuRuntime`) | P1 |
| **Feature-gate `research`** | `sparse.rs` EFPE, `CudaSparseExecutor`, `import.rs` Schur/SVD/NCM, `schur-*`, `efpe-*`, `sparse-*`, `build-schur`, `decompose-layer`, `compress-svd`, `import-mixtral`, `audit` CLI commands, reached via `sri lab <cmd>` | P1 |
| **Feature-gate `legacy`** | `lib.rs` Ollama `cascade`, `hybrid_solve`, `solve`, `App`; `adaptive.rs`; `semantic.rs`. **Remove the `kompact` dependency.** | P3 |
| **Make report-only** | `SymbolGuardrail::verify_and_patch`: detect and flag, never rewrite output by default | P5 |
| **Make exact** | Prefix-KV reuse keyed on the exact token-ID radix (`PagedRadixAttentionTree`), never on cosine similarity | P6 |
| **Docs** | Replace `docs/STATUS.md` with §1.2–§1.5. Mark `PARETO.md` "simulated (TinyMoE, byte-accounting)". Remove "94.3% shard skip", "962.1 GFLOPs bypassed", "8.47× vs Colibrì" and "74% System-1 share" unless reproduced by `sri bench` on a real model. | P0 (docs only) |

`docs/STATUS.md` claims that this audit downgrades:

| Claim | Real state |
|---|---|
| "Colibrì head-to-head 8.47× speedup" | PRNG simulation |
| "OpenAI compatible + streaming" | Echoes prompt words |
| "In-engine EAGLE-3/MTP drafter" | Random weights |
| "Frontier MoE support (DeepSeek/GLM), MLA" | Unit-level on the f32 oracle, not on the streaming engine |
| "Looped transformer implemented" | Runs on TinyMoE weights that were never trained for looping. The real engine correctly rejects `--looped`. |
| "Request-level triage 1.34× speedup, 100% accuracy retention" | TinyMoE plus keyword heuristic. Not reproducible as a quality claim. |

---

## 2. Unified SRI System Architecture

```
 ┌──────────────────────────── SENSORY / UI / CLIENTS ─────────────────────────────┐
 │ Push-to-talk hotkey ─► WASAPI audio ─► Whisper sidecar (ASR slot)                │
 │ Pointer + UIA tree + clipboard ─┐   Antigravity bridge (file/sel/diag/term) ─┐   │
 │ Mission Control UI (GET /) ─────┤   Claude Code (/v1/messages)                ├─┐ │
 │ CLI: sri run/serve/mcp/agent ───┤   OpenAI / Ollama clients                  │ │ │
 │ Connectors (Gmail, MCP hub) ────┘   MCP stdio/HTTP (sri_* tools)             ─┘ │ │
 └───────────────────────────────────────────────┬──────────────────────────────┘ │
                                                 ▼                                 │
 ┌──────────── USER CONFIG & PROFILE ENGINE (src/config.rs) ───────────────────────┐ │
 │ ~/.sri/config.toml + preset (auto|max-push|balanced|quiet-thermal|cpu-only|custom)│ │
 │ HardwareProfile (probe + ~/.sri/hw_profile.json) ─► DoctorEngine.validate()      │ │
 │ ─► ConstraintStrategyPlanner ─► ResolvedBudget {vram/ram ceilings, hot/warm/stage,│ │
 │    kv, threads, qd} + Vec<Clamp> (byte-exact reasons) ── hot-reload via PUT       │ │
 └───────────────────────────────────────────────┬───────────────────────────────────┘ │
                                                 ▼                                     │
 ┌──────────── SYSTEM 1 CONTROL PLANE (src/triage.rs → TieredRouter) ──────────────┐   │
 │ Admission: live free VRAM/RAM (cuMemGetInfo, GlobalMemoryStatusEx), governor     │◄──┘
 │ state, model headers. Calibrated Tier-1A classifier (P(simple), P(code), ...)    │
 │ Speak/type-ahead: partial transcript ─► domain pin-set prewarm (Appendix A, I2)  │
 │ Policy: argmin expected Bytes-Per-Useful-Token subject to quality floor          │
 │   Tier0 bypass │ Tier1A classify │ Tier1B writer │ Tier2 big MoE │ Tier3 cloud*  │
 └──────┬──────────────┬───────────────┬──────────────┬──────────────┬──────────────┘
        │              │               │              │              │ *only after Tier2
        ▼              ▼               ▼              ▼              ▼  PermissionGate OK
 ┌──────────── ModelOrchestrator SLOT MANAGER (src/orchestrator.rs) ───────────────┐
 │ Slots: asr │ triage │ writer(=drafter) │ reasoner(MoE) │ embed │ tts            │
 │ Each: {est_vram, est_ram, state: Resident/Hibernated/Unloaded, priority, lease}  │
 │ HardwareGovernor (MaxPushIdle/ForegroundYield/ThermalThrottle/EmergencyShed)     │
 │ → shrink WARM, hibernate asr/writer, cap P-core threads, cap NVMe QD             │
 └──────┬──────────────┬───────────────┬──────────────┬──────────────────────────────┘
        ▼              ▼               ▼              ▼
  Tier 0         Tier 1A          Tier 1B         Tier 2: TefqMoeEngine (src/tefq_engine.rs)
  ToolBypass     logistic/        dense small     ┌───────────────────────────────────────┐
  (math, JSON,   embedding        model (GPU or   │ GPU: base, attn, router, KV, HOT      │
  regex, file    classifier       CPU), also the  │      experts, stream 0 compute        │
  search)        (<1 ms p99)      spec drafter    │ PCIe: stream 1 H2D from pinned stage  │
                                  ──draft k tok──►│ RAM: WARM experts (exclusive tier)    │
                                                  │ P-cores: AVX2 rescue (8 KiB out)      │
                                                  │ E-cores: IoRing submit/complete,      │
                                                  │          predictor, telemetry, HTTP   │
                                                  │ NVMe: experts.tefq (4 KiB aligned)    │
                                                  │ Guards: keyframes, PDA mask,          │
                                                  │         entropy, L2 refine loop       │
                                                  └──────────────────┬────────────────────┘
  Tier 3 gateway (src/gateway.rs): context minimizer → redactor → payload preview →  │
  DeterministicPermissionGate(Tier2MajorSideEffect) → curl.exe HTTPS → egress log    │
                                                                                     ▼
 ┌──────────── AGENT RUNTIME + SANDBOX (P7) ───────────┐   ┌──── WAKE TRACE RING (P8) ────┐
 │ intent+pointer ─► JSON plan (PDA-masked) ─► tools   │   │ routing traces R, misses,    │
 │ every tool ─► PermissionGate ─► Job Object jail     │   │ prefix hits, verified outputs│
 │ Tier1 edits ─► git checkpoint/undo; kill-switch     │   │ ~/.sri/wake (bounded 512 MiB)│
 └─────────────────────────────────────────────────────┘   └──────────────┬───────────────┘
                                                                          ▼
 ┌──────────── SLEEP CONSOLIDATOR: sri sleep (AC + idle + cool) ───────────────────┐
 │ pins/W-TinyLFU priors ─► domain pin sets ─► router-predictor MLP ─► tefq relayout │
 │ [opt-in] LoRA distill writer on verified outputs ─► regression suite ─► commit    │
 │ or atomic rollback ─► flush wake ring. Outputs feed Tier-2 store and Tier-1A/1B.  │
 └───────────────────────────────────────────────────────────────────────────────────┘
```

**Invariants that hold in every phase:**
- **(I-1)** In Mode E the authoritative MoE router decides the experts. Predictors only move bytes.
- **(I-2)** Nothing leaves the machine without a Tier2 gate approval.
- **(I-3)** KV reuse requires an exact token prefix.
- **(I-4)** Every allocation is accounted inside `ResolvedBudget`.
- **(I-5)** A reported number must have a command that reproduces it.

---

## 3. Hardware Memory, Silicon Budget and User Configuration Matrix

### 3.1 Reference machine (measured where possible)

| Resource | Value | Source |
|---|---|---|
| GPU | RTX 5060 Laptop, SM 12.0, WDDM. 7.93 GB total ≈ **8,120 MiB** | `jev doctor` (IMPLEMENTATION_PLAN) |
| GPU kernel | Q4_K gate+up+down: 0.143 ms per layer (OLMoE), 198.5 GB/s effective | Gate 0 |
| PCIe H2D | 22.88–24.11 GB/s chunked under NVMe load | Gate 0 |
| RAM | 15.71 GB ≈ **16,087 MiB** | `jev doctor` |
| CPU | i7-14700HX: 8 P-cores (16 threads) and 12 E-cores. AVX2. VNNI not yet probed. | `probe_cpu_efficiency_topology` |
| DDR5 effective | ≈ 44.6 GB/s per AVX2 expert sweep with 16 SMT threads | phase0 |
| NVMe cold random | 2.59–3.83 GB/s. 55,780 4K IOPS at QD 48 with `FILE_FLAG_NO_BUFFERING` | phase0 |

**Envelope on the reference machine (brief defaults):**

| Envelope | VRAM | RAM |
|---|---|---|
| Physical | 8,120 MiB | 16,087 MiB |
| OS reserve | 1,536 MiB | 4,608 MiB |
| **SRI ceiling** | **6,584 MiB** | **11,479 MiB** |
| Model-weight residency cap (all roles) | **5,632 MiB** | WARM cap **9,216 MiB** (balanced) |
| Runtime buffers (CUDA context, KV, landing, scratch) | ≤ 952 MiB | Rest of ceiling |
| Page-locked memory | Not applicable | Stage ring ≤ 512 MiB (AP-04) |

**Qwen3-30B-A3B geometry (Tier 2 default model):**

| Item | Value |
|---|---|
| Layers × routed experts | 48 × 128 = **6,144 experts**, top-8, no shared experts |
| Expert size | 2.53–2.92 MiB (use **2.7 MiB**) |
| Expert bytes total | ≈ 17.5 GB |
| Base weights (attention, norms, routers, lm_head) | ≈ 880 MiB |
| `token_embd` (kept on host) | 256 MiB |
| KV cache (48 × 4 × 128 × 2 × fp16) | **96 KiB per token**: 384 MiB at 4K, 768 MiB at 8K |
| Bytes touched per token | 384 × 2.7 MiB ≈ **1,037 MiB** |

### 3.2 VRAM allocation per operating mode (MiB, reference machine)

| Component | Voice-Active | Small-Writer | Big-MoE-Streaming | Big-MoE + GPU drafter | Sleep-Consolidation |
|---|---:|---:|---:|---:|---:|
| CUDA context + PTX modules | 320 | 320 | 320 | 320 | 320 |
| Whisper large-v3-turbo q5 weights (GPU placement) | 600 | 0 | 0 | 0 | 0 |
| Whisper compute buffers | 256 | 0 | 0 | 0 | 0 |
| Tier-1B writer weights (Qwen3-1.7B Q4_K_M ≈ 1.1 GB) | 1,100 | 1,100 | 0 (hibernated) | 0 | 1,100 |
| Tier-1B writer KV | 112 (4K) | 224 (8K) | 0 | 0 | 112 |
| Drafter (Qwen3-0.6B Q8_0, same vocab 151,936) | 0 | 0 | 0 | 640 | 0 |
| Tier-2 base weights | 880 | 880 | 880 | 880 | 0 (unloaded) |
| Tier-2 KV (4K, fp16) | 0 (idle) | 0 | 384 | 384 | 0 |
| Expert landing buffer (H2D target) | 0 | 0 | 128 | 128 | 0 |
| Scratch / activations | 64 | 64 | 64 | 64 | 64 |
| **Tier-2 HOT experts** | 3,052 (≈1,130 experts, 18%) | 3,652 (≈1,352, 22%) | **4,752 (≈1,760, 28.6%)** | 4,112 (≈1,523, 24.8%) | 0 |
| LoRA adapters + optimizer state (rank 16) | 0 | 0 | 0 | 0 | 256 |
| LoRA activations (gradient checkpointing) | 0 | 0 | 0 | 0 | 1,536 |
| **Weights subtotal (cap 5,632)** | 5,632 | 5,632 | 5,632 | 5,632 | 1,356 |
| **Total (ceiling 6,584)** | **6,384** | **6,240** | **6,528** | **6,528** | **3,388** |

Rules:
- The **drafter is the same model as the Tier-1B writer when vocabularies match** (Appendix A, I4). Pay for it once.
- In Big-MoE-Streaming the writer is hibernated, meaning weights are dropped from VRAM and stay on NVMe. It reloads in ≈ 0.4 s at 3 GB/s.
- Sleep deliberately uses only half the ceiling, so a user returning to the machine never waits on VRAM.

### 3.3 RAM allocation per mode (MiB, ceiling 11,479, WARM cap 9,216)

| Component | Voice-Active | Small-Writer (GPU) | Small-Writer (CPU) | Big-MoE-Streaming | Sleep |
|---|---:|---:|---:|---:|---:|
| SRI process base (binary, tokenizers, HTTP, UI ≤ 150) | 192 | 192 | 192 | 192 | 192 |
| Audio ring (60 s) + UIA cache | 64 | 0 | 0 | 0 | 0 |
| Tier-2 `token_embd` (host) | 256 | 256 | 256 | 256 | 0 |
| Pinned stage ring (AP-04, the only page-locked block) | 512 | 512 | 512 | 512 | 0 |
| Prefix KV pages and HNSW hints | 256 | 256 | 256 | 256 | 0 |
| KV spill / replay ring | 0 | 0 | 0 | 256 | 0 |
| Tier-1B writer weights + KV (CPU placement) | 0 | 0 | 1,324 | 0 | 0 |
| Wake-trace ring buffer (in memory) | 64 | 64 | 64 | 64 | 512 |
| Sleep working set (SVD, co-activation, trainer) | 0 | 0 | 0 | 0 | 1,024 |
| **WARM experts (exclusive tier)** | 9,216 (3,413) | 9,216 | 8,363 (3,097) | **9,216 (3,413 experts, 55.6%)** | 4,096 |
| Slack (never allocated) | 919 | 983 | 512 | 727 | 5,655 |

**HOT+WARM unique coverage in Big-MoE-Streaming:**

| Tiering | Unique experts covered |
|---|---|
| Exclusive (target) | 1,760 + 3,413 = **5,173 / 6,144 = 84.2%** |
| Inclusive (as proposed in IMPLEMENTATION_PLAN) | 3,413 = **55.6%** |
| Current code (HOT evictions dropped) | Below 55.6% under churn |

This is why Phase 1 implements **exclusive tiering with asynchronous D2H demotion** instead of the inclusive retention proposed in `IMPLEMENTATION_PLAN.md`. Coverage is not hit rate: routing is skewed, so measured hit rate should exceed coverage. Phase 1 measures both.

### 3.4 CPU, E-core and NVMe allocation per mode (i7-14700HX: 8P/16T + 12E)

| Mode | P-cores | E-cores | NVMe |
|---|---|---|---|
| Voice-Active | P0: engine driver. P1–P3: Whisper if placed on CPU (6 threads), otherwise idle. | E0: audio/VAD. E1: UIA/clipboard. E2: IoRing for the prewarm stream. E3: telemetry + HTTP. E4–E11: left to the user. | Prewarm only: QD 8, ≤ 1.0 GB/s |
| Small-Writer | P0: driver. Writer on GPU means P1–P7 are idle. Writer on CPU uses 7 physical P-cores. | E0–E1: HTTP, telemetry. Remaining cores left to the user. | Idle |
| Big-MoE-Streaming | P0 pair: CUDA driver thread. **14 SMT threads on P1–P7: AVX2 rescue pool** (`SpinBarrier`, the 16-SMT measurement). | **E0: IoRing submit. E1: IoRing complete. E2: lookahead predictor. E3: telemetry/HTTP.** E4–E11: OS and user. | QD ≤ 48, up to ~3.2 GB/s cold random |
| Sleep-Consolidation | ≤ 4 P threads, throttle-proxy capped | E0–E7: SVD, co-activation, relayout | Sequential relayout ≤ 1.5 GB/s, at most weekly |

**Thermal and power guard:** the governor samples every 16.7 ms (60 Hz).

| Signal | Threshold | Action |
|---|---|---|
| Throttle proxy | `cur_mhz / max_mhz < 0.85` for 2 s | Halve rescue threads, down to a minimum of 2 |
| GPU temperature (NVML) | ≥ the preset ceiling | Cap token rate |
| Running on battery | n/a | Disable sleep and cap NVMe QD at 16 |

SRI cannot set fan curves or power limits without admin rights. It throttles only its own work.

### 3.5 Big-MoE throughput model (used for planning, then replaced by measurements)

```
t_token ≈ t_attn + Σ_layers max( t_gpu_hot , t_h2d_warm , t_cpu_rescue ) + t_cold_exposed
t_gpu_hot  ≈ 0.11 ms/layer when all 8 experts are hot (Gate-0 scaled 21.6/27 MiB) → ~5.3 ms for 48 layers
t_h2d_warm = n_warm · 2.7 MiB / 23 GB/s ≈ 0.12 ms per warm expert
t_cold     = n_cold · 2.7 MiB / 3.2 GB/s ≈ 0.85 ms per cold expert (exposed unless prefetched one layer ahead)
```

Planning scenario with h/w/c = 0.55/0.35/0.10 per expert-use (384 uses per token):
- Warm traffic: 134 × 2.7 MiB = 362 MiB → 15.7 ms of H2D, partly overlapped.
- Cold traffic: 38 × 2.7 MiB = 104 MiB → 34 ms if fully exposed.
- Result: **≈ 12 tok/s with no overlap, ≈ 18 tok/s with lookahead overlap.**

The Phase 1 and Phase 4 gates match this model (12 and 18 tok/s). If measured cold misses stay above 20% after Phase 4, see kill criterion K-1.

### 3.6 `~/.sri/config.toml` schema

```toml
# ~/.sri/config.toml — every value is validated by DoctorEngine + ConstraintStrategyPlanner.
schema_version = 1
preset = "balanced"          # auto | max-push | balanced | quiet-thermal | cpu-only | custom

[hardware]                   # empty = probe; values here are CAPS, never promises
os_reserve_vram_mb   = "auto"   # auto = clamp(0.19*total_vram, 768, 2048)  → 1536 on ref
os_reserve_ram_mb    = "auto"   # auto = clamp(0.28*total_ram, 2048, 8192)  → 4504≈4608 on ref
vram_ceiling_mb      = "auto"   # auto = total_vram - os_reserve_vram
ram_ceiling_mb       = "auto"   # auto = total_ram  - os_reserve_ram
hot_cap_mb           = "auto"   # auto = vram_ceiling - runtime_buffers(kv, ctx, landing, scratch)
warm_cap_mb          = 9216     # ≤ ram_ceiling - process_base - stage - kv_host - 512 slack
stage_ring_mb        = "auto"   # AP-04: min(512, 0.08*free_ram); ≤256 when free_ram ≤ 6 GiB
pin_policy           = "stage-only"   # stage-only | none   (never pin WARM)

[cpu]
rescue_threads       = "auto"   # P-core SMT threads for AVX2 cold rescue (ref: 14)
io_threads           = 2        # E-core IoRing submit/complete
isolate_io_on_ecores = true
simd                 = "auto"   # auto | avx2 | avx512 | avx-vnni | scalar

[storage]
nvme_streaming       = true
max_queue_depth      = 48
models_dir           = "~/.sri/models"
kv_dir               = "~/.sri/kv"

[thermal]
gpu_temp_ceiling_c   = 87
cpu_throttle_floor   = 0.85     # cur/max MHz ratio that triggers thread halving
on_battery           = "conserve"   # conserve | normal | refuse-tier2

[context]
max_ctx_tokens       = 4096
kv_dtype             = "f16"    # f16 | kivi-q4q2 (quality-gated, Phase 6)

[tiers.t0]
enabled              = true
[tiers.t1a]                     # System-1 triage
model                = "builtin:logreg-v1"
escalate_threshold   = 0.62     # P(needs Tier2) above → escalate
[tiers.t1b]                     # small writer; doubles as drafter if tokenizer hash matches T2
model                = "qwen3-1.7b-q4_k_m"
device               = "auto"   # auto | gpu | cpu | hybrid
entropy_escalate     = 2.5      # nats, mean over first 16 tokens
[tiers.t2]
model                = "qwen3-30b-a3b-q4_k_m"
device               = "hybrid"
precision_mode       = "exact"  # exact (Mode E) | adaptive (Mode A on prose only)
speculative          = "auto"   # off | ngram | drafter | auto (break-even governor)
max_draft_tokens     = 6
prefetch             = "lookahead"   # off | lookahead | lookahead+coactivation
prefetch_min_precision = 0.60
[tiers.t2.refine]               # Mode L2
enabled              = true
max_loops            = 2
entropy_trigger      = 3.0
verifier_trigger     = true     # compile/test failure triggers span re-decode
[tiers.asr]
model                = "whisper-large-v3-turbo-q5_0"
device               = "auto"
idle_unload_secs     = 60
[tiers.t3]                      # external cloud — OFF by default
enabled              = false
require_approval     = "always" # cannot be set lower than "always"
redact               = ["api_keys", "emails", "paths"]
[tiers.t3.providers.anthropic]
model                = "claude-sonnet-5-5"
api_key_env          = "ANTHROPIC_API_KEY"   # keys only via env or DPAPI store, never in this file
task_classes         = ["long-context", "hard-reasoning"]

[sleep]
enabled              = true
window               = "01:00-06:00"
min_idle_minutes     = 20
require_ac           = true
lora                 = false     # opt-in; needs external Python PEFT
max_relayout_per_week = 1

[server]
bind                 = "127.0.0.1"
port                 = 11435     # 11434 left to Ollama if installed
auth_token_file      = "~/.sri/token"   # required for mutating endpoints

[unsafe]
override             = false    # set only via `sri config set --unsafe-override`
```

### 3.7 Presets (values on the reference machine; `auto` computes these from the probe)

| Field | auto | max-push | balanced | quiet-thermal | cpu-only |
|---|---|---|---|---|---|
| OS reserve VRAM / RAM (MiB) | formula (1,536 / 4,608) | 1,024 / 3,072 | 1,536 / 4,608 | 1,536 / 4,608 | n/a / 4,608 |
| Hot cap / WARM cap (MiB) | formula | 6,200 / 11,223 | 5,632 / 9,216 | 5,632 / 9,216 | 0 / 10,199 (no stage ring) |
| Rescue threads | 14 | 15 | 8 | 4 | 16 (all compute) |
| IoRing QD | 48 | 64 | 48 | 16 | 48 |
| Prefetch | lookahead | lookahead+coact | lookahead | off | lookahead (RAM only) |
| Speculative | auto | auto | auto | off | ngram |
| GPU temperature ceiling | 87 °C | 93 °C | 87 °C | 78 °C | n/a |
| Token-rate cap | none | none | none | 8 tok/s | none |
| Whisper device | gpu if it fits | gpu | gpu | cpu | cpu |

`custom` takes any combination of these values. Every field still goes through §3.8.

### 3.8 Safe-bounds validation (`DoctorEngine::validate` → `Vec<Clamp>`)

Each rule either clamps or rejects. Every clamp prints a byte-exact reason.

| # | Rule | On violation |
|---|---|---|
| V1 | `vram_ceiling ≤ free_vram_at_probe − os_reserve_vram` | Clamp |
| V2 | `os_reserve_vram ≥ 768 MiB` and `os_reserve_ram ≥ 2048 MiB` | **Hard floors. These hold even with `--unsafe-override`.** |
| V3 | `hot_weights + runtime_buffers ≤ vram_ceiling`, where `runtime_buffers = ctx 320 + kv_bytes(spec, max_ctx, dtype) + landing 128 + scratch 64` | Clamp `hot_cap` |
| V4 | `warm_cap + process_base + stage + kv_host + 512 ≤ ram_ceiling` | Clamp `warm_cap` |
| V5 | `stage ≤ min(512 MiB, 0.08·free_ram)` (AP-04), and pinned total equals stage only | Clamp |
| V6 | Σ of resident slot estimates ≤ ceilings for every mode the user enabled | Reject the config and list the offending slots |
| V7 | `rescue_threads + io_threads ≤ logical_cores − 2` | Clamp |
| V8 | `max_ctx_tokens` is no larger than the KV that fits in leftover VRAM, or the RAM replay limit | Clamp |
| V9 | `device = gpu` requested but no CUDA device or WDDM probe fails | Fall back to `cpu` and warn |
| V10 | `tiers.t3.require_approval` must equal `"always"` | Reject |

Example clamp message:

```
CLAMP hot_cap_mb: requested 6400, granted 5632
  reason: 6400 + runtime 896 (ctx 320 + kv 384 + landing 128 + scratch 64) = 7296 MiB
          > vram_ceiling 6584 MiB (8120 total − 1536 os_reserve). Exceeds by 712 MiB.
  fix:    lower max_ctx_tokens to 2048 (frees 192), or pass --unsafe-override (floors still apply)
```

`--unsafe-override` skips clamps V1 and V3–V8, but never V2 or V10. It shows a red banner in the UI. On the first CUDA OOM, TDR, or hard-fault storm (> 2,000 page reads/s for 5 s), SRI **reverts automatically** to the last safe config.

### 3.9 Hardware adaptation rules (beyond the reference laptop)

| Machine class | Rule | Expected Tier-2 outcome (Qwen3-30B-A3B Q4_K_M) |
|---|---|---|
| **4 GB GPU** (e.g., RTX 3050 4 GB) | Reserve VRAM ≈ 778 MiB. Hot weights ≈ 3,300 − 896 − 880 ≈ 1.5 GB (≈ 560 experts, 9%). Writer and Whisper go on CPU. `lm_head` moves to CPU if hot space drops below 1 GB. | Cold-dominated. Recommend OLMoE-1B-7B for Tier 2, or a 32 GB RAM upgrade. |
| **16 GB GPU** (4080/4090 laptop) | Reserve 2,048 MiB. Hot ≈ 13 GB (≈ 4,800 experts, 78%). Writer stays resident. Spec drafter on. | Near-direct. Target ≥ 35 tok/s. |
| **24 GB+ GPU** | Whole model fits (18.6 GB). Direct path with CUDA graphs. WARM is unused. | Bound by GPU bandwidth. Compare to llama.cpp `-ngl 99`. |
| **CPU-only** | All experts computed on AVX2/AVX-512 from WARM. `hot_cap = 0`. NVMe streaming into WARM only. Whisper on CPU. | 3–6 tok/s on 16 GB RAM. 8–12 tok/s on 32 GB once fully WARM. |
| **32 GB RAM** | Reserve 8,192. WARM cap ≈ 22 GB ≥ 17.5 GB of experts, so zero cold misses after warm-up. | Exceeds Phase 4 targets. NVMe only at start. |
| **64 GB RAM** | Qwen3.6-35B-A3B and DeepSeek-V2-Lite fit fully in WARM. Frontier models still stream. | Frontier rung becomes practical. |
| **No E-cores** (AMD, older Intel) | I/O threads run at below-normal priority on the last 2 cores | Same logic, smaller isolation benefit |
| **Unified memory** (Apple, AMD APU) | `MemoryTopology::Unified` already exists. No backend in this roadmap: HAL v1 is Windows IoRing + CUDA. | Out of scope. Planner reports "unsupported backend". |
| **Linux** | `StorageBackend` would get an io_uring impl. Out of scope here; CPU-only fallback uses `std::fs` reads. | Out of scope |

---

## 4. Phased Vertical Roadmap (Phase 0 → Phase 8)

Effort assumes **one experienced engineer.** Total ≈ 25–32 weeks, with Phase 8's frontier stretch extra.
Every phase ends with the same three gates:
- `cargo test --workspace` green, with the test count ≥ the previous phase's count.
- `cargo clippy --workspace --all-targets -- -D warnings` clean.
- `docs/STATUS.md` updated with commands and numbers.

### Phase 0: Mechanical Rebrand to SRI (zero behavioral change)

**Objective.** Rename `jev` → `sri` and `jev-hal` → `sri-hal` across packages, binary, types, MCP tools, metrics, log prefixes, storage dirs and docs.

**Out of scope:**
- Any logic or config-format change (TOML arrives in P2).
- On-disk format identifiers. `"jev-q4-moe-v7"`, `"jev-q8-moe-v3"`, `"jev-f32-moe-v2"`, `"jev-svd-moe-v3"`, `"jev-ncm-moe-v3"`, `"jev-schur-moe-v5"` and `"jev-omni-moe-v6"` stay byte-identical, because existing packs in `C:\onep\models` embed them.
- New commands. The `sri config/pull/sleep/agent` commands arrive in later phases.

**Prerequisites:**
1. **Commit the current working tree as the baseline on `main`.** It has 20+ modified files vs. `906b986`. More importantly, these are **untracked and have never been committed**: all of `crates/` (the entire HAL), `src/olmoe.rs` (the only real engine), `tests/budget_and_ap_enforcement.rs`, `tests/direct_io_adversarial.rs`, `tests/kernels_ptx_parity.rs`, `tests/pre_gate_1b_outputs/`, `IMPLEMENTATION_PLAN.md` and `docs/audits/`. One bad checkout loses them. Do this first.
2. Branch `sri/phase0-rebrand`.
3. Record baseline greedy outputs from `jev.exe generate` on 3 prompts with OLMoE.

**Files:**

| Action | File |
|---|---|
| MODIFY | `Cargo.toml`: `name = "sri"`, members `["." , "crates/sri-hal"]`, dependency `sri-hal = { path = "crates/sri-hal" }` |
| MOVE | `git mv crates/jev-hal crates/sri-hal`. MODIFY `crates/sri-hal/Cargo.toml` (`name = "sri-hal"`). |
| MODIFY | All `use jev_hal::` → `sri_hal::` in `src/**/*.rs`, `tests/*.rs`, `crates/sri-hal/tests/*.rs` |
| MODIFY | `src/main.rs`: `jev::` → `sri::`, usage strings, `JEV_CONFIG` → `SRI_CONFIG` (also read `JEV_CONFIG` if the new one is unset), `jev.json` → `sri.json`, `jev-prefix-storage` → `sri-prefix-storage` (lines 1786, 1816) |
| MODIFY | `src/lib.rs`: `JevInput` → `SriInput`, `"jev-telemetry"` → `"sri-telemetry"`, `"jev-ncm-int-{}"` → `"sri-ncm-int-{}"` |
| MODIFY | `src/server.rs`: `JevDaemonState` → `SriDaemonState`, MCP tools `jev_prefix_lookup / jev_efpe_infer / jev_guardrail_audit` → `sri_*`, `serverInfo.name = "sri-mcp-server"`, all Prometheus `jev_*` → `sri_*`, banner, UI title |
| MOVE | `jev.example.json` → `sri.example.json` |
| MODIFY | `README.md`, `docs/*.md`, `IMPLEMENTATION_PLAN.md`, `.coderabbit.yaml`, `rabbite.ps1`: text only |
| REPLACE | `docs/STATUS.md` with §1.2–§1.5 of this document (docs only) |

**Interfaces.** Renames only:

| Old | New |
|---|---|
| `JevInput` | `SriInput` |
| `JevDaemonState` | `SriDaemonState` |
| crate `jev` | crate `sri` |
| crate `jev_hal` | crate `sri_hal` |

**Verification and exit gate:**

```powershell
cargo build --workspace --release
cargo test --workspace                       # must equal baseline: 160 passed, 0 failed, 0 ignored
cargo clippy --workspace --all-targets -- -D warnings
rg -n "jev|Jev|JEV" src crates tests Cargo.toml   # only allowlisted on-disk format IDs and the JEV_CONFIG fallback
# same 3 fixed prompts that produced baseline_{chat,code,math}.txt with jev.exe before the rename
.\target\release\sri.exe generate --model C:\onep\models\olmoe_tefq --prompt "<fixed chat prompt>" --max-tokens 64 --greedy > out_chat.txt
.\target\release\sri.exe generate --model C:\onep\models\olmoe_tefq --prompt "<fixed code prompt>" --max-tokens 64 --greedy > out_code.txt
.\target\release\sri.exe generate --model C:\onep\models\olmoe_tefq --prompt "<fixed math prompt>" --max-tokens 64 --greedy > out_math.txt
fc.exe out_chat.txt baseline_chat.txt        # byte-identical token text; repeat for code and math
.\target\release\sri.exe doctor              # same numbers as jev doctor
```

Pass criteria:
- 160/160 tests pass.
- 3/3 greedy outputs are byte-identical to the baseline.
- No new warnings.
- The grep allowlist is clean.
- `graphify update .` is regenerated.

**Effort:** 1–2 days. **Depends on:** nothing.

### Phase 1.0: Live WDDM-Safe Caps (imro step 1, pulled forward)

**Objective.** Do `imro` execution step 1 first. Replace the hardcoded reserves with probe-derived budgets in the engine that exists today (OLMoE), using header-based KV estimation. The full config and governor work stays in Phase 2.

**Out of scope:** TOML config, presets, governor, orchestrator, Qwen3.

**Files:**

| Action | File | Change |
|---|---|---|
| MODIFY | `src/doctor.rs` | Delete `WINDOWS_WDDM_RESERVE_BYTES` (768 MiB). Add `os_reserve_vram = clamp(0.19·total_vram, 768, 2048) MiB` and `os_reserve_ram = clamp(0.28·total_ram, 2048, 8192) MiB` (gives 1,536 / 4,608 MiB on the reference machine). |
| MODIFY | `src/budget.rs` | Add `ResolvedBudget` and `kv_bytes(layers, kv_heads, head_dim, ctx, dtype)` from GGUF metadata. Remove the `ram_free − 1 GiB` literals. |
| MODIFY | `src/olmoe.rs:960-1000` | When `--vram-cap-mb`/`--ram-cap-mb` are absent, use `ResolvedBudget`. Set `kv_reserve = kv_bytes(..)` instead of 64 MiB. |
| MODIFY | `crates/sri-hal/src/windows_hal.rs` | Read free VRAM with `cuMemGetInfo`. `nvidia-smi` stays, once at startup, for PCIe gen and width only. |
| NEW | `tests/budget_resolve.rs` | Table tests for 4/8/16/24 GB GPU and 16/32/64 GB RAM |

**Exit gate:**
- `sri doctor` reports ceilings of **6,584 / 11,479 MiB** on the reference machine.
- OLMoE greedy output is token-identical to Phase 0, in both direct and capped runs.
- `rg "768 \* 1024 \* 1024|64 \* 1024 \* 1024" src/doctor.rs src/olmoe.rs` returns no hits.
- 160+ tests pass.

**Effort:** 3–4 days. **Depends on:** P0. It takes those days out of Phase 2.

### Phase 1: One Engine (`TefqMoeEngine`) + Qwen3-30B-A3B + Tiering Fixes

**Objective.** Make the only real engine correct, tested and general. This completes `IMPLEMENTATION_PLAN.md` Phase 1B and fixes the tiering losses.

**Out of scope:** prefetch and lookahead, CPU rescue integration, speculative decoding, KIVI, MLA, DeltaNet, daemon endpoints, TOML config.

**Prerequisites:**
- Phase 0 complete.
- Pre-Gate 1B passes: `llama-cli.exe` gives coherent output with no loops on 3/3 tasks with Qwen3-30B-A3B-Instruct Q4_K_M.
- That GGUF (≈ 18.6 GB) is in `C:\onep\models\qwen3-30b-a3b\`.

**Files:**

| Action | File | Change |
|---|---|---|
| MOVE + RENAME | `src/olmoe.rs` → `src/tefq_engine.rs` | `TefqOlmoeEngine` → `TefqMoeEngine`. Callers updated in `main.rs`. No alias layer. |
| NEW | `src/tefq_store.rs` | Extract `ColdIoRingReader`, `ExpertCatalogEntry` (per-matrix `WeightDtype`), `CachedExpert` and `FourTierExpertStore`. **Exclusive tiers with async D2H demotion.** One H2D per expert (the contiguous pack, not three uploads). O(log n) LRU via `BTreeMap<tick, key>` + `HashMap<key, tick>` instead of `VecDeque::position`. |
| MOVE | `OlmoeGpuRuntime` (`cuda_sparse.rs:1315-1567`) → `src/gpu_runtime.rs` as `TefqGpuRuntime` | Pure move |
| MOVE | Quant references from `src/sparse.rs` → `src/quant.rs` | f16, Q4_0/Q4_K/Q6_K/Q8_0/IQ2 dequant and matvec, butterfly. Pure move. Add `dequantize_q5_k_slice` and `matvec_q5_k_cpu`. |
| MODIFY | `src/kernels.ptx`, `src/gpu_runtime.rs` | Add `matvec_q5_k_ggml_warp`, `rms_norm_f32_warp`, `rope_neox_f32`, `attn_decode_gqa_f32` (one warp per head; replaces CPU loops at `olmoe.rs:1371-1397`) |
| MODIFY | `src/model.rs` | Delete the `pub use crate::olmoe::{…}` re-export. Move `LayerKvCache` → `src/kv_cache.rs`. Model becomes `#[cfg(any(test, feature="research"))]`-reachable as the oracle, and `generate` keeps working for TinyMoE. |
| MODIFY | `src/convert.rs` | `GgufKvValue::I32Array`. Arch fields `attention_key_length`, `attention_value_length`, `rope_dimension_count`, `expert_weights_norm`, `tie_word_embeddings`. Tokenizer `token_types`, `chat_template`. All offsets `u64`. Implements `ModelAdapter` (`GgufMoeAdapter`). |
| MODIFY | `src/inspect.rs` | `qwen3moe` classification. head_dim from GGUF (remove `inspect.rs:909`). Vocab from token array. |
| MODIFY | `crates/sri-hal/src/lib.rs` | `ModelSpec { head_dim, norm_topk_prob, .. }`. **Delete `ComputeBackend`.** |
| MODIFY | `src/doctor.rs:524` | Remove the DeepSeek default path. Require `--shard`. |
| MODIFY | `src/main.rs` | `generate`: add `--prompt-file`, print `StoreStats`, banner `TEFQ MoE (<model_type>)` |
| MODIFY | `Cargo.toml` | `[features] research = []`. Gate `import`, the `sparse` EFPE half, `cuda_sparse` executor, `bench` demo paths and `sri lab *` commands. |
| NEW | `tests/tefq_store_tiering.rs` | CPU-only synthetic catalog. Includes the zero-redundant-cold-reads test. |
| NEW | `tests/tefq_engine_parity.rs` | Model-dependent. Hard-fails when `SRI_REQUIRE_MODELS=1` and the model is missing. |
| NEW | `tests/fixtures/{olmoe,qwen3}_greedy_ref.json`, `tests/prompts/{chat,code,math}.txt` | `llama-completion.exe` token IDs |

**Core interfaces:**

```rust
// src/tefq_store.rs
pub struct TierCaps { pub hot_bytes: u64, pub warm_bytes: u64, pub stage_bytes: u64 }
pub struct StoreStats { pub hot_hits: u64, pub warm_hits: u64, pub cold_reads: u64,
                        pub cold_bytes: u64, pub h2d_bytes: u64, pub d2h_demotions: u64 }
impl FourTierExpertStore {
    pub fn ensure_hot(&mut self, l: usize, e: usize, gpu: Option<&TefqGpuRuntime>) -> Result<Tier, String>;
    pub fn shrink_to(&mut self, caps: TierCaps);          // used by P2 governor
    pub fn stats(&self) -> &StoreStats;
}
// src/tefq_engine.rs
pub struct TefqMoeEngine { spec: sri_hal::ModelSpec, store: FourTierExpertStore, gpu: Option<TefqGpuRuntime>, .. }
fn apply_pre_rope_qk_norm(v: &mut [f32], w: &[f32], head_dim: usize, eps: f32) -> Result<(), String>;
// len(w)==len(v) → full-vector (OLMoE); len(w)==head_dim → per-head (Qwen3); else Err (never truncate)
```

**Verification and exit gate:**

```powershell
cargo test --workspace     # ≥ 160 + 14 new tests:
#   qk_norm per-head vs full; norm_topk_prob renorm; Q5_K CPU/PTX parity; attn_decode_gqa PTX vs CPU;
#   rms_norm/rope PTX parity; >4 GiB u64 offset round-trip (sparse file); I32Array token_type parse;
#   qwen2 pre-tokenizer + control tokens vs llama-tokenize fixture; exclusive tiering: 0 redundant cold
#   reads when HOT+WARM ≥ working set; demoted pack byte-equal to cold pack; O(log n) LRU order;
#   shrink_to evicts lowest-priority first; Q4_K_M mixed-dtype embedding lookup; OLMoE regression parity
$env:SRI_REQUIRE_MODELS=1; cargo test --release --test tefq_engine_parity
.\target\release\sri.exe convert --model C:\onep\models\qwen3-30b-a3b\<q4_k_m>.gguf --out C:\onep\models\qwen3_30b_tefq
.\target\release\sri.exe generate --model C:\onep\models\qwen3_30b_tefq --prompt-file tests\prompts\code.txt --max-tokens 128 --greedy --vram-cap-mb 5632 --ram-cap-mb 9216
```

| Gate | Pass criterion |
|---|---|
| Conversion | Every shard has `offset % 4096 == 0`. Zero Win32 error 87. Manifest has `attention_key_length = 128` and `norm_topk_prob = true`. |
| Parity | Qwen3: token-ID exact vs `llama-completion.exe` (same GGUF, greedy) on 3/3 prompts for 32 tokens. OLMoE: still 3/3 for 64 tokens. |
| OLMoE regression | Direct ≥ 57 tok/s. Capped (1536/1024) ≥ 9.7 tok/s (±10%). |
| Qwen3 streaming | ≥ **12 tok/s** decode (median of 5). Peak working set ≤ 11,479 MiB. Peak VRAM ≤ 6,584 MiB. Hard faults < 200/s steady. Stats report HOT/WARM/COLD hit rates. |
| Tiering | Unique coverage ≥ 80% of experts at the reference caps (exclusive). Zero redundant cold re-reads in a 512-token trace replay. |

**Effort:** 3–4 weeks. **Depends on:** P0 and the Qwen3 download.

### Phase 2: Hardware Envelope, User Config, Governor and Orchestrator

**Objective.** Make one `ResolvedBudget` the single source of truth. User config and presets feed it, every override is validated, and concrete `HardwareGovernor` and `ModelOrchestrator` implementations enforce it. The engine consumes it, which removes all literals in §1.6.

**Out of scope:** HTTP config endpoints and UI panel (P3), real Whisper or writer slots (mock slots here; real ones in P5 and P7), sleep.

**Files:**

| Action | File | Change |
|---|---|---|
| NEW | `src/config.rs` | `SriConfig` (serde), preset resolution, `load()` (`~/.sri/config.toml`, falling back to `SRI_CONFIG`), `save_atomic()` (tmp + rename) |
| MODIFY | `Cargo.toml` | Add `toml = "0.8"`. Justified: replaces a >150-line hand TOML parser. This is the only new dependency in P2. |
| MODIFY | `src/doctor.rs` | `DoctorEngine::validate(&SriConfig, &HardwareProfile) -> (ResolvedBudget, Vec<Clamp>)`. Rules V1–V10. Delete `WINDOWS_WDDM_RESERVE_BYTES`. |
| MODIFY | `src/budget.rs` | `ConstraintStrategyPlanner::plan(&ResolvedBudget, &ModelSpec)`. Remove every literal listed in §1.6. `kv_bytes(spec, ctx, dtype)`. |
| MODIFY | `crates/sri-hal/src/windows_hal.rs` | `cuMemGetInfo` for VRAM (smi only once at startup for PCIe gen and width). `is_x86_feature_detected!("avxvnni")`. Throttle proxy via `CallNtPowerInformation` (powrprof.dll, dynamic load like the IoRing pattern). `GetSystemPowerStatus`, `GetLastInputInfo`. Optional NVML (`nvml.dll`) for GPU temperature. NVMe seq/rand microbench, cached in `~/.sri/hw_profile.json`. |
| MODIFY | `crates/sri-hal/src/lib.rs` | Extend `HardwareProfile` (`vnni`, `nvme_seq_gbps`, `nvme_rand_gbps`, `h2d_gbps`, `throttle_ratio`, `gpu_temp_c`, `on_ac`, `idle_secs`). Change `ModelOrchestrator` to typed roles and leases (no impls exist, so no breakage). |
| NEW | `crates/sri-hal/src/governor.rs` | `ThresholdGovernor: HardwareGovernor` with 4 states, hysteresis (enter / exit thresholds and 2 s dwell) and `effective_budgets()` |
| NEW | `src/orchestrator.rs` | `SlotOrchestrator: ModelOrchestrator`. Slot table, admission, eviction order `asr > writer > warm-shrink > hot-shrink`, `SlotLease` (RAII) |
| MODIFY | `src/tefq_engine.rs` | Take `ResolvedBudget` at load. Poll the governor between tokens, then `store.shrink_to()`. |
| MODIFY | `src/main.rs` | `sri config [show\|set k=v\|preset <name>\|validate] [--unsafe-override]`. `sri doctor` prints clamps. `generate` uses the resolved budget when caps are not passed. |
| NEW | `tests/config_validation.rs`, `tests/governor_orchestrator.rs`, `tests/pressure.ps1` | |

**Core interfaces:**

```rust
pub struct ResolvedBudget { pub vram_ceiling: u64, pub ram_ceiling: u64, pub hot_cap: u64, pub warm_cap: u64,
    pub stage: u64, pub kv: u64, pub rescue_threads: usize, pub io_threads: usize, pub qd: u32, pub preset: Preset }
pub struct Clamp { pub field: &'static str, pub requested: u64, pub granted: u64, pub reason: String }
pub enum SlotRole { Asr, Triage, Writer, Reasoner, Embed, Tts }
pub struct SlotLease { role: SlotRole, vram: u64, ram: u64, /* Drop → release */ }
pub trait ModelOrchestrator: Send + Sync {
    fn on_governor_transition(&self, s: GovernorState);
    fn acquire(&self, role: SlotRole, est_ram: u64, est_vram: u64) -> Result<SlotLease, AdmissionError>;
    fn hibernate(&self, role: SlotRole);
}
```

**Verification and exit gate:**

| Area | Check |
|---|---|
| Table tests | Probe × config → expected budget/clamps for: 4 GB/8 GB/16 GB/24 GB GPU; CPU-only; 16/32/64 GB RAM; every preset; `--unsafe-override` respects V2 and V10 |
| Governor | Hysteresis: no state flapping on a synthetic sine load of ±5% around a threshold |
| Orchestrator | Admission rejects oversubscription. Eviction order is honored. A lease drop releases bytes. |
| Live | `sri doctor --json` on the reference machine reports ceilings **6,584 / 11,479 MiB** |
| Pressure | `tests/pressure.ps1` allocates 3 GB in a side process mid-generation. The governor enters `ForegroundYield` within **500 ms**, WARM shrinks, and hard page reads stay < 2,000/s. Generation continues with identical greedy tokens. |
| Regression | Phase 1 throughput within −5% under `balanced` |

**Effort:** 2 weeks. **Depends on:** P1.

### Phase 3: Serving Runtime (real daemon, OpenAI/Ollama/Anthropic/native, MCP, registry, Mission Control)

**Objective.** `sri serve` and `sri mcp` serve the real engine. Model lifecycle commands (`pull`, `list`, `run`) and a hot-reloadable config panel are added.

**Out of scope:** agent tools and permission prompts (P7), speculative (P5), voice (P7), cloud tier (P7).

**Files:**

| Action | File | Change |
|---|---|---|
| SPLIT | `src/server.rs` (2,198 lines) → `src/server/{mod.rs, http.rs, openai.rs, ollama.rs, anthropic.rs, native.rs, mcp.rs, ui.html}` | **Delete** the sine-vector `infer` path and the `SparseModel` state |
| NEW | `src/server/engine_thread.rs` | One engine-owner thread with an `mpsc` request queue. HTTP threads never lock the engine. Tokens stream back over a channel. |
| NEW | `src/registry.rs` | `~/.sri/models/<name>/{manifest.json, base_weights.bin, experts.tefq, sri.model.toml}`, list and tags |
| NEW | `src/pull.rs` | Resumable download by shelling out to the built-in `curl.exe -L -C - -o <tmp>` (no TLS crate). SHA-256 verify. `convert` into a tmp dir, then atomic rename. |
| NEW | `src/chat_template.rs` | Built-in ChatML (Qwen) and OLMoE templates. Unknown Jinja templates fail with a clear error. `// shortcut: built-in templates only, add a Jinja subset when a 3rd family lands` |
| MODIFY | `src/main.rs` | `sri run <model>` (REPL), `sri pull`, `sri list`, `sri ps`, `sri serve [--model]`, `sri mcp` |
| MOVE | `lib.rs` Ollama cascade/`App`, `adaptive.rs`, `semantic.rs` → `src/legacy/` behind `--features legacy`. **Remove `kompact` from `Cargo.toml`.** | |

**Endpoints:**

| Group | Endpoints |
|---|---|
| OpenAI | `POST /v1/chat/completions` (JSON + SSE), `POST /v1/completions`, `GET /v1/models` |
| Ollama | `POST /api/generate`, `POST /api/chat` (NDJSON stream), `GET /api/tags`, `POST /api/pull`, `GET /api/ps` |
| Anthropic | `POST /v1/messages` with SSE events `message_start`, `content_block_start`, `content_block_delta`, `message_delta`, `message_stop`. `tool_use` is translated from Qwen3 `<tool_call>{json}</tool_call>`. JSON validity comes from the P5 grammar mask; until then, malformed calls are returned as text. |
| Native | `POST /v1/sri/infer` (with tier and stats), `GET/PUT /v1/sri/config` (PUT → `DoctorEngine::validate` → hot reload or 422 with clamps), `GET /v1/telemetry/live` (60 Hz SSE from `LockFreeTelemetryBus` fed by the engine), `GET /metrics` (`sri_*`) |
| UI | `GET /`: Mission Control. Pitch-black `#000000` / text `#E6EDF3` / accent `#58A6FF`. Live tier hit bars, bytes/token, governor state, preset switcher, per-tier model pickers, clamp display. |

**Security (never cut):**
- Bind `127.0.0.1` only.
- Reject requests whose `Host` is not loopback (DNS-rebinding defense).
- Mutating endpoints (`PUT /v1/sri/config`, `/api/pull`, MCP tools with side effects) require `Authorization: Bearer <~/.sri/token>`.
- Request body cap of 32 MiB and 30 s header timeout.
- CORS allow-list is empty by default.

**Core interfaces:**

```rust
pub enum EngineRequest { Generate { prompt: Prompt, params: GenParams, tx: Sender<TokenEvent> }, Shrink(TierCaps), Stats(Sender<EngineStats>) }
pub enum TokenEvent { Token { id: u32, text: String, tier: Tier }, Done { stats: EngineStats }, Error(String) }
```

**Verification and exit gate:**

| Check | How | Pass |
|---|---|---|
| Protocol conformance | One raw-TCP test per endpoint (existing pattern): non-streaming body shape, SSE/NDJSON framing, `[DONE]`/`message_stop` terminators | All pass |
| Real clients | `tests/clients/openai_smoke.py` (openai SDK, `base_url=http://127.0.0.1:11435/v1`). `OLLAMA_HOST=127.0.0.1:11435 ollama run qwen3-30b-a3b "hi"`. Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:11435` answers a single prompt. | Each succeeds |
| Equivalence | Daemon greedy output vs. `sri generate` | Token-identical. TTFT overhead ≤ 5 ms. |
| Concurrency | 4 parallel requests | Served FIFO. No deadlock. A cancelled stream frees the engine within 1 token. |
| Security | Wrong Host returns 403. Missing token on PUT returns 401. A 33 MiB body returns 413. | All three |
| Cleanup | `rg "phase.sin\(\)" src/server` | No hits |

**Effort:** 2–3 weeks. **Depends on:** P1, P2.

### Phase 4: Colibrì-Beyond Streaming (bytes per token ↓, latency hidden)

**Objective.** Overlap I/O with compute, predict experts ahead, pin learned hot sets, rescue on CPU, and batch prefill by expert union, all inside `TefqMoeEngine`. Replace simulated benchmarks with real ones.

**Out of scope:**
- Speculative decoding (P5).
- MLA, DSA and KIVI (P6).
- Sleep-learned tables (P8). This phase uses a one-shot profiling run instead.

**Work items:**

1. **Async pipeline.**
   - Stream 0 computes layer l while stream 1 does H2D for layer l+1's predicted experts out of the pinned stage ring.
   - IoRing reads for l+2 are submitted from E0 and reaped on E1.
   - CUDA events replace per-expert `synchronize_transfer()`.
2. **Router lookahead predictor.** Apply router(l+1) to the post-attention hidden state at layer l (Colibrì-style). Optionally union it with the `ActivationTraceCollector` co-activation top-m. Rank with the existing cost-aware `PrefetchController` (`edme/prefetch.rs`): value = P(use)·miss_cost − transfer_cost − eviction_regret.
3. **60% precision gate.**
   - Rolling window of 512 issued prefetches.
   - Precision < 0.60 pauses speculative I/O. The predictor keeps running in **shadow mode**: it predicts but issues no I/O, so precision is still measured.
   - Prefetching resumes at ≥ 0.65.
4. **Learned pinning.** `sri profile --model <m> --prompts data/profile_prompts.jsonl` writes `pins.json` with per-layer frequency. HOT is preloaded at load. Admission uses W-TinyLFU with 1.25× hysteresis, ported from `BsmCacheManager`.
5. **CPU rescue on the live path.**
   - For WARM-miss batches, `PayloadBenchmark::evaluate_multi_miss_layer_latency` chooses between P-core AVX2 Q4_K/Q6_K SwiGLU and H2D+GPU.
   - The rescue pool is a `SpinBarrier` with 14 SMT threads by default.
   - It returns `hidden × f32` (8 KiB) and uses butterfly reduction for parity.
6. **Layer-major prefill with expert union (I5).** For a prompt of n tokens, process each layer for all tokens. Load the union of routed experts once and run a batched `matmat_q4_k_ggml_warp` (new PTX). Prefill then reads each needed expert **at most once per layer**.
7. **CUDA Graphs plus 64 B indirect descriptor table** for the per-layer decode sequence. Requires `matvec_q4_k_indirect`.
   **Kill rule:** keep only if per-token launch overhead drops ≥ 15%.
8. **Hot-first pack relayout option** in `convert --order pins.json`. The 4 KiB per-expert contiguous W1|W3|W2 layout already exists, so verify it, don't rebuild it.
9. **Real benchmarks.**
   - Delete `run_bench_colibri`.
   - `sri bench --suite bench/suites/reference.toml` (§5).
   - `sweep.rs` retargeted to the real engine over the `RunConfig` axes that now exist in the engine.

**Files:**
- MODIFY: `src/tefq_store.rs`, `src/tefq_engine.rs`, `src/gpu_runtime.rs`, `src/kernels.ptx`, `src/bench.rs`, `src/sweep.rs`, `src/convert.rs`.
- MOVE and wire: `src/edme/prefetch.rs`, `src/edme/spectral.rs` (`ActivationTraceCollector`).
- NEW: `src/run_config.rs` (from `bsm.rs`), `src/rescue.rs` (pool), `bench/suites/reference.toml`, `data/profile_prompts.jsonl`.
- DELETE: `src/bsm.rs` `BsmEngine` and cache manager (after porting), the `edme-simulate` command, `EdmeEngine` simulation glue.

**Core interfaces:**

```rust
pub struct PrefetchCandidate { pub layer: u16, pub expert: u16, pub p_use: f32, pub net_value_us: f32 }
pub struct PrecisionGate { window: VecDeque<bool>, pub paused: bool }   // pause <0.60, resume ≥0.65
pub enum ExpertExec { GpuHot, H2dThenGpu, CpuRescue }                  // chosen per layer per miss batch
```

**Verification and exit gate (Qwen3-30B-A3B, reference machine, `balanced`, 4K context, 256 decode tokens, median of 5):**

| Metric | Pass |
|---|---|
| Throughput | ≥ **18 tok/s**, or ≥ 1.5× Phase 1 |
| NVMe bytes/token | ≥ 30% lower than Phase 1 |
| Prefetch | Precision ≥ 0.60 while active. Pauses logged. Recall reported. |
| Exactness | Greedy output token-identical to Phase 1 with prefetch on or off. With CPU rescue on: logits max\|Δ\| ≤ 1e-3 and greedy identical for 128 tokens on 3 prompts. |
| Prefill | Cold-cache TTFT on a 2K-token prompt ≥ 3× better than Phase 1 |
| Real baseline | `sri bench` results CSV committed, including llama.cpp (`-ot exps=CPU` best configuration) on the same GGUF |

**Effort:** 4 weeks. **Depends on:** P1, P2 (P3 for live telemetry).

### Phase 5: System 1 Control Plane, Tiered Router, Speculative Verification and Precision Guards

**Objective.** Make Tiers 0, 1A, 1B and 2 real and calibrated. Make the small model do three jobs: writer, drafter and escalation prefix. Wire exactness-preserving speculative decoding, plus guards and the L2 refinement loop, into real decode.

**Out of scope:** Tier 3 (P7), native MTP (no MTP head in Qwen3-30B-A3B; P6/P8 for DeepSeek), sleep-trained predictors (P8).

**Work items:**

1. **Tier 0.** Extend `ToolBypassRouter`: arithmetic, JSON validation, regex test, unit and base conversion, and **local file search** through a read-only Tier0 tool.
2. **Tier 1A.** Calibrated logistic classifier.
   - Features: existing keyword markers plus a 384-d embedding (mean-pooled Tier-1B hidden state, no new model).
   - Trained offline on `data/triage_labelled.jsonl`, ≥ 500 labels, expanded from `data/triage_prompts.jsonl`.
   - Temperature-scaled. Thresholds come from config. The fixed `triage.rs:62` thresholds are deleted.
3. **Tier 1B dense engine.** `TefqMoeEngine` handles `num_experts = 0`, meaning a dense FFN through the same Q4_K/Q6_K kernels. Model: Qwen3-1.7B or 0.6B GGUF.
4. **Escalation without waste (I4).**
   - Tier 1B starts answering immediately.
   - If the mean entropy over the first 16 tokens exceeds `entropy_escalate`, or a guard trips, the Tier 1B tokens become a **speculative prefix** for Tier 2. Tier 2 verifies them in one batched pass, keeps the accepted ones, and continues.
5. **Speculative verification.**
   - `SmallModelDrafter` is enabled only when the tokenizer SHA-256 of drafter and target match.
   - `NgramDrafter` does prompt lookup and repurposes `ngram_memory.rs`.
   - Verification runs a batched forward over k drafts. Per layer it **loads the union of experts across the k tokens once** (batch-union).
   - Acceptance: exact match for greedy; the standard rejection-sampling rule for temperature > 0 (distribution-preserving).
   - `SpeculativeBreakEvenGovernor` picks k ∈ {0..8} from the measured acceptance rate and the verify/decode cost ratio. It sets k = 0 when expected speedup < 1.05.
   - Honest scope: cache-biased draft routing (ΔS_e, `SubmodularRouter`) only applies when the drafter is itself an MoE. With a dense drafter it is N/A, and only batch-union applies.
6. **Guards on real decode.**
   - `KeyframeAnchorPolicy`: 32-token Mode E.
   - `EntropyKeyframePolicy`.
   - `PdaGrammarMasker`: logit mask for tool-call JSON and `/v1/messages` `tool_use`.
   - `SymbolGuardrail` in **report-only** mode.
   - `LyapunovPrecisionController` only when `precision_mode = adaptive`.
7. **Mode A for GGUF models (honest version).** EFPE progressive shards need TEFQ residual shards, which GGUF packs do not have. Mode A here is **dynamic top-k**: drop routed experts whose gate weight < ε (default 0.02), then apply `PythagoreanActivationRestorer`.
   - Allowed only on prose tokens. Never on code delimiters, numbers, keyframes, or when entropy > 2.5 nats.
   - **Kill:** Δppl > 3%, or top-1 agreement < 95%, or any verifier regression.
8. **Mode L2 selective refinement.**
   - Triggers: an entropy spike over a span, or a verifier failure (compile or test).
   - Truncate the KV to the checkpoint before the span (append-only KV makes this a length reset), then re-decode the span in Mode E.
   - Budget is `max_loops`. Earlier prefix KV is reused, so there is no cold sweep of the prefix.
9. Implement `MoEStreamer` (`forward_batch_union`, `shed_resources`, `warm_prefill`) and `SpeculativeDrafter` from `sri-hal`.

**Files:**
- MODIFY: `src/triage.rs` (→ `TieredRouter`), `src/edme/cognitive.rs`, `src/speculative.rs` (delete `EagleMtpDrafter`, add the drafters), `src/ngram_memory.rs`, `src/guardrail.rs`, `src/stability.rs`, `src/tefq_engine.rs` (`forward_batch`, dense mode, `kv_truncate`), `src/server/*` (tier in responses).
- NEW: `data/triage_labelled.jsonl`, `data/refine_tasks/*` (self-authored Rust/Python tasks with tests), `src/refine.rs`.

**Verification and exit gate:**

| Area | Pass |
|---|---|
| Triage | ≥ 40% of the labelled mixed set handled at Tier 0/1. Quality retention ≥ 98%: deterministic items by verifier; open-ended items by blind pairwise review of 50 samples, recorded in `bench/triage_review.csv`. ECE ≤ 0.05. Router overhead ≤ 1 ms p99 (**measured**, replacing the "<50 µs" claim). |
| Speculative | Coding prompts: ≥ 2.0 accepted tokens per verify step, net tok/s ≥ 1.3× Phase 4, greedy output identical to non-speculative |
| Escalation | Zero discarded tokens. Every accepted Tier-1B token reaches the user once. |
| Refinement | pass@1 on `data/refine_tasks` up ≥ 5 points absolute, with ≤ 1.5× mean tokens |
| Grammar | 100% valid JSON tool calls on 200 tool-call prompts |

**Effort:** 3–4 weeks. **Depends on:** P3, P4.

### Phase 6: Architecture Breadth (MLA/DSA, Gated DeltaNet, Exact Persistent KV, Native L1 Looping)

**Objective.** Plug-and-play support for the frontier MoE families through `ModelAdapter`, plus crash-safe exact KV reuse.

**Out of scope:** DeepSeek-V4.1-Flash full run (P8 stretch), voice, agents.

**Work items:**

1. **Adapter registry** (`src/arch/{mod.rs, olmoe.rs, qwen3moe.rs, qwen35moe.rs, deepseek.rs, recurrent.rs}`). Each implements `ModelAdapter` and declares capabilities in `sri.model.toml` (Appendix B).
2. **MLA + DeepSeek routing.**
   - GPU latent-KV decode with absorbed projections. Port the math from `kv_cache.rs` `MlaAttentionEngine`.
   - Sigmoid routing with `noaux_tc` bias, `routed_scaling_factor`, shared experts, dense early layers.
   - Test rung: **DeepSeek-V2-Lite** (16B, MLA, 64 routed + 2 shared experts, ≈ 10 GB Q4_K_M), which streams on the reference machine.
   - **DSA** is enabled only when the checkpoint ships indexer weights.
3. **Gated DeltaNet** for Qwen3.6-35B-A3B: conv1d plus per-head recurrent state kernels. The state is O(1) in context, which is a KV win for 3 of every 4 layers. Parity vs. llama.cpp on the same GGUF.
4. **Exact persistent KV.**
   - Index is `PagedRadixAttentionTree` keyed on token IDs.
   - Pages are stored at `~/.sri/kv/<model_sha>/<prefix_sha>.kv`, written tmp + rename, with header `{model_sha, dtype, layers, tokens, crc32}`.
   - HNSW (`PrefixKvStore`) is demoted to *retrieval hints* (memory snippets) and **never substitutes KV**.
   - KIVI Q4/Q2 stays optional and quality-gated.
5. **Mode L1 native looping.** Allowed only when `sri.model.toml` has `recurrent_depth = true` for a checkpoint trained that way. ACT halting comes from `forward_with_loop`. The existing rejection on `olmoe` and `qwen3moe` stays.

**Verification and exit gate:**

| Area | Pass |
|---|---|
| Parity | DeepSeek-V2-Lite and Qwen3.6-35B-A3B: greedy token-exact vs. `llama-completion.exe` on 3/3 prompts for 32 tokens |
| Qwen3.6 throughput | ≥ 10 tok/s at `balanced` |
| Warm restart | Same 2K-token system prompt: TTFT ≥ 5× lower, outputs token-identical |
| Corruption | A truncated or bit-flipped `.kv` file is detected and recomputed. Never used. |
| Safety | A test proves near-duplicate prompts (cosine 0.99, different tokens) **do not** reuse KV |

**Effort:** 4–6 weeks (DeltaNet ≈ 2, MLA ≈ 2, KV ≈ 1–2). **Depends on:** P1, P4 (P5 for guards).

### Phase 7: Voice + Point-to-Edit Agent, Permission Gate, Connectors and Tier 3 Gateway

**Objective.** Concrete Windows `SensoryBridge`, `AgentRuntime` and `SkillSandbox`, with the gate on every action. Add the Antigravity bridge, the Gmail connector, the connector SDK, and an opt-in cloud gateway.

**Out of scope:** VLM screen understanding (config opt-in only, later), Linux and macOS, TTS beyond optional Kokoro-82M `speak_async`.

**Work items and files:**

1. **`crates/sri-hal/src/sensory_win.rs` (`WinSensoryBridge`):**
   - Audio via `cpal` (justified: replaces >150 lines of WASAPI COM FFI).
   - Push-to-talk via `RegisterHotKey`.
   - UIA tree, focused element and cursor via the `windows` crate (`Win32_UI_Accessibility`; official COM bindings).
   - Clipboard.
   - Whisper: `whisper-server.exe` (whisper.cpp) sidecar managed by the orchestrator `Asr` slot. Memory is measured from the process working set. GPU or CPU per config.
2. **`src/agent/{runtime.rs, tools.rs, plan.rs}` (`AgentRuntime`):**
   - Input: transcript + pointer context (UIA or Antigravity selection).
   - Output: a JSON plan under a `PdaGrammarMasker` schema.
   - Tools: `read_file`, `search`, `apply_patch` (unified diff), `run_tests`, `lsp_diagnostics` (via bridge), `shell`.
3. **`src/agent/sandbox.rs` (`SkillSandbox`):**
   - Windows Job Object: kill-on-close, memory and CPU caps, no breakaway.
   - Workspace path jail: canonicalize, then reject `..`, symlinks, junctions and `\\?\` escapes.
   - Scrubbed environment.
   - Honest limit: Job Objects do not block network, so any `shell` call is Tier2.
4. **Gate wiring.** Every tool call becomes an `ActionRequest` passed to `DeterministicPermissionGate::authorize`.
   - `Tier1ReversibleLocalEdit`: write an undo patch to `~/.sri/undo/` and take a `git stash create` snapshot.
   - `Tier2MajorSideEffect`: blocking confirmation in Mission Control or an Antigravity notification.
   - **Taint rule:** any action proposed while untrusted connector content (email body, web page, UIA text from other apps) is in context is raised to Tier2.
   - Kill switch: `Ctrl+Alt+Shift+K` via `RegisterHotKey`. It sets the gate flag, is checked before every tool and every token, and terminates the sandbox Job.
5. **Antigravity bridge** (`tools/antigravity-sri/`, a VS Code-API TypeScript extension):
   - Pushes active file, selection, diagnostics and terminal tail to `POST /v1/sri/context` (token auth).
   - Registers `sri mcp` in `C:\onep\.antigravity\mcp_config.json`.
   - Provider config points at `/v1/messages`.
6. **Gmail connector** (`src/connectors/gmail.rs`):
   - OAuth "installed app" loopback flow using the **user's own** Google Cloud client ID.
   - Refresh token stored with DPAPI (`CryptProtectData`).
   - IMAP and SMTP through `curl.exe` (`imaps://`, `smtps://`, `--oauth2-bearer`), with no new TLS dependency.
   - Encrypted local JSONL cache.
   - Flow: Tier 1A classify and sort, Tier 1B draft, then **send = Tier2**.
7. **Connector SDK** (`~/.sri/connectors/<name>/connector.toml`):
   - Fields: `{transport = "mcp-stdio"|"mcp-http", tools = [{name, tier}], data_scopes, egress = ["domain", …]}`.
   - SRI becomes an MCP *client* to Notion, Slack and GitHub servers, reusing the JSON-RPC parsing from `server/mcp.rs`.
8. **Tier 3 gateway** (`src/gateway.rs`):
   - Disabled by default.
   - Steps: context minimizer (selected spans only), redactor (keys, emails, paths per config), **payload preview** shown in the approval dialog, `curl.exe` HTTPS, append-only `~/.sri/egress.log`.
   - Provider choice comes from the config rule table (`task_classes`), with no hidden auto-selection.

**Verification and exit gate:**

| Area | Pass |
|---|---|
| Voice-to-patch | 20 scripted WAV utterances fed into the `SensoryBridge` test entry, Qwen3-30B-A3B warm: **p50 ≤ 4.0 s, p95 ≤ 8.0 s** from hotkey release to patch applied in the editor buffer |
| Gate matrix | Every `ActionTier` × {killed, not killed} × {tainted, clean}: 100% expected decisions. The kill switch stops generation within 1 token and the sandbox within 100 ms. |
| Sandbox | `..`, symlink, junction, UNC, long-path and alternate-data-stream escapes all denied |
| Gmail | Against a local mock IMAP/SMTP (curl to localhost): zero sends without approval. Cache unreadable without DPAPI. |
| Tier 3 | With `enabled=false`, the full suite runs with a guard asserting `curl.exe` is never spawned for non-local hosts, and the egress log stays empty |

**Effort:** 4–5 weeks. **Depends on:** P3, P5 (P2 orchestrator).

### Phase 8: Sleep-Phase Consolidation + Frontier Stretch

**Objective.** Learn from the user's own workload offline and safely, then attempt the frontier rung honestly.

**Out of scope:** online learning during wake, training Tier 2 weights.

**Work items:**

1. **Wake capture** (`src/wake.rs`):
   - Bounded ring files `~/.sri/wake/*.bin` (default 512 MiB).
   - Per token: `(layer, top-k ids, gates as u8)`. Also miss events with penalty µs, prefix-hit events, and verified outputs with verifier evidence (exit code, test names).
2. **`sri sleep [--now|--dry-run]`** (`src/sleep.rs`):
   - Entry conditions: on AC, idle ≥ `min_idle_minutes`, throttle proxy 1.0, GPU < ceiling, inside the time window.
   - Aborts within 2 s on user input.
   - Steps:
     1. Recompute per-layer frequency, co-activation and spectral bases. Write `pins.json` and **domain pin sets** (I3).
     2. Train the **router-predictor MLP** (I9): per layer, hidden (2048) → 128 expert logits, rank 64, plain SGD written in Rust (no new dependency). Deployed only if precision@8 ≥ 0.60 **and** it beats router lookahead on held-out traces.
     3. **Pack relayout** (I10): reorder `experts.tefq` by co-activation family and hot-first, then atomic rename. Runs at most weekly, and only if the replay predicts ≥ 10% fewer cold reads. TBW is logged.
     4. *Opt-in* `sleep.lora = true`: LoRA-distill the Tier-1B writer on verified outputs, plus rehearsal tasks that have deterministic verifiers only (compile, unit test, math check). This runs as an external Python PEFT subprocess under orchestrator VRAM limits, and unverified generations are discarded.
     5. Fixed regression suite: triage set, drafter acceptance rate, refine pass@1, predictor precision. Accept only if no metric drops > 1% absolute. Otherwise do an **atomic rollback** (snapshot directory swap).
     6. Compact or flush the wake ring.
3. **Frontier stretch (DeepSeek-V4.1-Flash or the frontier MoE of the day):**
   - Attempt only with a quantization that passes the Pre-Gate on llama.cpp (3/3 coding tasks, no loops).
   - Weights are many times larger than RAM, so the run is cold-dominated. Expected < 1–2 tok/s on the reference machine. Report it honestly in the §5 matrix.

**Verification and exit gate:**

| Area | Pass |
|---|---|
| Sleep benefit | After 3 sleep cycles on a recorded workload replay: cold bytes/token ≥ 15% lower vs. pre-sleep, with token-identical greedy outputs |
| Rollback | Injecting a degraded predictor triggers an automatic rollback |
| Abort | Synthetic input aborts sleep in ≤ 2 s |
| Power | Sleep never runs on battery (forced-battery test) |
| LoRA | No metric regression accepted. Three consecutive rollbacks disable the LoRA path (kill rule K-9). |

**Effort:** 3–4 weeks, plus the stretch. **Depends on:** P4, P5 (P7 for verified-output capture from agents).

### Phase summary

| Phase | Theme | Weeks | Headline exit number |
|---|---|---|---|
| 0 | Rebrand | 0.3 | 160/160 tests, byte-identical outputs |
| 1.0 | Live WDDM-safe caps (imro step 1) | 0.6 | Ceilings 6,584 / 11,479 MiB, outputs unchanged |
| 1 | One engine + Qwen3 | 3–4 | Token-exact vs. llama.cpp, ≥ 12 tok/s streaming |
| 2 | Envelope, config, governor | 2 | ForegroundYield ≤ 500 ms, ceilings 6,584 / 11,479 MiB |
| 3 | Serving runtime | 2–3 | Real OpenAI/Ollama/Anthropic clients work |
| 4 | Colibrì-beyond streaming | 4 | ≥ 18 tok/s, −30% NVMe bytes/token |
| 5 | System 1 + speculative | 3–4 | ≥ 1.3× via exact speculative, ≥ 40% low-tier share |
| 6 | Architecture breadth | 4–6 | DeepSeek-V2-Lite and Qwen3.6 parity, exact warm KV 5× TTFT |
| 7 | Voice agent + connectors | 4–5 | Voice-to-patch p50 ≤ 4 s, gate matrix 100% |
| 8 | Sleep + frontier | 3–4+ | −15% cold bytes after sleep, safe rollback |

**Update 2026-12-11:**
- **Done:** P0 and P1.0 (commits `cb9139b`, `ebb02c1`, `c5eee30`).
- **Added work:** Appendix D adds ≈ 7–8 weeks across P2–P8 (D.11), which brings the total to ≈ 32–40 weeks.

---

## 5. Mandatory Benchmark and Correctness Matrix

### 5.1 Baselines (no simulations, ever)

| Baseline | Role | How it is run |
|---|---|---|
| **HF Transformers** (bf16) | **Correctness oracle**, not a speed contest on 8 GB | Qwen3-30B (≈ 61 GB bf16) and DeepSeek do not fit locally. Run once per model with `accelerate` disk offload (slow, 3 prompts × 32 tokens), or on rented hardware with only the fixed test prompts leaving the machine. Store logits and greedy IDs in `tests/fixtures/hf_*.json`. |
| **llama.cpp** (same GGUF) | **Token-exact reference and practical speed baseline** | `llama-completion.exe` for greedy IDs. `llama-bench.exe` with the best of `-ngl N` and `-ot "exps=CPU"` (experts in RAM, attention on GPU), which is the strongest low-VRAM MoE configuration. |
| **Colibrì** (JustVugg/colibri) | **Streaming-engine baseline** | The real binary on the same machine. If it does not build natively on Windows, run it under WSL2 on the same hardware and record the WSL2 caveat. A model Colibrì cannot run is recorded as **N/A** and never estimated. |

### 5.2 Protocol (`sri bench --suite bench/suites/reference.toml`)

**Prompts and run shape:**
- Prompts: P-chat, P-code (the 3 Pre-Gate tasks) and P-math, at 512 and 4K context.
- Decode 256 tokens, batch 1, temperature 0.
- 5 repetitions. Report median and p90.

**Cold vs. warm:**
- **Cold:** SRI expert reads already bypass the OS cache (`FILE_FLAG_NO_BUFFERING`). For mmap baselines, purge the standby list with `RAMMap64.exe -Et` (admin) before each cold run. Also restart the process.
- **Warm:** the run after one identical warm-up run.

**Metric definitions:**

| Metric | Definition | Tool |
|---|---|---|
| TTFT | Request accepted → first token emitted | Engine timestamps, plus HTTP client timestamps for daemon runs |
| TPOT / tok/s | Mean inter-token time over tokens 2..N | Engine |
| NVMe bytes per output token | `cold_bytes / generated_tokens` | SRI counter, cross-checked by integrating `typeperf "\PhysicalDisk(_Total)\Disk Read Bytes/sec"`. Baselines use the OS counter only. |
| Prefetch precision / recall | used ∩ prefetched / prefetched; used ∩ prefetched / non-hot used | SRI counters, plus shadow-mode precision while paused |
| Peak VRAM | 100 Hz `cuMemGetInfo` sampling (process-only via NVML where available) | `sri bench` sampler |
| Peak RAM | `PeakWorkingSetSize` (`K32GetProcessMemoryInfo`, already used in HAL) | |
| Page-fault rate | `PageFaultCount` Δ/s, plus hard faults from `\Memory\Page Reads/sec` | typeperf |
| Mode E parity | Greedy token-ID equality vs. llama.cpp (same GGUF), N = 64 (OLMoE) / 32 (others), 3 prompts. Plus top-1 agreement and Δppl vs. the HF bf16 oracle on `tests/wikitext_sample.txt` and a 50 KB slice. | `sri bench --parity` |
| Voice-to-patch | Hotkey release → patch acknowledged by the Antigravity bridge, over 20 scripted WAVs | P7 harness |
| Energy per token (imro §16) | GPU joules per output token: NVML `nvmlDeviceGetTotalEnergyConsumption` Δ / tokens. CPU package power has no user-mode API, so it is reported as wall-time × throttle ratio and labeled an estimate. | `sri bench` sampler |

**Output:** `bench/results/<date>-<git-sha>-<model>.csv`, committed. A docs lint fails CI if a number in `README.md` or `docs/` is missing a CSV row reference.

### 5.3 Pass matrix (reference machine, `balanced` unless stated)

Abbreviations in the table:
- Prefetch P/R: prefetch precision / recall.
- E-parity: Mode E greedy token parity.
- PF: hard page faults per second.

| Model | Phase | Cold TTFT (2K prompt) | Warm TTFT | Warm TPOT / tok/s | NVMe bytes/token | Prefetch P/R | Peak VRAM / RAM | E-parity | Must beat |
|---|---|---|---|---|---|---|---|---|---|
| **OLMoE-1B-7B** Q4_K_M | P1 | report | report | ≥ 57 tok/s (direct) | 0 (direct) | n/a | ≤ 6,584 / ≤ 11,479 MiB, PF < 200 | 3/3 × 64 tok | Phase 1A numbers |
| OLMoE capped (1536/1024) | P4 | report | report | ≥ 19.4 tok/s (2× Phase 1A's 9.71) | ≥ 30% below P1 | ≥ 0.60 / report | Within caps | 3/3 | Colibrì (if it runs OLMoE) |
| OLMoE direct | P4 | report | report | ≥ 0.6× llama.cpp `-ngl 99` (276.8 tok/s measured) | 0 | n/a | | 3/3 | Gap to llama.cpp tracked |
| **Qwen3-30B-A3B** Q4_K_M | P1 | report | report | ≥ 12 tok/s | report | n/a | ≤ 6,584 / ≤ 11,479 MiB | 3/3 × 32 tok | — |
| Qwen3-30B-A3B | P4 | ≥ 3× better than P1 | report | **≥ 18 tok/s** | ≥ 30% below P1 | **≥ 0.60** (auto-pause below) / ≥ 0.5 | Same | 3/3 | **llama.cpp best of `-ngl`/`-ot exps=CPU`**, and Colibrì if supported |
| Qwen3-30B-A3B + speculative | P5 | report | report | ≥ 1.3× P4 | ≤ P4 | Same | Same | 3/3 (exactness preserved) | P4 |
| **Qwen3.6-35B-A3B** Q4_K_M | P6 | report | report | ≥ 10 tok/s | report | ≥ 0.60 | Same | 3/3 × 32 tok | llama.cpp |
| **DeepSeek-V4.1-Flash** (quant passing Pre-Gate) | P8 stretch | report | report | report (expect < 2 tok/s) | report | ≥ 0.60 | Same | 3/3 × 32 tok or **do not report** | Colibrì (its home turf) |
| Voice-to-patch (Qwen3-30B warm) | P7 | — | — | p50 ≤ 4.0 s, p95 ≤ 8.0 s | — | — | Voice-Active mode budget | — | — |

**Lossy-mode quality gate (any non-exact option):** Δppl ≤ +3% and top-1 agreement ≥ 95% vs. Mode E, and zero regression on the code verifier set. Otherwise it cannot become a default.

---

## 6. Top Engineering Risks, Anti-Patterns and Kill Criteria

### 6.1 Risks with kill criteria and fallback paths

| # | Risk / failure mode | Early signal | Kill criterion | Fallback |
|---|---|---|---|---|
| K-1 | Hit rate too low, so decode is NVMe-bound | Cold miss share per expert-use > 20% after P4 pinning and prefetch | Qwen3 < 8 tok/s at 4K after P4 | Ship OLMoE/Qwen3 with a "32 GB RAM recommended" planner message. Enable dual-precision cold shards (I6) in Mode A only. Narrow the default context to 2K. |
| K-2 | Prefetch waste thrashes NVMe and evicts useful experts | Rolling precision < 0.60 | Predictor never sustains ≥ 0.60 on recorded traces | Auto-pause (built in). Demand-only reads. Delete the predictor variant (`TimesFmForecaster` first). |
| K-3 | CPU rescue loses under thermal throttling or in multi-miss batches | `ExpertExec::CpuRescue` win rate < 10% | Never wins in the measured formula over 3 workloads | Remove from the default. Keep it for `cpu-only`. |
| K-4 | WDDM TDR (2 s kernel timeout) from long prefill kernels | Kernel time > 100 ms | Any TDR in the bench suite | Chunked prefill (`ChunkedPrefillScheduler`). Never touch `TdrDelay`. |
| K-5 | Speculative verification needs a larger expert union, costing more bytes than it saves | Acceptance < 1.5 tokens per step | Net speedup < 1.05 on code prompts | Governor sets k = 0. Use the n-gram drafter only. |
| K-6 | Approximate modes corrupt code or math | Verifier failures, Δppl | Δppl > 3%, top-1 < 95%, or any verifier regression | Mode E only. Delete the lossy path from presets. |
| K-7 | Gated DeltaNet or MLA kernels miss parity | Token divergence before 32 tokens | 2 weeks without 3/3 parity | Defer the model family. Keep the adapter behind `--features experimental-arch`. |
| K-8 | Tier 1A misroutes hard prompts to the small model | Quality retention < 98% | ECE > 0.1 after calibration | Default the threshold to always-Tier-2 for code and math intents. Keep Tier 0 only. |
| K-9 | Sleep LoRA degrades System 1 | Regression suite fails | 3 consecutive rollbacks | Disable the LoRA path. Keep non-gradient consolidation. |
| K-10 | Frontier stretch is unusable | Pre-Gate loops | Fails the 3-task Pre-Gate, or < 0.5 tok/s | Do not ship or report numbers. Document it. |
| K-11 | Scope collapse: 9 phases, one engineer | Phase overruns > 50% | P4 exit gate fails twice | Freeze P6–P8 breadth. Spend the time on the engine core. |
| K-12 | Relayout wears the NVMe | TBW log | > 1 full relayout per week requested | Relayout only on predicted gain ≥ 10%, at most weekly |

### 6.2 Anti-patterns (banned; review rejects them)

1. **Simulated numbers presented as results.** Examples in the repo today: `run_bench_colibri` PRNG, BSM byte accounting, `edme-simulate`. Every number needs a `sri bench` CSV row.
2. **Approximate KV reuse.** Never substitute KV on embedding similarity (`server.rs:358` today). Exact token-prefix radix only.
3. **Silent output rewriting** (`verify_and_patch` auto-patch). Detect and flag only.
4. **Pinning large host memory.** Only the stage ring is page-locked (≤ 512 MiB).
5. **Looping non-recurrent weights.** Allowed only with a manifest `recurrent_depth = true` flag.
6. **Predictors that change routing in Mode E.** Predictors move bytes. The router decides experts.
7. **Hardcoded capacities.** Every byte figure comes from `ResolvedBudget`, and doctor tests enforce that with fixtures.
8. **Traits without a second implementation** (`ComputeBackend`). Add a trait only when a second backend exists.
9. **Shelling out on hot paths** (`nvidia-smi` at 60 Hz).
10. **Untrusted connector text driving actions without Tier2** (prompt injection via email, web or UIA). The taint rule raises them to Tier2.
11. **Dependency creep.** The roadmap adds exactly `toml`, `cpal` and `windows`. Each one replaces >150 lines of FFI or parsing. TLS goes through `curl.exe`. `kompact` is removed.

### 6.3 User-misconfiguration guardrails

| Mistake | Guardrail |
|---|---|
| VRAM cap above physical free − reserve | V1/V3 clamp with byte-exact message. Hard floor V2 holds even with `--unsafe-override`. |
| WARM cap that would swap the OS | V4 clamp. The governor shrinks WARM live under pressure. Hard-fault storm triggers auto-revert. |
| Writer + Whisper + big MoE all set to `gpu` on 8 GB | V6 rejects and lists the slots, then proposes the Voice-Active or Big-MoE layout from §3.2 |
| Tier 3 auto-approve | V10 rejects. `require_approval` is always `"always"`. |
| Drafter tokenizer mismatch | Tokenizer SHA-256 check disables token-level speculative decoding and falls back to text-level cascade |
| Hot-reloaded config mid-generation | Applied between tokens. Shrink only, never grow, until the request ends. |
| Running `max-push` on battery | `thermal.on_battery = conserve` overrides it and shows a UI notice |

---

## Appendix A: Innovation Register (new ideas, each testable and owned by a phase)

| ID | Idea | Mechanism | Lever | Test / kill | Phase |
|---|---|---|---|---|---|
| **I1** | **Exclusive tiering with async D2H demotion** | A HOT eviction demotes the pack to WARM on the copy stream (~0.11 ms per 2.7 MiB, off the critical path) instead of dropping it, and promotion does not keep a duplicate | Unique coverage **55.6% → 84.2%** on the reference machine (§3.3) | Trace replay: cold reads ↓ vs. inclusive. Kill if D2H stalls compute. | P1 |
| **I2** | **Speak-ahead / type-ahead expert pre-warming** | While the user is still talking or typing, Tier 1A classifies the *partial* transcript or text and streams that domain's pin set from NVMe into WARM. 2 s of speech × 3 GB/s ≈ 6 GB ≈ 2,200 experts warmed before the request exists. | Cold-cache TTFT and first-32-token misses | Kill if first-32-token cold misses drop < 30% vs. no pre-warm | P5 (pin sets P8) |
| **I3** | **Domain-conditioned pin sets** | Sleep learns K pin sets (code / prose / math / email), each ≤ HOT capacity. The Tier 1A intent picks the set, so swap-in happens at request boundaries instead of being learned per token. | Hit rate on domain switches | ≥ 10% fewer misses than a single global pin set | P8 |
| **I4** | **One small model, three roles** | The Tier-1B writer is also the Tier-2 drafter and the escalation prefix. Escalation never throws tokens away: Tier 2 verifies the draft and keeps the accepted part. | VRAM (one 1.1 GB slot instead of two), TTFT (small-model latency) | Requires the tokenizer hash to match. Qwen3-0.6B/1.7B ↔ Qwen3-30B-A3B share vocab 151,936. | P5 |
| **I5** | **Layer-major prefill with expert union** | Prefill all prompt tokens one layer at a time, loading the union of experts once per layer with batched GEMM | Prefill NVMe reads go from O(tokens × k) to at most O(layers × union) | Cold 2K-prompt TTFT ≥ 3× better | P4 |
| **I6** | **Dual-precision cold shards (Mode A only)** | Store each expert as Q4_K plus a ~2.5-bit "shadow". On a cold miss for an unprotected prose token under latency pressure, fetch the shadow (~45% of the bytes). Mode E never uses shadows. | Cold bytes ↓ ~55% on misses | Lossy gate §5.3. Kill on any code regression. | P4 (experimental) |
| **I7** | **Affinity batching across clients** | When the daemon has queued requests (Claude Code + Gmail triage), order them by Jaccard overlap of their predicted expert sets | Bytes per request ↓ under concurrency | ≥ 15% fewer cold bytes on a 2-client replay | P3/P4 |
| **I8** | **Bytes-per-useful-token (BPUT) objective** | Tier selection minimizes expected (NVMe + PCIe bytes) / accepted tokens under a quality floor. Shown live in Mission Control. | Makes System 1 decisions auditable | Logged per request. Used in Tier 1A threshold tuning. | P5 |
| **I9** | **Router-predictor distillation during sleep** | A tiny per-layer MLP predicts next-layer experts from the current hidden state. It is trained with plain SGD in Rust on wake traces. | Prefetch precision | Deploy only if ≥ 0.60 and better than router lookahead | P8 |
| **I10** | **Co-activation pack relayout** | Rewrite `experts.tefq` so spectral-Laplacian families (`edme/spectral.rs`) are contiguous. Batched misses become larger sequential reads. | Effective NVMe bandwidth: random → sequential | ≥ 10% cold-read time saved, otherwise no relayout | P8 |
| **I11** | **Throttle-proxy thermal governor** | Use `cur_mhz / max_mhz` instead of unreadable CPU temperatures to size the AVX2 rescue pool | Sustained tok/s on laptops | Variance of tok/s over 10 minutes ↓ | P2 |
| **I12** | **Verified-answer memory** | Patches that compiled and passed tests are cached and keyed by exact task hash, with HNSW embedding as a *suggestion* | Zero-token Tier 0 reuse | Hit rate on repeated tasks | P7 |
| **I13** | **Span-local refinement on KV checkpoints (L2)** | Truncate KV to the start of the flagged span and re-decode only that span in Mode E | Quality per extra byte | pass@1 +5 points at ≤ 1.5× tokens | P5 |

## Appendix B: Plug-and-Play Model Contract (`sri.model.toml`)

Every model in `~/.sri/models/<name>/` carries a capability manifest. `ModelAdapter` implementations fill it at `sri pull`/`convert` time, and System 1 uses it to pair models safely.

```toml
name            = "qwen3-30b-a3b-q4_k_m"
family          = "qwen3moe"            # olmoe | qwen3moe | qwen35moe | deepseek2 | deepseek3 | dense
roles           = ["reasoner"]          # triage | writer | drafter | reasoner | asr | embed | tts
tokenizer_sha256 = "…"                  # pairing key for token-level speculative decoding
vocab_size      = 151936
chat_template   = "chatml"
routing         = { func = "softmax_topk", top_k = 8, norm_topk_prob = true, shared_experts = 0 }
attention       = { kind = "gqa", q_heads = 32, kv_heads = 4, head_dim = 128, qk_norm = "per_head" }
kv_bytes_per_token = 98304
experts         = { layers = 48, per_layer = 128, avg_bytes = 2831155, dtype = "Q4_K+Q6_K" }
base_bytes      = 922746880
mtp_heads       = 0
recurrent_depth = false                 # L1 looping allowed only if true
min_hw          = { vram_mb = 2048, ram_mb = 8192 }   # below → planner refuses with reason
quality         = { pregate = "pass", pregate_date = "YYYY-MM-DD", parity_ref = "llama.cpp b12806" }
```

**Pairing rules (System 1 ↔ System 2):**
1. Same `tokenizer_sha256` → token-level speculative decoding and zero-waste escalation (I4).
2. Different tokenizer → **text-level cascade only.** The writer plans and the reasoner expands. This is the existing `hybrid_solve` idea, now on local engines.
3. `mtp_heads > 0` on the reasoner → native MTP is preferred over an external drafter, and VRAM is charged to the reasoner slot.
4. The planner refuses any pair whose combined slot estimates fail V6 for the user's enabled modes, and suggests the next-smaller writer that fits.

Recommended local pairings, given the models already in `C:\onep\models`:

| Pair | Mode |
|---|---|
| Qwen3-1.7B or 0.6B ↔ Qwen3-30B-A3B | Token-level (download needed) |
| `qwen2.5-coder-1.5b` (present) ↔ Qwen3-30B-A3B | Token-level only if the hash matches after conversion. Otherwise text cascade. |
| `whisper-large-v3-turbo` (present) | ASR slot |
| `kokoro-82m` (present) | Optional TTS slot |

---

## Appendix C: Plan Aligned to `imro`

`imro` (6,024 lines) contains:
- Your product vision.
- The "System 1 upgrades" and "Beyond Colibrì" method list.
- A 9-step execution order.
- Three external references: TimesFM, the Science One framework, and the Sleep Framework.
- A concept catalog. Most of it is shared with `attendence.txt`. The new part is lines 2465–3432: llama.cpp, GPTQModel, ExLlamaV2, llamafile, Awesome-GGUF and model-compression concepts.

The three external sources were read on 2026-12-10, not paraphrased from titles.

### C.1 Vision coverage check

| `imro` asks for | Where the roadmap delivers it |
|---|---|
| An Ollama-like product | P3: `sri serve/run/pull/list/ps`, OpenAI, Ollama and Anthropic APIs |
| A small laptop running big MoE models via a System 1 model and NVMe streaming | P1 engine, P4 streaming, P5 System 1 |
| Looping transformer where System 1 decides which task needs refinement | P5 Mode L2 (span refinement on KV checkpoints) and P6 Mode L1 (trained recurrent-depth models only) |
| Email sorting by System 1, writing by a small model on CPU or GPU | Tier 1A and Tier 1B with a `device` setting (P5). Gmail flow in P7. |
| Wispr-Flow style "talk and point" coding agent | P7 `SensoryBridge` + `AgentRuntime` |
| Antigravity, Gmail, "many more" apps | P7 bridge, Gmail connector, connector SDK |
| Thinking stays on the laptop; cloud AI only on command | Invariant I-2. Tier 3 off by default, `require_approval = "always"`. |
| SRI acts as the interface that calls the best-suited external model | P7 gateway with a rule table. No hidden auto-selection. |

### C.2 `imro`'s 9-step execution order, mapped to phases

| # | `imro` step | Phase | What changes vs. `imro`, and why |
|---|---|---|---|
| 1 | Live WDDM-safe VRAM/RAM caps in `budget.rs` from headers | **P1.0 (new, pulled forward)** | Done first, as `imro` asks. The existing engine already accepts caps. |
| 2 | Repack experts into 4 KB-aligned contiguous blocks | P1 (**verify only**) | Already true. `convert.rs` writes per-expert contiguous W1\|W3\|W2 packs, and `olmoe.rs:425` reads each with one IoRing call. P1 adds a test instead of rebuilding it. |
| 3 | MLA KV compression + Batch-Union MoE in the verification path | Batch-Union: **P5**. MLA: **P6**. | Batch-union needs a drafter first. MLA does not apply to Qwen3-30B-A3B (GQA); it arrives with the DeepSeek-family adapter. |
| 4 | Router lookahead + EDME co-activation SVD in `src/os_prefetch.rs`, 60% cutoff | **P4**, in `src/tefq_store.rs` | **Correction:** `os_prefetch.rs` wraps `PrefetchVirtualMemory`, which only warms the OS page cache for mmap'd files. SRI's cold path uses `FILE_FLAG_NO_BUFFERING` IoRing, which bypasses that cache, so prefetch must issue IoRing reads. The 60% gate is kept, plus shadow mode. |
| 5 | AVX2 rescue on P-cores; IoRing, HNSW and Kompact on E-cores | P2 (E-core I/O) + P4 (rescue pool) | Kompact is replaced by plain pinned threads (it is only used by the legacy Ollama router) |
| 6 | Native MTP + System 1 NCM/EAGLE-3 drafter in ≤ 1.5 GB VRAM | **P5** (drafter), P6/P8 (MTP) | Drafter is Qwen3-0.6B Q8 (640 MiB) or 1.7B (1,100 MiB), within the cap. Native MTP only where the checkpoint has MTP heads; Qwen3-30B-A3B has none. **No trained NCM exists.** "Concept outline" drafting is a text-level Tier-1B outline that Tier 2 expands and verifies. EAGLE-3 only if a published head exists for the exact target model (check at P5 start); there is no in-house EAGLE training. |
| 7 | Sleep runner: spectral pinning tables + System 1 LoRA behind a regression suite | **P8**, detailed in C.3 | |
| 8 | ("explainx.ai") | — | A pasted citation, not a step |
| 9 | Benchmarks vs. Transformers on Qwen3.6-35B-A3B and DeepSeek-V4.1-Flash | §5 | Transformers is the correctness oracle. llama.cpp `-ot exps=CPU` and Colibrì are the speed baselines. Qwen3.6 needs P6 DeltaNet. DeepSeek-V4.1-Flash stays a gated stretch goal (failed Pre-Gate on 3/3). |

Other `imro` numbers already corrected in the header table:
- PCIe 15.75 vs. 23–24 GB/s measured.
- DDR5 89.6 vs. 44.6 GB/s effective.
- 48 B vs. 64 B descriptors.
- A 9 GB locked staging area vs. ≤ 512 MiB pinned.
- 4 KB vs. 8 KiB rescue vectors.

### C.3 Sleep Framework adapted to SRI (P8)

What the Google post describes:
- Wake: a fast short-term memory.
- Sleep "unlocks pre-allocated MoE memory blocks", trains **low-rank experts** into lower-frequency blocks with distillation (GKD + RL imitation).
- "Dreaming": the router randomly activates non-standard experts to make synthetic data, which is filtered by gradient-based selection.
- "Synaptic pruning" then resets temporary parameters.

The post gives no base model or sizes, and its results (BABILong to 10M tokens, AIME 79.2%) are the authors' claims.

| Sleep Framework element | SRI adaptation for 8 GB / 16 GB | Phase |
|---|---|---|
| Fast short-term memory (wake) | Wake ring (`~/.sri/wake`, 512 MiB) plus exact prefix-KV pages. Tier-2 teacher signal stored as **top-32 log-probs per token (~256 B)**, not full logits (151,936 × 4 B ≈ 600 KB per token would not fit). | P8 (capture hooks in P5) |
| Pre-allocated MoE memory blocks | Tier-1B writer gets **K = 8 pre-allocated LoRA "memory experts"** (rank 16, a few MiB each) plus a tiny selector keyed by the Tier-1A domain intent. This is the framework's structure scaled to a 1.7B model. VRAM charged to the writer slot (+64 MiB). | P8 |
| Low-rank expert training with distillation | Opt-in `sleep.lora = true`. External Python PEFT subprocess under orchestrator caps. Distills from verified Tier-2 outputs plus stored top-32 log-probs (GKD-style). No RL imitation in v1. | P8 |
| Dreaming with random non-standard experts | Tier-1B generates rehearsal tasks with randomized memory-expert activation. **Deterministic verifiers (compile, unit test, math check) replace gradient-based selection**: cheaper, and it cannot reinforce errors. | P8 |
| Synaptic pruning | Reset wake buffers. Drop memory experts whose selector usage is < 2% over 7 days. | P8 |
| (not in the post) Regression and rollback | Fixed suite (triage set, drafter acceptance, refine pass@1, predictor precision). Any drop > 1% absolute triggers an atomic rollback. Three consecutive rollbacks disable LoRA (K-9). | P8 |
| Routing consolidation (`imro` §6) | Pins, W-TinyLFU priors, domain pin sets (I3), router-predictor MLP (I9), pack relayout (I10). Non-gradient, so it runs without the opt-in. | P8 |

### C.4 Science One "Chain-of-Evidence" adapted to SRI (the Evidence Ledger)

What the Google post describes:
- Every claim (number, reference, method, conclusion) must carry an evidence chain (completeness) that actually supports it (correctness).
- A Claim Verifier checks each tagged claim against its bound artifact. Overreaching claims are **restated conservatively, not deleted**.
- CoE Audit re-runs the submitted code ("score verification").

This is the fix for the biggest problem in the audit: simulated numbers presented as results (§1.1 item 8).

| CoE element | SRI implementation | Phase |
|---|---|---|
| Evidence record | Append-only `EvidenceRecord {claim, artifact_path, artifact_sha256, command, exit_code, log_range, git_sha, ts}`, stored as `bench/evidence/*.jsonl` in the repo and `~/.sri/evidence/*.jsonl` at runtime | Format and docs lint in P1. Runtime use from P4. |
| Inline evidence tags | Every number in `README.md` and `docs/` carries `[ev:<id>]`. A docs lint fails CI on any untagged number or a tag whose artifact hash changed. | P1 |
| Score verification (re-run) | `sri audit-claims` re-runs each tagged command and compares within a tolerance (tok/s ±10%, parity exact) | P4 |
| Claim Verifier for the agent | Before the agent says "done" or "tests pass", it re-runs the declared verifier. An unverifiable claim is restated ("edited 2 files; tests not run") and never dropped or inflated. | P7 |
| Method–code alignment | Optional Tier-2 judge comparing the approved plan JSON with the applied diff. Advisory only. | P7 |
| Sleep acceptance | Each accepted sleep cycle writes evidence (suite before and after, artifact hashes) that rollback can point to | P8 |

### C.5 TimesFM ("time deviation modeling"), used where the physics allows

**Facts:**
- TimesFM **3.0 weights are non-commercial, non-production only**. Code is Apache-2.0.
- TimesFM **2.5 (200M parameters, ~16k context, 1k horizon) is Apache-2.0**, so SRI uses 2.5.
- It runs in PyTorch. CPU speed is not stated by the project, so it must be measured.

**Where not to use it:** a 200M-parameter forecaster cannot sit on the per-token, per-layer path. That path budgets about 1 ms per layer, and router lookahead fills that role. The repo's `timesfm_forecaster.rs` is not TimesFM (C.2 renames it).

| Use | Series forecast | Cadence | Decision it drives | Phase | Kill test |
|---|---|---|---|---|---|
| Foreground-pressure forecast | 1 Hz free RAM, free VRAM, foreground process working sets, throttle ratio | Every 60 s, 10-minute horizon | Governor pre-shrinks WARM **before** an IDE or browser spike instead of reacting afterward | P2 hook, P8 model | Must beat EMA and seasonal-naive by ≥ 10% MAE on 2 weeks of the user's telemetry, and cut hard-fault storms |
| Idle-window forecast | Input-activity minutes, AC state | Hourly | Schedules `sri sleep` into the longest predicted idle window | P8 | Beats "fixed 01:00–06:00" on aborted-sleep count |
| Expert-usage drift | Per-domain, per-layer expert frequency per session | At sleep | Picks which domain pin set to pre-load at the predicted next session start (I2/I3) | P8 | ≥ 5% fewer first-64-token cold misses than last-session pins |

**Runtime:** Python sidecar in an orchestrator slot (CPU, roughly 0.5–1 GB RAM; measure it), started on demand. With `[forecast] enabled = false` there is no Python dependency at all.

### C.6 Concept-catalog combinations (llama.cpp, GPTQModel, ExLlamaV2, llamafile, GGUF, compression)

Only combinations that move SRI's binding constraints are planned: **bytes per token, hit rate, VRAM headroom, exactness.** Each has a phase and a kill test.

| # | Combination (catalog concept × SRI concept) | Mechanism | Expected lever | Phase | Kill test |
|---|---|---|---|---|---|
| X1 | **Q8_0 KV cache** (llama.cpp `-ctk/-ctv q8_0`) × hot expert budget | Halves Qwen3 KV: 384 → 192 MiB at 4K | +~70 HOT experts, or 8K context at the same budget | P4 | Δppl ≤ 0.5% vs f16 KV. Otherwise f16 stays. (Proven before KIVI is attempted.) |
| X2 | **Continuous batching + server slots** × batch-union experts | Concurrent requests (Claude Code + Gmail triage) decode together; each layer loads the union of their experts once | Bytes per token ↓ under concurrency (I7) | P3 slots, P4 union | ≥ 15% fewer cold bytes per token on a 2-client replay, with no TTFT regression > 20% |
| X3 | **imatrix from wake traces** × usage-aware mixed precision | Sleep computes an importance matrix from the user's own traffic. Rarely used experts → Q3_K/IQ3, hot experts → Q4_K/Q5_K. Must requantize from **original BF16 weights** (re-quantizing Q4_K_M compounds error): a one-time ~61 GB streamed download, converted on the fly. | Cold bytes ↓ ~25% where misses happen | P8 | §5 lossy gate (Δppl ≤ 3%, top-1 ≥ 95%, zero code-verifier regressions) |
| X4 | **Hadamard rotation** × dual-precision shadow shards (I6) | Rotation spreads outliers so 2-bit shadows lose less. Inverse fast Walsh–Hadamard applied to activations in PTX. | Makes I6 viable at ~2.5 bpw | P4 (experimental) | Shadow top-1 agreement ≥ 95% on prose, otherwise drop I6 |
| X5 | **EoRA low-rank error correction** × WARM experts | Rank-8 correction for shadow-served warm experts. ≈ 135 KiB each, so only for the WARM top 1,000 (≈ 132 MiB) | Recovers shadow quality without fetching the full pack | P8 (experimental) | Must close ≥ 50% of the shadow-vs-Q4_K gap |
| X6 | **MXFP4 / NVFP4** × Blackwell (RTX 5060, SM 12.0) | For decode GEMV only bytes matter (MXFP4 4.25 bpw vs Q4_K 4.5 bpw: −5.6%). For batch-union verify and prefill GEMMs, Blackwell FP4 tensor cores can matter. Opens native-MXFP4 MoE checkpoints (e.g., gpt-oss-20b; verify its specs before adopting) as an extra adapter rung. | Prefill/verify speed. One more model family. | P6 | Prefill ≥ 1.5× vs Q4_K mini-GEMM, or no FP4 kernels |
| X7 | **Grammar-constrained decoding** (GBNF) × `PdaGrammarMasker` | Extend from JSON syntax to a JSON-Schema subset (tool arguments, agent plans) | 100% valid tool calls | P5 | 200/200 valid on the tool-call set |
| X8 | **Paged KV + block tables + prompt cache** × radix tree | Exact-prefix sharing across slots and sessions (KV dedup). Never cosine-based. | TTFT ↓ on repeated system prompts | P6 | ≥ 5× TTFT on a 2K shared prefix with token-identical output |
| X9 | **Context shifting + attention sinks** | Keep 4 sink tokens, drop the middle, continue past `max_ctx` | Long chats without OOM | P6 | Quality probe on a 16K-token chat vs truncation |
| X10 | **Kernel autotuning** (ExLlama/GPTQModel) × PTX warp kernels | On first run, sweep block size, rows per warp and stream count per GPU. Cache in `hw_profile.json`. | Portability beyond the 5060 | P4 | ≥ 5% on at least one non-reference GPU, otherwise fixed configs |
| X11 | **Marlin-style mixed-precision GEMM** × batch-union verify and layer-major prefill (I5) | `matmat_q4_k` with fp32 accumulate | Verify and prefill throughput | P4/P5 | Beats k × GEMV by ≥ 2× at k = 6 |
| X12 | **AVX-VNNI int8 dot** × CPU rescue | Quantize activations to Q8 once per layer, then int8 dot with Q4_K weights (llama.cpp style). The 14700HX has AVX2 + AVX-VNNI and no AVX-512. | CPU rescue speedup (measure; don't assume) | P4 | ≥ 1.3× vs the AVX2 f32 path with parity tolerance kept |
| X13 | **llamafile / whisperfile single-file packaging** | One `sri.exe` with PTX and UI embedded; Whisper sidecar as one file; no installer | "Ollama-like" install experience | P3 (sri), P7 (whisper) | Fresh-VM install-to-first-token ≤ 5 minutes, model download excluded |
| X14 | **Repetition penalty / n-gram loop breaker** × the DeepSeek Pre-Gate collapse | 6-gram loop detector triggers L2 refinement or escalation. **Off in parity and benchmark mode**, because it changes outputs. | Stops infinite loops seen in Pre-Gate | P5 | Zero 256-token loops on the 3 Pre-Gate tasks, non-parity mode |

**Anti-combinations (banned as defaults):**
- **Expert pruning + ≤ 2-bit quantization.** The exact cause of the DeepSeek-V4.1-Flash Pre-Gate failure (50% pruned, IQ2_XXS → 3/3 loops).
- **QAT and attention-head pruning.** Need a training stack and data SRI does not have.
- **Multi-GPU or RPC backends.** Out of scope for a single laptop.

### C.7 Net effect on the schedule

- **Phase 1.0** is added and is 3–4 days shorter than the slice it takes out of Phase 2, so the total stays ≈ 25–32 weeks.
- **New items** land inside existing phases:
  - Evidence ledger: P1, P4, P7, P8.
  - TimesFM: P2 hook, P8.
  - X1–X14: per the table.
- **Every new item has a kill test**, so none of them can grow the schedule unbounded. If a kill test fails, the item is removed and the evidence record of the failure stays.

---

## Appendix D: Brief v3: KV vs. RAG, Stable Expert Placement, Needle 3 Planner, AirLLM Bottlenecks

This appendix answers the v3 brief: MFlashKV, residency stability, Needle 3, AirLLM, TimesFM gating, evidence-chained loops, the runtime and connectors.

**Status since the §1 audit (verified 2026-12-11 in git):**
- Phase 0 (`cb9139b`, `ebb02c1`) is committed: the crate is `sri` and the HAL is `crates/sri-hal`.
- Phase 1.0 (`c5eee30`) is committed: `ResolvedBudget`, `tests/budget_resolve.rs`, and the fast `cuMemGetInfo` probe.
- Leftover `jev` strings remain in `src/{bench,budget,import,main,prefix_kv,sparse}.rs`. Example: `prefix_kv.rs:37` writes the on-disk format tag `"jev-prefix-kv-v1"`. Keep that one until a format migration exists.

**Rule for this appendix:** every number is either measured on the reference machine (§3.1) or derived from it with the arithmetic shown. Vendor claims are labeled as vendor claims.

### D.1 MFlashKV is a KV-cache engine, not a knowledge store

**What MFlashKV is.** MiniMax open-sourced it (MIT license) on 2026-12-06. It is an **SSD-backed KV-cache block offload and prefetch engine** for sparse-attention serving:
- MiniMax Sparse Attention 2 (MSA2) chooses which KV blocks a layer will need **two layers ahead**, so fetches overlap with compute.
- Each 16-token block is stored as FP8 in one aligned 4 KiB page, so one missing block costs exactly one SSD read.
- Missing blocks are fetched by GPU-initiated reads (DOCA GPUNetIO or Ascend UDMA) from 32 NVMe drives across 4 nodes.

Vendor claim: 14.2 ms median TPOT at 768 sessions, matching an all-HBM baseline. This has not been reproduced.

**What MFlashKV is not.** It stores **attention state (K/V tensors) of text the model has already read**. It is not a semantic or graph index, and a model cannot "answer from SSD" with it. Knowledge retrieval (RAG) returns **text**. The model must then read that text (prefill), and only then does KV exist.

**Why MFlashKV does not transfer directly to Qwen3-30B-A3B:**
- Qwen3 uses **dense** GQA attention, so every decode step reads **every** KV block.
- Qwen3 KV costs 2 KiB per token per layer, or 96 KiB per token across 48 layers.
- At 32K context that is 3 GiB per token. From NVMe (3.2 GB/s) that is ≈ 1 s per token, which is banned. From RAM (44.6 GB/s) it is ≈ 70 ms per token, a usable fallback.
- Per-token KV streaming from SSD therefore only pays for sparse-attention models (DSA, MSA-class). It lands in P6 with the MLA/DSA adapter, not before.

**What SRI takes from MFlashKV now:** 4 KiB-aligned KV block layout, lookahead fetch, and SSD as a **session** tier rather than a per-token tier.

| Component | What it stores | Key | Exactness | Phase |
|---|---|---|---|---|
| **Retrieval index** (RAG) | Text chunks from code, docs and email. Code uses the existing `C:/onep/graphs/<project>/graph.json` symbol graph plus BM25 for identifiers. Prose and email use HNSW over embeddings (Needle 3 or `semantic.rs`). | Embedding / symbol / term | Approximate is **fine**: it only chooses which text to read | P5 (local docs), P7 (code, email) |
| **Exact prefix KV** (radix) | K/V pages for token prefixes already computed: system prompt, tool schemas, pinned docs | **Token-ID hash chain per 16-token block** | **Must be exact**: reused only when token IDs match | P3 (in-memory), P6 (paged, cross-session) |
| **KV hibernate** (MFlashKV-inspired) | A whole idle session's KV written to NVMe in 4 KiB-aligned 16-token blocks (32 KiB per layer-block at fp16, 16 KiB at Q8) | Session ID + token hash chain | Exact (bit-identical restore) | P3 |
| **Long-context KV split** | Recent blocks in VRAM, older blocks in RAM. GPU attends to the recent part and CPU (AVX2, P-cores) to the old part; results merged by log-sum-exp. | Position | Mathematically exact. Not bit-identical (fp reordering), so Mode E parity is checked on ≤ 4K and long contexts use a Δlogit tolerance. | P6 |
| **Sparse-attention KV streaming** (true MFlashKV path) | Per-token selected KV blocks fetched from NVMe 2 layers ahead by the E-core IoRing | Block ID from the model's sparse selector | Exact (it is the model's own selection) | P6, only with a DSA/MSA model |

**KV hibernate arithmetic.** A 4K-token session is 384 MiB (192 MiB at Q8). Restoring it at ~3 GB/s takes ≈ 0.13 s, versus re-prefilling 4K tokens through streamed experts (seconds; measure in P4). Disk is capped by `kv_hibernate.max_gb` (default 8) with LRU eviction.

**Fix to existing code (P3).** `src/prefix_kv.rs:55-56` reuses prefix KV when the HNSW **cosine** score is ≥ θ. Two different prompts can be semantically close, and reusing one's KV for the other yields wrong state. That is the RAG-vs-KV confusion in code. The HNSW stays only as a **hint** to find candidate cached sessions. Reuse requires the exact token-hash chain to match, block by block. Test: two prompts with cosine > 0.95 but different tokens must not share KV.

**RAG layout that maximizes exact KV hits.** Assemble every prompt in a fixed order:
1. System prompt.
2. Tool schemas.
3. Pinned documents, sorted by stable ID.
4. Retrieved chunks, sorted by stable ID, not by score.
5. Conversation.
6. User turn.

Everything before the first changed chunk is reused exactly. Reusing a chunk's KV under a **different** prefix (CacheBlend-style) is approximate: Mode A only, behind the lossy gate, research only, never a default.

**Data contracts:**
```rust
struct RetrievalHit { source: SourceRef /*file+line | email id | graph node*/, text: String, score: f32, index: IndexKind /*Graph|Bm25|Hnsw*/ }
struct KvBlockKey  { model_sha: [u8;32], kv_dtype: KvDtype, block_idx: u32, chain_hash: [u8;32] /* H(prev_chain, 16 token ids) */ }
struct KvBlockRef  { key: KvBlockKey, tier: KvTier /*Vram|Ram|Nvme*/, file_off: u64 /*4 KiB aligned*/, bytes_per_layer: u32 }
```

### D.2 Stable expert placement when task state changes

**Goal:** a change of task state (explain → code → math, or agent plan → edit → tool output) should only move experts that actually change. Experts the router keeps choosing must not churn.

**Hard invariant:** residency **never changes which experts are used** in Mode E. Placement only changes where an expert is read from, so it affects speed, never output.

**Signals, all cheap and computed per layer:**

| Signal | Definition | Source |
|---|---|---|
| Overlap `r_l(t)` | \|E_l(t) ∩ E_l(t−1)\| / 8 | Router top-8 sets |
| Working set `W_l` | Experts used in the last 32 tokens | Ring buffer, 48 × 32 × 8 entries |
| Router shift `JS` | Jensen–Shannon divergence between gate histograms over consecutive 16-token windows, averaged over layers | Router logits (already computed) |
| Intent change | Tier 1A label differs from the previous request or agent step | Needle 3 / Tier 1A (D.3) |
| Lookahead set `P_{l+1..l+2}` | Predicted experts for the next two layers | P4 predictor (lookahead + co-activation) |

**Policy: two states with hysteresis.**

```
STEADY:
  evict-candidate score  s(e) = f_decay(e) · reload_cost(tier_after_evict(e)) · (1 + p_next(e))
  protected (never evicted): e ∈ W_l over last 8 tokens ∪ P_{l+1..l+2} ∪ current domain pin set
  HOT eviction  = demote to WARM on the copy stream (I1), never drop
  admission to HOT: W-TinyLFU with 1.25× hysteresis (existing P4 item)
  if r_l = 1 (same 8 experts as last token): no residency work for that layer
  if r_l ≥ 7/8: at most one prefetch for that layer

enter TRANSITION when JS > τ_hi for 2 consecutive windows, OR intent changes with confidence ≥ 0.8
TRANSITION (≥ 64 tokens):
  new experts are admitted to WARM first; promoted to HOT only on a 2nd use within 64 tokens (doorkeeper)
  the previous domain's pin set moves HOT→WARM as a "ghost set" kept for 256 tokens (not dropped)
  the new domain pin set (I3) streams NVMe→WARM on the E-core IoRing at QD ≤ 16 (never stalls decode)
return to STEADY when JS < τ_lo for 4 windows   (τ_lo < τ_hi; this gap is the hysteresis)
```

**Agent loops.** Agent loops alternate between a few states: plan, code edit, tool output, plan.
- SRI keeps the **two most recent domain pin sets** resident: HOT holds the current set plus the intersection of both, and WARM holds the other.
- A pin set is ≤ 1,760 experts (HOT capacity) and WARM holds 3,413, so the alternate set fits.
- On the reference machine a code ↔ prose flip then costs H2D promotion (0.12 ms per expert), not NVMe (0.85 ms per expert).

**Optional lossy mode (Mode A only, off by default).** "Resident-biased tie-break": when the 8th and 9th router logits differ by less than ε = 0.02, choose the resident expert. This changes output, so it goes through the §5 lossy gate and is never allowed on code or numbers.

**Where:** `src/tefq_store.rs` residency policy (P4, +1 week), domain pin sets (P8).

**Metrics:**
- Thrash rate (evicted experts re-admitted within 64 tokens / evictions) **< 5%**.
- HOT churn per token.
- Cold misses in the first 64 tokens after a domain switch: ≥ 30% fewer than plain W-TinyLFU.
- Mode E parity unchanged (3/3).

### D.3 Needle 3 as the Tier 1A front, plus the live placement planner

**What Needle 3 is** (Cactus Compute, Apache-2.0; vendor and secondhand numbers):
- A tool-calling, structured-extraction and embedding model with 8K context.
- One 20-layer set of weights in which every 2–20-layer prefix works on its own, from ~9 MB (2 layers) to ~29 MB (20 layers, 121M parameters).
- 86.0% on Cactus's own Mobile Actions benchmark, but **50.2% on BFCL v4**, which penalizes calls made when no tool fits.
- Runtime is the Cactus engine (`.cact` files); `.safetensors` weights are also published. **Windows x86 support is unverified.**

**Role in SRI.** Needle 3 is the Tier 1A front end: intent, tool or trigger routing, extraction, and partial-input domain tags for prewarm (I2). The P5 logistic classifier (§4 P5 item 2) stays as the **fallback and the calibration baseline**.

**Confidence gating cascade:**

```
Needle 4-layer prefix ─conf ≥ τ_act──► act (Tier 0 tool / extraction result, schema-validated)
        │ else
Needle 20-layer ──────conf ≥ τ_act──► act
        │ τ_low ≤ conf < τ_act
Tier 1B (Qwen3-1.7B) checks or rewrites the call
        │ conf < τ_low, empty tool list, or intent ∈ {code, math, long-form}
Tier 2 (streamed MoE)          Tier 3 only on explicit user request (I-2)
```

- Calibration is temperature-scaled on `data/triage_labelled.jsonl`.
- Every tool call is validated against its JSON schema with `PdaGrammarMasker` (X7) before it runs.
- An **empty list means escalate**, not "do nothing".
- Optional: CLM-style ranking of candidate tools (top 8 of N) before Needle fills arguments. Details and the CLM hardware caveat are in D.10.

**Live placement planner.** This extends `SlotOrchestrator` (P2) and `ResolvedBudget` (P1.0, already committed). It runs at request admission and on every governor state change:

```
vram_free  = cuMemGetInfo.free − os_reserve_vram              (live, not boot-time)
ram_free   = GlobalMemoryStatusEx.avail − os_reserve_ram
kv_bytes   = ctx_tokens · kv_per_token(model, kv_dtype)        (Qwen3: 96 KiB fp16 / 48 KiB Q8)
hot_budget = min(weights_cap, vram_free − base − kv_bytes − landing − scratch − drafter)
if hot_budget < hot_min (1,024 MiB):   kv_dtype := Q8 (X1), recompute
if still < hot_min:                    KV split (D.1): VRAM keeps the last 4K tokens, older blocks to RAM
if ram_free < warm_min:                shrink WARM (governor order: asr > writer > warm > hot)
```

| Decision | GPU | CPU / RAM | NVMe |
|---|---|---|---|
| Needle 3 | — | 1 E-core thread (P-core when idle). Target ≤ 20 ms. | Weights ≤ 29 MB, loaded once |
| Tier 1B writer | When `vram_free` ≥ 1.4 GiB and Tier 2 is not active | 7 P-cores otherwise (`Small-Writer (CPU)`, §3.3) | Hibernate target |
| Tier 2 attention, base weights, HOT experts | Always | — | — |
| Tier 2 WARM-expert rescue | — | AVX2 pool on P1–P7 (14 SMT threads). AVX-VNNI int8 path if probed and faster (X12). | — |
| IoRing submit / complete, lookahead, telemetry | — | E0–E3 pinned | COLD experts, KV hibernate |
| Long-context old KV attention | — | P-cores, AVX2 | — |

**AVX-VNNI probe (P2, 0.5 day).** `doctor.rs:105` probes `avx512f` (absent on the 14700HX) but not AVX-VNNI. Add a CPUID leaf 7 sub-leaf 1, EAX bit 4 check.

**Data contracts:**
```rust
struct TriageResult { intent: Intent, domain: Domain, tool_calls: Vec<ToolCall>, extraction: Option<serde_json::Value>,
                      confidence: f32, needle_layers: u8, est_output_tokens: u32 }
struct PlacementPlan { tier: Tier, device: Device /*Gpu|Cpu*/, ctx_tokens: u32, kv_dtype: KvDtype, kv_split_at: Option<u32>,
                       hot_budget_mib: u32, warm_budget_mib: u32, prefetch_qd: u16, pin_set: Option<DomainId>, reason: &'static str }
```

**Integration path.** Run Needle as a sidecar behind a `Tier1Router` trait: first the Python `cactus` package or the `needle --serve` CLI, chosen by whichever runs on Windows x86. A native Rust port only happens if the sidecar is the latency bottleneck. Needle's architecture is non-standard (Cactus calls it a "Simple Attention Network"), so a port is not free.

**Kill tests:**
- Needle 3's p50 latency must be ≤ 20 ms on the 14700HX.
- It must beat the P5 logistic classifier and Qwen3-0.6B on SRI's triage set.
- Tool-call exact-match must reach ≥ 90% on SRI's own tools after fine-tuning (vendor reports +18–36 points from fine-tuning).
- If Windows x86 is unsupported and WSL2 latency exceeds 20 ms, drop Needle and keep the logistic classifier.

### D.4 AirLLM's five bottlenecks and how SRI avoids each

AirLLM loads a model **one layer at a time from disk for every forward pass**:
- Weights are pre-split into per-layer shards.
- Optional block-wise 4/8-bit weight compression shrinks the files.
- It runs 70B models on 4 GB GPUs at a large per-token latency cost.
- Its docs note that splitting needs disk space for both the original and the shards.

Reference numbers below are for Qwen3-30B-A3B on the §3.1 machine.

| # | AirLLM bottleneck | SRI design | Numbers (derived from §3.1/§3.5) | Where | Metric |
|---|---|---|---|---|---|
| 1 | **Disk I/O and PCIe wall:** every layer read from disk for every token | 4 tiers (HOT/WARM/STAGE/COLD), exclusive tiering (I1), pin sets, 1–2-layer lookahead. Only selected experts move. | Layer-granular streaming of all 128 experts per layer: ≈ 18.4 GB/token → ≈ 5.7 s/token at 3.2 GB/s. SRI touches 384 × 2.7 MiB = 1,037 MiB/token; planned cold traffic is 104 MiB/token, **≈ 170× fewer NVMe bytes**. Warm traffic is 362 MiB over PCIe at 23 GB/s. | P1, P4 | NVMe bytes/token; prefetch P/R |
| 2 | **Sequential layer-by-layer overhead with no sparse skipping** | Expert-level granularity. Attention, norms and routers (880 MiB) stay resident. 7 of 8 work units on the critical path are HOT or overlapped. CUDA Graph replay with 64 B indirect descriptors. **Prefill is layer-major** (I5): each layer's union of experts is loaded once for the whole prompt, the one place AirLLM's order is right. | t_token ≈ 5.3 ms HOT compute + exposed misses → 12 tok/s (no overlap), 18 tok/s (lookahead) | P1, P4 | TPOT; exposed-stall ms/token |
| 3 | **Compression vs. prefetch/decompression:** decompress stalls on the critical path | Q4_K/Q6_K stay compressed in **every** tier and are dequantized **inside** the GEMV kernel (198.5 GB/s effective, Gate 0) and the AVX2 rescue. No separate decompression stage exists. Generic zstd/LZ4 on packs is banned unless measured ratio ≥ 1.15 (Q4_K payload is near-incompressible). Precision moves through quantization type (X3 usage-aware mixed precision, I6 + X4/X5 shadow shards), always behind the lossy gate. | 0 ms decompression on the critical path by construction | P1, P4, P8 | Kernel GB/s; compression-ratio audit |
| 4 | **High disk footprint during sharding:** original plus shards, often fp16 | `convert.rs` streams GGUF through a 4 MiB direct-I/O window (`convert.rs:113`) into final 4 KiB-aligned packs; only `manifest.json` uses tmp+rename. Packs are the same quant as the GGUF, never fp16. New: (a) `sri pull --keep-source=false` deletes the GGUF after per-pack SHA-256 verification; (b) **`store.layout = "gguf-inplace"`**: read experts straight from the GGUF. Each `ffn_{gate,up,down}_exps` tensor stores experts contiguously, so it is 3 reads per expert with 4 KiB-aligned superset reads and **0 extra disk**. Default is `tefq` when free disk ≥ 2.5× model size, otherwise `gguf-inplace`. | Peak ≈ 2× model during conversion (TEFQ), steady 1× (keep-source=false), or 1× always (gguf-inplace, cost measured: 3 IOPs vs. 1) | P4 (+0.5 week) | Disk bytes per model; gguf-inplace tok/s vs. TEFQ |
| 5 | **Poor fit for low-latency interactive and agent loops:** every call pays a full model sweep | Persistent daemon, so models stay resident across requests (P3). System 1 resolves small tasks without Tier 2 (P5 gate: ≥ 40% low-tier share). Exact radix prefix KV for system prompt and tool schemas (D.1, X8). KV hibernate for idle sessions (D.1). Escalation prefix (I4). Batch-union speculative verify (P5). Cross-request batch-union (X2). Refinement only on flagged spans (L2). Speak-ahead prewarm (I2). | Agent step with an unchanged 2K-token prefix: prefill of only the new tokens. Resumed session: ≈ 0.13 s KV restore instead of re-prefill. | P3, P5, P6 | TTFT per agent step; low-tier share |

### D.5 System 1 triage and looped refinement

**Precision clamp (who decides Mode A vs. Mode E).** System 1 sets `precision_mode` per span. Code, numbers, tool-call JSON and keyframe tokens are **always Mode E**. Prose may use Mode A only after the lossy gate passes. (Mechanics are in §4 P5: `KeyframeAnchorPolicy` 32-token Mode E keyframes, `EntropyKeyframePolicy`, `LyapunovPrecisionController` in adaptive mode only.)

**When System 1 starts a refinement loop:**
- Tier 1A intent is in {code, math, structured output}, and a deterministic verifier exists.
- **or** the mean entropy over a span is > `entropy_refine`.
- **or** `SymbolGuardrail` (report-only, P5) flags a span.
- **or** the user asks for "check it" or "make it better".

Prose with no verifier is never looped (no measurable gain).

**Loop as a Lyapunov-style descent.** Each pass k computes `V_k = (failing_tests, type/lint errors, guardrail flags, −verifier score)`, compared lexicographically:

```
accept pass k        if V_k < V_best                        → keyframe := snapshot_k (git worktree commit)
stop (converged)     if V_k = 0, or no improvement for 2 passes
stop + rollback      if V_k > V_{k−1} for 2 consecutive passes (drift), or diff-hash cycle (A→B→A oscillation)
stop (budget)        if k = max_passes (config, default 3; lowered by the D.6 forecast gate)
```

Refinement re-decodes only flagged spans (L2), with the accepted prefix reused through exact KV. Every pass writes a `RefinementStep` and evidence records (D.7).

```rust
struct RefinementStep { task_id: Uuid, pass: u8, spans: Vec<Range<u32>>, mode: PrecisionMode, v: [i32; 4],
                        decision: LoopDecision /*Accept|Converged|Rollback|Budget*/, keyframe: Option<GitSha>, evidence: Vec<EvidenceId> }
```

**Quality metric.** Loop quality delta = pass@1 after the loop minus pass@1 before it, per added second and per added NVMe GB. Kill if it is < +5 points on the code set at 3 passes.

### D.6 TimesFM time-deviation modeling (extends C.5)

**Physics check.** TimesFM 2.5 (200M parameters, Apache-2.0) is a Python CPU sidecar; latency must be measured, and it is expected to be far above a 1 ms per-layer budget. So it works on **seconds-to-minutes** series, never per token. Per-token deviation detection uses cheap streaming detectors.

**Two levels:**

| Level | Method | Cadence | Series | Gates it drives |
|---|---|---|---|---|
| Fast | EWMA + CUSUM change detection (Rust, O(1)) | Every token / 16.7 ms governor tick | TPOT, cold misses per token, NVMe queue latency, throttle ratio, free RAM/VRAM | Immediate: pause prefetch (precision < 0.60), drop rescue threads (throttle), ForegroundYield |
| Slow | TimesFM 2.5 with quantile head, 512-point context | Every 10 s, 60–600 s horizon | Same series at 1 Hz, plus covariates (active intent, ctx length, foreground app class, AC/battery) | Ahead of time: raise lookahead depth / QD before a forecast miss surge; pre-shrink WARM before forecast foreground pressure; **admission control** (queue new Tier-2 sessions or lower ctx when p90 forecast TPOT > SLO); **loop depth** (`max_passes` −1 when forecast TPOT or throttling is high); idle-window sleep scheduling (C.5) |

**Loop convergence is not a TimesFM job.** A single loop has ≤ 3–8 points, far too short for a forecaster, so per-loop stopping uses the D.5 rule. TimesFM only forecasts the **system** conditions that make loops expensive.

**Accuracy metrics (logged to the evidence ledger):**
- MASE vs. seasonal-naive and EWMA.
- P10–P90 interval coverage (target 75–85%).
- Spike recall and precision for "TPOT > 2× median within 30 s".

**Kill:** keep only the fast level if TimesFM does not beat EWMA by ≥ 10% MAE **and** reach spike recall ≥ 0.6 at precision ≥ 0.5 on 2 weeks of the user's telemetry.

### D.7 Evidence-chained refinement and sleep consolidation

This extends C.3 and C.4.

**In multi-step coding and research loops, each `RefinementStep` cites `EvidenceRecord`s:**
- The verifier command and exit code.
- Log ranges.
- Artifact SHA-256 values.
- For research answers, the `RetrievalHit`s (D.1) whose text supports each claim.

A claim with no evidence record is restated conservatively. The agent cannot say "fixed" or "tests pass" without a passing record from the **current** keyframe.

**Sleep consolidation (P8):**
- Runs only in forecast idle windows (D.6), on AC power, inside the Sleep-Consolidation budget (§3.2: 3,388 MiB VRAM).
- Inputs are wake traces plus the evidence ledger. Only **verified** outputs train anything.
- Outputs:
  - Pin sets and domain pin sets (D.2).
  - Router-predictor priors.
  - Needle 3 fine-tune on the user's verified tool calls (D.3).
  - Optional Tier-1B LoRA memory experts (C.3).
- Every output is an atomic snapshot, gated by the fixed regression suite, with rollback on > 1% regression.

### D.8 Runtime, voice + pointing, connectors, local-first, and OS realities

**Daemon and interfaces (P3).** Persistent `sri serve` daemon with:
- OpenAI-compatible `/v1/chat/completions` and `/v1/completions`, streaming over SSE.
- Ollama `/api/*`, Anthropic `/v1/messages`.
- An MCP server (SRI's tools) and an MCP client (connectors).

The current daemon's fake completion (`server.rs` sine-wave tokens, §1.1) is replaced by the real `TefqMoeEngine`.

**Voice + pointing target capture (P7):**
```rust
struct PointTarget { ts_ms: u64, app: AppId /*Antigravity|Browser|Gmail|Other*/, hwnd: u64, uia_path: Vec<String>,
                     file: Option<PathBuf>, line_range: Option<Range<u32>>, selection: Option<String>, screen_rect: Rect }
struct VoiceCommand { transcript: String, partial_domain: Option<Domain> /* I2 prewarm */, targets: Vec<PointTarget>, triage: TriageResult }
```

How it works:
- A push-to-talk hotkey starts a 60 s audio ring and Whisper. Needle 3 tags partial transcripts so expert prewarm starts while you are still speaking (I2).
- Mouse position and the focused element are resolved through UI Automation.
- In Antigravity, the bridge extension reports the exact file, selection and line range.
- Edits go through the permission gate as diffs.

**Connectors:**

| Connector | Mechanism | Local-first rule |
|---|---|---|
| **Antigravity** | IDE bridge extension (selection, diagnostics, apply-diff) plus SRI as an MCP server inside the IDE | Code and prompts stay local. Tier 2 local by default. |
| **Gmail** | OAuth2, local token store encrypted with DPAPI, Gmail API over HTTPS. Needle 3 extraction → `EmailTriage {category, priority, needs_reply, deadline}`. Tier 1B drafts. **Send requires explicit confirmation.** | Mail content is processed only on the laptop. No mail text goes to any AI service. |
| Others (P7 connector SDK) | MCP client | Same rule |

**Local-first enforcement (invariant I-2):**
- All model inference and all routing and placement decisions run on the laptop.
- The only outbound AI path is `ExternalGateway` (Tier 3). It needs a **consent token** created from an explicit user utterance or UI action in the current turn, and each call writes an evidence record (destination, byte count, content hash).
- Connector network traffic goes to the connector's own API only, through a per-connector allowlist.
- CI test: with Tier 3 disabled, a packet-capture run of the full agent suite shows no AI-provider endpoints.

**Windows 11 / WSL2 / Linux realities:**

| Topic | Reality | SRI decision |
|---|---|---|
| Core runtime | IoRing, `FILE_FLAG_NO_BUFFERING`, WDDM and `cuMemGetInfo` are native Windows paths. Measured numbers are native. | **SRI runs natively on Windows.** No WSL2 in the hot path. |
| WSL2 GPU | CUDA works through the paravirtualized GPU driver, but VRAM is shared with the Windows desktop (WDDM). | Python sidecars only (CLM's vLLM encoder, TimesFM if needed, Colibrì baseline). Their VRAM is counted through the live `cuMemGetInfo` budget. |
| WSL2 memory | The WSL2 VM can take a large share of host RAM by default, which would collide with SRI's 11,479 MiB ceiling. | `sri doctor` checks `.wslconfig`. When a WSL2 sidecar is enabled, SRI requires `memory=` and subtracts it from `ram_free` (D.3). |
| WSL2 disk | Model files on the ext4 VHDX or on `/mnt/c` pass through virtualization layers, so direct-I/O numbers do not carry over. | Never stream experts from WSL2. |
| Native Linux | Would need an `io_uring` `StorageBackend` (§3.9). | Out of scope until after P8. CPU fallback uses `std::fs`. |

### D.9 Benchmark additions to §5

| Metric | Definition | Target / gate | Phase |
|---|---|---|---|
| Cold vs. warm TTFT/TPOT | As in §5.2. Cold also means an **empty HOT/WARM, no KV hibernate, no prefix hit**. | §5.3 rows | P1+ |
| NVMe bytes/token | `cold_bytes / generated_tokens`. Also reported for an AirLLM-style layer-granular replay of the same trace (computed from router logs, not run). | ≥ 100× below layer-granular | P4 |
| Expert hit rate / thrash rate | HOT, WARM and COLD hit fractions per expert-use. Thrash as defined in D.2. | Thrash < 5% | P4 |
| Prefetch precision / recall | §5.2 definition | P ≥ 0.60 while active, R reported | P4 |
| Domain-switch miss burst | Cold misses in the 64 tokens after a JS-detected switch | ≥ 30% below W-TinyLFU only | P4/P8 |
| Exact prefix KV hit rate | Reused blocks / prompt blocks on the agent replay suite | Report. 0 false reuse (cosine-trap test). | P3/P6 |
| KV hibernate restore | NVMe restore time vs. re-prefill for a 4K session | Restore ≤ 0.1× re-prefill. Restored greedy tokens identical. | P3 |
| Triage quality | Needle 3 vs. logistic vs. Qwen3-0.6B: accuracy, ECE, tool-call exact-match, p50 latency | D.3 kill tests | P5 |
| Loop quality delta | pass@1 after − before, per second and per NVMe GB | ≥ +5 points at ≤ 3 passes on the code set | P5/P7 |
| TimesFM deviation accuracy | MASE, interval coverage, spike recall/precision | D.6 kill | P8 |
| Greedy / reference correctness | Mode E: token-ID equality vs. llama.cpp on the same GGUF, plus top-1 and Δppl vs. the HF bf16 oracle (§5.1). Mode A: §5.3 lossy gate. Long-context KV split: max \|Δlogit\| ≤ 1e-2 vs. unsplit. | 3/3 prompts | All |

### D.10 New kill criteria and the CLM option

| ID | Item | Kill when | Fallback |
|---|---|---|---|
| K-D1 | Exact-prefix KV | Any false reuse in the cosine-trap test | Disable cross-session reuse; in-session only |
| K-D2 | KV hibernate | Restore ≥ 0.5× re-prefill, or a token mismatch after restore | Re-prefill |
| K-D3 | Residency transition policy (D.2) | Thrash rate is not lower than plain W-TinyLFU on the agent replay | Plain W-TinyLFU + pin sets |
| K-D4 | Needle 3 front | D.3 kill tests fail | P5 logistic classifier |
| K-D5 | `gguf-inplace` layout | < 0.7× TEFQ tok/s | TEFQ with `--keep-source=false` |
| K-D6 | TimesFM slow level | D.6 kill | Fast EWMA/CUSUM level only |
| K-D7 | CLM ranking (P7, experimental) | Top-8 tool recall < 95%, or best-of-N pass@1 not above a single attempt | Needle only |

**CLM (Contrastive-LM, Apache-2.0).** CLM is a **scorer**, not a generator: 20M-parameter state and action heads on a frozen **Qwen3-8B** encoder. Uses in SRI:
- Rank ~1,000 connector tools down to the top 8 for Needle (works around Needle's 8K context).
- Best-of-N patch or command selection in the P7 agent. Deterministic verifiers still decide.
- A confidence signal that feeds D.5.

**The 8 GB problem.** The Qwen3-8B encoder (≈ 5 GB at Q4) cannot share the GPU with Tier 2, and vLLM is WSL2-only on Windows. Order of attempts:
1. Qwen3-8B through llama.cpp embedding mode (last-token pooling), on CPU or while Tier 2 is idle. Kill if rank agreement with the vLLM reference is < 95%.
2. Retrain CLM-style heads on Needle 3 embeddings (≈ 50 MB scorer on CPU) using SRI's verified agent traces.
3. Heads on Qwen3-30B-A3B's final hidden state, which prefill already produces.

**Unrelated name.** The "Jev" baseline in CLM's README is an unrelated model, not this project.

### D.11 Placement in the phases and schedule effect

| Item | Phase | Added effort |
|---|---|---|
| AVX-VNNI probe, WSL2 `.wslconfig` check, fast EWMA/CUSUM detectors | P2 | +0.5 week |
| Exact-prefix KV fix (`prefix_kv.rs`), KV hibernate, prompt layout order | P3 | +1 week |
| Residency transition policy (D.2), `gguf-inplace` + `--keep-source` | P4 | +1.5 weeks |
| Needle 3 sidecar + cascade + `PlacementPlan`, refinement loop contract | P5 | +1.5 weeks |
| Long-context KV split. MFlashKV-style sparse KV streaming (only with a DSA/MSA model, stretch). | P6 | +1 week (+2 stretch) |
| CLM experiment, `PointTarget`, Gmail `EmailTriage`, consent token + egress test | P7 | +1–2 weeks |
| TimesFM slow level gates, Needle sleep fine-tune | P8 | +0.5 week |

**Schedule:**
- The previous total was ≈ 25–32 weeks. This appendix adds ≈ 7–8 weeks (plus a 2-week stretch), giving **≈ 32–40 weeks**.
- P0 and P1.0 are already done (≈ 0.9 weeks), so **≈ 31–39 weeks remain**.
- Every added item has a kill test in D.10, so the upper bound shrinks as experiments fail fast.

**Sources (read 2026-12-11):**
- MFlashKV: [StorageReview](https://www.storagereview.com/news/minimax-mflashkv-open-source-kv-cache-nvme-ssd), [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/minimax-moves-a-2-74t-models-kv-cache-to-ssds/).
- AirLLM: [github.com/lyogavin/airllm](https://github.com/lyogavin/airllm).
- Needle 3: [HF card](https://huggingface.co/Cactus-Compute/needle3), [Better Stack guide](https://betterstack.com/community/guides/ai/needle3-edge/).
- CLM: [github.com/Contrastive-LM/CLM](https://github.com/Contrastive-LM/CLM).
- TimesFM, Science One and the Sleep Framework: see Appendix C.

---

## Appendix E: Maya and Neelvaak: Affective Routing Layer (Bhav, Indra, Varuna, Neel, Vak)

> The product timeline and the Bhav-center rules (B-1 to B-5), plus Context Scope (per-model minimum context and the developer graph scope), are in [MAYA_ROADMAP.md](MAYA_ROADMAP.md). Where the two differ, MAYA_ROADMAP.md wins for product scope and order.

This appendix maps the user's product specification "MAYA & NEELVAAK" (2026-12-12) onto the SRI engine. It keeps the user's decisions:
- Krishna is dropped; only Bhav remains.
- Kundali is removed for now.
- Neelvaak = Neel + Vak.
- Options are always shown to the user, with Varuna preferred.
- Low-stakes tasks default to Varuna and offer Indra's result on request.
- Neel branch weights grow when the organization actually makes that decision.

### E.0 Naming

| Name | What it is | Where it runs | Code home |
|---|---|---|---|
| **Maya** | The user-facing product: installer, app, voice agent, connectors. The new public name for SRI / `baseairouting`. | The user's laptop | The crate stays `sri`. "SRI" becomes the internal engine codename, so no second code rename. |
| **Bhav** | Affective state and longitudinal emotional mental model of one user | Laptop, on-device only | `src/maya/bhav.rs` (new) |
| **Indra** | Tactical, impulsive router: the best next step for the user's **current** state (greedy) | Laptop | `src/maya/indra.rs` (new) |
| **Varuna** | Strategic, greater-good router: the best path toward the user's **final goal** | Laptop | `src/maya/varuna.rs` (new) |
| **Neelvaak** | Organizational routing product = Neel + Vak | Server, multi-tenant (separate product) | New service, after Maya v1 |
| **Neel** | Graph of the emotional models of an organization's key decision-makers, with conflict branches per problem | Server | Neelvaak |
| **Vak** | Logical ML model of what the company does and should do (constraints, objectives, outcomes) | Server | Neelvaak |
| **Model Pool** | Local models (Tier 1/2) plus frontier APIs (Claude, GPT, DeepSeek, …), each with a measured affect profile `E_llm` | Profiles are published by the server and matched on the laptop (E.5) | `src/maya/match.rs` (new) |

### E.1 Rule 1: the API boundary and session flags

The user's first rule is: "do not pass the whole tool to Maya; use an API and flag the user."

| Rule | Implementation |
|---|---|
| Never expose full tool schemas or raw routing weights to the client or model | The tool registry lives inside the SRI daemon. Per turn, the model sees **only the top-k tools** chosen by Tier 1A (Needle 3, optionally CLM ranking, D.3/D.10), as minimal stubs `{handle, name, arg_schema}`. The model calls an **opaque handle**; the daemon resolves and executes it. Raw Bhav vectors, Indra/Varuna scores and `E_llm` internals never cross the client API. The UI gets sanitized summaries only (E.6). |
| Only sanitized state and task payloads cross the gateway | `GatewayPayload` (below) is the only type that can leave the laptop. It is built by an allowlist serializer, never by dumping internal structs. |
| Flag immediately on violations | `SessionFlag` raised by the daemon. Severity ladder: **low** = log; **medium** = the next tool call needs user reconfirmation; **high** = tool execution frozen, user notified, evidence recorded (C.4). In Neelvaak, flags also reach the tenant admin audit log. |

**What raises a flag:**
- A call to a handle that was not offered this turn (`UnauthorizedToolCall`).
- A tool argument that fails its schema.
- Prompt-injection markers inside tool output or email content that attempt tool calls.
- `AnomalousDrift`: Bhav's fast state jumps by more than 4σ while the routing pattern also changes (possible account takeover or injection).
- Egress attempted without a consent token (I-2).

```rust
struct ToolStub      { handle: u64 /* per-turn random */, name: String, arg_schema: JsonSchema }
struct GatewayPayload{ task: String, persona_prompt: Option<String> /* E.5, user-approved */, model_id: ModelId, consent: ConsentToken }
enum   FlagKind      { PolicyViolation, AnomalousDrift, UnauthorizedToolCall, SchemaViolation, PromptInjection, EgressWithoutConsent }
struct SessionFlag   { kind: FlagKind, severity: Severity, turn_id: u64, evidence: EvidenceId, action_taken: FlagAction }
```

### E.2 Bhav: affect decomposition and the emotional model

**Inputs:** the same input the user gives Maya (text, plus voice prosody only if enabled, see E.7) and the local interaction history.

**One shared vector space.** Three frameworks are combined in a single vector, so every component (Indra, Varuna, `E_llm` matching, Neel) compares like with like:

| Layer | Dimensions | How it is computed | Reliability |
|---|---|---|---|
| **Plutchik base** (canonical) | 8 primaries: joy, trust, fear, surprise, sadness, disgust, anger, anticipation. Intensity 0–1 per petal (e.g. annoyance → anger → rage = low → mid → high, as on the wheel). | Text classifier head (below) | Measured (E.8) |
| **Ekman projection** | 6: anger, disgust, fear, happiness (= joy), sadness, surprise | Fixed projection of the Plutchik base (trust and anticipation have no Ekman label) | Same as base |
| **Plutchik dyads** | love = joy+trust, submission = trust+fear, awe = fear+surprise, disapproval = surprise+sadness, remorse = sadness+disgust, contempt = disgust+anger, aggressiveness = anger+anticipation, optimism = anticipation+joy | Geometric mean of the two primaries | Derived |
| **Panksepp drives** (motive layer) | 7: SEEKING, RAGE, FEAR, LUST, CARE, PANIC/GRIEF, PLAY | Second head over affect plus **task context** (goal pursuit → SEEKING; protecting/affection → CARE; humor → PLAY; loss/separation → PANIC/GRIEF) | **Hypothesis-level.** No public text dataset labels Panksepp drives, so this head is trained on Maya's own opt-in confirmations (E.8). |

The user's example "love = affection 40%, lust 30%, protecting 30%" is a **motive composition**. It is expressed as normalized Panksepp weights (CARE, LUST, CARE-protective) on top of the dyad *love*.

**Sensitive-dimension handling:**
- LUST is inferred only from explicit user content.
- It is never shown by default.
- It is never included in any gateway payload or persona prompt.

**Classifier (cheap, on-device):**
- Linear and small MLP heads over embeddings Maya already computes: Needle 3 embeddings (D.3), falling back to Tier-1B mean-pooled hidden state. Runs on CPU, ≤ 5 ms per turn.
- Pre-training data: **GoEmotions** (Google; 58k Reddit comments, 27 emotions + neutral), mapped to Plutchik. The authors also publish an Ekman grouping. Verify the dataset license before shipping.
- Reported baseline in the GoEmotions paper: BERT macro-F1 ≈ 0.46 on 28 classes, ≈ 0.64 on the Ekman grouping. That ceiling should set expectations: **text emotion inference is noisy**, so Bhav's outputs are probabilistic and carry `confidence`.

**Two outputs per turn:**
1. **Task motive `m_t`.** The affect and motive vector for this task, plus the evidence spans that drove it.
2. **Emotional model `E_u`.** The whole person, updated every turn.
   - **Fast state (mood):** half-life ≈ 3 turns or 10 minutes.
   - **Slow trait (nature):** half-life ≈ 30 days.
   - Per-dimension Kalman-style update with uncertainty and **volatility** (how fast each dimension changes for *this* user).
   - CUSUM shift detection emits `MoodShift` events, satisfying "track fast changes".
   - Kept per context (work / personal), because the same person differs across contexts.

```rust
struct AffectVector  { plutchik: [f32; 8], ekman: [f32; 6], dyads: [f32; 8], panksepp: [f32; 7], confidence: f32 }
struct TaskMotive    { turn_id: u64, affect: AffectVector, evidence_spans: Vec<Range<u32>>, source: AffectSource /*Text|Prosody*/ }
struct EmotionalModel{ context: Ctx, mood: AffectVector, trait_: AffectVector, volatility: [f32; 8], n_obs: u32, updated_at: u64 }
```

**Storage:** `~/.maya/bhav/` is encrypted with DPAPI and never synced. The user can view, pause, reset or delete it at any time (E.6).

### E.3 Indra and Varuna: two routers, one plan format

| | **Indra** (tactical) | **Varuna** (strategic) |
|---|---|---|
| Objective | Greedy: `argmax_a U_now(a \| m_t, task)`: what fits the user's **current** state best, fastest | `argmax_path E[Σ γ^k · progress(goal)]` subject to constraints: what serves the **final goal / greater good** |
| Main affect input | `m_t` and **mood** | **Trait** `E_u`, with mood used only as a constraint (e.g. frustrated → shorter steps) |
| Goal input | Current task only | Goal Registry: user-declared goals, stored locally, editable |
| Model choice intent (E.5) | **Mirror**: a model whose profile is closest to the user's current state | **Complement**: the profile that best serves the goal (an angry user drafting to a client gets a calm, high-trust profile) |
| Typical output | "Reply now, firmly" | "Draft now, review in 10 minutes, send after the meeting" |

**Compute budget on the laptop:** both routers produce **plans**, not full answers, through Tier 1B (short structured JSON, `PdaGrammarMasker`). Only the path the user selects runs on Tier 2 or an external model. Two plans are cheap; two full executions would not be.

```rust
struct RoutePlan    { router: Router /*Indra|Varuna*/, steps: Vec<PlanStep>, model: ModelId, est_latency_ms: u32,
                      est_cost: Cost, rationale: String /* user-visible, sanitized */ }
struct OptionSet    { stakes: Stakes, varuna: RoutePlan, indra: RoutePlan, default: Router, shown: ShowMode }
```

**Presentation rules (from the spec and the user's answers):**

| Situation | Behavior |
|---|---|
| **Low stakes** | Varuna runs by default. One line offers Indra: "Want the quick version instead?" |
| **High stakes or emotionally charged** | Nothing executes. Both options are shown, **Varuna marked recommended**. |
| User explicitly asks for Indra | Indra runs. Varuna is noted in one line. |

**Stakes classifier (rules first, learned later):** high when the action is any of:
- Irreversible: send, delete, pay, publish, merge.
- Addressed to external recipients.
- Legal, medical or financial in content.
- Taken while `anger` or `fear` intensity ≥ 0.6 (an "emotionally charged" state).

**Preference learning:**
- A contextual model `P(user picks Indra | stakes, affect, task)` learns from choices and from **regret signals**: undo, edit-after-send, re-ask.
- It may reorder or emphasize the options, but blending is capped at λ ≤ 0.5. **Varuna stays the recommended default** however often the user picks Indra, as the spec requires.

### E.4 Maya end-to-end flow (single user)

```
user input (text / voice) ──► Tier 0/1A triage (Needle 3)  ──► Bhav: m_t, E_u update, MoodShift?
                                                              │
                         Goal Registry ──► Varuna plan ◄──────┤──► Indra plan
                                              │               │
                                   Stakes classifier ──► OptionSet ──► UI (Mission Control / voice)
                                              │
                         user choice (or low-stakes default) ──► model match (E.5) ──► execute
                                              │                          local Tier 1B/2 by default;
                                              │                          external only with consent (I-2)
                         evidence ledger + regret signals ──► preference update, Bhav calibration
```

This flow runs in front of the existing SRI tiers. It never replaces exactness rules: code, numbers and tool JSON stay Mode E whatever the affect state.

### E.5 Model matching and persona calibration

**Measuring `E_llm` (precomputed, re-measured on every model version):**
- Run a fixed **probe battery** (≈ 300 prompts across chat, code review, email, conflict, planning) through every model in the pool. Local Qwen3 tiers are included, not only frontier APIs.
- Score the outputs with **Bhav's own classifier** plus style features: verbosity, formality, hedging, warmth, directness. Model profiles and user profiles then live in the same space.
- What this measures is a model's **expressed style profile**, not emotions the model "has". The roadmap names it that way to avoid overclaiming.

```rust
struct ModelAffectProfile { model_id: ModelId, version: String, affect: AffectVector, style: StyleVector,
                            probe_set_sha256: [u8; 32], measured_at: u64, signature: Ed25519Sig }
```

**Selection rule:** capability first, affect second.
1. `candidates` = models allowed by privacy (local, or external with a consent token) whose capability score for this task class is within δ of the best (from §5 benches and per-task evals).
2. Among the candidates, pick `max cosine(target_profile, E_llm)`. Indra's target is the user's current mood (mirror); Varuna's is the goal-serving profile (complement).

Affect never selects a model that is materially weaker at the task.

**Local-first resolution (spec §5 vs. invariant I-2).** The spec has the server "receive the chosen routing target" and compare profiles. That would send the user's emotional model off the laptop. Instead:
- The **server publishes** the signed `E_llm` table.
- **Maya downloads it and matches locally.**
- When the user explicitly selects an external model, only `GatewayPayload` leaves: the task, plus an optional persona prompt the user can read. **Raw affect vectors never leave the device.** This satisfies spec §1.2 (sanitized payloads) and I-2 together.

**Persona calibration ("work as if that person is doing the task"):**
- A persona prompt is built from trait `E_u`, Goal Registry context, and a **style fingerprint** learned locally from the user's own sent writing (sentence length, vocabulary, greeting and sign-off habits, formality).
- Output is drafts in the user's voice; sending anything still requires user confirmation (P7 permission gate).
- The persona never adds LUST or other sensitive dimensions.
- External provider usage policies apply to persona prompts.

### E.6 User controls (required for an emotional-model product)

- **Bhav panel:** shows the current mood and trait in plain words ("you seem rushed today"), with confidence. One click each to correct, pause or delete.
- **"Did I read this right?"** An opt-in, occasional 1-tap confirmation. This is the only training signal for the Panksepp head and the main calibration signal for the others.
- **Goal Registry editor** for Varuna's goals.
- **Export and delete everything** under `~/.maya/`.
- **Pause:** pausing puts Bhav in Neutral mode. Bhav still emits a neutral state with reliability 0, so the pipeline shape never changes (MAYA_ROADMAP.md rule B-4). Delete wipes stored history.

### E.7 Voice prosody and legal constraints

**Voice prosody (tone, pitch, energy) as a Bhav input:**
- Personal use only.
- Off by default.
- Opt-in per device.
- Computed on-device from the existing Whisper audio ring.

**EU AI Act Article 5(1)(f)** (applies since 2025-02-02) prohibits AI systems that infer emotions of people **in the workplace and in education institutions**, with narrow medical and safety exceptions. The Commission's (non-binding) guidelines name webcam and voice emotion tracking of employees as examples. Whether **text-only** inference falls inside the prohibition is not settled by the sources read. **Get legal review before any EU sale of Neelvaak**, or before Maya runs in an employer-managed setting.

**Design consequences:**
- Maya in "work profile" disables prosody.
- Neelvaak never ingests voice or camera affect.
- Neel is built from consented, self-reviewed profiles plus observed decisions (E.9), not covert monitoring.
- Emotional profiles are personal data under GDPR and India's DPDP Act 2023: explicit consent, purpose limitation, access, correction and deletion rights.

### E.8 Maya metrics and kill criteria

| ID | Component | Metric | Kill / fallback |
|---|---|---|---|
| K-E1 | Bhav classifier | Macro-F1 on held-out GoEmotions→Plutchik ≥ the paper's Ekman-level baseline (≈ 0.64). User "read right" agreement ≥ 70% over the first 50 confirmations. | Below either: `reliability` drops, so Bhav's routing weight α drops, and an improvement sprint starts. **Bhav is never removed** (MAYA_ROADMAP.md B-3). |
| K-E2 | `E_u` tracking | Next-turn mood prediction beats "same as last turn" by ≥ 10% (Brier) | Tune half-lives per user. Lower the weight of the fast state until it beats persistence. |
| K-E3 | Indra/Varuna options | Regret rate (undo / edit-after-send / re-ask) lower with Varuna-default than Indra-default on matched tasks. Users open the alternate option in ≥ 10% of high-stakes turns. | No regret gain: keep Varuna-only with a "show alternative" link |
| K-E4 | Affect-matched model choice | Blind A/B vs. capability-only selection: user preference win rate ≥ 55% at equal task success | α_match → 0 (capability-only). Bhav keeps driving stakes, planning and engine knobs. |
| K-E5 | Persona | "Sounds like me" ≥ 4/5 on 20 drafts; zero sensitive-dimension leaks in payload audits | Generic style |
| K-E6 | Boundary | 0 unexpected egress in the packet-capture suite. 100% of unauthorized handle calls flagged. | Release blocker |

### E.9 Neelvaak (organization product, server side)

**Neel graph:**
- Nodes = consenting decision-makers. Each node holds an emotional model built from that person's **own reviewed profile** (optionally their opt-in Maya trait export) and their decision history.
- Edges = influence weights `w_i`.
- No covert inference from employees' messages, voice or video (E.7).

**Vak (logical model):**
- Structured decision model over company context: objectives and KPIs, constraints, budgets, past decisions and their **measured outcomes**.
- Generates candidate solutions `S_1..S_n` for problem X, each with a logical score (expected KPI effect, cost, risk, constraint violations) and its evidence.

**Conflict branches for problem X:**
- For each candidate, `support(S_k) = Σ_i w_i · fit(E_i, S_k)`. `fit` is learned from each person's past choices.
- Branches backed by different subgroups are the **conflict branches**.

**The output that matters.** Neelvaak shows, side by side:
- what the organization is **likely** to choose (Neel's adoption probability),
- what the logic **recommends** (Vak's score),
- and an explicit flag where they **disagree**.

Options are presented. Neelvaak decides nothing (spec §4.C).

**Learning from real decisions** (the user's answer: "we observe which actual decision is made, then increase that branch's weight"). After the real decision on X:
- **Multiplicative-weights update:** `w_i ← w_i · exp(η · (fit_i(chosen) − mean_k fit_i(S_k)))`, then renormalize. The person whose preferred branch won (e.g. the founder) gains influence.
- Branch priors for similar problems update the same way.
- Outcomes measured later update **Vak** (was the choice actually good?), so Neel learns *how the org decides* and Vak learns *what works*.

```rust
struct NeelNode     { person_id: TenantScopedId, profile: EmotionalModel /* self-reviewed */, influence: f32, consent: ConsentRecord }
struct Problem      { id: Uuid, description: String, context_refs: Vec<EvidenceId> }
struct Branch       { problem: Uuid, solution: String, vak_score: f32, vak_evidence: Vec<EvidenceId>,
                      neel_support: f32, supporters: Vec<(TenantScopedId, f32)> }
struct DecisionObs  { problem: Uuid, chosen: BranchId, decided_at: u64, outcome: Option<OutcomeMetric> }
```

**Neelvaak metrics and kill criteria:**
- **K-N1:** Neel predicts held-out real decisions better than both "majority of past decisions" and "founder-only" baselines (Brier score and top-1). If not, Neelvaak ships Vak-only.
- **K-N2:** Vak's recommended branches show better measured outcomes than the chosen branches, at least on the decisions where they disagreed. If Vak shows no outcome signal after N = 30 decisions, it is advisory text only.

**Deployment:**
- Separate multi-tenant service with per-tenant encryption and audit log.
- Reuses Maya's Bhav vector space, matching (E.5) and evidence ledger (C.4).
- Never runs on, or reads from, an individual's laptop without that person's explicit export.

### E.10 Phases and schedule effect

| Phase | Scope | Depends on | Effort |
|---|---|---|---|
| **M1: Bhav** | Plutchik/Ekman/dyad heads, Panksepp head (confirmation-trained), `E_u` fast/slow filter, encrypted store, user controls (E.6) | P5 (Needle 3 / Tier 1A embeddings) | 2–3 weeks |
| **M2: Indra/Varuna** | Goal Registry, two planners on Tier 1B, stakes classifier, `OptionSet` UI, preference learning with λ cap | M1, P5 | 2–3 weeks |
| **M3: Matching + boundary** | Probe battery, `E_llm` table (local + frontier), capability-first matching, persona prompts, tool handles, `SessionFlag`, `GatewayPayload` allowlist | M2, P7 (gateway, permission gate) | 2–3 weeks |
| M4 (optional) | Voice prosody (personal profile only) | M1, P7 voice | 1–2 weeks |
| **N1–N3: Neelvaak** | Server, Neel graph, Vak, branch learning, admin and audit, legal review | Maya v1 (M3) | 10–14 weeks, separate team or track |

**Schedule:**
- **Maya layer:** M1–M3 add ≈ 6–9 weeks to the laptop roadmap, giving ≈ 38–49 weeks total, ≈ 37–48 remaining.
- **Neelvaak:** a separate product track, not on the laptop critical path.

**Sources (read 2026-12-12):**
- EU AI Act emotion-recognition prohibition: [FPF analysis](https://fpf.org/blog/red-lines-under-eu-ai-act-unpacking-the-prohibition-of-emotion-recognition-in-the-workplace-and-education-institutions/), [Wolters Kluwer](https://legalblogs.wolterskluwer.com/global-workplace-law-and-policy/the-prohibition-of-ai-emotion-recognition-technologies-in-the-workplace-under-the-ai-act/), [artificialintelligenceact.eu](https://artificialintelligenceact.eu/prohibited-ai-practices/).
- GoEmotions figures are from memory of the 2020 paper (Demszky et al.). Re-check them before quoting.

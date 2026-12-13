# SRI Implementation Plan: Phase 1 — One Engine (`TefqMoeEngine`) + `Qwen3-30B-A3B` + Exclusive Tiering

> [!NOTE]
> **Active Master Roadmap:** [`SRI_MASTER_ROADMAP.md`](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md) is the authoritative Phase 0–8 execution & verification roadmap for SRI. This document preserves the completed Phase 0, Phase 1A, and Phase 1.0 baselines plus the `DeepSeek-V4.1-Flash` Pre-Gate 1B audit record, and specifies **Phase 1 (`TefqMoeEngine` + `Qwen3-30B-A3B` + Exclusive Tiering)** 1-to-1 with [`SRI_MASTER_ROADMAP.md` lines 615–686](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md#L615-L686).

> **Current Milestone Status:** **Phase 0, Phase 1A, & Phase 1.0 COMPLETE & VERIFIED (`c5eee30`) | Phase 1 Active**  
> **Current Active Phase:** **Phase 1: One Engine (`TefqMoeEngine`) + `Qwen3-30B-A3B` + Exclusive Tiering + Pre-Gate 1B**

---

## Completed Baseline Summary (Phase 0, Phase 1A, & Phase 1.0)

- **Git Baseline (`c5eee30`):** Mechanical rebrand (`jev` → `sri`, `jev-hal` → `sri-hal`), `docs/STATUS.md` reality cleanup, and **Phase 1.0 Live WDDM-Safe Caps** (`ResolvedBudget`, `kv_bytes(...)`, probe-scaled `os_reserve_vram_bytes` / `os_reserve_ram_bytes`, `OnceLock<CudaContext>` `cuMemGetInfo` VRAM probe, and `tests/budget_resolve.rs`) are committed and verified.
- **Verified Test Count:** **165 passing tests** across `sri` lib, `sri-hal` lib, `budget_and_ap_enforcement`, `budget_resolve`, `direct_io_adversarial`, `kernels_ptx_parity`, `concurrency_stress`, `ioring_adversarial`, and `ptx_parity`, with `0` warnings and `0` non-test `.unwrap()`/`.expect()` calls.
- **Live Hardware & Gate 0 Baseline (RTX 5060 Laptop SM 12.0 + i7-14700HX + PCIe Gen5 x8 NVMe):**
  - `sri doctor`: `8,120 MiB` VRAM (`~6,577 MiB` ceiling) / `16,087 MiB` RAM (`~11,583 MiB` ceiling).
  - `OLMoE-1B-7B` (`olmoe_tefq`): **57.41–67.4 tok/s** (`DirectGPU`), **9.71 tok/s** (`Capped4TierIoRing` `--vram-cap-mb 1536 --ram-cap-mb 1024`), 3/3 greedy parity vs `llama-completion.exe`, zero Win32 Error 87.
- **Pre-Gate 1B Historical Audit (`DeepSeek-V4.1-Flash` → `Qwen3-30B-A3B` Option A Pivot):**
  - `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS` (`182.72 GB`, 50% pruned) failed Pre-Gate 1B on 3/3 greedy coding tasks (infinite thinking loops, 0 code emitted; logs preserved in [`tests/pre_gate_1b_outputs/`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task1_concurrency.txt)).
  - Human approved **Option A**: pivot Phase 1 to unpruned **`Qwen3-30B-A3B` (`qwen3moe`, `Q4_K_M`, `~18.6 GB`)** (`48` layers, `hidden_size = 2048`, `moe_intermediate_size = 768`, `128` experts, `top_k = 8`, `32` Q / `4` KV heads, `head_dim = 128`, per-head pre-RoPE `q_norm`/`k_norm`, `norm_topk_prob = true`, NeoX RoPE, `vocab_size = 151,936`).

---

## Complete Forward Roadmap (`Phase 1 → Phase 8`)

```mermaid
flowchart LR
    P10["Phase 0 + 1A + 1.0\n(COMPLETE: 165 Tests, ResolvedBudget)"] --> PG1B["Pre-Gate 1B\nDownload Qwen3-30B-A3B Q4_K_M\n3/3 Greedy Coherence + llama-bench"]
    PG1B --> P1["Phase 1 (ACTIVE):\nTefqMoeEngine + Exclusive 4-Tier Store\nQwen3-30B-A3B + Q5_K/Attn PTX + research gate"]
    P1 --> P2["Phase 2: Config, Governor & Orchestrator\n~/.sri/config.toml, ThresholdGovernor, SlotOrchestrator"]
    P2 --> P3["Phase 3: Real Daemon & UI\nTefqMoeEngine on /v1/* + Mission Control UI"]
    P3 --> P4["Phase 4: Prefetch, Rescue & Batch-Union\nLookahead + W-TinyLFU + P-Core AVX2 Rescue"]
    P4 --> P5["Phase 5: Triage, Speculative & Guards\nTier-0/1A/1B + N-Gram/Drafter + Keyframes"]
    P5 --> P6["Phase 6: Context, Prefix & Hybrid Arch\nPaged Radix KV, KIVI, MLA, DeltaNet"]
    P6 --> P7["Phase 7: Sensory, Tools & Sandbox\nWhisper + UIA + PermissionGate + Job Object"]
    P7 --> P8["Phase 8: Wake/Sleep Consolidation\nDomain Pins, Router MLP, Relayout"]
```

---

## Current Active Phase — Phase 1: One Engine (`TefqMoeEngine`) + `Qwen3-30B-A3B` + Exclusive Tiering

**Goal:** Consolidate SRI onto one clean, modular, cycle-free streaming engine (`TefqMoeEngine` in [`src/tefq_engine.rs`](file:///c:/onep/new/baseairouting/src/tefq_engine.rs) + [`src/tefq_store.rs`](file:///c:/onep/new/baseairouting/src/tefq_store.rs) + [`src/gpu_runtime.rs`](file:///c:/onep/new/baseairouting/src/gpu_runtime.rs) + [`src/quant.rs`](file:///c:/onep/new/baseairouting/src/quant.rs)), eliminate tiering coverage losses via **exclusive tiering with async D2H demotion** and $O(\log n)$ LRU, eliminate per-layer CPU-GPU attention/norm sync stalls via GPU PTX kernels, generalize GGUF conversion/inspection/inference to **`Qwen3-30B-A3B` (`qwen3moe`, `Q4_K_M`)** while preserving 100% `OLMoE-1B-7B` parity/throughput, and gate research/lab modules behind `--features research`.

**Out of Scope (Deferred to Phase 2+):** Prefetch and lookahead (`P4`), CPU AVX2 rescue integration (`P4`), speculative decoding (`P5`), KIVI (`P6`), MLA (`P6`), DeltaNet (`P6`), HTTP/MCP daemon `TefqMoeEngine` wiring (`P3`), TOML config / `HardwareGovernor` / `ModelOrchestrator` (`P2`).

**Prerequisites:**
1. Phase 0, Phase 1A, and Phase 1.0 complete (`c5eee30`, 165 tests green).
2. **Pre-Gate 1B passes** before real `Qwen3-30B-A3B` parity/throughput testing: `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` `Q4_K_M` (`~18.6 GB`) downloaded into `C:\onep\models\qwen3-30b-a3b\` and verified coherent (`0` infinite loops on 3/3 greedy coding tasks with `llama-cli.exe` + `llama-bench.exe` baseline captured).
   > **Parallel Preparation Note:** Rust refactoring, store, quant, PTX kernel, unit tests, `tests/tefq_store_tiering.rs`, and `OLMoE` regression parity (`Task 1.1`–`Task 1.5` + unit/PTX/tiering/OLMoE checks in `Task 1.6`) can be implemented and verified **alongside or ahead of** the `Qwen3-30B-A3B` GGUF download; real `Qwen3` parity (`tests/fixtures/qwen3_greedy_ref.json`, `SRI_REQUIRE_MODELS=1 cargo test --release --test tefq_engine_parity`, `sri convert` & `sri generate` on `qwen3_30b_tefq`) executes once Pre-Gate 1B passes.

### Architecture & Module Dependency DAG (Zero Cycles)

```mermaid
flowchart TD
    HAL["crates/sri-hal\nModelSpec{head_dim, norm_topk_prob}, ModelAdapter\n(ComputeBackend deleted)"]
    QUANT["src/quant.rs [NEW]\nF16/BF16/Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ2/IQ3\n(pure move from sparse.rs + Q5_K + GGML Q8_0)"]
    PTX["src/kernels.ptx + src/gpu_runtime.rs [NEW]\nTefqGpuRuntime (from cuda_sparse::OlmoeGpuRuntime)\n+ q5k_warp, q8_0_ggml_warp, rms_norm_warp, rope_neox, attn_decode_gqa"]
    KVC["src/kv_cache.rs\nLayerKvCache (moved from model.rs)\n+ KiviBlock, MlaAttentionEngine"]
    CONV["src/convert.rs + src/inspect.rs\nGgufKvValue::I32Array, qwen3moe fields, u64 offsets\nGgufMoeAdapter: ModelAdapter, sha256_digest"]
    STORE["src/tefq_store.rs [NEW]\nColdIoRingReader, ExpertCatalogEntry, CachedExpert\nFourTierExpertStore (Exclusive + Async D2H + O(log n) LRU + shrink_to)"]
    ENG["src/tefq_engine.rs [MOVED from olmoe.rs]\nTefqMoeEngine, apply_pre_rope_qk_norm\nnorm_topk_prob, Qwen2 BPE + token_types, GPU attn/norm"]
    CLI["src/main.rs + Cargo.toml\n[features] research = []\ngenerate (--prompt-file, StoreStats, TEFQ MoE banner)\nsri lab * gated"]
    LAB["Research/Oracle Modules\n#[cfg(any(test, feature = 'research'))]\nmodel, bsm::BsmEngine, import, sparse, cuda_sparse, bench, server, sweep"]

    HAL --> CONV
    HAL --> STORE
    HAL --> ENG
    QUANT --> CONV
    QUANT --> KVC
    QUANT --> ENG
    PTX --> STORE
    PTX --> ENG
    KVC --> ENG
    CONV --> STORE
    CONV --> ENG
    STORE --> ENG
    ENG --> CLI
    KVC --> LAB
    QUANT --> LAB
    HAL --> LAB
```

---

### User Review Required (Start Gate Decisions & Technical Calibrations)

> [!IMPORTANT]
> **1. Pre-Gate 1B Checkpoint & Execution Sequencing (`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` `Q4_K_M`)**
> Real `Qwen3-30B-A3B` parity and streaming throughput testing are gated on downloading `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`) into `C:\onep\models\qwen3-30b-a3b\` and verifying 3/3 coherent greedy outputs (`--temp 0.0`) with `C:\onep\tools\llama\llama-cli.exe` plus `llama-bench.exe` baselines. Code tasks `1.1`–`1.5` and all unit / PTX / synthetic tiering / `OLMoE` regression gates have no dependency on the Qwen3 download and can proceed immediately.

> [!IMPORTANT]
> **2. GGML `Q8_0` (`34` B/32) vs. Legacy `BlockQ8_0` (`36` B/32) in [`src/quant.rs`](file:///c:/onep/new/baseairouting/src/quant.rs) & [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx)**
> Inspection of [`src/sparse.rs:324`](file:///c:/onep/new/baseairouting/src/sparse.rs#L324) and [`src/kernels.ptx:94`](file:///c:/onep/new/baseairouting/src/kernels.ptx#L94) confirms that the legacy `BlockQ8_0` struct and `matvec_q8_0` kernel use **`36` bytes per `32` weights** (`f32` scale + `32 x i8`) for `jev-q8-moe-v3`, whereas standard GGUF `Q8_0` (`convert.rs:586`) uses **`34` bytes per `32` weights** (`f16` scale + `32 x i8`). `Q4_K_M` GGUFs commonly use GGML `Q8_0`, `Q6_K`, or `Q5_K` on `token_embd.weight` / `attn_v.weight` / `output.weight`.
> - **Plan Contract:** Keep legacy 36-byte `BlockQ8_0`/`MappedQ8Matrix`/`quantize_q8_0` intact for `research` compatibility, and add explicit 34-byte GGML `Q8_0` helpers (`dequantize_ggml_q8_0_slice`, `matvec_ggml_q8_0_cpu`, and PTX `matvec_q8_0_ggml_warp`) alongside exact GGML `Q5_K` (`176` B/256), `F16`, and `BF16` support in `TefqMoeEngine`.

> [!IMPORTANT]
> **3. Fixing `inspect.rs` GGUF Stream Desynchronization & Type ID Table**
> Reading [`src/inspect.rs:289-475`](file:///c:/onep/new/baseairouting/src/inspect.rs#L289-L475) revealed three latent bugs that would silently break `sri inspect` on `Qwen3-30B-A3B` (`151,936`-token vocab):
> 1. `read_gguf_value` (`L427`) truncates array reads to `.min(1024)` **without skipping the remaining array elements in the stream**, corrupting all subsequent KV keys and tensor headers whenever `tokenizer.ggml.tokens` exceeds `1024` entries.
> 2. `gguf_type_to_string` (`L461, L472`) mis-maps ID `7` (`Q5_1`, not `Q8_0`), ID `8` (`Q8_0`, not `Q8_1`), omits ID `13` (`Q5_K`), and maps `28` instead of `30` to `BF16`.
> 3. `classify_from_gguf` (`L798, L811`) hardcodes `vocab_size = 32000` and `estimate_memory` (`L909`) hardcodes `head_dim = hidden_dim / 32`.
> - **Plan Contract:** Fix `inspect.rs` stream array skipping (recording array lengths / reading `tokens` cleanly), align `gguf_type_to_string` with `convert.rs:578-600`, add `#[serde(default)] pub head_dim: Option<usize>` on `ModelMetadata`, classify `qwen3moe`, and read `vocab_size` from `{arch}.vocab_size` or `tokenizer.ggml.tokens`.

> [!IMPORTANT]
> **4. `--features research` Gating Boundaries & TinyMoE Compatibility**
> Under `Cargo.toml` `[features] default = []`, `research = []`, gating `import`, `sparse`, `cuda_sparse`, `bench`, and `model` behind `#[cfg(any(test, feature = "research"))]` impacts downstream non-test callers unless handled cleanly:
> - `src/convert.rs` currently imports `import::sha256_digest` and `model::CausalMoEModel`: moving `sha256_digest` to `convert.rs` (re-exported by `import.rs`) removes the `convert -> import` edge; gating `convert`'s Safetensors `CausalMoEModel` branch + `profile_expert_usage` behind `#[cfg(any(test, feature = "research"))]` breaks the `convert -> model` edge while preserving GGUF conversion in all builds.
> - `src/server.rs`, `src/sweep.rs`, `src/bsm.rs::BsmEngine`, `src/triage.rs::run_triage_benchmark`, and `src/budget.rs::MemoryBudget::compute` reference `SparseModel`/`CudaSparseExecutor`/`CausalMoEModel`/`SparseManifest` until Phases 2–3 replace them; they are gated `#[cfg(any(test, feature = "research"))]` so default `cargo build` and `cargo test --workspace` compile with zero warnings, and **all 165 existing lib & integration tests remain active** under default `cargo test --workspace`.
> - **TinyMoE `generate` Contract ([`SRI_MASTER_ROADMAP.md:635`](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md#L635)):** `sri generate` dispatches `.tefq` packs unconditionally via `TefqMoeEngine`, and dispatches Safetensors `TinyMoE` (`CausalMoEModel`) under `#[cfg(feature = "research")]` (returning an explicit message directing users to `--features research` if built without `research`).

> [!IMPORTANT]
> **5. `GpuKvCache` Sizing Inside `ResolvedBudget.kv_reserve_bytes`**
> `attn_decode_gqa_f32` operates on `f32` device KV buffers. Pre-allocating full `4096` tokens in `F32` would occupy `768 MiB` for `Qwen3-30B-A3B` (`48L x 2 x 512 x 4096 x 4B`), exceeding `kv_bytes(..., F16) = 384 MiB`.
> - **Plan Contract:** Per-layer `GpuKvCache` starts at `256`-token capacity (`~48 MiB` for `Qwen3-30B-A3B`, `~64 MiB` for `OLMoE`) and grows in `2x` increments via `dtod` copy up to `context_len`, keeping active VRAM strictly under `kv_reserve_bytes` at `<= 2048` context while supporting full `4096` when VRAM allows.

---

### Open Questions

- **Q1 (Pre-Gate 1B Download Source):** Confirm downloading **`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`)** from Hugging Face into `C:\onep\models\qwen3-30b-a3b\` before executing Task 1.0 Pre-Gate 1B verification (no blocking code questions remain; Tasks 1.1–1.5 are fully specified).

---

### Global Constraints & Review Focus

#### Global Constraints
1. **Hardware Floor & Caps:** Preserve `ResolvedBudget` and `AP-01` / `AP-04` (`stage <= min(512 MiB, 0.08 * free_ram)`, `<= 256 MiB` if `free_ram <= 6 GiB`).
2. **Page-Aligned `u64` Direct-I/O:** Every `.tefq` pack offset and `base_weights.bin` offset satisfies `offset % 4096 == 0`; all file offsets and byte multiplication use `u64` (`> 4 GiB` safe); zero Win32 Error 87.
3. **Zero Alias Layer:** `TefqOlmoeEngine` → `TefqMoeEngine`, `OlmoeGpuRuntime` → `TefqGpuRuntime`, `ComputeBackend` deleted — no compatibility type aliases.
4. **Safety & Lint Purity:** Zero non-test `.unwrap()` / `.expect()`, zero `#[allow(...)]` suppressions; `cargo clippy --workspace --all-targets -- -D warnings` and `--features research` must both exit `0`.
5. **No Unapproved Scope:** No lookahead/prefetch, CPU rescue integration, speculative decoding, KIVI/MLA/DeltaNet, TOML config, or daemon rewrite in Phase 1.

#### Review Focus (Top 5 Failure Modes Pinned by Tests)
1. **`> 4 GiB` `u64` Offset Truncation / Unaligned Reads:** `experts.tefq` for `Qwen3-30B-A3B` is `~17.5 GB` (`> u32::MAX`). Pinned by a sparse-file `u64` offset round-trip test at `>= 5 GiB` in `src/convert.rs`.
2. **Per-Head vs. Full-Vector Pre-RoPE QK-Norm & `head_dim` Derivation:** `hidden_size / num_heads = 64 != 128` on `Qwen3-30B-A3B`. Pinned by `apply_pre_rope_qk_norm` shape-dispatch + mismatch-`Err` unit tests (`src/tefq_engine.rs`) and `rms_norm_f32_warp` / `rope_neox_f32` / `attn_decode_gqa_f32` PTX parity tests (`tests/kernels_ptx_parity.rs`).
3. **Top-K Softmax Renormalization & Mixed `Q4_K_M` Dtypes (`Q5_K` / `Q8_0` / `F16` / `BF16`):** Missing `norm_topk_prob` or wrong GGML `Q5_K`/`Q8_0` decoding silently diverges logits. Pinned by `norm_topk_prob` test, `Q5_K` CPU/PTX parity test, and mixed-dtype embedding lookup test.
4. **Exclusive Tiering & Async D2H Fidelity Under Eviction Churn:** Inclusive or drop-on-evict caching causes redundant NVMe reads. Pinned by `tests/tefq_store_tiering.rs`: `0` redundant cold reads when `HOT + WARM >= working set`, demoted pack byte-equal to cold pack, $O(\log n)$ LRU order, and `shrink_to` lowest-priority eviction.
5. **Qwen2 `\p{N}` Digit-Splitting Pre-Tokenizer & Control Token Registration:** Standard GPT-2 `ByteLevel` regex merges multi-digit runs (`\p{N}{1,3}`) instead of Qwen2 single-digit `\p{N}` and fragments `<|im_start|>`/`<|im_end|>`. Pinned by `I32Array` `token_type` parser test + `qwen2` pre-tokenizer vs `llama-tokenize` fixture test.

---

### Proposed Changes (Dependency-Ordered Tasks)

#### Task 1.0: Mandatory Pre-Gate 1B (`Qwen3-30B-A3B` `Q4_K_M`) & Golden Greedy Fixtures
**Files:**
- `[NEW]` [`tests/prompts/chat.txt`](file:///c:/onep/new/baseairouting/tests/prompts/chat.txt), [`tests/prompts/code.txt`](file:///c:/onep/new/baseairouting/tests/prompts/code.txt), [`tests/prompts/math.txt`](file:///c:/onep/new/baseairouting/tests/prompts/math.txt)
- `[NEW]` [`tests/fixtures/olmoe_greedy_ref.json`](file:///c:/onep/new/baseairouting/tests/fixtures/olmoe_greedy_ref.json) *(can be generated immediately from `C:\onep\models\olmoe-1b-7b\olmoe-1b-7b-0924-instruct-q4_k_m.gguf` via `llama-completion.exe`)*
- `[NEW]` [`tests/fixtures/qwen3_greedy_ref.json`](file:///c:/onep/new/baseairouting/tests/fixtures/qwen3_greedy_ref.json) *(generated after Pre-Gate 1B download)*

**Steps:**
- [ ] **Step 1:** Create canonical prompt files `tests/prompts/{chat,code,math}.txt` covering conversational explanation, coding (`binary_search` / algorithm), and arithmetic/math reasoning.
- [ ] **Step 2:** Generate `tests/fixtures/olmoe_greedy_ref.json` using `C:\onep\tools\llama\llama-tokenize.exe` and `C:\onep\tools\llama\llama-completion.exe` (`--temp 0.0 -n 64 --no-display-prompt`) on `C:\onep\models\olmoe-1b-7b\olmoe-1b-7b-0924-instruct-q4_k_m.gguf` storing `{ prompt, prompt_token_ids, greedy_token_ids }` for all 3 prompts.
- [ ] **Step 3:** Download `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`) to `C:\onep\models\qwen3-30b-a3b\`.
- [ ] **Step 4:** Run Pre-Gate 1B with `C:\onep\tools\llama\llama-cli.exe` (`-c 2048 -n 256 --temp 0.0 -ngl 12 --single-turn --no-warmup`) across the 3 coding tasks (`tests/pre_gate_1b_qwen3_outputs/task{1..3}.txt`) and confirm 3/3 coherent non-looping output; run `C:\onep\tools\llama\llama-bench.exe -p 512 -n 128 -ngl 12` baseline.
- [ ] **Step 5:** Generate `tests/fixtures/qwen3_greedy_ref.json` (`--temp 0.0 -n 32`) via `llama-completion.exe` and `llama-tokenize.exe` against the verified `Q4_K_M` GGUF.

---

#### Task 1.1: HAL `ModelSpec` / `ModelAdapter`, `inspect.rs`, `convert.rs`, & `doctor.rs`
**Files:**
- `[MODIFY]` [`crates/sri-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs)
- `[MODIFY]` [`src/inspect.rs`](file:///c:/onep/new/baseairouting/src/inspect.rs)
- `[MODIFY]` [`src/convert.rs`](file:///c:/onep/new/baseairouting/src/convert.rs)
- `[MODIFY]` [`src/doctor.rs`](file:///c:/onep/new/baseairouting/src/doctor.rs)
- `[MODIFY]` [`src/budget.rs`](file:///c:/onep/new/baseairouting/src/budget.rs), [`tests/budget_and_ap_enforcement.rs`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs), [`src/server.rs`](file:///c:/onep/new/baseairouting/src/server.rs) *(minor updates for `ModelMetadata.head_dim: Option<usize>` and `infer_kv_geometry`)*

**Interfaces & Specifications:**
1. **`crates/sri-hal/src/lib.rs`:**
   - **Delete** `pub trait ComputeBackend` (`L662-691`).
   - Extend `pub struct ModelSpec`:
     ```rust
     pub head_dim: usize,
     pub norm_topk_prob: bool,
     ```
   - Add convenience constructors `ModelSpec::olmoe_1b_7b()` and `ModelSpec::qwen3_30b_a3b()` (`head_dim: 128`, `norm_topk_prob: false` / `true`, `pre_rope_qk_norm: true`, `kv_strategy: KvStrategy::StandardGqa`, `routing_func: RoutingFunc::SoftmaxTopK`).
2. **`src/inspect.rs`:**
   - Fix `read_gguf_value` (`L421-435`): when array length `raw_len > 262_144`, skip remaining elements cleanly using a `skip_gguf_value(reader, elem_type)` helper so stream position never desynchronizes; retain full `tokenizer.ggml.tokens` (up to `262_144`) or store `tokens_len`.
   - Extend `GgufInspector::inspect_file` limits (`kv_count.min(8192)`, `tensor_count.min(16384)`).
   - Fix `gguf_type_to_string` (`L455-476`): align IDs with GGML (`6 => Q5_0`, `7 => Q5_1`, `8 => Q8_0`, `9 => Q8_1`, `13 => Q5_K`, `14 => Q6_K`, `15 => Q8_K`, `29 => IQ1_M`, `30 => BF16`) and compute block-accurate tensor byte size in `inspect_file` (`ggml_tensor_bytes` logic).
   - Add `#[serde(default)] pub head_dim: Option<usize>` to `ModelMetadata` (update literals in `inspect.rs`, `tests/budget_and_ap_enforcement.rs:35`, `src/server.rs:1434`).
   - Update `classify_from_gguf`: classify `qwen3moe` / `olmoe` / MoE / Dense, extract `head_dim = get_u64("attention.key_length").map(|n| n as usize)`, derive `vocab_size` from `get_u64("vocab_size")` or `tokenizer.ggml.tokens` array length (fallback `32000`), and detect `is_tied_embeddings`.
   - Remove `let head_dim = meta.hidden_dim / 32;` (`inspect.rs:909`); use `meta.head_dim.unwrap_or_else(|| ...)` (`hidden_dim / num_query_heads`, or `attn_k.weight` dim / `kv_heads`), and update `src/budget.rs::infer_kv_geometry` to prioritize `meta.head_dim` when `Some(d) if d > 0`.
   - Add `HfRemoteProbe::build_preset_qwen3_moe` (`48` layers, `hidden_dim = 2048`, `intermediate_dim = 768`, `vocab_size = 151936`, `128` experts, `top_k = 8`, `GQA(32, 4)`, `head_dim = Some(128)`, `context_length = 262144`).
3. **`src/convert.rs`:**
   - Move `pub fn sha256_digest(data: &[u8]) -> String` into `src/convert.rs` (removing `use crate::import::sha256_digest;`).
   - Add `GgufKvValue::I32Array(Vec<i32>)` in `read_gguf_kv_value` (`val_type == 9, elem_type == 5`) for `tokenizer.ggml.token_type`.
   - Extend `GgufArchMetadata` (`#[serde(default)]` for backwards compatibility with `olmoe_tefq/manifest.json`):
     ```rust
     #[serde(default)] pub attention_key_length: Option<usize>,
     #[serde(default)] pub attention_value_length: Option<usize>,
     #[serde(default)] pub rope_dimension_count: Option<usize>,
     #[serde(default)] pub expert_weights_norm: Option<bool>,
     #[serde(default)] pub tie_word_embeddings: bool,
     ```
   - Extend `GgufTokenizerMetadata` (`#[serde(default)]`):
     ```rust
     #[serde(default)] pub token_types: Vec<i32>,
     #[serde(default)] pub padding_token_id: Option<u32>,
     #[serde(default)] pub chat_template: Option<String>,
     ```
   - Enforce strict `u64` offset arithmetic throughout `convert_gguf_to_tefq_shards` (`header_end: u64 = stream.position()`, `data_offset = header_end.div_ceil(alignment as u64) * (alignment as u64)`, `(e as u64) * (w*_expert_bytes as u64)`).
   - Implement `sri_hal::ModelAdapter` on `pub struct GgufMoeAdapter;` (`inspect_dir` + `stream_convert_to_tefq`, plus `pub fn spec_from_manifest(m: &StreamingManifest) -> ModelSpec`).
   - Gate `CausalMoEModel` Safetensors branch in `convert_model_to_tefq_shards` and `profile_expert_usage` behind `#[cfg(any(test, feature = "research"))]`; update quant imports to `crate::quant`.
   - Add unit tests in `src/convert.rs`: `test_gguf_i32_array_token_type_parse` and `test_u64_offset_roundtrip_above_4gib` (using a sparse file at offset `5 * 1024^3` via `DirectIoStreamReader`).
4. **`src/doctor.rs` & `src/main.rs` (`phase0`):**
   - Remove hardcoded `default_shard` (`C:\onep\models\deepseek-v4.1-flash\...`) in `run_phase0_cli` (`src/doctor.rs:585`). Return `Err("Missing required --shard <path> argument for phase0".into())` when `shard_override` is `None`. Update `src/main.rs:756-766` to parse `--shard <path>` / `--shard=<path>`.

---

#### Task 1.2: Quantization Module (`src/quant.rs`) & PTX/GPU Runtime (`src/kernels.ptx`, `src/gpu_runtime.rs`)
**Files:**
- `[NEW]` [`src/quant.rs`](file:///c:/onep/new/baseairouting/src/quant.rs)
- `[MODIFY]` [`src/sparse.rs`](file:///c:/onep/new/baseairouting/src/sparse.rs) *(remove moved pure quant types/functions and pure quant tests; import them from `crate::quant`)*
- `[MODIFY]` [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx)
- `[NEW]` [`src/gpu_runtime.rs`](file:///c:/onep/new/baseairouting/src/gpu_runtime.rs)
- `[MODIFY]` [`src/cuda_sparse.rs`](file:///c:/onep/new/baseairouting/src/cuda_sparse.rs) *(remove `OlmoeGpuRuntime` lines 1315-1508; retain `CudaSparseExecutor` + `FusedSwigluOlmoeArgs`? Wait: move `FusedSwigluOlmoeArgs` -> `FusedSwigluArgs` in `gpu_runtime.rs`)*
- `[MODIFY]` [`src/speculative.rs`](file:///c:/onep/new/baseairouting/src/speculative.rs) *(import quant helpers from `crate::quant` instead of `crate::sparse`)*

**Interfaces & Specifications:**
1. **`src/quant.rs` (Pure Move + GGML `Q5_K` + GGML `Q8_0` + `F16`/`BF16`):**
   - Pure move from `src/sparse.rs`: `Q8_BLOCK_SIZE`, `Q4_BLOCK_SIZE`, `QK_K`, `K_SCALE_SIZE`, `Q6_K_BLOCK_SIZE`, `IQ2_XXS_BLOCK_SIZE`, `IQ3_S_BLOCK_SIZE`, `f32_to_f16`, `f16_to_f32`, `butterfly_reduce_32`, `BlockQ8_0` (`36 B/32`), `MappedMatrix`, `MappedQ8Matrix`, `quantize_q8_0`, `BlockQ4_0`, `MappedQ4Matrix`, `dequantize_q4_0_slice`, `quantize_q4_0`, `pack_q4k_scales`, `unpack_q4k_scales`, `BlockQ4_K`, `MappedQ4KMatrix`, `quantize_q4_k_slice`, `dequantize_q4_k_slice`, `matvec_q4_k_cpu`, `get_iq2_codebook`, `BlockIQ2_XXS`, `MappedIQ2Matrix`, `quantize_iq2_xxs_slice`, `dequantize_iq2_xxs_slice`, `BlockIQ3_S`, `MappedIQ3Matrix`, `quantize_iq3_s_slice`, `dequantize_iq3_s_slice`, `BlockQ6_K`, `quantize_q6_k_slice`, `dequantize_q6_k_slice`, `matvec_q6_k_cpu`, `write_matrix`, `write_q8_matrix`, `write_q4_matrix`, plus the 8 pure quant tests (`L3957-4040`, `L4197-4286`).
   - Add exact GGML `block_q5_K` (`176 B / 256` weights: `d: f16`, `dmin: f16`, `scales[12]`, `qh[32]`, `qs[128]`):
     ```rust
     pub const Q5_K_BLOCK_BYTES: usize = 176;
     pub fn dequantize_q5_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_q5_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     pub fn quantize_q5_k_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> // for parity tests
     ```
     (Using `unpack_q4k_scales(&scales)` and high-bit masks `u1 = 1 << (2*chunk)`, `u2 = 2 << (2*chunk)` per `qh[l]` matching GGML `dequantize_row_q5_K` bit-for-bit.)
   - Add exact GGML `Q8_0` (`34 B / 32`: `f16` scale + `32 x i8`), `F16`, and `BF16` slice/matvec helpers:
     ```rust
     pub fn dequantize_ggml_q8_0_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_ggml_q8_0_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     pub fn dequantize_f16_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_f16_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     pub fn dequantize_bf16_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_bf16_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     ```
2. **`src/kernels.ptx` (5 New Entries):**
   - `matvec_q5_k_ggml_warp(out_ptr, weights_ptr, input_ptr, rows, cols)`: 32-lane warp per row (`8` warps / 256-thread CTA), reading `176`-byte `block_q5_K` (`d` at `+0`, `dmin` at `+2`, `scales` at `+4`, `qh` at `+16`, `qs` at `+48`), 5-stage `shfl.sync.down` reduction.
   - `matvec_q8_0_ggml_warp(out_ptr, weights_ptr, input_ptr, rows, cols)`: 32-lane warp per row (`8` warps / 256-thread CTA), reading `34`-byte GGML `block_q8_0` (`f16` `d` at `+0`, `32 x i8` at `+2`), 5-stage `shfl.sync.down` reduction.
   - `rms_norm_f32_warp(out_ptr, x_ptr, weight_ptr, num_vecs, vec_dim, eps)`: 1 warp (32 lanes) per vector (`(1, hidden_dim)` for full-vector or `(num_heads, head_dim)` for per-head QK-norm); in-place safe (`out_ptr == x_ptr`); uses `sqrt.rn.f32` + `div.rn.f32` for `< 1e-6` accuracy.
   - `rope_neox_f32(vec_ptr, num_heads, head_dim, pos, rope_theta)`: NeoX split-half RoPE `(i, i + head_dim/2)` in-place across all `num_heads` (`(pos * rope_theta^(-2*i/head_dim))` via `lg2`/`ex2` and `sin`/`cos`).
   - `attn_decode_gqa_f32(out_ptr, q_ptr, k_cache_ptr, v_cache_ptr, num_heads, num_kv_heads, head_dim, seq_len, stride_tokens, scale)`: **one warp (32 lanes) per Q head** (`block_dim = (32, 1, 1)`, `grid_dim = (num_heads, 1, 1)`, `shared_mem_bytes = head_dim * 4`), single-pass online Flash-Decoding softmax over `t = 0..seq_len` mapping `kv_head = head / (num_heads / num_kv_heads)` with zero `seq_len` buffer limit.
   - *(Optional small helper if an expert uses mixed `Q5_K`/`Q6_K` gate/up)*: `silu_mul_f32_inplace(gate_ptr, up_ptr, len)` (`gate[i] = silu(gate[i]) * up[i]`) and `copy_f32_at_row(dst_table_ptr, row_idx, src_vec_ptr, row_elems)` for zero-CPU-bounce KV cache append!
3. **`src/gpu_runtime.rs` (`TefqGpuRuntime`):**
   - Pure move of `OlmoeGpuRuntime` -> `TefqGpuRuntime` and `FusedSwigluOlmoeArgs` -> `FusedSwigluArgs` (supporting `CudaView<u8>` slices inside a single contiguous `pack_gpu: CudaSlice<u8>` as well as standalone `CudaSlice<u8>`!).
   - Add cached `CudaFunction` handles and safe launch methods: `matvec_q5_k_into`, `matvec_q8_0_ggml_into`, `matvec_f32_into` (using existing `matvec` entry with `relu = 0`), `rms_norm_f32_into`, `rope_neox_f32_inplace`, `attn_decode_gqa_f32_into`, `silu_mul_f32_inplace`, `copy_f32_row_at`, plus **single contiguous H2D upload** (`upload_u8`) and **async D2H helper** (`download_u8_async_into_vec` using a bounded pinned bounce buffer + CUDA stream event sync on `transfer` stream, zero `compute` stall).

---

#### Task 1.3: Break `model <-> olmoe` Cycle (`src/kv_cache.rs`, `src/model.rs`) & Exclusive 4-Tier Store (`src/tefq_store.rs`)
**Files:**
- `[MODIFY]` [`src/kv_cache.rs`](file:///c:/onep/new/baseairouting/src/kv_cache.rs)
- `[MODIFY]` [`src/model.rs`](file:///c:/onep/new/baseairouting/src/model.rs)
- `[NEW]` [`src/tefq_store.rs`](file:///c:/onep/new/baseairouting/src/tefq_store.rs)

**Interfaces & Specifications:**
1. **`src/kv_cache.rs` & `src/model.rs`:**
   - Move `pub struct LayerKvCache { pub keys: Vec<Vec<f32>>, pub values: Vec<Vec<f32>> }` (`model.rs:407-412`) into `src/kv_cache.rs` (and switch `src/kv_cache.rs:2` from `crate::sparse::*` to `crate::quant::*`).
   - In `src/model.rs`:
     - **Delete** `pub use crate::olmoe::{ ... };` (`model.rs:15-18`).
     - Import `pub use crate::kv_cache::LayerKvCache;` (or `use crate::kv_cache::LayerKvCache;`), and update `src/bsm.rs` to import `LayerKvCache` from `crate::kv_cache`.
     - Move the 3 TEFQ/OLMoE tests (`test_gguf_bpe_tokenizer_round_trip`, `test_olmoe_non_looped_guard`, `test_olmoe_synthetic_tefq_4tier_capped_streaming`, `L1406-1842`) into `src/tefq_engine.rs` (`model.rs` no longer touches `tefq_engine` or `convert` or `sparse`).
     - Gate `pub mod model;` in `src/lib.rs` with `#[cfg(any(test, feature = "research"))]`.
2. **`src/tefq_store.rs`:**
   - Extract and upgrade `ColdIoRingReader`, `WeightDtype` (`F32 | F16 | BF16 | Q4K | Q5K | Q6K | Q8_0`), `ExpertCatalogEntry` (per-matrix `w1_dtype`, `w3_dtype`, `w2_dtype` + offsets/bytes), `CachedExpert` (`Gpu { pack: CudaSlice<u8>, size_bytes: usize }` — single contiguous allocation! — or `CpuPack(Vec<u8>)`), `Tier { Hot, Warm, Cold }`, `TierCaps { pub hot_bytes: u64, pub warm_bytes: u64, pub stage_bytes: u64 }`, `StoreStats { pub hot_hits: u64, pub warm_hits: u64, pub cold_reads: u64, pub cold_bytes: u64, pub h2d_bytes: u64, pub d2h_demotions: u64 }`, and `FourTierExpertStore`.
   - **Exclusive Tiering & Async D2H Demotion Invariant:**
     - An expert `(l, e)` resides in **at most ONE** of `HOT` or `WARM` (never both).
     - `HOT` hit: increment `hot_hits`, `touch` in `hot_lru` (`O(log n)` `BTreeMap<u64, (usize, usize)>` + `HashMap<(usize, usize), u64>`), return `Ok(Tier::Hot)`.
     - `WARM` hit (or in `pending_d2h` queue -> drain/complete pending D2H first): remove from `warm_cache` & `warm_lru`, increment `warm_hits`, promote to `HOT` (single contiguous `upload_u8` if `gpu.is_some()`, `h2d_bytes += pack.len() as u64`), return `Ok(Tier::Warm)`.
     - `COLD` miss: read via `ColdIoRingReader` / `fallback_file` (`cold_reads += 1`, `cold_bytes += pack.len() as u64`), promote **directly into `HOT`** (**never** insert into `WARM` on cold miss!), return `Ok(Tier::Cold)`.
     - `HOT` eviction (both on promotion overflow and during `shrink_to`): pop oldest tick from `hot_lru`; if `warm_cap_bytes > 0`, demote to `WARM`:
       - `CpuPack(vec)` -> `insert_warm(key, vec)`, `d2h_demotions += 1`.
       - `Gpu { pack, size_bytes }` -> async D2H via `TefqGpuRuntime` into ordinary committed `Vec<u8>`, insert into `warm_cache`, `d2h_demotions += 1`.
     - `shrink_to(&mut self, caps: TierCaps)`: updates `hot_cap_bytes`, `warm_cap_bytes`, `stage_cap_bytes`, demotes lowest-priority (LRU) `HOT` entries while `hot_used_bytes > hot_cap_bytes`, then evicts lowest-priority (LRU) `WARM` entries while `warm_used_bytes > warm_cap_bytes`.
     - Expose `pub fn stats(&self) -> &StoreStats`.

---

#### Task 1.4: Generalized `TefqMoeEngine` (`src/olmoe.rs` → `src/tefq_engine.rs`)
**Files:**
- `[DELETE]` [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs)
- `[NEW]` [`src/tefq_engine.rs`](file:///c:/onep/new/baseairouting/src/tefq_engine.rs)

**Interfaces & Specifications:**
1. **Types & Signatures (Zero Alias Layer):**
   - `TefqMoeEngine`, `TefqLoadOptions`, `TefqGenerateConfig`, `TefqTelemetry { .., pub store: StoreStats }`, `TefqGenerateResult`.
   - `TefqMoeEngine { spec: sri_hal::ModelSpec, store: FourTierExpertStore, gpu: Option<TefqGpuRuntime>, .. }`.
2. **Tokenizer (`build_tokenizer_from_gguf_metadata`):**
   - If `meta.pre.as_deref()` is `"qwen2"` / `"qwen3"` / `"qwen2.5"` OR `!meta.token_types.is_empty()` with non-olmo pre:
     - Configure `"pre_tokenizer": { "type": "Sequence", "pretokenizers": [ { "type": "Split", "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false }, { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false } ] }` (`"decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }`).
     - Register all tokens with `token_types[id] == 3` (`CONTROL`) as `AddedToken::from(tok, true)` via `add_special_tokens`, and `token_types[id] == 4` (`USER_DEFINED`) as `AddedToken::from(tok, false)` via `add_tokens` (plus `bos`/`eos`/`padding` if not already registered).
   - Preserve exact `OLMoE` `ByteLevel(use_regex: true)` + multi-space/`|||...|||` path when `pre == Some("olmo")` (or `token_types` empty), keeping OLMoE tokenization 100% unchanged.
3. **Architecture & Numerical Generalizations:**
   - `head_dim = arch.attention_key_length.filter(|&d| d > 0).unwrap_or_else(|| hidden_size / num_heads.max(1))` (`128` for `Qwen3-30B-A3B` and `OLMoE-1B-7B`).
   - `norm_topk_prob = arch.expert_weights_norm.unwrap_or_else(|| arch.architecture.eq_ignore_ascii_case("qwen3moe") || manifest.model_type.eq_ignore_ascii_case("qwen3moe"))`.
   - `tie_word_embeddings`: if `output.weight` is absent in `base_weights` and `arch.tie_word_embeddings == true`, reuse `token_embd.weight` bytes/GPU weights as `output_weight`.
   - **Pre-RoPE QK-Norm:**
     ```rust
     pub fn apply_pre_rope_qk_norm(
         v: &mut [f32],
         w: &[f32],
         head_dim: usize,
         eps: f32,
     ) -> Result<(), String>
     ```
     - `w.len() == v.len()` -> full-vector RMSNorm (`OLMoE`).
     - `head_dim > 0 && v.len().is_multiple_of(head_dim) && w.len() == head_dim` -> per-head RMSNorm across `v.chunks_exact_mut(head_dim)` (`Qwen3`).
     - Else -> `Err(...)` (never truncate).
   - **Top-K Softmax Renormalization:** When `self.spec.norm_topk_prob` is `true`, normalize the selected `top_k` routing probabilities by `sum_topk.max(1e-12)`.
   - **Mixed-Dtype Embeddings & Base Projections:** Support `F32 | F16 | BF16 | Q4K | Q5K | Q6K | Q8_0` for `token_embd.weight`, `attn_{q,k,v,output}`, `output_weight`, and per-matrix expert weights (`w1, w3, w2`).
   - **GPU Attention / Norm / RoPE Pipeline:** When `self.gpu` is `Some`, run layer norms (`rms_norm_f32_warp`), Q/K/V, QK-norm, `rope_neox_f32`, chunked-capacity `GpuKvCache` append, `attn_decode_gqa_f32`, `attn_output`, residual `axpy_f32_inplace`, and `ffn_gate_inp` (`matvec` `F32`) on GPU — eliminating intermediate CPU downloads across all `48` layers (keeping CPU fallback path intact for `force_cpu: true` / `CpuCapped4TierIoRing`!).
   - Account for GPU norms + `ffn_gate_inp` (`~60 MiB` on Qwen3, `~5 MiB` on OLMoE) inside `est_base_gpu_bytes` before `ResolvedBudget::resolve_with_caps`, and pass `TierCaps` (`hot_bytes`, `warm_bytes`, `stage_bytes`) to `FourTierExpertStore`.

---

#### Task 1.5: Feature Gating (`Cargo.toml`, `src/lib.rs`, `src/main.rs`, Research Modules)
**Files:**
- `[MODIFY]` [`Cargo.toml`](file:///c:/onep/new/baseairouting/Cargo.toml)
- `[MODIFY]` [`src/lib.rs`](file:///c:/onep/new/baseairouting/src/lib.rs)
- `[MODIFY]` [`src/main.rs`](file:///c:/onep/new/baseairouting/src/main.rs)
- `[MODIFY]` [`src/import.rs`](file:///c:/onep/new/baseairouting/src/import.rs), [`src/bsm.rs`](file:///c:/onep/new/baseairouting/src/bsm.rs), [`src/sweep.rs`](file:///c:/onep/new/baseairouting/src/sweep.rs), [`src/triage.rs`](file:///c:/onep/new/baseairouting/src/triage.rs), [`src/server.rs`](file:///c:/onep/new/baseairouting/src/server.rs), [`src/budget.rs`](file:///c:/onep/new/baseairouting/src/budget.rs), [`src/bench.rs`](file:///c:/onep/new/baseairouting/src/bench.rs)

**Changes:**
1. **`Cargo.toml`:** Add `[features] default = []` and `research = []`.
2. **`src/lib.rs`:**
   - Replace `pub mod olmoe;` with `pub mod quant;`, `pub mod gpu_runtime;`, `pub mod tefq_store;`, `pub mod tefq_engine;`.
   - Gate `import`, `sparse` (EFPE/`SparseModel`), `cuda_sparse` (`CudaSparseExecutor`), `bench`, `model`, `sweep`, `server` behind `#[cfg(any(test, feature = "research"))]`.
3. **Downstream Gating Cleanup (Zero Compile Breaks Under Default Features):**
   - `src/import.rs`: `pub use crate::convert::sha256_digest;`, import pure quant items from `crate::quant`.
   - `src/bsm.rs`: gate `BsmEngine` (and `use crate::model::{CausalMoEModel, BlockScratch}`) behind `#[cfg(any(test, feature = "research"))]`, using `crate::kv_cache::LayerKvCache`. `RunConfig` and `BsmCacheManager` remain always available.
   - `src/triage.rs`: gate `run_triage_benchmark` behind `#[cfg(any(test, feature = "research"))]`; `TriageClassifier` remains always available.
   - `src/budget.rs`: gate `use crate::sparse::SparseManifest;` and `MemoryBudget::compute` (plus `test_budget_compute_mixtral_dimensions`) behind `#[cfg(any(test, feature = "research"))]`; `ResolvedBudget`, `kv_bytes`, `ConstraintStrategyPlanner`, `LyapunovPrecisionController` remain always available.
4. **`src/main.rs`:**
   - Update `sri generate`:
     - Add `--prompt-file <path>` flag.
     - Dispatch `.tefq` packs to `sri::tefq_engine::TefqMoeEngine`, printing banner **`TEFQ MoE (<model_type>)`** and printing full `StoreStats` (`hot_hits`, `warm_hits`, `cold_reads`, `cold_bytes`, `h2d_bytes`, `d2h_demotions`) + tier hit-rate percentages.
     - Keep `TinyMoE` Safetensors `CausalMoEModel` fallback under `#[cfg(feature = "research")]` (returning an actionable message directing to `--features research` when disabled).
   - Update `sri bench`: support `.tefq` pack dirs unconditionally via `TefqMoeEngine`, gate `SparseModel`/`create_demo_schur` demo paths behind `#[cfg(feature = "research")]`.
   - Update `sri spec-bench` (`L1461`) to use `sri::quant::quantize_q4_0` (works without `research`).
   - Group research/lab commands under **`sri lab <cmd>`** (`#[cfg(feature = "research")]`): `schur-demo`, `schur-run`, `efpe-demo`, `efpe-run`, `sparse-demo`, `sparse-demo-q8`, `sparse-demo-ncm`, `sparse-run`, `build-schur`, `decompose-layer`, `compress-svd`, `import-mixtral`, `validate-compass`, `audit`, `bench-sparse`, `bench-colibri`, `bench-looped`, `eval-ppl`, `sweep`, `bench-triage`, `chat`, `budget`, `serve`, `mcp` (with helpful `"Use 'cargo run --features research -- lab <cmd>'"` error when built without `research`).

---

#### Task 1.6: Phase 1 Parity, Tiering, & Kernel Test Suites
**Files:**
- `[NEW]` [`tests/tefq_store_tiering.rs`](file:///c:/onep/new/baseairouting/tests/tefq_store_tiering.rs)
- `[NEW]` [`tests/tefq_engine_parity.rs`](file:///c:/onep/new/baseairouting/tests/tefq_engine_parity.rs)
- `[MODIFY]` [`tests/kernels_ptx_parity.rs`](file:///c:/onep/new/baseairouting/tests/kernels_ptx_parity.rs)

**Coverage (14+ New Tests):**
1. **`tests/tefq_store_tiering.rs` (CPU-only synthetic catalog + optional GPU D2H check):**
   - `test_exclusive_tiering_zero_redundant_cold_reads`: capacity `HOT + WARM >= working set` across a 512-step trace -> **`cold_reads == unique_experts_touched` (`0` redundant cold re-reads)**, and `hot_cache` + `warm_cache` keys are strictly disjoint at every step.
   - `test_demoted_pack_byte_equal_to_cold_pack`: evict expert from `HOT` -> verify `WARM` bytes equal original cold pack byte-for-byte (`d2h_demotions >= 1`); also test GPU path when CUDA is available.
   - `test_ologn_lru_eviction_order`: verify touch/promote updates $O(\log n)$ `BTreeMap` tick order so oldest-untouched expert is always evicted first.
   - `test_shrink_to_evicts_lowest_priority_first`: call `store.shrink_to(smaller_caps)` and verify `hot_bytes <= caps.hot_bytes`, `warm_bytes <= caps.warm_bytes`, and lowest-priority (LRU) entries are demoted/evicted first.
2. **`tests/kernels_ptx_parity.rs` (Update imports to `sri::quant` & `sri::gpu_runtime::TefqGpuRuntime`, add 4 new kernel tests):**
   - `test_matvec_q5_k_ggml_warp_parity`: CPU `matvec_q5_k_cpu` vs PTX `matvec_q5_k_ggml_warp` (`<= 1e-4`).
   - `test_matvec_q8_0_ggml_warp_parity`: CPU `matvec_ggml_q8_0_cpu` vs PTX `matvec_q8_0_ggml_warp` (`<= 1e-4`).
   - `test_rms_norm_and_rope_neox_ptx_parity`: full-vector + per-head `rms_norm_f32_warp` and `rope_neox_f32` (`rope_theta = 10_000.0` & `1_000_000.0`, `pos = 0, 17, 1024, 4095`) vs CPU (`<= 1e-4`).
   - `test_attn_decode_gqa_f32_ptx_parity`: GQA 8:1 (`32` Q heads, `4` KV heads, `head_dim = 128`, `seq_len = 1, 33, 129`) PTX vs CPU (`<= 1e-4`).
3. **`src/tefq_engine.rs` & `src/convert.rs` Unit Tests (7+ New Tests):**
   - `test_apply_pre_rope_qk_norm_full_per_head_and_mismatch_err`
   - `test_norm_topk_prob_renormalization`
   - `test_qwen2_pretokenizer_and_token_types_control_tokens`
   - `test_mixed_dtype_q4km_embedding_lookup` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`)
   - `test_gguf_i32_array_token_type_parse` (`src/convert.rs`)
   - `test_u64_offset_roundtrip_above_4gib` (`src/convert.rs`)
   - `test_q5k_cpu_dequant_and_matvec_ggml_parity` (`src/quant.rs`)
4. **`tests/tefq_engine_parity.rs`:**
   - Hard-fails if `SRI_REQUIRE_MODELS=1` and `C:\onep\models\olmoe_tefq`, `C:\onep\models\qwen3_30b_tefq`, or `tests/fixtures/{olmoe,qwen3}_greedy_ref.json` are missing (skips gracefully when `SRI_REQUIRE_MODELS` is unset and model files are absent).
   - Verifies **OLMoE** 64-token greedy token-ID exact match on `3/3` prompts (`chat`, `code`, `math`) in both `DirectGPU` and capped (`1536/1024`) streaming.
   - Verifies **Qwen3-30B-A3B** 32-token greedy token-ID exact match on `3/3` prompts (`chat`, `code`, `math`) vs `tests/fixtures/qwen3_greedy_ref.json`.

---

### Test Compatibility Matrix (Default Features vs `--features research`)

| Test Module / Target | Default `cargo test --workspace` | `--features research` | Compatibility Note |
|---|---|---|---|
| `src/bsm.rs` (4 tests) | Runs (`cfg(test)` enables `BsmEngine` + `model`) | Runs | `BsmEngine` gated `#[cfg(any(test, feature = "research"))]`; `RunConfig` & `BsmCacheManager` always active (`budget_and_ap_enforcement` unaffected). |
| `src/model.rs` (4 tests) | Runs (`cfg(test)` enables `model`) | Runs | 3 TEFQ/OLMoE tests moved to `src/tefq_engine.rs`; `model.rs` no longer imports `olmoe`/`tefq_engine`. |
| `src/import.rs` (14 tests) | Runs (`cfg(test)` enables `import`) | Runs | Quant helpers imported from `crate::quant`; `sha256_digest` re-exported from `crate::convert`. |
| `src/sparse.rs` + `src/quant.rs` (17 + new Q5_K) | Runs (`quant` always active; `sparse` active via `cfg(test)`) | Runs | Pure quant tests moved to `src/quant.rs`; `SparseModel`/EFPE tests stay in `src/sparse.rs`. |
| `src/cuda_sparse.rs` (1 test) + `src/gpu_runtime.rs` | Runs (`gpu_runtime` always active; `cuda_sparse` active via `cfg(test)`) | Runs | `OlmoeGpuRuntime` test moves/updates to `TefqGpuRuntime` in `src/gpu_runtime.rs` / `tests/kernels_ptx_parity.rs`. |
| `tests/kernels_ptx_parity.rs` (6 + 4 new tests) | Runs | Runs | Integration tests build without `cfg(test)` on `sri`, so importing from `sri::quant` and `sri::gpu_runtime` (not `sparse`/`cuda_sparse`) keeps all 10 tests working under default features! |
| `tests/tefq_store_tiering.rs` & `tests/tefq_engine_parity.rs` | Runs | Runs | Imports only `sri::tefq_store`, `sri::tefq_engine`, `sri::gpu_runtime`, `sri_hal`. |

---

## Verification Plan (Phase 1 Exit Gate)

### 1. Pre-Gate 1B (Mandatory Before Real Qwen3 Parity & Throughput Runs)
```powershell
& "C:\onep\tools\llama\llama-cli.exe" -m "C:\onep\models\qwen3-30b-a3b\<q4_k_m>.gguf" -c 2048 -n 256 --temp 0.0 -ngl 12 --single-turn --no-warmup -p "<task_1_prompt>"
& "C:\onep\tools\llama\llama-bench.exe" -m "C:\onep\models\qwen3-30b-a3b\<q4_k_m>.gguf" -p 512 -n 128 -ngl 12
```
- **Pass Criterion:** 3/3 coherent coding outputs with zero repetition loops; baseline throughput recorded.

### 2. Static Safety, Dual-Feature Lint, & Unit/Integration Suite (`>= 179` Tests)
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features research -- -D warnings
cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used
cargo clippy --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
cargo test --workspace
cargo test --workspace --features research
```
- **Pass Criterion:** All `clippy` commands exit `0` with zero warnings; `cargo test --workspace` passes `>= 165 + 14` tests (`0` failed, `0` ignored).

### 3. Real Model Conversion, Parity, & Throughput Gates
```powershell
cargo build --workspace --release
.\target\release\sri.exe inspect "C:\onep\models\qwen3-30b-a3b\<q4_k_m>.gguf"
.\target\release\sri.exe convert --model "C:\onep\models\qwen3-30b-a3b\<q4_k_m>.gguf" --out "C:\onep\models\qwen3_30b_tefq"

$env:SRI_REQUIRE_MODELS = "1"
cargo test --release --test tefq_engine_parity

# OLMoE regression check (Direct + Capped)
.\target\release\sri.exe generate --model "C:\onep\models\olmoe_tefq" --prompt-file "tests\prompts\code.txt" --max-tokens 64 --greedy
.\target\release\sri.exe generate --model "C:\onep\models\olmoe_tefq" --vram-cap-mb 1536 --ram-cap-mb 1024 --prompt-file "tests\prompts\code.txt" --max-tokens 64 --greedy

# Qwen3-30B-A3B bounded 4-tier streaming check
.\target\release\sri.exe generate --model "C:\onep\models\qwen3_30b_tefq" --prompt-file "tests\prompts\code.txt" --max-tokens 128 --greedy --vram-cap-mb 5632 --ram-cap-mb 9216
```
- **Exact Exit Gate Criteria ([`SRI_MASTER_ROADMAP.md:678-684`](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md#L678-L684)):**
  - **Conversion:** Every shard has `offset % 4096 == 0`; zero Win32 Error 87; `manifest.json` has `attention_key_length = 128` and `expert_weights_norm = true`.
  - **Parity:** Qwen3 token-ID exact vs `llama-completion.exe` (`3/3` prompts, `32` tokens); OLMoE token-ID exact (`3/3` prompts, `64` tokens).
  - **OLMoE Regression:** Direct `>= 57 tok/s`; Capped (`1536/1024`) `>= 9.7 tok/s` (`+-10%`).
  - **Qwen3 Streaming:** `>= 12 tok/s` decode (median of 5); peak working set `<= 11,479 MiB`; peak VRAM `<= 6,584 MiB`; hard faults `< 200/s` steady; banner prints `TEFQ MoE (qwen3moe)` and reports `StoreStats` (`HOT`/`WARM`/`COLD` hit rates).
  - **Tiering:** Unique coverage `>= 80%` of experts at reference caps (exclusive); `0` redundant cold re-reads in 512-token trace replay.
  - **Knowledge Graph:** `C:\onep\graphify\.venv\Scripts\graphify.exe update .` regenerated cleanly after implementation.

# SRI Implementation Plan: Phase 0 & Phase 1A Hardened Foundation & Revised Phase 1B–6 Execution Roadmap

> [!NOTE]
> **Active Master Roadmap:** [`SRI_MASTER_ROADMAP.md`](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md) is the active master Phase 0–8 execution & verification roadmap for SRI. This document preserves all historical Phase 0/1A measurements, the `DeepSeek-V4.1-Flash` Pre-Gate 1B audit record, and the Phase 1B `Qwen3-30B-A3B` specification.

> **Current Milestone Status:** **Phase 0 & Phase 1A COMPLETE & VERIFIED | Pre-Gate 1B (`DeepSeek-V4.1-Flash`) FAILED -> Pivoted to Option A (`Qwen3-30B-A3B` / `Qwen3.6-35B-A3B` Unpruned MoE)**  
> **Current Active Phase:** **Phase 1B: `Qwen3-30B-A3B` / `Qwen3.6-35B-A3B` Unpruned MoE Streaming Engine (`Q4_K_M`, `~18–22 GB`) — Start Gate & Revised Pre-Gate 1B**

---

## Completed Baseline: Phase 0 & Phase 1A Summary

The foundational HAL, storage, PTX, AVX2, budget planner, native `OLMoE-1B-7B` engine, and safety hardening cycle across [`crates/sri-hal`](file:///c:/onep/new/baseairouting/crates/sri-hal/Cargo.toml) and [`sri`](file:///c:/onep/new/baseairouting/Cargo.toml) passed all End Gate checks with zero deleted assertions and zero warnings:

- **Static & Safety Audit Gates (Zero Violations)**:
  - `cargo clippy --workspace --all-targets -- -D warnings` → **EXIT 0** (`0` warnings, `0` errors, `0` `#[allow(...)]` added).
  - `cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used` & `--bin sri` → **EXIT 0** (`0` non-test `.unwrap()`/`.expect()` calls).
  - `cargo test --workspace` → **EXIT 0** (**159 passed, 0 failed, 0 ignored** across `sri` lib tests, `sri-hal` lib tests, and adversarial/parity integration test suites).
- **Live Hardware & Gate 0 Measurements (RTX 5060 Laptop SM 12.0 + i7-14700HX + PCIe Gen5 x8 NVMe)**:
  - [`sri doctor`](file:///c:/onep/new/baseairouting/src/doctor.rs): `7.93 GB` total / `6.88 GB` free VRAM (`768 MB` WDDM reserve → **`6.13 GB` effective VRAM**); `15.71 GB` total RAM; `AP-01` (`>= 6 GiB` VRAM / `>= 4 GiB` RAM) and `AP-04` (`min(512 MiB, 0.08 * free_ram)`, `<= 256 MiB` when `free_ram <= 6 GiB`) enforced with zero hardcoded capacities.
  - [`sri phase0`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/phase0_bench.rs):
    - **Gate 0 GPU Kernel (`q4k_gemv_gate_up_fused_v4` + `q4k_gemv_batched_v4`, `ld.global.v4.u32` + `ld.global.nc.v4.f32`)**: **`0.143 ms` / layer** (`GU = 0.077 ms`, `Down = 0.071 ms`), **`198.5 GB/s`** effective GDDR BW, **`438.1 tok/s`** 16-layer MoE FFN ceiling (strictly under the `< 0.20 ms`/layer target).
    - **Cold Win11 Registered IoRing (`FILE_FLAG_NO_BUFFERING`)**: up to **`55,780.3` 4K IOPS** (`QD = 48`) and **`2.59–3.83 GB/s`** cold random reads; chunked WDDM H2D reaches **`22.88–24.11 GB/s`** under concurrent NVMe load.
    - **DDR5 (`> 64 MB` Rotating Pool) vs. L3-Cached AVX2 `SpinBarrier` & GPU Single-Expert Measured Compute (`OLMoE Q4_K`, `3.40 MiB` — closest in payload size to `Qwen3-30B-A3B` `~2.53–2.92 MiB` experts)**:
      - `OLMoE Q4_K (3.40 MiB)`: **`0.080 ms`** DDR5 `16-SMT` (`0.108 ms` `8-Phys`; `0.040 ms` L3 `16-SMT`) vs `0.038 ms` GPU + `0.148 ms` H2D = `0.186 ms` (`Prefer CPU Cold Rescue (DDR5): true`).
    - **Multi-Miss CPU Rescue Scheduling Formula (`sri_hal::PayloadBenchmark::evaluate_multi_miss_layer_latency`)**:
      - Single-expert comparison evaluates isolated latency ($0.080\text{ ms}$ CPU vs $0.186\text{ ms}$ H2D+GPU). For multi-expert miss batches ($M \ge 3$), host CPU threads execute missed experts sequentially ($M \times T_{\text{CPU}}$), whereas PCIe Gen 5 x8 streams all $M$ experts concurrently at ~24 GB/s while overlapping DMA with GPU compute of resident experts: $T_{\text{layer}} = \max(T_{\text{GPU,hot}}, T_{\text{DMA,miss}}) + T_{\text{comp,miss}}$ vs $\max(T_{\text{GPU,hot}}, \sum_{m} T_{\text{CPU,miss}}(m))$.
- **Phase 1A Verified Results (`olmoe-1b-7b-0924-instruct-q4_k_m.gguf`, `3.92 GiB`, `6.92 B` params)**:
  - **Direct-I/O GGUF → `.tefq` Converter ([`src/convert.rs`](file:///c:/onep/new/baseairouting/src/convert.rs))**: Sequential 4 MiB `DirectIoReader` (`FILE_FLAG_NO_BUFFERING`) produces exact 4096-byte page-aligned `.tefq` packs preserving `Q4_K`, `Q6_K`, `Q8_0`, `F16`, and `F32` verbatim with zero Win32 Error 87.
  - **Exact GGML `Q4_K` & `Q6_K` Kernels ([`src/sparse.rs`](file:///c:/onep/new/baseairouting/src/sparse.rs), [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx), [`src/cuda_sparse.rs`](file:///c:/onep/new/baseairouting/src/cuda_sparse.rs))**: 32-lane warp-per-row kernels (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`) verified bit-exact against GGML reference dequantization.
  - **64B `IndirectDeviceDescriptor` Unification ([`crates/sri-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs))**: Legacy 48-byte descriptor retired; unified onto `64`-byte `#[repr(C, align(16))]`.
  - **Greedy & Logit Parity + Throughput ([`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs))**:
    - 3/3 exact greedy match on 24-token prompts and 100% exact character match on 96-token Code against `llama-completion.exe`.
    - Direct GPU decode **`57.41–67.4 tok/s`** (matching `llama-bench.exe -ngl 4/5` at `57.69–60.86 tok/s`; full-CUDA-Graph `llama-bench.exe -ngl 99` at `276.76 tok/s`).
    - Capped 4-Tier IoRing (`--vram-cap-mb 1536 --ram-cap-mb 1024`): Bit-identical output, **`9.71 tok/s`** decode across 1436 real cold IoRing reads (`5.48 GB` via `FILE_FLAG_NO_BUFFERING`), zero Error 87.

---

## Pre-Gate 1B Forensic Audit & Architectural Pivot Record (`DeepSeek-V4.1-Flash` → Option A)

> [!WARNING]
> **Historical Pre-Gate 1B Failure (`DeepSeek-V4.1-Flash`, `2026-11-30`) — Recorded for Permanent Audit Traceability:**
> 1. **Evaluated Checkpoint:** `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS` (`182.72 GB` across Shards 1–5 `72.12 GB` + Shard 6 Engram `110.60 GB`, `2.0625 bpw` `IQ2_XXS` + `50%` `GSQ-RCO` expert pruning `384 → 192` experts/layer). Byte lengths and SHA-256 checksums matched Hugging Face sources identically (download corruption ruled out).
> 2. **Observed Greedy Collapse (`llama-cli.exe build b12806-a07831a00`, `-c 2048 -n 256 --temp 0.0 -ngl 4 --single-turn --no-warmup`):**
>    - **Task 1 (C++20 Lock-Free SPSC Ring Buffer, [`task1_concurrency.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task1_concurrency.txt)):** `0.9 t/s` prompt / `0.5 t/s` gen — collapsed inside `[Start thinking]` (`"alignas(64) cache-line padding likely alignas typo?"`), repeating `"std::atomic acquire/release memory ordering"` until 256-token exhaustion (**0 code emitted**).
>    - **Task 2 (Rust Dijkstra `BinaryHeap`, [`task2_algorithms.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task2_algorithms.txt)):** `0.9 t/s` / `0.9 t/s` — tautological loop (`'"Dijkstra''s" typo Dijkstra = Dijkstra?'`) until 256-token exhaustion (**0 code emitted**).
>    - **Task 3 (Python GGUF v3 Parser, [`task3_systems.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task3_systems.txt)):** `0.7 t/s` / `0.9 t/s` — circular loop (`'Could be "GGUF" = "GGUF" format from "gguf" in llama.cpp?'`) until 256-token exhaustion (**0 code emitted**).
> 3. **Root Cause & Human Decision:** Extreme `2.0625 bpw` quantization combined with `50%` `GSQ-RCO` routed expert pruning collapsed reasoning coherence under strict greedy (`--temp 0.0`) decoding, while `182.72 GB` exceeded `15.71 GB` host RAM by `11.6×`. Zero Phase 1B Rust source files were edited. On `2026-11-30`, the human approved **Option A**: pivot Phase 1B to an **unpruned `Q4_K_M` Qwen3 MoE checkpoint (`~18–22 GB`)** that directly reuses Phase 1A `Q4_K`/`Q6_K` PTX/AVX2 kernels and pre-RoPE `q_norm`/`k_norm`.
> 4. **Audit Record Preservation:** Historical incident reports [`FLAW_REPORT.md`](file:///c:/onep/new/baseairouting/FLAW_REPORT.md) and [`ESCALATION.md`](file:///c:/onep/new/baseairouting/ESCALATION.md) are scheduled to be archived into `docs/audits/` and removed from the workspace root under clean-state protocol before `@coder` starts Phase 1B implementation.

---

## Complete 6-Phase Forward Roadmap (`Phase 1A → Phase 6`)

```mermaid
flowchart LR
    P0["Phase 0 + Gated Audit\n(COMPLETE: 159 Tests, 0.143ms Gate 0)"] --> P1A["Phase 1A: OLMoE-1B-7B\n(COMPLETE: Parity, 57-67 tok/s Direct, 9.7 tok/s Capped)"]
    P1A --> PIVOT["Pre-Gate 1B Audit:\nDeepSeek-V4.1-Flash IQ2_XXS+50% Pruned FAILED (3/3 Loops)\nOption A Approved -> Unpruned Qwen3 MoE Pivot"]
    PIVOT --> P1B["Phase 1B: Qwen3-30B-A3B MoE\n(Q4_K_M ~18.6 GB, ~3B Active, GQA + Pre-RoPE QK-Norm, 4-Tier IoRing)"]
    P1B --> P2["Phase 2: Batch-Union MoE\nGrouped Mini-GEMM, N-Gram/DSpark & Mode-E/A Guard"]
    P2 --> P3["Phase 3: Dual-Horizon Prefetch\nSchur/Hesitation + E-Core Markov/MLP + P-Core Rescue"]
    P3 --> P4["Phase 4: KV Compression & Scaling\nKIVI Q4/Q2, γ Restorer, Radix/HNSW (4K & 16K+)"]
    P4 --> P5["Phase 5: Triage, Stability & Voice\n8-16 Tok Deferral, Lyapunov, 32-Tok Keyframes & Lazy Audio"]
    P5 --> P6["Phase 6: Governor, Sandbox & UI\nHardwareGovernor, ModelOrchestrator, Gate & <150MB UI"]
```

---

## User Review Required (Start Gate — Phase 1B Specification Approval)

> [!IMPORTANT]
> **Critical Topology Distinction: `Qwen3-30B-A3B` (`qwen3moe`) vs. `Qwen3.6-35B-A3B` (`qwen35moe` / `qwen36moe`)**
> Research verification against Hugging Face `config.json` and `llama.cpp` shows an essential architectural split between the two candidate names in Option A:
> 1. **`Qwen3-30B-A3B` (Canonical Recommended Primary Target — e.g., `Qwen3-30B-A3B-Instruct-2507` or `Qwen3-Coder-30B-A3B-Instruct` in `Q4_K_M`, `~18.6 GB`):**
>    - **`qwen3moe` pure Standard GQA + MoE**: `48` layers, `hidden_size = 2048`, `moe_intermediate_size = 768`, `128` routed experts (`top_k = 8`, `0` shared, `norm_topk_prob = true`), `32` Q heads / `4` KV heads, **`head_dim = 128`** (`q_dim = 4096 != hidden_size`), **per-head pre-RoPE `q_norm`/`k_norm` (`[128]`)**, NeoX split-half RoPE, `vocab_size = 151,936`.
>    - **100% matches** every Option A contract: Standard GQA, pre-RoPE `q_norm`/`k_norm`, Top-K softmax routing, and zero new attention recurrence kernels beyond Phase 1A `Q4_K`/`Q6_K`.
> 2. **`Qwen3.6-35B-A3B` (`qwen35moe` / `qwen36moe` in `Q4_K_M`, `~20.0–21.2 GB`):**
>    - Uses a **3:1 Hybrid Gated DeltaNet linear-attention + Gated Attention** architecture (`40` layers = `10 × (3 × Gated DeltaNet + 1 × Gated Attention)`, `256` routed experts + `1` shared expert, `248,320` vocab, vision encoder) — NOT pure Standard GQA.
>    - Selecting `Qwen3.6-35B-A3B` as the Phase 1B checkpoint would require implementing **Gated DeltaNet recurrent state kernels (`conv1d` + state-space recurrence)** in Rust/PTX before parity could pass.
>
> **Start Gate Plan Locking:** This plan locks **`Qwen3-30B-A3B` (`qwen3moe`, `Q4_K_M`, `~18.6 GB`)** as the primary Phase 1B implementation target (`KvStrategy::StandardGqa`, `pre_rope_qk_norm = true`, `RoutingFunc::SoftmaxTopK`) so Phase 1A kernels are reused directly, while retaining `Qwen3.6-35B-A3B` (`HybridSSM`/DeltaNet) as a future extension if ever prioritized.

> [!IMPORTANT]
> **Critical Phase 1A → Phase 1B Numerical & Structural Deltas (Verified Against `src/olmoe.rs` & `src/convert.rs`)**
> Inspecting [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs) revealed four silent bugs that **would break `Qwen3-30B-A3B` parity** if Phase 1A assumptions were reused unchanged:
> 1. **`head_dim` Derivation (`src/olmoe.rs:761`):** `OLMoE` computed `head_dim = hidden_size / num_heads` (`2048 / 16 = 128`). For `Qwen3-30B-A3B` (`hidden_size = 2048`, `num_heads = 32`), `2048 / 32 = 64` is **wrong** — `Qwen3-30B-A3B` uses **`head_dim = 128`** (`qwen3moe.attention.key_length = 128`), making `q_dim = 4096 != hidden_size` (`attn_q` is `[4096, 2048]`, `attn_output` is `[2048, 4096]`).
> 2. **Per-Head vs. Full-Vector Pre-RoPE `q_norm`/`k_norm` (`src/olmoe.rs:1344-1350`):** `OLMoE` `attn_q_norm.weight` has length `hidden_size` (`2048`). In `Qwen3-30B-A3B`, `attn_q_norm.weight` and `attn_k_norm.weight` have length **`head_dim` (`128`)** and normalize **each head slice `[head_dim]` independently** prior to RoPE!
> 3. **Top-K Softmax Renormalization (`src/olmoe.rs:1439`):** `OLMoE` sets `norm_topk_prob = false` (no Top-8 renormalization). `Qwen3-30B-A3B` sets **`norm_topk_prob = true`** (`sum(top_8_probs) == 1.0`).
> 4. **GGUF `Q4_K_M` Base Tensor Quantization & BPE Tokenizer (`token_type` + `qwen2` pre-tokenizer):** Official `Q4_K_M` GGUFs commonly quantize `token_embd.weight` / `attn_v.weight` / `output.weight` in `Q6_K`, `Q5_K`, or `Q8_0` (not strictly `Q4_K`), and mark ChatML control tokens (`<|im_start|>`, `<|im_end|>`) via `tokenizer.ggml.token_type` (`3 = CONTROL`, `4 = USER_DEFINED`) with `tokenizer.ggml.pre = "qwen2"`.

> [!NOTE]
> **Throughput Target Calibration on `6.13 GB` Effective VRAM + `15.71 GB` RAM**
> Because `Qwen3-30B-A3B` `Q4_K_M` (`~18.6 GB`) exceeds `6.13 GB` effective VRAM by `~3×`, **full-model Direct VRAM** residency only fits on `>= 24 GB` VRAM GPUs (or on `OLMoE-1B-7B` at `3.92 GiB`). On the `6.13 GB` RTX 5060 + `15.71 GB` RAM laptop target, Phase 1B distinguishes two verifiable regimes:
> - **Direct / Hot-Working-Set Resident (`> 30–40 tok/s`):** All attention/norms/routers/LM-head (`~0.9–1.05 GB`) + active expert working set (`~4.5 GB` `HOT` VRAM holding `~1,550–1,700` experts) execute without `WARM`/`COLD` misses (or full `DirectGPU` on `OLMoE-1B-7B` at `57–67 tok/s`), using GPU-side attention/QKV/LM-head PTX execution to eliminate per-layer CPU-GPU sync stalls across `48` layers.
> - **Bounded 4-Tier Streaming (`> 12–18 tok/s`):** `6.13 GB` `HOT` VRAM (`~25–28%` of `6,144` experts) + `~10–14 GB` `WARM` host RAM (`~50–65%` of experts with **inclusive write-back retention**) + `COLD` NVMe `WindowsIoRingStorage` (`FILE_FLAG_NO_BUFFERING`, `AP-04` `stage_sub_chunks`) + `PayloadBenchmark`-calibrated DDR5 P-core AVX2 cold rescue.

## Open Questions

- **Checkpoint Selection for Pre-Gate 1B Download:** Recommend downloading **`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`)** (or **`unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` (`Q4_K_M`, `~18.6 GB`)**) into `C:\onep\models\qwen3-30b-a3b\` for Pre-Gate 1B, as both share the exact `qwen3moe` `Q4_K_M` layout (`48` layers, `128` experts, `top_k = 8`, `head_dim = 128`) and Coder-Instruct directly targets the 3 coding tasks. Confirm if a specific HF quantizer (`unsloth` vs `bartowski` vs `Qwen`) is preferred before executing the download.

---

## Global Constraints & Review Focus

### Global Constraints
- **Hardware Floor (`AP-01`):** `>= 6 GiB` effective VRAM (`6.13 GB` on RTX 5060 Laptop) and `>= 4 GiB` free host RAM (`15.71 GB` total RAM).
- **Pinned Stage Cap (`AP-04`):** `stage_ring_bytes <= min(512 MiB, 0.08 * free_ram)` (clamped `<= 256 MiB` when `free_ram <= 6 GiB`), sub-chunked via `sri_hal::stage_sub_chunks`.
- **Page-Aligned Zero-Loss Storage:** `DirectIoReader` (`4 MiB` `FILE_FLAG_NO_BUFFERING`) → `4096`-byte page-aligned `.tefq` (`u64` byte offsets throughout for `> 4 GiB` files); zero lossy re-quantization; zero Win32 Error 87.
- **No Unapproved Dependency / Safety Regressions:** Zero non-test `.unwrap()` / `.expect()`, zero `#[allow(...)]` lint suppressions, `cargo clippy --workspace --all-targets -- -D warnings` clean.
- **No Recurrent Looped Execution on Pretrained Checkpoints:** `is_looped` strictly rejected on `qwen3moe` and `olmoe`.
- **Backward Compatibility:** All Phase 1A `OLMoE-1B-7B` (`olmoe`) behavior, CLI commands, and 159 existing workspace tests remain 100% passing.

### Review Focus (Top 5 Failure Modes & Edge Cases)
1. **Offset Overflow & Unaligned Reads Above `4 GiB` in `experts.tefq`:** An `18.6 GB` `experts.tefq` exceeds `u32::MAX` (`4.29 GB`). Any `u32` truncation in `DirectIoStreamReader`, `ColdIoRingReader`, or `ShardDescriptor.offset` would silently corrupt experts beyond `4 GiB` → pinned by unit tests with `> 4 GiB` synthetic/sparse offsets and strict `u64` `IoReadRequest::file_offset`.
2. **`head_dim != hidden_size / num_heads` & Per-Head `q_norm`/`k_norm` Shape Mismatch:** `Qwen3-30B-A3B` (`hidden_size = 2048`, `num_heads = 32`, `head_dim = 128`) breaks `hidden_size / num_heads` (`64`). Norming full `q[4096]` with `attn_q_norm[128]` panics or corrupts logits → pinned by shape-dispatch unit tests for both `OLMoE` (full-dim `[2048]`) and `Qwen3` (per-head `[128]`).
3. **Top-K Softmax Normalization (`norm_topk_prob = true` vs `false`):** Omitting Top-8 renormalization scales MoE FFN outputs by $\sum_{i=1}^8 p_i < 1$, causing immediate greedy divergence against `llama-cli.exe` → pinned by explicit unit parity test + live `llama-cli.exe` greedy comparison.
4. **WARM Cache Eviction Thrashing on `6.13 GB` VRAM + `15.71 GB` RAM:** Removing experts from `warm_cache` upon `HOT` GPU upload (Phase 1A's exclusive cache behavior) causes subsequent `HOT` GPU evictions to drop experts completely, triggering repeated cold NVMe reads → pinned by **inclusive write-back WARM retention** test confirming `0` redundant cold reads for experts within `HOT + WARM` capacity.
5. **Non-`Q4_K` Base Tensor Dtypes (`Q5_K` / `Q8_0` / `F16` / `BF16`) & Qwen2 ChatML Control Tokens:** A `Q4_K_M` GGUF using `Q5_K` on `attn_v`/`token_embd` or `<|im_start|>`/`<|im_end|>` tokens must neither fail load nor split special tokens into byte fragments → pinned by `Q5_K` dequant/matvec GGML parity test and `qwen2` + `token_type` tokenizer ID test against `llama-tokenize.exe`/`llama-cli.exe`.

---

## Phase 1B: `Qwen3-30B-A3B` / `Qwen3.6-35B-A3B` Unpruned MoE Streaming Engine (`Q4_K_M`, `~18–22 GB`)

### Architecture & Storage Design

```mermaid
flowchart TB
    GGUF["Qwen3-30B-A3B Q4_K_M GGUF (~18.6 GB)\n(48L, 128E, Top-8, GQA 32Q/4KV head_dim=128)"] -->|"4 MiB DirectIoReader\n(FILE_FLAG_NO_BUFFERING)"| CONV["4096-Aligned .tefq Pack\nbase_weights.bin (~1.05 GB)\nexperts.tefq (~17.5 GB, 6144 packs)\nmanifest.json (u64 offsets, token_types)"]
    CONV --> RES["4-Tier Adaptive Residency Manager"]
    subgraph GPU ["HOT Tier: RTX 5060 VRAM (6.13 GB Effective)"]
        BASE["Resident Base Weights (~0.85 GB)\n48L Attn QKV/O + Norms + Routers + LM Head"]
        KV["GQA KV Cache (256-384 MiB)\n4 KV heads x 128 head_dim x 48L"]
        STAGE["AP-04 STAGE Ring (<= 256 MiB)\nsri_hal::stage_sub_chunks Ping-Pong"]
        HOTEXP["HOT Experts (~4.5-4.8 GB)\n~1,550-1,700 Experts (~26%)\nQ4_K / Q6_K PTX Warp Kernels"]
    end
    subgraph RAM ["WARM Tier: Host DDR5 RAM (15.71 GB Total)"]
        EMBD["Host token_embd.weight (~0.2 GB)"]
        WARMEXP["Inclusive WARM Cache (~10-14 GB)\n~3,400-4,600 Experts (50-65%+)"]
        CPU_RESCUE["P-Core AVX2 SpinBarrier Rescue\n(PayloadBenchmark Latency Selector)"]
    end
    subgraph NVME ["COLD Tier: Gen5 x8 NVMe SSD"]
        IORING["WindowsIoRingStorage (QD <= 48)\nFILE_FLAG_NO_BUFFERING, 4096-Aligned"]
    end
    RES --> GPU
    RES --> RAM
    RES --> NVME
    NVME -->|"Cold Miss Batch -> stage_sub_chunks"| STAGE
    STAGE -->|"WDDM H2D (~23 GB/s)"| HOTEXP
    WARMEXP <-->|"Inclusive Write-Back / Promote"| HOTEXP
    WARMEXP -->|"Multi-Miss CPU Rescue"| CPU_RESCUE
```

#### 1. Model Topology (`Qwen3-30B-A3B` / `qwen3moe`)
- **Scale & Sparsity:** `~30.5B` total parameters (`~18.6 GB` in `Q4_K_M`), **`~3.3B` active parameters per token** (`48` layers, `hidden_size = 2048`, `moe_intermediate_size = 768`, `128` routed experts/layer, `0` shared experts, `top_k = 8`).
- **Attention & Pre-RoPE QK-Norm:** Standard GQA (`KvStrategy::StandardGqa`) with `32` query heads, `4` KV heads (`8:1` GQA), **`head_dim = 128`** (`q_dim = 4096`, `kv_dim = 512`), `rms_norm_eps = 1e-6`, NeoX split-half RoPE (`rope_theta = 1_000_000.0` / `10_000_000.0` parsed from GGUF KV), and **100% reused pre-RoPE `q_norm`/`k_norm`**, dynamically dispatched by tensor shape (`len == head_dim` per-head RMSNorm for `qwen3moe`; `len == q_dim`/`kv_dim` full-vector RMSNorm for `olmoe`).
- **Routing:** `RoutingFunc::SoftmaxTopK` over `128` experts with **`norm_topk_prob = true`** (renormalizing Top-8 weights so $\sum_{i \in \text{Top-8}} w_i = 1.0$).

#### 2. Quantization & Compute Kernels
- **Clean Unpruned `Q4_K_M` / `Q4_K_S`:** Reuses Phase 1A verified GGML **`Q4_K` (`144 B / 256`)** and **`Q6_K` (`210 B / 256`)** 32-lane warp PTX GEMV kernels (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_q4k_warp` / `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`) and AVX2/CPU equivalents (`matvec_q4_k_cpu`, `matvec_q6_k_cpu`) **directly**. Zero `IQ1_M`, `IQ2_XXS`, `mHC`, `CSA2`, or `Engram` kernels are required.
- **Mixed-Quant Base & Expert Support:** Generalize `ExpertCatalogEntry` and `MatrixWeight` to store per-tensor `WeightDtype` (`F32 | F16 | Q4_K | Q5_K | Q6_K | Q8_0`), adding exact GGML `block_q5_K` (`176 B / 256`) dequant/matvec + `Q8_0`/`F16`/`BF16` row embedding lookups so any upstream `Q4_K_M` / `Q4_K_S` tensor mix loads cleanly without re-quantization.
- **48-Layer Direct / Resident Sync Elimination:** Keep `attn_q`, `attn_k`, `attn_v`, `attn_output`, `output.weight`, and `HOT` experts GPU-resident (`TefqGpuRuntime`), pipelining GPU RMSNorm/RoPE/residual accumulation or minimizing host-device synchronization per layer so `48`-layer execution meets `> 30–40 tok/s` when active experts are `HOT`-resident.

#### 3. Storage & 4-Tier Streaming Residency (`6.13 GB` VRAM + `15.71 GB` RAM + NVMe)
- **Offline Conversion:** 4 MiB sequential `DirectIoReader` (`FILE_FLAG_NO_BUFFERING`) streams `Q4_K_M` GGUF into 4096-byte page-aligned `base_weights.bin` + `experts.tefq` + `manifest.json` using strict `u64` byte offsets (`> 4 GiB` safe). Each `Qwen3-30B-A3B` `[W1, W3, W2]` expert blob is `2.53 MiB` (all `Q4_K`) to `2.92 MiB` (`Q4_K + Q6_K`), naturally aligned to `4096` bytes.
- **4-Tier Residency Budgeting:**
  - **`HOT` (VRAM, `6.13 GB` effective):** `base_weights.bin` attention/norms/routers/LM-head (`~0.85–1.05 GB`, keeping `token_embd.weight` in host RAM) + dynamically sized GQA KV cache (`256–384 MiB`) + `AP-04` `STAGE` ring (`<= 256 MiB`) → leaves **`~4.5–4.8 GB` VRAM** for **`~1,550–1,700` `HOT` experts (`~25–28%` of `6,144`)**.
  - **`WARM` (Host RAM, `15.71 GB` total → `~10–14 GB` WARM budget):** Holds **`~3,400–4,600` experts (`50–65%+` of all `6,144` experts)** with **inclusive write-back retention** (`promote_to_hot` leaves a copy in `warm_cache`, and `HOT` eviction never discards experts that fit in `WARM`) plus `PayloadBenchmark::evaluate_multi_miss_layer_latency`-driven P-core AVX2 `SpinBarrier` cold rescue.
  - **`COLD` (NVMe SSD `.tefq`):** Registered `WindowsIoRingStorage` (`FILE_FLAG_NO_BUFFERING`, `QD <= 48`) batched via `sri_hal::stage_sub_chunks` into the `AP-04` double-buffered `STAGE` ring.

---

## Proposed Changes (Dependency-Bounded Tasks)

### Task 1B.0: Mandatory Pre-Gate 1B Verification (`llama-cli.exe` & `llama-bench.exe` Baseline)
> **Hard Gate:** Must pass **3 / 3** coding tasks with **0 infinite repetition loops** under strict greedy `--temp 0.0` **before** `@coder` modifies any Rust model code.

- **Artifact Acquisition:** Download `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`) or `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` (`Q4_K_M`, `~18.6 GB`) to `C:\onep\models\qwen3-30b-a3b\`.
- **Pre-Gate 1B Harness (`C:\onep\tools\llama\llama-cli.exe`):**
  - Run the exact 3 coding prompts (C++20 Lock-Free SPSC Ring Buffer, Rust Dijkstra with `BinaryHeap`, Python GGUF v3 binary parser) with `-c 2048 -n 256 --temp 0.0 -ngl <safe_vram_layers> --single-turn --no-warmup` (using bounded OS mmap / safe `-ngl` within `6.13 GB` VRAM).
  - Save outputs under `tests/pre_gate_1b_qwen3_outputs/task{1_concurrency,2_algorithms,3_systems}.txt` and capture `llama-bench.exe` (`pp512`, `tg128`) baselines across bounded `-ngl` sweeps.

---

### Task 1B.1: Model Inspection, `ModelSpec`, & `> 4 GiB` Direct-I/O GGUF → `.tefq` Contracts
**Files:**
- `[MODIFY]` [`crates/sri-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs)
- `[MODIFY]` [`src/inspect.rs`](file:///c:/onep/new/baseairouting/src/inspect.rs)
- `[MODIFY]` [`src/convert.rs`](file:///c:/onep/new/baseairouting/src/convert.rs)
- `[MODIFY]` [`src/doctor.rs`](file:///c:/onep/new/baseairouting/src/doctor.rs)

**Interfaces & Changes:**
1. **`crates/sri-hal/src/lib.rs`:**
   - Extend `ModelSpec` with `head_dim: usize` and `norm_topk_prob: bool`, plus factory constructors `ModelSpec::olmoe_1b_7b()` and `ModelSpec::qwen3_30b_a3b()` (`48` layers, `hidden_dim = 2048`, `expert_ffn_dim = 768`, `vocab_size = 151936`, `native_context_len = 262144`, `num_routed_experts = 128`, `top_k = 8`, `head_dim = 128`, `norm_topk_prob = true`, `pre_rope_qk_norm = true`, `kv_strategy = KvStrategy::StandardGqa`, `routing_func = RoutingFunc::SoftmaxTopK`):
     ```rust
     pub head_dim: usize,
     pub norm_topk_prob: bool,
     ```
2. **`src/inspect.rs`:**
   - Update `gguf_type_to_string` to cover `Q5_K` (`13`), `Q8_K` (`15`), `IQ1_M` (`29`), `BF16` (`30`), and extend `GgufInspector::inspect_file` KV/tensor bounds (`kv_count.min(8192)`, `tensor_count.min(16384)`).
   - Update `ArchitectureRegistry::classify_from_gguf` to read `{arch}.attention.key_length` (`head_dim`), `{arch}.vocab_size` / token array length (`151936` instead of hardcoded `32000`), and `{arch}.expert_weights_norm`.
   - Add `HfRemoteProbe::build_preset_qwen3_moe(repo_id: &str)` matching `"qwen3"` + (`"30b"` / `"a3b"` / `"moe"`): `48` layers, `hidden_dim = 2048`, `intermediate_dim = 768`, `vocab_size = 151936`, `num_routed_experts = 128`, `top_k = 8`, `GQA(32, 4)`, `context_length = 262144`.
3. **`src/convert.rs`:**
   - Add `GgufKvValue::I32Array(Vec<i32>)` in `read_gguf_kv_value` (`elem_type == 5`) to parse `tokenizer.ggml.token_type`.
   - Extend `GgufArchMetadata` (all new fields `#[serde(default)]` for backwards compatibility with Phase 1A `olmoe_tefq/manifest.json`):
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
   - Verify `DirectIoStreamReader::read_exact_at` and stacked expert slicing `(e as u64) * (w_bytes as u64)` use explicit `u64` arithmetic everywhere (preventing `usize` multiplication wrap on `> 4 GiB` offsets) and verify `qwen3moe` stacked expert tensors (`blk.{l}.ffn_{gate,up,down}_exps.weight`) convert with exact `4096`-byte alignment.
4. **`src/doctor.rs`:**
   - Replace hardcoded `DeepSeek-V4.1-Flash` default fallback path in `run_phase0_cli` (`line 524`) with a generic Phase 1B `Qwen3-30B-A3B` / `OLMoE` model discovery path (preserving explicit `--shard <path>` CLI override).

---

### Task 1B.2: Quantization & GPU Kernel Generalization (`Q4_K`/`Q6_K` Reuse + `Q5_K`/`Q8_0`/`F16` Base Support)
**Files:**
- `[MODIFY]` [`src/sparse.rs`](file:///c:/onep/new/baseairouting/src/sparse.rs)
- `[MODIFY]` [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx)
- `[MODIFY]` [`src/cuda_sparse.rs`](file:///c:/onep/new/baseairouting/src/cuda_sparse.rs)

**Interfaces & Changes:**
1. **`src/sparse.rs`:**
   - Add exact GGML `block_q5_K` (`176` bytes / `256` weights) CPU reference functions matching `llama.cpp` bit-for-bit:
     ```rust
     pub fn dequantize_q5_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_q5_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     pub fn dequantize_q8_0_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     ```
   - Ensure `dequantize_q8_0_slice` and `matvec_q8_0_cpu` exist cleanly as reusable slice helpers alongside `dequantize_q4_k_slice` and `dequantize_q6_k_slice`.
2. **`src/kernels.ptx` & `src/cuda_sparse.rs`:**
   - Rename/generalize `OlmoeGpuRuntime` → `TefqGpuRuntime` (keeping `pub type OlmoeGpuRuntime = TefqGpuRuntime;` and `pub type FusedSwigluOlmoeArgs<'a> = FusedSwigluTefqArgs<'a>;` for zero Phase 1A breakage).
   - Reuse Phase 1A verified warp kernels (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`, `matvec_q8_0`) directly for `Qwen3-30B-A3B`.
   - Add `matvec_q5_k_ggml_warp` PTX kernel (if `Q5_K` tensors appear in `Q4_K_M` `attn_v`/`attn_output`/`experts`) + GPU-resident helper entry points (`rms_norm_f32_warp`, `rope_neox_f32`, or batched `qkv` upload/reduce) to cut per-layer host-device syncs across `48` layers in `TefqGpuRuntime`.

---

### Task 1B.3: Generalized `TefqMoeEngine`, Inclusive 4-Tier Store, & CLI Integration
**Files:**
- `[NEW]` [`src/tefq_store.rs`](file:///c:/onep/new/baseairouting/src/tefq_store.rs) *(extracted 4-tier `HOT`/`STAGE`/`WARM`/`COLD` residency store + `ColdIoRingReader` + inclusive write-back `WARM` cache + `PayloadBenchmark` CPU rescue)*
- `[MODIFY]` [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs) *(generalized `TefqMoeEngine`, keeping `pub type TefqOlmoeEngine = TefqMoeEngine` & `OlmoeLoadOptions`/`OlmoeGenerateConfig`/`OlmoeTelemetry` aliases/re-exports so all Phase 1A callers remain unchanged)*
- `[MODIFY]` [`src/model.rs`](file:///c:/onep/new/baseairouting/src/model.rs)
- `[MODIFY]` [`src/main.rs`](file:///c:/onep/new/baseairouting/src/main.rs)

**Interfaces & Changes:**
1. **`src/tefq_store.rs`:**
   - Extract `ColdIoRingReader`, `ExpertCatalogEntry` (generalized with `w1_dtype: WeightDtype`, `w3_dtype: WeightDtype`, `w2_dtype: WeightDtype`), `CachedExpert`, and `FourTierExpertStore` out of `src/olmoe.rs`.
   - Implement **inclusive write-back `WARM` retention**:
     - Promoting `(layer, expert)` from `warm_cache` to `hot_cache` keeps or restores the compressed CPU pack in `warm_cache` when `warm_capacity > 0` (bounding total `WARM` bytes cleanly to `ram_cap_bytes - host_resident_bytes - stage_bytes`).
     - Evicting an expert from `hot_cache` ensures it remains resident in `warm_cache` if space allows, rather than discarding GPU-cached experts back to `COLD` NVMe.
   - Support dynamic `kv_reserve` sizing (`num_layers * num_kv_heads * head_dim * max_ctx_est * 2 * sizeof(f32)` clamped safely) and keeping `token_embd.weight` in host RAM when `vram_cap_bytes < model_total_bytes` so `HOT` VRAM maximizes expert capacity (`~1,550–1,700` experts on `6.13 GB`).
   - Add multi-miss DDR5 P-core AVX2 cold rescue dispatch (`PayloadBenchmark::evaluate_multi_miss_layer_latency` / `SpinBarrier` worker path) for `WARM`/cold misses when CPU execution beats PCIe+GPU latency.
2. **`src/olmoe.rs` (Generalized `TefqMoeEngine`):**
   - **Tokenizer (`build_tokenizer_from_gguf_metadata`):**
     - When `meta.pre.as_deref() == Some("qwen2")`, configure Qwen2 GPT-2 `Split` pre-tokenizer regex + `ByteLevel(add_prefix_space=false, use_regex=false)` matching `llama.cpp` `qwen2` BPE behavior.
     - Register all tokens with `token_types[id] == 3` (control) or `4` (user-defined) as `AddedToken`s so `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>` tokenize identically to `llama-cli.exe`.
   - **Architecture & Dimensions:**
     - `head_dim = arch.attention_key_length.filter(|&d| d > 0).unwrap_or(hidden_size / num_heads)` (`128` for `Qwen3-30B-A3B`).
     - `norm_topk_prob = arch.expert_weights_norm.unwrap_or(arch.architecture == "qwen3moe")` (`true` for `qwen3moe`, `false` for `olmoe`).
     - `tie_word_embeddings`: if `output.weight` is absent in `base_weights` and `tie_word_embeddings` is true, reuse `token_embd.weight` for LM-head projection.
   - **Shape-Dispatched Pre-RoPE `q_norm`/`k_norm`:**
     ```rust
     fn apply_pre_rope_qk_norm(vec: &mut [f32], weight: &[f32], head_dim: usize, eps: f32) -> Result<(), String>
     ```
     - If `weight.len() == vec.len()`: apply full-vector RMSNorm (`OLMoE-1B-7B`).
     - If `weight.len() == head_dim`: apply RMSNorm independently over each `head_dim`-sized slice in `vec.chunks_exact_mut(head_dim)` (`Qwen3-30B-A3B`).
     - Otherwise return explicit descriptive shape-mismatch error (zero silent truncation/panics).
   - **Top-K Softmax Renormalization:** When `self.norm_topk_prob` is `true`, divide selected Top-K weights by `sum_topk.max(1e-9)` prior to expert accumulation.
   - **Embedding Lookup:** Dispatch `token_embd.weight` row dequantization by `WeightDtype` (`Q4_K | Q5_K | Q6_K | Q8_0 | F16 | F32`).
   - **48-Layer Performance Path:** Minimize host-device transfers per layer using persistent GPU scratch (`OlmoeGpuScratch` / `TefqGpuScratch`), GPU QKV/O/LM-head projections, and optional batched cold staging via `stage_cold_experts_batch` + `stage_sub_chunks`.
3. **`src/main.rs`:**
   - Update CLI banner & telemetry printing in `generate` (`OLMoE` → `TEFQ MoE ({manifest.model_type})`) and ensure `--vram-cap-mb`, `--ram-cap-mb`, `--greedy`, `--temp`, `--max-tokens` operate identically on `qwen3moe` and `olmoe` packs.

---

### Forward Roadmap Updates (`Phase 2 → Phase 6`)

- **Phase 2 (`Batch-Union MoE`):** Protect sensitive attention/norm/router and low-bit/mixed layers via `layer_lock_mode_e` (generalized away from `DeepSeek` `IQ1_M` assumptions) and verify batch-union speedup on both `OLMoE-1B-7B` and `Qwen3-30B-A3B` (`Q4_K_M`).
- **Phase 3 (`Dual-Horizon Prefetch`):** Calibrate micro-horizon (`Δg < 0.08`) and E-core Markov/MLP macro-prefetcher (`< 15%` waste cap) on `48`-layer `128`-expert `Qwen3-30B-A3B` trajectories alongside `OLMoE-1B-7B`.
- **Phase 4 (`KV Compression & Long-Context`):** Verify `KIVI Q4/Q2`, Pythagorean $\gamma$ restorer, and `Paged RadixAttention` + SSD HNSW `PrefixKvStore` at `4,096` tokens on `OLMoE-1B-7B` and `16K+` tokens on `Qwen3-30B-A3B` (`4` KV heads × `128` `head_dim` GQA makes `16K` KV highly compact!).
- **Phase 5 (`Triage & Guardrails`):** Pair `Qwen2.5-Coder-1.5B` System-1 (`8–16` tok logit-entropy deferral) with `Qwen3-30B-A3B` System-2 MoE + `32`-tok Mode-E keyframes + `6`-gram repetition breaker.
- **Phase 6 (`HardwareGovernor`, `ModelOrchestrator`, `<150 MB` Desktop UI):** Keep static UI overhead `< 150 MB` so host RAM stays dedicated to `WARM` `Qwen3-30B-A3B` expert residency (`~10–14 GB`).

---

## Verification Plan (Phase 1B Gates)

### 1. Pre-Gate 1B (Mandatory Before Rust Coding)
```powershell
# 1. Verify 3 coding prompts under strict deterministic greedy decode (--temp 0.0)
& "C:\onep\tools\llama\llama-cli.exe" -m "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" -c 2048 -n 256 --temp 0.0 -ngl 12 --single-turn --no-warmup -p "<task1_prompt>"
# Repeat for Task 2 (Rust Dijkstra) and Task 3 (Python GGUF v3 header parser); verify 3/3 coherent code with 0 loops.

# 2. Capture llama-bench reference throughput (bounded VRAM vs mmap)
& "C:\onep\tools\llama\llama-bench.exe" -m "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" -p 512 -n 128 -ngl 12
```

### 2. Static Safety, Unit, & Regression Suite (Automated Tests)
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used
cargo clippy --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
cargo test --workspace
```
- **New/Updated Tests Required (`@tester`):**
  - `src/inspect.rs`: `qwen3moe` GGUF header + `HfRemoteProbe::probe("Qwen/Qwen3-Coder-30B-A3B-Instruct")` preset verification (`48` layers, `128` experts, `head_dim = 128`).
  - `src/convert.rs`: `> 4 GiB` `u64` offset round-trip, `I32Array` `token_type` KV parsing, and synthetic `qwen3moe` stacked expert conversion with exact `4096`-byte alignment.
  - `src/sparse.rs` & `tests/kernels_ptx_parity.rs`: `Q5_K` & `Q8_0` CPU/PTX parity against reference dequantization + existing `Q4_K`/`Q6_K` regression check.
  - `src/tefq_store.rs` & `src/olmoe.rs`: per-head `q_norm`/`k_norm` (`[128]`) vs full-dim (`[2048]`) parity, `norm_topk_prob = true` renormalization check, `qwen2` BPE + `token_type` control token encoding check, inclusive write-back `WARM` cache retention (zero redundant cold re-reads when `WARM` holds evicted `HOT` experts), and full `OLMoE-1B-7B` Phase 1A zero-regression check.

### 3. End-to-End Conversion, Parity, & Throughput Gates (Real `Qwen3-30B-A3B` `Q4_K_M`)
```powershell
# Build release binary
cargo build --release --bin sri

# 1. Inspect & Direct-IO Convert (~18.6 GB Q4_K_M GGUF -> 4096-aligned .tefq)
.\target\release\sri.exe inspect "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf"
.\target\release\sri.exe convert --model "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" --out "C:\onep\models\qwen3_30b_tefq"

# 2. Greedy Parity Gate against llama-cli.exe / llama-completion.exe (short prompts: Chat, Code, Math)
.\target\release\sri.exe generate --model "C:\onep\models\qwen3_30b_tefq" --prompt "def binary_search(arr, target):" --max-tokens 32 --greedy

# 3. 4-Tier Streaming Gate (6.13 GB VRAM + 15.71 GB RAM + WindowsIoRingStorage COLD)
.\target\release\sri.exe generate --model "C:\onep\models\qwen3_30b_tefq" --vram-cap-mb 5600 --ram-cap-mb 12288 --prompt "Write a Rust function implementing Dijkstra's shortest path algorithm using BinaryHeap." --max-tokens 128 --greedy
```
- **Exact Passing Criteria:**
  - **Conversion:** Zero Win32 Error 87; every shard `offset % 4096 == 0` and `size_bytes % 4096 == 0`; `manifest.json` includes `attention_key_length = 128`, `norm_topk_prob = true`, and `token_types`.
  - **Parity:** Exact greedy token-for-token match against `llama-completion.exe` / `llama-cli.exe` on deterministic short prompts (`24–32` tokens across Chat, Code, Math) and zero repetition loops on coding prompts.
  - **Throughput:**
    - **Direct / HOT-Resident (`100%` active working-set in `HOT` VRAM / `OLMoE` Direct):** **`> 30–40 tok/s`** decode (`OLMoE-1B-7B` remains `57–67 tok/s`).
    - **4-Tier Streaming (`6.13 GB` VRAM `HOT` + `10–14 GB` Host RAM `WARM` + `WindowsIoRingStorage` `COLD`):** **`> 12–18 tok/s`** decode with active `hot_hits`, `warm_hits` (`50–65%+` expert coverage), and `cold_ioring_reads` (`AP-04` `STAGE` strictly bounded).

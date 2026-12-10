# SRI Implementation Plan: Phase 0/1A Hardened Foundation, Phase 1.0 Live WDDM-Safe Caps, & Phase 1B–6 Execution Roadmap

> [!NOTE]
> **Active Master Roadmap:** [`SRI_MASTER_ROADMAP.md`](file:///c:/onep/new/baseairouting/SRI_MASTER_ROADMAP.md) is the active master Phase 0–8 execution & verification roadmap for SRI. This document preserves all historical Phase 0/1A measurements, the `DeepSeek-V4.1-Flash` Pre-Gate 1B audit record, the pulled-forward **Phase 1.0 (`imro` step 1)** specification, and the Phase 1B `Qwen3-30B-A3B` specification.

> **Current Milestone Status:** **Phase 0 & Phase 1A COMPLETE & VERIFIED | Pre-Gate 1B (`DeepSeek-V4.1-Flash`) FAILED → Pivoted to Option A (`Qwen3-30B-A3B`) | Phase 1.0 Pulled Forward**  
> **Current Active Phase:** **Phase 1.0: Live WDDM-Safe Caps (`imro` step 1, pulled forward)** *(ahead of Phase 1B `Qwen3-30B-A3B`)*

---

## Completed Baseline: Phase 0 & Phase 1A Summary

The foundational HAL, storage, PTX, AVX2, budget planner, native `OLMoE-1B-7B` engine, and safety hardening cycle across [`crates/sri-hal`](file:///c:/onep/new/baseairouting/crates/sri-hal/Cargo.toml) and [`sri`](file:///c:/onep/new/baseairouting/Cargo.toml) passed all End Gate checks with zero deleted assertions and zero warnings:

- **Static & Safety Audit Gates (Zero Violations)**:
  - `cargo clippy --workspace --all-targets -- -D warnings` → **EXIT 0** (`0` warnings, `0` errors, `0` `#[allow(...)]` added).
  - `cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used` & `--bin sri` → **EXIT 0** (`0` non-test `.unwrap()`/`.expect()` calls).
  - `cargo test --workspace` → **EXIT 0** (**159 passed, 0 failed, 0 ignored** at Phase 1A close; **160** `#[test]` functions currently in tree across `sri`, `sri-hal`, and adversarial/parity integration test suites).
- **Live Hardware & Gate 0 Measurements (RTX 5060 Laptop SM 12.0 + i7-14700HX + PCIe Gen5 x8 NVMe)**:
  - [`sri doctor`](file:///c:/onep/new/baseairouting/src/doctor.rs): `7.93 GB` (`8,120 MiB`) total / `6.88 GB` (`~7,045 MiB`) free VRAM (legacy `768 MB` WDDM reserve → `6.13 GB` effective VRAM; updated in Phase 1.0 to probe-scaled WDDM reserves); `15.71 GB` (`16,087 MiB`) total RAM; `AP-01` (`>= 6 GiB` VRAM / `>= 4 GiB` RAM) and `AP-04` (`min(512 MiB, 0.08 * free_ram)`, `<= 256 MiB` when `free_ram <= 6 GiB`) enforced with zero hardcoded capacities.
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
> 4. **Audit Record Preservation:** Historical incident reports [`FLAW_REPORT.md`](file:///c:/onep/new/baseairouting/FLAW_REPORT.md) and [`ESCALATION.md`](file:///c:/onep/new/baseairouting/ESCALATION.md) are scheduled to be archived into `docs/audits/` and removed from the workspace root under clean-state protocol before `@coder` starts implementation.

---

## Complete Forward Roadmap (`Phase 1.0 → Phase 6`)

```mermaid
flowchart LR
    P0["Phase 0 + Phase 1A + Rebrand\n(COMPLETE: 160 Tests, OLMoE Parity)"] --> P10["Phase 1.0 (ACTIVE):\nLive WDDM-Safe Caps (imro Step 1)\ncuMemGetInfo + ResolvedBudget + kv_bytes"]
    P10 --> P1B["Phase 1B: Qwen3-30B-A3B MoE\n(Q4_K_M ~18.6 GB, ~3B Active, GQA + Pre-RoPE QK-Norm, 4-Tier IoRing)"]
    P1B --> P2["Phase 2: Batch-Union MoE\nGrouped Mini-GEMM, N-Gram/DSpark & Mode-E/A Guard"]
    P2 --> P3["Phase 3: Dual-Horizon Prefetch\nSchur/Hesitation + E-Core Markov/MLP + P-Core Rescue"]
    P3 --> P4["Phase 4: KV Compression & Scaling\nKIVI Q4/Q2, γ Restorer, Radix/HNSW (4K & 16K+)"]
    P4 --> P5["Phase 5: Triage, Stability & Voice\n8-16 Tok Deferral, Lyapunov, 32-Tok Keyframes & Lazy Audio"]
    P5 --> P6["Phase 6: Governor, Sandbox & UI\nHardwareGovernor, ModelOrchestrator, Gate & <150MB UI"]
```

---

## Current Active Phase — Phase 1.0: Live WDDM-Safe Caps (`imro` step 1, pulled forward)

**Goal:** Replace hardcoded VRAM/RAM/KV/runtime reserve literals (`768 MiB` WDDM reserve, `ram_free - 1 GiB`, `64 MiB` KV reserve, guessed `1–4 GiB` runtime RAM, and per-probe `nvidia-smi` spawns) with probe-derived, metadata-driven budgets (`ResolvedBudget` + `kv_bytes(...)`) and fast `cuMemGetInfo` VRAM probing in `sri-hal`, `doctor`, `budget`, and `TefqOlmoeEngine`.

**Out of Scope (Deferred to Phase 1B / Phase 2+):** TOML config (`~/.sri/config.toml`), presets, `HardwareGovernor`, `ModelOrchestrator`, `Qwen3-30B-A3B` kernels/engine generalization, `DoctorEngine::validate` clamp loop, `BsmEngine` removal, and `--features research` gating.

### Architecture & Data Flow

```mermaid
flowchart TD
    HAL_WIN["crates/sri-hal/src/windows_hal.rs\nOnceLock<CudaContext> -> ctx.mem_get_info()\nOnceLock<(u8, u8)> -> nvidia-smi PCIe once at startup"] -->|"total/free VRAM + PCIe gen/lanes"| HAL_LIB["crates/sri-hal/src/lib.rs\nos_reserve_vram_bytes(total)\nos_reserve_ram_bytes(total)\nHardwareProfile::{vram_ceiling_bytes, effective_vram_bytes, ...}"]
    HAL_LIB -->|"HardwareProfile + AP-01 / AP-04"| DOC["src/doctor.rs\nDoctorEngine::probe() + MemoryDiagnostics\n(zero WINDOWS_WDDM_RESERVE_BYTES)"]
    DOC -->|"DoctorReport / HardwareInfo"| BUD["src/budget.rs\nkv_bytes(layers, kv_heads, head_dim, ctx, KvDtype)\nResolvedBudget + ConstraintStrategyPlanner"]
    HAL_LIB -->|"live probe before GPU upload"| OLMOE["src/olmoe.rs\nTefqOlmoeEngine::load\nResolvedBudget + kv_bytes(..., ctx.clamp(1, 4096), F16)"]
    BUD -->|"ResolvedBudget"| OLMOE
```

### User Review Required (Start Gate — Phase 1.0 Edge Cases & Contract Decisions)

> [!IMPORTANT]
> **1. `sri::doctor` `effective_vram` Formula & `AP-01` (`>= 6 GiB`) Consistency (`src/doctor.rs` & `crates/sri-hal/src/lib.rs`)**
> Currently [`src/doctor.rs:104`](file:///c:/onep/new/baseairouting/src/doctor.rs#L104) and [`crates/sri-hal/src/lib.rs:90`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs#L90) compute `effective_vram = free_vram.saturating_sub(os_vram_reserve)`. On the RTX 5060 Laptop (`total_vram = 8,120 MiB`, `free_vram ≈ 7,045 MiB` = `6.88 GiB` with Windows DWM + CUDA context already active), raising `os_reserve_vram` from `768 MiB` to `~1,536–1,543 MiB` produces three distinct candidates:
> - **`free_vram - os_reserve_vram`:** `7,045 - 1,543 = 5,502 MiB` (`5.37 GiB`). This **double-counts** Windows DWM's ~1.05 GiB already missing from `free_vram`, **fails `AP-01 >= 6 GiB`** (`is_ready_for_moe = false` on the healthy reference laptop), and misses the `~6,584 MiB` ceiling target.
> - **`total_vram - os_reserve_vram` unconditionally:** `8,120 - 1,543 = 6,577 MiB` (`6.42 GiB`), but ignores heavy third-party GPU usage if `free_vram < 6,577 MiB` and can violate `effective_vram_bytes <= free_vram_bytes` ([`src/doctor.rs:589`](file:///c:/onep/new/baseairouting/src/doctor.rs#L589)).
> - **Recommended — Dual Field (`vram_ceiling = total_vram - os_reserve_vram`, `effective_vram = min(free_vram, vram_ceiling)`):**
>   - `vram_ceiling_bytes = total_vram - os_reserve_vram` (`~6,577 MiB` on `8,120 MiB`).
>   - `effective_vram_bytes = free_vram.min(vram_ceiling_bytes)` (`~6,577 MiB` = `6.42 GiB >= 6.00 GiB` on healthy RTX 5060 → **passes `AP-01`** and satisfies `effective_vram <= free_vram`, while still failing `AP-01` if third-party GPU apps push `free_vram < 6 GiB`!).
>   - Same dual invariant for host RAM: `ram_ceiling_bytes = total_ram - os_reserve_ram`, `effective_ram_bytes = free_ram.min(ram_ceiling_bytes)`.
>   - Requires updating `HardwareProfile::passes_minimum_floor()` (`crates/sri-hal/src/lib.rs:90`) to use `self.effective_vram_bytes()` and updating `sample_hw_profile` assertions in [`tests/budget_and_ap_enforcement.rs:62-85`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs#L62-L85) so both `ceiling < 6 GiB` and `free_vram < 6 GiB` trigger `AP-01` consistently with `DoctorEngine::probe()`.

> [!IMPORTANT]
> **2. Continuous `0.19 / 0.28` Formula vs. Rounded Reference Ceilings (`6,577 / 11,583 MiB` vs. `6,584 / 11,479 MiB`)**
> Evaluating `clamp(0.19 * total_vram, 768 MiB, 2048 MiB)` and `clamp(0.28 * total_ram, 2048 MiB, 8192 MiB)` on the reference machine (`8,120 MiB` VRAM, `16,087 MiB` RAM):
> - **Continuous exact formula (Recommended — matches `SRI_MASTER_ROADMAP.md` §3.6 `4504≈4608` and §3.9 `778 MiB` at 4 GiB):**
>   - `os_reserve_vram = 1,543 MiB` (`0.19 * 8120 = 1542.8`) → **`vram_ceiling = 6,577 MiB`** (vs `6,584 MiB` using `1.5 GiB = 1,536 MiB`, delta `7 MiB`).
>   - `os_reserve_ram = 4,504 MiB` (`0.28 * 16087 = 4504.36`) → **`ram_ceiling = 11,583 MiB`** (vs `11,479 MiB` using `4.5 GiB = 4,608 MiB`, delta `104 MiB`).
>   - On `4 GiB` (`4,096 MiB`): `778 MiB` reserve (`3,318 MiB` ceiling, exact §3.9 match); on `16/24 GiB`: `2,048 MiB` clamped reserve; on `32/64 GiB` RAM: `8,192 MiB` clamped reserve.
> - **Alternative:** Stepping reserves to 512 MiB multiples would yield exact `1,536 / 4,608 MiB` on ref, but would distort 4 GiB VRAM (`1,024 MiB` instead of `778 MiB`). This plan specifies the continuous formula unless you direct otherwise.

> [!IMPORTANT]
> **3. `kv_bytes(...)` Context Cap (`DEFAULT_KV_CTX_CAP = 4096`) & `F16` Sizing in `TefqOlmoeEngine::load`**
> - [`src/olmoe.rs:998`](file:///c:/onep/new/baseairouting/src/olmoe.rs#L998) currently hardcodes `kv_reserve = 64 MiB`. Calling `kv_bytes(layers, kv_heads, head_dim, ctx, KvDtype::F16)` from GGUF metadata without a context cap would reserve `24 GiB` on `256K`-context models (`Qwen3-30B-A3B`).
> - Phase 1.0 clamps the default KV reservation window to **`ctx = arch.context_length.clamp(1, 4096)`** with `KvDtype::F16` (matching §3.6 `max_ctx_tokens = 4096`, `kv_dtype = "f16"`):
>   - `OLMoE-1B-7B` (`16L, 16 KV heads, head_dim=128, ctx=4096, F16`): **`kv_reserve = 512 MiB`**. Total `DirectGPU` footprint (`~237 MiB` base + `~3,560 MiB` experts + `512 MiB` KV + `384 MiB` ctx/scratch ≈ `4,693 MiB`) still fits cleanly under `~6,577 MiB` `effective_vram`, preserving `DirectGPU` mode and 100% Phase 0 greedy parity. Under `--vram-cap-mb 1536 --ram-cap-mb 1024`, `hot_budget ≈ 659 MiB` still streams cleanly with bit-identical greedy output.
>   - `Qwen3-30B-A3B` (`48L, 4 KV heads, head_dim=128, ctx=4096, F16`): **`kv_reserve = 384 MiB`** (exact match to §1.6 / §3.1 / §3.8).
> - Note: `TefqOlmoeEngine::load` must probe `ResolvedBudget` **before** calling `OlmoeGpuRuntime::new()` and uploading `base_weights` ([`src/olmoe.rs:797-932`](file:///c:/onep/new/baseairouting/src/olmoe.rs#L797-L932)), eliminating the current ordering bug where `probe_live()` at line 969 reads `free_vram` *after* `resident_gpu_bytes` has already been allocated.

> [!NOTE]
> **4. Explicit `--vram-cap-mb` / `--ram-cap-mb` Override Semantics**
> When `--vram-cap-mb` or `--ram-cap-mb` is explicitly supplied on CLI (`sri generate`, `sri plan`, `sri can-run`, or `OlmoeLoadOptions`), OS reserve is **not** double-subtracted from the artificial test cap (`os_reserve = 0` inside the capped envelope), preserving [`test_cli_vram_and_ram_caps_e2e`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs#L221) and [`test_constraint_planner_no_128mb_floor_override_and_no_640mb_hardcode`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs#L131).

### Open Questions

- **Q1 (Rounding vs. Exact Reference Numbers):** Confirm continuous `clamp(0.19 * total_vram, 768 MiB, 2048 MiB)` & `clamp(0.28 * total_ram, 2048 MiB, 8192 MiB)` (`~6,577 / ~11,583 MiB` on `8,120 / 16,087 MiB` ref, vs. `~6,584 / ~11,479 MiB` in §3.1) is acceptable for the `sri doctor` exit gate.
- **Q2 (`effective_vram` Definition):** Confirm `effective_vram = min(free_vram, total_vram - os_reserve_vram)` (with `vram_ceiling = total_vram - os_reserve_vram`) so healthy RTX 5060 laptops pass `AP-01 >= 6 GiB` instead of failing at `5.37 GiB` under `free_vram - os_reserve_vram`.

---

### Proposed Changes (Dependency-Ordered Tasks)

#### Task 1.0.1: Shared Reserve Formulas & `HardwareProfile` Ceilings in `sri-hal`

##### `[MODIFY]` [`crates/sri-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs)
- Add shared constants and pure reserve functions (single source of truth for `windows_hal`, `doctor`, `budget`, and `olmoe`):
```rust
pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

pub fn os_reserve_vram_bytes(total_vram_bytes: u64) -> u64 {
    const MIN_BYTES: u64 = 768 * MIB;
    const MAX_BYTES: u64 = 2048 * MIB;
    ((total_vram_bytes as f64) * 0.19)
        .round()
        .clamp(MIN_BYTES as f64, MAX_BYTES as f64) as u64
}

pub fn os_reserve_ram_bytes(total_ram_bytes: u64) -> u64 {
    const MIN_BYTES: u64 = 2048 * MIB;
    const MAX_BYTES: u64 = 8192 * MIB;
    ((total_ram_bytes as f64) * 0.28)
        .round()
        .clamp(MIN_BYTES as f64, MAX_BYTES as f64) as u64
}
```
- Extend `impl HardwareProfile` with pure ceiling/effective accessors and update `passes_minimum_floor(&self)` (`L89`) to enforce `AP-01` against `self.effective_vram_bytes()`:
```rust
impl HardwareProfile {
    pub fn vram_ceiling_bytes(&self) -> u64 {
        self.total_vram_bytes.saturating_sub(self.os_vram_reserve_bytes)
    }
    pub fn effective_vram_bytes(&self) -> u64 {
        self.free_vram_bytes.min(self.vram_ceiling_bytes())
    }
    pub fn os_ram_reserve_bytes(&self) -> u64 {
        os_reserve_ram_bytes(self.total_ram_bytes)
    }
    pub fn ram_ceiling_bytes(&self) -> u64 {
        self.total_ram_bytes.saturating_sub(self.os_ram_reserve_bytes())
    }
    pub fn effective_ram_bytes(&self) -> u64 {
        self.free_ram_bytes.min(self.ram_ceiling_bytes())
    }
}
```
- Update [`test_ap04_tightened_pinned_cap`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs#L877) fixture (`os_vram_reserve_bytes: os_reserve_vram_bytes(8 * GIB)`) and add unit tests for `os_reserve_vram_bytes`, `os_reserve_ram_bytes`, and `HardwareProfile` ceiling/effective helpers across 4/8/16/24 GB VRAM and 16/32/64 GB RAM.

##### `[MODIFY]` [`crates/sri-hal/src/windows_hal.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/windows_hal.rs)
- Replace per-call `CudaContext::new(0)` + `nvidia-smi` subprocess spawning ([`L398-450`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/windows_hal.rs#L398-L450)):
  - Cache primary CUDA context once via `static CUDA_PROBE_CTX: OnceLock<Option<Arc<cudarc::driver::CudaContext>>> = OnceLock::new();` (`CudaContext::new(0).ok()`).
  - Cache PCIe gen & link width once at startup via `static PCIE_LINK_INFO: OnceLock<(u8, u8)> = OnceLock::new();` calling `query_nvidia_smi_pcie().unwrap_or((0, 0))` (never called again on hot path).
  - Add `pub fn try_query_live_cuda_vram_fast() -> Result<(u64, u64), String>` which obtains the cached `CudaContext` and calls `ctx.mem_get_info()` (which performs `ctx.bind_to_thread()?` + `cuMemGetInfo_v2` via `cudarc::driver::result::mem_get_info()`), returning `(total as u64, free as u64)`.
  - Update `try_query_live_cuda_vram() -> Result<(u64, u64, u8, u8), String>` to call `try_query_live_cuda_vram_fast()?` + `*PCIE_LINK_INFO.get_or_init(...)`.
  - **Delete `query_nvidia_smi_full()`** (`L433-450`) so `nvidia-smi` is never queried for `memory.total`/`memory.free` anywhere in `windows_hal.rs`.
- In `WindowsHardwareProbe::probe_live` (`L501`), replace `os_vram_reserve_bytes: 768 * 1024 * 1024` with `os_vram_reserve_bytes: crate::os_reserve_vram_bytes(total_vram_bytes)`.
- Add unit test in `windows_hal.rs` verifying `try_query_live_cuda_vram_fast()` succeeds across repeated calls (including from a spawned thread to verify `bind_to_thread()`), and `probe_live().os_vram_reserve_bytes == crate::os_reserve_vram_bytes(total_vram_bytes)`.

---

#### Task 1.0.2: Dynamic WDDM & RAM Reserves/Ceilings in `DoctorEngine`

##### `[MODIFY]` [`src/doctor.rs`](file:///c:/onep/new/baseairouting/src/doctor.rs)
- **Remove** `pub const WINDOWS_WDDM_RESERVE_BYTES: usize = 768 * 1024 * 1024;` (`L78`) and update `OsDriverModel::WindowsWddm` doc comment (`L17`). Ensure zero hits for `768 * 1024 * 1024` in `src/doctor.rs`.
- Add helper associated functions on `DoctorEngine`:
  - `pub fn os_reserve_vram_bytes(total_vram_bytes: usize) -> usize` → delegates to `sri_hal::os_reserve_vram_bytes`.
  - `pub fn os_reserve_ram_bytes(total_ram_bytes: usize) -> usize` → delegates to `sri_hal::os_reserve_ram_bytes`.
- Extend `MemoryDiagnostics` (`L41-48`) additively (preserving all existing field names for JSON compatibility with [`src/server.rs:2181`](file:///c:/onep/new/baseairouting/src/server.rs#L2181)):
```rust
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryDiagnostics {
    pub total_ram_bytes: usize,
    pub free_ram_bytes: usize,
    pub os_ram_reserve_bytes: usize,
    pub ram_ceiling_bytes: usize,
    pub effective_ram_bytes: usize,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub wddm_reserve_bytes: usize,
    pub vram_ceiling_bytes: usize,
    pub effective_vram_bytes: usize,
}
```
- Update `DoctorEngine::probe()` (both the Windows `probe_live()` path at `L85-167` and the fallback path at `L169-253`) and `DoctorEngine::probe_memory(driver)` (`L317-338`):
  - Compute `wddm_reserve_bytes` via `Self::os_reserve_vram_bytes(total_vram_bytes)` for `WindowsWddm` (keeping `LINUX_TCC_RESERVE_BYTES` for Linux TCC, `512 MiB` WSL2, `256 MiB` generic).
  - Compute `vram_ceiling_bytes = total_vram_bytes.saturating_sub(wddm_reserve_bytes)` and `effective_vram_bytes = free_vram_bytes.min(vram_ceiling_bytes)`.
  - Compute `os_ram_reserve_bytes = Self::os_reserve_ram_bytes(total_ram_bytes)`, `ram_ceiling_bytes = total_ram_bytes.saturating_sub(os_ram_reserve_bytes)`, and `effective_ram_bytes = free_ram_bytes.min(ram_ceiling_bytes)`.
  - Enforce `min_wddm = Self::os_reserve_vram_bytes(memory.total_vram_bytes)` at `L194-197`.
  - Populate `recommended_settings` with `"wddm_reserve_mb"`, `"vram_ceiling_mb"`, `"ram_reserve_mb"`, `"ram_ceiling_mb"`, and `"ap04_max_stage_mb"`.
- Update `run_doctor_cli()` (`L456-513`) to print MiB reserves and SRI ceilings (`VRAM Ceiling: {} MiB ({:.2} GiB) | WDDM OS Reserve: {} MiB | Effective VRAM: {} MiB`, and `RAM Ceiling: {} MiB ({:.2} GiB) | OS Reserve: {} MiB | Effective RAM: {} MiB`).
- Update `src/doctor.rs` tests (`L580-613`):
  - `test_doctor_probe_succeeds`: assert `effective_vram_bytes <= vram_ceiling_bytes`, `effective_ram_bytes <= free_ram_bytes`, `effective_ram_bytes <= ram_ceiling_bytes`.
  - `test_doctor_wddm_safety_margin_enforced`: assert `wddm_reserve_bytes >= DoctorEngine::os_reserve_vram_bytes(report.memory.total_vram_bytes)` and `wddm_reserve_bytes >= (768 * sri_hal::MIB as usize)`.

---

#### Task 1.0.3: `ResolvedBudget`, `kv_bytes(...)`, and Literal Cleanup in `src/budget.rs`

##### `[MODIFY]` [`src/budget.rs`](file:///c:/onep/new/baseairouting/src/budget.rs)
- Add `KvDtype` & `kv_bytes` (aligned up to `4096` bytes when `> 0`, returning exact `384 MiB` for Qwen3-30B-A3B @ 4096 ctx F16 and exact `512 MiB` for OLMoE-1B-7B @ 4096 ctx F16):
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    F32,
    F16,
    Q8_0,
    KiviQ4Q2,
}

pub fn kv_bytes(
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    ctx: usize,
    dtype: KvDtype,
) -> usize
```
- Add `BudgetModelSpec` and `ResolvedBudget`:
```rust
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetModelSpec {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub context_len: usize,
    pub kv_dtype: KvDtype,
    pub base_gpu_bytes: usize,
    pub total_expert_bytes: usize,
    pub host_embd_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBudget {
    pub total_vram_bytes: usize,
    pub total_ram_bytes: usize,
    pub free_vram_bytes: usize,
    pub free_ram_bytes: usize,
    pub os_reserve_vram_bytes: usize,
    pub os_reserve_ram_bytes: usize,
    pub vram_ceiling_bytes: usize,
    pub ram_ceiling_bytes: usize,
    pub effective_vram_bytes: usize,
    pub effective_ram_bytes: usize,
    pub kv_reserve_bytes: usize,
    pub cuda_ctx_bytes: usize,
    pub landing_bytes: usize,
    pub scratch_bytes: usize,
    pub runtime_vram_buffers_bytes: usize,
    pub stage_bytes: usize,
    pub host_base_bytes: usize,
    pub host_kv_spill_bytes: usize,
    pub ram_slack_bytes: usize,
    pub hot_cap_bytes: usize,
    pub warm_cap_bytes: usize,
}
```
- Provide constructors on `ResolvedBudget`:
  - `ResolvedBudget::resolve_envelope(total_vram_bytes, free_vram_bytes, total_ram_bytes, free_ram_bytes, is_wddm, spec: &BudgetModelSpec) -> Self`
    - Computes `os_reserve_vram_bytes` (`sri_hal::os_reserve_vram_bytes` on WDDM, `128 MiB` otherwise) and `os_reserve_ram_bytes` (`sri_hal::os_reserve_ram_bytes`).
    - Computes `vram_ceiling_bytes`, `ram_ceiling_bytes`, `effective_vram_bytes = free_vram_bytes.min(vram_ceiling_bytes)`, `effective_ram_bytes = free_ram_bytes.min(ram_ceiling_bytes)`.
    - Computes `kv_reserve_bytes = kv_bytes(...)`, `stage_bytes = ap04_stage_cap_bytes(free_ram_bytes)` (clamped for small VRAM/RAM or `0` when all weights + KV + runtime buffers fit in `effective_vram_bytes` for `DirectGPU`).
    - Computes runtime buffers following `SRI_MASTER_ROADMAP.md` §3.2 / §3.8 V3 (`cuda_ctx = 320 MiB` when GPU active else `0`, `landing = 128 MiB` when streaming else `0`, `scratch = 64 MiB`, scaled down proportionally only if `effective_vram_bytes` is an explicit sub-1 GiB synthetic cap) and `hot_cap_bytes = effective_vram_bytes.saturating_sub(spec.base_gpu_bytes + runtime_vram_buffers_bytes)`.
    - Computes host RAM allocations following §3.3 / §3.8 V4 (`host_base_bytes = 192 MiB + spec.host_embd_bytes` scaled safely on tiny envelopes, `ram_slack_bytes = 512 MiB` scaled safely on sub-2 GiB envelopes, `warm_cap_bytes = effective_ram_bytes.saturating_sub(host_base_bytes + stage_bytes + host_kv_spill_bytes + ram_slack_bytes)`).
  - `ResolvedBudget::resolve_with_caps(hw: &HardwareInfo, spec: &BudgetModelSpec, vram_cap_mb: Option<usize>, ram_cap_mb: Option<usize>) -> Self`:
    - When `vram_cap_mb` is `Some(mb)`, caps VRAM strictly to `mb * MIB` with `os_reserve_vram_bytes = 0` and `cuda_ctx_bytes = 0` (artificial test cap).
    - When `ram_cap_mb` is `Some(mb)`, caps RAM strictly to `mb * MIB` with `os_reserve_ram_bytes = 0` and zero extra slack subtraction so `--ram-cap-mb` equals exact WARM+host ceiling.
    - When `None`, uses live `hw` fields + `resolve_envelope`.
- Extend `HardwareInfo` (`L168-190`) additively with `#[serde(default)] pub os_ram_reserve_bytes: usize,` populated from `d.memory.os_ram_reserve_bytes` in `From<&DoctorReport>`.
- Clean up every hardcoded literal in `ConstraintStrategyPlanner` (`L249-631`) and `resolve_cli_hw_and_meta` / `run_plan_cli` (`L755-865`):
  - Add `infer_kv_geometry(meta: &ModelMetadata) -> (usize, usize)` (handling `MHA`, `GQA` including optional `attn_k.weight` tensor shape, `MQA`, `MLA`).
  - Replace `available_ram = hw.ram_free_bytes.saturating_sub(1024 * 1024 * 1024)` (`L255`, `L602`, `L838`) with `ResolvedBudget::available_ram_bytes(hw)` (`hw.ram_free_bytes.min(hw.ram_total_bytes.saturating_sub(effective_ram_reserve))`, respecting `os_ram_reserve_bytes == 0` when `--ram-cap-mb` was passed).
  - Replace guessed host runtime RAM constants (`2 * 1024 * 1024 * 1024` at `L290`, `1024 * 1024 * 1024` at `L329`, `4 * 1024 * 1024 * 1024` at `L536`) with `budget.host_runtime_ram_bytes()` (process base + `host_embd_bytes` + `kv_bytes`).
  - Replace arbitrary `hot_cache_target` ceilings (`4 * 1024 * 1024 * 1024` at `L370`, `L492`; `3 * 1024 * 1024 * 1024` at `L442`) with `effective_vram.saturating_sub(vram_base).min(est.weight_bytes_*)` (keeping `vram_base` for `tefq_iq2_4tier` and `tefq_looped_moe_bsm` free of unexpected runtime padding so [`test_constraint_planner_no_128mb_floor_override_and_no_640mb_hardcode`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs#L131) stays 100% green).
  - Replace hardcoded KV / warm literals (`L374-375`, `L444-445`, `L495` `1536 * 1024 * 1024`, `L498` `.min(6 * 1024 * 1024 * 1024)`) with `kv_bytes(meta.num_layers, kv_heads, head_dim, meta.context_length.clamp(1, 1024), KvDtype::F16)` and unclamped `available_ram.saturating_sub(min_kv_ram).min(est.weight_bytes_iq2)`.
  - Update `resolve_cli_hw_and_meta` (`L779-783`): when `--ram-cap-mb` is supplied, set `hw.os_ram_reserve_bytes = 0` and cap `hw.ram_free_bytes` & `hw.ram_total_bytes` to `warm_cap_bytes` (eliminating `saturating_add(1024 * 1024 * 1024)` at `L781`).
  - Update existing `src/budget.rs` unit tests (`L1028` fixture comment/values if needed so `os_ram_reserve_bytes: 0` is set on synthetic `--ram-cap-mb` test fixture).

---

#### Task 1.0.4: Wire `ResolvedBudget` & `kv_bytes(...)` into `TefqOlmoeEngine::load`

##### `[MODIFY]` [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs)
- Compute `resident_gpu_bytes` estimate from `manifest.base_weights` (`output.weight` + `blk.{l}.attn_{q,k,v,output}.weight`) and `host_resident_bytes` (`token_embd.weight`) + `total_expert_bytes` + `max_expert_bytes` from `manifest.shards` **before** calling `OlmoeGpuRuntime::new()` and uploading matrices to GPU (`L794-932`), so `probe_live()` observes clean pre-allocation `free_vram_bytes`.
- Replace `L966-1026`:
  - Probe live hardware via `WindowsHardwareProbe.probe_live()` (Windows) or `DoctorEngine::probe()` (non-Windows / fallback), construct `HardwareInfo` + `BudgetModelSpec` (`num_layers`, `num_kv_heads`, `head_dim`, `context_len = arch.map_or(4096, |a| a.context_length.clamp(1, 4096))`, `kv_dtype = KvDtype::F16`, `base_gpu_bytes`, `total_expert_bytes`, `host_embd_bytes`), and call `ResolvedBudget::resolve_with_caps(&hw, &spec, opts.vram_cap_mb, opts.ram_cap_mb)`.
  - Set `let kv_reserve = budget.kv_reserve_bytes;` (eliminating hardcoded `let kv_reserve = 64 * 1024 * 1024;` at `L998`).
  - Eliminate duplicated `256 * 1024 * 1024` fallback stage caps (`L980`, `L990`) by deriving `ap04_cap` via `crate::budget::ap04_stage_cap_bytes(hw.ram_free_bytes)`.
  - Check `is_direct_gpu` using `gpu.is_some() && opts.vram_cap_mb.is_none() && opts.ram_cap_mb.is_none() && budget.effective_vram_bytes >= resident_gpu_bytes + total_expert_bytes + kv_reserve + budget.cuda_ctx_bytes + budget.scratch_bytes`.
  - When streaming (`!is_direct_gpu`), size `stage_bytes`, `hot_capacity`, and `warm_capacity` from `budget` (respecting explicit `--vram-cap-mb` / `--ram-cap-mb` when provided).
- Ensure `Select-String -Path src\doctor.rs,src\olmoe.rs -Pattern "768 \* 1024 \* 1024|64 \* 1024 \* 1024"` returns **zero matches**.

---

#### Task 1.0.5: Consistent `AP-01` & Envelope Table Verification Tests

##### `[MODIFY]` [`tests/budget_and_ap_enforcement.rs`](file:///c:/onep/new/baseairouting/tests/budget_and_ap_enforcement.rs)
- Update `test_ap01_hardware_floor_matrix_and_doctor_consistency` (`L61-95`) so `sample_hw_profile` tests both `AP-01` VRAM failure causes explicitly under `effective_vram = min(free_vram, total_vram - os_reserve_vram)`:
  1. Hardware ceiling breach (`total_vram = 6 * GIB + os_reserve - 1`, `free_vram = total_vram`) → `AP-01` fails.
  2. Live free VRAM breach (`total_vram = 8 * GIB`, `os_reserve = os_reserve_vram_bytes(8 * GIB)`, `free_vram = 6 * GIB - 1`) → `AP-01` fails.
  3. Exact boundary pass (`total_vram = 6 * GIB + os_reserve`, `free_vram = 6 * GIB`, `free_ram = 4 * GIB`) → `AP-01` passes.
  4. Free RAM `< 4 GiB` → `AP-01` fails.
  5. `DoctorEngine::probe()` consistency check (`doc.is_ready_for_moe == ((doc.memory.effective_vram_bytes as u64) >= 6 * GIB && (doc.memory.free_ram_bytes as u64) >= 4 * GIB)`) remains strict and unchanged.
- Keep `test_ap04_*`, `test_constraint_planner_*`, `test_no_640mb_hardcode_*`, and `test_cli_vram_and_ram_caps_e2e` completely intact with zero relaxed assertions.

##### `[NEW]` [`tests/budget_resolve.rs`](file:///c:/onep/new/baseairouting/tests/budget_resolve.rs)
- Add comprehensive table-driven tests verifying `ResolvedBudget` and `kv_bytes` across hardware matrices:
  1. **4 / 8 / 16 / 24 GB GPU × 16 / 32 / 64 GB RAM matrix:** Verify `os_reserve_vram_bytes` clamps `[768 MiB, 2048 MiB]` (`778 MiB` at 4 GiB, `1,556 MiB` at 8 GiB, `2,048 MiB` at 16/24 GiB) and `os_reserve_ram_bytes` clamps `[2048 MiB, 8192 MiB]` (`4,588 MiB` at 16 GiB, `8,192 MiB` at 32/64 GiB), `vram_ceiling + os_reserve_vram == total_vram`, `ram_ceiling + os_reserve_ram == total_ram`, `hot_cap + base_gpu + runtime_buffers <= effective_vram`, and `warm_cap + host_base + stage + host_kv_spill + slack <= effective_ram`.
  2. **Reference machine envelope (`8,120 MiB` VRAM, `7,045 MiB` free VRAM, `16,087 MiB` RAM, `12,000 MiB` free RAM):** Verify `vram_ceiling_bytes` (`~6,577 MiB`), `ram_ceiling_bytes` (`~11,583 MiB`), `effective_vram_bytes` passes `AP-01 >= 6 GiB`, `OLMoE-1B-7B` fits `DirectGPU`, and `Qwen3-30B-A3B` gets `~4.7 GB` `HOT` + `~6–9 GB` `WARM`.
  3. **Constrained `free_vram` / `free_ram` clamping:** Verify `effective_vram <= free_vram` and `effective_ram <= free_ram` when third-party apps consume memory below the static ceiling.
  4. **`kv_bytes(...)` metadata accuracy:** Verify `OLMoE` (`16L, 16 KV, 128, 4096, F16 = 512 MiB`), `Qwen3-30B-A3B` (`48L, 4 KV, 128, 4096, F16 = 384 MiB`), `Q8_0`, `KiviQ4Q2`, and `4096`-aligned non-zero behavior + `0` on zero inputs.
  5. **Explicit cap overrides (`--vram-cap-mb 1536 --ram-cap-mb 1024`):** Verify OS reserve is not double-subtracted and `hot_cap` / `warm_cap` stay bounded within the requested caps.

---

### Verification Plan (Phase 1.0 Exit Gate)

#### 1. Static Safety, Lint, & Removed-Literals Checks
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used
cargo clippy --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
Select-String -Path "src\doctor.rs","src\olmoe.rs" -Pattern "768 \* 1024 \* 1024|64 \* 1024 \* 1024"
Select-String -Path "src\budget.rs" -Pattern "ram_free_bytes\.saturating_sub\(1024 \* 1024 \* 1024\)|1536 \* 1024 \* 1024"
```
- **Expected:** All `clippy` commands exit `0` with zero warnings; both `Select-String` checks return zero matches.

#### 2. Unit & Integration Test Suite (`160+` Tests Passing)
```powershell
cargo test --workspace
```
- **Expected:** `160+` tests pass (`0` failed, `0` ignored), including `tests/budget_resolve.rs` and `tests/budget_and_ap_enforcement.rs`.

#### 3. Live CLI Ceilings & OLMoE Parity Verification
```powershell
cargo build --workspace --release
.\target\release\sri.exe doctor

# OLMoE greedy output must remain token-identical to Phase 0 baseline in both direct and capped runs
.\target\release\sri.exe generate --model "C:\onep\models\olmoe_tefq" --prompt "def binary_search(arr, target):" --max-tokens 24 --greedy
.\target\release\sri.exe generate --model "C:\onep\models\olmoe_tefq" --vram-cap-mb 1536 --ram-cap-mb 1024 --prompt "def binary_search(arr, target):" --max-tokens 24 --greedy
```
- **Expected:**
  - `sri doctor` prints dynamic MiB reserves & SRI ceilings (`~6,577 MiB` / `~11,583 MiB` continuous vs `6,584 / 11,479 MiB` ref target) and `Overall Status: READY FOR MoE INFERENCE`.
  - Direct OLMoE run stays in `mode=DirectGPU` with token-identical greedy output; capped OLMoE run stays in `mode=Capped4TierIoRing` with token-identical greedy output and zero Error 87.
  - Refresh knowledge graph after code edits: `C:\onep\graphify\.venv\Scripts\graphify.exe update .`.

---

## Phase 1B: `Qwen3-30B-A3B` / `Qwen3.6-35B-A3B` Unpruned MoE Streaming Engine (`Q4_K_M`, `~18–22 GB`) *(Queued Next — Follows Phase 1.0)*

### Start Gate Calibration & Critical Deltas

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
> **Throughput Target Calibration on `6.58 GiB` VRAM Ceiling + `15.71 GB` RAM**
> Because `Qwen3-30B-A3B` `Q4_K_M` (`~18.6 GB`) exceeds `~6.58 GiB` VRAM ceiling by `~2.8×`, **full-model Direct VRAM** residency only fits on `>= 24 GB` VRAM GPUs (or on `OLMoE-1B-7B` at `3.92 GiB`). On the RTX 5060 + `15.71 GB` RAM laptop target, Phase 1B distinguishes two verifiable regimes:
> - **Direct / Hot-Working-Set Resident (`> 30–40 tok/s`):** All attention/norms/routers/LM-head (`~880 MiB`) + active expert working set (`~4.75 GB` `HOT` VRAM holding `~1,760` experts) execute without `WARM`/`COLD` misses (or full `DirectGPU` on `OLMoE-1B-7B` at `57–67 tok/s`), using GPU-side attention/QKV/LM-head PTX execution to eliminate per-layer CPU-GPU sync stalls across `48` layers.
> - **Bounded 4-Tier Streaming (`> 12–18 tok/s`):** `~4.75 GB` `HOT` VRAM (`~28.6%` of `6,144` experts) + `~9.2–11.5 GB` `WARM` host RAM (`~55–65%` of experts with **exclusive tiering + async D2H demotion** per `SRI_MASTER_ROADMAP.md` §3.3) + `COLD` NVMe `WindowsIoRingStorage` (`FILE_FLAG_NO_BUFFERING`, `AP-04` `stage_sub_chunks`) + `PayloadBenchmark`-calibrated DDR5 P-core AVX2 cold rescue.

### Phase 1B Open Question

- **Checkpoint Selection for Pre-Gate 1B Download:** Recommend downloading **`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`)** (or **`unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` (`Q4_K_M`, `~18.6 GB`)**) into `C:\onep\models\qwen3-30b-a3b\` for Pre-Gate 1B, as both share the exact `qwen3moe` `Q4_K_M` layout (`48` layers, `128` experts, `top_k = 8`, `head_dim = 128`) and Coder-Instruct directly targets the 3 coding tasks. Confirm if a specific HF quantizer (`unsloth` vs `bartowski` vs `Qwen`) is preferred before executing the download.

---

### Phase 1B Global Constraints & Review Focus

#### Global Constraints
- **Hardware Floor (`AP-01`):** `>= 6 GiB` effective VRAM (`~6.58 GiB` on RTX 5060 Laptop) and `>= 4 GiB` free host RAM (`15.71 GB` total RAM).
- **Pinned Stage Cap (`AP-04`):** `stage_ring_bytes <= min(512 MiB, 0.08 * free_ram)` (clamped `<= 256 MiB` when `free_ram <= 6 GiB`), sub-chunked via `sri_hal::stage_sub_chunks`.
- **Page-Aligned Zero-Loss Storage:** `DirectIoReader` (`4 MiB` `FILE_FLAG_NO_BUFFERING`) → `4096`-byte page-aligned `.tefq` (`u64` byte offsets throughout for `> 4 GiB` files); zero lossy re-quantization; zero Win32 Error 87.
- **No Unapproved Dependency / Safety Regressions:** Zero non-test `.unwrap()` / `.expect()`, zero `#[allow(...)]` lint suppressions, `cargo clippy --workspace --all-targets -- -D warnings` clean.
- **No Recurrent Looped Execution on Pretrained Checkpoints:** `is_looped` strictly rejected on `qwen3moe` and `olmoe`.
- **Backward Compatibility:** All Phase 1A `OLMoE-1B-7B` (`olmoe`) behavior, CLI commands, and 160+ existing workspace tests remain 100% passing.

#### Review Focus (Top 5 Failure Modes & Edge Cases)
1. **Offset Overflow & Unaligned Reads Above `4 GiB` in `experts.tefq`:** An `18.6 GB` `experts.tefq` exceeds `u32::MAX` (`4.29 GB`). Any `u32` truncation in `DirectIoStreamReader`, `ColdIoRingReader`, or `ShardDescriptor.offset` would silently corrupt experts beyond `4 GiB` → pinned by unit tests with `> 4 GiB` synthetic/sparse offsets and strict `u64` `IoReadRequest::file_offset`.
2. **`head_dim != hidden_size / num_heads` & Per-Head `q_norm`/`k_norm` Shape Mismatch:** `Qwen3-30B-A3B` (`hidden_size = 2048`, `num_heads = 32`, `head_dim = 128`) breaks `hidden_size / num_heads` (`64`). Norming full `q[4096]` with `attn_q_norm[128]` panics or corrupts logits → pinned by shape-dispatch unit tests for both `OLMoE` (full-dim `[2048]`) and `Qwen3` (per-head `[128]`).
3. **Top-K Softmax Normalization (`norm_topk_prob = true` vs `false`):** Omitting Top-8 renormalization scales MoE FFN outputs by $\sum_{i=1}^8 p_i < 1$, causing immediate greedy divergence against `llama-cli.exe` → pinned by explicit unit parity test + live `llama-cli.exe` greedy comparison.
4. **WARM Cache Eviction Thrashing on `6.58 GiB` VRAM + `15.71 GB` RAM:** Dropping evicted `HOT` experts instead of retaining/demoting them into `WARM` triggers repeated cold NVMe reads → pinned by **exclusive tiering with async D2H demotion** test (`SRI_MASTER_ROADMAP.md` §3.3 / line 631) confirming `0` redundant cold reads for experts within `HOT + WARM` capacity (`84.2%` unique coverage).
5. **Non-`Q4_K` Base Tensor Dtypes (`Q5_K` / `Q8_0` / `F16` / `BF16`) & Qwen2 ChatML Control Tokens:** A `Q4_K_M` GGUF using `Q5_K` on `attn_v`/`token_embd` or `<|im_start|>`/`<|im_end|>` tokens must neither fail load nor split special tokens into byte fragments → pinned by `Q5_K` dequant/matvec GGML parity test and `qwen2` + `token_type` tokenizer ID test against `llama-tokenize.exe`/`llama-cli.exe`.

---

### Phase 1B Architecture & Storage Design

```mermaid
flowchart TB
    GGUF["Qwen3-30B-A3B Q4_K_M GGUF (~18.6 GB)\n(48L, 128E, Top-8, GQA 32Q/4KV head_dim=128)"] -->|"4 MiB DirectIoReader\n(FILE_FLAG_NO_BUFFERING)"| CONV["4096-Aligned .tefq Pack\nbase_weights.bin (~1.05 GB)\nexperts.tefq (~17.5 GB, 6144 packs)\nmanifest.json (u64 offsets, token_types)"]
    CONV --> RES["4-Tier Adaptive Residency Manager"]
    subgraph GPU ["HOT Tier: RTX 5060 VRAM (~6.58 GiB Ceiling)"]
        BASE["Resident Base Weights (~880 MiB)\n48L Attn QKV/O + Norms + Routers + LM Head"]
        KV["GQA KV Cache (384 MiB @ 4K F16)\n4 KV heads x 128 head_dim x 48L"]
        STAGE["AP-04 STAGE Ring / Landing (128 MiB)\nsri_hal::stage_sub_chunks Ping-Pong"]
        HOTEXP["HOT Experts (~4,752 MiB)\n~1,760 Experts (~28.6%)\nQ4_K / Q6_K PTX Warp Kernels"]
    end
    subgraph RAM ["WARM Tier: Host DDR5 RAM (~11.48 GiB Ceiling)"]
        EMBD["Host token_embd.weight (~256 MiB)"]
        WARMEXP["Exclusive WARM Cache (~9,216 MiB)\n~3,413 Experts (55.6%) via Async D2H"]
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
    WARMEXP <-->|"Exclusive Promote / Async D2H Demote"| HOTEXP
    WARMEXP -->|"Multi-Miss CPU Rescue"| CPU_RESCUE
```

#### 1. Model Topology (`Qwen3-30B-A3B` / `qwen3moe`)
- **Scale & Sparsity:** `~30.5B` total parameters (`~18.6 GB` in `Q4_K_M`), **`~3.3B` active parameters per token** (`48` layers, `hidden_size = 2048`, `moe_intermediate_size = 768`, `128` routed experts/layer, `0` shared experts, `top_k = 8`).
- **Attention & Pre-RoPE QK-Norm:** Standard GQA (`KvStrategy::StandardGqa`) with `32` query heads, `4` KV heads (`8:1` GQA), **`head_dim = 128`** (`q_dim = 4096`, `kv_dim = 512`), `rms_norm_eps = 1e-6`, NeoX split-half RoPE (`rope_theta = 1_000_000.0` / `10_000_000.0` parsed from GGUF KV), and **100% reused pre-RoPE `q_norm`/`k_norm`**, dynamically dispatched by tensor shape (`len == head_dim` per-head RMSNorm for `qwen3moe`; `len == q_dim`/`kv_dim` full-vector RMSNorm for `olmoe`).
- **Routing:** `RoutingFunc::SoftmaxTopK` over `128` experts with **`norm_topk_prob = true`** (renormalizing Top-8 weights so $\sum_{i \in \text{Top-8}} w_i = 1.0$).

#### 2. Quantization & Compute Kernels
- **Clean Unpruned `Q4_K_M` / `Q4_K_S`:** Reuses Phase 1A verified GGML **`Q4_K` (`144 B / 256`)** and **`Q6_K` (`210 B / 256`)** 32-lane warp PTX GEMV kernels (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`) and AVX2/CPU equivalents (`matvec_q4_k_cpu`, `matvec_q6_k_cpu`) **directly**. Zero `IQ1_M`, `IQ2_XXS`, `mHC`, `CSA2`, or `Engram` kernels are required.
- **Mixed-Quant Base & Expert Support:** Generalize `ExpertCatalogEntry` and `MatrixWeight` to store per-tensor `WeightDtype` (`F32 | F16 | Q4_K | Q5_K | Q6_K | Q8_0`), adding exact GGML `block_q5_K` (`176 B / 256`) dequant/matvec + `Q8_0`/`F16`/`BF16` row embedding lookups so any upstream `Q4_K_M` / `Q4_K_S` tensor mix loads cleanly without re-quantization.
- **48-Layer Direct / Resident Sync Elimination:** Keep `attn_q`, `attn_k`, `attn_v`, `attn_output`, `output.weight`, and `HOT` experts GPU-resident (`TefqGpuRuntime`), pipelining GPU RMSNorm/RoPE/attention PTX execution (`rms_norm_f32_warp`, `rope_neox_f32`, `attn_decode_gqa_f32`) to eliminate per-layer CPU-GPU sync stalls across `48` layers so `48`-layer execution meets `> 30–40 tok/s` when active experts are `HOT`-resident.

#### 3. Storage & 4-Tier Streaming Residency (`~6.58 GiB` VRAM Ceiling + `~11.48 GiB` RAM Ceiling + NVMe)
- **Offline Conversion:** 4 MiB sequential `DirectIoReader` (`FILE_FLAG_NO_BUFFERING`) streams `Q4_K_M` GGUF into 4096-byte page-aligned `base_weights.bin` + `experts.tefq` + `manifest.json` using strict `u64` byte offsets (`> 4 GiB` safe). Each `Qwen3-30B-A3B` `[W1, W3, W2]` expert blob is `2.53 MiB` (all `Q4_K`) to `2.92 MiB` (`Q4_K + Q6_K`), naturally aligned to `4096` bytes.
- **4-Tier Residency Budgeting:**
  - **`HOT` (VRAM, `~6,584 MiB` ceiling):** `base_weights.bin` attention/norms/routers/LM-head (`~880 MiB`, keeping `token_embd.weight` in host RAM) + `kv_bytes(48, 4, 128, 4096, F16)` (`384 MiB`) + `cuda_ctx` (`320 MiB`) + `landing` (`128 MiB`) + `scratch` (`64 MiB`) → leaves **`~4,752 MiB`** VRAM for **`~1,760` `HOT` experts (`~28.6%` of `6,144`)**.
  - **`WARM` (Host RAM, `~11,479 MiB` ceiling):** Holds **`~3,413` experts (`55.6%`)** in **`~9,216 MiB`** with **exclusive tiering and async D2H demotion** (`HOT + WARM = 84.2%` unique expert coverage) plus `PayloadBenchmark::evaluate_multi_miss_layer_latency`-driven P-core AVX2 `SpinBarrier` cold rescue.
  - **`COLD` (NVMe SSD `.tefq`):** Registered `WindowsIoRingStorage` (`FILE_FLAG_NO_BUFFERING`, `QD <= 48`) batched via `sri_hal::stage_sub_chunks` into the `AP-04` double-buffered `STAGE` ring.

---

### Phase 1B Proposed Changes (Dependency-Bounded Tasks)

#### Task 1B.0: Mandatory Pre-Gate 1B Verification (`llama-cli.exe` & `llama-bench.exe` Baseline)
> **Hard Gate:** Must pass **3 / 3** coding tasks with **0 infinite repetition loops** under strict greedy `--temp 0.0` **before** `@coder` modifies any Phase 1B Rust model code.

- **Artifact Acquisition:** Download `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, `~18.6 GB`) or `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` (`Q4_K_M`, `~18.6 GB`) to `C:\onep\models\qwen3-30b-a3b\`.
- **Pre-Gate 1B Harness (`C:\onep\tools\llama\llama-cli.exe`):**
  - Run the exact 3 coding prompts (C++20 Lock-Free SPSC Ring Buffer, Rust Dijkstra with `BinaryHeap`, Python GGUF v3 binary parser) with `-c 2048 -n 256 --temp 0.0 -ngl <safe_vram_layers> --single-turn --no-warmup` (using bounded OS mmap / safe `-ngl` within `~6.58 GiB` VRAM ceiling).
  - Save outputs under `tests/pre_gate_1b_qwen3_outputs/task{1_concurrency,2_algorithms,3_systems}.txt` and capture `llama-bench.exe` (`pp512`, `tg128`) baselines across bounded `-ngl` sweeps.

---

#### Task 1B.1: Model Inspection, `ModelSpec`, & `> 4 GiB` Direct-I/O GGUF → `.tefq` Contracts
**Files:**
- `[MODIFY]` [`crates/sri-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/sri-hal/src/lib.rs)
- `[MODIFY]` [`src/inspect.rs`](file:///c:/onep/new/baseairouting/src/inspect.rs)
- `[MODIFY]` [`src/convert.rs`](file:///c:/onep/new/baseairouting/src/convert.rs)
- `[MODIFY]` [`src/doctor.rs`](file:///c:/onep/new/baseairouting/src/doctor.rs)

**Interfaces & Changes:**
1. **`crates/sri-hal/src/lib.rs`:**
   - Extend `ModelSpec` with `head_dim: usize` and `norm_topk_prob: bool`, plus factory constructors `ModelSpec::olmoe_1b_7b()` and `ModelSpec::qwen3_30b_a3b()` (`48` layers, `hidden_dim = 2048`, `expert_ffn_dim = 768`, `vocab_size = 151936`, `native_context_len = 262144`, `num_routed_experts = 128`, `top_k = 8`, `head_dim = 128`, `norm_topk_prob = true`, `pre_rope_qk_norm = true`, `kv_strategy = KvStrategy::StandardGqa`, `routing_func = RoutingFunc::SoftmaxTopK`). Delete `ComputeBackend` trait (`SRI_MASTER_ROADMAP.md` line 638).
2. **`src/inspect.rs`:**
   - Update `gguf_type_to_string` to cover `Q5_K` (`13`), `Q8_K` (`15`), `IQ1_M` (`29`), `BF16` (`30`), and extend `GgufInspector::inspect_file` KV/tensor bounds (`kv_count.min(8192)`, `tensor_count.min(16384)`).
   - Update `ArchitectureRegistry::classify_from_gguf` to read `{arch}.attention.key_length` (`head_dim`, fixing `inspect.rs:909`), `{arch}.vocab_size` / token array length (`151936` instead of hardcoded `32000`), and `{arch}.expert_weights_norm`.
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
   - Remove hardcoded `DeepSeek-V4.1-Flash` default fallback path in `run_phase0_cli` (`line 524`); require `--shard <path>` explicitly (`SRI_MASTER_ROADMAP.md` line 639).

---

#### Task 1B.2: Quantization & GPU Kernel Generalization (`Q4_K`/`Q6_K` Reuse + `Q5_K`/`Q8_0`/`F16` Base Support)
**Files:**
- `[MODIFY]` [`src/sparse.rs`](file:///c:/onep/new/baseairouting/src/sparse.rs) → move pure quant helpers to `[NEW]` `src/quant.rs`
- `[MODIFY]` [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx)
- `[MODIFY]` [`src/cuda_sparse.rs`](file:///c:/onep/new/baseairouting/src/cuda_sparse.rs) → extract `TefqGpuRuntime` into `[NEW]` `src/gpu_runtime.rs`

**Interfaces & Changes:**
1. **`src/quant.rs` (moved from `src/sparse.rs`):**
   - Add exact GGML `block_q5_K` (`176` bytes / `256` weights) CPU reference functions matching `llama.cpp` bit-for-bit:
     ```rust
     pub fn dequantize_q5_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     pub fn matvec_q5_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32>
     pub fn dequantize_q8_0_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32>
     ```
2. **`src/kernels.ptx` & `src/gpu_runtime.rs`:**
   - Extract `OlmoeGpuRuntime` → `TefqGpuRuntime`.
   - Reuse Phase 1A verified warp kernels (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`, `matvec_q8_0`) directly for `Qwen3-30B-A3B`.
   - Add `matvec_q5_k_ggml_warp`, `rms_norm_f32_warp`, `rope_neox_f32`, and `attn_decode_gqa_f32` PTX kernels to cut per-layer host-device syncs across `48` layers.

---

#### Task 1B.3: Generalized `TefqMoeEngine`, Exclusive 4-Tier Store, & CLI Integration
**Files:**
- `[NEW]` [`src/tefq_store.rs`](file:///c:/onep/new/baseairouting/src/tefq_store.rs) *(extracted 4-tier `HOT`/`STAGE`/`WARM`/`COLD` residency store + `ColdIoRingReader` + exclusive tiering with async D2H demotion + O(log n) LRU + `PayloadBenchmark` CPU rescue)*
- `[MOVE + RENAME]` [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs) → `src/tefq_engine.rs` (`TefqMoeEngine`)
- `[MODIFY]` [`src/model.rs`](file:///c:/onep/new/baseairouting/src/model.rs) *(break `model.rs <-> olmoe.rs` import cycle; move `LayerKvCache` to `src/kv_cache.rs`)*
- `[MODIFY]` [`src/main.rs`](file:///c:/onep/new/baseairouting/src/main.rs) & `[MODIFY]` `Cargo.toml` (`[features] research = []`)

**Interfaces & Changes:**
1. **`src/tefq_store.rs`:**
   - Extract `ColdIoRingReader`, `ExpertCatalogEntry` (per-matrix `WeightDtype`), `CachedExpert`, and `FourTierExpertStore`.
   - Implement **exclusive tiering with async D2H demotion** (`SRI_MASTER_ROADMAP.md` §3.3 & line 631), single contiguous H2D pack upload per expert, and $O(\log n)$ LRU (`BTreeMap<tick, key>` + `HashMap<key, tick>`).
   - Add multi-miss DDR5 P-core AVX2 cold rescue dispatch (`PayloadBenchmark::evaluate_multi_miss_layer_latency` / `SpinBarrier` worker path).
2. **`src/tefq_engine.rs` (`TefqMoeEngine`):**
   - **Tokenizer (`build_tokenizer_from_gguf_metadata`):** Qwen2 GPT-2 `Split` pre-tokenizer regex + `ByteLevel` + `token_types[id] == 3 | 4` `AddedToken` registration.
   - **Architecture & Dimensions:** `head_dim = arch.attention_key_length.filter(|&d| d > 0).unwrap_or(hidden_size / num_heads)` (`128` for `Qwen3-30B-A3B`); `norm_topk_prob = arch.expert_weights_norm.unwrap_or(arch.architecture == "qwen3moe")`; `tie_word_embeddings` support.
   - **Shape-Dispatched Pre-RoPE `q_norm`/`k_norm`:** `apply_pre_rope_qk_norm(vec, weight, head_dim, eps)` dispatching full-vector (`OLMoE`) vs. per-head (`Qwen3`) RMSNorm.
   - **Top-K Softmax Renormalization & Mixed-Dtype Embedding Lookup.**
3. **`src/main.rs`:**
   - Update CLI banner (`TEFQ MoE ({manifest.model_type})`), add `--prompt-file`, and print `StoreStats`.

---

### Forward Roadmap Updates (`Phase 2 → Phase 6`)

- **Phase 2 (`Batch-Union MoE` + TOML Config / `DoctorEngine::validate`):** Add `~/.sri/config.toml` schema (§3.6), presets (§3.7), and `DoctorEngine::validate` clamp loop (§3.8); protect sensitive attention/norm/router and mixed layers via `layer_lock_mode_e` and verify batch-union speedup on both `OLMoE-1B-7B` and `Qwen3-30B-A3B` (`Q4_K_M`).
- **Phase 3 (`Dual-Horizon Prefetch`):** Calibrate micro-horizon (`Δg < 0.08`) and E-core Markov/MLP macro-prefetcher (`< 15%` waste cap) on `48`-layer `128`-expert `Qwen3-30B-A3B` trajectories alongside `OLMoE-1B-7B`.
- **Phase 4 (`KV Compression & Long-Context`):** Verify `KIVI Q4/Q2`, Pythagorean $\gamma$ restorer, and `Paged RadixAttention` + SSD HNSW `PrefixKvStore` at `4,096` tokens on `OLMoE-1B-7B` and `16K+` tokens on `Qwen3-30B-A3B` (`4` KV heads × `128` `head_dim` GQA makes `16K` KV highly compact!).
- **Phase 5 (`Triage & Guardrails`):** Pair `Qwen3-1.7B` / small System-1 (`8–16` tok logit-entropy deferral) with `Qwen3-30B-A3B` System-2 MoE + `32`-tok Mode-E keyframes + `6`-gram repetition breaker.
- **Phase 6 (`HardwareGovernor`, `ModelOrchestrator`, `<150 MB` Desktop UI):** Keep static UI overhead `< 150 MB` so host RAM stays dedicated to `WARM` `Qwen3-30B-A3B` expert residency (`~9.2–11.5 GiB`).

---

## Verification Plan (Phase 1B Gates — Following Phase 1.0)

### 1. Pre-Gate 1B (Mandatory Before Phase 1B Rust Coding)
```powershell
& "C:\onep\tools\llama\llama-cli.exe" -m "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" -c 2048 -n 256 --temp 0.0 -ngl 12 --single-turn --no-warmup -p "<task1_prompt>"
& "C:\onep\tools\llama\llama-bench.exe" -m "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" -p 512 -n 128 -ngl 12
```

### 2. Static Safety, Unit, & Regression Suite (Automated Tests)
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib -- -D clippy::unwrap_used -D clippy::expect_used
cargo clippy --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
cargo test --workspace
```

### 3. End-to-End Conversion, Parity, & Throughput Gates (Real `Qwen3-30B-A3B` `Q4_K_M`)
```powershell
cargo build --release --bin sri
.\target\release\sri.exe inspect "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf"
.\target\release\sri.exe convert --model "C:\onep\models\qwen3-30b-a3b\<qwen3-30b-a3b-q4_k_m>.gguf" --out "C:\onep\models\qwen3_30b_tefq"
.\target\release\sri.exe generate --model "C:\onep\models\qwen3_30b_tefq" --prompt "def binary_search(arr, target):" --max-tokens 32 --greedy
.\target\release\sri.exe generate --model "C:\onep\models\qwen3_30b_tefq" --vram-cap-mb 5600 --ram-cap-mb 9216 --prompt "Write a Rust function implementing Dijkstra's shortest path algorithm using BinaryHeap." --max-tokens 128 --greedy
```
- **Exact Passing Criteria:** Zero Error 87, `4096`-aligned shards, greedy token-for-token parity against `llama-completion.exe`/`llama-cli.exe`, `> 30–40 tok/s` (`Direct` / `HOT`-resident; `OLMoE` `57–67 tok/s`), and `> 12–18 tok/s` (`4-Tier Streaming`).

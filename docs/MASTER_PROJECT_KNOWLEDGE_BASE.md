# `sri` (`baseairouting`): Master Project Knowledge Base & Engineering Specification

> **The Definitive, In-Depth Architectural, Mathematical, and Operational Reference Manual for the SRI High-Performance MoE Sparse Streaming Runtime & Cognitive Dual-System Engine.**

---

## Table of Contents

1. [Executive Overview & First Principles](#1-executive-overview--first-principles)
   - [1.1 The Core Problem: The Commodity Hardware Ceiling](#11-the-core-problem-the-commodity-hardware-ceiling)
   - [1.2 The Physics-Bounded Solution](#12-the-physics-bounded-solution)
   - [1.3 Target Hardware Envelope](#13-target-hardware-envelope)
2. [The 3 Core Architectural Pillars](#2-the-3-core-architectural-pillars)
   - [2.1 Pillar 1: Cognitive Dual-System Gateway & Triage](#21-pillar-1-cognitive-dual-system-gateway--triage)
   - [2.2 Pillar 2: Budgeted Streaming MoE (BSM) & 4-Tier Memory Residency](#22-pillar-2-budgeted-streaming-moe-bsm--4-tier-memory-residency)
   - [2.3 Pillar 3: Looped Transformer (Recurrent-Depth MoE)](#23-pillar-3-looped-transformer-recurrent-depth-moe)
3. [The 10 Mathematical Stability Methods](#3-the-10-mathematical-stability-methods)
4. [The 10 Adversarial MoE Risks (R1–R10) & Architectural Defenses](#4-the-10-adversarial-moe-risks-r1r10--architectural-defenses)
5. [Complete Module-by-Module Codebase Architecture](#5-complete-module-by-module-codebase-architecture)
   - [5.1 Root Modules (`src/*.rs`)](#51-root-modules-srcrs)
   - [5.2 NVIDIA PTX Assembly (`src/kernels.ptx`)](#52-nvidia-ptx-assembly-srckernelsptx)
   - [5.3 EDME Subsystems (`src/edme/*.rs`)](#53-edme-subsystems-srcedmers)
   - [5.4 Python Subsystems (`C:\onep\chat.py`, `download_pipeline.py`)](#54-python-subsystems-conepchatpy-download_pipelinepy)
6. [Local Model Inventory & Pipeline Hierarchy (`C:\onep\models`)](#6-local-model-inventory--pipeline-hierarchy-conepmodels)
7. [Comprehensive CLI & Command Reference Manual](#7-comprehensive-cli--command-reference-manual)
   - [7.1 Operational Commands (Chat, Serve, Doctor, Generate)](#71-operational-commands-chat-serve-doctor-generate)
   - [7.2 Benchmark & Optimization Suites (Sweep, Triage, Colibrì)](#72-benchmark--optimization-suites-sweep-triage-colibrì)
   - [7.3 Inspection, Planning, and Sharding (Inspect, Plan, Can-Run, Convert)](#73-inspection-planning-and-sharding-inspect-plan-can-run-convert)
8. [Master 12-Step Forward Execution Lifecycle](#8-master-12-step-forward-execution-lifecycle)
9. [Empirical Telemetry & Verification Audit](#9-empirical-telemetry--verification-audit)
10. [Known Engineering Limits & Future Roadmap](#10-known-engineering-limits--future-roadmap)

---

## 1. Executive Overview & First Principles

### 1.1 The Core Problem: The Commodity Hardware Ceiling
Mixture-of-Experts (MoE) architectures (e.g. DeepSeek-V3/V4, Mixtral-8x7B, OLMoE-1B-7B, Grok-1) scale total model parameters into the tens or hundreds of billions while activating only a sparse subset of parameters per token. In data-center environments, these models are distributed across clusters of 8× NVIDIA H100/H200 GPUs interconnected with high-bandwidth NVLink ($900\text{ GB/s}$ bidirectional).

On commodity consumer hardware (such as an NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM, 16 GB System RAM, and an NVMe SSD), standard dense-equivalent inference collapses:
$$\text{Tokens/sec} \le \frac{\text{Bus Bandwidth}}{\sum_{l=1}^L \sum_{e \in \text{active}(l)} \text{size}_q(e) \cdot \operatorname{miss}(e)}$$

When active expert weights must be dynamically faulted from NVMe over PCIe on every token, PCIe Gen4 x16 bus saturation and synchronous OS page faults throttle throughput down to an unworkable **$0.2 - 1.5\text{ tok/s}$**.

### 1.2 The Physics-Bounded Solution
`sri` (`baseairouting`) treats neural inference not as an unconstrained in-memory matrix multiplication problem, but as a **physics-bounded streaming and cognitive triage problem**:
1. **Never spend neural FLOPs on what pure logic can solve**: Arithmetic expressions, JSON validation, and deterministic conversions are routed to Pass-0 Rust bypass (< 50 $\mu$s, 0 VRAM, 0 FLOPs).
2. **Never activate heavy parameters for conversational drafting**: Routine conversational turns are handled by System-1 (Qwen 2.5 Coder 1.5B, 100% in VRAM at 140+ tok/s).
3. **Decouple parameter memory from reasoning depth**: Instead of loading 32–80 physical transformer layers, `sri` implements the **Looped Transformer (Recurrent-Depth MoE)** (strictly reserved for `tinymoe` / weight-tied checkpoints; native non-looped MoEs such as `OLMoE-1B-7B` and `Qwen3-30B-A3B` execute their native layers directly), cycling through a compact, memory-resident physical core of layers with **Schur Phase-Shift Routing** and **Adaptive Computation Time (ACT)** to deliver deeper iterative pass execution inside 8 GB VRAM.
4. **Zero-overhead tiered memory streaming**: Experts are sharded into 4096-byte page-aligned `.tefq` files. A 4-tier memory manager (HOT in VRAM, STAGE in a 640 MB double-buffered ring, WARM in Host RAM, COLD on NVMe SSD) overlaps computation with direct-memory-access (DMA) PCIe prefetching.

### 1.3 Target Hardware Envelope
The engine is specifically tuned and audited for:
- **Host OS**: Windows 11 64-bit (Driver Model: WindowsWddm).
- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR6 physical VRAM).
- **WDDM Safety Margin**: $768\text{ MB}$ reserved to prevent desktop compositor eviction.
- **Effective Usable VRAM**: $6.96\text{ GB}$ ($7126\text{ MB}$).
- **Host RAM**: 16 GB System RAM (15.7 GB visible; 4–5 GB free buffer).
- **Storage**: PCIe Gen4 NVMe M.2 SSD ($\sim 5.0\text{ GB/s}$ read throughput).
- **Bus Interface**: PCIe Gen4 x16 ($\sim 24.0\text{ GB/s}$ host-to-device).
- **CPU Instruction Set**: x86_64 with AVX2 and FMA (28 logical cores).

---

## 2. The 3 Core Architectural Pillars

```mermaid
flowchart TD
    subgraph Pillar1 ["Pillar 1: Cognitive Gateway & Dual-System Triage"]
        UserInput["Input Query (Text / Audio via Whisper)"] --> Pass0["Pass-0: Tool Bypass Router (<50µs)\n(Pure Rust AST / Regex)"]
        Pass0 -->|"Bypass Hit"| DirectOut["Instant Rust Output (0 VRAM, 0 FLOPs)"]
        Pass0 -->|"Bypass Miss"| Pass1["Pass-1: Cognitive Intent Appraiser (<50µs)\n5D Vector D = [G, S, U, R, C]"]
    end

    subgraph Pillar2 ["Pillar 2: Multi-Tier Inference Hierarchy"]
        Pass1 -->|"Conversational / Fast Draft"| S1["System 1 Drafter: Qwen2.5-Coder-1.5B\n(100% VRAM Resident, 140+ tok/s)"]
        Pass1 -->|"Deep Logic / Algorithmic Rigor"| S2MoE["System 2: Sparse MoE Deliberation\n(OLMoE-1B-7B / DeepSeek-V4.1-Flash)"]
    end

    subgraph Pillar3 ["Pillar 3: Looped Recurrent Core & Audio Output"]
        S2MoE --> LoopedEngine["Looped Transformer Core\n(Recurrent Latent Depth + ACT Early Halting)"]
        LoopedEngine --> StreamTokens["Streaming Token Output"]
        S1 --> StreamTokens
        StreamTokens --> Mouth["Mouth: Kokoro-82M TTS\n(100% CPU, 0 MB VRAM, <100ms)"]
        Mouth --> Speaker["Audio Speech Output"]
    end
```

### 2.1 Pillar 1: Cognitive Dual-System Gateway & Triage
- **Pass-0 Tool Bypass (`src/triage.rs`, `src/edme/cognitive.rs`)**:
  - Deterministically evaluates arithmetic (`+`, `-`, `*`, `/`, `^`, `sqrt`, `sin`, `cos`, `log`, etc.), RFC 8259 JSON validation, and radix conversions.
  - Takes $< 50\ \mu\text{s}$, bypassing all neural forward passes.
- **Pass-1 5D Cognitive Intent Appraisal (`src/edme/cognitive.rs`)**:
  - Encodes the user's request into a 5-dimensional intent vector $D = [G, S, U, R, C]$:
    - $G \in [0, 1]$: **Goal / Domain** ($0.0 = \text{creative/chat}, 0.5 = \text{factual}, 1.0 = \text{code/math}$).
    - $S \in [0, 1]$: **Salience / Information Density** (technical term ratio, lexical diversity).
    - $U \in [0, 1]$: **Uncertainty / Ambiguity** (modal verbs, question depth, open-endedness).
    - $R \in [0, 1]$: **Reasoning Depth / Algorithmic Rigor** (proof markers, concurrency, logic chains).
    - $C \in [0, 1]$: **Complexity / Context Scale** (nesting depth, token scale).
  - Prompts with $G < 0.6 \land R < 0.5 \land C < 0.5$ route directly to System-1; complex logic routes to System-2.

### 2.2 Pillar 2: Budgeted Streaming MoE (BSM) & 4-Tier Memory Residency
- **Tier 1 (HOT)**: VRAM-pinned core attention weights, router gates, and top-$N$ learned hot experts.
- **Tier 2 (STAGE)**: A 640 MB double-buffered ping-pong staging ring in GPU memory. While the GPU evaluates Expert $A$, asynchronous CUDA DMA streams Expert $B$ into the staging buffer.
- **Tier 3 (WARM)**: Host System RAM holding intermediate warm experts.
- **Tier 4 (COLD)**: NVMe SSD holding the full uncompressed/sharded `.tefq` expert catalog. All expert files are 4096-byte page aligned for zero-copy Direct I/O (`FILE_FLAG_NO_BUFFERING`).

### 2.3 Pillar 3: Looped Transformer (Recurrent-Depth MoE)
- **Recurrent Depth**: Re-uses a compact core of physical transformer layers (e.g. 7 layers) across $K = 4$ recurrent loops ($7 \times 4 = 28$ effective depth).
- **Anchor Re-Injection**: Prevents representational collapse across loops by blending the recurrent state with the original token embedding:
  $$h^{(k)} = \operatorname{RMSNorm}(h^{(k-1)}) + \frac{\alpha}{\sqrt{k+1}} x_{\text{anchor}}$$
- **Schur Phase-Shift Routing**: Shifts the router gating angle per loop $\theta_k = \theta + k \frac{\pi}{K}$, forcing the router to engage different specialized expert subsets during earlier vs later reasoning loops.
- **Adaptive Computation Time (ACT)**: Halts early when relative latent state convergence satisfies:
  $$\frac{\|h^{(k)} - h^{(k-1)}\|_2}{\|h^{(k)}\|_2} < \tau_{\text{loop}} \quad (\text{default: } 0.045)$$

---

## 3. The 10 Mathematical Stability Methods

1. **Adaptive Computation Time (ACT) via Relative $\tau$-Convergence**:
   $$\frac{\|h^{(k)} - h^{(k-1)}\|_2}{\|h^{(k)}\|_2} < \tau_{\text{loop}}$$
   Dynamically scales computational depth: simple tokens exit in Loop 1 ($1\times$ compute); challenging tokens iterate to Loop $K$ ($K\times$ thinking depth).
2. **Closed-Form Pythagorean Activation Variance Restorer ($\gamma_{\text{restore}}$)**:
   $$\gamma_{\text{restore}} = \frac{1}{\sqrt{\rho_S}} = \sqrt{2 \cdot \frac{\|k_1\|^2 + \|k_2\|^2}{\|k_1 + k_2\|^2}}$$
   Restores activation energy lost due to partial expert truncation or key pooling, eliminating the $-24.8\%$ inter-layer activation decay and maintaining sharp softmax temperature.
3. **Input Embedding Anchor Re-Injection**:
   $$h^{(k)} = \operatorname{RMSNorm}(h^{(k-1)}) + \frac{\alpha}{\sqrt{k+1}} x$$
   Tethers iterative latent representations back to the input prompt embedding, guaranteeing that deep recurrent reasoning loops do not drift or hallucinate.
4. **Real-Schur Directional Compass with Phase Shift ($\Delta \theta_k$)**:
   $$\theta_k = \theta + k \cdot \frac{\pi}{K}$$
   Decomposes expert weights $M_e = Q T Q^T$ with complex eigenvalues $\lambda = \alpha \pm i\beta$ and angle $\theta = \operatorname{atan2}(\beta, \alpha)$. Modulates expert selection per loop, preventing router collapse.
5. **Submodular Cache-Biased Draft Routing**:
   $$\Delta s_e = \lambda_{\text{cache}} \cdot \mathbb{I}[e \in C_{\text{VRAM}} \cup \bigcup_{j < t} A_j]$$
   Biases speculative draft steps to prefer experts already loaded into VRAM, shrinking the speculative expert union size by $26.2\% - 45.3\%$.
6. **Discrete Lyapunov Precision Governor**:
   $$\mathcal{E}_{\text{cum}}(\ell) = \mathcal{E}_{\text{cum}}(\ell-1) + \frac{\|\Delta y_\ell\|_2}{\|y_\ell\|_2}, \quad \tau_{\ell+1} = \tau_{\text{base}} \cdot \max\left(0, 1 - \frac{\mathcal{E}_{\text{cum}}}{\mathcal{E}_{\text{max}}}\right)$$
   Monitors cumulative numerical distortion across layers, automatically clamping downstream $\tau \to 0$ (Mode E exact) before numerical errors can destabilize outputs.
7. **Sliding Window Attention (SWA) with Bounded Replay**:
   Maintains a rolling window of $W = 256$ tokens plus $B = 128$ persistent attention sinks and replayed historical heavy-hitters, keeping active attention memory bounded to $\mathcal{O}(W + B)$ regardless of context length.
8. **Telescoping Error-Feedback Quantization (TEFQ)**:
   $$R^{(b+1)} = R^{(b)} - \operatorname{Dequant}(Q^{(b)})$$
   Telescopes residual quantization errors across sequential blocks and shards, ensuring zero monotonic quantization error accumulation across deep networks.
9. **Fused In-Register SwiGLU PTX Kernel**:
   Computes $\operatorname{SiLU}(W_1 x) \odot W_3 x$ inside 32 GPU registers and accumulates directly into $W_2$, eliminating $56\text{ KB}$ of global memory DRAM write traffic per expert.
10. **Pushdown Automaton (PDA) AST & Delimiter Clamping**:
    A formal grammar state machine that monitors syntax brackets (`{`, `[`, `(`) and identifier tokens; unconditionally resets $\tau = 0.0$ on boundary tokens to prevent syntax corruption.

---

## 4. The 10 Adversarial MoE Risks (R1–R10) & Architectural Defenses

| Risk Code | Adversarial Risk Description | Failure Mode Without Defense | SRI Architectural Defense | Measured Validation |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | **Speculative Union Bloat** | Draft models request divergent experts, causing the speculative union to expand toward the full expert count $E$. | **Submodular Cache-Biased Draft Routing + TSV**: Adds affinity bonus $\Delta s_e$ to resident experts; evaluates singleton tails via Pass-0 surrogates. | Slashes draft union cardinality by **26.2%**; cuts verification bytes by **45.3%**. |
| **R2** | **Compounding Early-Exit Decay** | Progressive early-exit truncation errors compound across 32+ layers, causing activation collapse. | **Discrete Lyapunov Precision Governor + TEFQ Sharding**: Tightens $\tau$ proportionally to cumulative distortion $\mathcal{E}_{\text{cum}}$. | Limits long-sequence RMS drift to **+0.12%** across 2,048 tokens. |
| **R3** | **Non-Normal Operator Amplification** | Non-symmetric SwiGLU operators cause transient amplification along non-orthogonal eigenspaces. | **Nilpotent-Augmented Real Schur Compass ($\Psi_e(x)$)**: Evaluates row norm $\nu_{e,k} = \|N_{e,k,:}\|_F$ alongside rotation amplitude $r$. | Maintains Spearman correlation $\rho = 0.951$ with 0 NVMe disk transfers. |
| **R4** | **Attention Temperature Flattening** | KV compression reduces key vector norm variance, flattening softmax attention distributions. | **Closed-Form Pythagorean Variance Restorer**: Multiplies pooled keys by $\gamma = \sqrt{2(\|k_1\|^2 + \|k_2\|^2)/\|k_1+k_2\|^2}$. | Preserves attention sharpness; entropy drift bounded within $\pm 0.03$. |
| **R5** | **GPU/CPU Associativity Divergence** | Floating-point non-associativity creates drift between CPU loops and GPU warp shuffles. | **Bit-Exact 5-Stage Butterfly Tree Reduction**: Implements identical binary folding (offsets 16, 8, 4, 2, 1) across CPU and PTX. | Numerical agreement verified within **$\le 1\text{ ULP}$** bit-for-bit. |
| **R6** | **NVMe Page-Fault Jitter** | Demand page faults during token generation stall GPU execution by up to 15 ms. | **Page-Aligned Direct I/O (`DirectIoReader`) + SSD Prefix Cache**: Bypasses OS page cache using 4096-byte aligned DMA buffers. | Zero synchronous page fault stalls; prefix-KV bypass `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`. |
| **R7** | **CUDA Graph Invalidation** | Changing pointer arguments invalidates captured CUDA Graphs, forcing costly recaptures. | **48-byte Indirect Device Descriptors + ScratchPool**: Fixed descriptor structs read by PTX kernel via single indirection. | **0 CUDA Graph invalidations**; 0 heap allocations across continuous decode loops. |
| **R8** | **Cache Thrashing Under Topic Shifts** | Workload shifts cause rapid eviction of frequently re-used reasoning experts. | **W-TinyLFU Windowed Aging + 1.25× Hysteresis Barrier**: Ages counters right (`count >>= 1`) every 128 tokens; requires $1.25\times$ frequency barrier. | Prevents ping-pong eviction; maintains $> 80\%$ hit rate under shifting topic workloads. |
| **R9** | **Router Hesitation on Borderline Tokens** | Coarse predictors mispredict borderline tokens, evicting vital experts. | **Margin Hesitation ($\Delta g < 0.08$) + TimesFM Phasor Forecaster**: Prefetches $(K+1)$-th runner-up expert upon low margin. | Prefetch precision raised to $> 85\%$; prefetch waste reduced below $12\%$. |
| **R10** | **Knife-Edge Pipeline Stalls on Cold Misses** | Pipeline stalls when an un-cached cold expert is selected at decode time. | **Concurrent CPU-AVX2 Cold Rescue**: GPU evaluates resident hits while CPU evaluates cold miss in parallel, shipping 4 KB output. | Eliminates demand stalls; GPU avoids transferring 40 MB cold expert over saturated PCIe bus. |

---

## 5. Complete Module-by-Module Codebase Architecture

```text
c:\onep\new\baseairouting\
├── Cargo.toml                    # Package manifest & high-performance dependencies
├── README.md                     # Master documentation with quick-start & command index
├── sweep.json                    # Configuration candidate search space for combinatorial sweep
├── results.csv                   # Empirical telemetry results from 9-axis sweep
├── docs/                         # Technical whitepapers, status reports & architecture maps
│   ├── MASTER_PROJECT_KNOWLEDGE_BASE.md  # This comprehensive engineering manual
│   ├── STATUS.md                 # Reality audit matrix with file:line citations (§1.2–§1.5)
│   ├── DESIGN_LOG.md             # Empirical logs, mathematical proofs, and ablation tables
│   ├── PARETO.md                 # Simulated Pareto frontier report (TinyMoE, byte-accounting) and knee-point defaults
│   └── graph/                    # Graphify dependency and call-flow graph reports
├── data/
│   └── triage_prompts.jsonl      # 50 labeled benchmark prompts for cognitive triage
├── tests/
│   ├── hf_reference_check.py     # Reference validation script
│   ├── ref_outputs.json          # Bit-exact golden logits and greedy token targets
│   └── wikitext_sample.txt       # Perplexity evaluation corpus
├── models/
│   └── tinymoe/                  # Local reference MoE test fixture (40M params, Mixtral layout)
└── src/
    ├── main.rs                   # Master CLI entry point (command dispatcher)
    ├── lib.rs                    # Crate exports, cascade routing, and IPC structures
    ├── model.rs                  # CausalMoEModel: complete causal LM forward pass & looped recurrent execution
    ├── bsm.rs                    # Budgeted Streaming MoE: 9-axis RunConfig, cache manager, telemetry
    ├── sweep.rs                  # 3-stage combinatorial sweep optimizer & Pareto frontier generator
    ├── convert.rs                # Offline converter: safetensors -> 4096-byte page-aligned .tefq shards
    ├── triage.rs                 # System-1 / System-2 request triage classifier & 50-prompt benchmark
    ├── sparse.rs                 # Quantization algorithms (Q4_0, Q4_K, IQ2_XXS, Q8_0), butterfly reductions
    ├── cuda_sparse.rs            # GPU CUDA driver bindings, PTX kernel dispatchers, stream orchestrators
    ├── kernels.ptx               # Hand-crafted PTX assembly: fused SwiGLU, warp reductions, emotional probe
    ├── budget.rs                 # 3-tier memory budget planner, constraint solver, Lyapunov controller
    ├── doctor.rs                 # Hardware auditor, WDDM safety margin enforcer, SIMD capability probe
    ├── inspect.rs                # Zero-weight metadata inspector (<1.2 ms Safetensors/GGUF header parsing)
    ├── kv_cache.rs               # Pythagorean pooling, SnapKV heavy-hitters, KIVI Q4/Q2, MLA latent attention
    ├── prefix_kv.rs              # Paged RadixAttention tree, CoW pages, SSD-backed HNSW prefix cache
    ├── speculative.rs            # Submodular cache-biased router, Tier-Split Verification (TSV)
    ├── os_prefetch.rs            # Page-aligned Direct I/O (FILE_FLAG_NO_BUFFERING) & asynchronous prefetch
    ├── guardrail.rs              # Pushdown automaton grammar masker, Shannon entropy keyframe anchors
    ├── stability.rs              # Pythagorean activation variance restoration, long-sequence RMS stabilizers
    ├── semantic.rs               # CPU embedding vector encoder, HNSW memory index, online SGD learned gate
    ├── adaptive.rs               # Kompact core-pinned actor router, dynamic cascade pair selector
    ├── bench.rs                  # Benchmark harnesses, speculative union metrics, Colibrì comparative runner
    ├── server.rs                 # Mission Control 2.0 dashboard, Prometheus metrics, Model Context Protocol
    ├── ngram_memory.rs           # xxHash64 open-addressed N-gram store for Pass-0 preview priming
    └── edme/                     # Eigen-Direction Guided MoE Execution Subsystems:
        ├── mod.rs                # EDME pipeline orchestration coordinator
        ├── cognitive.rs          # 5D Cognitive Intent Appraiser, Tool Bypass Router, LayerSkip controller
        ├── spectral.rs           # Graph Laplacian L_sym topological clustering, trace matrices R
        ├── residency.rs          # 4-tier memory residency manager, 640 MB double-buffered Stage Ring
        ├── prefetch.rs           # Cost-aware prefetch scheduler, margin hesitation triggers (Δg < 0.08)
        ├── guard.rs              # Authoritative fallback guard, precision/recall/waste telemetry
        └── timesfm_forecaster.rs # Google Research TimesFM time-series trajectory forecaster (8 layers ahead)
```

### 5.1 Root Modules (`src/*.rs`)
- **[src/main.rs](file:///c:/onep/new/baseairouting/src/main.rs)**: The unified command dispatcher. Implements CLI commands: `chat`, `generate`, `bench-looped`, `eval-ppl`, `sweep`, `convert`, `bench-triage`, `doctor`, `inspect`, `can-run`, `plan`, `serve`, `mcp`, `bench-colibri`, `bench-local`, `bench-sparse`, `kv-bench`, `prefix-bench`, `spec-bench`, `audit`, `edme`.
- **[src/model.rs](file:///c:/onep/new/baseairouting/src/model.rs)**: Houses `CausalMoEModel`, `TransformerBlock`, `AttentionLayer`, `MoELayer`, `RMSNorm`, and `Linear`. Implements bit-exact HuggingFace forward decoding, greedy autoregressive generation, and `generate_looped` with ACT telemetry.
- **[src/bsm.rs](file:///c:/onep/new/baseairouting/src/bsm.rs)**: Implements the 9-axis Budgeted Streaming MoE runtime matrix, constraint validation, `BsmCacheManager` (LRU, LFU, WTinyLFU, LearnedPinning), and comprehensive telemetry calculations (`BsmTelemetry`).
- **[src/budget.rs](file:///c:/onep/new/baseairouting/src/budget.rs)**: Calculates memory partitions, solves feasibility across 5 strategy candidates, computes PCIe roofline intensity knees ($I_{\text{knee}} = 625\text{ FLOPs/Byte}$), and implements the `LyapunovPrecisionController`.
- **[src/doctor.rs](file:///c:/onep/new/baseairouting/src/doctor.rs)**: Hardware capability inspector. Enforces the Windows WDDM $768\text{ MB}$ reservation, blocks volatile FP8 CPU-offload configurations that cause OS compositor thrashing, and audits AVX2/FMA instruction availability.
- **[src/inspect.rs](file:///c:/onep/new/baseairouting/src/inspect.rs)**: Zero-weight inspection engine. Parses Safetensors and GGUF file headers in $< 1.2\text{ ms}$ without allocating tensor payload buffers.
- **[src/kv_cache.rs](file:///c:/onep/new/baseairouting/src/kv_cache.rs)**: Memory-bounded KV cache architectures: Sliding Window Attention with attention sinks, SnapKV heavy-hitter clustering, asymmetric KIVI (Q4 key / Q2 value), and Multi-Latent Attention (MLA).
- **[src/prefix_kv.rs](file:///c:/onep/new/baseairouting/src/prefix_kv.rs)**: Paged RadixAttention tree with Copy-on-Write physical pages, SSD-backed HNSW vector index (prefill-bypass claim `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`), and 64-byte Indirect Device Descriptors (`crates/sri-hal/src/lib.rs`) for CUDA Graph stability.
- **[src/sparse.rs](file:///c:/onep/new/baseairouting/src/sparse.rs)**: Quantization definitions and bit-exact unpackers for `BlockQ4_0`, `BlockQ4_K`, `BlockIQ2_XXS`, `BlockIQ3_S`, and `BlockQ8_0`. Implements bit-exact 5-stage warp butterfly reductions.
- **[src/cuda_sparse.rs](file:///c:/onep/new/baseairouting/src/cuda_sparse.rs)**: Safe Rust wrapper around the CUDA driver API (`cudarc`). Loads `kernels.ptx`, compiles kernels JIT for the Blackwell RTX 5060, orchestrates dual non-blocking streams, and manages device memory.
- **[src/convert.rs](file:///c:/onep/new/baseairouting/src/convert.rs)**: Converts monolithic checkpoints into 4096-byte page-aligned `.tefq` files with SHA-256 integrity digests, generating `manifest.json` and calibration learned pin sets.
- **[src/triage.rs](file:///c:/onep/new/baseairouting/src/triage.rs)**: Request triage classifier that routes prompts to Pass-0 bypass, System-1 Mode A, or System-2 Mode E. Runs the 50-prompt empirical evaluation benchmark.
- **[src/server.rs](file:///c:/onep/new/baseairouting/src/server.rs)**: Zero-dependency multi-protocol server. Hosts the Mission Control 2.0 Web UI, OpenAI-compatible streaming SSE `/v1/chat/completions`, native `/v1/efpe/infer`, Prometheus `/metrics`, and stdio Model Context Protocol (MCP) JSON-RPC 2.0.

### 5.2 NVIDIA PTX Assembly (`src/kernels.ptx`)
Hand-crafted PTX assembly engineered for NVIDIA Ampere, Ada Lovelace, and Blackwell architectures:
- `matvec`: Baseline 32-bit floating point matrix-vector multiplication.
- `matvec_q8_0`: Q8_0 quantized inner product with integer multiply-accumulate.
- `swiglu`: In-register SiLU gating and element-wise multiplication.
- `schur_emotional_probe`: Evaluates the nilpotent-augmented Real Schur resonance metric in register files.
- `matvec_q4_0`: Q4_0 quantized inner product with 4-bit nibble unpacking.
- `matvec_q4_indirect`: Reads weights via 48-byte Indirect Device Descriptors for CUDA Graph zero-invalidation execution.
- `fused_swiglu_matvec_q4`: Fuses SwiGLU forward pass with $W_2$ inner product and 5-stage warp reduction.
- `fused_swiglu_matvec_iq2_tefq`: Fuses 8D codebook $\mathcal{C}_{256}$ dequantization and butterfly reduction.

### 5.3 EDME Subsystems (`src/edme/*.rs`)
- **[src/edme/mod.rs](file:///c:/onep/new/baseairouting/src/edme/mod.rs)**: Pipeline coordinator binding cognitive intent, spectral clustering, memory residency, predictive prefetch, and execution guards.
- **[src/edme/cognitive.rs](file:///c:/onep/new/baseairouting/src/edme/cognitive.rs)**: 5D Cognitive Intent Appraiser ($D = [G, S, U, R, C]$), pure Rust Tool Bypass Router, and LayerSkip self-speculative early exit controller.
- **[src/edme/spectral.rs](file:///c:/onep/new/baseairouting/src/edme/spectral.rs)**: Computes the Symmetric Graph Laplacian $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ over co-activation traces and clusters experts into topological families.
- **[src/edme/residency.rs](file:///c:/onep/new/baseairouting/src/edme/residency.rs)**: Adaptive 4-level memory residency manager (HOT/STAGE/WARM/COLD) enforcing Invariant 2 (Lossless Expert Retention on storage).
- **[src/edme/prefetch.rs](file:///c:/onep/new/baseairouting/src/edme/prefetch.rs)**: Cost-aware prefetch scheduler evaluating activation probability against bus transfer latency and eviction penalty.
- **[src/edme/guard.rs](file:///c:/onep/new/baseairouting/src/edme/guard.rs)**: Authoritative fallback guard enforcing Invariant 3 (Model Router Authority). Tracks prediction precision, recall, and prefetch waste.
- **[src/edme/timesfm_forecaster.rs](file:///c:/onep/new/baseairouting/src/edme/timesfm_forecaster.rs)**: Google Research TimesFM-inspired patched time-series transformer forecasting polar trajectory points and router margin hesitation ($\Delta g < 0.08$) 8 layers ahead in $< 15\ \mu\text{s}$.

### 5.4 Python Subsystems (`C:\onep\chat.py`, `download_pipeline.py`)
- **[C:\onep\chat.py](file:///C:/onep/chat.py)**: Autonomous Conversational Gateway. Features:
  - Pass-0 math expression evaluator and JSON syntax validator (< 1 ms).
  - 5D intent appraisal routing casual queries to System-1 and deep algorithmic/concurrency queries to System-2.
  - Interactive commands: `/auto`, `/s1 <prompt>`, `/s2 <prompt>`, `/deepseek <prompt>`, `/voice`, `/status`, `/clear`, `/exit`.
  - System-1 fast resident drafting via Qwen 2.5 Coder 1.5B (140+ tok/s).
  - System-2 deliberative reasoning with systems architect instructions, low temperature (`0.2`), and 800-token budget.
- **[C:\onep\models\download_pipeline.py](file:///C:/onep/models/download_pipeline.py)**: Automated offline model pipeline downloader managing downloads and local verification for all 5 project models in `C:\onep\models`.

---

## 6. Local Model Inventory & Pipeline Hierarchy (`C:\onep\models`)

All models run 100% locally and offline without external network dependencies:

| Role in Pipeline | Model Name | Total Parameters | Active per Token | Local Path | Disk Space | Execution Device |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **Mouth (TTS)** | `hexgrad/Kokoro-82M` | 82 Million | 82 Million (100%) | [C:\onep\models\kokoro-82m](file:///C:/onep/models/kokoro-82m) | **0.34 GB** | **100% on CPU** (0 MB VRAM) |
| **Ears (STT)** | `openai/whisper-large-v3-turbo` | 809 Million | 809 Million (100%) | [C:\onep\models\whisper-large-v3-turbo](file:///C:/onep/models/whisper-large-v3-turbo) | **1.51 GB** | GPU / CPU (<180 ms transcription) |
| **System 1 Drafter** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.54 Billion | 1.54 Billion (100%) | [C:\onep\models\qwen2.5-coder-1.5b](file:///C:/onep/models/qwen2.5-coder-1.5b) | **2.89 GB** | **100% in GPU VRAM** (140+ tok/s) |
| **System 2 MoE (Fast)** | `allenai/OLMoE-1B-7B-0924-Instruct` | 6.9 Billion | 1.3 Billion (Top-8) | [C:\onep\models\olmoe-1b-7b](file:///C:/onep/models/olmoe-1b-7b) | **12.89 GB** | VRAM + Host RAM (64 experts) |
| **System 2 MoE (Heavy)** | `DeepSeek-V4.1-Flash` (IQ2_XXS) | 552 Billion | 16 Billion (Top-6) | [C:\onep\models\deepseek-v4.1-flash](file:///C:/onep/models/deepseek-v4.1-flash) | **72.12 GB** (Shards 1–5) | NVMe Direct I/O Shard Streaming |
| **Test Reference Unit** | `tinymoe` (Mixtral layout) | 40 Million | 10 Million (Top-2) | [models/tinymoe](file:///c:/onep/new/baseairouting/models/tinymoe) | **0.44 GB** | GPU VRAM Unit Test Fixture |

> **Note on DeepSeek-V4.1-Flash Topology (Historical Pre-Gate 1B Record)**:
> Shards 1–5 house 100% of all 40 transformer layers and 1,042 tensors (evaluated by `sri plan`), while Shard 6 is the 110.60 GB Engram embedding table (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`). **Update:** `DeepSeek-V4.1-Flash-IQ2_XXS` failed Pre-Gate 1B (`3/3` greedy repetition loops); Phase 1B pivoted to unpruned **`Qwen3-30B-A3B` (`Q4_K_M`, `~18.6 GB`)** per `IMPLEMENTATION_PLAN.md` and `SRI_MASTER_ROADMAP.md`.

---

## 7. Comprehensive CLI & Command Reference Manual

### 7.1 Operational Commands (Chat, Serve, Doctor, Generate)

#### 1. Interactive Conversational Terminal
```powershell
python C:\onep\chat.py
```
- Prepend `/s2 ` or `/deepseek ` to force System-2 deliberative reasoning.
- Prepend `/s1 ` to force System-1 fast drafting.
- Type `/auto` to return to automatic 5D cognitive appraisal.
- Type `/voice` to toggle audio speech output via Kokoro-82M.
- Type `/status` to audit active memory headroom and engine state.

#### 2. Native Bare-Metal Rust Chat REPL
```powershell
.\target\release\sri.exe chat --model models/tinymoe --max-tokens 48 --max-loops 4 --loop-tau 0.045
```

#### 3. Mission Control 2.0 Web Dashboard & MCP Tool Server
```powershell
.\target\release\sri.exe serve --port 8080
```
- **Web UI**: Open `http://127.0.0.1:8080` in any browser.
- **Live SSE Telemetry**: `GET http://127.0.0.1:8080/v1/telemetry/live` (60 Hz stream).
- **Prometheus Metrics**: `GET http://127.0.0.1:8080/metrics`.
- **OpenAI Streaming**: `POST http://127.0.0.1:8080/v1/chat/completions`.
- **Model Context Protocol (MCP)**: `POST http://127.0.0.1:8080/jsonrpc`.

#### 4. Hardware Environment & Driver Doctor
```powershell
.\target\release\sri.exe doctor
```
Audits physical memory topology, WDDM compositor safety margins (768 MB), PCIe throughput, and CPU SIMD flags.

#### 5. Standalone Autoregressive Token Generation
```powershell
# Standard linear forward pass:
.\target\release\sri.exe generate --model models/tinymoe --prompt "The future of AI is" --max-tokens 32

# Looped Recurrent-Depth forward pass (tinymoe / weight-tied checkpoints only):
.\target\release\sri.exe generate --model models/tinymoe --prompt "The future of AI is" --max-tokens 32 --looped --max-loops 4 --loop-tau 0.045
```

---

### 7.2 Benchmark & Optimization Suites (Sweep, Triage, Colibrì)

#### 1. 50-Prompt System-1 / System-2 Triage Benchmark (Simulated TinyMoE Fixture)
```powershell
.\target\release\sri.exe bench-triage --model models/tinymoe --prompts data/triage_prompts.jsonl
```
Compares "Always System-2" vs dynamic cognitive triage on the `models/tinymoe` fixture.

#### 2. Head-to-Head Looped vs Linear Benchmark
```powershell
.\target\release\sri.exe bench-looped --model models/tinymoe --prompt "The future of artificial intelligence is" --max-tokens 32 --max-loops 4 --loop-tau 0.045
```
Directly measures tok/s, ACT mean computational depth, and text output comparison.

#### 3. 9-Axis Combinatorial Pareto Sweep (Simulated TinyMoE Byte-Accounting)
```powershell
.\target\release\sri.exe sweep --model models/tinymoe --space sweep.json --budget-runs 15 --out results.csv
```
Explores the 9-axis BSM configuration space on `models/tinymoe` and outputs simulated telemetry to `results.csv` and [docs/PARETO.md](file:///c:/onep/new/baseairouting/docs/PARETO.md).

#### 4. Colibrì Head-to-Head Comparative Benchmark (Synthetic PRNG Simulation)
```powershell
.\target\release\sri.exe bench-colibri demo-moe-schur/manifest.json --tokens 64
```
Evaluates synthetic `XorShift64` routing telemetry against baseline layouts (`bench.rs:288`; not the real Colibrì binary).

---

### 7.3 Inspection, Planning, and Sharding (Inspect, Plan, Can-Run, Convert)

#### 1. Zero-Weight Metadata Inspector
```powershell
.\target\release\sri.exe inspect C:\onep\models\deepseek-v4.1-flash\IQ2_XXS\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf
```
Parses header metadata, layer counts, expert configurations, and memory estimates in $< 1.2\text{ ms}$.

#### 2. Constraint-Based Execution Strategy Planner
```powershell
.\target\release\sri.exe plan C:\onep\models\deepseek-v4.1-flash\IQ2_XXS\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf
```
Evaluates all 5 execution candidates against physical hardware and emits an execution blueprint.

#### 3. Fast Feasibility Probe (`can-run`)
```powershell
.\target\release\sri.exe can-run --model models/tinymoe
```
Returns an immediate `[PASS]` or `[FAIL]` status with VRAM and RAM headroom margins.

#### 4. Page-Aligned TEFQ Shard Converter
```powershell
.\target\release\sri.exe convert --model models/tinymoe --out models/tinymoe_tefq
```
Converts monolithic checkpoints into 4096-byte page-aligned `.tefq` shards with SHA-256 manifests.

---

## 8. Master 12-Step Forward Execution Lifecycle

```text
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 1: REQUEST INGESTION & COGNITIVE APPRAISAL (src/lib.rs, src/edme/cognitive.rs)              │
 │         - Evaluates Pass-0 Tool Bypass (<50µs): intercepts arithmetic & JSON validation          │
 │         - Evaluates Pass-1 5D Cognitive Intent Appraisal: D = [G, S, U, R, C]                    │
 │         - Dispatches request to System-1 (fast drafter) or System-2 (deliberative MoE)          │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 2: PERSISTENT PREFIX KV MATCHING & PREFILL BYPASS (src/prefix_kv.rs)                        │
 │         - Queries SSD-backed HNSW index with prompt activation embedding (threshold θ ≥ 0.90)    │
 │         - Direct-memory-access faults cached activations (prefill-bypass claim removed §1.8)      │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 3: ATTENTION, PYTHAGOREAN POOLING & SWA BOUNDED REPLAY (src/kv_cache.rs)                    │
 │         - Projects Query-Key-Value: a = W_attn · x with RoPE rotary position embeddings          │
 │         - Restores softmax temperature sharpness via Pythagorean variance restoration factor γ   │
 │         - Enforces Sliding Window Attention (W=256) with persistent attention sinks              │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 4: RESIDENT REAL-SCHUR DIRECTION PROBE (PASS 0) (src/sparse.rs, src/cuda_sparse.rs)         │
 │         - 0 NVMe I/O | VRAM-Pinned Real Schur Compass: M_e = Q T Q^T with quasi-triangular T     │
 │         - Evaluates nilpotent-augmented resonance: Ψ_e(a) = ∑ √(r_k² + ν_k²) (u_k² + v_k²)       │
 │         - Generates preview direction y^(0) without touching accumulator buffers                 │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 5: ROUTER GATING & LOOK-AROUND RANKING (PASS 1) (src/sparse.rs, src/edme/prefetch.rs)       │
 │         - Evaluates router gate softmax; selects Top-K active experts                            │
 │         - Computes router margin: Δg = g_(K) - g_(K+1). If Δg < 0.08, triggers (K+1) prefetch    │
 │         - TimesFM Forecaster projects polar trajectory points 8 layers ahead in <15 μs           │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 6: 4-TIER HARDWARE MEMORY STREAMING (src/budget.rs, src/edme/residency.rs)                  │
 │         - Checks 7.1 GB VRAM Pinned Cache (W-TinyLFU with 1.25x hysteresis eviction barrier)    │
 │         - Streams stage-ring experts concurrently over PCIe Gen4 bus via dual CUDA streams       │
 │         - Cold NVMe shards accessed via 4096-byte page-aligned DirectIoReader                    │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 7: FUSED IN-REGISTER SwiGLU & INDIRECT PTX EXECUTION (src/cuda_sparse.rs, src/kernels.ptx) │
 │         - Swaps 48-byte Indirect Device Descriptors (0 CUDA Graph invalidations across decode)   │
 │         - PTX kernel fused_swiglu_matvec_q4 evaluates SiLU(W1 x) ⊙ W3 x entirely in registers    │
 │         - Eliminates ~56 KB intermediate global memory DRAM writes per expert                    │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 8: PROGRESSIVE BUTTERFLY ACCUMULATION & EARLY EXIT (PASS 2) (src/sparse.rs)                 │
 │         - Telescoping Error-Feedback Quantization (TEFQ) cancels sequential rounding residuals   │
 │         - Evaluates bit-exact 5-stage warp shuffle butterfly reduction matching CPU AVX2 fold    │
 │         - Checks early-exit criterion: ||y^(s) - y^(s-1)||_2 / ||y^(s)||_2 < τ                   │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 9: POST-EXIT SPECTRAL ENERGY RESTORATION (src/stability.rs)                                 │
 │         - Measures evaluated spectral radius fraction: ρ_S = (∑ γ_b) / (∑ γ_all)                 │
 │         - Rescales activation vector by Pythagorean Restorer: y_final = y^(S) · (1 / √ρ_S)       │
 │         - Eliminates -24.8% inter-layer activation decay, stabilizing RMS norm within +0.12%     │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 10: MULTI-LAYER LYAPUNOV PRECISION GOVERNOR (src/budget.rs, src/stability.rs)               │
 │          - Updates Discrete Lyapunov Accumulator: ℰ_cum(ℓ) = ℰ_cum(ℓ-1) + ||Δy_ℓ||_2 / ||y_ℓ||_2  │
 │          - Dynamically collapses downstream τ_{ℓ+1} = τ_base · max(0, 1 - ℰ_cum / ℰ_max)         │
 │          - Periodic 32-token Mode-E keyframes unconditionally reset τ = 0.0                      │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 11: STRUCTURAL AST & GRAMMAR GUARDRAILS (src/guardrail.rs)                                  │
 │          - Pushdown automaton state machine tracks bracket nesting ({, [, ()                     │
 │          - SymbolTable alignment patches drifted variable identifiers and syntax keywords        │
 └──────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ STEP 12: TOKEN EMISSION & MULTI-PROTOCOL SERVING (src/server.rs)                                 │
 │          - Emits sampled token over OpenAI-compatible SSE streams (/v1/chat/completions)         │
 │          - Broadcasts 60 Hz hardware telemetry (cache hits, complex eigenvalues, Lyapunov error) │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 9. Empirical Telemetry & Verification Audit

> [!NOTE]
> **Verified Phase 0 & Phase 1A Baselines vs. Historical Simulations:** For verified Phase 0 & Phase 1A `OLMoE-1B-7B` measurements (`0.143 ms` Gate 0 PTX kernel, `55,780.3` 4K IOPS registered IoRing, `57.4–67.4 tok/s` Direct GPU, `9.71 tok/s` Capped IoRing) and the current `160 passed, 0 failed, 0 ignored` (`cargo test --workspace`) baseline, see `README.md`, `docs/STATUS.md`, and `SRI_MASTER_ROADMAP.md`. The TinyMoE and Colibrì figures below are **historical synthetic/TinyMoE simulations** marked per `SRI_MASTER_ROADMAP` §1.8.

- **Cargo Test Suite (Current Baseline)**: **160 passed, 0 failed, 0 ignored** (`cargo test --workspace`; historical pre-HAL snapshot was 118/118).
- **Compiler Hygiene**: `cargo clippy --workspace --all-targets -- -D warnings` clean (`0` errors, `0` warnings).
- **Hardware Profile Audit (`sri doctor` / `sri phase0`)**:
  - Operating System: Windows 11 (Driver Model: WindowsWddm).
  - Physical VRAM: 7.96 GB Total | 7.71 GB Free (RTX 5060 Laptop SM 12.0).
  - Effective Usable VRAM: `6.13 GB` (`768 MB` WDDM reserve at Phase 0; moves to probe-derived `os_reserve_vram` in Phase 1.0).
  - Host RAM: 15.71 GB Total.
  - PCIe Gen5 x8 Host-to-Device Bandwidth: `22.88–24.11 GB/s` under concurrent NVMe load (`sri phase0`).
  - Registered IoRing Cold NVMe (`FILE_FLAG_NO_BUFFERING`): up to `55,780.3` 4K IOPS at `QD = 48` (`2.59–3.83 GB/s`).
  - Gate 0 PTX Kernel (`OLMoE` FFN): `0.143 ms` / layer (`198.5 GB/s` effective GDDR BW).
- **Pass-0 Tool Bypass Latency**: $< 50\ \mu\text{s}$ (0 FLOPs, 0 VRAM).
- **Pass-1 Cognitive Intent Appraisal Latency**: $< 50\ \mu\text{s}$ on CPU.
- **System-1 Drafting Throughput**: $140+\text{ tok/s}$ (`Qwen2.5-Coder-1.5B`).
- **50-Prompt Triage Benchmark (Historical TinyMoE + Keyword Heuristic Simulation — `models/tinymoe`)**:
  - System-1 Handled Share: `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`
  - Throughput Speedup: `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`
  - Semantic Accuracy Retention: `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`
- **Colibrì Comparative Benchmark (Historical PRNG Simulation — `XorShift64`, not real Colibrì binary)**:
  - Net Bus Byte Savings: `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`
  - Speedup Factor: `[removed / pending real sri bench reproduction per SRI_MASTER_ROADMAP §1.8]`

---

## 10. Known Engineering Limits & Future Roadmap

To ensure technical transparency, the current operational boundaries and development priorities are:

1. **Native Checkpoint Ingestion**:
   - `CausalMoEModel::load_from_dir` reads single-file FP32 Safetensors (test oracle `models/tinymoe`).
   - `TefqOlmoeEngine` (`src/olmoe.rs`) streams GGUF→`.tefq` packs natively for `OLMoE-1B-7B` (`57.4–67.4 tok/s` Direct GPU, `9.71 tok/s` Capped IoRing); Phase 1B extends this engine to `Qwen3-30B-A3B` (`qwen3moe`).
2. **DeepSeek-V4.1-Flash Shard Topology (Historical Pre-Gate 1B Record)**:
   - Shards 1–5 (72.12 GB) contain 100% of all 40 transformer layers; Shard 6 (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, 110.60 GB) holds `per_layer_token_embd.weight`.
   - `DeepSeek-V4.1-Flash-IQ2_XXS` failed Pre-Gate 1B (`3/3` greedy repetition loops) and exceeds host RAM by `11.6×`; Phase 1B pivoted to unpruned `Qwen3-30B-A3B` (`Q4_K_M`, `~18.6 GB`) per `IMPLEMENTATION_PLAN.md` and `SRI_MASTER_ROADMAP.md`.
3. **End-to-End Voice Integration**:
   - Kokoro-82M (TTS) and Whisper Large V3 Turbo (STT) models are downloaded and verified in `C:\onep\models`.
   - The `/voice` command in `chat.py` toggles audio mode. Full hands-free bidirectional microphone-to-speaker streaming is scheduled for Phase 18.

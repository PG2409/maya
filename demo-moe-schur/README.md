# Canonical Schur MoE Demo Model Specification

## 1. Overview & Operational Purpose
- **Operational Scope**: `demo-moe-schur` serves as the primary canonical fixture for Real-Schur transformed, nilpotent-compass augmented, block-diagonal Mixture-of-Experts inference in `baseairouting`.
- **Core Capabilities**: Implements format revision `jev-schur-moe-v5`, providing 3-expert SwiGLU projection with 2-block diagonal quasi-triangular Schur basis, 4-bit block quantization (`expert-*-blocks.q4`), and real nilpotent coupling metrics stored in `schur_compass.f32`.
- **Scope Boundaries**: Serves as a validated, deterministic reference for regression testing, CI validation, and Colibri comparative benchmarking (`bench-colibri`).

## 2. Version & Specification Standard
- **Format Specification**: `jev-schur-moe-v5`.
- **Dimensionality**: Input dimension $d_{\text{in}} = 4$, hidden layer dimension $d_{\text{ff}} = 6$, top-$k = 2$, compass pairs $p = 1$, subspace blocks $m = 2$.
- **Quantization Standard**: Block weights quantized to standard 4-bit (`Q4_0`, 18 bytes per 32 weights) with IEEE 754 $f32$ scales and zero offsets.

## 3. Input Contracts
- **Manifest File**: [`manifest.json`](file:///c:/onep/new/baseairouting/demo-moe-schur/manifest.json) specifying attention parameters, expert look-around metadata, coupling gamma thresholds, and tensor file offsets.
- **Binary Tensors**:
  - `attention.f32`: Self-attention projection weights ($4 \times 4$ row-major float32).
  - `schur_compass.f32`: Serialized compass tuples `[alpha, beta, nu, q1, q2]`.
  - `expert-*-blocks.q4`: Quantized block-diagonal Schur shards.
  - `expert-*-w1.f32`, `expert-*-w2.f32`: Unsharded float32 projection fallbacks.

## 4. Output Contracts & Artifacts
- **Inference Invariants**:
  - Exact mode execution (`EfpeMode::Exact`) guarantees relative error $< 10^{-6}$ against reference dense execution.
  - Direction preview $y^{(0)}$ produces an intuitive angle preview without contaminating progressive butterfly accumulators.
- **Benchmark Metrics**: Provides deterministic byte-savings ($\approx 87.8\%$) and latency tracking for multi-tier cache memory models.

## 5. Architectural Invariants & Failure Modes
- **Architectural Invariants**:
  - Nilpotent coupling $\nu$ is stored strictly independently from eigenvalue coordinates $(\alpha, \beta)$.
  - Progressive shard sums accumulate strictly in $f64$ before rounding to $f32$ return arrays.
- **Failure Recovery**:
  - If deleted or corrupted, the runtime dynamically re-synthesizes the model via `create_demo_schur` with zero manual intervention.


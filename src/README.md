# src Module Specification

## 1. Overview & Operational Purpose
The `src/` directory contains the complete production Rust and NVIDIA CUDA PTX source code for `sri`: the High-Performance Mixture-of-Experts (MoE) Sparse Streaming Runtime and Cognitive Engine. It coordinates spectral Real Schur matrix routing, progressive Eigen-First Progressive Execution (EFPE), dual CUDA streams with PCIe DMA overlapping, W-TinyLFU pinned VRAM cache management, persistent HNSW prefix KV caching, submodular speculative decoding, and the persistent HTTP/SSE daemon with its embedded Mission Control web dashboard.

Its single responsibility is to deliver mathematically guaranteed, zero-allocation, low-latency MoE inference on resource-constrained consumer hardware (8 GB VRAM + 16 GB RAM + NVMe SSD).

## 2. Version & Specification Standard
- **Module Schema Version**: `v1.0.0` (Semantic Versioning).
- **Language Standards**: Rust 2021 Edition (MSRV 1.75+), NVIDIA PTX ISA (`sm_70` through `sm_90` / sm_89 Ada Lovelace).
- **Core Dependencies**:
  - `cudarc 0.19`: Safe CUDA driver API bindings, stream management, and memory transfers.
  - `fast-hnsw 1.0`: High-dimensional vector indexing for persistent SSD prefix lookups.
  - `safetensors 0.7`: Zero-copy deserialization of open-weight foundation models.
  - `memmap2 0.9`: High-throughput zero-copy OS memory mapping.
  - `kompact 0.12`: Sub-50 μs core-pinned actor dispatching.
  - `serde` / `serde_json`: Strongly-typed configuration and protocol serialization.

## 3. Input Contracts
- **CLI Invocations (`src/main.rs`)**:
  - Commands: `serve`, `mcp`, `bench-colibri`, `audit`, `schur-demo`, `efpe-demo`, `cascade`, `hybrid-solve`.
  - Flags: `--port`, `--manifest`, `--tokens`, `--experts`, `--topk`, `--effort`.
- **Model Checkpoints**:
  - Safetensors checkpoints (`config.json`, `model.safetensors`) converted via `src/import.rs`.
  - Native SRI legacy formats: `jev-q4-moe-v7`, `jev-schur-moe-v5`, `jev-q8-moe-v3`, `jev-ncm-moe-v3`.
- **API Payloads (`src/server.rs`)**:
  - HTTP `POST /v1/chat/completions` & `/v1/efpe/infer`: `{prompt, messages, vector, effort, stream}`.
  - JSON-RPC 2.0 MCP tool calls over `stdin`: `sri_prefix_lookup`, `sri_efpe_infer`, `sri_guardrail_audit`.

## 4. Output Contracts & Artifacts
- **Inference Outputs**:
  - Non-streaming JSON responses: OpenAI-compatible format with full `spectral_telemetry`.
  - Native SSE token streams: `data: {"token": "...", "tau_applied": 0.05, "mode": "ModeA_Fast", "lyapunov_error": 0.00021}`.
- **Hardware Telemetry (`GET /v1/telemetry/live`)**:
  - 60 Hz SSE frames containing `{timestamp_ms, vram_hits, ram_hits, ssd_misses, bytes_streamed, pinned_expert_ids, schur_eigenvalues, lyapunov_cumulative_error, downstream_tau, mode_a_tokens, mode_e_tokens}`.
- **Embedded Web Dashboard (`GET /`)**:
  - Self-contained single-file HTML5/CSS3/JS Mission Control interface rendered directly from daemon memory.

## 5. Architectural Invariants & Failure Modes
- **Invariants**:
  - Strict Parity Reality: Mode E full-rank reconstruction must maintain relative error $< 10^{-6}$ against dense reference.
  - Preview Direction Isolation: The initial preview vector $y^{(0)}$ must never be added into progressive accumulators.
  - Zero Driver Overhead: Hot decode loops must produce **zero heap allocations** (`cudaMalloc`) by relying entirely on the pre-allocated `ScratchPool`.
  - Softmax Temperature Preservation: Keyframe pooling must preserve attention variance via Pythagorean scaling within $\pm 0.03$.
- **Failure Modes & Fallbacks**:
  - CUDA Initialization Failure: Automatically falls back to concurrent CPU-AVX2 matrix evaluation.
  - Missing Gate Matrix: Defaults gracefully to uniform Top-K expert selection.
  - Downstream Error Compounding: Runtime Lyapunov controller dynamically clamps $\tau \to 0.0$ (Mode E exact) if cumulative error exceeds tolerance.


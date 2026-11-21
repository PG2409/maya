# Models Repository Specification

## 1. Overview & Operational Purpose
- **Operational Scope**: The `models` directory is the local storage tier for production and reference deep neural network weights, safetensors snapshots, and imported Hugging Face / checkpoint architectures (e.g. `tinymoe`).
- **Core Capabilities**: Hosts model configuration files (`config.json`), full-precision tensor binaries (`model.safetensors`), and pre-partitioned runtime layer representations (`jev-layer-0`).
- **Scope Boundaries**: Holds raw and intermediate model weights; weight transformations and sharding passes write their optimized representations to target directories or cache mounts.

## 2. Version & Specification Standard
- **Format Standard**: Hugging Face `safetensors` v0.4+ format and standard JSON configuration manifests.
- **Reference Model**: `tinymoe` (12-layer, 8-expert sparse MoE architecture with GQA and SwiGLU non-linearities).

## 3. Input Contracts
- **Download Entrypoints**: Acquired via `scripts/download_model.py` or Hugging Face CLI transfers.
- **Validation**: Strict tensor shape matching against `config.json` parameters before layer decomposition or Schur compilation.

## 4. Output Contracts & Artifacts
- **Output Artifacts**:
  - `jev-layer-*`: Decomposed layer representations suitable for SVD compression (`compress-svd`) or Schur transformation (`build_schur_layer`).
- **Immutability**: Raw `model.safetensors` files are strictly read-only and memory-mapped during ingestion passes.

## 5. Architectural Invariants & Failure Modes
- **Architectural Invariants**:
  - Large binary weight files (`*.safetensors`) must never be checked into version control repositories (`.gitignore` enforced).
  - Memory-mapped files must remain open and uncorrupted during runtime execution.
- **Failure Modes & Fallbacks**:
  - Missing weight files trigger deterministic `ModelNotFound` error returns directing the operator to run ingestion or download scripts.


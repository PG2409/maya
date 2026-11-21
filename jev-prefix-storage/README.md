# Prefix KV Storage Engine Specification

## 1. Overview & Operational Purpose
- **Operational Scope**: `jev-prefix-storage` provides disk-backed persistence for key-value (KV) activations, prompt prefix embeddings, and Hierarchical Navigable Small World (HNSW) semantic search indexes.
- **Core Capabilities**: Enables instantaneous prefix reuse across conversational turns, sub-millisecond retrieval of cached attention keys/values, and bounded memory playback without recomputing prompt transformer activations.
- **Scope Boundaries**: Dedicated to active session prefix caches and HNSW persistence; does not store static model weights.

## 2. Version & Specification Standard
- **Format Standard**: Binary serialized indirect device descriptors (`jev-prefix-kv-v1`), HNSW index graphs (`*.hnsw`), and JSON descriptor tables.
- **Index Architecture**: HNSW with $M=16$, $efConstruction=64$, cosine distance metric on normalized prefix vectors.

## 3. Input Contracts
- **Input Types**: Dense prompt embeddings ($f32$ arrays matching model dimension $d$), layer-wise attention KV cache blocks, and unique prefix hashes.
- **Invariants**: Embeddings must be $L_2$-normalized before insertion into the HNSW index.

## 4. Output Contracts & Artifacts
- **Output Artifacts**:
  - `prefix-index.hnsw`: Serialized graph index for similarity lookups.
  - `prefix-table.json`: Metadata linking prefix tokens, attention cache file offsets, and residency tiers.
- **Query Returns**: Cosine similarity match candidates exceeding threshold $\theta_{\text{prefix}} \ge 0.95$ for instant warm-start activation reuse.

## 5. Architectural Invariants & Failure Modes
- **Architectural Invariants**:
  - Thread-safe concurrent read access during inference passes.
  - Atomic file writes using write-then-rename to prevent partial corruption during ungraceful process termination.
- **Failure Modes & Fallbacks**:
  - Corrupted index files trigger transparent fallback to standard cold-start attention computation while scheduling background index regeneration.


# Graph Report - baseairouting  (2026-11-09)

## Corpus Check
- 33 files · ~128,410 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 118 file(s) not represented in the graph (top: .f32 77, .q8 33, .q4 3)
- WARNING: 118 of 157 files seen (75%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 741 nodes · 1586 edges · 35 communities (31 shown, 4 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 69 edges (avg confidence: 0.82)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- lib.rs
- sparse.rs
- server.rs
- CudaSparseExecutor
- kv_cache.rs
- import.rs
- MappedQ4Matrix
- stability.rs
- semantic.rs
- main.rs
- demo-moe-schur/manifest.json
- demo-moe-v2/manifest.json
- bench.rs
- speculative.rs
- demo-moe-schur-p1-m2/manifest.json
- demo-moe-ncm/manifest.json
- demo-moe-v2-ncm-l0-m4/manifest.json
- demo-moe-q8/manifest.json
- demo-moe-v2-svd-r4/manifest.json
- MappedQ8Matrix
- jev
- mod.rs
- CognitiveIntent
- SparseModel
- IndirectDeviceDescriptor
- .load
- MappedMatrix
- import_mixtral_layer
- write_matrix
- EigensolverError
- budget.rs
- SurrogateKind
- ncm_coarse_to_fine_execution
- EfpeMode

## God Nodes (most connected - your core abstractions)
1. `CudaSparseExecutor` - 38 edges
2. `SparseModel` - 31 edges
3. `AdaptiveResidencyManager` - 21 edges
4. `run()` - 20 edges
5. `create_demo_v2()` - 20 edges
6. `JevDaemonState` - 17 edges
7. `EdmeEngine` - 16 edges
8. `JevInput` - 16 edges
9. `RouterConfig` - 16 edges
10. `App` - 16 edges

## Surprising Connections (you probably didn't know these)
- `test_bench_harness_execution()` --calls--> `create_demo_v2()`  [INFERRED]
  src/bench.rs → src/sparse.rs
- `test_bench_colibri_execution()` --calls--> `create_demo_v2()`  [INFERRED]
  src/bench.rs → src/sparse.rs
- `SparseModel` --references--> `MemoryBudget`  [INFERRED]
  src/sparse.rs → src/budget.rs
- `test_schur_probe_cpu_gpu_parity()` --calls--> `build_schur_layer()`  [INFERRED]
  src/cuda_sparse.rs → src/import.rs
- `test_schur_probe_cpu_gpu_parity()` --calls--> `create_demo_v2()`  [INFERRED]
  src/cuda_sparse.rs → src/sparse.rs

## Import Cycles
- None detected.

## Communities (35 total, 4 thin omitted)

### Community 0 - "lib.rs"
Cohesion: 0.05
Nodes (43): cascade_pair_selection(), GateComponent, GateRequest, KompactRouter, learned_gate_controls_route(), select_cascade_pair(), semantic_route(), cascade() (+35 more)

### Community 1 - "sparse.rs"
Cohesion: 0.16
Nodes (10): BlockQ4_0, BlockQ8_0, create_demo_q4(), ExpertSpec, LookAroundDescriptor, ProgressiveStepTelemetry, Q8_BLOCK_SIZE, SchurRunReport (+2 more)

### Community 2 - "server.rs"
Cohesion: 0.08
Nodes (27): LyapunovPrecisionController, test_lyapunov_controller_tightens_tau(), TierHitStats, svd_compression_and_forward_parity(), test_build_schur_layer_exact_parity(), test_decompose_layer_to_ncm(), ChatChoice, ChatMessage (+19 more)

### Community 3 - "CudaSparseExecutor"
Cohesion: 0.08
Nodes (9): CudaSparseExecutor, GpuExpert, GpuWeightPayload, F32, Q4, Q8, Svd, HybridResult (+1 more)

### Community 4 - "kv_cache.rs"
Cohesion: 0.07
Nodes (32): compute_pythagorean_gamma(), cosine_similarity(), dequantize_vector_q4(), dot_product_q_k_q4(), KV_BLOCK_BYTES, KV_BLOCK_SIZE, KvCacheConfig, KvCacheLayer (+24 more)

### Community 5 - "import.rs"
Cohesion: 0.17
Nodes (22): build_schur_layer(), CompassValidationReport, compress_svd_layer(), compute_henrici_departure(), compute_surrogate_matrix(), dequantize_q4_0_buffer(), quantize_tefq_shards(), real_schur_decomposition() (+14 more)

### Community 6 - "MappedQ4Matrix"
Cohesion: 0.21
Nodes (5): butterfly_reduce_32(), MappedQ4Matrix, SparseExpert, test_q4_butterfly_reduction_ulp(), test_q4_quantization_round_trip()

### Community 7 - "stability.rs"
Cohesion: 0.11
Nodes (15): extract_and_patch_drift(), GuardrailReport, levenshtein_dist(), SymbolGuardrail, SymbolTable, AblationResult, FullStackAblationEngine, FullStackAblationReport (+7 more)

### Community 8 - "semantic.rs"
Cohesion: 0.17
Nodes (8): build_index(), CpuEncoder, IndexedMemory, learned_gate_changes_ranking(), MemoryFile, MemoryIndex, normalize(), persistent_index_round_trip()

### Community 9 - "main.rs"
Cohesion: 0.10
Nodes (9): bench_local(), bench_sparse(), main(), parse_byte_size(), run(), run_schur_demo(), run_sparse(), run_sparse_ncm() (+1 more)

### Community 10 - "demo-moe-schur/manifest.json"
Cohesion: 0.11
Nodes (18): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+10 more)

### Community 11 - "demo-moe-v2/manifest.json"
Cohesion: 0.11
Nodes (18): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+10 more)

### Community 12 - "bench.rs"
Cohesion: 0.21
Nodes (11): BenchResult, ColibriBenchResult, run_bench(), run_bench_colibri(), SpeculativeUnionMetric, test_bench_colibri_execution(), test_bench_harness_execution(), XorShift64 (+3 more)

### Community 13 - "speculative.rs"
Cohesion: 0.16
Nodes (13): Q4_BLOCK_SIZE, DraftToken, fused_dequant_swiglu_w2_cpu(), ScratchPool, SpeculativeConfig, SubmodularRouter, test_fused_swiglu_w2_parity(), test_scratch_pool_zero_allocations() (+5 more)

### Community 14 - "demo-moe-schur-p1-m2/manifest.json"
Cohesion: 0.11
Nodes (17): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+9 more)

### Community 15 - "demo-moe-ncm/manifest.json"
Cohesion: 0.13
Nodes (14): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+6 more)

### Community 16 - "demo-moe-v2-ncm-l0-m4/manifest.json"
Cohesion: 0.13
Nodes (14): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+6 more)

### Community 17 - "demo-moe-q8/manifest.json"
Cohesion: 0.15
Nodes (12): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+4 more)

### Community 18 - "demo-moe-v2-svd-r4/manifest.json"
Cohesion: 0.15
Nodes (12): attention, base_w1, base_w2, base_w3, dim, experts, format, gate (+4 more)

### Community 22 - "mod.rs"
Cohesion: 0.05
Nodes (32): ExecutionGuard, GuardTelemetry, PredictionDeltaRecord, RoutingOutcome, ColdFallback, HotHit, WarmFallback, test_guard_preserves_authority_and_handles_hot_hit_vs_fallback() (+24 more)

### Community 23 - "CognitiveIntent"
Cohesion: 0.12
Nodes (13): CognitiveDirectionEngine, CognitiveIntent, .DIM, CognitiveMode, ConversationalStandard, DeepSystemWorkflow, DenseAnalytical, ExploratoryAmbiguous (+5 more)

### Community 24 - "SparseModel"
Cohesion: 0.22
Nodes (5): dequantize_q4_0_slice(), SparseModel, test_efpe_boundary_prefetch(), test_efpe_mode_a_early_stop(), test_efpe_mode_e_exact_parity()

### Community 25 - "IndirectDeviceDescriptor"
Cohesion: 0.39
Nodes (4): IndirectDescriptorTable, IndirectDeviceDescriptor, .BYTE_SIZE, test_indirect_device_descriptor_serialization()

### Community 26 - ".load"
Cohesion: 0.39
Nodes (5): lazy_swiglu_parity_at_zero_threshold(), mapped_sparse_cpu_forward(), member_path(), q8_quantization_round_trip(), test_q4_model_forward_execution()

### Community 28 - "import_mixtral_layer"
Cohesion: 0.38
Nodes (6): export_tensor(), export_tensor_q4(), export_tensor_q8(), import_mixtral_layer(), quantize_q8_0(), test_q4_file_half_size_q8()

### Community 29 - "write_matrix"
Cohesion: 0.38
Nodes (7): decompose_layer(), test_ncm_coarse_to_fine_and_guardrail(), create_demo(), create_demo_ncm(), create_demo_q8(), write_matrix(), write_q8_matrix()

### Community 30 - "EigensolverError"
Cohesion: 0.33
Nodes (4): EigensolverError, ConvergenceFailure, InvalidMatrix, SizeMismatch

### Community 31 - "budget.rs"
Cohesion: 0.47
Nodes (3): MemoryBudget, test_budget_compute_mixtral_dimensions(), SparseManifest

### Community 32 - "SurrogateKind"
Cohesion: 0.40
Nodes (5): SurrogateKind, S1LinearSum, S2GatedProduct, S3SvdProjection, S4CoActivationJacobian

### Community 33 - "ncm_coarse_to_fine_execution"
Cohesion: 0.50
Nodes (3): ncm_coarse_to_fine_execution(), NcmHierarchy, NcmLevelConfig

### Community 34 - "EfpeMode"
Cohesion: 0.67
Nodes (3): EfpeMode, Approximate, Exact

## Knowledge Gaps
- **31 isolated node(s):** `jev`, `F32`, `Q8`, `Q4`, `Svd` (+26 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 225 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SparseModel` connect `SparseModel` to `lib.rs`, `sparse.rs`, `server.rs`, `CudaSparseExecutor`, `import.rs`, `MappedQ4Matrix`, `main.rs`, `bench.rs`, `MappedQ8Matrix`, `.load`, `MappedMatrix`, `budget.rs`?**
  _High betweenness centrality (0.079) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `run()` (e.g. with `build_schur_layer()` and `compress_svd_layer()`) actually correct?**
  _`run()` has 14 INFERRED edges - model-reasoned connections that need verification._
- **What connects `jev`, `F32`, `Q8` to the rest of the system?**
  _31 weakly-connected nodes found - possible missing edges._
- **Should `lib.rs` be split into smaller, more focused modules?**
  _Cohesion score 0.050645007166746296 - nodes in this community are weakly interconnected._
- **Why does `CudaSparseExecutor` connect `CudaSparseExecutor` to `SparseModel`, `server.rs`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `create_demo_v2()` (e.g. with `test_bench_colibri_execution()` and `test_bench_harness_execution()`) actually correct?**
  _`create_demo_v2()` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `server.rs` be split into smaller, more focused modules?**
  _Cohesion score 0.07510204081632653 - nodes in this community are weakly interconnected._
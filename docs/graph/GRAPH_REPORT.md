# Graph Report - baseairouting  (2026-12-10)

## Corpus Check
- 50 files · ~307,067 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: (none) 1, .mmd 1, .dot 1)

## Summary
- 1688 nodes · 3763 edges · 92 communities (78 shown, 14 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 125 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `906b9864`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Core Router & Solver API
- Sparse Quant Kernels (Q4/Q6/Q8)
- HTTP/MCP Daemon & Bench
- CUDA Sparse Executor
- Quantized KV Cache
- Model Import & Schur Decomposition
- Memory-Mapped Quant Matrices
- Long-Sequence Stability
- Semantic Memory Index
- CLI Entry & Demo Builders
- Looped MoE Transformer
- Model Inspection & Metadata
- OS Prefetch & Direct IO
- Speculative Decoding
- N-gram Memory Store
- PTX Kernel Parity (Quant)
- PDA Grammar Masker
- Windows IoRing HAL
- Prefix KV Store (HNSW)
- Q8 Mapped Matrix
- Cargo Workspace Packages
- Spectral Expert Routing
- Cognitive Intent Vectors
- Sparse Model & EFPE Forward
- MoE Layer Forward Pass
- Pareto Config Sweep
- Budget & AP Enforcement Tests
- IoRing Storage Backend
- Phase-0 Hardware Benchmarks
- Eigensolver Errors
- Hardware Budget & Doctor
- Paged Radix Attention Tree
- Adaptive MoE Router
- Aligned Pinned Staging Buffers
- TimesFM Trajectory Forecaster
- GGUF to TEFQ Conversion
- Win32 Process & Thread APIs
- OLMoE TEFQ Engine
- OLMoE Generation Config
- Triage Classifier & Bypass
- BSM Engine Config
- Adaptive Expert Residency
- HAL Skill Sandbox & Staging
- Ollama Solve & Cascade
- Entropy Keyframe Policy
- BSM Expert Cache Manager
- GGUF KV Value Types
- Symbol Guardrail & Patching
- IoRing Adversarial Tests
- Layer-Skip & Early Exit
- Tool Bypass Math Parser
- Execution Guard Telemetry
- Lookahead Prefetch Controller
- GGUF Binary Reader
- App Orchestration Facade
- Four-Tier Expert Store
- Aligned Direct-IO Buffer
- Model Adapter & KV Strategy
- Lock-Free Telemetry Bus
- Action Tier Permission Gate
- Spin Barrier & Kill Switch
- EDME Engine Lifecycle
- Hardware Governor States
- F32 Mapped Matrix
- Weight Precision Options
- Actor Gate Components
- Q4_K Scale Packing
- Direct-IO Stream Reader
- Expert Prefetch Strategies
- Cognitive Direction Engine
- Cognitive Modes
- GGUF Scalar Readers
- Learned Latency Gate
- EFPE Mode & MoE Streamer
- Attention KV Variants
- MLA Latent Attention
- Expert Surrogate Kinds
- IoRing Capability Probe
- Decoding Strategy Options
- Residency Policy Options
- Stability Guard Options
- SnapKV Filter
- Attention Sink Buffer
- Sensory Bridge (Screen/Voice)
- Compute Placement Options
- IO Path Options
- Partial Compute Options
- Bypass Kinds
- Speculative Drafter Trait
- CodeRabbit Config

## God Nodes (most connected - your core abstractions)
1. `CudaSparseExecutor` - 45 edges
2. `SparseModel` - 31 edges
3. `f16_to_f32()` - 28 edges
4. `QuantKind` - 25 edges
5. `OlmoeGpuRuntime` - 25 edges
6. `RunConfig` - 24 edges
7. `ModelMetadata` - 23 edges
8. `AdaptiveResidencyManager` - 23 edges
9. `CausalMoEModel` - 22 edges
10. `GgufKvValue` - 22 edges

## Surprising Connections (you probably didn't know these)
- `test_kernels_ptx_matvec_q4_indirect_vs_mapped_q4_matrix()` --references--> `DeviceBufHandle`  [INFERRED]
  tests/kernels_ptx_parity.rs → crates/jev-hal/src/lib.rs
- `prefetch_mmap_slice()` --calls--> `GetCurrentProcess()`  [INFERRED]
  src/os_prefetch.rs → crates/jev-hal/tests/ioring_adversarial.rs
- `test_kernels_ptx_matvec_q4_indirect_vs_mapped_q4_matrix()` --calls--> `f16_to_f32()`  [INFERRED]
  tests/kernels_ptx_parity.rs → crates/jev-hal/tests/ptx_parity.rs
- `synthetic_small_moe_meta()` --references--> `ModelMetadata`  [EXTRACTED]
  tests/budget_and_ap_enforcement.rs → src/inspect.rs
- `ColdIoRingReader` --references--> `RegisteredBufferId`  [EXTRACTED]
  src/olmoe.rs → crates/jev-hal/src/lib.rs

## Import Cycles
- 2-file cycle: `src/model.rs -> src/olmoe.rs -> src/model.rs`
- 3-file cycle: `src/convert.rs -> src/model.rs -> src/olmoe.rs -> src/convert.rs`

## Communities (92 total, 14 thin omitted)

### Community 0 - "Core Router & Solver API"
Cohesion: 0.16
Nodes (13): default_cold_penalty(), default_encoder_model(), default_endpoint(), default_gpu_load_penalty(), default_latency_penalty(), default_telemetry_interval_ms(), default_top_k(), ExpertAnswer (+5 more)

### Community 1 - "Sparse Quant Kernels (Q4/Q6/Q8)"
Cohesion: 0.08
Nodes (34): test_ncm_coarse_to_fine_and_guardrail(), BlockIQ2_XXS, BlockIQ3_S, BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, create_demo() (+26 more)

### Community 2 - "HTTP/MCP Daemon & Bench"
Cohesion: 0.06
Nodes (32): BenchResult, ColibriBenchResult, run_bench(), run_bench_colibri(), SpeculativeUnionMetric, test_bench_colibri_execution(), test_bench_harness_execution(), XorShift64 (+24 more)

### Community 3 - "CUDA Sparse Executor"
Cohesion: 0.05
Nodes (22): assert_slice_close(), cpu_avx2_dot_rows_ref(), cpu_iq2_v4_row_dot(), cpu_q4k_v4_row_dot(), f16_to_f32(), fill_iq2_soa_pattern(), fill_q4k_pattern(), silu_f32() (+14 more)

### Community 4 - "Quantized KV Cache"
Cohesion: 0.12
Nodes (23): compute_pythagorean_gamma(), cosine_similarity(), dequantize_kivi_v2(), dequantize_vector_q4(), dot_product_q_k_q4(), KiviBlock, KV_BLOCK_BYTES, KV_BLOCK_SIZE (+15 more)

### Community 5 - "Model Import & Schur Decomposition"
Cohesion: 0.08
Nodes (42): build_schur_layer(), CompassValidationReport, compress_svd_layer(), compute_henrici_departure(), compute_spectral_importance(), compute_surrogate_matrix(), create_demo_schur(), decompose_layer() (+34 more)

### Community 6 - "Memory-Mapped Quant Matrices"
Cohesion: 0.09
Nodes (8): butterfly_reduce_32(), MappedIQ2Matrix, MappedIQ3Matrix, MappedQ4KMatrix, MappedQ4Matrix, read_u16_le(), SparseExpert, test_q4_butterfly_reduction_ulp()

### Community 7 - "Long-Sequence Stability"
Cohesion: 0.16
Nodes (10): AblationResult, FullStackAblationEngine, FullStackAblationReport, KeyframeAnchorPolicy, LongSequenceRmsTracker, PythagoreanActivationRestorer, test_full_stack_ablation_quality_vs_bytes(), test_keyframe_anchor_policy_resets_tau() (+2 more)

### Community 8 - "Semantic Memory Index"
Cohesion: 0.22
Nodes (6): build_index(), IndexedMemory, learned_gate_changes_ranking(), MemoryFile, MemoryIndex, persistent_index_round_trip()

### Community 9 - "CLI Entry & Demo Builders"
Cohesion: 0.10
Nodes (9): bench_local(), bench_sparse(), main(), parse_byte_size(), run(), run_schur_demo(), run_sparse(), run_sparse_ncm() (+1 more)

### Community 10 - "Looped MoE Transformer"
Cohesion: 0.13
Nodes (9): LoopedMoEConfig, CausalMoEModel, LoopedGenerateOutput, ModelConfig, RMSNorm, test_looped_moe_forward_and_act_halting(), test_model_forward_parity_vs_huggingface_reference(), test_schur_phase_shift_dispersal() (+1 more)

### Community 11 - "Model Inspection & Metadata"
Cohesion: 0.11
Nodes (26): ArchitectureFamily, Dense, HybridSSM, MoE, ArchitectureRegistry, AttentionType, GQA, MHA (+18 more)

### Community 12 - "OS Prefetch & Direct IO"
Cohesion: 0.18
Nodes (5): DirectIoReader, PAGE_SECTOR_ALIGNMENT, prefetch_mmap_slice(), prefetch_slice(), test_prefetch_slice_lifecycle()

### Community 13 - "Speculative Decoding"
Cohesion: 0.10
Nodes (16): DraftToken, EagleMtpDrafter, RouteDraft4TierArgs, ScratchPool, SpeculativeBreakEvenGovernor, SpeculativeConfig, SubmodularRouter, test_4tier_draft_routing_affinity() (+8 more)

### Community 14 - "N-gram Memory Store"
Cohesion: 0.10
Nodes (15): HEADER_SIZE, NGRAM_FILE_MAGIC, NGRAM_FILE_VERSION, NgramEntry, NgramKey, NgramMemoryBuilder, NgramMemoryStore, .SLOT_HEADER_SIZE (+7 more)

### Community 15 - "PTX Kernel Parity (Quant)"
Cohesion: 0.13
Nodes (29): quantize_tefq_mixed_shards(), dequantize_iq2_xxs_slice(), dequantize_iq3_s_slice(), dequantize_q6_k_slice(), f16_to_f32(), f32_to_f16(), get_iq2_codebook(), matvec_q4_k_cpu() (+21 more)

### Community 16 - "PDA Grammar Masker"
Cohesion: 0.19
Nodes (9): PdaGrammarMasker, PdaState, Complete, ExpectArrayCommaOrClose, ExpectColon, ExpectObjectCommaOrClose, ExpectObjectKey, ExpectValue (+1 more)

### Community 17 - "Windows IoRing HAL"
Cohesion: 0.07
Nodes (38): HardwareProbe, detect_pcie_lspm_enabled(), FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ_WRITE, FnBuildIoRingReadFile, FnBuildIoRingRegisterBuffers, FnBuildIoRingRegisterFileHandles (+30 more)

### Community 18 - "Prefix KV Store (HNSW)"
Cohesion: 0.10
Nodes (12): KvEntry, KvPayload, Fp32, Q4, PrefixKvStore, PrefixManifest, PrefixMatch, PrefixMetadata (+4 more)

### Community 22 - "Spectral Expert Routing"
Cohesion: 0.20
Nodes (6): ActivationTraceCollector, EigenDirection, LayerSpectralBasis, SpectralRouter, test_graph_laplacian_and_family_extraction(), test_trace_collector_and_spectral_decomposition()

### Community 23 - "Cognitive Intent Vectors"
Cohesion: 0.36
Nodes (3): CognitiveIntent, .DIM, test_cognitive_intent_distance_and_projection()

### Community 24 - "Sparse Model & EFPE Forward"
Cohesion: 0.13
Nodes (9): MemoryBudget, test_schur_probe_cpu_gpu_parity(), dequantize_q4_0_slice(), ExpertMarginSelection, ProgressiveStepTelemetry, SchurCompassEval, SchurRunReport, SelectedBlockTelemetry (+1 more)

### Community 25 - "MoE Layer Forward Pass"
Cohesion: 0.27
Nodes (8): AttentionLayer, BlockScratch, LayerKvCache, Linear, LoopStepConfig, MoEExpert, MoELayer, test_olmoe_pre_rope_qk_norm_divergence()

### Community 26 - "Pareto Config Sweep"
Cohesion: 0.15
Nodes (23): BsmTelemetry, compute_pareto_front(), default_computes(), default_decodings(), default_guards(), default_io_paths(), default_kvs(), default_placements() (+15 more)

### Community 27 - "Budget & AP Enforcement Tests"
Cohesion: 0.10
Nodes (16): HardwareProfile, MemoryTopology, DiscretePcie, Unified, SimdIsa, Amx, Avx2Fma, Avx512 (+8 more)

### Community 28 - "IoRing Storage Backend"
Cohesion: 0.14
Nodes (10): IoReadRequest, PinnedBufferSlice, RegisteredBufferId, RegisteredFileHandle, StorageBackend, CloseHandle(), HIoRing, IoRingInner (+2 more)

### Community 29 - "Phase-0 Hardware Benchmarks"
Cohesion: 0.09
Nodes (36): PayloadBenchmark, Phase0Calibration, QuantKind, Bf16, F32, Fp16, Iq1M, Iq2Xs (+28 more)

### Community 30 - "Eigensolver Errors"
Cohesion: 0.33
Nodes (4): EigensolverError, ConvergenceFailure, InvalidMatrix, SizeMismatch

### Community 31 - "Hardware Budget & Doctor"
Cohesion: 0.06
Nodes (36): CanRunResult, ChunkedPrefillScheduler, ConstraintStrategyPlanner, HardwareInfo, LyapunovPrecisionController, PcieRooflineGovernor, PlanResult, resolve_cli_hw_and_meta() (+28 more)

### Community 32 - "Paged Radix Attention Tree"
Cohesion: 0.18
Nodes (5): PagedRadixAttentionTree, RadixBlockTable, RadixNode, RadixPhysicalPage, test_paged_radix_tree_prefix_match_and_cow_branching()

### Community 33 - "Adaptive MoE Router"
Cohesion: 0.19
Nodes (13): cascade_pair_selection(), GateRequest, KompactRouter, learned_gate_controls_route(), select_cascade_pair(), semantic_route(), GpuState, ModelProfile (+5 more)

### Community 34 - "Aligned Pinned Staging Buffers"
Cohesion: 0.07
Nodes (11): AlignedPageBuffer, ComputeBackend, DeviceBufHandle, IndirectDeviceDescriptor, .BYTE_SIZE, PinnedBufferSlice<'a>, PinnedStagingBuffer, StagingDropHook (+3 more)

### Community 35 - "TimesFM Trajectory Forecaster"
Cohesion: 0.17
Nodes (13): test_timesfm_detects_hesitation_margin_drop(), test_timesfm_forecaster_step_and_polar_continuity(), TIMESFM_FEATURES, TIMESFM_FORECAST_STEPS, TIMESFM_HEAD_DIM, TIMESFM_HEADS, TIMESFM_MODEL_DIM, TIMESFM_OUT_DIM (+5 more)

### Community 36 - "GGUF to TEFQ Conversion"
Cohesion: 0.17
Nodes (16): BaseWeightDescriptor, convert_model_to_tefq_shards(), DIRECT_IO_WINDOW_BYTES, GgufArchMetadata, GgufTensorInfo, GgufTokenizerMetadata, pad_to_4096_page_boundary(), profile_expert_usage() (+8 more)

### Community 37 - "Win32 Process & Thread APIs"
Cohesion: 0.15
Nodes (17): CreateFileW(), CreateToolhelp32Snapshot(), GetCurrentThread(), GetProcAddress(), Handle, INVALID_HANDLE_VALUE, IoRingBufferInfo, K32GetProcessMemoryInfo() (+9 more)

### Community 38 - "OLMoE TEFQ Engine"
Cohesion: 0.09
Nodes (20): test_gguf_bpe_tokenizer_round_trip(), apply_neox_rope(), build_tokenizer_from_gguf_metadata(), bytes_to_f32_vec(), ExpertCatalogEntry, MatrixWeight, Cpu, Gpu (+12 more)

### Community 39 - "OLMoE Generation Config"
Cohesion: 0.12
Nodes (4): OlmoeGenerateConfig, OlmoeGenerateResult, OlmoeTelemetry, sample_next_token()

### Community 40 - "Triage Classifier & Bypass"
Cohesion: 0.17
Nodes (10): BypassResponse, run_triage_benchmark(), test_triage_classifier_routing(), TriageClassifier, TriageDecision, Bypass, System1ModeA, System2ModeE (+2 more)

### Community 41 - "BSM Engine Config"
Cohesion: 0.15
Nodes (14): BsmEngine, BsmEngine<'a>, ExpertLocation, ColdNvme, HotVram, StageRing, WarmRam, ExpertState (+6 more)

### Community 42 - "Adaptive Expert Residency"
Cohesion: 0.11
Nodes (12): AdaptiveResidencyManager, DoubleBufferedStageRing, ExpertResidencyRecord, ResidencyTelemetry, ResidencyTier, Cold, Hot, Predicted (+4 more)

### Community 43 - "HAL Skill Sandbox & Staging"
Cohesion: 0.09
Nodes (12): AgentRuntime, CompiledSkill, ModelOrchestrator, PermissionGate, pipelined_layer_time_ms(), SkillReport, SkillSandbox, stage_sub_chunks() (+4 more)

### Community 44 - "Ollama Solve & Cascade"
Cohesion: 0.17
Nodes (11): cascade(), CascadeResult, hybrid_solve(), HybridSolveResult, JevInput, Activity, Prompt, ollama_request() (+3 more)

### Community 45 - "Entropy Keyframe Policy"
Cohesion: 0.25
Nodes (5): EntropyKeyframePolicy, KeyframeDecision, ForceModeE, Normal, test_entropy_keyframe_forces_mode_e_on_spike()

### Community 46 - "BSM Expert Cache Manager"
Cohesion: 0.25
Nodes (4): BsmCacheManager, BsmRunStats, test_bsm_cache_manager_lru_and_learned_pinning(), test_margin_hesitation_prefetch_trigger()

### Community 47 - "GGUF KV Value Types"
Cohesion: 0.21
Nodes (17): GgufKvValue, Bool, F32, F32Array, F64, I16, I32, I64 (+9 more)

### Community 48 - "Symbol Guardrail & Patching"
Cohesion: 0.25
Nodes (6): extract_and_patch_drift(), GuardrailReport, levenshtein_dist(), SymbolGuardrail, SymbolTable, KvPoolPolicy

### Community 49 - "IoRing Adversarial Tests"
Cohesion: 0.18
Nodes (11): current_handle_count(), GetCurrentProcess(), GetProcessHandleCount(), make_temp_file(), test_ioring_empty_batch_and_tail_read_past_eof(), test_ioring_empty_reregister_clears_kernel_tables(), test_ioring_poll_completions_prepopulated_out_tags_does_not_skip_wait(), test_ioring_queue_depth_bounds_above_hw_caps() (+3 more)

### Community 50 - "Layer-Skip & Early Exit"
Cohesion: 0.21
Nodes (9): LayerSkipController, LayerSkipDecision, Continue, ExitAndDraft, LayerSkipVerification, test_layerskip_controller_triggers_early_exit_and_verifies(), test_typesafe_confidence_hook_modulates_tau(), TypeSafeConfidenceHook (+1 more)

### Community 51 - "Tool Bypass Math Parser"
Cohesion: 0.30
Nodes (5): MathTok, Num, Op, test_tool_bypass_evaluates_arithmetic_and_json(), ToolBypassRouter

### Community 52 - "Execution Guard Telemetry"
Cohesion: 0.23
Nodes (11): ExecutionGuard, GuardSubsystems, GuardTelemetry, PredictionDeltaRecord, RoutingOutcome, ColdFallback, HotHit, WarmFallback (+3 more)

### Community 53 - "Lookahead Prefetch Controller"
Cohesion: 0.30
Nodes (7): LookaheadPredictor, PrefetchController, PrefetchDecision, PrefetchHardwareProfile, PrefetchPlan, test_cost_aware_prefetch_approves_high_prob_warm_expert(), test_hesitation_prefetch_triggers_on_low_margin()

### Community 55 - "GGUF Binary Reader"
Cohesion: 0.25
Nodes (5): convert_gguf_to_tefq_shards(), find_arch_kv(), ggml_tensor_bytes(), ggml_type_layout(), parse_stacked_expert_name()

### Community 56 - "App Orchestration Facade"
Cohesion: 0.37
Nodes (4): gpu_state(), installed_models(), resident_models(), App

### Community 57 - "Four-Tier Expert Store"
Cohesion: 0.29
Nodes (5): CachedExpert, CpuPack, Gpu, ColdIoRingReader, FourTierExpertStore

### Community 59 - "Model Adapter & KV Strategy"
Cohesion: 0.17
Nodes (10): KvStrategy, Csa2CrossLayer, MlaLatent, StandardGqa, ModelAdapter, ModelSpec, RoutingFunc, SigmoidNoAuxBias (+2 more)

### Community 60 - "Lock-Free Telemetry Bus"
Cohesion: 0.25
Nodes (3): LockFreeTelemetryBus, TelemetryBus, TelemetrySample

### Community 61 - "Action Tier Permission Gate"
Cohesion: 0.20
Nodes (9): ActionRequest, ActionTier, Tier0ReadOnly, Tier1ReversibleLocalEdit, Tier2MajorSideEffect, GateDecision, Allow, Deny (+1 more)

### Community 63 - "EDME Engine Lifecycle"
Cohesion: 0.29
Nodes (3): EdmeConfig, EdmeEngine, test_edme_end_to_end_lifecycle()

### Community 64 - "Hardware Governor States"
Cohesion: 0.22
Nodes (7): GovernorState, EmergencyShed, ForegroundYield, MaxPushIdle, ThermalThrottle, HardwareGovernor, MemoryBudgets

### Community 66 - "Weight Precision Options"
Cohesion: 0.25
Nodes (7): WeightPrecision, FP32, IQ2_XXS, Q4_0, Q4_K, Q8_0, SpectralMixedTEFQ

### Community 68 - "Q4_K Scale Packing"
Cohesion: 0.33
Nodes (5): dequantize_q4_k_slice(), pack_q4k_scales(), test_q4k_quantization_round_trip(), test_q4k_scales_packing_unpacking_lossless(), unpack_q4k_scales()

### Community 70 - "Expert Prefetch Strategies"
Cohesion: 0.29
Nodes (7): ExpertPrefetch, EdmeCoActivation, MarginHesitation, None, RouterLookahead, SchurCompassPass0, TimesFmPhasor

### Community 71 - "Cognitive Direction Engine"
Cohesion: 0.36
Nodes (3): CognitiveDirectionEngine, test_appraiser_detects_rigorous_reasoning(), test_appraiser_distinguishes_code_from_chat()

### Community 72 - "Cognitive Modes"
Cohesion: 0.25
Nodes (7): CognitiveMode, ConversationalStandard, DeepSystemWorkflow, DenseAnalytical, ExploratoryAmbiguous, RigorousAlgorithmic, TechnicalImplementation

### Community 73 - "GGUF Scalar Readers"
Cohesion: 0.80
Nodes (4): read_gguf_str(), read_u32_le(), read_u64_le(), skip_gguf_scalar()

### Community 75 - "EFPE Mode & MoE Streamer"
Cohesion: 0.29
Nodes (4): EfpeMode, ApproximateModeA, ExactModeE, MoEStreamer

### Community 76 - "Attention KV Variants"
Cohesion: 0.29
Nodes (7): AttentionKv, FullKv, KiviQ4Q2, MlaLatent, SnapKv, StreamingSinks, parse_kv()

### Community 77 - "MLA Latent Attention"
Cohesion: 0.38
Nodes (3): MlaAttentionEngine, MlaCacheEntry, test_mla_compressed_latent_attention()

### Community 78 - "Expert Surrogate Kinds"
Cohesion: 0.40
Nodes (5): SurrogateKind, S1LinearSum, S2GatedProduct, S3SvdProjection, S4CoActivationJacobian

### Community 79 - "IoRing Capability Probe"
Cohesion: 0.40
Nodes (4): GetModuleHandleA(), IoRingCapabilities, LoadLibraryA(), query_ioring_capabilities()

### Community 80 - "Decoding Strategy Options"
Cohesion: 0.33
Nodes (6): DecodingStrategy, CacheBiasedUnion, EagleMtp, Greedy, NGramSpeculative, parse_decoding()

### Community 81 - "Residency Policy Options"
Cohesion: 0.33
Nodes (6): ResidencyPolicy, LearnedPinning, Lfu, Lru, WTinyLfuHysteresis, parse_residency()

### Community 82 - "Stability Guard Options"
Cohesion: 0.33
Nodes (6): StabilityGuards, EntropyAnchor, KeyframeModeE32, LyapunovTau, None, parse_guards()

### Community 83 - "SnapKV Filter"
Cohesion: 0.40
Nodes (3): pool_values(), SnapKvFilter, test_snapkv_retains_heavy_hitters_and_pools_summary()

### Community 86 - "Compute Placement Options"
Cohesion: 0.40
Nodes (5): ComputePlacement, AllGpu, CpuColdRescue, SplitHybrid, parse_placement()

### Community 87 - "IO Path Options"
Cohesion: 0.40
Nodes (5): IoPath, DirectIoAligned, MmapPrefetch, MmapStandard, parse_io()

### Community 88 - "Partial Compute Options"
Cohesion: 0.40
Nodes (5): PartialCompute, EfpeModeA, FullExpert, LayerSkip, parse_compute()

### Community 89 - "Bypass Kinds"
Cohesion: 0.40
Nodes (5): BypassKind, Arithmetic, BaseConversion, JsonValidation, RegexMatch

## Knowledge Gaps
- **147 isolated node(s):** `Dense`, `HybridSSM`, `MoE`, `GQA`, `MHA` (+142 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 403 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `QuantKind` connect `Phase-0 Hardware Benchmarks` to `CUDA Sparse Executor`, `Model Adapter & KV Strategy`, `HAL Skill Sandbox & Staging`?**
  _High betweenness centrality (0.042) - this node is a cross-community bridge._
- **What connects `Dense`, `HybridSSM`, `MoE` to the rest of the system?**
  _147 weakly-connected nodes found - possible missing edges._
- **Should `Sparse Quant Kernels (Q4/Q6/Q8)` be split into smaller, more focused modules?**
  _Cohesion score 0.08084163898117387 - nodes in this community are weakly interconnected._
- **Why does `AlignedPageBuffer` connect `Aligned Pinned Staging Buffers` to `OLMoE TEFQ Engine`, `HAL Skill Sandbox & Staging`, `Windows IoRing HAL`, `IoRing Adversarial Tests`, `Concurrency Stress Tests`, `Four-Tier Expert Store`, `Phase-0 Hardware Benchmarks`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Should `HTTP/MCP Daemon & Bench` be split into smaller, more focused modules?**
  _Cohesion score 0.06229508196721312 - nodes in this community are weakly interconnected._
- **Why does `GgufKvValue` connect `GGUF KV Value Types` to `GGUF to TEFQ Conversion`, `GGUF Binary Reader`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Should `CUDA Sparse Executor` be split into smaller, more focused modules?**
  _Cohesion score 0.05230678812812224 - nodes in this community are weakly interconnected._
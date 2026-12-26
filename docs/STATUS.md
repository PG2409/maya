# SRI Architectural & Feature Reality Audit

> **Audit Date:** 2026-12-10 (synchronized with `SRI_MASTER_ROADMAP.md` §1.2–§1.5)
> **Target Machine:** Windows 11 (WDDM), NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM), 16 GB System RAM, NVMe SSD
> **Verified Test Baseline (`cargo test --workspace`):** **160 passed, 0 failed, 0 ignored** (124 lib + 5 `budget_and_ap_enforcement` + 2 `direct_io_adversarial` + 6 `kernels_ptx_parity` + 8 `sri-hal` lib + 4 `concurrency_stress` + 9 `ioring_adversarial` + 2 `ptx_parity`)
> **Full Execution Plan:** See `SRI_MASTER_ROADMAP.md` for the ten audit facts (§1.1), hardcoded memory assumptions (§1.6), untested integration boundaries (§1.7), dead-code/doc decisions (§1.8), and Phases 0–8.

---

## Maya v1.0, Week 1 (2026-12-23)

Built and tested: run modes, encrypted keys, online chat through the gateway, model list and switching, size-first downloads, GGUF conversion from the app, the Task & Context Graph with its file, and the context extractor. Emotion reading of people is removed.

Not verified: online chat against a real provider (stubs only; no key was used), converting a downloaded GGUF and running it. The HTTPS size, hash, download and resume calls were run against huggingface.co.

## Maya v1.0, Weeks 2-4 (partial)

Week 2, built and tested: Goals on the graph (recipes with a required check step, patch merge with stale refusal, revise loop, hybrid escalation, resume, stop), a model per agent and per step, local model servers (Ollama, LM Studio) over loopback, fallback to the next model when one can't be reached, limits on each run (30 model calls, 15 minutes), spending caps, the Doctor's run-mode advice, the goals page, and the taste profile. Three real goals ran on OLMoE; the code answer was wrong and the same model passed it.

Added after that: a goal can carry up to 10 Python tests (`call == expected`). They replace the model's check, so a result that fails them is never shown as done. On OLMoE the code fix that was wrongly passed is now refused; the model still doesn't write the right code. The test sandbox is not a security boundary against hostile code.

Checker accuracy, measured on 8 right and 8 wrong answers (small set; the labels were chosen on the same set):

| Checker | wrong refused | right accepted |
|---|---|---|
| OLMoE 1B, unlabelled or labelled | 0/8 | 8/8 |
| Qwen3-Coder-30B, unlabelled | 7/8 | 7/8 |
| Qwen3-Coder-30B, original and result labelled | 8/8 | 8/8 |

On six new code answers the 30B model judged 4 correctly with the label "The original" and 5 with "The old code, which the request asks to change", which is now used for code. The one it still misses is a wrong approval: `age > 18` for "true from age 18". A model's check is an opinion; tests are proof.

So a local model sits a three-question exam once per start before its approval counts (`swarm::exam`). Online models are not examined, because that would spend the user's money.

Week 2, not built: permission tickets and draft folders, forced-JSON sampling and confidence, the success estimate, shared context between goals, and moving the older job pages onto recipes.

Not verified: goals against a real online provider or a real local server (stubs only).

Week 3, built and tested: story 2, a bug fixed in the user's own project (index, find, write, cheap checks, tests, Apply, Undo). Run for real in Offline mode on a 4-file sample shop: OLMoE 1B in 24 s and Qwen3-Coder-30B in 90 s both fixed the right function and passed both tests; Undo gave back the same file. Hybrid was not run for this flow; Online was tested against a stub only.

Story 2 limits: one function per fix; only the 8 best matching files are read; a test sees one file without its imports or a page; only .py and .js files can be tested.

Week 3, the other flows, built and tested ([src/maya/recipes.rs](../src/maya/recipes.rs), [src/maya/agents.rs](../src/maya/agents.rs)):

- Story 1, the learning plan: topics, a time check by rule, then videos. With the user's own YouTube key in Online or Hybrid mode it uses the official Data API; otherwise search links.
- Documents to charts, tables, timelines and flows, and meetings to notes, each with fixed rules before the model's check. Notes are posted only when the user presses Post.
- One office goal shared by 2 or 3 people. Each person's notes reach only their own agent. After a refusal the writer's mood changes its prompt, on this computer only.
- Personal agents made by typing or voice, offered at a daily time, run only when the user asks.

Real Offline runs: on OLMoE 1B each flow took 13 to 21 s. The learning plan was done; pictures and meeting notes ended "not checked"; the shared report was refused twice because the model kept an invented percentage. On Qwen3-Coder-30B the learning plan, timeline and shared report were done (30 to 123 s); the checker refused a correct chart and correct meeting notes over wording. The page now shows such a draft with the reason; that change was tested with a stub, not run again on the 30B.

Limits: a picture's document is at most about 4,800 characters; fixed rules can't see a wrong owner who is named in the transcript (OLMoE made that mistake); the agent schedule works only while the page is open.

Not verified: a real YouTube key, a real online provider, and Hybrid for these flows (stubs only).

Week 4, built and tested:

- The live graph of a goal ([ui/app.js](../ui/app.js), `goalGraph`): place, share of the notes read, what backs each step, time and spending limits, Pause, Resume and Cancel. Running goals show in the side panel on every page.
- The setup page ([src/maya/setup.rs](../src/maya/setup.rs)). Maya opens without a model and remembers the last one. A run-mode question once, and a short spoken greeting after signing in.
- `release/make-release.ps1` makes `target/Maya-1.0`; [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) lists what to check by hand.

Checked by driving a real browser (Edge, headless) against the release folder, with empty data and no flags: first account, setup page, model in use after about 5 s, greeting switched on, a goal with Pause, Resume and Cancel, a shared goal's graph, Settings, and a restart that came back with the same model.

Every Week 3 flow was run again for real, Offline. OLMoE 1B, 12 to 25 s each: the bug fix passed its tests and Undo gave back the same file; the learning plan was done; chart, timeline and meeting notes ended "not checked"; the shared report was refused for an invented 30%. Qwen3-Coder-30B, 38 to 141 s each: the bug fix passed its tests and Undo gave back the same file; learning plan, chart, timeline and shared report done; the meeting notes were refused over wording, so they are shown as a draft that can't be posted.

Not verified: the spoken greeting and speech input by ear, **Start Maya.cmd** with its window and tray, a real online provider, Hybrid for these flows, and a computer other than the one Maya is built on. In two of the browser runs one page request failed inside Edge with a Windows "no buffer space" error; the page asked again and carried on. 2,400 requests in a direct comparison, with and without a model loaded, gave no failure, so the cause is not known.

Added after Week 4, built and tested:

- **Side by side** ([src/maya/swarm.rs](../src/maya/swarm.rs), `run_beside`): reading steps that wait for nothing run together, up to 4 online and 1 on this computer, which has one graphics card. Offline goals are therefore not faster.
- **Pair mode** ([src/maya/control.rs](../src/maya/control.rs), `carry_on`): after Esc or a question, "continue" offers the rest of the task, planned from the screen as it is then. It needs Allow once again, and works for 30 minutes in the same session.
- **An office code fix without you** ([src/maya/later.rs](../src/maya/later.rs)): starts at a set time while Maya is open, or when Maya is next opened. Only with a project folder and tests, only on this computer. The company's rules are asked again at the start. The fix waits for Apply.
- **Earned trust** ([src/maya/trust.rs](../src/maya/trust.rs)): after 20 clean runs in a row judged by the user's tests, and a check test (at least 90% of wrong answers caught, at most 20% of right ones refused), the user may let a model on this computer apply its fix without asking. Never team files. One refused result, or one Undo of such a change, starts the count again.

Real Offline runs with the person signed out: OLMoE 1B and Qwen3-Coder-30B both started at the set minute, passed both tests, left the file alone until Apply, and Undo gave back the same file. OLMoE took the check test in 314 s and failed it (71% caught, 4% refused), so it can't be trusted yet.

Not verified: a check test or 20 real clean runs on the 30B, so no real model has earned trust; steps side by side with a real online provider; "continue" on a real screen (all three with stand-ins only).

Fixed on the way: a goal that ended while the page was asking about it could show as "stopped" until the page was opened again.

Not built in v1.0: permission tickets, the success estimate, code signing.

---

## §1.2 Reality inventory: Production-Wired

Definition: on the live CLI or daemon path **and** backed by tests that execute it.

| Module | Key symbols | Evidence | Gaps |
|---|---|---|---|
| `crates/sri-hal/src/windows_hal.rs` | `WindowsIoRingStorage`, `WindowsHardwareProbe`, `query_ioring_capabilities`, `probe_cpu_efficiency_topology` | Cold path in `olmoe.rs:239`, plus `doctor`. 9 `ioring_adversarial` and 4 `concurrency_stress` tests | VRAM read via `nvidia-smi` subprocess. No VNNI, thermal, AC-power or NVMe-throughput probe. |
| `crates/sri-hal/src/lib.rs` (core) | `AlignedPageBuffer`, `PinnedStagingBuffer`, `stage_sub_chunks`, `HardwareProfile`, `StorageBackend`, `HardwareProbe`, `IndirectDeviceDescriptor` (64 B) | `stage_sub_chunks` used in the `olmoe.rs` batch stage. 6 unit tests | `HardwareProfile` lacks throughput and thermal fields |
| `src/convert.rs` + `src/os_prefetch.rs` | `convert_gguf_to_tefq_shards`, `DirectIoReader`, `StreamingManifest` | `sri convert` produced `C:\onep\models\olmoe_tefq`. 3+2+2 tests | No Qwen3 metadata (`attention_key_length`, `expert_weights_norm`, `token_type`). Import cycle `convert → model → olmoe → convert`. |
| `src/inspect.rs` | `GgufInspector`, `ArchitectureRegistry`, `HfRemoteProbe` | `sri inspect`, `/v1/plan`. 3 tests | `head_dim = hidden/32` hardcoded (`inspect.rs:909`) |
| `src/doctor.rs` | `DoctorEngine` | `sri doctor`, `/v1/doctor`. 3 tests | 768 MiB reserve constant. DeepSeek default shard path hardcoded (`doctor.rs:524`). |
| `src/budget.rs` (planner only) | `ConstraintStrategyPlanner`, `PlanResult`, `CanRunResult` | `sri plan` and `can-run`. 7+5 tests | **The engine never consumes its plans.** More than 15 literal reserves (lines 255, 290, 329, 370, 442, 495, 536, 602, 781). |
| `src/cuda_sparse.rs` (`OlmoeGpuRuntime` half) + `src/kernels.ptx` | `matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`, `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace` | Used by `olmoe.rs`. 6 `kernels_ptx_parity` and 2 `ptx_parity` tests. All 18 kernel names the code loads exist among the 19 PTX `.entry` points; only `matblock_q4` is never loaded (the `futur.md` missing-kernel gap is closed). | No Q5_K kernel. No RMSNorm, RoPE or attention kernels. No CUDA Graphs on the live path. |
| ⚠ `src/olmoe.rs` | `TefqOlmoeEngine`, `FourTierExpertStore`, `ColdIoRingReader`, `build_tokenizer_from_gguf_metadata` | Live through `sri generate` (`main.rs:1902+`). **0 tests.** | Wired but untested. Tiering loses coverage on eviction (`olmoe.rs:406-410`), promotion drops from WARM (`olmoe.rs:453`) with 3 synchronous H2D copies (`olmoe.rs:380-394`), `head_dim = hidden_size / num_heads` (`olmoe.rs:761`), missing top-k renormalization (`olmoe.rs:1439`), and scalar CPU attention loops (`olmoe.rs:1371-1397`). |
| ⚠ `crates/sri-hal/src/phase0_bench.rs` | `Phase0Calibration`, `PayloadBenchmark::evaluate_multi_miss_layer_latency` | `sri phase0`. **0 tests** of its own. | It is a measurement tool, and its rescue decision formula is never consumed by the engine. |

---

## §1.3 Reality inventory: Tested-Isolated

Definition: implemented with unit or synthetic tests, but not on the primary inference or serving loop.

> **Removed on 2026-12-24, at the owner's request:** `model`, `bsm`, `sweep`, `sparse`, `cuda_sparse`, `import`, `prefix_kv`, `speculative`, `stability`, `edme/*`, `triage`, `ngram_memory` and `bench`; the unused parts of `kv_cache`, `guardrail`, `budget`, `quant`, `os_prefetch`, `convert`, `server` and `kernels.ptx`; the `research` feature and the `sri` commands that needed them. The decisions for them below, and in §1.5, are history; the code is in git up to `2d66221`. Kept: the Ollama router (`semantic`, `adaptive`, `lib.rs`, and `SymbolGuardrail`, which `hybrid-solve` uses).

| Module | Key symbols | Tests | Why isolated | Decision |
|---|---|---|---|---|
| `src/model.rs` | `CausalMoEModel`, `TransformerBlock::forward_with_loop`, `generate_looped`, `eval_perplexity` | 7 (HF parity on TinyMoE skips if fixtures are absent) | f32 safetensors, TinyMoE only. Used by `generate` (non-tefq), `chat`, `eval-ppl`, `sweep`, `bsm`. | Becomes the **test-only reference oracle** (Phase 1) |
| `src/bsm.rs` | `RunConfig` (9 axes), `BsmCacheManager` (W-TinyLFU, learned pinning), `BsmEngine` | 4 | Simulated tiers over the f32 model | Keep the `RunConfig` enums. Port W-TinyLFU into `tefq_store`. Delete `BsmEngine` (Phase 4). |
| `src/sweep.rs` | `run_sweep`, `compute_pareto_front` | 2 | Runs `CausalMoEModel` + BSM | Retarget to the real engine (Phase 4) |
| `src/sparse.rs` (`SparseModel` half) | `SparseModel::forward_efpe`, mapped Q4/Q8/IQ2 matrices | 17 | EFPE layer demo used only by the daemon | Split: quant references move to `src/quant.rs`; EFPE moves under the `research` feature |
| `src/cuda_sparse.rs` (`CudaSparseExecutor` half) | `forward_hybrid`, `forward_schur_hybrid`, `forward_ncm_level_hybrid` | 1 | Serves `SparseModel` only | Behind the `research` feature |
| `src/import.rs` | Schur/SVD/NCM decomposition, `compute_spectral_importance` | 14 | Research CLI demos | Behind the `research` feature. Schur compass gets **no live role until it beats router lookahead** (Phase 4 kill test). |
| `src/kv_cache.rs` | `MlaAttentionEngine`, `KiviBlock`, `SnapKvFilter`, sink buffer, Pythagorean pooling | 10 | No engine calls them | MLA in Phase 6. KIVI optional and quality-gated. |
| `src/prefix_kv.rs` | `PrefixKvStore` (HNSW), `PagedRadixAttentionTree` | 4 | Store used by the demo daemon. Radix tree is test-only. | Radix becomes the **exact** KV index. HNSW is used for retrieval hints only (Phase 6). |
| `src/speculative.rs` | `SubmodularRouter`, `TierSplitVerifier`, `SpeculativeBreakEvenGovernor`, `EagleMtpDrafter` | 8 | `spec-bench` synthetic. `EagleMtpDrafter` has **pseudo-random weights and no loader** (`speculative.rs:465+`). | Keep the governor and verifier logic. Delete the random drafter (Phase 5). |
| `src/stability.rs` | `KeyframeAnchorPolicy`, `PythagoreanActivationRestorer`, `FullStackAblationEngine` | 4 | Daemon demo plus a synthetic ablation | Keyframe and restorer wired into real decode (Phase 5). Delete the ablation engine. |
| `src/guardrail.rs` | `SymbolGuardrail`, `PdaGrammarMasker`, `EntropyKeyframePolicy` | 3 | Daemon demo and Ollama `hybrid_solve` | PDA masker for tool-call JSON. Guardrail becomes **report-only** (Phase 5). |
| `src/budget.rs` (controllers) | `LyapunovPrecisionController`, `PcieRooflineGovernor`, `ChunkedPrefillScheduler` | in the 7 | Lyapunov used only by the daemon demo | Lyapunov in Phase 5 (approximate modes only). Chunked prefill in Phase 4. |
| `src/edme/*` | `EdmeEngine`, `PrefetchController`, `ActivationTraceCollector`, `SpectralRouter`, `AdaptiveResidencyManager`, `ExecutionGuard`, `TimesFmForecaster` | 11 | `edme-simulate` with synthetic experts and router | Wire `PrefetchController` and `ActivationTraceCollector` in Phase 4. `TimesFmForecaster` is **not** Google's TimesFM; it is a small hand-written attention forecaster. Rename it `TrajectoryForecaster` in P1. It must beat a 1st-order Markov predictor on recorded traces, or it is deleted. Real TimesFM is used at session granularity instead (Appendix C.5). |
| `src/edme/cognitive.rs` + `src/triage.rs` | `ToolBypassRouter`, `CognitiveDirectionEngine`, `LayerSkipController`, `TriageClassifier` | 6+1 | Wired only to `chat` and `bench-triage` on TinyMoE. Appraisal is keyword markers with fixed thresholds (`triage.rs:62`). | Becomes Tier 0/1A, calibrated (Phase 5) |
| `src/ngram_memory.rs` | `NgramMemoryStore` | 3 | **Zero references outside its own file** | Repurpose as a zero-VRAM prompt-lookup drafter in Phase 5, or delete at the end of Phase 5 |
| `src/semantic.rs`, `src/adaptive.rs`, `src/lib.rs` (`cascade`, `hybrid_solve`, `solve`, `App`) | `MemoryIndex`, `KompactRouter`, Ollama HTTP | 2+2+1 | The original Ollama-routing product (`route`, `solve`, `cascade`) | Move to `legacy` behind a feature. Reuse its HTTP helper pattern for the Tier 3 gateway. Drop `kompact`. |
| `crates/sri-hal` `LockFreeTelemetryBus`, `SpinBarrier` | | `concurrency_stress` | Not used by the engine (SpinBarrier is used only by `phase0`) | SpinBarrier for the CPU rescue pool (Phase 4). Telemetry bus feeds SSE (Phase 3). |

---

## §1.4 Reality inventory: Trait/Stub Only (`crates/sri-hal/src/lib.rs`)

| Trait / type | Line | Concrete impls | Callers | Gap | Phase that implements it |
|---|---|---|---|---|---|
| `ModelOrchestrator` | 721 | **0** | Only as `&dyn` inside the `AgentRuntime` signature | Stringly-typed `role: &str` and no lease or RAII. Nothing enforces mutually exclusive slots. | P2: `SlotOrchestrator` with a typed `SlotRole` and `SlotLease` |
| `HardwareGovernor` | 333 | **0** | none | `GovernorState` and `MemoryBudgets` are plain data only | P2: `ThresholdGovernor` with hysteresis |
| `ModelAdapter` | 659 | **0** | none | `ModelSpec` lacks `head_dim` and `norm_topk_prob` | P1: `GgufMoeAdapter`. P6: MLA and DeltaNet adapters. |
| `MoEStreamer` | 671 | **0** | none | `forward_batch_union` has no backing engine | P5: implemented by `TefqMoeEngine` |
| `SpeculativeDrafter` | 682 | **0** | none | The only drafter has random weights | P5: `SmallModelDrafter` and `NgramDrafter` |
| `SensoryBridge` | 756 | **0** | none | No audio, UIA or screen capture | P7: `WinSensoryBridge` with a Whisper sidecar and UIA |
| `AgentRuntime` | 747 | **0** | none | No tool loop | P7 |
| `SkillSandbox` | 743 | **0** | none | No isolation primitive | P7: Job Object plus path jail |
| `ComputeBackend` | 622 | **0** | none | Duplicates the concrete `OlmoeGpuRuntime` | **Delete** in P1. One CUDA runtime does not need a trait. Re-add only when a second backend exists. |
| `PermissionGate` / `DeterministicPermissionGate` | 727/764 | 1 | **none** | **No tests.** Not consulted anywhere. | P7: wired into every tool call, plus a test matrix |

---

## §1.5 Reality inventory: Duplicate/Competing Paths, reconciled

| Path | What it really is | Real weights? | Streams from NVMe? | Generates text? | Verdict |
|---|---|---|---|---|---|
| `src/olmoe.rs` `TefqOlmoeEngine` | GGUF→TEFQ Q4_K/Q6_K engine with 4-tier store and IoRing cold path | ✅ OLMoE-1B-7B | ✅ (synchronous) | ✅ | **The SRI engine.** Rename to `TefqMoeEngine` in `src/tefq_engine.rs`. Store goes to `src/tefq_store.rs`. GPU runtime goes to `src/gpu_runtime.rs`. |
| `src/model.rs` `CausalMoEModel` | f32 safetensors decoder with HF parity on TinyMoE. Also hosts looped and recurrent code. | TinyMoE only | ❌ (in RAM) | ✅ (toy) | **Test oracle only.** Move `LayerKvCache` into `kv_cache.rs` to break the `model ↔ olmoe` cycle. Looping stays lab-only until Phase 6 L1. |
| `src/bsm.rs` `BsmEngine` | `CausalMoEModel` plus a byte-accounting cache simulator | TinyMoE | ❌ (simulated) | ✅ (toy) | **Delete** after porting W-TinyLFU and learned pinning into `tefq_store` (P4). Keep the `RunConfig` enums in `src/run_config.rs`. |
| `src/sparse.rs` `SparseModel` (+ `CudaSparseExecutor`) | Single-FFN-layer EFPE/Schur demo over synthetic manifests | ❌ (demo or imported single layer) | partial (mmap) | ❌ | **Research island.** Remove from the daemon in P3. Keep behind `--features research`. |

Import cycles to break in Phase 1 (from the graph report): `model.rs ↔ olmoe.rs`, and `convert.rs → model.rs → olmoe.rs → convert.rs`.

---

## Blueprint Phase 1 measurements (2026-12-24)

**Built in Phase 1 (Tasks 1–7):**
- `.graphifyignore` excludes third-party / build directories from `graphify` (`143` files indexed instead of `1,002`).
- Multi-step desktop parsing (`join_steps`, `app_then_task` in `src/maya/computer.rs`) handles `"open edge then youtube and find vyuk"` and `"open <app> then <task>"` while leaving `"open edge and search for if then else"` and normal chat untouched.
- Remembered open grants (`src/maya/grants.rs`, `/api/grants`, `/api/grants/forget`, Settings → "Opens without asking"): personal accounts ask on first open (`Allow` + `"Maya won't ask again for <name>"`) and remember folders/apps/sites on `done`; web searches, news, screen reads, computer control, and office accounts still ask every time with `Allow once`; flagged sessions are blocked.
- Audio in `/v1/chat/completions` (`src/server.rs`, `decode_audio` in `src/maya/app.rs`): forwards `input_audio` WAV clips to `app.look`, strips `AUDIO_NOTE` / `IMAGE_NOTE` for multimodal models, and returns HTTP 400 `"This model can't hear sound clips"` when the loaded model lacks ears.
- `LlamaServer::revive` (`src/local_model.rs`): restarts `llama-server.exe` once on the next `chat` if the child exited unexpectedly.
- F16 GPU KV cache (`kv_append_f16`, `attn_decode_gqa_f16` in `src/kernels.ptx` / `src/gpu_runtime.rs`, `GpuKvCache` in `src/tefq_engine.rs`, `MAX_CONTEXT = 32_768`): passed `test_attn_decode_gqa_f16_ptx_parity` (11/11) and `tefq_engine_parity` (OLMoE + Qwen3 token-exact).
- UI cleanup (`ui/index.html`, `ui/app.js`, `ui/app.css`, `src/maya/app.rs`): removed `view-learn` and personal `"learn"` feature (learning plans open in Goals; "How I learn" stays in Settings), set Ask Maya greeting to `"Ask me anything."`, and added `#mic-switch` (`maya_mic` in `localStorage`).

**Measured in Phase 1:**
- **`--ctx-checkpoints` on `ui-tars-1.5-7b-gguf` (`llama-server.exe` build 12806, 3-turn greedy chat, `-c 16384 -np 1 --cache-ram 0`):**
  - Default (`32`): `4,883.2 MiB` working set (`7,177.6 MiB` private), answers `391 | 782 | 772`.
  - `--ctx-checkpoints 0`: `4,977.8 MiB` working set (`7,178.4 MiB` private), answers `391 | 782 | 772`.
  - Decision: kept the default because `0` saved no RAM (`+94.6 MiB` working set, `+0.8 MiB` private) and produced identical answers.
- **`llama.cpp` auto-restart (`LlamaServer::revive`):** tested live with `ui-tars-1.5-7b-gguf` (`sri serve --ui`); killed `llama-server.exe` PID `25992`, and the next `/v1/chat/completions` reloaded `llama-server.exe` (PID `41592`) and answered `OK`.
- **F16 KV cache speeds (`docs/PARETO.md`):** OLMoE 1B-7B `311.6` tok/s read, `105.86 / 111.32` tok/s write (vs `305.3` read, `110.72 / 113.31` F32); Qwen3-30B-A3B `86.3` tok/s read, `17.22 / 22.42` tok/s write (vs `80.8` read, `13.08 / 19.11` F32).

**Not checked / awaiting owner:**
- Live `/v1/chat/completions` `input_audio` end-to-end on real Qwen3-Omni encoders (checked via unit/integration tests and UI-TARS `no-ears` 400 path).
- Task 8 Step 2 live walkthrough with the owner watching on the real Maya app.

---

## Blueprint Phase 2: one place for every model (2026-12-24)

**Built (Tasks 9–15):**
- **One address for every model** (`src/server.rs`): `/v1/models` lists the installed models, `/v1/chat/completions` answers with the model it names, and `maya` means whichever is in use. An unknown name gets 404, an office account that is not an administrator can't switch (403), and nobody can switch while a goal is working (409).
- **Free memory** (`src/maya/setup.rs`, `src/maya/models.rs`): by hand, or after some minutes without a question. The next question loads the model again.
- **Downloads** (`src/maya/download.rs`): repository, then variant with its size and where it would run. Room is checked first and each part after. A stopped download goes on where it was, and a dropped connection is tried again while data still arrives.
- **Models page** (`ui/index.html`, `ui/app.js`) with the speed of the last long enough answer (`speeds.json`: numbers only).
- **Leave a goal with a bigger model** (`src/maya/app/goals.rs`, `src/maya/later.rs`): now or at a time, at most 8 hours, on this computer only. The earlier model comes back afterwards; if none was in use, the memory is freed.
- **Command line** (`src/main.rs`): `sri list`, `sri pull <owner/name> [variant]`.

**Measured:** switching from OLMoE to Qwen3-30B 15 s; unloading Qwen3-30B took the card from 6,492 to 92 MiB, and loading it again took 9 s; DeepSeek V4.1 Flash loads in 25 to 44 s, and a goal of two steps took it 12 minutes. The settings tried for DeepSeek are in `docs/PARETO.md`.

**Not checked / awaiting owner:** a walk through the Models page with the owner watching (Task 15 Step 5), a download larger than 0.2 GB, and three of the five DeepSeek settings (C, D and E: the computer ran low on memory). The audit is in `docs/audits/AUDIT_2026-12-24_BLUEPRINT.md`.

---

## Agent space (2026-12-24)

**Built (phases 0-7 of `docs/superpowers/plans/2026-12-24-agent-space-plan.md`, by Claude Code):**
- **Run code** only on this computer or by an administrator, with at most 768 MB of memory.
- **Workers, permissions, file locks, action log** (`src/maya/tools.rs`, `supervise.rs`, `board/mod.rs`): every started step has a worker with a role, a place, an owner and an end time; every use of a tool is written into the goal's file.
- **Steering**: pause, resume, cancel or change one step; Stop all for one's own work; Ctrl+Alt+Esc for everything on this computer. A remote answer isn't waited for after a stop (it may still be billed, so it is charged at its maximum).
- **The page**: a live stream instead of polling, times and words per step, results to open and change, the action log. Its old name was Goals. The status pill shrinks to ∞.
- **Files** (`Recipe::Files`): code finds the files, the model only picks from that list, numbers that are in no file are refused by a rule. Posting or saving needs an OK for exactly that text. After a crash it asks again and never repeats by itself.
- **Plans by a model** (`src/maya/planner.rs`): optional, checked by code, one try, then the standard plan with the reason shown.
- **Kept plans** (`src/maya/skills.rs`): only by the user, only when the result passed its check the first time; later uses are counted.
- **Other apps** (`src/maya/app/connect.rs`): MCP 2026-07-28 and the two versions before it, off at first, read-only.

**Checked in the real app** (headless Edge, a throwaway data folder, a made-up model server): plan, live steps, pause, resume, change a result, Stop all, files, approve and post, and the connection for other apps. 390 pixels wide: no sideways scrolling.

**Measured, plans by real local models** (8 requests, one try each): OLMoE 1B 0 of 8, turned away by the exam in 0.6 s, so the standard plan ran. Qwen3-30B 5 of 8 accepted; it chose the reader with nothing attached, so the reader is now offered only with a text, and then 7 of 8, about 3 to 5 s each once loaded (one unusable reply took 36 s). The change was tried on the same 8 requests. Accepted means that the plan can run, not that the answer gets better: that was not measured.

**Not checked:** whether a suggested plan gives better answers than the standard one; a real online provider; a real MCP app; the ∞ pill on the screen (its click rules are tested, its drawing is not); the owner walking through it.

**Limits:** one goal at a time per person; PDF and Word files aren't read by the file agent; a stopped remote server may go on working on its answer; a small model that fails the exam (OLMoE does) never plans.

## Maya v2 (2026-12-25)

See `docs/MAYA_V2_REPORT.md`. Release FULL run: 459 lib tests passed, 0 failed, 4 ignored, every other suite green; both Clippy commands clean; 81 page checks. OLMoE speed 104.1 against 106.4 tokens/s (-2%). Not done: the faster-engine milestone, retiring the old job files, holding a goal step's secret for Send Redacted, a real-browser look at the layout.

### Overnight update (2026-12-26)

See `docs/MAYA_V2_REPORT.md`. Release FULL (GPU, models, python required): 530 passed, 0 failed, 6 ignored; both Clippy commands clean; 82 page checks; `node tests/ui_layout.js` (real browser) passes. Kept: AVX2 Q6_K kernel, `prompt_memory.bin` (first word -81%), looped-plan rule (`loops_by_design`), page scroll fix. Removed on the numbers: processor experts in the engine, drafting, early fetch (`docs/PARETO.md`). Serve speed is inside the 3% noise.

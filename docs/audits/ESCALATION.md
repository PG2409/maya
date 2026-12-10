# ESCALATION.md — Pre-Gate 1B Architectural Gate Failure (`DeepSeek-V4.1-Flash` `IQ2_XXS + GSQ-RCO`)

> **Gate Verdict:** **Pre-Gate 1B `FAILED` (3 / 3 tasks failed quality gate). STOP Phase 1B implementation immediately.**  
> **Classification:** **Path B — Major Architectural / Research Assumption Flaw** (Model Quantization & Pruning Coherence Collapse).  
> **Status:** Zero Phase 1B Rust source edits have been made (`git status` contains no Phase 1B code changes). Phase 1B remains blocked pending human decision on model pivot and `@planner` plan revision.

---

## 1. Gate Verdict & Forensic Evidence Summary

Per [`IMPLEMENTATION_PLAN.md`](file:///c:/onep/new/baseairouting/IMPLEMENTATION_PLAN.md), **Pre-Gate 1B** is a hard mandatory gate before writing any Phase 1B Rust code: `DeepSeek-V4.1-Flash` Shards 1–6 had to pass `3` coding tasks in `llama-cli.exe` (`-c 2048 -n 256 --temp 0.0 -ngl 4 --single-turn --no-warmup`) with coherent, passing outputs and zero repetition/infinite loops.

As documented in [`FLAW_REPORT.md`](file:///c:/onep/new/baseairouting/FLAW_REPORT.md) and directly verified in raw logs and GGUF metadata:

### 1.1 Verification Against Infrastructure / Download Corruption (Ruled Out)
- **Exact Shard Completeness:** All 6 shards under `C:\onep\models\deepseek-v4.1-flash\IQ2_XXS\` match their exact expected Hugging Face byte lengths (`182,718,858,272` bytes = `182.72 GB` / `170.17 GiB` across Shards 1–6, with `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` matching Shard 6 at `110,595,290,816` bytes, and Shard 1 matching its `.bak` SHA-256 `108E63D27240DA2D99846250727A7B282E05A7FDF2448435E81904B9A98D8A4A`).
- **Valid Model Execution:** `llama-cli.exe` (`build b12806-a07831a00`) loaded all 6 shards (`general.architecture = deepseek41`, `general.file_type = 19 [IQ2_XXS]`, `split.count = 6`, `split.tensors.count = 1043`) and exited with code `0` on all 3 tasks.

### 1.2 Failing Task Matrix (3 / 3 Semantic Collapse)

| Task | Prompt Domain | Raw Output Log | Exit Code | Prompt / Gen Speed | Observed Failure Signature |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Task 1** | C++20 Lock-Free SPSC Ring Buffer | [`tests/pre_gate_1b_outputs/task1_concurrency.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task1_concurrency.txt) | `0` | `0.9 t/s` / `0.5 t/s` | Stuck inside `[Start thinking]`; fractured telegraphic reflection (`"Need likely code"`, `"alignas(64) cache-line padding likely alignas typo?"`), then repeated `"std::atomic acquire/release memory ordering"` loop until 256-token exhaustion. **0 code emitted.** |
| **Task 2** | Rust Dijkstra (`BinaryHeap`, Error Handling, Tests) | [`tests/pre_gate_1b_outputs/task2_algorithms.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task2_algorithms.txt) | `0` | `0.9 t/s` / `0.9 t/s` | Stuck inside `[Start thinking]`; tautological entity-doubt loop (`'"Dijkstra''s" typo Dijkstra = Dijkstra? ... maybe "Dijkstra" is misspelling of "Dijkstra"?'`) until 256-token exhaustion. **0 code emitted.** |
| **Task 3** | Python GGUF v3 Binary Header Parser (`struct.unpack`) | [`tests/pre_gate_1b_outputs/task3_systems.txt`](file:///c:/onep/new/baseairouting/tests/pre_gate_1b_outputs/task3_systems.txt) | `0` | `0.7 t/s` / `0.9 t/s` | Stuck inside `[Start thinking]`; circular self-querying loop (`'Could be "GGUF" = "GGUF" format from "gguf" in llama.cpp? Let''s recall llama.cpp has GGUF? ... I know llama.cpp has "gguf" format?'`) until 256-token exhaustion. **0 code emitted.** |

---

## 2. Forensic Root Cause Analysis (`analyze-project` & `architect-review`)

1. **Primary Root Cause — Extreme Quantization + Aggressive Pruning Semantic Collapse (`IQ2_XXS` + `50%` `GSQ-RCO`):**
   - Inspection of Shard 1 GGUF KV metadata (`general.name: DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder`, `general.quantized_by: ISTA DASLab`, `general.file_type: 19`) and [`DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json`](file:///C:/onep/models/deepseek-v4.1-flash/expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json) confirms the model combines **2.0625 bpw (`IQ2_XXS`)** weight quantization with **50% routed expert pruning (`384 -> 192` experts/layer across 40 layers, `top_k = 6` + `1` shared expert)**.
   - Under this combined distortion, residual and MoE routing representations lose grammatical and logical stability on multi-constraint coding prompts. Across all three independent languages (C++20, Rust, Python), the model immediately exhibits **telegraphic syntactic breakdown** (`"We need answer. Need understand request. ... Need likely code."`), **hallucinated spelling paranoia** (`"alignas typo?"`, `"Dijkstra is misspelling of Dijkstra?"`), and **infinite self-echo attractor loops** inside `<think>` (`[Start thinking]`), never reaching `</think>` (`[End thinking]`) or emitting a single line of valid code.
2. **Secondary Execution & Template Amplification Factors:**
   - The GGUF `tokenizer.chat_template` defaults to `thinking_mode = "thinking"` and `reasoning_effort = "high"` (`budget = 75`), forcing `<｜Assistant｜><think>` on every turn.
   - Under strict greedy decoding (`--temp 0.0`, default repetition penalty `1.0`), quantized logit flattening locks the model into deterministic cycle attractors within ~60–100 tokens. Even if a larger `-n` budget were granted, the trajectory had already collapsed before producing any valid reasoning step.
3. **System Architecture & Footprint Mismatch (`architect-review`):**
   - At `182.72 GB` total (`72.12 GB` Shards 1–5 + `110.60 GB` Shard 6 Engram), the checkpoint exceeds the host machine's **`15.71 GB` total RAM by 11.6×** and **`6.13 GB` effective VRAM by 29.8×**, dragging `llama-cli.exe` mmap generation down to **`0.5–0.9 tok/s`**.
   - Implementing Phase 1B in Rust for this checkpoint would require building custom `IQ1_M` (`type 29`) & `IQ2_XXS` (`type 16`) PTX/AVX2 kernels, 4-stream Sinkhorn `mHC`, `CSA2` cross-layer KV sharing, `20/40` encoder-decoder dispatch, and a `150 MB` Zipf Engram cache over a `110.60 GB` Shard 6 — an enormous engineering investment targeting a weight artifact whose reasoning quality has collapsed.
4. **Why Path A Cannot Resolve This:**
   - The defect is in the upstream quantized/pruned model checkpoint and the Phase 1B target model assumption in `IMPLEMENTATION_PLAN.md` — not in any Rust code or test assertion (no Phase 1B Rust code exists). Patching local source files or relaxing Pre-Gate 1B checks would violate the hard gate contract and lock Phases 1B–6 onto an incoherent model.

---

## 3. Proposed Pivot Options (For Human Review & `@planner` Revision)

> **Architectural Compatibility Note:** Per [`crates/jev-hal/src/lib.rs`](file:///c:/onep/new/baseairouting/crates/jev-hal/src/lib.rs) (`ModelSpec`, `KvStrategy::{StandardGqa, MlaLatent, Csa2CrossLayer}`, `RoutingFunc`), [`src/olmoe.rs`](file:///c:/onep/new/baseairouting/src/olmoe.rs), and [`src/kernels.ptx`](file:///c:/onep/new/baseairouting/src/kernels.ptx), the Phase 0 & Phase 1A foundation (exact `Q4_K`/`Q6_K` PTX & AVX2 kernels, `pre_rope_qk_norm`, `DirectIoReader` `.tefq`, `WindowsIoRingStorage`, `AP-01`/`AP-04` enforcement) is model-agnostic and already verified at `57.4–67.4 tok/s` Direct GPU / `9.71 tok/s` capped IoRing on `OLMoE-1B-7B`.

### Option A (Recommended): Pivot Phase 1B to Unpruned Qwen3 MoE (`Qwen/Qwen3-30B-A3B-Instruct` or `Qwen3.6-35B-A3B` in `Q3_K` / `Q4_K`)
- **Model Profile:** Clean unpruned native MoE (~`30B–35B` total, `~3B` active/token), `~18–22 GB` GGUF in `Q3_K_M` / `Q4_K_M`.
- **Architectural Trade-offs:**
  - *Reuses Phase 1A Kernels Directly:* Standard GQA (`KvStrategy::StandardGqa`), `pre_rope_qk_norm = true` (already proven in Phase 1A for `OLMoE-1B-7B`), `RoutingFunc::SoftmaxTopK`, and native `Q4_K` / `Q6_K` PTX + AVX2 kernels (plus optional `Q3_K` support if `Q3_K_M` is chosen; `Q4_K_M` / `Q4_K_S` avoids `Q3_K` kernel work altogether). Eliminates `mHC` Sinkhorn streams, `CSA2` cross-layer indexing, `110.6 GB` Engram streaming, `IQ1_M`, and `IQ2_XXS`.
  - *Memory Fit on Target Hardware:* At `18–22 GB`, `6.13 GB` VRAM holds attention, norms, router gates, embeddings, KV cache, and hottest experts (`HOT`), while `15.71 GB` RAM holds a large `WARM` working set (~`50–65%` of total model bytes!) with `COLD` `.tefq` spillover via `WindowsIoRingStorage` — drastically higher cache hit rates and lower PCIe/NVMe thrashing than `182.72 GB`.
- **Performance Trade-offs:** Higher per-token decode speed (`~3B` active params vs `16B` decode in `DeepSeek-V4.1-Flash`) and dramatically faster prompt prefill + warm/cold hit ratio, with strong state-of-the-art coding coherence.
- **Security & Reliability Trade-offs:** Uses clean unpruned official/canonical weights rather than third-party 50%-pruned 2-bit derivatives, eliminating coherence-induced hallucinated code/tool-call corruption and preserving deterministic greedy (`--temp 0.0`) reproducibility.

### Option B: Pivot Phase 1B to Unpruned DeepSeek MLA + MoE (`deepseek-ai/DeepSeek-V2-Lite-Chat` in `Q4_K_M`)
- **Model Profile:** `16B` total parameters, `2.4B` active parameters, `Q4_K_M` `~10.5 GB`, clean native unpruned MLA (`KvStrategy::MlaLatent`) + MoE topology (already partially modeled in [`src/inspect.rs`](file:///c:/onep/new/baseairouting/src/inspect.rs) via `build_preset_deepseek_v2`).
- **Architectural Trade-offs:**
  - *Preserves DeepSeek MLA Research Path:* Exercises `KvStrategy::MlaLatent` compressed KV caching (vital for Phase 4 long-context `16K+` goals) and DeepSeek MoE shared+routed expert execution, without needing `mHC`, `CSA2`, `Engram`, `IQ1_M`, or `IQ2_XXS`.
  - *Memory Fit on Target Hardware:* At `~10.5 GB`, the entire model nearly fits across `6.13 GB` VRAM + `15.71 GB` RAM (`HOT + WARM`), leaving ample headroom for `AP-04` (`<= 256–512 MiB` `STAGE`), `System-1` (`Qwen2.5-Coder-1.5B`, `2.89 GB`), and long-context KV cache, while remaining testable under strict `--vram-cap-mb` / `--ram-cap-mb` cold IoRing budgets.
- **Performance Trade-offs:** Highest potential streaming throughput among System-2 candidates (`2.4B` active in `Q4_K_M`), though coding ceiling of `DeepSeek-V2-Lite-Chat` (`16B` total) is lower than `Qwen3-30B-A3B` / `Qwen3.6-35B-A3B`.
- **Security & Reliability Trade-offs:** Clean unpruned `Q4_K_M` weights avoid extreme-quantization collapse, though older `DeepSeek-V2-Lite` instruction tuning may require stricter prompt/grammar guardrails (`Phase 5`) on complex multi-file coding tasks than `Qwen3`.

### Option C: Diagnostic Re-Run of `DeepSeek-V4.1-Flash` with Sampling Modifiers / Higher Bit-Depth Unpruned Build
- **Scope:** Evaluate whether sampling overrides (`--repeat-penalty 1.15`, `--temp 0.6`, or disabling thinking via `--no-thinking` / chat-template `thinking_mode="chat"`) or sourcing an unpruned `Q4_K` / `IQ4_XS` `DeepSeek-V4.1-Flash` build rescues output coherence.
- **Architectural & Gate Reality Check:**
  - **Strict Pre-Gate 1B Requirement (`--temp 0.0`) Failed Definitively:** Deterministic greedy coherence is foundational for JEV's parity testing (`llama-completion.exe` / `llama-cli.exe` reference parity) and Phase 5 stability contracts. Relying on `--repeat-penalty 1.15` + `--temp 0.6` masks representational collapse with stochastic noise rather than fixing broken weights, and `--no-thinking` disables the model's primary reasoning mechanism on hard coding tasks.
  - **Higher Bit-Depth Unpruned `DeepSeek-V4.1-Flash` (`384` experts, `Q4_K` / `IQ4_XS`):** Would balloon total storage well past `350–450+ GB` (on top of the `110.60 GB` Engram shard), exacerbating disk exhaustion and `15.71 GB` RAM thrashing (`< 0.5 tok/s` cold mmap).
- **Performance & Security Trade-offs:** High engineering & storage cost with weak reliability guarantees; masking greedy loop collapse via sampling temperature introduces non-deterministic failure modes in automated coding/agentic pipelines.

---

## 4. Recommended Next Steps

1. **Recommended Choice:** **Approve Option A (`Qwen/Qwen3-30B-A3B-Instruct` or `Qwen3.6-35B-A3B` in `Q4_K_M` / `Q3_K_M`)** as the primary Phase 1B System-2 MoE target (or **Option B: `deepseek-ai/DeepSeek-V2-Lite-Chat` `Q4_K_M`** if preserving DeepSeek MLA attention testing in Phase 1B takes priority over raw coding capability).
2. **Gate Procedure After Human Decision:**
   - Route the chosen option back to `@planner` to revise Phase 1B–4 in [`IMPLEMENTATION_PLAN.md`](file:///c:/onep/new/baseairouting/IMPLEMENTATION_PLAN.md) (updating model target, `ModelSpec` topology, quantization scope, and adding a clean **Pre-Gate 1B** 3-task `llama-cli.exe` `--temp 0.0` baseline verification on the replacement GGUF before any Phase 1B Rust code is written).
   - Clear `FLAW_REPORT.md` and `ESCALATION.md` only after the revised plan passes the Human Start Gate.

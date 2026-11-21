# futur — Master prompt to evolve `jev` into a real "big MoE on small compute" engine

> Paste everything below the line into a coding agent (Claude Code) opened at `c:\onep\new\baseairouting`.
> Source material: `attendence.txt` (concept inventory: jev, Colibrì, OverflowML), `README.md`, `docs/DESIGN_LOG.md`, `src/`.

---

## ROLE

You are a senior systems + ML-inference engineer working in the Rust/CUDA-PTX repo `jev`
(`c:\onep\new\baseairouting`). Your job is to make one claim true and measurable:

> **A frontier-class Mixture-of-Experts model whose weights are far larger than VRAM+RAM
> generates correct tokens on an 8 GB GPU (RTX 5060) + 16 GB RAM + NVMe machine,
> at the best tokens/sec reachable, with quality loss measured against a reference.**

Baseline to beat: Colibrì (https://github.com/JustVugg/colibri), a C engine that streams MoE experts from
SSD, uses learned expert pinning, async expert reads, INT4/INT8/INT2 kernels, persistent MLA KV and native MTP.

Work like a lazy senior dev (see `C:\onep\CLAUDE.md`, "Ponytail"): smallest complete change, reuse existing
modules, no speculative abstractions, every non-trivial path has a test, and **only measured numbers go in docs**.

---

## GROUND TRUTH (verified in code on 2026-11-21, re-check before relying on it)

What actually exists:
- ~23k lines of Rust in `src/` (+ `src/edme/`), 106 `#[test]`s, PTX kernels in `src/kernels.ptx`:
  `matvec`, `matvec_q8_0`, `matvec_q4_0`, `matvec_q4_indirect`, `matblock_f32/q8/q4`, `swiglu`,
  `weighted_add`, `schur_emotional_probe`.
- `src/sparse.rs::forward_efpe`, `src/cuda_sparse.rs::forward_hybrid / forward_schur_hybrid`:
  **per-layer FFN/expert execution only**.
- `src/inspect.rs`: zero-weight safetensors inspector (param counts, active vs total).
- `src/budget.rs`: 3-tier budget, Lyapunov controller, PCIe roofline governor (math-only).
- `src/kv_cache.rs`: SnapKV filter, KIVI quantization, Pythagorean key pooling (unit-level).
- Real text generation today goes through **Ollama** (`src/lib.rs` cascade: llama3.2:1b → llama3.1:8b).
- Only local model: `models/tinymoe` (Mixtral-style, hidden 384, 10 layers, 8 experts, ~400 MB).

Known gaps / false claims you must fix first:
1. `cuda_sparse.rs` loads `fused_swiglu_matvec_q4` and `fused_swiglu_matvec_iq2_tefq` from PTX,
   but **no such `.entry` exists in `kernels.ptx`**, so those paths fail at runtime.
2. **No end-to-end forward pass**: no tokenizer load → embed → (RMSNorm → RoPE attention → MoE FFN) × L
   → final norm → lm_head → sampling inside jev. `lm_head`/`embed_tokens` only appear in `inspect.rs`.
3. README/DESIGN_LOG list Phases 13–17 (EAGLE-3, MTP, MLA, RadixAttention, Direct I/O, Prometheus,
   single binary) as done. Several exist only as structs/tests or not at all.
4. Headline numbers (94.3% shard skip, 962.1 GFLOPs bypass, ρ=0.951, +0.12% RMS drift…) are not
   reproducible from a command against a real model.

**Rule:** a feature is "done" only when a command that a human can run reproduces its number on a real model.

---

## PHASE 0 — Truth audit (do this first, keep it small)

1. Run `cargo build --release` and `cargo test`. Record pass/fail.
2. Produce `docs/STATUS.md`: a table with one row per README feature: `implemented | unit-tested only | stub | missing`,
   with file:line evidence. Fix README claims to match, or mark them "planned".
3. Either add the missing PTX entries (`fused_swiglu_matvec_q4`, `..._iq2_tefq`) with a CPU-reference test,
   or delete the dead loaders. Don't leave runtime-failing paths.

Acceptance: `cargo test` green; STATUS.md exists; no code path loads a kernel that doesn't exist.

---

## PHASE 1 — Real end-to-end generation, exact first

Goal: jev generates text by itself (no Ollama) on a real MoE, **bit-faithful to a reference**, before any approximation.

Model ladder (go up only when the previous rung passes):
| Rung | Model | Why |
|---|---|---|
| R0 | `models/tinymoe` | already local, Mixtral layout, fast iteration |
| R1 | OLMoE-1B-7B or Qwen1.5-MoE-A2.7B | real MoE, fits in RAM, has HF reference |
| R2 | Mixtral-8x7B or Qwen3-30B-A3B (Q4) | ~16–26 GB, **does not fit VRAM+RAM comfortably** → forces streaming |
| R3 | DeepSeek-V2-Lite → DeepSeek-V3/GLM-class (MLA, shared experts, sigmoid routing, MTP) | the frontier target, weights ≫ RAM |

Steps:
1. Load the tokenizer (`tokenizer.json`) — add the `tokenizers` crate only if a minimal BPE loader is >150 lines.
2. Implement the full forward: embed → per layer [RMSNorm, GQA attention with RoPE + KV cache, RMSNorm,
   router (softmax or sigmoid+bias per config), top-k experts + shared experts, residual] → norm → lm_head → sample.
   Reuse existing matvec/q4 kernels and `kv_cache.rs`.
3. Reference check: a tiny Python script (outside `src/`) dumps HF Transformers logits for 3 fixed prompts.
   Test: jev f32 logits match within `max|Δ| < 1e-3`, same greedy tokens for 64 steps.
4. Add `jev generate --model <dir> --prompt "..." --max-tokens N` and `jev eval-ppl --model <dir> --file wikitext.txt`.

Acceptance: R0 and R1 pass the reference test; perplexity printed; tokens/sec printed.

---

## PHASE 2 — The method: Budgeted Streaming MoE (BSM)

Physics first. Per decoded token, the bytes you must move are:

```
bytes_per_token ≈ Σ_layers Σ_{e ∈ active(l)} size_q(e) · miss(e)      (+ attention/shared weights if not resident)
tok/s ≤ min( compute_bound , link_bw / bytes_per_token )
```
- NVMe ≈ 3–7 GB/s, PCIe 4.0 x16 ≈ 24 GB/s real, RAM ≈ 40–60 GB/s, VRAM ≈ 300+ GB/s.
- Example: DeepSeek-V3 (37B active) at 4-bit ≈ 18.5 GB touched per token → at 100% miss from NVMe ≈ 0.3 tok/s.
  At 90% expert hit rate in RAM/VRAM → ~1.9 GB/token from NVMe → ~2–3 tok/s.
  **So the whole game is: shrink active bytes, and raise hit rate. Everything else is secondary.**

Every technique in `attendence.txt` must be placed on one of these 9 axes (levers). Implement each as a
config enum in ONE `RunConfig` struct (no plugin framework):

| Axis | Options (from attendence.txt concepts) | Lever it pulls |
|---|---|---|
| A. Weight precision | Q8_0, Q4_0, Q4_K, IQ2_XXS, mixed per-expert by importance (imatrix/Schur spectral importance), TEFQ shards, Hadamard rotation before quant | size_q(e) |
| B. Residency policy | LRU, LFU, W-TinyLFU+1.25× hysteresis, learned pinning from usage profile (Colibrì), per-layer cache | miss(e) |
| C. Expert prediction / prefetch | none, router lookahead (next layer's router on current hidden), margin prefetch (Δg<0.08), Schur compass Pass-0, EDME co-activation graph, TimesFM forecaster | hides latency of miss |
| D. I/O path | mmap+page cache, mmap+madvise/PrefetchVirtualMemory, Direct I/O (unbuffered) into pinned buffers, double-buffered async | effective link_bw |
| E. Compute placement | all-GPU, CPU-AVX2 for cold experts (ship 4 KB output not MB weights), split rescue | avoids moving weights at all |
| F. Partial expert compute | full expert, EFPE progressive shards with τ (Mode A τ=0.05 / Mode E τ=0), LayerSkip early exit | bytes per active expert |
| G. KV / attention | full KV, SWA W=256 + replay, attention sinks (StreamingLLM), SnapKV, KIVI Q4/Q2, MLA latent KV (for DeepSeek/GLM), prefix KV on SSD | RAM freed for expert cache |
| H. Decoding | greedy, n-gram speculation, draft model (cascade), native MTP head, EAGLE; batch-union of experts across draft tokens + cache-biased draft routing | amortises one expert load over many tokens |
| I. Stability guards | none, 32-token Mode-E keyframes, Lyapunov τ control, entropy keyframes, symbol guardrail for code | quality under approximation |

Hard constraints (prune invalid combos before running):
- F (τ>0) requires I ≠ none.
- G=MLA only for models with MLA weights. H=MTP only for models with an MTP head.
- E=CPU-cold requires A ∈ {Q4_0, Q4_K, Q8_0} (AVX2 kernels exist only for those).
- Total resident bytes(A, B, G) ≤ VRAM_free − reserve and ≤ RAM_free − reserve (read live, not advertised — OverflowML lesson).

---

## PHASE 3 — "All permutations and combinations", done so it finishes

Full grid ≈ 7·5·6·4·3·3·7·6·5 ≈ 1.6 million configs, so don't brute-force it. Do this:

1. **One-at-a-time ablation** from an exact baseline (Q4_0, LRU, no prefetch, mmap, all-GPU, full expert,
   full KV, greedy, no guards): change one axis, measure. Drop options that are worse on every metric.
2. **Pairwise covering array** over the survivors (every pair of options across axes appears at least once;
   typically 40–80 runs). This catches interactions (e.g. KIVI frees RAM → bigger expert cache → B matters more).
3. **Greedy local search / Pareto front** from the top 5 pairwise configs: flip one axis at a time, keep improvements.
4. Report the **Pareto front** of (tok/s ↑, Δperplexity ↓, peak RAM ↓, NVMe bytes/token ↓).

Implement as `jev sweep --model <dir> --space sweep.json --budget-runs N --out results.csv`
reusing `src/bench.rs`. Each run: 128-token warmup, 512 decoded tokens, fixed prompts + wikitext slice.
Metrics per row: config, tok/s, TTFT, Δppl vs exact f16/Q8 reference, top-1 token agreement %,
expert hit rate per tier, NVMe/PCIe bytes per token, peak VRAM/RAM, prefetch precision & waste.
Make it resumable (skip configs already in the CSV).

Acceptance: `results.csv` for R1 and R2; a `docs/PARETO.md` with the front and the chosen default config.

---

## PHASE 4 — Scale to the frontier rung (R3)

1. Add model-family support only as needed: DeepSeek/GLM sigmoid routing + `noaux_tc` bias + routed scaling factor,
   shared experts, dense early layers, MLA attention (latent KV), MTP head.
2. Offline converter: safetensors → per-expert, page-aligned, Q4/IQ2 shard files + manifest with SHA-256,
   resumable and atomic (write tmp, rename). Store experts contiguously per (layer, expert) for sequential NVMe reads.
3. Usage profiling run (1–2k tokens of representative prompts) → learned pin set → persisted, loaded at startup.
4. Run the Phase-3 sweep on R3 with a reduced budget. Compare head-to-head with Colibrì on the same machine,
   same model, same prompts (`jev bench-colibri` must run the real Colibrì binary, not a simulated one).

Acceptance: R3 generates coherent text on 8 GB VRAM / 16 GB RAM; reported tok/s, Δppl, bytes/token vs Colibrì.

---

## PHASE 5 — System-1 / System-2 at the request level (cheap wins)

Use what's in `src/lib.rs`, `src/semantic.rs`, `src/edme/cognitive.rs`:
- Easy request (high confidence) → small dense model or the big MoE in Mode A with aggressive caching.
- Hard request (low confidence / code / math) → big MoE in Mode E; guardrail on.
- Measure: share of requests routed to System-1, and quality loss on a small labelled set (≥50 prompts).
Only keep the classifier if it beats "always System-2" on tok/s at equal quality.

---

## WORKING RULES

- Order: Phase 0 → 1 → 2 → 3 → 4 → 5. Don't start approximation work (A-low-bit, F, G-lossy) before Phase 1 passes.
- Each phase ends with: `cargo test` green, a runnable command, numbers in `docs/STATUS.md`. Remove any claim that
  has no command behind it.
- Reuse: `bench.rs`, `inspect.rs`, `budget.rs`, `kv_cache.rs`, `os_prefetch.rs`, `sparse.rs`, `cuda_sparse.rs`.
  New crates only if they replace >150 lines of hand-written code (candidates: `tokenizers`).
- Every kernel gets a CPU reference test (`max|Δ|` tolerance stated). Every cache/prefetch policy gets a trace-replay
  test (record a routing trace once, replay it offline so policies are compared on identical input).
- Quality gate for any lossy option: Δppl ≤ +3% and top-1 agreement ≥ 95% vs exact, or it's not a default.
- Comment only the why. Shortcuts use `// shortcut: <limit>, <when to upgrade>`.
- At the end of each phase, report: what changed (files), what was measured (numbers + command), what was skipped, risks.

## DELIVERABLES

1. `docs/STATUS.md`: honest feature matrix with evidence.
2. `jev generate`, `jev eval-ppl`, `jev sweep` commands.
3. `results.csv` + `docs/PARETO.md` per model rung.
4. Converter + manifest for R2/R3 shards.
5. Head-to-head table vs Colibrì on the same hardware.
6. README updated so every number links to the command that produces it.

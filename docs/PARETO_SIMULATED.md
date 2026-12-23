# Pareto Optimal Frontier: Budgeted Streaming MoE (BSM)

> [!WARNING]
> **Status: `simulated (TinyMoE, byte-accounting)`** — All figures in this document (`tok/s`, `TTFT`, `VRAM Hit %`, `NVMe/tok (MB)`, `ΔPPL %`) were produced by `BsmCacheManager` byte bookkeeping over the in-RAM f32 `models/tinymoe` fixture (`src/bsm.rs`), and have **not** been reproduced on a real NVMe-streaming MoE model (`OLMoE-1B-7B` or `Qwen3-30B-A3B`) via `sri bench`.

> Generated automatically by `sri sweep` (`simulated (TinyMoE, byte-accounting)`). Evaluated 15 total configurations across the 9-axis optimization matrix on commodity laptop envelope (RTX 5060 8 GB VRAM + 16 GB RAM + NVMe SSD).

## 1. Optimal Pareto Frontier Summary

| Rank | Configuration Hash | tok/s (↑) | TTFT (ms) | VRAM Hit % | NVMe/tok (MB) | ΔPPL % (↓) | Top-1 Agree % | Classification |
|---|---|---|---|---|---|---|---|---|
| 1 | `Q4_0_Lru_None_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **35.9** | 129.0 | 83.1% | 1.60 | +0.15% | 100.0% | **Knee-Point Default** |
| 2 | `IQ2_XXS_Lru_None_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **33.5** | 144.7 | 83.1% | 0.73 | +0.15% | 100.0% | High Throughput |
| 3 | `Q4_0_Lru_RouterLookahead_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **32.3** | 154.5 | 85.9% | 1.87 | +0.15% | 100.0% | High Throughput |
| 4 | `Q4_0_Lru_MarginHesitation_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **32.1** | 143.5 | 83.4% | 1.63 | +0.15% | 100.0% | High Throughput |
| 5 | `Q4_0_LearnedPinning_None_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **30.7** | 137.1 | 86.2% | 1.31 | +0.15% | 100.0% | High Throughput |
| 6 | `FP32_Lru_None_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None` | **30.5** | 183.0 | 83.1% | 11.39 | +0.00% | 100.0% | Lossless Reference |

## 2. Production Recommendation (Knee Point)

- **Recommended Configuration:** `Q4_0_Lru_None_MmapStandard_AllGpu_FullExpert_FullKv_Greedy_None`
- **Speedup:** 35.9 tok/s with only +0.15% ΔPPL degradation vs uncompressed FP32 baseline.
- **Memory Efficiency:** 83.1% VRAM hit rate, streaming only 1.60 MB per token across NVMe.

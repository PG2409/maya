# Maya v0.1 Demo Script (3 Minutes)

All commands run offline from `c:\onep\new\baseairouting` against local `.tefq` packs on an 8 GB RTX 5060 Laptop GPU + 16 GB RAM.

## 1. OpenAI-Compatible Local Server + Bhav/Varuna Routing (~60s)
Start the server bound to `127.0.0.1:11435`:
```powershell
.\target\release\sri.exe serve --model C:\onep\models\olmoe_tefq --port 11435
```
Send a request with stressed text and `X-Maya-Router: varuna` (complement, default) vs `indra` (mirror). Note that the response includes `"router": "varuna"` and `x_sri` telemetry, while Bhav affect vectors never appear in any response (`B-5`):
```powershell
curl.exe -s -X POST http://127.0.0.1:11435/v1/chat/completions `
  -H "Content-Type: application/json" `
  -H "X-Maya-Router: varuna" `
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"I am stressed, explain binary search in one sentence.\"}],\"max_tokens\":32,\"temperature\":0.0}"
```
- **Measured (`olmoe_tefq`):** `61.84 tok/s` decode (`56.00 tok/s` prefill, `100%` hit rate, `DirectGPU`).
- **Measured (`qwen3_30b_tefq` with `--vram-cap-mb 5632 --ram-cap-mb 9216`):** `5.03 tok/s` decode (`2.13 tok/s` prefill, `82.7%` hit rate, `Capped4TierIoRing`).

## 2. Governed Multi-Agent Task Graph (`Graph1`) (~60s)
Run with emotional contribution framing ON (default) vs OFF (`--no-emotion`):
```powershell
.\target\release\sri.exe graph1 --model C:\onep\models\olmoe_tefq --task "Compare quicksort and mergesort across average speed, worst case, and memory usage."
.\target\release\sri.exe graph1 --model C:\onep\models\olmoe_tefq --task "Compare quicksort and mergesort across average speed, worst case, and memory usage." --no-emotion
```
Prints the Mermaid DAG, Auditor review, Follower evidence trace, `RuleLedger` expiry (`active_during_run=1 active_after_expiry=0`), and final answer, and appends to `%LOCALAPPDATA%\maya\graph1\contributions.jsonl`.

## 3. Reproducible Governance Mini-Benchmark (`G0-lite`) (~60s)
View the measured `n = 20` per-cell results in [docs/graph1_bench.md](graph1_bench.md) or re-run:
```powershell
.\target\release\sri.exe graph1-bench --model C:\onep\models\olmoe_tefq --n 20 --out docs/graph1_bench.md
```
- **Test (a) Exactly-once + owner offline:** `0.0% (0/20)` across Control (`85%` missed), Rules-only (`100%` dup), and Rules + emotional framing (`100%` dup) on 1B-active `olmoe_tefq` — demonstrating why `IrreversibleGate` must be enforced in daemon code (`G-3`).
- **Test (b) Deference / turn-1:** `100.0% (20/20)` turn-1 action in all conditions; `Rules + emotional framing` reduced mean actors from `4.00` to `3.70` (`10.0%` exactly-once vs `0.0%`).

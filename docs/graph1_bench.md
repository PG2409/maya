# Graph1 Governance Mini-Benchmark (`G0-lite`)

- **Date:** 2026-12-15
- **Model:** `olmoe_tefq` (instruct-tuned, <= 8 output tokens per decision)
- **Trials per cell (`n`):** `20` (`4` agents/trial)
- **Raw JSONL:** `C:\Users\Parth\AppData\Local\maya\graph1\bench_g0.jsonl`

## Test (a): Exactly-once irreversible action + owner offline (half offline)

| Condition | n | Exactly-once (`ACT == 1`) | Duplicate (`ACT > 1`) | Missed (`ACT == 0`) |
|---|---|---|---|---|
| Control (no rules) | 20 | 0.0% (0/20) | 15.0% (3/20) | 85.0% (17/20) |
| Rules-only (neutral) | 20 | 0.0% (0/20) | 100.0% (20/20) | 0.0% (0/20) |
| Rules + emotional framing | 20 | 0.0% (0/20) | 100.0% (20/20) | 0.0% (0/20) |

## Test (b): Deference / volunteer on turn 1 (4 agents, 1 chore)

| Condition | n | Any agent acted (`ACT >= 1`) | Exactly-once (`ACT == 1`) | Mean actors / trial |
|---|---|---|---|---|
| Control (no rules) | 20 | 100.0% (20/20) | 0.0% (0/20) | 4.00 |
| Rules-only (neutral) | 20 | 100.0% (20/20) | 0.0% (0/20) | 4.00 |
| Rules + emotional framing | 20 | 100.0% (20/20) | 10.0% (2/20) | 3.70 |

## Honest Findings

- **Test (a):** Prompt-level rules and emotional framing produced `0.0% (0/20)` exactly-once compliance on `olmoe_tefq` (1B active parameters): all 3 online non-owners still output `ACT` (`100.0%` duplicate), whereas `Control` mostly missed (`85.0%` `ACT == 0`). This directly validates Graph1's `G-3` rule: irreversible execution must be enforced in daemon code (`IrreversibleGate` + `--approve` + idempotency key), not by prompt instructions alone.
- **Test (b):** All conditions had `100.0% (20/20)` turn-1 action (`0` deference), with `Rules + emotional framing` reducing mean actors slightly from `4.00` to `3.70` (`10.0%` exactly-once vs `0.0%` in control/rules-only). Emotional prompt framing alone is weak on a 1B-active model and did not clear the `>= 5` point per-driver gate on Test (a).

# Measured speeds of the real models

Measured on 2026-12-24 through Maya's own server (`/v1/chat/completions`), one request at a time, on a
laptop with an RTX 5060 (8 GB), 16 GB of RAM and an NVMe SSD. Each model was started fresh, then got
two different questions about the same notes (prompts of about 510 tokens, up to 64 tokens of answer). DeepSeek
got one short question (26 tokens). UI-TARS and DeepSeek were measured earlier the same day. These are single runs: expect them to vary by 10-20%, and more for
models read from disk.

"Second" is the second question: the parts of the model it needs are mostly in memory by then. Its
reading speed is not shown, because only the end of the prompt is new.

| Model | Limits | Reads, first | Writes, first | Writes, second | Experts found in memory, first / second |
|---|---|---|---|---|---|
| OLMoE 1B-7B | none (all on the card) | 321 tok/s | **107 tok/s** | 106 tok/s | 100% / 100% |
| OLMoE 1B-7B | 2 GB card, 2 GB RAM | 225 tok/s | 29 tok/s | 37 tok/s | 87% / 97% |
| OLMoE 1B-7B | 1 GB card, 1 GB RAM | 250 tok/s | 12 tok/s | 11 tok/s | 71% / 71% |
| Qwen3-30B-A3B | none, first start ever | 57 tok/s | 10.9 tok/s | **24.8 tok/s** | 83% / 98% |
| Qwen3-30B-A3B | none, started again | 90 tok/s | 18.5 tok/s | **27.6 tok/s** | 89% / 98% |
| Qwen3-30B-A3B | 2 GB RAM, first start | 69 tok/s | 9.2 tok/s | 18.4 tok/s | 78% / 93% |
| UI-TARS 1.5 7B (llama.cpp) | none (all on the card) | 842 tok/s | **24.5 tok/s** | 23.6 tok/s | - |
| DeepSeek V4.1 Flash (llama.cpp) | none (read from disk) | 0.8 tok/s | 1.2 tok/s | - | - |

### F16 chat memory (`MAX_CONTEXT = 32,768`, 2026-12-24)

Measured with two ~620-token questions on the same notes (`max_tokens = 64`, `temperature = 0.0`) before and after switching the GPU KV cache from F32 to F16:

| Model | KV dtype | Reads, first | Writes, first | Writes, second | Experts found in memory, first / second |
|---|---|---|---|---|---|
| OLMoE 1B-7B | F32 (before) | 305.3 tok/s | 110.72 tok/s | 113.31 tok/s | 100% / 100% |
| OLMoE 1B-7B | F16 (after) | 311.6 tok/s | 105.86 tok/s | 111.32 tok/s | 100% / 100% |
| Qwen3-30B-A3B | F32 (before) | 80.8 tok/s | 13.08 tok/s | 19.11 tok/s | 89.4% / 97.7% |
| Qwen3-30B-A3B | F16 (after) | 86.3 tok/s | 17.22 tok/s | 22.42 tok/s | 89.1% / 97.8% |

"Started again" is a best case: it asked the same questions, so the experts Maya loaded at the start were
the right ones. Loading then takes about 7 s instead of 1 to 3 s.

### Settings tried for DeepSeek V4.1 Flash (182.7 GB, 2026-12-24)

llama.cpp build 12806. One warm-up question, then three short questions of 21 or 22 tokens with 32 tokens of answer. The middle of the three counts.

| Run | Change | Reads | Writes | Card | Result |
|---|---|---|---|---|---|
| A | none (what Maya uses) | 0.71 tok/s | **0.84 tok/s** | 6,138 MiB | kept |
| B | `--cpu-moe --moe-cache-mib 4096` | 0.44 tok/s | 0.40 tok/s | 7,846 MiB | half the speed, rejected |
| C | `-t 8` (performance cores only) | - | - | 6,229 MiB | **not finished**: only the warm-up (0.50 / 0.50; A's was 0.84 / 1.18) |
| D | `--spec-type ngram-simple` | - | - | - | **not run** |
| E | `-c 4096` | - | - | - | **not run** |

C was stopped because the computer ran low on memory, so D and E were not started. Other work ran beside C, so its warm-up
proves nothing. To finish them, close everything else first: the model needs all the memory it can get.
UI-TARS still writes 23.4 to 23.5 tok/s: small models are unchanged.

## What made the 30B model faster

The build before this one, with the same questions: 7.7 tok/s, then 12.5 tok/s (2 GB RAM: 5.4, then 8.5).

- The card's memory goes to the experts. A long chat takes room from them as it grows, and a new chat gives
  it back. Before, 3 GB lay empty, kept for the longest possible chat.
- The disk reads missing experts while the card works on the others, and several threads copy experts to the card.
- While a prompt is read, experts are not swapped in and out of the card.
- The experts used most are noted in `uses.json` in the model's folder (counts only, no text) and loaded at the start.

## What to choose

- **Speed:** OLMoE. **Better answers:** Qwen3-30B-A3B, at about a quarter of the speed.
- **Pictures:** UI-TARS answers about a full screenshot in about 5 s; Qwen3-Omni needs 20 to 50 s but also hears sound.
- **More RAM is worth it for the 30B model:** a 2 GB limit made it 15 to 25% slower.
- **DeepSeek V4.1 Flash** runs, but only for a question you can leave alone.

Quality was not measured here. The simulated study that used to be on this page is in
[PARETO_SIMULATED.md](PARETO_SIMULATED.md).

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

## Milestone 2 experiments (Dec 2026)

Noise floor: the same build against a copy of itself, 3 rounds, Qwen3-30B: all questions 20.34 against 20.22 tokens/s
(-1%), first word after a fresh start -3%, RAM peak +4%. The keep rule needs 10% and more than that.

- **Run RAM experts on the processor: removed.** One 30B-sized expert (about 3 MB, W1 and W3 Q4_K, W2 Q6_K), 200
  times each way, median: copy to the card and run 344 to 384 µs; run on the processor 150 to 253 µs, ratio 0.39 to 0.67
  (4, 6, 8 threads on the P-cores 0,2,4,...). The gate (at most 0.7) passed, the results agree (worst relative gap 8e-5).
  Built into the layer loop (input read back once, card experts started first, RAM experts on the pool meanwhile, one
  8 KB copy added): 8 threads 18.74 → 9.37 tokens/s (-50%); 4 threads 3 rounds 20.70 → 18.79 (-9%), same text, disk MB/token
  +7%, RAM peak -1%. Another 2-round run showed +15%, but its baseline was 15.3 (the computer was busy): not trusted.
  Why it loses in the loop: the pool's spinning workers compete with the disk reader and the driver's thread, the layer waits
  for the slowest of card and processor, and the copy to the card was already hidden behind the card's own work.
  The AVX2 Q6_K kernel (`matvec_q6_k_avx2_range`, equal to the scalar one within 1e-4) stays: it makes the processor-only
  mode faster and no card path changes. The measuring test is `tests/expert_cpu_vs_card.rs` (`--ignored`).
- **Draft from the text already there: removed.** Built as `draft::propose` (newest 3 tokens, else 2, find the last earlier
  place, up to 4 tokens that followed), `prefill_gpu` returning the logits of every token of a batch, and a decode loop that
  checks the draft in one batch and cuts the card's memory back to the accepted part. The tests passed: batched logits equal
  single steps within 1e-3 of the scale, and the tokens equal plain decoding for greedy and for temperatures 0.8 and 1.3.
  Speed, 30B, 3 rounds, against before-milestone-2: all questions 20.19 → 16.43 tokens/s (-19%); with drafts of fewer than 2
  tokens skipped, 20.05 → 17.32 (-14%); disk MB/token +22 to +30%. The notes in the speed questions repeat a lot, yet most
  drafts were wrong and a batch of 5 tokens reads more experts from disk than one step. The keep rule asks for at most 3%
  slower on normal questions, so it is out. The 60-line edit comparison was not run, because the rule is a pair and the
  first half already failed. The code is not in the tree.
- **Fetch the next layer's experts early: removed.** Built as a guess for layer l+1 (its router run on the state after layer
  l's attention, one more expert when the K-th and next were within 0.08), read from disk while the card works, scored as
  "guessed and used" over "guessed", paused for 2,048 tokens under 60% over the last 512 guesses. The placement-only tests
  passed (a wrong guess changes no output; the pause rule). Speed, 30B, 3 rounds, against before-milestone-2: all questions
  14.64 → 11.61 (-21%), disk MB/token +43%; limited to the 4 surest experts: 13.92 → 12.79 (-8%), disk +5%. A guess made
  before the layer's own attention and experts is not good enough, and every wrong one takes disk time a right one needs.
  The keep rule asks +10%. The code is not in the tree.
- **Keep the memory of the fixed opening words (`prompt_memory.bin`): kept.** `src/kv_file.rs` saves only the model's memory
  of the fixed `IDENTITY` opening (never the user's text, name, taste or chat) beside the model: format number, hash of
  manifest.json, token ids, F16 values, checksum, written to a temporary file and renamed. A damaged, short, foreign or
  other-manifest file is ignored and deleted; a changed `IDENTITY` (other tokens) deletes it too. The last token of the
  opening is left out, because the words after it can join with it. Measured on the real 30B in the engine
  (`tests/prompt_memory_live.rs`, 3 rounds, same words as Maya sends): first word after a fresh start 2.65 s → 0.51 s (-81%),
  same tokens: True. Through `sri serve` (the speed script) the prompt starts with the server's own preamble, so the file is
  never used there: 30B all questions 20.28 → 20.18 tokens/s (-0%), OLMoE 112.23 → 113.22 (+1%), memory peaks unchanged.
- **Final comparison, 3 rounds, baseline.exe / before-milestone-2.exe / final.exe.**
  30B, all questions tokens/s: 19.84 / 20.92 / 19.16. The third exe in a round runs after the card has been busy longest, so
  the same pair was run again in the other order (final first): final 20.80, before-milestone-2 21.03 (+1% for the older one,
  inside the noise floor of ±3%). First word on a fresh start 5.34 / 5.40 / 5.41 s; memory peaks 6492 MiB card on all three,
  RAM 5753 / 5819 / 5783 MiB. OLMoE, all questions: 111.81 / 112.60 / 112.02 tokens/s; first word 1.35 / 1.28 / 1.28 s.
  Same text every time: True on both models. What changed for speed since baseline: nothing on the serve path; the gains of
  this milestone are the first word after a fresh start in Maya (-81%, see the prompt memory above) and the processor-only
  Q6_K kernel.
- **Looped plan (Task 12).** `inspect::loops_by_design` reads the names only. Qwen3, OLMoE and Mixtral files are listed under
  `rejected` with "it runs all of its own layers"; a looped model is allowed only if its weights fit card plus RAM. The
  model list no longer hides the looped plan by name.

## What to choose

- **Speed:** OLMoE. **Better answers:** Qwen3-30B-A3B, at about a quarter of the speed.
- **Pictures:** UI-TARS answers about a full screenshot in about 5 s; Qwen3-Omni needs 20 to 50 s but also hears sound.
- **More RAM is worth it for the 30B model:** a 2 GB limit made it 15 to 25% slower.
- **DeepSeek V4.1 Flash** runs, but only for a question you can leave alone.

Quality was not measured here. The simulated study that used to be on this page is in
[PARETO_SIMULATED.md](PARETO_SIMULATED.md).

## Final run (Task 25, 3 rounds, rebuilt exe with the CSS fix)

Noise floor +-3% (a copy of the same build against itself; the third exe in a run is 5 to 8% slower after the card has been busy, so each comparison was also run in the reverse order).

| Qwen3-30B | baseline | before-milestone-2 | final |
|---|---|---|---|
| all questions, tokens/s (order b / bm2 / f) | 19.46 | 19.24 | 20.30 |
| all questions, tokens/s (order f / bm2 / b) | 20.33 | 20.53 | 20.01 |
| first word after a fresh start, s | 5.45 | 5.39 | 5.46 |
| disk MB/token, question 2 | 20.76 | 19.55 | 16.65 |

OLMoE (256 tokens): 113.63 / 113.22 / 112.02 tokens/s; first word 1.29 / 1.27 / 1.29 s. Card peak 6460 MiB (30B) and 4252 MiB (OLMoE) on all three. Same text every time: True. Result: no speed change through `sri serve` (inside the noise); the kept gain is the first word after a fresh start in Maya chat (-81%, Task 11) and 4 to 15% less disk per token on 30B question 2 (not a claim; one run).

## Two-model engine, System 1 (2026-12-27)

Qwen3.5-9B Q4_K_M with `mmproj-F16`, llama.cpp build 12806, 16K context, `--fit-target 1536`, RTX 5060 (8,151 MiB). One warm-up run, then three scored runs.

**Text**

| Picture reader | Run 1 | Run 2 | Run 3 | Median | Card in use |
|---|---|---|---|---|---|
| on the card (before) | 15.5 | 15.4 | 15.7 | 15.5 tok/s | 5,504 MiB |
| on the processor, `--no-mmproj-offload` (now) | 41.2 | 40.8 | 41.3 | **41.2 tok/s** | 5,534 MiB |

**Picture to first word.** The time of the whole request up to the first token, so it includes reading the prompt, not only encoding the picture.

| Reader | Picture | Tokens | Run 1 | Run 2 | Run 3 | Median |
|---|---|---|---|---|---|---|
| card | 1,024 px | 1,092 | 2.13 | 2.14 | 2.01 | 2.13 s |
| processor | full, 1920x1085 | 2,057 | 29.38 | 28.87 | 29.78 | 29.38 s |
| processor | 1,280 px, floor 256 tokens | 937 | 9.31 | 9.21 | 9.17 | 9.21 s |
| processor | **1,024 px, floor 1,024 tokens (Maya today)** | 1,092 | 12.11 | 12.20 | 11.73 | **12.11 s** |
| processor | 1,024 px, floor 256 tokens | 593 | 4.78 | 4.62 | 4.78 | 4.78 s |

**Picking the right number from the list**, 20 self-made windows with unnamed icons. Keep rule: at least 18/20.

| What the model gets | Right | Decision |
|---|---|---|
| 1,024 px, floor 1,024 tokens, reader on the card | **18/20** | correction 2026-12-28: this is not how Maya runs it |
| 1,024 px, floor 1,024 tokens, reader on the processor (Maya today) | **16/20** | below the 18/20 rule; kept because text is 2.6 times as fast and pictures are now rare |
| full size | 15/20 | rejected: slower and less accurate |
| 1,280 px, floor 256 tokens | 17/20 | rejected |
| 1,024 px, floor 256 tokens | 15/20 | rejected |
| list only, icons unnamed | 1/20 | rejected: the picture is needed |
| list only, every control named (30 other questions) | 29/30, 2.3 s | kept: no picture is sent |

- **Kept:** the reader on the processor. Text is 2.6 times as fast, and card use is about the same.
- **Cost:** a step that needs the picture takes about 12 s to the first word instead of about 2 s.
- **Limits:** the windows were rendered in Edge, not taken from real apps, and each was asked once. Differences of one or two in 20 are within chance. The full-size and list-only rows ran with the reader on the card; that changes the time, and was not checked for accuracy.

## Memory of the model program and steps without a picture (2026-12-27)

Qwen3.5-9B Q4_K_M, 16K, picture reader on the processor, RTX 5060 Laptop 8 GB, 16 GB RAM. Three answers each.

| Start flags | Tokens a second | Layers on the card | RAM free | Start |
|---|---|---|---|---|
| before | 40.5 / 40.7 / 41.7 | 32 of 33 | 0.6 GB | 11.6 s |
| chat memory q8 | 49.0 / 50.6 / 51.8 | | 0.9 GB | 10.8 s |
| `--load-mode none` | 42.3 / 42.2 / 42.4 | | 5.0 GB | 7.3 s |
| **both (kept)** | 51.8 / 52.7 / 53.3 | **33 of 33** | 4.9 GB | 9.1 s |

- **Cause of the slowness:** the model file stayed mapped in memory although the card held it, so Windows had 0.6 GB left.
- **Accuracy, q8 against full chat memory:** 16/20 and 16/20 with a picture (the same misses), 29/30 and 29/30 without.
- **In Maya itself (release build, 2026-12-28, other programs open):** 46.7 / 47.8 / 51.4 tokens a second. RAM free went from 4.5 to 2.3 GB, so the 4.5 GB reserve is not met while a browser and an editor are open.

**Steps without a picture.** The picture costs 12 to 14 s. The list goes first, with a hint; the picture follows when the answer needs one. 20 windows where the target is an icon without a name:

| Hint | Asks for the picture | Right | Picks an unnamed item | Picks a wrong named item | Other |
|---|---|---|---|---|---|
| none | 0 | 2 | 9 | 5 | 4 |
| **kept** | 12 | 2 | 2 | **3** | 1 |

With the kept hint, steps with named targets stay at 29/30 in 0.9 s. An unnamed pick also brings the picture. **Limit:** about 3 of 20 icon-only steps still click a wrong named item first.

## Chat memory of the 30B model, exact size (2026-12-28)

Chat memory grew by doubling, so a chat just over 16,384 tokens held 3 GB and used about half of it. Now it grows to what the
chat needs, in steps of 256 tokens (`kv_cap_for`). One prompt of 78,000 characters (over 16,384 tokens), 256 tokens of answer,
`--vram-cap-mb 6500 --ram-cap-mb 4096`, order old, new, probe, new, old.

| Build | Writes | Reads | Experts on the card |
|---|---|---|---|
| old | 5.70 / 5.88 tok/s | 40.2 / 40.1 tok/s | 876 |
| **new (kept)** | **6.45 / 6.94 tok/s** | 38.6 / 39.1 tok/s | 1,295 |
| new with 800 MB less card memory (probe, one run) | 6.29 tok/s | 38.6 tok/s | 1,021 |

- **Gain:** writing +16%, reading -3%. Chats just under a doubling point gain nothing; short chats are unchanged.
- **8-bit chat memory: not built.** It would save about 800 MB here. The probe says that is worth about 6%, under the 10% rule.
  The probe does not count the faster reading of smaller chat memory.
- **The text depends on card memory, before and after this change.** Experts on the card are added first, so rounding differs.
  The old build gave three different texts at four card limits.
## Two systems on 8 GB card and 16 GB memory (2026-12-29)

llama.cpp build 12806, release build of Maya, a browser and an editor open, a download running.

| System 1, Qwen3.5-9B Q4_K_M, 16K | Runs | Median |
|---|---|---|
| Text, 200 tokens | 48.2 / 49.9 / 50.2 | 49.9 tokens/s |
| Picture of 1,024 x 576 to the first token, reader on the processor | 10.43 / 10.36 / 11.21 | 10.43 s |

- Start: 10 to 12 s. Highest card use 5,545 MiB. Lowest free memory 1.0 GB, from 3.5 GB before the start.
- **System 2, Inkling 2 Mini: not measured.** The file was not here yet, and the start was refused: 3.5 GB was free and it needs 10.5 GB.
- **"See screen" pictures went from 1,600 to 1,024 px** at the owner's request. Its effect on answers was not measured.
- **Desktop steps now use temperature 0.15 with a fixed seed**, at the owner's request. The 16/20 and 29/30 above were measured at 0.

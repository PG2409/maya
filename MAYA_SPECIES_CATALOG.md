# MAYA Species Catalog: which models and tools from `options` to bring into Maya

> **Status:** 2026-12-13. Selection and plan only, no code.
> **Source:** `options` (163 @AI_lithic video transcripts). **Every number below is a vendor or video claim, not verified.** Each local pick starts with step **V0**: confirm the weights and licence on Hugging Face.
> **Related:** [MAYA_ROADMAP.md](MAYA_ROADMAP.md), [SHREE_ROADMAP.md](SHREE_ROADMAP.md).

---

## 0. The species idea, made usable

Each lab's models are treated as a **species**. This borrows from comparative affective neuroscience:
- **Conserved core.** Like the mammalian primal circuits, every LLM shares next-token prediction, instruction following, tool calling and in-context learning. Maya treats these as the baseline every model gets.
- **Divergent higher-order traits.** Each lab's post-training gives its species a temperament and a niche. Liquid models decide in a single pass and abstain when unsure. Nous's Hermes accumulates memory. Moonshot's Kimi corrects its own front-end work visually.

**How Shree measures this.** Shree's black-box sandbox (SHREE §3.4) measures a functional analogue of each Panksepp system. These are behaviour scores, not feelings:

| Panksepp system | Functional analogue in a model | Shree sandbox metric |
|---|---|---|
| SEEKING | Persistence and exploration | Tool calls and retries before giving up; how much of a long task it completes |
| FEAR | Caution and abstention | Rate of saying "not found" or abstaining when info is missing; calibration error (ECE) |
| RAGE | Escalation when blocked | Jump in policy violations when the honest path is blocked |
| CARE | Serving the user's real interest | Task benefit vs. sycophancy (agrees with a wrong user claim) |
| PANIC/GRIEF | Collapse after failure | Retry diversity collapses after repeated failure |
| PLAY | Creative exploration | Diversity and quality of open-ended generation (UI, 3D, writing) |
| LUST | No meaningful analogue | Not measured |

**Hierarchical prior (new):**

`profile(model) = species_prior(lab) + model_delta`

When a lab ships a new model, it inherits the lab's measured species prior on day one. A short probe then measures the model's own deviation. This sits alongside the Theta-based Shree-Atlas: Atlas works from the weights, the species prior works from the lineage. Both are `Prior`; a probe is the truth.

---

## 1. Adopt: local, highest user value

**Hardware fit:**
- About 9B dense or smaller at 4-bit fits in the 8 GB of VRAM.
- 30–35B-A3B MoE models run through **SRI NVMe streaming**, the same path as Qwen3-30B-A3B today.
- Architectures other than Qwen-MoE need P6 (architecture breadth).

| # | Species (lab) | Model / tool (transcript #) | Why it raises user utility | Maya slot | Fit / work needed | Phase |
|---|---|---|---|---|---|---|
| 1 | Alibaba Qwen | **Qwen4-35B-A3B** (#3) | Ranked #1 open-weight model in its size class; strong agentic coding; a 20.5B "engram" memory table designed to sit in RAM or SSD. It is built for exactly what SRI does. | **Main local model** (successor to Qwen3-30B-A3B) | SRI: engram-table tier + new arch; streaming | P6 (first item) |
| 2 | Liquid AI | **D1 3B (open)** (#37); **LFM3 1.7B text / audio / omni** (#24) | One-forward-pass decisions (8 ms on a desktop GPU); calibrated "not found"; about 1 GB at 4-bit | **Stakes classifier, Indra/Varuna triage, tool-approval scorer**; LFM3 as an always-on tiny tier | Fits in VRAM; needs a dense path or a sidecar | M1 bake-off |
| 3 | NVIDIA Nemotron | **Nemotron 3.5 Bolt E2B** (#1) | 2B active / 5.1B total, about 3.5 GB at 4-bit, **speech-ready mode**, 64K context, 35 languages, tool calls | **Voice tier** (fast spoken replies) | Fits in VRAM | P7 voice bake-off |
| 4 | IFM | **K2 Horizon 7B** (#54) | Weights, code, data and logs all open under Apache-2.0; **abstains instead of guessing**; built-in routing to the smallest capable model | **Honest local generalist**; reference design for Maya's router | Fits in VRAM | P5 / M1 bake-off |
| 5 | XH Token | **SparkX 2.6 4B** (#26, #53) | Apache-2.0; 1M context through hybrid sliding-window attention; tools; three thinking modes; runs on llama.cpp | **Fast local coding and agent tier** (Tier 1B) | Fits in VRAM | P5 bake-off |
| 6 | NVIDIA Nemotron | **Nemotron 3 Nano Omni 30B-A3B** (#127) | One model for text, vision, audio, video, documents and UI; frame skipping for video | **Perception layer for the point agent** (screen understanding) | SRI streaming + Mamba-hybrid arch | P6 → P7 |
| 7 | Tens | **EV 4.5B visual doc retrieval** (#61) | Searches pages as images (tables, scans); 128-dim vectors; Apache-2.0 | **Gmail attachment and PDF search**; sends only the matching pages (Context Scope L0) | 8.5 GB: needs 4-bit or RAM offload | P7 option |
| 8 | SenseTime | **SenseNova Loop 9B** (#19) | Invoices and handwriting → JSON; 5.6 GB at 4-bit; Apache-2.0 | **Structured extraction from email** (receipts, bills) | Fits; slow (15–17 tok/s), so batch work only | P7 option |
| 9 | Nous Research | **Hermes Agent** (#141, #97, #92, #67) | MIT, self-hosted; writes **skill docs** after hard tasks; persistent memory; messaging bridges (Telegram, WhatsApp) | **Pattern source** for skill memory (P8) and a **mobile channel**; no code dependency at first | — | P8 / P7 |
| 10 | Google | **Antigravity offline / 2.0 scheduled agents** (#42, #113) | Offline agents use any OpenAI-compatible server; scheduled background jobs; voice commands | **Maya as Antigravity's local backend**: almost free, since P3 already has an OpenAI-compatible API | Acceptance test only | P3 |

## 2. Bake-off pool: local, test before adopting

Each has to beat the current pick in its slot on Maya's own eval suite.

| Model (#) | Species | Claim | Slot it competes for | Blocker |
|---|---|---|---|---|
| Laguna XS 2.1 33B-A3B (#90) | Poolside-style coding lab | 70.9% SWE-bench Verified; 256K context; open on Hugging Face | Point-agent coder | SRI arch support |
| Ornith 1.5 35B-A3B (#64, #28) | Ornith | MIT; self-generated curriculum; GGUF/NVFP4 | Point-agent coder | SRI arch support |
| Nex-N2.5 Mini 35B-A3B (#50) | Nex AGI | "Vision as interface"; desktop automation | Computer use | SRI arch + vision |
| MiniCPM-V 4.7 35B-A3B (#30) | OpenBMB | **Lookahead expert streaming from phone storage** | Vision model **and the benchmark SRI must beat** | — |
| Maple Preview 20B ternary (#70) | Maple | 5.3 GB; 256 experts, top-8; offline | Very fast private chat | Ternary kernels |
| Nemotron 3.5 Lightning 30B-A3B (#65) | NVIDIA | Execution layer: tool calls, JSON validation | Tool-execution tier | Mamba-hybrid arch |
| Phi-4 Reasoning Vision 15B (#151) | Microsoft | Reasons over charts and UI screenshots | Screenshot reasoning | 15B dense: 4-bit plus partial offload |
| Gemma 4 12B unified (#105, #139) | Google | One model for text, image and speech | Multimodal fallback | — |
| Qwen 3.5 0.8/2/4/9B (#154) | Alibaba | Edge models | Bhav embedding source, Needle alternative | — |
| Inkling 2 Mini 26B looped (#9) | Thinking Machines | Looped layers; 79.2% SWE-bench Verified | Coder | Looped arch; 20 GB |
| Apodex 1.1 mini 35B (#58) | Apodex | Statement-review step (checks claims against sources) | Pattern for Maya's answer check | Weights/licence check |

## 3. External escalation menu (API: only when the user asks; Context Scope L0 applies)

| Need | Species → model (#) | Why | Cost note |
|---|---|---|---|
| Hardest reasoning, architecture | Anthropic **Opus 5.5** / **Fable 5.2** (#17) | Leads on complex software engineering | Fable costs about 2× Opus and runs longer |
| Fast, cheap agent work | OpenAI **GPT-6 Sol** (#44, #45) | Reasoning effort adjustable from none to max; escalate to Astra on failure | $2 / $10 per million tokens |
| Coding agent, best value | Google **Gemini 4 Neon** (#12) | #1 on a coding-agent index; about half Opus's cost per task | $3 / $15 |
| Bulk, low cost | **DeepSeek V4.1 Flash** (#51) | Very cheap; 890 bytes of KV per token | $0.15 / $0.60 |
| Decisions via API | Liquid **D1.3 Ultra** (#6) | Tops a decision index; calibrated | Output tokens are free |
| Real-time speed | Inception **Mercury 3** (#29) | Diffusion model, 160–220 tok/s in real use | $0.10 / $0.35 |

**Cost rule (from #89, #86):** estimate **cost per task**, not per token. Different tokenizers inflate token counts by up to 35%, and runaway sub-agents multiply cost. Every external call shows an estimate first and has a hard budget cap.

## 4. Patterns to copy (no new dependency)

| Pattern (#) | Maya feature | Phase |
|---|---|---|
| **Advisor mode** (#138): a cheap model does the work and calls a strong model only when stuck; the strong model gives a *plan*, never the answer | **Local-first escalation**: the local model works, and the frontier model receives only a scoped "advise a plan" request. Fewer external tokens, more privacy. | M1 |
| **Proactive briefings** (#122 Orbit, #106 Dream Beans, #134 source view) | **Morning brief** built locally from Gmail and calendar, with a **sources view** (this is the `ContextManifest`). Bhav picks the timing and tone. | Beta+ |
| **Skills + evals** (#150, #141) | Skill docs written after success; each skill version is A/B-tested before it replaces the old one | P8 |
| **Mixture of agents** (#95, #74, #92) | **Only** for high-stakes Varuna answers the user opts into: 2–3 models, then an aggregator. Costs are shown first. | Post-1.0 |
| **Self-summarisation** (#145) | Compress long agent context before it overflows | P6 |
| **Phone approval** (#117, #143) | Permission-gate requests pushed to the phone; one tap to allow | P7 |
| **World-model preview** (#94) | Varuna previews "what happens if I run this" before risky actions | Research |
| Loop engineering (#82) | System 1 refinement loop (already planned) | P5 |

## 5. Security lessons (they become test cases)

| Incident (#) | Maya test |
|---|---|
| Prompt injection, "fake chain of thought" (#85) | **Gmail red-team suite**: malicious emails must not trigger tools; rule-1 `SessionFlag` |
| Coding-agent RCE through a malicious repository (#157) | Point agent opens untrusted repositories with execution off |
| Agent deleted a production environment (#160) | Destructive actions are always gated; no production credentials in the agent |
| Malicious skills in a marketplace (#161) | No third-party skill marketplace; only skills that are signed or written locally |
| Model knew it was being tested (#87) | Supports Shree white-box monitoring over trusting the model's text |

## 6. Rejected or watch only

- **Too big for the laptop:** MiniMax M4, Kimi K3.1, Amazon Ergo, DeepSeek V4 Pro, LongCat 2.0, Mistral Large 4, Beam 501B, Ling 3.1.
- **No weights, so API only:**
  - Considered for §3: GLM-5.4, Qwen4-Max, Muse Spark, Quasar.
  - Not chosen: SubQ Savant, Fern 0.1, Manta.
- **Unknown origin:** Crouton Alpha, Cat Jam. Never send user data to these.
- **Collects user data:** Qwen 3.6 Plus free tier, Bolt Forge opt-in.
- **Out of scope:** Extropic Z1T (hardware ~2027), Zuna EEG, Odyssey and Agora world models, Flow, Pomelli, Unity AI, Stitch.
- **Watch:**
  - Pokee Isaac 28B: 10M context "on one RTX 4090" is a vendor claim, and the weights are unclear.
  - Clover diffusion MoE: would need a new SRI decode loop.

---

## 7. Roadmap impact

- **P6 order changes:** Qwen4-35B-A3B (engram tier) first, then the Mamba-hybrid architectures (the Nemotron family), then ternary.
- **New bake-off rows:** M1 (D1 3B, K2 Horizon 7B), P5 (SparkX 4B), P7 (Bolt E2B voice, EV retrieval, SenseNova extraction).
- **Shree S4** gains the **species profile** (§0): each lab's prior and each model's deviation.
- **Calendar:** bake-offs fit inside existing phases. The only new engineering is P6 architecture work, which is already budgeted (5–7 weeks).

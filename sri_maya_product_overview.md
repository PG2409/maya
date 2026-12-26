# SRI / Maya — The AI-Native Local-First Desktop Platform

**One unified desktop platform that combines autonomous OS control, big-model local inference on consumer laptops, an autonomous coding workspace, a governed zero-moat API router, and enterprise-grade offline/online agent orchestration.**

---

## 1. The Vision

Modern AI tools are fragmented. Users juggle separate apps for chat, local model runners, coding IDEs, cloud APIs, and desktop automation—while sacrificing privacy, speed, or control.

**SRI / Maya** unifies these capabilities into a single, local-first, **AI-Native Desktop Platform** engineered in Rust and CUDA. Rather than merely assisting with prompts, Maya autonomously plans, executes, verifies, and governs multi-step workflows across your local machine and cloud providers—while keeping confidential data strictly under your control.

---

## 2. Core Product Pillars

### Pillar 1: AI-Native Online/Offline Agent Orchestration
Maya runs an enterprise-grade, governed multi-agent architecture designed for reliability rather than unstructured chat loops:
* **System-1 to System-2 Continuum:** Fast local triage handles instant actions and simple queries; complex reasoning escalates seamlessly to deep local models or governed cloud providers.
* **Centralized Orchestrator & Specialized Workers:** A single canonical task board dispatches specialized workers (*Planner, Retriever, Code, Action, Document/Vision, Verifier*) with expiring single-owner leases, strict resource quotas, and evidence-only handoffs.
* **Human-AI Pairing:** If you edit a file or pause a task while an agent is working, the agent yields immediately and rebases on your changes.
* **Agent-Native Tooling (MCP) & Scoped Identity:** Every capability is exposed as a typed tool with risk annotations (`readOnly`, `destructive`, `idempotent`). Workers receive ephemeral, task-scoped permissions, and every action is recorded in an immutable audit ledger.
* **Continuous Learning (Trace-Grade-Improve):** Completed runs are graded offline to promote verified, reusable skills without ever mutating live base model weights.

### Pillar 2: Big-Model Local Inference Engine (Built for Consumer Laptops)
Maya's custom Rust/CUDA runtime brings frontier-class sparse Mixture-of-Experts (MoE) models to everyday hardware (such as an **8 GB VRAM / 16 GB RAM / NVMe Windows 11 laptop**) without the crippling disk bottlenecks of naive layer-streaming tools:
* **3-Tier Memory Architecture:**
  * **Tier 0 (GPU VRAM):** Shared dense layers, attention, router gates, active KV cache, modular sidecars, and hot experts.
  * **Tier 1 (System DDR5 RAM):** Warm experts executed directly on CPU P-cores (AVX2/VNNI) over high-bandwidth DDR5—avoiding slow PCIe round-trips.
  * **Tier 2 (NVMe SSD):** Page-aligned cold experts streamed asynchronously via Windows `IoRing` on CPU E-cores.
* **System-1 Predictive Prefetching & Batch-Union Speculation:** Lightweight lookahead predicts likely experts to stage them ahead of demand (while preserving the model's native router for 100% accuracy). A small VRAM drafter verifies 3–5 tokens per cold-expert read, amortizing NVMe latency.
* **2-Layer Lookahead KV Offloading & Compression:** Quantized and latent KV caches combined with 2-layer lookahead SSD prefetching allow massive context windows without exhausting VRAM.
* **Modular Sidecars & Ollama-Style Model Management:** Attach lightweight Vision and Speculative Drafter sidecars to any base model, inspect hardware fit before downloading, and switch models atomically.

### Pillar 3: Zero-Moat, Governed API Router
When cloud intelligence is needed, Maya acts as a strict privacy and vendor-independence boundary:
* **Hard Offline Lock:** A single toggle physically blocks all outbound sockets and DNS requests, cleanly pausing cloud tasks while local execution continues uninterrupted.
* **Capability-Aware Routing:** Every task declares required capabilities (`vision`, `video`, `tool_calling`, `reasoning`) and an explicit offline policy (`run_local`, `queue_until_online`, `degrade_with_notice`)—eliminating silent failures.
* **Boundary Sanitization:** Confidential or local-only files are blocked from egress in code. Outbound prompts are pruned to the minimal required context and scrubbed of PII, secrets, and local file paths.
* **Zero-Moat Multi-Provider Splitting:** In Office mode, unrelated atomic sub-tasks can be distributed across independent model providers so no single vendor ever sees your complete organizational workflow.
* **Idempotent Reconnect Sync:** Read-only tasks auto-queue when offline, while side-effect actions (sending emails, pushing code, deleting files) pause and require idempotent verification before replay on reconnect.

### Pillar 4: Autonomous Desktop Control & Multimodal Perception
Maya sees, hears, and operates your desktop safely:
* **Closed-Loop OS Control:** Uses live screen capture (automatically excluding Maya's own window) combined with Windows UI Automation to **Observe → Plan → Act → Verify** across desktop apps and browsers.
* **Safety First:** Irreversible actions (sending messages, submitting forms, deleting files) always pause at an explicit **Approve / Edit / Cancel** gate. A global **`Ctrl+Alt+Esc`** kill switch instantly halts all automation, workers, and microphone capture.
* **Native Voice & Floating Overlay:** Synchronized hardware-level Mic On/Off controls with automatic language detection, plus a collapsible transparent `∞` floating orb for unobtrusive desktop assistance.
* **Full Multimodal Chat:** Drag, drop, or paste images and videos directly into chat; Maya extracts video keyframes and audio transcripts and routes them to vision-capable models.

### Pillar 5: Autonomous Coding Workspace & Office WorkDrive
* **Integrated Coding Workspace:** Multi-tab code editor, file tree, symbol outline, inline hunk diffs (Apply / Reject), integrated terminal and automated test runners (Rust, Python, JavaScript), and a live Autonomous Agent panel displaying active file leases and verification results.
* **Office WorkDrive & Authentication:** Built-in document workspace with strict `confidential` (no download, no cloud egress) vs. `non_confidential` controls, secured by Gmail OTP and Passkey authentication.
* **Minimalist `#000000` Interface:** Pure black canvas (`#000000`), elevated slate panels (`#0D1117`), isolated inner-pane scrolling, non-truncated streaming, and a clean Previous-Prompt Jumper.

---

## 3. High-Level System Architecture

```text
+-------------------------------------------------------------------------+
|                        UI SHELL (#000000 Modular ES)                    |
|   Chat & Media  |  Coding IDE  |  Active Agents  |  Models  | WorkDrive |
+------------------------------------+------------------------------------+
                                     | Typed Domain API & Event Bus
+------------------------------------v------------------------------------+
|                     CANONICAL ORCHESTRATION SPINE                       |
|   Task Board & Store  <-->  Central Orchestrator (Leases & Quotas)      |
|   Workers: Planner | Retriever | Code | Action (OS) | Vision | Verifier |
+------------------+-----------------------------------+------------------+
                   |                                   |
    +--------------v--------------+     +--------------v--------------+
    |   GOVERNED GATEWAY ROUTER   |     |   DESKTOP & TOOL LAYER      |
    | - Hard Offline Lock         |     | - Typed MCP Tools           |
    | - PII / Secret Scrubbing    |     | - Screen Vision + Win UIA   |
    | - Zero-Moat Multi-Provider  |     | - Approval Gate + StopAll   |
    | - Idempotent Reconnect Sync |     | - Scoped Grants & Ledger    |
    +--------------+--------------+     +-----------------------------+
                   |
    +--------------v--------------------------------------------------+
    |               LOCAL BIG-MODEL INFERENCE ENGINE                  |
    |  Live WDDM Budgeter (8 GB VRAM / 16 GB RAM Safe Reserves)       |
    |  Tier 0: GPU VRAM (Hot Experts + Sidecars + Quantized KV)       |
    |  Tier 1: CPU P-Cores / DDR5 (Warm Experts — Zero PCIe Thrash)   |
    |  Tier 2: CPU E-Cores / NVMe IoRing (Cold Experts + 2-Layer KV)  |
    +-----------------------------------------------------------------+
```

---

## 4. Target Use Cases

1. **Private Enterprise & Legal/Financial Workflows:** Analyze confidential documents, draft emails, and run multi-step workflows completely offline—or with guaranteed PII scrubbing and zero-moat cloud routing.
2. **Autonomous Software Engineering:** Plan features, edit multi-file codebases, review inline diffs, and run automated test suites with human-in-the-loop pairing.
3. **Hands-Free Desktop Automation:** Delegate repetitive cross-app OS tasks with live visual verification, voice commands, and hard approval gates.
4. **Local Big-Model Research & Batch Processing:** Run sparse MoE models far larger than laptop VRAM using hardware-aware 3-tier memory tiering without needing a cloud GPU cluster.

---

## 5. Summary of Key Differentiators

| Capability | Typical AI Apps | SRI / Maya |
| :--- | :--- | :--- |
| **Execution Scope** | Chat-only or single-app | Full OS automation + Coding IDE + Document Drive |
| **Local Big Models** | OOM crashes or 200+ sec/token disk thrash | 3-tier VRAM / DDR5 CPU / NVMe IoRing + speculative verification |
| **Privacy & Offline** | Cloud-dependent; silent data leaks | Hard `OfflineLock`, code-enforced confidential blocks, zero-moat splitting |
| **Agent Reliability** | Unbounded loops & silent refusals | Central orchestrator, expiring leases, MCP tools, human-AI pairing |
| **Safety Controls** | Prompt-level guardrails only | Explicit Approve/Edit/Cancel gates, scoped grants, global `Ctrl+Alt+Esc` kill switch |
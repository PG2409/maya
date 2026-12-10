# Generalized Hardware-Agnostic Local AI Desktop & Sparse MoE Engine Specification

> **Patched Architectural Blueprint**: Incorporates all Rust HAL borrow/ownership fixes, cross-platform device buffer & batch IoRing abstractions, lock-free telemetry snapshots, pipelined roofline modeling, `UsefulAmortization` break-even math, `STAGE` half-buffer sub-chunking, and tightened `AP-04` pinned RAM bounds.

---

## 1. Master System Diagram (All 8 Layers)

```mermaid
flowchart TB
    subgraph L8["Layer 8: Low-RAM Native Desktop UI (<150 MB)"]
        UI["Telemetry Views / Phasor Radar / Bot Editor"]
        Tier2UI["Tier-2 Approval Modal + Global Kill-Switch Hotkey"]
    end

    subgraph Bus["Shared 1-2 Hz Lock-Free TelemetrySnapshot & 4-State Governor (Layer 1)"]
        Probe["Layer 1: HardwareProbe + Phase-0 Micro-Profiler"]
        Gov["HardwareGovernor: MaxPushIdle | ForegroundYield | ThermalThrottle | EmergencyShed"]
        Probe --> Gov
    end

    subgraph L7["Layer 7: ModelOrchestrator, Sandboxed Agents & Sensory Bridge"]
        Orch["ModelOrchestrator (Interior Mutability Utility Slot Manager)"]
        Sens["SensoryBridge: Low-CPU VAD -> Lazy STT/TTS | AX-Tree -> On-Change Screen"]
        Rec["Screen-to-Skill Compiler -> SkillSandbox (WASM / Restricted Subprocess)"]
        Gate["Deterministic Rust PermissionGate (Tier 0 Auto | Tier 1 Config | Tier 2 Block)"]
        Sens --> Rec --> Gate
        Agent["AgentRuntime (Multi-Agent DAG)"] --> Gate
        Orch <--> Sens
    end

    subgraph L6["Layer 6: Cognitive Dual-System Triage & Stability Guardrails"]
        Pass0["Pass-0 Tool Bypass (<50 us: Math / JSON / Radix)"]
        Sys1["System-1 Resident Responder (Bounded 8-16 Token Logit-Entropy Deferral)"]
        Guard["Decode Stability: Lyapunov E_cum + Pythagorean Restore + 32-Tok Keyframes + PDA AST + 6-Gram Breaker"]
    end

    subgraph L2L5["Layers 2-5: Decoupled MoE Streaming Core"]
        L2["Layer 2: ModelAdapter Auto-Discovery + Dual Streaming Direct-I/O .tefq Pipelines"]
        L5["Layer 5: Batch-Union MoE (with STAGE Sub-Chunking) + Matched Drafters + Adaptive KV"]
        L4["Layer 4: ComputeBackend HAL + 64B Aligned Descriptors + Spectral EFPECore"]
        L3["Layer 3: Residency & StorageBackend HAL (Batch Registered Win IoRing / io_uring O_DIRECT)"]
    end

    subgraph Tiers["Collapsing 4-Tier Physical Memory Hierarchy"]
        T0["Tier 0 HOT (VRAM / Unified): Attn, Gates, Shared, Entropy-Pinned Experts, KV"]
        T1["Tier 1 STAGE (<=256-512 MB Pinned RAII DMA Ring; 0 on Unified)"]
        T2["Tier 2 WARM (Unpinned Host RAM + 150 MB Zipf Engram Cache)"]
        T3["Tier 3 COLD (4096-Aligned Lossless .tefq Catalog on NVMe)"]
        T3 -- "Batch Registered Async I/O" --> T1 -- "Non-Blocking H2D DMA" --> T0
        T3 -- "Macro Prefetch / Pre-load" --> T2 -- "P-Core Physical AVX2 OR Stage" --> T0
        T3 -. "W-TinyLFU 1.25x Bypass (No WARM Eviction)" .-> T1
    end

    Gov -- "Lock-Free Snapshot Read" --> Orch
    Gov -- "Budget Envelope + AP-04 Cap" --> L3
    UI <-- "Zero-Lock Snapshot" --> Gov
    Gate <--> Tier2UI
    L7 --> Pass0
    Pass0 -- "Hit" --> UI
    Pass0 -- "Miss" --> Sys1
    Sys1 -- "Escalate" --> L5
    L2 --> L3 --> L4
    L5 <--> L4
    L4 <--> Guard --> UI
```

---

## 2. Patched Rust Trait & Struct Contracts (`crates/jev-hal`)

1. **No `&mut self` vs `&self` Borrow Deadlocks**:
   - `StorageBackend::register_files_batch(&self, paths: &[&Path]) -> Result<Vec<RegisteredFileHandle>, String>`
   - `StorageBackend::register_buffers_batch(&self, bufs: &[PinnedBufferSlice]) -> Result<Vec<RegisteredBufferId>, String>`
   - `ModelOrchestrator::acquire_utility_slot(&self, role: &str, est_ram: u64, est_vram: u64) -> Result<(), String>`
   All three use `&self` backed by internal `Mutex` / lock-free registration tables.
2. **Dynamic Cross-Layer KV Strategy**: `KvStrategy::Csa2CrossLayer { source_layers: Vec<usize> }` (zero `'static` leaks).
3. **Owned RAII Aligned & Pinned Buffers**: `AlignedPageBuffer` keeps normal struct alignment and allocates a 4096-byte page-aligned heap region via `std::alloc::Layout::from_size_align(len, 4096)` (no `#[repr(C, align(4096))]` handle waste); `ComputeBackend::alloc_pinned_host` returns an owned `Result<PinnedStagingBuffer, String>` RAII handle (no raw `*mut u8`).
4. **64-Byte Coalesced `IndirectDeviceDescriptor`**: `#[repr(C, align(16))]` with 56 bytes payload + explicit `_pad: u64 = 64` bytes for aligned 128-bit GPU descriptor fetches, using opaque `DeviceBufHandle` + `u64` byte offsets (portable across CUDA, Vulkan `VkBuffer`, and Metal `MTLBuffer`).
5. **Non-Blocking `TelemetryBus`**: Exposes `snapshot(&self) -> Arc<TelemetrySample>` + monotonic `seq() -> u64` instead of synchronous callbacks.

---

## 3. Corrected Roofline, Amortization & STAGE Sub-Chunking Equations

- **Pipelined Discrete Layer Ceiling (Including COLD `NVMe -> STAGE -> PCIe` Two-Hop Cost)**:
  $$T_{\text{layer}}(l) \approx \max\!\Big(T_{\text{comp}}(l),\; T_{\text{NVMe,cold}}(l),\; T_{\text{PCIe,warm+cold}}(l)\Big) + T_{\text{sync}}$$
  where $T_{\text{PCIe,warm+cold}}(l)$ accounts for **both** WARM misses and COLD misses forwarded from `STAGE` to `HOT` VRAM.

- **Acceptance-Weighted Useful Amortization & Break-Even Governor**:
  $$\text{UsefulAmortization}_k = \frac{k_{\text{eff}}}{k} \cdot \frac{\sum_{j=1}^k |A_j| \cdot p_{\text{miss}}}{|\,U_k \setminus \mathcal{C}_{\text{HOT}}\,|}$$
  Whenever $\text{UsefulAmortization}_k \le 1.0$, the break-even governor drops draft burst length $k \to 1$.

- **STAGE Half-Buffer Sub-Chunking Inside `MoEStreamer::forward_batch_union`**:
  Whenever $|U_{k,l} \setminus \mathcal{C}_{\text{HOT}}| \cdot \text{size}_q > M_{\text{STAGE}} / 2$ (e.g. a $k=5$ DeepSeek burst touching 15–20 cold experts = $150\text{–}200\text{ MB}$ on a $256\text{ MB}$ double-buffered STAGE ring with $128\text{ MB}$ active half), partition $U_{k,l} \setminus \mathcal{C}_{\text{HOT}}$ into sub-batches bounded by $M_{\text{STAGE}} / 2$ and execute ping-pong DMA + GEMM per sub-batch.

- **Tightened `AP-04` Pinned Host Memory Rule**:
  $$M_{\text{STAGE\_max}} = \min\!\big(512\text{ MiB},\; \lfloor 0.08 \cdot M_{\text{free\_RAM}} \rfloor\big)$$
  clamped to **$\le 256\text{ MiB}$ whenever $M_{\text{free\_RAM}} \le 6\text{ GiB}$** (aligning strictly with Tier-1 Floor budgets).

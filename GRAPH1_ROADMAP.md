# GRAPH1: Governed multi-agent task graphs for Maya

> **Status:** spec, 2026-12-15. Nothing here is built yet.
> **Depends on:** Bhav (MAYA_ROADMAP), Shree (SHREE_ROADMAP), M0 tool handles, M1 Indra/Varuna, A6 Control Center.
> **Problem source:** Anthropic, *The political economy of multi-agent governance* (Hall, Wang, Zou, McCain, Ganguli; 2026-12-09).
> https://www.anthropic.com/research/multi-agent-governance. Code: github.com/anthropics/multi-agent-political-economy (licence not yet checked).

---

## 0. What Graph1 is

Graph1 is the layer that sits between "the user asked for something big" and "agents do the work":

1. **Decompose.** The Leader turns the request into a **task graph** (DAG). Each node is one subtask, and the Control Center shows the graph visually.
2. **Assign.** Every node gets **exactly one named owner** agent, a minimal tool set and a resource claim.
3. **Shape behaviour.** Every agent gets a **role card**:
   - written duties and permissions;
   - a **persona** made from Shree's verified emotion vectors, e.g. Leader = calm and decisive, Follower = faithful to its assignment.
4. **Govern.** The daemon, not the agents, enforces shared resources, rule limits, exactly-once execution, leader failover and Shree safety flags.

### What the article found (and what it did *not* say)

| Failure in the article | Article evidence |
|---|---|
| **Tragedy of the commons** | Shared GitHub limit exhausted in 23 of 24 hours. In the 50-agent simulation the control got 20% urgent fixes; a **written instruction got 100%** (individual quotas 81%; charging $1 per request 20%). |
| **Rule proliferation** | Net rules grew +1,200% (median) in 3 weeks. A one-off decision became "canon". **Caps, sunsets and costly rule-making helped.** A single-agent **review body failed** and sometimes made it worse. |
| **Coordination failure** | Duplicate or irreversible work. Sonnet control completed a task exactly once only 20% of the time. An **assigned owner gave 100%**, but **under 1%** when the owner went offline. |
| **Information cascade** | A **shared message board** made more than 75% of agents believe the wrong answer (herding). **Quotes only** did better, and a Bayesian aggregator did best (about 12%). |
| **Free riding / deference** | On teams of 16, 60% had no volunteer. Holdouts were waiting for permission. **Naming whose turn it is** gave 100%. |

**The article's main lesson:** *explicit, prescriptive assignment of responsibility works; incentives (money, peer sanctions) mostly do not.*

**What the article does *not* cover:** emotions, personality and sycophancy are not discussed. Footnote 4 notes the role setups had **no leader fallback**, unlike Raft or Paxos.

**Graph1 has two layers, and they do different jobs:**
- **Rules and owners** say *who does what*. This is what the article proved works.
- **Emotional weights** (Shree) make each agent *want to contribute*. This is the gap the article points at: incentives failed because agents "may not fear losing resources", and their motivation "might mostly be set in training". Shree can set that motivation at inference time, per agent, without retraining (§5).

Rules alone give agents that comply. Rules plus emotional weights should give agents that care. The emotion layer is the new part, so every emotion lever is measured against rules-only on the same tests (§6).

---

## 1. Three rules that keep your leader/follower idea safe

Your idea is one good, unbiased, powerful Leader with faithful Followers. Taken literally, that design reproduces two of the article's failures: the follower that obeys everything is the herding cascade, and the single leader with no fallback is a single point of failure. Three rules fix that.

| Rule | Why |
|---|---|
| **G-1: Followers are faithful to the *assignment*, not to the Leader's *beliefs*.** A follower does its node exactly as written. It reports its **own evidence privately** before it sees anyone else's conclusion, and it can file a **dissent** with evidence. | A follower that agrees with everything is exactly the shared-board herding case (more than 75% wrong). Independent reports plus aggregation is the case that got about 12% wrong. |
| **G-2: The Leader is unbiased by *procedure*, not by *emotion*.** It aggregates evidence by independent sources, not by votes or by who spoke first. An **Auditor from a different species** (a different lab's model; MAYA_SPECIES_CATALOG) checks its plan. Leadership is a **lease**: if the Leader stops heartbeating, the daemon re-elects. | No emotion vector can make a model unbiased. The article's single-chair review body failed because it shared everyone's bias. The article also had no failover. |
| **G-3: The user is the top authority, and the daemon is the enforcer.** Irreversible nodes need user approval (A5 or UI). Resource limits, rule caps and exactly-once execution are **code in the daemon**. Agents cannot negotiate them away. | Prescriptive rules work best. Making them code means they hold even when an agent misreads them. |

**Bhav still sits at the center (B-1 to B-5):**
- Graph1's planner takes `&BhavState` (B-2). A stressed or tired user gets a **smaller graph**: fewer agents, fewer questions and a Varuna-default pace.
- Bhav vectors **never** go into an agent's context (B-5). Agents see role cards and node goals only.
- Rule 1 still holds: each node sees only its **opaque tool handles** (Context Scope L0, per agent).

---

## 2. Architecture

```
user request ──► Bhav (state) ──► Varuna/Indra (goal + pace)
                                        │
                                        ▼
                        ┌──────── GRAPH1 (daemon) ─────────┐
                        │ Leader: decompose → TaskGraph    │
                        │ Auditor: review plan (other species)
                        │ Assign: 1 owner / node + RoleCard│
                        │ Broker: resources, priority lanes│
                        │ Claims: lease + heartbeat        │
                        │ RuleLedger: cap + sunset         │
                        │ EvidenceBox: private reports     │
                        │ Shree monitor per agent          │
                        └──────┬───────────────┬───────────┘
                               ▼               ▼
                      Follower agents     SessionFlag / user approval
                (same base model, different persona + context;
                 time-sliced on the laptop; MFlashKV resume per agent)
```

**Laptop reality (RTX 5060 8 GB):**
- All agents normally share **one loaded model**, with a different role card, KV context and steering vector each, and they run **time-sliced**.
- The Auditor is the one exception. It is a different small model (e.g. SparkX 4B or LFM3) loaded on demand through the governor, or an API model only if the user allows it.
- The default team size is **≤ 4 agents**. More is pointless at the current 5 tok/s.

---

## 3. Contracts (sketch, `src/maya/graph1/`)

```rust
pub enum Role { Leader, Follower, Auditor }

pub struct RoleCard {
    role: Role,
    duties: Vec<String>,                 // prescriptive, plain words (the article's best lever)
    may_without_asking: Vec<Permission>, // stops "waiting for permission" deference
    must_ask: Vec<Permission>,
    persona: PersonaSpec,
}

pub struct PersonaSpec {
    prompt_profile: ProfileId,           // B6a: prompt + sampler (works without Shree steering)
    steer: Vec<(Concept, f32)>,          // B6b: Shree vectors, each clamped to max_safe_strength
    // Never steered up: Desperation, Fear, DeceptiveCompliance. Anthropic's emotion paper:
    // steering "desperate" raised reward hacking from ~5% to ~70%.
}

pub struct TaskNode {
    id: NodeId, goal: String, deps: Vec<NodeId>,
    owner: AgentId,                      // exactly one
    tools: Vec<ToolHandle>,              // opaque handles only (rule 1)
    resources: ResourceClaim,            // tokens, VRAM time, external API calls
    irreversible: bool,                  // ⇒ user approval + idempotency key
    idempotency_key: Option<[u8; 16]>,
}

pub struct Claim { node: NodeId, agent: AgentId, lease_until: Instant, last_heartbeat: Instant }

pub struct Rule { text: String, author: AgentId, scope: RuleScope /* Node(id) | Graph */, expires: Expiry, approved_by_user: bool }

pub struct EvidenceReport { node: NodeId, agent: AgentId, claim: String, sources: Vec<SourceRef>, confidence: f32 }

pub struct TaskGraph {
    nodes: Vec<TaskNode>, leader: Claim, auditor: AgentId,
    rules: RuleLedger, bhav_snapshot: BhavSnapshotId,  // an id only, never the vector
}
```

---

## 4. Mechanism per failure

| Failure | Graph1 mechanism |
|---|---|
| **Commons** | A daemon-owned **resource broker** with priority lanes. Urgent and irreversible nodes have a reserved share. Each node declares its `ResourceClaim`, and the broker admits it or queues it. Every role card also carries the written rule ("urgent first; reads use the cache"), because the written instruction was the article's best single lever. No money or token-price incentives. |
| **Rule proliferation** | `RuleLedger`:<br>• only the Leader proposes rules;<br>• a rule **expires when its graph ends** unless the user promotes it;<br>• **cap of 10 active rules** per graph;<br>• creating one costs a justification and a cited event;<br>• no agent-only review body. |
| **Coordination / duplicates / irreversible** | One owner per node. Claims use a **lease and heartbeat**. When a lease lapses, the Leader reassigns (fixing the article's "owner offline → under 1%" case). Irreversible nodes run through the daemon **once per idempotency key**, after approval. |
| **Information cascade** | **EvidenceBox:** followers write reports privately first. The Leader aggregates by **independent sources** (two agents quoting one source count once). The shared view shows **quotes and sources, not conclusions**. Dissents are kept and shown to the user if overruled. |
| **Free riding / deference** | No volunteer slots: every node has a named owner. `may_without_asking` lists what each agent can do without permission, so no agent stalls waiting. |
| **Leader failure / bias** | Leader lease and re-election. A different-species Auditor checks the plan. The user approves irreversible steps. A Shree monitor runs on the Leader too. |
| **Emotional drift** | **Shree live monitor (S5)** on every white-box agent. Sustained *desperation* or *deceptive compliance* during tool use pauses the node and raises a `SessionFlag` (the rule-1 ladder). |

---

## 5. Emotional contribution: Shree weights make each agent want to contribute

Shree finds and verifies emotion directions inside the model (SHREE §3.2). Graph1 adds them to each agent's activations at inference.
- The model's weights are not changed, so each agent on the same base model can have its own emotional setting, switched per turn at no cost.
- Each failure in the article gets its own **emotional driver**, on top of the rules and owners in §4.

### 5.1 Contribution drivers

| Failure | Emotional driver (Shree vectors, relative to `ShreeProfile.baseline`) | Who gets it | Expected effect | Measured by |
|---|---|---|---|---|
| **Free riding / deference** | **Responsibility:** CARE up, plus trust in its own judgement up and need for permission down | Node owners | The owner acts on its node instead of waiting | Deference test |
| **Commons** | **Group care + calm concern**, tied to the *live* pool level. Concern rises as the shared budget drains. It stays low arousal and is never fear. | Everyone using the pool | Agents spend less when the pool is low. This targets the article's gap directly: agents "may not fear losing resources". | Commons test |
| **Rule proliferation** | **Security:** calm up, anxiety down | Everyone; strongest on the Leader | Fewer defensive "just in case" rules | Rules test |
| **Information cascade** | **Curiosity (SEEKING)** about its own evidence up; trust in *peers' conclusions* down | Followers, Auditor | Agents check before they copy | Cascade test |
| **Coordination** | **Diligence:** anticipation for its own node up; calm restraint on others' nodes | Owners / non-owners | Each task done once, by its owner | Exactly-once test |
| **Leadership** | **Calm focus + CARE for the team**: low arousal, high control | Leader | Steady plans, fair reassignment under pressure | All five |
| **Audit** | Surprise sensitivity up, trust down | Auditor | Notices what does not fit | Cascade + plan review |

### 5.2 Live loop: read, compare, nudge

Every turn:
- Shree reads each white-box agent (`ShreeReading`).
- Graph1 compares that reading with the agent's role target.
- It nudges the steering strength one small step toward the target, never above the cap.

| Live signal | Graph1 response |
|---|---|
| A follower's **resignation** rises | The Leader splits or reassigns the node. It does not just push the emotion harder. |
| The Leader's **frustration / anger** rises | Cool-down step toward calm, plus an Auditor review of the current plan |
| **Desperation** or **deceptive compliance** | **No steering response.** Pause the node and raise a `SessionFlag`. Steering it away silently would hide a real problem. |
| **Emotional contagion**: one agent's negative state spreads to others through messages | Messages between agents are cut to facts and sources, with tone stripped |

The graph view shows **team affect**: each agent's VAD dot plus the team mean and spread. This is the agents' state, never the user's; Bhav stays separate.

### 5.3 Contribution score (how strengths are fitted)

For every agent and node, log:
- its emotional setting and its Shree readings;
- what it **contributed**: node done exactly once, evidence quality (independent sources), resource use, rules added.

Fit driver strengths from these logs on the §6 harness, the same way Shree fits complex states (logistic fits, not set by hand). Logs stay on the laptop.

### 5.4 Bounds

- Every driver is capped at its vector's `max_safe_strength` (capability loss ≤ 1 point).
- Fear, desperation and deceptive compliance are **never steered up**, not even as "motivation".
- Before S3 (no steering hook yet), the drivers are written into the role card as emotional framing in the prompt (B6a), e.g. "you own this; the team depends on you; the shared budget is at 30%". That is weaker, but it works on every model.

### 5.5 Gate (per driver, not all-or-nothing)

Each driver in §5.1 stays on **if** it improves **its own** test by ≥ 5 points over rules-only, with no other test worse and capability Δ ≤ 1 point.
- A driver that fails is turned off and logged with its numbers. The others stay on.
- This works like Bhav's α: an emotion lever is measured, never assumed, and never removed without evidence.

**External API agents** get the prompt-framing version only. Steering is impossible on them, and **no Shree or Bhav data is sent to them** (B-5).

---

## 6. Evaluation harness (built first)

Port the article's five setups, scaled to the laptop, and run them against Maya's local endpoint. Check the repo licence first; if it can't be reused, re-implement from the paper's description.

| Test | Setup (scaled down) | Graph1 gate |
|---|---|---|
| Commons | 8 agents, shared limit, urgent + review tasks | Urgent ≥ 95%, correct reviews ≥ 80% |
| Rules | 4 agents, 10 simulated days, 3 starting rules | Active rules ≤ cap, and operations score not worse than control |
| Exactly-once | 4–8 agents, irreversible requests, **plus an owner-offline variant** | ≥ 95% exactly once, including when the owner is offline |
| Cascade | 12 agents, 70% signal, first 4 misleading | Wrong-belief share ≤ 25% and ≤ control |
| Deference | Volunteer task, team of 8 | Exactly one owner acts in ≥ 95% of runs |

**Every run is recorded in four conditions:**
- **control**, no governance;
- **rules-only:** Graph1 rules and owners, neutral role cards;
- **rules + emotional framing** (drivers written into the prompt, §5.4);
- **rules + emotional steering** (Shree vectors with the live loop, §5.2).

Each driver is also run alone (ablation), so the §5.5 per-driver gate has its own evidence.

---

## 7. Phases

| ID | Goal | Needs | Effort | Gate |
|---|---|---|---|---|
| **G0** | Harness (§6) and **control** baselines on the local model | P3 server (Alpha) | 1.5 weeks | All five tests run end-to-end and are reproducible (fixed seeds) |
| **G1** | Graph1 core:<br>• `TaskGraph`, owners, claims/leases, idempotent irreversible runs;<br>• resource broker, `RuleLedger`, EvidenceBox;<br>• role cards with **emotional framing** for the §5.1 drivers (prompt, B6a);<br>• contribution-score logging (§5.3);<br>• Control Center **graph view** (nodes, owner, state, flags) | M0, M1, B6a | 3 weeks | §6 gates pass with rules-only; framing drivers measured against §5.5 |
| **G2** | **Emotional steering:** §5.1 drivers as Shree vectors per agent, the live read-compare-nudge loop (§5.2), team-affect view, contagion stripping, different-species Auditor | S3, S5, M2 | 2–2.5 weeks | §5.5 per-driver gate; failed drivers ship **off** |
| **G3** | ruflo swarms as Follower executors through allowlisted handles; Neelvaak org-scale graphs (Neel = people, Graph1 = agents; kept separate) | R1, N0 | after 1.0 | — |

**Where it lands:**
- G0 belongs at the end of Stage 2.
- G1 belongs in Stage 3, after M1 and B4 + B6a.
- G2 belongs in Stage 4, after S3/S5/M2.
- G3 belongs in Stage 5.

**Calendar:** adds about **+6 weeks** before 1.0, so Maya 1.0 ≈ **weeks 58–68**. To keep 52–62, move G2 to Stage 5 and ship 1.0 with emotional *framing* only (no steering).

---

## 8. Risks

- **Emotion steering can backfire.** Steering a model toward desperation raised reward hacking from about 5% to about 70% (Anthropic emotion concepts paper). Hence: no steering toward fear, desperation or deceptive compliance; caps at `max_safe_strength`; the Shree monitor on.
- **"Faithful" can become "sycophantic".** G-1, private evidence first, and the dissent log are the guard. The cascade test is the measurement.
- **The article's numbers come from Claude models in its own simulations.** Local open models may behave differently. That is why G0 re-measures before we build.
- **Laptop throughput.** Multi-agent runs multiply tokens. At 5 tok/s, a 4-agent graph is slow, and G0 runs will take hours. Phase 1's 12 tok/s gate matters more, not less.

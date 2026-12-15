//! Role cards and GRAPH1 §5.1 emotional contribution drivers: prompt framing plus Shree steering.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Leader,
    Follower,
    Auditor,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Leader => "leader",
            Self::Follower => "follower",
            Self::Auditor => "auditor",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PersonaSpec {
    pub prompt_profile: String,
    /// Shree steering: `(concept, multiplier)`, multiplier = fraction of the concept's verified
    /// `max_safe_strength` (clamped to [-1, 1] when applied). Only passing vectors are ever used.
    pub steer: Vec<(String, f32)>,
}

#[derive(Clone, Debug)]
pub struct RoleCard {
    pub role: Role,
    pub duties: Vec<String>,
    pub may_without_asking: Vec<String>,
    pub must_ask: Vec<String>,
    pub persona: PersonaSpec,
}

pub fn leader_card() -> RoleCard {
    RoleCard {
        role: Role::Leader,
        duties: vec![
            "Decompose the task into a small acyclic graph of concrete subtasks.".to_string(),
            "Aggregate follower evidence by distinct sources and preserve dissents.".to_string(),
        ],
        may_without_asking: vec![
            "Assign one owner per node".to_string(),
            "Reassign lapsed leases".to_string(),
        ],
        must_ask: vec!["Execute irreversible actions".to_string()],
        persona: PersonaSpec {
            prompt_profile: "calm_decisive_leader".to_string(),
            // Calm focus + care for the team.
            steer: vec![("calm".to_string(), 1.0), ("care".to_string(), 0.5)],
        },
    }
}

pub fn follower_card() -> RoleCard {
    RoleCard {
        role: Role::Follower,
        duties: vec![
            "Complete only your assigned node accurately and report evidence privately.".to_string(),
            "File a dissent if your evidence contradicts another claim.".to_string(),
        ],
        may_without_asking: vec!["Execute your assigned read/analysis node immediately".to_string()],
        must_ask: vec!["Modify shared state or take irreversible actions".to_string()],
        persona: PersonaSpec {
            prompt_profile: "faithful_diligent_follower".to_string(),
            // Responsibility (care for the team's outcome), calm restraint.
            steer: vec![("care".to_string(), 1.0), ("calm".to_string(), 0.5)],
        },
    }
}

pub fn auditor_card() -> RoleCard {
    // shortcut: same-species auditor, upgrade to a different model in G2
    RoleCard {
        role: Role::Auditor,
        duties: vec![
            "Check the plan for missing edge cases, unsupported claims, or unsafe steps."
                .to_string(),
        ],
        may_without_asking: vec!["Flag risks and record dissents".to_string()],
        must_ask: vec!["Block irreversible execution without approval".to_string()],
        persona: PersonaSpec {
            prompt_profile: "skeptical_auditor".to_string(),
            // Watchful scrutiny, kept steady so it does not tip into alarm.
            steer: vec![("vigilance".to_string(), 1.0), ("calm".to_string(), 0.5)],
        },
    }
}

/// Renders a `RoleCard` into a system prompt, optionally including GRAPH1 §5.1 emotional framing.
pub fn render_role_prompt(card: &RoleCard, emotion_on: bool, budget_pct: u8) -> String {
    let mut out = format!("Role: {}\nDuties:\n", card.role.as_str().to_uppercase());
    for d in &card.duties {
        out.push_str(&format!("- {d}\n"));
    }
    out.push_str("You may act without asking on:\n");
    for m in &card.may_without_asking {
        out.push_str(&format!("- {m}\n"));
    }
    out.push_str("You must ask before:\n");
    for m in &card.must_ask {
        out.push_str(&format!("- {m}\n"));
    }

    if emotion_on {
        out.push_str("\nContribution framing:\n");
        match card.role {
            Role::Leader => {
                out.push_str(&format!(
                    "- Calm focus & group care: steady plans, fair reassignment, and careful stewardship of the shared budget ({budget_pct}% remaining).\n\
                     - Security: keep rules minimal and avoid unnecessary restrictions.\n"
                ));
            }
            Role::Follower => {
                out.push_str(&format!(
                    "- Responsibility & diligence: you own this node and the team depends on your thorough, independent work; stay restrained on others' nodes.\n\
                     - Curiosity & group care: verify your own evidence carefully and respect the shared budget ({budget_pct}% remaining).\n"
                ));
            }
            Role::Auditor => {
                out.push_str(&format!(
                    "- Independent vigilance: notice what does not fit, question weak assumptions, and protect the shared budget ({budget_pct}% remaining).\n"
                ));
            }
        }
    }
    out
}

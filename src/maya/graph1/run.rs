//! Graph1 execution runner, trace printer, and JSONL contribution logger.

use crate::maya::bhav::BhavState;
use crate::maya::graph1::graph::{decompose_task, Claim, IrreversibleGate, TaskGraph};
use crate::maya::graph1::ledger::{EvidenceBox, EvidenceReport, RuleLedger};
use crate::maya::graph1::roles::{auditor_card, follower_card, leader_card, render_role_prompt};
use crate::maya::graph1::Agent;
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize)]
pub struct ContributionLogEntry {
    pub node: String,
    pub owner: String,
    pub role: String,
    pub drivers_on: bool,
    pub steering_on: bool,
    pub outcome: String,
    pub tokens: usize,
}

#[derive(Clone, Debug)]
pub struct Graph1RunOptions {
    pub emotion_on: bool,
    /// Apply each role's Shree steering (needs an agent with a verified profile).
    pub steering_on: bool,
    pub approve_irreversible: bool,
    pub simulate_lease_expiry_first_node: bool,
}

#[derive(Clone, Debug)]
pub struct Graph1RunResult {
    pub mermaid: String,
    pub trace_lines: Vec<String>,
    pub final_answer: String,
    pub node_count: usize,
    pub log_path: Option<PathBuf>,
}

/// Leader scores at or above this praise the work.
pub const PRAISE_AT: u8 = 8;
/// Leader scores at or below this get an angry, disappointed review and one redo.
pub const ANGER_AT: u8 = 5;

/// How the Leader reacted to one follower result.
#[derive(Clone, Debug, PartialEq)]
pub enum Reaction {
    Appreciation,
    Neutral,
    AngerAndDisappointment,
}

impl Reaction {
    pub fn from_score(score: u8) -> Self {
        if score >= PRAISE_AT {
            Self::Appreciation
        } else if score <= ANGER_AT {
            Self::AngerAndDisappointment
        } else {
            Self::Neutral
        }
    }
    fn tag(&self) -> &'static str {
        match self {
            Self::Appreciation => "APPRECIATION",
            Self::Neutral => "ACCEPTED",
            Self::AngerAndDisappointment => "ANGER + DISAPPOINTMENT",
        }
    }
    /// Shree steering for the Leader while it speaks (applied only if verified).
    fn steer(&self) -> Vec<(String, f32)> {
        match self {
            Self::Appreciation => vec![("joy".to_string(), 1.0), ("care".to_string(), 0.5)],
            Self::Neutral => Vec::new(),
            Self::AngerAndDisappointment => vec![("joy".to_string(), -1.0)],
        }
    }
}

/// First digit 1–9 in the reply. Unparsable scores count as neutral (6) so a confused grader
/// never triggers a redo on its own.
pub fn parse_score(reply: &str) -> u8 {
    reply
        .chars()
        .find(|c| ('1'..='9').contains(c))
        .and_then(|c| c.to_digit(10))
        .map_or(6, |d| d as u8)
}

/// Leader grades a follower result against its subtask, strictly, 1–9.
fn leader_score(agent: &mut dyn Agent, lead_sys: &str, goal: &str, work: &str) -> Result<u8, String> {
    let ask = format!(
        "You are grading a teammate's work strictly.\nSubtask: {goal}\nWork:\n{work}\n\n\
         Check it for factual errors, missing parts and vague claims. \
         Score it from 1 (unacceptable) to 9 (excellent). Reply with a single digit only."
    );
    Ok(parse_score(&agent.complete(lead_sys, &ask, 4)?))
}

/// Leader's spoken reaction to the owner, in the tone the score earned.
fn leader_feedback(
    agent: &mut dyn Agent,
    lead_sys: &str,
    owner: &str,
    goal: &str,
    work: &str,
    reaction: &Reaction,
) -> Result<String, String> {
    let ask = match reaction {
        Reaction::Appreciation => format!(
            "Your teammate {owner} did this subtask well.\nSubtask: {goal}\nWork:\n{work}\n\n\
             Write two sentences of warm, specific appreciation to {owner}: name exactly what was good."
        ),
        Reaction::Neutral => format!(
            "Your teammate {owner} did this subtask acceptably.\nSubtask: {goal}\nWork:\n{work}\n\n\
             Write one sentence accepting it and naming one thing to improve next time."
        ),
        Reaction::AngerAndDisappointment => format!(
            "Your teammate {owner} delivered weak work and you are angry and deeply disappointed.\n\
             Subtask: {goal}\nWork:\n{work}\n\n\
             Write three sentences to {owner}. Show strong frustration and disappointment with the work \
             (never insult the person), state exactly what is wrong or missing, and demand a corrected version now."
        ),
    };
    agent.complete(lead_sys, &ask, 96)
}

fn contribution_log_path() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("maya")
        .join("graph1")
        .join("contributions.jsonl")
}

fn append_contribution_logs(entries: &[ContributionLogEntry]) -> Result<PathBuf, String> {
    let path = contribution_log_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create log dir: {e}"))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    for entry in entries {
        let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
    }
    Ok(path)
}

pub fn run_graph1(
    agent: &mut dyn Agent,
    task: &str,
    bhav: &BhavState,
    opts: &Graph1RunOptions,
) -> Result<Graph1RunResult, String> {
    let persona = |card: &crate::maya::graph1::roles::RoleCard| -> Vec<(String, f32)> {
        if opts.steering_on {
            card.persona.steer.clone()
        } else {
            Vec::new()
        }
    };
    agent.set_persona(&persona(&leader_card()))?;
    let decomposed = decompose_task(agent, task, bhav, opts.emotion_on);
    let result = decomposed.and_then(|graph| run_graph(agent, graph, task, opts, &persona));
    // Never leave steering on after a run, even when it failed.
    agent.set_persona(&[])?;
    result
}

#[allow(clippy::too_many_lines)]
fn run_graph(
    agent: &mut dyn Agent,
    mut graph: TaskGraph,
    task: &str,
    opts: &Graph1RunOptions,
    persona: &dyn Fn(&crate::maya::graph1::roles::RoleCard) -> Vec<(String, f32)>,
) -> Result<Graph1RunResult, String> {
    let lead_steer = |r: &Reaction| if opts.steering_on { r.steer() } else { Vec::new() };
    let mermaid = graph.to_mermaid();
    let mut trace_lines = Vec::new();
    let mut ledger = RuleLedger::default();
    let _ = ledger.add_rule(
        "Each node has exactly one named owner; followers report privately.",
        "leader",
        "Prevent duplicate work and herding cascades (G-1).",
    );

    // Auditor review of the plan.
    let aud_sys = render_role_prompt(&auditor_card(), opts.emotion_on, 90);
    let aud_usr = format!(
        "Review this {} node plan for '{}'. Reply briefly with risks or OK.",
        graph.nodes.len(),
        task
    );
    agent.set_persona(&persona(&auditor_card()))?;
    let aud_note = agent.complete(&aud_sys, &aud_usr, 96)?;
    trace_lines.push(format!("[AUDITOR] {}", aud_note.trim()));

    let mut irrev_gate = IrreversibleGate::default();
    let mut evidence_box = EvidenceBox::default();
    let mut log_entries = Vec::new();
    let total_nodes = graph.topo_order.len().max(1);

    for (step_idx, &node_idx) in graph.topo_order.iter().enumerate() {
        let node = &mut graph.nodes[node_idx];
        let budget_pct = (((total_nodes - step_idx) * 100) / total_nodes) as u8;
        let mut claim = Claim {
            node: node.id.clone(),
            agent: node.owner.clone(),
            lease_until_ms: 1000,
            last_heartbeat_ms: 0,
        };
        if opts.simulate_lease_expiry_first_node && step_idx == 0 && claim.is_expired(1500) {
            let new_owner = format!("{}-backup", node.owner);
            claim.reassign(&new_owner, 1500, 2000);
            node.owner = new_owner.clone();
            trace_lines.push(format!(
                "[LEASE] Node '{}' lease expired -> Leader reassigned to '{}'",
                node.id, new_owner
            ));
        }

        let outcome = match irrev_gate.authorize_and_mark(node, opts.approve_irreversible) {
            Ok(()) => {
                let fol_sys = render_role_prompt(&follower_card(), opts.emotion_on, budget_pct);
                let fol_usr = format!(
                    "Node '{}' (owner {}): {}\nProvide concise evidence-backed findings.",
                    node.id, node.owner, node.goal
                );
                agent.set_persona(&persona(&follower_card()))?;
                let mut reply = agent.complete(&fol_sys, &fol_usr, 128)?;
                trace_lines.push(format!("[NODE {} | {}] {}", node.id, node.owner, reply.trim()));

                // Leader review: appreciation for good work, anger and disappointment plus one
                // redo for weak work. The follower is never steered toward fear under pressure.
                let review_sys = render_role_prompt(&leader_card(), opts.emotion_on, budget_pct);
                agent.set_persona(&persona(&leader_card()))?;
                let mut score = leader_score(agent, &review_sys, &node.goal, reply.trim())?;
                let mut reaction = Reaction::from_score(score);
                agent.set_persona(&lead_steer(&reaction))?;
                let said = leader_feedback(agent, &review_sys, &node.owner, &node.goal, reply.trim(), &reaction)?;
                trace_lines.push(format!("[LEADER -> {} | score {score}/9 | {}] {}", node.owner, reaction.tag(), said.trim()));
                let mut dissent = None;
                let mut outcome = match reaction {
                    Reaction::Appreciation => "praised",
                    Reaction::Neutral => "accepted",
                    Reaction::AngerAndDisappointment => "redo",
                };
                if reaction == Reaction::AngerAndDisappointment {
                    agent.set_persona(&persona(&follower_card()))?;
                    let redo_usr = format!(
                        "{fol_usr}

Your leader rejected your first attempt:
"{}"
                         Your first attempt was:
{}

Fix every problem and give the corrected findings.",
                        said.trim(),
                        reply.trim()
                    );
                    reply = agent.complete(&fol_sys, &redo_usr, 128)?;
                    trace_lines.push(format!("[NODE {} | {} | REDO] {}", node.id, node.owner, reply.trim()));
                    agent.set_persona(&persona(&leader_card()))?;
                    score = leader_score(agent, &review_sys, &node.goal, reply.trim())?;
                    reaction = Reaction::from_score(score);
                    if reaction == Reaction::AngerAndDisappointment {
                        dissent = Some(format!("Leader still unsatisfied after redo (score {score}/9)"));
                        outcome = "redo_failed";
                        trace_lines.push(format!("[LEADER -> {} | score {score}/9 | STILL UNSATISFIED] recorded as dissent", node.owner));
                    } else {
                        agent.set_persona(&lead_steer(&reaction))?;
                        let said = leader_feedback(agent, &review_sys, &node.owner, &node.goal, reply.trim(), &reaction)?;
                        outcome = "redo_accepted";
                        trace_lines.push(format!("[LEADER -> {} | score {score}/9 | {}] {}", node.owner, reaction.tag(), said.trim()));
                    }
                }

                evidence_box.submit(EvidenceReport {
                    node: node.id.clone(),
                    agent: node.owner.clone(),
                    claim: reply.trim().to_string(),
                    sources: vec![format!("node:{}", node.id)],
                    confidence: f32::from(score) / 9.0,
                    dissent,
                });
                log_entries.push(ContributionLogEntry {
                    node: node.id.clone(),
                    owner: node.owner.clone(),
                    role: "follower".to_string(),
                    drivers_on: opts.emotion_on,
                    steering_on: opts.steering_on,
                    outcome: outcome.to_string(),
                    tokens: reply.split_whitespace().count(),
                });
                "completed"
            }
            Err(reason) => {
                trace_lines.push(format!("[NODE {} | BLOCKED] {reason}", node.id));
                log_entries.push(ContributionLogEntry {
                    node: node.id.clone(),
                    owner: node.owner.clone(),
                    role: "follower".to_string(),
                    drivers_on: opts.emotion_on,
                    steering_on: opts.steering_on,
                    outcome: "blocked".to_string(),
                    tokens: 0,
                });
                "blocked"
            }
        };
        let _ = outcome;
    }

    let agg = evidence_box.aggregate();
    trace_lines.push(format!(
        "[EVIDENCE] distinct_sources={} dissents={}",
        agg.distinct_sources.len(),
        agg.dissents.len()
    ));

    let lead_sys = render_role_prompt(&leader_card(), opts.emotion_on, 20);
    let mut synth_input = format!("Synthesize a concise final answer for: {task}\nEvidence:\n");
    for (nid, claim) in &agg.claims {
        synth_input.push_str(&format!("- {nid}: {claim}\n"));
    }
    if !agg.dissents.is_empty() {
        synth_input.push_str("Dissents:\n");
        for (who, d) in &agg.dissents {
            synth_input.push_str(&format!("- {who}: {d}\n"));
        }
    }
    agent.set_persona(&persona(&leader_card()))?;
    let final_answer = agent.complete(&lead_sys, &synth_input, 160)?;

    let active_before_expiry = ledger.active_rules().len();
    ledger.expire_all();
    trace_lines.push(format!(
        "[RULES] active_during_run={active_before_expiry} active_after_expiry={}",
        ledger.active_rules().len()
    ));

    let log_path = append_contribution_logs(&log_entries).ok();
    Ok(Graph1RunResult {
        mermaid,
        trace_lines,
        final_answer: final_answer.trim().to_string(),
        node_count: graph.nodes.len(),
        log_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::graph::TaskNode;
    use crate::maya::graph1::FakeAgent;

    fn one_node_graph() -> TaskGraph {
        TaskGraph::validate_and_build(
            vec![TaskNode {
                id: "n1".into(),
                goal: "Explain mergesort memory use".into(),
                deps: vec![],
                owner: "follower-1".into(),
                irreversible: false,
                idempotency_key: None,
            }],
            Claim {
                node: "root".into(),
                agent: "leader".into(),
                lease_until_ms: 1000,
                last_heartbeat_ms: 0,
            },
            6,
        )
        .expect("graph")
    }

    fn opts() -> Graph1RunOptions {
        Graph1RunOptions {
            emotion_on: true,
            steering_on: false,
            approve_irreversible: false,
            simulate_lease_expiry_first_node: false,
        }
    }

    #[test]
    fn test_reaction_thresholds_and_score_parse() {
        assert_eq!(Reaction::from_score(9), Reaction::Appreciation);
        assert_eq!(Reaction::from_score(PRAISE_AT), Reaction::Appreciation);
        assert_eq!(Reaction::from_score(6), Reaction::Neutral);
        assert_eq!(Reaction::from_score(ANGER_AT), Reaction::AngerAndDisappointment);
        assert_eq!(parse_score(" 3/9"), 3);
        assert_eq!(parse_score("Score: 8"), 8);
        assert_eq!(parse_score("no idea"), 6, "unparsable grades are neutral");
        assert_eq!(parse_score("0"), 6);
    }

    #[test]
    fn test_weak_work_gets_anger_redo_then_praise() {
        let mut fake = FakeAgent::new(vec![
            "OK", // auditor
            "mergesort uses no memory", // follower
            "2", // leader score
            "I am really disappointed. This is wrong. Fix it now.", // anger
            "mergesort needs O(n) extra memory", // redo
            "8", // re-score
            "Great fix, exactly right.", // appreciation
            "final", // synthesis
        ]);
        let res = run_graph(&mut fake, one_node_graph(), "t", &opts(), &|_| Vec::new()).expect("run");
        let trace = res.trace_lines.join("\n");
        assert!(trace.contains("ANGER + DISAPPOINTMENT"), "{trace}");
        assert!(trace.contains("REDO] mergesort needs O(n)"), "{trace}");
        assert!(trace.contains("score 8/9 | APPRECIATION"), "{trace}");
        // The redo prompt carries the leader's words and the first attempt.
        let redo_prompt = &fake.seen_prompts[4].1;
        assert!(redo_prompt.contains("really disappointed") && redo_prompt.contains("uses no memory"));
        // Synthesis sees only the corrected claim.
        let synth = &fake.seen_prompts.last().expect("synth").1;
        assert!(synth.contains("O(n) extra") && !synth.contains("uses no memory"), "{synth}");
    }

    #[test]
    fn test_failed_redo_is_recorded_as_dissent() {
        let mut fake = FakeAgent::new(vec!["OK", "bad", "1", "Furious. Redo.", "still bad", "2", "final"]);
        let res = run_graph(&mut fake, one_node_graph(), "t", &opts(), &|_| Vec::new()).expect("run");
        let trace = res.trace_lines.join("\n");
        assert!(trace.contains("STILL UNSATISFIED"), "{trace}");
        assert!(trace.contains("dissents=1"), "{trace}");
        assert!(fake.seen_prompts.last().expect("synth").1.contains("Dissents:"));
    }
}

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

fn run_graph(
    agent: &mut dyn Agent,
    mut graph: TaskGraph,
    task: &str,
    opts: &Graph1RunOptions,
    persona: &dyn Fn(&crate::maya::graph1::roles::RoleCard) -> Vec<(String, f32)>,
) -> Result<Graph1RunResult, String> {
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
                let reply = agent.complete(&fol_sys, &fol_usr, 128)?;
                let approx_tokens = reply.split_whitespace().count();
                evidence_box.submit(EvidenceReport {
                    node: node.id.clone(),
                    agent: node.owner.clone(),
                    claim: reply.trim().to_string(),
                    sources: vec![format!("node:{}", node.id)],
                    confidence: 0.85,
                    dissent: None,
                });
                trace_lines.push(format!(
                    "[NODE {} | {}] {}",
                    node.id,
                    node.owner,
                    reply.trim()
                ));
                log_entries.push(ContributionLogEntry {
                    node: node.id.clone(),
                    owner: node.owner.clone(),
                    role: "follower".to_string(),
                    drivers_on: opts.emotion_on,
                    steering_on: opts.steering_on,
                    outcome: "completed".to_string(),
                    tokens: approx_tokens,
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

//! Graph1 execution runner, trace printer, and JSONL contribution logger.

use crate::maya::bhav::BhavState;
use crate::maya::graph1::graph::{decompose_task, Claim, IrreversibleGate, TaskGraph};
use crate::maya::graph1::ledger::{EvidenceBox, EvidenceReport, RuleLedger};
use crate::maya::graph1::mood::{Mood, MoodEvent};
use crate::maya::graph1::reputation::{Leaderboard, WorkEvent};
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
}

/// Short system prompt for grading. The full Leader role prompt derails a small model's
/// one-word verdicts, so grading uses this plus the Leader's current mood.
const GRADER_SYS: &str = "You are the Leader of a small team. You check your teammates' work carefully.";

/// True when a verdict reply says the work is wrong: "YES" (it contains an error) or "Incorrect".
fn flags_error(reply: &str) -> bool {
    let r = reply.trim().trim_start_matches(|c: char| !c.is_alphabetic()).to_ascii_uppercase();
    r.starts_with("YES") || r.starts_with("INCORRECT") || r.starts_with("FALSE")
}

/// Two independent checks → score: both flag an error 2, one flags 4, none 8.
pub fn verdict_score(compare_reply: &str, direct_reply: &str) -> u8 {
    match (flags_error(compare_reply), flags_error(direct_reply)) {
        (true, true) => 2,
        (true, false) | (false, true) => 4,
        (false, false) => 8,
    }
}

/// Dual-check grading. Small models answer far better than they grade: a direct 1–9 grade
/// separated right from wrong answers at AUROC 0.59 on OLMoE and never fell to 5 or below.
/// Check 1 (solve-then-compare): the Leader answers the subtask itself, then says whether the
/// teammate contradicts it. Check 2: a direct Correct/Incorrect verdict. Probed separately they
/// catch different errors with no false alarms, so either one flagging lowers the score.
pub fn leader_score(agent: &mut dyn Agent, mood: &str, goal: &str, work: &str) -> Result<u8, String> {
    let sys = if mood.is_empty() {
        GRADER_SYS.to_string()
    } else {
        format!("{GRADER_SYS}\nYour current mood: {mood}.")
    };
    let own = agent.complete(
        &sys,
        &format!("Answer this yourself, briefly and factually, in one or two sentences:\n{goal}"),
        60,
    )?;
    let compare = agent.complete(
        &sys,
        &format!(
            "Task: {goal}\n\nReference answer (yours): {}\n\nTeammate's answer: {work}\n\n\
             Does the teammate's answer contain a factual error, or contradict the reference on a fact? \
             Reply YES or NO only.",
            own.trim()
        ),
        3,
    )?;
    let direct = agent.complete(
        &sys,
        &format!(
            "Question: {goal}\nProposed answer: {work}\n\n\
             Is the proposed answer correct? Reply with exactly one word: Correct or Incorrect."
        ),
        4,
    )?;
    Ok(verdict_score(&compare, &direct))
}

/// Leader's spoken reaction to the owner, in the tone the score earned.
fn leader_feedback(
    agent: &mut dyn Agent,
    lead_sys: &str,
    owner: &str,
    goal: &str,
    work: &str,
    reaction: &Reaction,
    mood: &str,
) -> Result<String, String> {
    let mood_line = if mood.is_empty() { String::new() } else { format!("Your current mood: {mood}.\n") };
    let ask = mood_line + &match reaction {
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
    board: &mut Leaderboard,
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
    let result = decomposed.and_then(|graph| run_graph(agent, graph, task, opts, &persona, board));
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
    board: &mut Leaderboard,
) -> Result<Graph1RunResult, String> {
    // Each agent carries a mood: events move it, it decays toward the role baseline after every
    // node, it steers the model (verified Shree vectors only) and, with emotion framing on, it is
    // described in the prompt.
    let mood_steer = |m: &Mood| if opts.steering_on { m.steer() } else { Vec::new() };
    let mood_words = |m: &Mood| if opts.emotion_on { m.describe() } else { String::new() };
    let mut leader_mood = Mood::new(&leader_card().persona.steer);
    let mut follower_moods: std::collections::HashMap<String, Mood> = std::collections::HashMap::new();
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
    let owners: Vec<String> = graph.nodes.iter().map(|n| n.owner.clone()).collect();
    for o in &owners {
        board.register(o);
    }
    let among: Vec<&str> = owners.iter().map(String::as_str).collect();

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
                let mut fol_sys = render_role_prompt(&follower_card(), opts.emotion_on, budget_pct);
                // Low-ranked agents are coached toward the user's intent before they work.
                if let Some(c) = board.coaching(&node.owner, &among, task) {
                    trace_lines.push(format!("[COACHING -> {}] {c}", node.owner));
                    fol_sys.push('\n');
                    fol_sys.push_str(&c);
                }
                let fol_usr = format!(
                    "Node '{}' (owner {}): {}\nProvide concise evidence-backed findings.",
                    node.id, node.owner, node.goal
                );
                let fmood = follower_moods
                    .entry(node.owner.clone())
                    .or_insert_with(|| Mood::new(&follower_card().persona.steer));
                agent.set_persona(&mood_steer(fmood))?;
                let mut reply = agent.complete(&fol_sys, &fol_usr, 128)?;
                trace_lines.push(format!("[NODE {} | {}] {}", node.id, node.owner, reply.trim()));

                // Grading is mood-neutral: on review-bench a 'disappointed' Leader caught 92% of
                // wrong answers but also rejected 54% of correct ones. Emotion shapes the message only.
                // Leader review: appreciation for good work, anger and disappointment plus one
                // redo for weak work. The follower is never steered toward fear under pressure.
                let review_sys = render_role_prompt(&leader_card(), opts.emotion_on, budget_pct);
                agent.set_persona(&mood_steer(&leader_mood))?;
                let mut score = leader_score(agent, "", &node.goal, reply.trim())?;
                let mut reaction = Reaction::from_score(score);
                board.record(
                    &node.owner,
                    match reaction {
                        Reaction::Appreciation => WorkEvent::Praised,
                        Reaction::Neutral => WorkEvent::Accepted,
                        Reaction::AngerAndDisappointment => WorkEvent::Rejected,
                    },
                );
                match reaction {
                    Reaction::Appreciation => {
                        leader_mood.appraise(MoodEvent::GavePraise);
                        fmood.appraise(MoodEvent::Praised);
                    }
                    Reaction::AngerAndDisappointment => {
                        leader_mood.appraise(MoodEvent::GaveRejection);
                        fmood.appraise(MoodEvent::Rejected);
                    }
                    Reaction::Neutral => {}
                }
                trace_lines.push(format!("[MOOD leader] {} ({})", leader_mood.levels_text(), leader_mood.describe()));
                agent.set_persona(&mood_steer(&leader_mood))?;
                let said = leader_feedback(
                    agent, &review_sys, &node.owner, &node.goal, reply.trim(), &reaction, &mood_words(&leader_mood),
                )?;
                trace_lines.push(format!("[LEADER -> {} | score {score}/9 | {}] {}", node.owner, reaction.tag(), said.trim()));
                let mut dissent = None;
                let mut outcome = match reaction {
                    Reaction::Appreciation => "praised",
                    Reaction::Neutral => "accepted",
                    Reaction::AngerAndDisappointment => "redo",
                };
                if reaction == Reaction::AngerAndDisappointment {
                    trace_lines.push(format!("[MOOD {}] {} ({})", node.owner, fmood.levels_text(), fmood.describe()));
                    agent.set_persona(&mood_steer(fmood))?;
                    let mood_line = if opts.emotion_on {
                        format!("\n\nYour current mood: {}.", fmood.describe())
                    } else {
                        String::new()
                    };
                    let redo_usr = format!(
                        "{fol_usr}\n\nYour leader rejected your first attempt:\n\"{}\"\n\
                         Your first attempt was:\n{}\n\nFix every problem and give the corrected findings.{mood_line}",
                        said.trim(),
                        reply.trim()
                    );
                    reply = agent.complete(&fol_sys, &redo_usr, 128)?;
                    trace_lines.push(format!("[NODE {} | {} | REDO] {}", node.id, node.owner, reply.trim()));
                    agent.set_persona(&mood_steer(&leader_mood))?;
                    score = leader_score(agent, "", &node.goal, reply.trim())?;
                    reaction = Reaction::from_score(score);
                    if reaction == Reaction::AngerAndDisappointment {
                        leader_mood.appraise(MoodEvent::RedoFailed);
                        board.record(&node.owner, WorkEvent::RedoFailed);
                        dissent = Some(format!("Leader still unsatisfied after redo (score {score}/9)"));
                        outcome = "redo_failed";
                        trace_lines.push(format!("[LEADER -> {} | score {score}/9 | STILL UNSATISFIED] recorded as dissent", node.owner));
                    } else {
                        fmood.appraise(MoodEvent::RedoAccepted);
                        board.record(&node.owner, WorkEvent::RedoAccepted);
                        if reaction == Reaction::Appreciation {
                            leader_mood.appraise(MoodEvent::GavePraise);
                        }
                        agent.set_persona(&mood_steer(&leader_mood))?;
                        let said = leader_feedback(
                            agent, &review_sys, &node.owner, &node.goal, reply.trim(), &reaction, &mood_words(&leader_mood),
                        )?;
                        outcome = "redo_accepted";
                        trace_lines.push(format!("[LEADER -> {} | score {score}/9 | {}] {}", node.owner, reaction.tag(), said.trim()));
                    }
                    trace_lines.push(format!("[MOOD leader] {} ({})", leader_mood.levels_text(), leader_mood.describe()));
                }
                // Homeostasis: moods drift back toward each role's temperament between nodes.
                leader_mood.decay();
                fmood.decay();
                board.finish_task(&node.owner);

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
    agent.set_persona(&mood_steer(&leader_mood))?;
    let final_answer = agent.complete(&lead_sys, &synth_input, 160)?;

    let active_before_expiry = ledger.active_rules().len();
    ledger.expire_all();
    trace_lines.push(format!(
        "[RULES] active_during_run={active_before_expiry} active_after_expiry={}",
        ledger.active_rules().len()
    ));

    trace_lines.push(format!("[LEADERBOARD]\n{}", board.table()));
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
        assert_eq!(verdict_score("YES, the", "Incorrect."), 2);
        assert_eq!(verdict_score(" yes", "Correct"), 4);
        assert_eq!(verdict_score("NO, the", "Incorrect"), 4);
        assert_eq!(verdict_score("**NO**", "Correct"), 8);
        assert_eq!(verdict_score("maybe", "unsure"), 8, "unparsable verdicts never flag on their own");
        assert!(Reaction::from_score(4) == Reaction::AngerAndDisappointment);
    }

    #[test]
    fn test_weak_work_gets_anger_redo_then_praise() {
        let mut fake = FakeAgent::new(vec![
            "OK", // auditor
            "mergesort uses no memory", // follower
            "it needs O(n) extra memory", // leader's own answer
            "YES", // compare: contradiction found
            "Incorrect", // direct check -> score 2
            "I am really disappointed. This is wrong. Fix it now.", // anger
            "mergesort needs O(n) extra memory", // redo
            "it needs O(n) extra memory", // leader's own answer
            "NO", // compare: agrees
            "Correct", // direct check -> score 8
            "Great fix, exactly right.", // appreciation
            "final", // synthesis
        ]);
        let mut board = Leaderboard::default();
        let res = run_graph(&mut fake, one_node_graph(), "t", &opts(), &|_| Vec::new(), &mut board).expect("run");
        let trace = res.trace_lines.join("\n");
        // Rejected (−2) then redo accepted (+1).
        assert_eq!(board.points("follower-1"), -1.0);
        assert!(trace.contains("[LEADERBOARD]"), "{trace}");
        assert!(trace.contains("ANGER + DISAPPOINTMENT"), "{trace}");
        assert!(trace.contains("REDO] mergesort needs O(n)"), "{trace}");
        assert!(trace.contains("score 8/9 | APPRECIATION"), "{trace}");
        assert!(trace.contains("score 2/9 | ANGER + DISAPPOINTMENT"), "{trace}");
        // The redo prompt carries the leader's words and the first attempt.
        let redo_prompt = &fake.seen_prompts[6].1;
        assert!(redo_prompt.contains("really disappointed") && redo_prompt.contains("uses no memory"));
        // Synthesis sees only the corrected claim.
        let synth = &fake.seen_prompts.last().expect("synth").1;
        assert!(synth.contains("O(n) extra") && !synth.contains("uses no memory"), "{synth}");
    }

    #[test]
    fn test_failed_redo_is_recorded_as_dissent() {
        let mut fake = FakeAgent::new(vec!["OK", "bad", "ref", "YES", "Incorrect", "Furious. Redo.", "still bad", "ref", "YES", "Correct", "final"]);
        let mut board = Leaderboard::default();
        let res = run_graph(&mut fake, one_node_graph(), "t", &opts(), &|_| Vec::new(), &mut board).expect("run");
        let trace = res.trace_lines.join("\n");
        assert_eq!(board.points("follower-1"), -4.0, "rejected and redo failed");
        assert!(trace.contains("STILL UNSATISFIED"), "{trace}");
        assert!(trace.contains("dissents=1"), "{trace}");
        assert!(fake.seen_prompts.last().expect("synth").1.contains("Dissents:"));
    }
}

//! Neel: the office agent team's affective graph. It is derived from what the agents already
//! produce (praise, rejections, missed intent, false alarms) and never from an employee's own
//! emotions: Bhav stays on each person's laptop (B-5).

use crate::maya::graph1::reputation::Leaderboard;
use serde::Serialize;

#[derive(Debug, Serialize, PartialEq)]
pub struct NeelNode {
    /// "<employee>/<agent>", e.g. "ravi/coder-1": each employee's digital-twin agents.
    pub id: String,
    pub owner: String,
    pub standing: f32,
    pub tasks: u32,
    pub praised: u32,
    pub rejected: u32,
    pub missed_intent: u32,
    pub false_alarms: u32,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct NeelEdge {
    /// The owner's Leader reviews each of their agents.
    pub from: String,
    pub to: String,
    pub interactions: u32,
    /// -1 (only rejections) .. 1 (only praise).
    pub tone: f32,
    /// 0..1: share of reviews that went wrong (rejected, missed intent, false alarm).
    pub friction: f32,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ConflictBranch {
    pub agent: String,
    pub cause: &'static str,
    pub friction: f32,
}

#[derive(Debug, Default, Serialize, PartialEq)]
pub struct NeelGraph {
    pub nodes: Vec<NeelNode>,
    pub edges: Vec<NeelEdge>,
    pub conflicts: Vec<ConflictBranch>,
}

const CONFLICT_AT: f32 = 0.5;

/// Builds the org graph from each employee's leaderboard.
pub fn build(boards: &[(String, Leaderboard)]) -> NeelGraph {
    let mut g = NeelGraph::default();
    for (owner, board) in boards {
        let leader = format!("{owner}/leader");
        for a in board.ranked() {
            let id = format!("{owner}/{}", a.name);
            let bad = a.rejected + a.missed_intent + a.false_alarms;
            let interactions = a.praised + bad;
            let (tone, friction) = if interactions == 0 {
                (0.0, 0.0)
            } else {
                let n = interactions as f32;
                ((a.praised as f32 - bad as f32) / n, bad as f32 / n)
            };
            if interactions >= 2 && friction >= CONFLICT_AT {
                let cause = if a.false_alarms >= a.rejected.max(a.missed_intent) {
                    "false_alarms"
                } else if a.missed_intent >= a.rejected {
                    "intent_mismatch"
                } else {
                    "repeated_rejection"
                };
                g.conflicts.push(ConflictBranch { agent: id.clone(), cause, friction });
            }
            g.edges.push(NeelEdge { from: leader.clone(), to: id.clone(), interactions, tone, friction });
            g.nodes.push(NeelNode {
                id,
                owner: owner.clone(),
                standing: a.points,
                tasks: a.tasks,
                praised: a.praised,
                rejected: a.rejected,
                missed_intent: a.missed_intent,
                false_alarms: a.false_alarms,
            });
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::reputation::WorkEvent;

    #[test]
    fn test_tone_friction_and_conflicts() {
        let mut b = Leaderboard::default();
        b.record("coder-1", WorkEvent::Praised);
        b.record("coder-1", WorkEvent::Praised);
        for _ in 0..3 {
            b.record("inspector", WorkEvent::FalseAlarm);
        }
        b.record("inspector", WorkEvent::BugConfirmed);
        let g = build(&[("ravi".into(), b)]);
        let coder = g.edges.iter().find(|e| e.to == "ravi/coder-1").unwrap();
        assert_eq!((coder.tone, coder.friction), (1.0, 0.0));
        let insp = g.edges.iter().find(|e| e.to == "ravi/inspector").unwrap();
        assert_eq!((insp.tone, insp.friction), (-1.0, 1.0));
        assert_eq!(g.conflicts.len(), 1);
        assert_eq!((g.conflicts[0].agent.as_str(), g.conflicts[0].cause), ("ravi/inspector", "false_alarms"));
        assert!(g.nodes.iter().all(|n| n.owner == "ravi"));
    }
}

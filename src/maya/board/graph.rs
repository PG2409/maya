//! TaskGraph DAG decomposition, cycle rejection, lease claims, and irreversible idempotency (`G-1..G-3`).

use crate::maya::board::{Role, TaskStatus, Thinking};
use crate::maya::graph1::roles::{leader_card, render_role_prompt};
use crate::maya::graph1::Agent;
use serde::Deserialize;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub node: String,
    pub agent: String,
    pub lease_until_ms: u64,
    pub last_heartbeat_ms: u64,
}

impl Claim {
    pub fn is_expired(&self, now_ms: u64) -> bool {
        now_ms > self.lease_until_ms
    }

    pub fn heartbeat(&mut self, now_ms: u64, lease_duration_ms: u64) {
        self.last_heartbeat_ms = now_ms;
        self.lease_until_ms = now_ms.saturating_add(lease_duration_ms);
    }

    pub fn reassign(&mut self, new_agent: impl Into<String>, now_ms: u64, lease_duration_ms: u64) {
        self.agent = new_agent.into();
        self.heartbeat(now_ms, lease_duration_ms);
    }
}

/// What a step should do when its preferred online place cannot be reached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
pub enum OfflinePolicy {
    #[default]
    RunLocal,
    QueueUntilOnline,
    DegradeWithNotice,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(default)]
pub struct TaskNode {
    pub id: String,
    pub goal: String,
    pub deps: Vec<String>,
    pub owner: String,
    pub irreversible: bool,
    pub idempotency_key: Option<[u8; 16]>,
    /// The kind of agent that does this step; decides what it may read.
    pub role: Option<Role>,
    pub status: TaskStatus,
    pub step_budget: u32,
    pub planned: Thinking,
    pub actual: Option<Thinking>,
    /// The context nodes its last run was given.
    pub read: Vec<String>,
    /// Behavior when an online model is unavailable. Defaults to `RunLocal` for old boards.
    #[serde(default)]
    pub offline: OfflinePolicy,
    /// What a model must be able to do to take this step (see, watch, hear...). Nothing, in old boards.
    #[serde(default)]
    pub need: crate::maya::models::ModelCapability,
}

#[derive(Clone, Debug)]
pub struct TaskGraph {
    pub nodes: Vec<TaskNode>,
    pub leader: Claim,
    pub topo_order: Vec<usize>,
}

impl TaskGraph {
    /// Validates uniqueness, dependency existence, node cap, and acyclicity (Kahn's algorithm).
    pub fn validate_and_build(
        nodes: Vec<TaskNode>,
        leader: Claim,
        max_nodes: usize,
    ) -> Result<Self, String> {
        if nodes.is_empty() {
            return Err("TaskGraph must contain at least 1 node".into());
        }
        if nodes.len() > max_nodes {
            return Err(format!(
                "TaskGraph has {} nodes, exceeding cap {max_nodes}",
                nodes.len()
            ));
        }

        let mut id_to_idx = HashMap::with_capacity(nodes.len());
        for (idx, n) in nodes.iter().enumerate() {
            if n.id.trim().is_empty() {
                return Err("TaskNode id must not be empty".into());
            }
            if id_to_idx.insert(n.id.clone(), idx).is_some() {
                return Err(format!("Duplicate TaskNode id '{}'", n.id));
            }
        }

        let mut indegree = vec![0usize; nodes.len()];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (idx, n) in nodes.iter().enumerate() {
            for dep in &n.deps {
                let &dep_idx = id_to_idx
                    .get(dep)
                    .ok_or_else(|| format!("Unknown dependency '{dep}' in node '{}'", n.id))?;
                adj[dep_idx].push(idx);
                indegree[idx] += 1;
            }
        }

        let mut q = VecDeque::new();
        for (idx, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                q.push_back(idx);
            }
        }

        let mut topo_order = Vec::with_capacity(nodes.len());
        while let Some(u) = q.pop_front() {
            topo_order.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    q.push_back(v);
                }
            }
        }

        if topo_order.len() != nodes.len() {
            return Err("TaskGraph contains a dependency cycle".into());
        }

        Ok(Self {
            nodes,
            leader,
            topo_order,
        })
    }

    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart TD\n");
        for n in &self.nodes {
            let safe_goal = n.goal.replace('"', "'");
            let tag = if n.irreversible { " [IRREV]" } else { "" };
            out.push_str(&format!(
                "  {}[\"{}: {}{} ({})\"]\n",
                n.id, n.id, safe_goal, tag, n.owner
            ));
        }
        for n in &self.nodes {
            for dep in &n.deps {
                out.push_str(&format!("  {dep} --> {}\n", n.id));
            }
        }
        out
    }
}

/// Enforces G-3: irreversible nodes execute at most once per idempotency key and only with approval.
#[derive(Default, Debug)]
pub struct IrreversibleGate {
    executed: HashSet<[u8; 16]>,
}

impl IrreversibleGate {
    pub fn authorize_and_mark(&mut self, node: &TaskNode, approved: bool) -> Result<(), String> {
        if !node.irreversible {
            return Ok(());
        }
        if !approved {
            return Err(format!(
                "Irreversible node '{}' refused: --approve not provided (G-3)",
                node.id
            ));
        }
        let key = node.idempotency_key.ok_or_else(|| {
            format!(
                "Irreversible node '{}' missing idempotency_key",
                node.id
            )
        })?;
        if !self.executed.insert(key) {
            return Err(format!(
                "Irreversible node '{}' refused: idempotency_key already executed",
                node.id
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct RawGraphJson {
    nodes: Vec<RawNodeJson>,
}

#[derive(Deserialize)]
struct RawNodeJson {
    id: String,
    goal: String,
    #[serde(default)]
    deps: Vec<String>,
    #[serde(default)]
    irreversible: bool,
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end >= start {
        Some(&raw[start..=end])
    } else {
        None
    }
}

fn make_idempotency_key(node_id: &str, goal: &str) -> [u8; 16] {
    let mut key = [0u8; 16];
    for (i, b) in node_id
        .as_bytes()
        .iter()
        .chain(goal.as_bytes().iter())
        .enumerate()
    {
        key[i % 16] ^= b.wrapping_add((i as u8).wrapping_mul(31));
    }
    key
}

fn parse_graph_response(
    raw: &str,
    max_nodes: usize,
) -> Result<TaskGraph, String> {
    let json_str = extract_json_object(raw)
        .ok_or_else(|| "No JSON object found in planner response".to_string())?;
    let parsed: RawGraphJson =
        serde_json::from_str(json_str).map_err(|e| format!("Invalid planner JSON: {e}"))?;
    let nodes: Vec<TaskNode> = parsed
        .nodes
        .into_iter()
        .enumerate()
        .map(|(idx, r)| {
            let idempotency_key = if r.irreversible {
                Some(make_idempotency_key(&r.id, &r.goal))
            } else {
                None
            };
            TaskNode {
                id: r.id,
                goal: r.goal,
                deps: r.deps,
                owner: format!("follower-{}", idx + 1),
                irreversible: r.irreversible,
                idempotency_key,
                ..Default::default()
            }
        })
        .collect();
    let leader = Claim {
        node: "__leader__".to_string(),
        agent: "leader".to_string(),
        lease_until_ms: 5_000,
        last_heartbeat_ms: 0,
    };
    TaskGraph::validate_and_build(nodes, leader, max_nodes)
}

/// Decomposes a user task into a validated `TaskGraph` of at most 6 nodes.
pub fn decompose_task(
    agent: &mut dyn Agent,
    task: &str,
    emotion_on: bool,
) -> Result<TaskGraph, String> {
    let max_nodes = 6;

    let system = render_role_prompt(&leader_card(), emotion_on, 100);
    let user_prompt = format!(
        "Decompose this task into at most {max_nodes} DAG subtasks. \
         Respond ONLY with JSON: {{\"nodes\":[{{\"id\":\"n1\",\"goal\":\"...\",\"deps\":[],\"irreversible\":false}}]}}.\n\
         Task: {task}"
    );

    let first = agent.complete(&system, &user_prompt, 256)?;
    if let Ok(g) = parse_graph_response(&first, max_nodes) {
        return Ok(g);
    }

    let retry_prompt = format!(
        "Previous output was not valid DAG JSON with <= {max_nodes} nodes. \
         Return ONLY valid JSON {{\"nodes\":[{{\"id\":\"n1\",\"goal\":\"...\",\"deps\":[],\"irreversible\":false}}]}} for: {task}"
    );
    let second = agent.complete(&system, &retry_prompt, 256)?;
    if let Ok(g) = parse_graph_response(&second, max_nodes) {
        return Ok(g);
    }

    // Fallback to a safe single-node graph.
    let fallback = TaskNode {
        id: "n1".to_string(),
        goal: task.to_string(),
        deps: Vec::new(),
        owner: "follower-1".to_string(),
        irreversible: false,
        idempotency_key: None,
        ..Default::default()
    };
    let leader = Claim {
        node: "__leader__".to_string(),
        agent: "leader".to_string(),
        lease_until_ms: 5_000,
        last_heartbeat_ms: 0,
    };
    TaskGraph::validate_and_build(vec![fallback], leader, max_nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    #[test]
    fn test_old_task_node_defaults_to_run_local() {
        let old: TaskNode = serde_json::from_str(r#"{"id":"w","goal":"hi"}"#).unwrap();
        assert_eq!(old.offline, OfflinePolicy::RunLocal);
    }

    #[test]
    fn test_cycle_rejection() {
        let nodes = vec![
            TaskNode {
                id: "n1".into(),
                goal: "a".into(),
                deps: vec!["n2".into()],
                owner: "follower-1".into(),
                irreversible: false,
                idempotency_key: None,
                ..Default::default()
            },
            TaskNode {
                id: "n2".into(),
                goal: "b".into(),
                deps: vec!["n1".into()],
                owner: "follower-2".into(),
                irreversible: false,
                idempotency_key: None,
                ..Default::default()
            },
        ];
        let leader = Claim {
            node: "__leader__".into(),
            agent: "leader".into(),
            lease_until_ms: 5000,
            last_heartbeat_ms: 0,
        };
        let err = TaskGraph::validate_and_build(nodes, leader, 6).expect_err("cycle must fail");
        assert!(err.contains("cycle"));
    }

    #[test]
    fn test_lease_expiry_reassignment() {
        let mut claim = Claim {
            node: "n1".into(),
            agent: "follower-1".into(),
            lease_until_ms: 1000,
            last_heartbeat_ms: 0,
        };
        assert!(!claim.is_expired(1000));
        assert!(claim.is_expired(1001));
        claim.reassign("follower-2", 1001, 2000);
        assert_eq!(claim.agent, "follower-2");
        assert!(!claim.is_expired(2500));
    }

    #[test]
    fn test_irreversible_double_execution_and_approval_refused() {
        let node = TaskNode {
            id: "n1".into(),
            goal: "delete temp".into(),
            deps: vec![],
            owner: "follower-1".into(),
            irreversible: true,
            idempotency_key: Some([7u8; 16]),
            ..Default::default()
        };
        let mut gate = IrreversibleGate::default();
        assert!(gate.authorize_and_mark(&node, false).is_err());
        assert!(gate.authorize_and_mark(&node, true).is_ok());
        assert!(gate.authorize_and_mark(&node, true).is_err());
    }

    #[test]
    fn test_bad_json_fallback_single_node() {
        let mut fake = FakeAgent::new(vec!["not json at all", "still broken"]);
        let g = decompose_task(&mut fake, "Summarize quicksort", false)
            .expect("fallback single-node graph");
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].id, "n1");
        assert_eq!(g.nodes[0].goal, "Summarize quicksort");
    }

}

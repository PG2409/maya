//! The board: one typed Task & Context Graph per goal. It is only ever changed by applying events,
//! so replaying a goal's event file rebuilds it exactly.

pub mod extract;
pub mod graph;
pub mod run;
pub mod store;
pub mod system2;

use crate::maya::graph1::graph::{TaskGraph, TaskNode};
use crate::maya::tools::{Decision, Tool};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    Leader,
    #[default]
    Coder,
    Auditor,
    Doctor,
    Researcher,
    Desktop,
    Doc,
    /// Finds and reads files.
    Retriever,
    /// Sends or saves the finished result, after the user's OK.
    Action,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskStatus {
    #[default]
    Pending,
    Running,
    Verified,
    Failed,
    Stale,
}

/// Where a step's model call runs. Its tools always run at home.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Thinking {
    #[default]
    None,
    ThisComputer { model: String },
    /// A model server (Ollama, LM Studio) on this computer.
    LocalServer { id: String, model: String },
    MyServer { id: String, model: String },
    Online { provider: String, model: String },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextKind {
    Symbol,
    DocSection,
    Decision,
    Taste,
    #[default]
    ToolOutput,
    Review,
    Reasoning,
    Mood,
}

/// A compact, never-edited artifact. A change is a new node that supersedes it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextNode {
    pub id: String,
    pub kind: ContextKind,
    pub source: String,
    pub hash: String,
    pub tokens: usize,
    pub confidential: bool,
    pub version: u32,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Policy {
    TokenCap(usize),
    SpendCapCents(u32),
    AllowedProviders(Vec<String>),
    ConfidentialProviders(Vec<String>),
    NeedsApproval(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyNode {
    pub id: String,
    pub policy: Policy,
}

/// `DEPENDS_ON` is not here: `TaskNode::deps` already holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EdgeKind {
    /// task → context
    RequiresContext,
    /// task → policy
    ConstrainedBy,
    /// context → task
    ProducedBy,
    /// new context → old context
    Supersedes,
    /// review → context
    Reviews,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    pub kind: EdgeKind,
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalNode {
    pub id: String,
    pub text: String,
    pub space: String,
    pub user_id: String,
    pub unix_time: u64,
}

/// One agent at work on one step: for whom, as what, with which tools and until when.
/// shortcut: a plain record, sign it when workers run outside Maya.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerNode {
    pub agent_id: String,
    /// Random, so it can't be guessed from the step or the order. Empty in old boards.
    #[serde(default)]
    pub id: String,
    pub owner_user_id: String,
    pub workspace_kind: String,
    pub role: Role,
    pub task: String,
    pub allow: Vec<Tool>,
    /// Tools that need the user's OK each time.
    pub ask: Vec<Tool>,
    /// Unix time.
    pub expires_at: u64,
}

/// The worker id of what the user did themselves.
pub const YOU: &str = "you";

/// One use of a tool and what became of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Action {
    pub worker: String,
    pub task: String,
    pub tool: Tool,
    pub target: String,
    pub decision: Decision,
    /// Names exactly what was asked for, so an OK never counts for something else.
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Goal(GoalNode),
    Task(TaskNode),
    Context(ContextNode),
    Policy(PolicyNode),
    Edge(Edge),
    Status { task: String, from: TaskStatus, to: TaskStatus },
    Placed { task: String, actual: Thinking, #[serde(default)] read: Vec<String> },
    Rejected { task: String, reason: String },
    Worker(WorkerNode),
    Action(Action),
    /// A password or key was about to leave in this step: a distinct find, counted for the whole goal.
    SecretFound { task: String, hash: String },
    /// The person pressed Continue: the count starts at zero.
    SecretCleared,
    /// A step waits for the person to see the redacted text and say Send Redacted or Cancel.
    Held { task: String, preview: String, key: String, to: String, kinds: Vec<String> },
    HeldAnswer { task: String, key: String, accepted: bool },
    /// The step went on, or ended: nothing is held for it any more.
    HeldDone { task: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub seq: u64,
    pub unix_time: u64,
    pub event: Event,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Board {
    pub goal: Option<GoalNode>,
    pub tasks: BTreeMap<String, TaskNode>,
    pub contexts: BTreeMap<String, ContextNode>,
    pub policies: BTreeMap<String, PolicyNode>,
    pub edges: Vec<Edge>,
    pub workers: BTreeMap<String, WorkerNode>,
    /// With the time of each.
    pub actions: Vec<(u64, Action)>,
    /// Distinct finds of a password or key since the last Continue.
    pub secret_finds: Vec<String>,
    /// Steps that wait for the person's answer about a redacted text.
    pub held: BTreeMap<String, Held>,
    pub next_seq: u64,
}

/// What the person is shown before a step's text goes out with a password or key hidden.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub preview: String,
    pub key: String,
    pub to: String,
    pub kinds: Vec<String>,
    /// `None` until the person answers.
    pub answer: Option<bool>,
}

impl Board {
    /// Applies one event, or says why it can't be true of this board.
    pub fn apply(&mut self, r: &Record) -> Result<(), String> {
        if r.seq != self.next_seq {
            return Err(format!("event {} arrived where {} was expected", r.seq, self.next_seq));
        }
        match &r.event {
            Event::Goal(g) => {
                if self.goal.is_some() {
                    return Err("this board already has a goal".into());
                }
                self.goal = Some(g.clone());
            }
            Event::Task(t) => {
                if let Some(dep) = t.deps.iter().find(|d| !self.tasks.contains_key(*d)) {
                    return Err(format!("step '{}' depends on the unknown step '{dep}'", t.id));
                }
                insert_new(&mut self.tasks, &t.id, t.clone())?;
            }
            Event::Context(c) => insert_new(&mut self.contexts, &c.id, c.clone())?,
            Event::Policy(p) => insert_new(&mut self.policies, &p.id, p.clone())?,
            Event::Edge(e) => {
                self.check_edge(e)?;
                self.edges.push(e.clone());
            }
            Event::Status { task, from, to } => {
                let t = self.tasks.get_mut(task).ok_or_else(|| format!("no step '{task}'"))?;
                // Compare-and-set: two agents can't both claim a step.
                if t.status != *from {
                    return Err(format!("step '{task}' is {:?}, not {from:?}", t.status));
                }
                t.status = *to;
            }
            Event::Placed { task, actual, read } => {
                let t = self.tasks.get_mut(task).ok_or_else(|| format!("no step '{task}'"))?;
                t.actual = Some(actual.clone());
                t.read.clone_from(read);
            }
            Event::Rejected { task, .. } => {
                if !self.tasks.contains_key(task) {
                    return Err(format!("no step '{task}'"));
                }
            }
            Event::Worker(w) => {
                if !self.tasks.contains_key(&w.task) {
                    return Err(format!("no step '{}'", w.task));
                }
                insert_new(&mut self.workers, &w.agent_id, w.clone())?;
            }
            Event::Action(a) => {
                if !self.tasks.contains_key(&a.task) || (a.worker != YOU && !self.workers.contains_key(&a.worker)) {
                    return Err(format!("nobody called '{}' works on '{}'", a.worker, a.task));
                }
                self.actions.push((r.unix_time, a.clone()));
            }
            Event::SecretFound { task, hash } => {
                if !self.tasks.contains_key(task) {
                    return Err(format!("no step '{task}'"));
                }
                if !self.secret_finds.contains(hash) {
                    self.secret_finds.push(hash.clone());
                }
            }
            Event::SecretCleared => self.secret_finds.clear(),
            Event::Held { task, preview, key, to, kinds } => {
                if !self.tasks.contains_key(task) {
                    return Err(format!("no step '{task}'"));
                }
                self.held.insert(task.clone(), Held { preview: preview.clone(), key: key.clone(), to: to.clone(), kinds: kinds.clone(), answer: None });
            }
            Event::HeldAnswer { task, key, accepted } => match self.held.get_mut(task) {
                Some(h) if h.key == *key => h.answer = Some(*accepted),
                _ => return Err(format!("nothing is held for '{task}' with that key")),
            },
            Event::HeldDone { task } => {
                self.held.remove(task);
            }
        }
        self.next_seq += 1;
        Ok(())
    }

    fn check_edge(&self, e: &Edge) -> Result<(), String> {
        let (task, ctx) = (|id: &str| self.tasks.contains_key(id), |id: &str| self.contexts.contains_key(id));
        let ok = match e.kind {
            EdgeKind::RequiresContext => task(&e.from) && ctx(&e.to),
            EdgeKind::ConstrainedBy => task(&e.from) && self.policies.contains_key(&e.to),
            EdgeKind::ProducedBy => ctx(&e.from) && task(&e.to),
            EdgeKind::Supersedes | EdgeKind::Reviews => ctx(&e.from) && ctx(&e.to) && e.from != e.to,
        };
        if !ok {
            return Err(format!("edge {:?} {} → {} points at something that isn't there", e.kind, e.from, e.to));
        }
        if e.kind == EdgeKind::Supersedes
            && self.edges.iter().any(|x| x.kind == EdgeKind::Supersedes && (x.to == e.to || x.from == e.from))
        {
            return Err(format!("'{}' already has a newer version", e.to));
        }
        Ok(())
    }

    /// The latest version of a context node.
    pub fn newest(&self, context_id: &str) -> Option<&ContextNode> {
        let mut id = context_id;
        // Bounded by the node count, so a damaged file can't loop.
        for _ in 0..self.contexts.len() {
            match self.edges.iter().find(|e| e.kind == EdgeKind::Supersedes && e.to == id) {
                Some(e) => id = &e.from,
                None => break,
            }
        }
        self.contexts.get(id)
    }

    /// The task steps as a validated dependency graph.
    pub fn task_graph(&self, max_nodes: usize) -> Result<TaskGraph, String> {
        let leader = crate::maya::graph1::graph::Claim {
            node: "__leader__".into(),
            agent: "leader".into(),
            lease_until_ms: 0,
            last_heartbeat_ms: 0,
        };
        TaskGraph::validate_and_build(self.tasks.values().cloned().collect(), leader, max_nodes)
    }
}

fn insert_new<T>(map: &mut BTreeMap<String, T>, id: &str, value: T) -> Result<(), String> {
    if id.is_empty() || map.contains_key(id) {
        return Err(format!("'{id}' is empty or already used"));
    }
    map.insert(id.to_string(), value);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn task(id: &str, deps: &[&str]) -> Event {
        Event::Task(TaskNode {
            id: id.into(),
            goal: format!("do {id}"),
            deps: deps.iter().map(|s| (*s).to_string()).collect(),
            ..Default::default()
        })
    }

    pub(crate) fn ctx(id: &str, kind: ContextKind, text: &str) -> Event {
        Event::Context(ContextNode {
            id: id.into(),
            kind,
            tokens: text.len() / 4 + 1,
            version: 1,
            text: text.into(),
            ..Default::default()
        })
    }

    pub(crate) fn edge(kind: EdgeKind, from: &str, to: &str) -> Event {
        Event::Edge(Edge { kind, from: from.into(), to: to.into() })
    }

    pub(crate) fn board(events: Vec<Event>) -> Board {
        let mut b = Board::default();
        for event in events {
            let seq = b.next_seq;
            b.apply(&Record { seq, unix_time: 0, event }).unwrap();
        }
        b
    }

    #[test]
    fn test_only_one_claim_wins() {
        let mut b = board(vec![task("t1", &[])]);
        let claim = Event::Status { task: "t1".into(), from: TaskStatus::Pending, to: TaskStatus::Running };
        let apply = |b: &mut Board, event: Event| {
            let seq = b.next_seq;
            b.apply(&Record { seq, unix_time: 0, event })
        };
        assert!(apply(&mut b, claim.clone()).is_ok());
        assert!(apply(&mut b, claim).is_err());
        assert_eq!(b.tasks["t1"].status, TaskStatus::Running);
    }

    #[test]
    fn test_newest_follows_versions() {
        let b = board(vec![
            ctx("v1", ContextKind::Symbol, "a"),
            ctx("v2", ContextKind::Symbol, "b"),
            ctx("v3", ContextKind::Symbol, "c"),
            edge(EdgeKind::Supersedes, "v2", "v1"),
            edge(EdgeKind::Supersedes, "v3", "v2"),
        ]);
        assert_eq!(b.newest("v1").unwrap().id, "v3");
        assert_eq!(b.contexts.len(), 3, "old versions are kept");
    }
}

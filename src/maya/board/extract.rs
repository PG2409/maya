//! The minimal subgraph for one step, chosen by code alone, and the envelope that carries it.

use super::{Board, ContextKind, ContextNode, EdgeKind, Policy, Role, TaskStatus, Thinking};
use crate::maya::scrub;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtractError {
    UnknownTask,
    TooBig { need: usize, budget: usize },
    Blocked { node: String },
}

impl std::fmt::Display for ExtractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownTask => write!(f, "that step doesn't exist"),
            Self::TooBig { need, budget } => write!(f, "this step needs {need} tokens but only {budget} fit"),
            Self::Blocked { node } => write!(f, "'{node}' is confidential and this provider isn't approved for it"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub task: String,
    pub objective: String,
    pub nodes: Vec<ContextNode>,
    pub constraints: Vec<String>,
    /// Context nodes this step was not given.
    pub left_out: usize,
}

/// The role's lens: which kinds of context it may ever read.
pub fn may_see(role: Role, kind: ContextKind) -> bool {
    use ContextKind as K;
    match role {
        Role::Leader => matches!(kind, K::Decision | K::ToolOutput | K::Review | K::Taste | K::Mood),
        Role::Coder => matches!(kind, K::Symbol | K::ToolOutput | K::Review | K::Reasoning | K::Mood),
        // Never the worker's reasoning: the check must be independent.
        Role::Auditor => matches!(kind, K::Symbol | K::DocSection | K::ToolOutput),
        // Reviews of their own work, so they can revise it.
        // Taste (a learning plan) and moods (a shared office goal) never go to a model elsewhere.
        Role::Researcher => matches!(kind, K::DocSection | K::ToolOutput | K::Review | K::Taste),
        Role::Doc => matches!(kind, K::DocSection | K::ToolOutput | K::Review | K::Mood),
        Role::Desktop | Role::Retriever => matches!(kind, K::ToolOutput),
        Role::Doctor | Role::Action => false,
    }
}

fn stays_home(to: &Thinking) -> bool {
    matches!(to, Thinking::None | Thinking::ThisComputer { .. } | Thinking::LocalServer { .. })
}

/// Confidential nodes leave only to a provider the step's policy names for them.
fn may_receive(b: &Board, task_id: &str, to: &Thinking, node: &ContextNode) -> bool {
    let provider = match to {
        Thinking::None | Thinking::ThisComputer { .. } | Thinking::LocalServer { .. } => return true,
        Thinking::MyServer { id, .. } => id,
        Thinking::Online { provider, .. } => provider,
    };
    !node.confidential
        || policies(b, task_id).any(|p| matches!(p, Policy::ConfidentialProviders(ok) if ok.contains(provider)))
}

fn policies<'a>(b: &'a Board, task_id: &'a str) -> impl Iterator<Item = &'a Policy> {
    b.edges
        .iter()
        .filter(move |e| e.kind == EdgeKind::ConstrainedBy && e.from == task_id)
        .filter_map(|e| b.policies.get(&e.to))
        .map(|p| &p.policy)
}

fn words(text: &str) -> BTreeSet<String> {
    crate::maya::taste::words(text).into_iter().filter(|w| w.len() > 2).collect()
}

/// Required context first, then verified results of the steps before it, then the closest matches.
pub fn extract(b: &Board, task_id: &str, to: &Thinking, budget_tokens: usize) -> Result<View, ExtractError> {
    let task = b.tasks.get(task_id).ok_or(ExtractError::UnknownTask)?;
    let role = task.role.unwrap_or(Role::Coder);
    let budget = policies(b, task_id)
        .filter_map(|p| if let Policy::TokenCap(c) = p { Some(*c) } else { None })
        .fold(budget_tokens, usize::min);
    let allowed = |n: &ContextNode| {
        may_see(role, n.kind)
            && (stays_home(to) || !matches!(n.kind, ContextKind::Taste | ContextKind::Mood))
            && crate::maya::recipes::may_share(task, n)
    };

    let mut taken = BTreeSet::new();
    let mut nodes = Vec::new();
    let mut used = 0;
    let required = b
        .edges
        .iter()
        .filter(|e| e.kind == EdgeKind::RequiresContext && e.from == task_id)
        .filter_map(|e| b.newest(&e.to));
    for n in required.filter(|n| allowed(n)) {
        if !may_receive(b, task_id, to, n) {
            return Err(ExtractError::Blocked { node: n.id.clone() });
        }
        if taken.insert(n.id.clone()) {
            used += n.tokens;
            nodes.push(n.clone());
        }
    }
    if used > budget {
        return Err(ExtractError::TooBig { need: used, budget });
    }

    let done: Vec<&String> = task
        .deps
        .iter()
        .filter(|d| b.tasks.get(*d).is_some_and(|t| t.status == TaskStatus::Verified))
        .collect();
    let outputs: Vec<&str> = b
        .edges
        .iter()
        .filter(|e| e.kind == EdgeKind::ProducedBy && done.contains(&&e.to))
        .map(|e| e.from.as_str())
        .collect();

    // shortcut: relevance by shared words, use semantic::MemoryIndex when an encoder is set up.
    let goal = words(&task.goal);
    let old: BTreeSet<&str> = b.edges.iter().filter(|e| e.kind == EdgeKind::Supersedes).map(|e| e.to.as_str()).collect();
    let mut ranked: Vec<(bool, usize, &ContextNode)> = b
        .contexts
        .values()
        .filter(|n| !old.contains(n.id.as_str()) && !taken.contains(&n.id) && allowed(n))
        .map(|n| (outputs.contains(&n.id.as_str()), words(&n.text).intersection(&goal).count(), n))
        // A node with nothing to do with this step stays home, however much room is left.
        .filter(|(is_output, shared, _)| *is_output || *shared > 0)
        .collect();
    ranked.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)).then_with(|| a.2.id.cmp(&b.2.id)));
    for (_, _, n) in ranked {
        if used + n.tokens <= budget && may_receive(b, task_id, to, n) {
            used += n.tokens;
            nodes.push(n.clone());
        }
    }

    let constraints = policies(b, task_id)
        .filter_map(|p| match p {
            Policy::NeedsApproval(what) => Some(format!("needs approval: {what}")),
            _ => None,
        })
        .collect();
    let left_out = b.contexts.len() - nodes.len();
    Ok(View { task: task_id.into(), objective: task.goal.clone(), nodes, constraints, left_out })
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoutingEnvelope {
    pub payload: String,
    pub node_ids: Vec<String>,
    /// Placeholder → original. Stays on this computer.
    pub map: Vec<(String, String)>,
    /// What the scrubber found that must not be sent as it was: see `Scrubbed`.
    pub secrets: usize,
    pub secret_bytes: usize,
    pub secret_kinds: Vec<&'static str>,
    pub unclosed_key: bool,
}

impl RoutingEnvelope {
    /// The same text and findings, for the gateway.
    pub fn scrubbed(&self) -> scrub::Scrubbed {
        scrub::Scrubbed {
            text: self.payload.clone(),
            map: self.map.clone(),
            secrets: self.secrets,
            secret_bytes: self.secret_bytes,
            secret_kinds: self.secret_kinds.clone(),
            unclosed_key: self.unclosed_key,
        }
    }
}

/// Later notes come later: what stays the same from try to try, then each refusal, then the last result.
fn changes(n: &ContextNode) -> u8 {
    match n.kind {
        ContextKind::Review => 1,
        ContextKind::ToolOutput if n.source == "write" => 2,
        _ => 0,
    }
}

/// Serialises a view for a model elsewhere, with private identifiers replaced. What stays the same comes first,
/// in the same bytes, so a provider that keeps the start of a request can use it again for the next try.
pub fn envelope(v: &View, reply_shape: &str, terms: &[String]) -> Result<RoutingEnvelope, String> {
    #[derive(serde::Serialize)]
    struct Packet<'a> {
        reply_shape: &'a str,
        constraints: &'a [String],
        objective: &'a str,
        context: Vec<BTreeMap<&'a str, &'a str>>,
    }
    const SEP: char = '\u{1e}';
    let mut nodes: Vec<&ContextNode> = v.nodes.iter().collect();
    nodes.sort_by_key(|n| changes(n));
    // Scrubbed in one pass, so a value gets the same placeholder everywhere.
    let mut parts = vec![v.objective.replace(SEP, " ")];
    parts.extend(nodes.iter().map(|n| n.text.replace(SEP, " ")));
    // Spaced, so the separator never becomes part of a word the scrubber replaces.
    let joined = parts.join(&format!(" {SEP} "));
    let clean = scrub::scrub(&joined, terms);
    let mut texts: Vec<&str> = clean.text.split(&format!(" {SEP} ")).collect();
    if texts.len() != parts.len() {
        return Err("Couldn't remove private details safely, so nothing was prepared".into());
    }
    let objective = texts.remove(0);
    let context: Vec<BTreeMap<&str, &str>> = nodes
        .iter()
        .zip(texts)
        .map(|(n, text)| {
            let kind = match n.kind {
                ContextKind::ToolOutput if n.source == "write" => "result",
                ContextKind::Symbol => "code",
                ContextKind::DocSection => "document",
                ContextKind::Decision => "decision",
                ContextKind::Review => "review",
                ContextKind::Reasoning => "notes",
                ContextKind::ToolOutput | ContextKind::Taste | ContextKind::Mood => "output",
            };
            BTreeMap::from([("id", n.id.as_str()), ("kind", kind), ("text", text)])
        })
        .collect();
    let payload = serde_json::to_string(&Packet { reply_shape, constraints: &v.constraints, objective, context }).map_err(|e| e.to_string())?;
    Ok(RoutingEnvelope {
        payload,
        node_ids: nodes.iter().map(|n| n.id.clone()).collect(),
        map: clean.map,
        secrets: clean.secrets,
        secret_bytes: clean.secret_bytes,
        secret_kinds: clean.secret_kinds,
        unclosed_key: clean.unclosed_key,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{board, ctx, edge, task};
    use super::super::{Event, PolicyNode};
    use super::*;
    use crate::maya::graph1::graph::TaskNode;

    fn step(role: Role, goal: &str) -> Event {
        Event::Task(TaskNode { id: "t1".into(), goal: goal.into(), role: Some(role), ..Default::default() })
    }

    fn online() -> Thinking {
        Thinking::Online { provider: "a".into(), model: "m".into() }
    }

    fn secret(id: &str) -> Event {
        let Event::Context(mut c) = ctx(id, ContextKind::Symbol, "payroll table") else { unreachable!() };
        c.confidential = true;
        Event::Context(c)
    }

    fn ids(v: &View) -> Vec<&str> {
        v.nodes.iter().map(|n| n.id.as_str()).collect()
    }

    #[test]
    fn test_unrelated_nodes_stay_out() {
        let mut ev = vec![step(Role::Coder, "fix the login check")];
        for i in 0..40 {
            ev.push(ctx(&format!("c{i:02}"), ContextKind::Symbol, "unrelated drawing code"));
        }
        for i in [3, 7, 9] {
            ev.push(edge(EdgeKind::RequiresContext, "t1", &format!("c{i:02}")));
        }
        let v = extract(&board(ev), "t1", &online(), 4000).unwrap();
        assert_eq!(ids(&v), ["c03", "c07", "c09"]);
        assert_eq!(v.left_out, 37);
        assert_eq!(envelope(&v, "diff", &[]).unwrap().node_ids, ["c03", "c07", "c09"]);
    }

    #[test]
    fn test_confidential_needs_an_approved_provider() {
        let base = vec![step(Role::Coder, "x"), secret("s"), edge(EdgeKind::RequiresContext, "t1", "s")];
        let b = board(base.clone());
        assert_eq!(extract(&b, "t1", &online(), 100), Err(ExtractError::Blocked { node: "s".into() }));
        assert!(extract(&b, "t1", &Thinking::ThisComputer { model: "m".into() }, 100).is_ok());
        let mut ev = base;
        ev.push(Event::Policy(PolicyNode { id: "p".into(), policy: Policy::ConfidentialProviders(vec!["a".into()]) }));
        ev.push(edge(EdgeKind::ConstrainedBy, "t1", "p"));
        assert!(extract(&board(ev), "t1", &online(), 100).is_ok());
    }

    #[test]
    fn test_required_context_over_budget_is_an_error() {
        let b = board(vec![step(Role::Coder, "x"), ctx("big", ContextKind::Symbol, &"a".repeat(3596)), edge(EdgeKind::RequiresContext, "t1", "big")]);
        assert_eq!(extract(&b, "t1", &online(), 500), Err(ExtractError::TooBig { need: 900, budget: 500 }));
    }

    #[test]
    fn test_the_auditor_never_sees_reasoning() {
        let ev = |role| {
            board(vec![step(role, "check"), ctx("why", ContextKind::Reasoning, "because"), edge(EdgeKind::RequiresContext, "t1", "why")])
        };
        assert!(extract(&ev(Role::Auditor), "t1", &online(), 100).unwrap().nodes.is_empty());
        assert_eq!(ids(&extract(&ev(Role::Coder), "t1", &online(), 100).unwrap()), ["why"]);
    }

    #[test]
    fn test_taste_and_mood_never_leave() {
        let server = Thinking::MyServer { id: "s".into(), model: "m".into() };
        for role in [Role::Leader, Role::Coder, Role::Auditor, Role::Doc] {
            let b = board(vec![
                step(role, "plan the video list"),
                ctx("taste", ContextKind::Taste, "short video"),
                ctx("mood", ContextKind::Mood, "calm video"),
                edge(EdgeKind::RequiresContext, "t1", "taste"),
            ]);
            for to in [online(), server.clone()] {
                assert!(extract(&b, "t1", &to, 100).unwrap().nodes.is_empty(), "{role:?}");
            }
        }
    }

    #[test]
    fn test_only_the_newest_version_is_used() {
        let b = board(vec![
            step(Role::Coder, "fix login"),
            ctx("v1", ContextKind::Symbol, "login old"),
            ctx("v2", ContextKind::Symbol, "login new"),
            edge(EdgeKind::Supersedes, "v2", "v1"),
            edge(EdgeKind::RequiresContext, "t1", "v1"),
        ]);
        assert_eq!(ids(&extract(&b, "t1", &online(), 100).unwrap()), ["v2"]);
    }

    #[test]
    fn test_results_of_verified_steps_come_along() {
        let mut b = board(vec![
            task("t0", &[]),
            Event::Task(TaskNode { id: "t1".into(), goal: "x".into(), deps: vec!["t0".into()], ..Default::default() }),
            ctx("out", ContextKind::ToolOutput, "exit 1"),
            edge(EdgeKind::ProducedBy, "out", "t0"),
        ]);
        assert!(extract(&b, "t1", &online(), 100).unwrap().nodes.is_empty(), "not verified yet");
        b.tasks.get_mut("t0").unwrap().status = TaskStatus::Verified;
        assert_eq!(ids(&extract(&b, "t1", &online(), 100).unwrap()), ["out"]);
    }

    #[test]
    fn test_the_next_try_starts_with_the_same_bytes_and_adds_only_what_is_new() {
        let n = |id: &str, kind, source: &str, text: &str| ContextNode { id: id.into(), kind, source: source.into(), text: text.into(), ..Default::default() };
        let first = vec![n("review1", ContextKind::Review, "check", "t::adds failed"), n("b1", ContextKind::Symbol, "src/lib.rs", "fn add() {} // asha@example.com"), n("write.v1", ContextKind::ToolOutput, "write", "fn add() { 1 }")];
        let mut second = first.clone();
        second.pop();
        second.insert(1, n("write.v2", ContextKind::ToolOutput, "write", "fn add() { 2 }"));
        second.push(n("review2", ContextKind::Review, "check", "t::subs failed for omar@example.com"));
        let view = |nodes| View { task: "write".into(), objective: "fix add".into(), nodes, constraints: vec![], left_out: 0 };
        let (a, b) = (envelope(&view(first), "diff", &[]).unwrap(), envelope(&view(second), "diff", &[]).unwrap());
        assert_eq!(a.node_ids, ["b1", "review1", "write.v1"]);
        assert_eq!(b.node_ids, ["b1", "review1", "review2", "write.v2"]);
        let shared = &a.payload[..a.payload.find("{\"id\":\"write.v1\"").unwrap()];
        assert!(a.payload.starts_with("{\"reply_shape\":\"diff\"") && shared.contains("t::adds failed") && b.payload.starts_with(shared), "{}\n{}", a.payload, b.payload);
    }

    #[test]
    fn test_envelope_is_stable_and_hides_private_text() {
        let b = board(vec![step(Role::Coder, "mail asha@example.com"), ctx("c", ContextKind::Symbol, "to = 'asha@example.com' mail")]);
        let v = extract(&b, "t1", &online(), 100).unwrap();
        let e = envelope(&v, "diff", &[]).unwrap();
        assert_eq!(e, envelope(&v, "diff", &[]).unwrap());
        assert!(!e.payload.contains("asha@example.com"), "{}", e.payload);
        assert!(e.map.iter().any(|(_, orig)| orig == "asha@example.com"));
    }
}

//! Plans that a model proposes. Small models plan badly, so a model only names the steps that
//! prepare an answer. Code checks every one of them and adds the writing and the checking itself,
//! so no plan can leave out the check, use a tool or send anything.

use crate::maya::board::extract::View;
use crate::maya::board::{Board, ContextKind, Event, Role};
use crate::maya::graph1::graph::{Claim, TaskGraph, TaskNode};
use crate::maya::swarm::{node, step};
use serde::{Deserialize, Serialize};

const SHAPE: &str = r#"Plan how a team answers this. Reply with one line of JSON and nothing else, like: {"steps":[{"id":"a","agent":"researcher","do":"what to find out","after":[]},{"id":"b","agent":"researcher","do":"what to compare","after":["a"]}]}. Use 1 to 4 steps. Every agent is a "researcher" (works from what it knows). Don't plan the final answer or its check: they are added."#;

/// The reader is offered only when there is something to read: models pick it anyway.
pub fn shape(sections: usize) -> String {
    if sections == 0 {
        return SHAPE.into();
    }
    SHAPE.replace(r#"Every agent is a "researcher" (works from what it knows)."#, r#"An agent is "reader" (reads the attached text) or "researcher" (works from what it knows)."#)
}

const MAX_PARTS: usize = 4;
const MAX_WORDS: usize = 300;
/// The note that says who made the plan. No agent sees it.
pub const NOTE: &str = "plan";

/// One step that prepares the answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub id: String,
    pub agent: String,
    #[serde(rename = "do")]
    pub what: String,
    #[serde(default)]
    pub after: Vec<String>,
}

/// Who planned a goal, and why it wasn't the model when the user asked for that.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    /// "model", "saved" or "standard".
    pub by: String,
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub parts: Vec<Part>,
    /// The saved plan it follows.
    #[serde(default)]
    pub saved: String,
}

pub fn origin(b: &Board) -> Option<Origin> {
    serde_json::from_str(&b.contexts.get(NOTE)?.text).ok()
}

pub fn note(o: &Origin) -> Result<Event, String> {
    let text = serde_json::to_string(o).map_err(|e| e.to_string())?;
    let mut n = node(NOTE.into(), ContextKind::Decision, NOTE, &text, 1);
    n.confidential = true;
    Ok(Event::Context(n))
}

/// What the planning model is shown: the request, and only whether there is a text to read.
pub fn view(text: &str, sections: usize) -> View {
    let attached = if sections == 0 { "Nothing is attached." } else { "A text is attached." };
    View { task: "plan".into(), objective: format!("The request: {text}\n{attached}"), nodes: Vec::new(), constraints: Vec::new(), left_out: 0 }
}

fn role(agent: &str) -> Option<Role> {
    match agent {
        "reader" => Some(Role::Doc),
        "researcher" => Some(Role::Researcher),
        _ => None,
    }
}

/// The steps in a model's reply, or why they can't be used.
pub fn parse(reply: &str, sections: usize) -> Result<Vec<Part>, String> {
    #[derive(Deserialize)]
    struct Plan {
        steps: Vec<Part>,
    }
    let json = reply.find('{').zip(reply.rfind('}')).filter(|(a, b)| a < b).map(|(a, b)| &reply[a..=b]);
    let plan: Plan = json.and_then(|j| serde_json::from_str(j).ok()).ok_or("the model gave no plan that can be read")?;
    check(&plan.steps, sections)?;
    Ok(plan.steps)
}

/// Whether these steps can run. Also asked of a saved plan, whose file may have been changed.
pub fn check(parts: &[Part], sections: usize) -> Result<(), String> {
    if parts.is_empty() || parts.len() > MAX_PARTS {
        return Err(format!("the plan had {} steps, not 1 to {MAX_PARTS}", parts.len()));
    }
    for p in parts {
        match role(&p.agent) {
            None => return Err(format!("the plan named an agent that doesn't exist: {}", p.agent.chars().take(40).collect::<String>())),
            Some(Role::Doc) if sections == 0 => return Err("the plan reads a text, but none is attached".into()),
            Some(_) => {}
        }
        if p.what.trim().is_empty() || p.what.chars().count() > MAX_WORDS {
            return Err("a step of the plan was empty or too long".into());
        }
    }
    let nodes = parts.iter().map(|p| TaskNode { id: p.id.clone(), deps: p.after.clone(), ..TaskNode::default() }).collect();
    let nobody = Claim { node: String::new(), agent: String::new(), lease_until_ms: 0, last_heartbeat_ms: 0 };
    TaskGraph::validate_and_build(nodes, nobody, MAX_PARTS).map(drop).map_err(|_| "the steps of the plan wait for each other, or for steps that don't exist".into())
}

/// The whole plan: the model's steps under our own names, then the writing, then the check.
pub fn steps(parts: &[Part], text: &str, sections: usize) -> Vec<(TaskNode, Vec<usize>)> {
    let name = |id: &String| parts.iter().position(|p| &p.id == id).map(|i| format!("part{}", i + 1));
    let mut out: Vec<(TaskNode, Vec<usize>)> = Vec::new();
    // A step may be listed before the one it waits for; the board wants them the other way round.
    while out.len() < parts.len() {
        let before = out.len();
        for (i, p) in parts.iter().enumerate() {
            let id = format!("part{}", i + 1);
            let deps: Vec<String> = p.after.iter().filter_map(name).collect();
            let known = |d: &String| out.iter().any(|(t, _)| &t.id == d);
            if !known(&id) && deps.iter().all(known) {
                out.push((step(&id, role(&p.agent).unwrap_or(Role::Researcher), format!("{}\nThis prepares the answer to: {text}", p.what.trim()), &deps), Vec::new()));
            }
        }
        if out.len() == before {
            break;
        }
    }
    let ids: Vec<String> = out.iter().map(|(t, _)| t.id.clone()).collect();
    let writer = if sections == 0 { Role::Researcher } else { Role::Doc };
    out.push((step("write", writer, format!("Use the notes to do this request: {text}"), &ids), Vec::new()));
    out.push((step("check", Role::Auditor, format!("Check the result for this request: {text}"), &["write".into()]), Vec::new()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_bad_plan_is_refused_and_a_good_one_always_ends_in_a_check() {
        let plan = |steps: &str| parse(&format!("Here you go: {{\"steps\":[{steps}]}}"), 1);
        let s = |id: &str, agent: &str, after: &str| format!(r#"{{"id":"{id}","agent":"{agent}","do":"look at it","after":[{after}]}}"#);
        for (bad, why) in [
            (String::new(), "0 steps"),
            ((0..5).map(|i| s(&i.to_string(), "reader", "")).collect::<Vec<_>>().join(","), "5 steps"),
            (s("a", "terminal", ""), "doesn't exist"),
            (format!("{},{}", s("a", "reader", r#""b""#), s("b", "reader", r#""a""#)), "wait for each other"),
            (s("a", "reader", r#""z""#), "wait for each other"),
            (format!("{},{}", s("a", "reader", ""), s("a", "reader", "")), "wait for each other"),
            (r#"{"id":"a","agent":"reader","do":"  "}"#.into(), "empty"),
        ] {
            let e = plan(&bad).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
        assert!(!shape(0).contains("reader") && shape(1).contains(r#""reader" (reads"#));
        assert!(parse("I would first read it.", 1).is_err() && parse("} {", 1).is_err());
        assert!(parse(&format!("{{\"steps\":[{}]}}", s("a", "reader", "")), 0).unwrap_err().contains("none is attached"));

        // Named like our own steps and listed in the wrong order: still safe.
        let parts = plan(&format!("{},{}", s("check", "researcher", r#""write""#), s("write", "reader", ""))).unwrap();
        let all = steps(&parts, "the request", 1);
        let ids: Vec<&str> = all.iter().map(|(t, _)| t.id.as_str()).collect();
        assert_eq!(ids, ["part2", "part1", "write", "check"]);
        assert_eq!((all[1].0.deps.as_slice(), all[3].0.role, all[3].0.deps.as_slice()), (&["part2".to_string()][..], Some(Role::Auditor), &["write".to_string()][..]));
    }
}

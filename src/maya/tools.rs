//! Every tool an agent can use inside a goal, and which kind of agent may use it. A model only
//! asks for a tool; this list decides. There is no terminal here on purpose.

use crate::maya::board::{Role, WorkerNode};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tool {
    FindFiles,
    ReadFile,
    RunTests,
    FindVideos,
    /// Keeps a file for one goal while its new version is written.
    LockFile,
    ChangeFile,
    PostMessage,
    SaveFile,
    /// The user's own change to a step's result.
    Edit,
}

/// What happened to one use of a tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    Allowed,
    /// Waits for the user.
    Asked,
    Approved,
    /// Under way. Left like this by a crash, nobody knows whether it happened.
    Started,
    /// Maya closed while it was under way: the user looks first, then says it happened or does it again.
    NeedsReview,
    Done,
    Failed,
    Refused,
}

/// The tools an agent uses freely, and those it must ask for each time.
pub fn for_role(role: Role) -> (Vec<Tool>, Vec<Tool>) {
    let (free, ask): (&[Tool], &[Tool]) = match role {
        Role::Retriever => (&[Tool::FindFiles, Tool::ReadFile], &[]),
        Role::Coder => (&[Tool::LockFile], &[Tool::ChangeFile]),
        Role::Auditor => (&[Tool::RunTests], &[]),
        Role::Researcher => (&[Tool::FindVideos], &[]),
        Role::Action => (&[], &[Tool::PostMessage, Tool::SaveFile]),
        Role::Leader | Role::Doctor | Role::Desktop | Role::Doc => (&[], &[]),
    };
    (free.to_vec(), ask.to_vec())
}

/// Whether this worker may use the tool now. Anything not listed, or too late, is refused.
pub fn decide(w: &WorkerNode, tool: Tool, now: u64) -> Decision {
    if now > w.expires_at {
        Decision::Refused
    } else if w.allow.contains(&tool) {
        Decision::Allowed
    } else if w.ask.contains(&tool) {
        Decision::Asked
    } else {
        Decision::Refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_worker_that_may_only_draft_can_neither_send_nor_save() {
        let w = |ask: &[Tool]| WorkerNode { agent_id: "send#1".into(), role: Role::Action, ask: ask.to_vec(), expires_at: 100, ..WorkerNode::default() };
        let asks = w(&[Tool::PostMessage]);
        assert_eq!(decide(&asks, Tool::PostMessage, 50), Decision::Asked, "sending waits for the user");
        assert_eq!(decide(&asks, Tool::SaveFile, 50), Decision::Refused, "a tool it wasn't given");
        assert_eq!(decide(&asks, Tool::PostMessage, 101), Decision::Refused, "its time is over");
        assert_eq!(decide(&w(&[]), Tool::PostMessage, 50), Decision::Refused, "a draft-only worker");
        // No kind of agent sends, saves or changes a file freely.
        for role in [Role::Leader, Role::Coder, Role::Auditor, Role::Doctor, Role::Researcher, Role::Desktop, Role::Doc, Role::Retriever, Role::Action] {
            assert!(!for_role(role).0.iter().any(|t| matches!(t, Tool::PostMessage | Tool::SaveFile | Tool::ChangeFile)), "{role:?}");
        }
    }
}

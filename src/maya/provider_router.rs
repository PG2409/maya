//! Which model and which agent feature runs where. This is the one table the app follows.
//!
//! | Space / task                | Agent moods (+ steering) | Model |
//! |-----------------------------|--------------------------|-------|
//! | personal chat               | no                       | local, or online via the gateway |
//! | personal code, learn        | no                       | local |
//! | office chat                 | no                       | local, or online via the gateway |
//! | office agents / code        | yes (the only place)     | local |
//! | office doc / meeting digest | no                       | local |
//!
//! A person's emotions are never read. Grading is always mood-neutral (docs/review_bench.md).

use crate::maya::accounts::AccountKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Chat,
    /// Graph1 Leader / Auditor / Follower.
    AgentTeam,
    /// Code team on the user's request or pasted code.
    CodeFix,
    /// Personal: learning playlist built from the stated LearningProfile.
    Learn,
    /// Office: meeting transcript digest posted to a hub channel.
    Digest,
    /// Office canvas: document summary for non-coders.
    Doc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provider {
    /// OLMoE (or the loaded TEFQ model) on this laptop.
    Local,
    /// A cloud model, reached only through `gateway::check`.
    Cloud(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub provider: Provider,
    /// Agents carry moods that are described in their prompts.
    pub agent_moods: bool,
    /// Agent moods are also applied as Shree steering (verified vectors only).
    pub mood_steering: bool,
}

/// The plan for one request, or why this account may not run the task.
pub fn plan(kind: AccountKind, task: Task, cloud: Option<&str>, prefer_cloud: bool) -> Result<Plan, &'static str> {
    let local = |moods: bool| Plan {
        provider: Provider::Local,
        agent_moods: moods,
        mood_steering: moods,
    };
    Ok(match (kind, task) {
        // Online only when the person's run mode and key allow it; the caller decides that.
        (AccountKind::Personal, Task::Chat) => match cloud {
            Some(name) if prefer_cloud => Plan { provider: Provider::Cloud(name.to_string()), ..local(false) },
            _ => local(false),
        },
        (AccountKind::Personal, Task::CodeFix) => local(false),
        (AccountKind::Personal, Task::AgentTeam) => return Err("Agent teams are part of the office space"),
        (AccountKind::Personal, Task::Learn) => local(false),
        (AccountKind::Personal, Task::Digest | Task::Doc) => return Err("Meeting digests and the document canvas are part of the office space"),
        (AccountKind::Office, Task::Learn) => return Err("Learning playlists are part of the personal space"),
        (AccountKind::Office, Task::Digest | Task::Doc) => local(false),
        (AccountKind::Office, Task::Chat) => match cloud {
            Some(name) if prefer_cloud => Plan { provider: Provider::Cloud(name.to_string()), ..local(false) },
            _ => local(false),
        },
        (AccountKind::Office, Task::AgentTeam | Task::CodeFix) => local(true),
    })
}

/// One-line description of each feature's models, shown in the app.
pub fn describe(kind: AccountKind) -> Vec<String> {
    match kind {
        AccountKind::Personal => vec![
            "Chat: the model on this laptop.".into(),
            "Code: the model on this laptop with two coders, a reviewer and a lead, matched to your coding style.".into(),
            "Learn: the model on this laptop plans a playlist from your learning profile (pace, depth, time).".into(),
            "Voice: speech is turned into text on this laptop; audio never leaves it.".into(),
        ],
        AccountKind::Office => vec![
            "Chat: the model on this laptop. Nobody's emotions are read.".into(),
            "Agent team: a lead, an auditor and a follower plan and check each task.".into(),
            "Code: two coders, a reviewer and a lead; tests run in a sandbox when you ask.".into(),
            "Canvas and meeting notes: the model on this laptop; every task is checked against company rules first.".into(),
            "Team status: built from agent work only.".into(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_moods_run_only_for_office_agents() {
        for t in [Task::AgentTeam, Task::CodeFix] {
            let p = plan(AccountKind::Office, t, Some("cloud-x"), true).unwrap();
            assert!(p.agent_moods && p.mood_steering);
            assert_eq!(p.provider, Provider::Local, "agents need local steering");
        }
        for (kind, t) in [
            (AccountKind::Personal, Task::Chat),
            (AccountKind::Personal, Task::CodeFix),
            (AccountKind::Personal, Task::Learn),
            (AccountKind::Office, Task::Chat),
            (AccountKind::Office, Task::Doc),
        ] {
            let p = plan(kind, t, None, false).unwrap();
            assert!(!p.agent_moods && !p.mood_steering, "{kind:?} {t:?}");
        }
        assert!(plan(AccountKind::Personal, Task::AgentTeam, None, false).is_err());
        assert!(plan(AccountKind::Personal, Task::Doc, None, false).is_err());
        assert!(plan(AccountKind::Office, Task::Learn, None, false).is_err());
    }

    #[test]
    fn test_only_chat_goes_online_and_only_when_asked() {
        let p = plan(AccountKind::Office, Task::Chat, Some("cloud-x"), true).unwrap();
        assert_eq!(p.provider, Provider::Cloud("cloud-x".into()));
        for (cloud, prefer) in [(Some("cloud-x"), false), (None, true)] {
            assert_eq!(plan(AccountKind::Office, Task::Chat, cloud, prefer).unwrap().provider, Provider::Local);
        }
        let p = plan(AccountKind::Personal, Task::CodeFix, Some("cloud-x"), true).unwrap();
        assert_eq!(p.provider, Provider::Local, "code stays on the laptop");
    }
}

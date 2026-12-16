//! Which model and which emotion component runs where. This is the one table the app follows.
//!
//! | Space / task          | Bhav (user's emotions) | Varuna/Indra + Shree on reply | Agent moods (+ Shree) | Model |
//! |-----------------------|------------------------|-------------------------------|-----------------------|-------|
//! | personal chat         | if the user turns it on | yes, with Bhav               | no                    | local |
//! | personal code-fix     | no                     | no                            | no                    | local |
//! | office chat           | no (staff emotions are not read at work) | no          | no                    | local, or cloud via the gateway |
//! | office agents / code  | no                     | no                            | yes (only place agent emotions run) | local |
//! | personal learn (videos) | no (uses the stated LearningProfile) | no             | no                    | local |
//! | office doc / meeting digest | no               | no                            | no                    | local |
//!
//! Grading is always mood-neutral (docs/review_bench.md: emotional grading catches fewer errors).
//! Bhav and Shree run on the local engine only (B-5), so a task that uses them never goes to a cloud.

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
    /// Read the user's emotions from their messages (Bhav, in memory only).
    pub bhav: bool,
    /// Varuna/Indra shape the reply: prompt + Shree steering (calm, care, joy).
    pub reply_steering: bool,
    /// Agents carry moods that are described in their prompts.
    pub agent_moods: bool,
    /// Agent moods are also applied as Shree steering (verified vectors only).
    pub mood_steering: bool,
}

/// The plan for one request, or why this account may not run the task.
pub fn plan(kind: AccountKind, task: Task, bhav_on: bool, cloud: Option<&str>, prefer_cloud: bool) -> Result<Plan, &'static str> {
    let local = |bhav: bool, moods: bool| Plan {
        provider: Provider::Local,
        bhav,
        reply_steering: bhav,
        agent_moods: moods,
        mood_steering: moods,
    };
    Ok(match (kind, task) {
        (AccountKind::Personal, Task::Chat) => local(bhav_on, false),
        (AccountKind::Personal, Task::CodeFix) => local(false, false),
        (AccountKind::Personal, Task::AgentTeam) => return Err("Agent teams are part of the office space"),
        (AccountKind::Personal, Task::Learn) => local(false, false),
        (AccountKind::Personal, Task::Digest | Task::Doc) => return Err("Meeting digests and the document canvas are part of the office space"),
        (AccountKind::Office, Task::Learn) => return Err("Learning playlists are part of the personal space"),
        (AccountKind::Office, Task::Digest | Task::Doc) => local(false, false),
        (AccountKind::Office, Task::Chat) => match cloud {
            Some(name) if prefer_cloud => Plan { provider: Provider::Cloud(name.to_string()), ..local(false, false) },
            _ => local(false, false),
        },
        (AccountKind::Office, Task::AgentTeam | Task::CodeFix) => local(false, true),
    })
}

/// One-line description of each feature's models, shown in the app.
pub fn describe(kind: AccountKind) -> Vec<String> {
    match kind {
        AccountKind::Personal => vec![
            "Chat: local model. With 'read my mood' on, Bhav reads your mood on this laptop only, and Varuna answers in a complementary tone (Shree calm or care steering).".into(),
            "Fix my code: local model and code team, no emotions, mood-neutral review, matched to your measured coding style.".into(),
            "Learn: local model plans a playlist from the learning profile you set (pace, depth, time budget).".into(),
            "Voice: Whisper on this laptop's CPU; audio never leaves the machine.".into(),
        ],
        AccountKind::Office => vec![
            "Chat: local model. Employee emotions are not read.".into(),
            "Agent team: Leader, Auditor and Follower with moods (Shree steering), praise or anger, and a leaderboard. Grading stays mood-neutral.".into(),
            "Code team: coders, Inspector and Leader with moods, sandboxed tests on request.".into(),
            "Canvas and meeting digests: local model, no emotions; every task is checked against Vak rules first.".into(),
            "Neel: team graph built from agent outcomes only, never from an employee's own emotions.".into(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emotions_run_only_where_the_brief_says() {
        let p = plan(AccountKind::Personal, Task::Chat, true, None, false).unwrap();
        assert!(p.bhav && p.reply_steering && !p.agent_moods);
        let p = plan(AccountKind::Personal, Task::Chat, false, None, false).unwrap();
        assert!(!p.bhav && !p.reply_steering);
        let p = plan(AccountKind::Personal, Task::CodeFix, true, None, false).unwrap();
        assert!(!p.bhav && !p.agent_moods && !p.mood_steering);
        assert!(plan(AccountKind::Personal, Task::AgentTeam, false, None, false).is_err());
        assert!(plan(AccountKind::Personal, Task::Doc, false, None, false).is_err());
        assert!(plan(AccountKind::Office, Task::Learn, false, None, false).is_err());
        let p = plan(AccountKind::Personal, Task::Learn, true, Some("cloud-x"), true).unwrap();
        assert!(!p.bhav && p.provider == Provider::Local);

        let p = plan(AccountKind::Office, Task::Chat, true, None, false).unwrap();
        assert!(!p.bhav, "office never reads employee emotions");
        for t in [Task::AgentTeam, Task::CodeFix] {
            let p = plan(AccountKind::Office, t, false, Some("cloud-x"), true).unwrap();
            assert!(p.agent_moods && p.mood_steering && !p.bhav);
            assert_eq!(p.provider, Provider::Local, "agents need local Shree steering");
        }
    }

    #[test]
    fn test_cloud_only_for_office_chat_when_configured_and_asked() {
        let p = plan(AccountKind::Office, Task::Chat, false, Some("cloud-x"), true).unwrap();
        assert_eq!(p.provider, Provider::Cloud("cloud-x".into()));
        let p = plan(AccountKind::Office, Task::Chat, false, Some("cloud-x"), false).unwrap();
        assert_eq!(p.provider, Provider::Local);
        let p = plan(AccountKind::Office, Task::Chat, false, None, true).unwrap();
        assert_eq!(p.provider, Provider::Local);
        let p = plan(AccountKind::Personal, Task::Chat, true, Some("cloud-x"), true).unwrap();
        assert_eq!(p.provider, Provider::Local, "personal data and Bhav stay on the laptop");
    }
}

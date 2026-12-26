//! The only door from the app's routes to the rule engine and the preference store, so the engines
//! behind them (`vak`, `neel`, `graph1::reputation`) can stay private to the crate.

use crate::maya::graph1::reputation::Leaderboard;
use crate::maya::{neel, vak};
use std::path::Path;

pub(crate) use crate::maya::graph1::reputation::Leaderboard as Preferences;
pub(crate) use crate::maya::vak::{Action as RuleAction, Facts, VakRule as Rule, Verdict};

/// Company rules: what is allowed, what waits for an administrator, and the record of who decided.
pub(crate) struct PolicyService;

impl PolicyService {
    pub(crate) fn rules(org: &Path) -> Result<Vec<Rule>, String> {
        vak::load(org)
    }

    pub(crate) fn save_rules(org: &Path, rules: &[Rule]) -> Result<(), String> {
        vak::save(org, rules)
    }

    pub(crate) fn decisions(org: &Path, limit: usize) -> Vec<serde_json::Value> {
        vak::read_decisions(org, limit)
    }

    pub(crate) fn record(org: &Path, entry: &serde_json::Value) -> Result<(), String> {
        vak::record_decision(org, entry)
    }

    pub(crate) fn check(rules: &[Rule], facts: &Facts<'_>) -> Verdict {
        vak::evaluate(rules, facts)
    }

    /// (number of agents, (agent, cause) of each one in conflict) across the office's accounts.
    pub(crate) fn team_conflicts(boards: &[(String, Leaderboard)]) -> (usize, Vec<(String, String)>) {
        let graph = neel::build(boards);
        (graph.nodes.len(), graph.conflicts.iter().map(|c| (c.agent.clone(), c.cause.to_string())).collect())
    }
}

/// What each agent has learned about how this person likes things done.
pub(crate) struct PreferenceService;

impl PreferenceService {
    pub(crate) fn load(path: &Path) -> Result<Preferences, String> {
        Leaderboard::load(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_policy_service_checks_rules_and_missing_files_are_not_an_error() {
        let dir = std::env::temp_dir().join(format!("maya-services-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rules = PolicyService::rules(&dir).unwrap();
        let facts = Facts { task_kind: "chat", day_of_week: "monday", text: "hello", irreversible: false };
        assert!(matches!(PolicyService::check(&rules, &facts).action, RuleAction::Allow));
        assert!(PolicyService::decisions(&dir, 5).is_empty());
        assert!(PreferenceService::load(&dir.join("none.json")).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

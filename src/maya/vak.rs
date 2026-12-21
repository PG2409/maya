//! Vak: the company's logical rules (SOPs), checked deterministically before any agent acts.
//! `deny` stops a task, `require_approval` pauses it for a human; `critical` always needs a human.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Allow,
    RouteLocal,
    RequireApproval,
    Deny,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Low,
    Medium,
    High,
    Critical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Field {
    TaskKind,
    DayOfWeek,
    Text,
    Irreversible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    Eq,
    Neq,
    In,
    Contains,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Condition {
    All { all: Vec<Condition> },
    Any { any: Vec<Condition> },
    Not { not: Box<Condition> },
    Test { field: Field, op: Op, value: serde_json::Value },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VakRule {
    pub id: String,
    pub title: String,
    pub when: Condition,
    pub then: Action,
    pub severity: Severity,
    /// SOP document and section the rule comes from.
    #[serde(default)]
    pub source: String,
}

/// What is known about a task when it is checked.
pub struct Facts<'a> {
    pub task_kind: &'a str,
    pub day_of_week: &'a str,
    pub text: &'a str,
    pub irreversible: bool,
}

fn fact_str(f: &Facts<'_>, field: Field) -> String {
    match field {
        Field::TaskKind => f.task_kind.to_string(),
        Field::DayOfWeek => f.day_of_week.to_string(),
        Field::Text => f.text.to_ascii_lowercase(),
        Field::Irreversible => f.irreversible.to_string(),
    }
}

fn value_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.to_ascii_lowercase(),
        other => other.to_string(),
    }
}

impl Condition {
    pub fn eval(&self, f: &Facts<'_>) -> bool {
        match self {
            Self::All { all } => all.iter().all(|c| c.eval(f)),
            Self::Any { any } => any.iter().any(|c| c.eval(f)),
            Self::Not { not } => !not.eval(f),
            Self::Test { field, op, value } => {
                let have = fact_str(f, *field).to_ascii_lowercase();
                match op {
                    Op::Eq => have == value_str(value),
                    Op::Neq => have != value_str(value),
                    Op::Contains => have.contains(&value_str(value)),
                    Op::In => value.as_array().is_some_and(|a| a.iter().any(|v| have == value_str(v))),
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Verdict {
    pub action: Action,
    pub rule_id: Option<String>,
    pub title: Option<String>,
}

/// The strictest action of all matching rules (deny > approval > local > allow).
pub fn evaluate(rules: &[VakRule], f: &Facts<'_>) -> Verdict {
    let mut best = Verdict { action: Action::Allow, rule_id: None, title: None };
    for r in rules.iter().filter(|r| r.when.eval(f)) {
        let action = if r.severity == Severity::Critical { r.then.max(Action::RequireApproval) } else { r.then };
        if action > best.action {
            best = Verdict { action, rule_id: Some(r.id.clone()), title: Some(r.title.clone()) };
        }
    }
    best
}

pub fn default_rules() -> Vec<VakRule> {
    let text = |s: &str| Condition::Test { field: Field::Text, op: Op::Contains, value: s.into() };
    vec![
        VakRule {
            id: "R-friday-deploy".into(),
            title: "Deployments on Friday need a human sign-off".into(),
            when: Condition::All { all: vec![text("deploy"), Condition::Test { field: Field::DayOfWeek, op: Op::Eq, value: "friday".into() }] },
            then: Action::RequireApproval,
            severity: Severity::High,
            source: "SOP: release process".into(),
        },
        VakRule {
            id: "R-prod-delete".into(),
            title: "Deleting production data always needs a human".into(),
            when: Condition::All { all: vec![text("delete"), text("production")] },
            then: Action::RequireApproval,
            severity: Severity::Critical,
            source: "SOP: data retention".into(),
        },
        VakRule {
            id: "R-irreversible".into(),
            title: "Irreversible steps need approval".into(),
            when: Condition::Test { field: Field::Irreversible, op: Op::Eq, value: true.into() },
            then: Action::RequireApproval,
            severity: Severity::Medium,
            source: "Agent safety".into(),
        },
        VakRule {
            id: "R-credentials".into(),
            title: "Never hand credentials to agents".into(),
            when: Condition::Any { any: vec![text("password"), text("private key"), text("api key")] },
            then: Action::Deny,
            severity: Severity::Critical,
            source: "SOP: security".into(),
        },
    ]
}

pub fn load(org: &Path) -> Result<Vec<VakRule>, String> {
    match std::fs::read_to_string(org.join("vak.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|e| format!("The company rules file is damaged: {e}")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(default_rules()),
        Err(e) => Err(format!("Failed to read vak.json: {e}")),
    }
}

pub fn save(org: &Path, rules: &[VakRule]) -> Result<(), String> {
    std::fs::create_dir_all(org).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(rules).map_err(|e| e.to_string())?;
    std::fs::write(org.join("vak.json"), json).map_err(|e| e.to_string())
}

/// Appends a decision so later tasks can cite precedent.
pub fn record_decision(org: &Path, entry: &serde_json::Value) -> Result<(), String> {
    use std::io::Write;
    std::fs::create_dir_all(org).map_err(|e| e.to_string())?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(org.join("vak_decisions.jsonl"))
        .map_err(|e| e.to_string())?;
    writeln!(f, "{entry}").map_err(|e| e.to_string())
}

pub fn read_decisions(org: &Path, limit: usize) -> Vec<serde_json::Value> {
    let Ok(text) = std::fs::read_to_string(org.join("vak_decisions.jsonl")) else {
        return Vec::new();
    };
    let all: Vec<serde_json::Value> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    all[all.len().saturating_sub(limit)..].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts<'a>(text: &'a str, day: &'a str, irreversible: bool) -> Facts<'a> {
        Facts { task_kind: "agents", day_of_week: day, text, irreversible }
    }

    #[test]
    fn test_default_rules() {
        let r = default_rules();
        assert_eq!(evaluate(&r, &facts("write release notes", "friday", false)).action, Action::Allow);
        let v = evaluate(&r, &facts("Deploy the billing page", "friday", false));
        assert_eq!((v.action, v.rule_id.as_deref()), (Action::RequireApproval, Some("R-friday-deploy")));
        assert_eq!(evaluate(&r, &facts("Deploy the billing page", "monday", false)).action, Action::Allow);
        assert_eq!(evaluate(&r, &facts("delete old rows in production", "monday", false)).action, Action::RequireApproval);
        assert_eq!(evaluate(&r, &facts("plan", "monday", true)).action, Action::RequireApproval);
        // Deny beats approval when both match.
        let v = evaluate(&r, &facts("deploy on friday using the api key", "friday", false));
        assert_eq!((v.action, v.rule_id.as_deref()), (Action::Deny, Some("R-credentials")));
    }

    #[test]
    fn test_operators_and_json_round_trip() {
        let c: Condition = serde_json::from_str(
            r#"{"any":[{"field":"task_kind","op":"in","value":["code_fix","agents"]},{"not":{"field":"day_of_week","op":"neq","value":"Sunday"}}]}"#,
        )
        .unwrap();
        assert!(c.eval(&Facts { task_kind: "code_fix", day_of_week: "monday", text: "", irreversible: false }));
        assert!(c.eval(&Facts { task_kind: "doc", day_of_week: "sunday", text: "", irreversible: false }));
        assert!(!c.eval(&Facts { task_kind: "doc", day_of_week: "monday", text: "", irreversible: false }));
        // A critical rule that only says "allow" is still raised to approval.
        let rule = VakRule {
            id: "x".into(),
            title: "x".into(),
            when: Condition::Test { field: Field::Text, op: Op::Contains, value: "wire money".into() },
            then: Action::Allow,
            severity: Severity::Critical,
            source: String::new(),
        };
        assert_eq!(evaluate(std::slice::from_ref(&rule), &facts("Wire money to vendor", "monday", false)).action, Action::RequireApproval);
        let json = serde_json::to_string(&vec![rule.clone()]).unwrap();
        assert_eq!(serde_json::from_str::<Vec<VakRule>>(&json).unwrap(), vec![rule]);
    }
}

//! Earned trust: a model on this computer that keeps passing the user's own tests may apply its
//! change without the user pressing Apply, if the user switched that on. Only changes with an Undo.
//! Everything that can't be undone, is sent or costs money still asks, whatever is in this file.

use crate::maya::board::Thinking;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

/// Clean runs in a row before a model is trusted.
pub const RUNS: u32 = 20;
/// The check test: wrong answers it must catch, and right ones it may refuse.
const CATCH: f32 = 0.9;
const FALSE_ALARM: f32 = 0.2;

/// What one account's goals have shown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Trust {
    /// The user's switch. Off until they turn it on.
    #[serde(default)]
    pub apply: bool,
    /// Clean runs in a row for each model.
    #[serde(default)]
    pub runs: BTreeMap<String, u32>,
}

/// How a model did on the check test. Shared by everyone on this computer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bench {
    pub caught: f32,
    pub false_alarms: f32,
}

impl Bench {
    pub fn passed(&self) -> bool {
        self.caught >= CATCH && self.false_alarms <= FALSE_ALARM
    }
}

/// Only models on this computer earn trust.
/// shortcut: known by name, so new weights under an old name keep their record; use a hash of the files if that happens.
pub fn key(t: &Thinking) -> Option<String> {
    match t {
        Thinking::ThisComputer { model } => Some(format!("this computer: {model}")),
        Thinking::LocalServer { id, model } => Some(format!("local server {id}: {model}")),
        _ => None,
    }
}

static CHANGING: Mutex<()> = Mutex::new(());

/// A missing or damaged file means no trust.
fn read<T: Default + serde::de::DeserializeOwned>(path: &Path) -> T {
    std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn change<T: Default + Serialize + serde::de::DeserializeOwned>(dir: &Path, file: &str, f: impl FnOnce(&mut T)) -> Result<(), String> {
    let _guard = CHANGING.lock().map_err(|_| "Trust is locked. Restart Maya")?;
    let path = dir.join(file);
    let mut all: T = read(&path);
    f(&mut all);
    let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir).and_then(|()| std::fs::write(path, text)).map_err(|e| format!("Couldn't save: {e}"))
}

pub fn load(space: &Path) -> Trust {
    read(&space.join("trust.json"))
}

pub fn set_apply(space: &Path, on: bool) -> Result<(), String> {
    change(space, "trust.json", |t: &mut Trust| t.apply = on)
}

/// One more run judged by the user's tests. A single failure starts the count again.
pub fn record(space: &Path, model: &str, clean: bool) -> Result<(), String> {
    change(space, "trust.json", |t: &mut Trust| {
        let n = t.runs.entry(model.to_string()).or_default();
        *n = if clean { n.saturating_add(1) } else { 0 };
    })
}

pub fn bench(root: &Path, model: &str) -> Option<Bench> {
    read::<BTreeMap<String, Bench>>(&root.join("check_test.json")).get(model).copied()
}

pub fn save_bench(root: &Path, model: &str, b: Bench) -> Result<(), String> {
    change(root, "check_test.json", |all: &mut BTreeMap<String, Bench>| {
        all.insert(model.to_string(), b);
    })
}

pub fn earned(root: &Path, space: &Path, model: &str) -> bool {
    load(space).runs.get(model).is_some_and(|n| *n >= RUNS) && bench(root, model).is_some_and(|b| b.passed())
}

/// Whether this model's change may be applied without asking.
pub fn may_apply(root: &Path, space: &Path, model: &str) -> bool {
    load(space).apply && earned(root, space, model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trust_needs_the_test_the_runs_and_the_switch_and_one_failure_ends_it() {
        let dir = std::env::temp_dir().join(format!("maya_trust_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (root, space) = (dir.join("root"), dir.join("space"));
        let ok = || may_apply(&root, &space, "m");
        for _ in 0..RUNS {
            assert!(!ok());
            record(&space, "m", true).unwrap();
        }
        set_apply(&space, true).unwrap();
        assert!(!ok(), "the check test is missing");
        // What the small model really scored.
        save_bench(&root, "m", Bench { caught: 0.71, false_alarms: 0.04 }).unwrap();
        assert!(!ok());
        save_bench(&root, "m", Bench { caught: 1.0, false_alarms: 1.0 }).unwrap();
        assert!(!ok(), "refusing everything is no skill");
        save_bench(&root, "m", Bench { caught: 0.95, false_alarms: 0.05 }).unwrap();
        assert!(ok() && !may_apply(&root, &space, "other"));
        set_apply(&space, false).unwrap();
        assert!(!ok(), "the user's switch");
        set_apply(&space, true).unwrap();
        record(&space, "m", false).unwrap();
        record(&space, "m", true).unwrap();
        assert!(!ok(), "one failure starts again");
        std::fs::write(space.join("trust.json"), "{broken").unwrap();
        assert!(!ok(), "a damaged file is no trust");
        assert_eq!(key(&Thinking::Online { provider: "p".into(), model: "m".into() }), None);
        let _ = std::fs::remove_dir_all(dir);
    }
}

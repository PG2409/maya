//! Plans the user chose to keep. Nothing gets in here by itself: a plan must have led to a result
//! that passed its check the first time, and the user must say yes. Models are never changed.

use crate::maya::crypto::{hex, random_bytes};
use crate::maya::planner::{self, Part};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

const MAX: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub parts: Vec<Part>,
    /// How often it was used since, and how often the result passed its check the first time.
    #[serde(default)]
    pub used: u32,
    #[serde(default)]
    pub passed: u32,
}

static CHANGING: Mutex<()> = Mutex::new(());

pub fn load(space: &Path) -> Result<Vec<Skill>, String> {
    match std::fs::read_to_string(space.join("skills.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "Your saved plans can't be read".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Your saved plans can't be opened: {e}")),
    }
}

fn change(space: &Path, f: impl FnOnce(&mut Vec<Skill>) -> Result<(), String>) -> Result<(), String> {
    let _guard = CHANGING.lock().map_err(|_| "Your saved plans are locked. Restart Maya")?;
    let mut all = load(space)?;
    f(&mut all)?;
    let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
    super::save_file(&space.join("skills.json"), text).map_err(|e| format!("Couldn't save: {e}"))
}

pub fn keep(space: &Path, name: &str, parts: &[Part]) -> Result<(), String> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 60 || name.chars().any(char::is_control) {
        return Err("Give it a name of 1 to 60 characters".into());
    }
    // Any text: whether one is attached is asked again each time it is used.
    planner::check(parts, 1)?;
    let id = hex(&random_bytes(8)?);
    change(space, |all| {
        if all.iter().any(|s| s.name == name || s.parts == parts) {
            return Err("You already have a plan like this, or one with this name".into());
        }
        if all.len() >= MAX {
            return Err(format!("You can keep {MAX} plans. Remove one first."));
        }
        all.push(Skill { id, name: name.into(), parts: parts.to_vec(), used: 0, passed: 0 });
        Ok(())
    })
}

pub fn remove(space: &Path, id: &str) -> Result<(), String> {
    change(space, |all| {
        let before = all.len();
        all.retain(|s| s.id != id);
        if all.len() == before { Err("No such plan".into()) } else { Ok(()) }
    })
}

/// Grades one use of a saved plan. One that was removed meanwhile is nobody's business any more.
pub fn record(space: &Path, id: &str, passed: bool) -> Result<(), String> {
    change(space, |all| {
        if let Some(s) = all.iter_mut().find(|s| s.id == id) {
            s.used += 1;
            s.passed += u32::from(passed);
        }
        Ok(())
    })
}

//! Goals that start by themselves at a set time while Maya is open. One file per account.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

const DAY: i64 = 86_400;
const MAX: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Later {
    pub goal: String,
    /// Unix time in seconds.
    pub at: i64,
    /// Why it couldn't start. It isn't tried again until the user sets it again.
    #[serde(default)]
    pub problem: String,
    /// The bigger model it was left with; it is loaded for this goal only.
    #[serde(default)]
    pub model: Option<String>,
    /// It ran, and the user hasn't looked at it yet.
    #[serde(default)]
    pub ready: bool,
}

/// The next time this computer's clock shows `minutes` after midnight; now when there is none.
pub fn next(minutes: Option<u16>, now: i64, offset: i64) -> i64 {
    let Some(m) = minutes else { return now };
    let local = now + offset;
    let at = local.div_euclid(DAY) * DAY + i64::from(m) * 60;
    (if at > local { at } else { at + DAY }) - offset
}

/// "22:00" on this computer's clock.
pub fn clock(at: i64, offset: i64) -> String {
    let m = (at + offset).rem_euclid(DAY) / 60;
    format!("{:02}:{:02}", m / 60, m % 60)
}

static CHANGING: Mutex<()> = Mutex::new(());

pub fn load(space: &Path) -> Result<Vec<Later>, String> {
    match std::fs::read_to_string(space.join("later.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "The list of goals to run later can't be read".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("The list of goals to run later can't be opened: {e}")),
    }
}

fn change(space: &Path, f: impl FnOnce(&mut Vec<Later>) -> Result<(), String>) -> Result<(), String> {
    let _guard = CHANGING.lock().map_err(|_| "The list is locked. Restart Maya")?;
    let mut all = load(space)?;
    f(&mut all)?;
    let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
    super::save_file(&space.join("later.json"), text).map_err(|e| format!("Couldn't save: {e}"))
}

pub fn put(space: &Path, goal: &str, at: i64, model: Option<String>) -> Result<(), String> {
    change(space, |all| {
        all.retain(|l| l.goal != goal);
        if all.iter().filter(|l| !l.ready).count() >= MAX {
            return Err(format!("{MAX} goals are already waiting"));
        }
        all.push(Later { goal: goal.into(), at, problem: String::new(), model, ready: false });
        Ok(())
    })
}

/// A goal left with a bigger model has ended. It is announced until the user opens it.
pub fn finish(space: &Path, goal: &str) -> Result<(), String> {
    change(space, |all| {
        all.retain(|l| l.goal != goal);
        all.push(Later { goal: goal.into(), at: 0, problem: String::new(), model: None, ready: true });
        Ok(())
    })
}

pub fn remove(space: &Path, goal: &str) -> Result<(), String> {
    if !load(space)?.iter().any(|l| l.goal == goal) {
        return Ok(());
    }
    change(space, |all| {
        all.retain(|l| l.goal != goal);
        Ok(())
    })
}

/// The user has opened a goal, so it is no longer announced. One that still waits stays.
pub fn seen(space: &Path, goal: &str) -> Result<(), String> {
    if !load(space)?.iter().any(|l| l.goal == goal && l.ready) {
        return Ok(());
    }
    remove(space, goal)
}

pub fn fail(space: &Path, goal: &str, why: &str) -> Result<(), String> {
    change(space, |all| {
        all.iter_mut().filter(|l| l.goal == goal).for_each(|l| l.problem = why.into());
        Ok(())
    })
}

/// The one that has waited longest.
pub fn due(space: &Path, now: i64) -> Result<Option<Later>, String> {
    Ok(load(space)?.into_iter().filter(|l| !l.ready && l.problem.is_empty() && l.at <= now).min_by_key(|l| l.at))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_the_next_time_is_ahead_and_each_goal_waits_its_turn() {
        let ist = 19_800;
        let noon = 100 * DAY + 12 * 3600 - ist;
        assert_eq!(next(None, noon, ist), noon);
        assert_eq!(next(Some(13 * 60), noon, ist), noon + 3600);
        assert_eq!(next(Some(12 * 60), noon, ist), noon + DAY, "the same minute is tomorrow");
        assert_eq!(next(Some(0), noon, ist), noon + 12 * 3600);
        assert_eq!(clock(next(Some(1_325), noon, ist), ist), "22:05");

        let dir = std::env::temp_dir().join(format!("maya_later_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        put(&dir, "b", 20, None).unwrap();
        put(&dir, "a", 10, Some("big".into())).unwrap();
        assert_eq!(due(&dir, 30).unwrap().unwrap().model.as_deref(), Some("big"));
        assert_eq!(due(&dir, 5), Ok(None));
        assert_eq!(due(&dir, 30).unwrap().unwrap().goal, "a");
        fail(&dir, "a", "no model").unwrap();
        assert_eq!(due(&dir, 30).unwrap().unwrap().goal, "b", "a problem doesn't block the rest");
        put(&dir, "a", 15, None).unwrap();
        assert_eq!(due(&dir, 30).unwrap().unwrap().goal, "a", "set again");
        finish(&dir, "a").unwrap();
        assert_eq!(due(&dir, 30).unwrap().unwrap().goal, "b", "one that ran doesn't start again");
        remove(&dir, "a").unwrap();
        remove(&dir, "b").unwrap();
        std::fs::write(dir.join("later.json"), r#"[{"goal":"old","at":5}]"#).unwrap();
        assert_eq!(due(&dir, 30).unwrap().unwrap().model, None, "a list from an earlier Maya");
        remove(&dir, "old").unwrap();
        assert_eq!(load(&dir), Ok(Vec::new()));
        let _ = std::fs::remove_dir_all(dir);
    }
}

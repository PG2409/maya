//! Goals that start by themselves at a set time while Maya is open. One file per account.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

const DAY: i64 = 86_400;
const MAX: usize = 20;

/// What a goal waits for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Wait {
    /// A set time on this computer's clock.
    #[default]
    At,
    /// The internet: it is tried when the Offline Lock goes off, then 1, 5 and 15 minutes later, then every 15.
    Online,
}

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
    #[serde(default)]
    pub wait: Wait,
    /// Tries made so far, for a goal that waits for the internet.
    #[serde(default)]
    pub tries: u32,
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
        all.push(Later { goal: goal.into(), at, problem: String::new(), model, ready: false, wait: Wait::At, tries: 0 });
        Ok(())
    })
}

/// A goal left with a bigger model has ended. It is announced until the user opens it.
pub fn finish(space: &Path, goal: &str) -> Result<(), String> {
    change(space, |all| {
        all.retain(|l| l.goal != goal);
        all.push(Later { goal: goal.into(), at: 0, problem: String::new(), model: None, ready: true, wait: Wait::At, tries: 0 });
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
    Ok(load(space)?.into_iter().filter(|l| l.wait == Wait::At && !l.ready && l.problem.is_empty() && l.at <= now).min_by_key(|l| l.at))
}

/// Seconds to wait after `tries` failed tries: none the first time, then 1, 5 and 15 minutes, then every 15.
pub fn backoff(tries: u32) -> i64 {
    match tries {
        0 => 0,
        1 => 60,
        2 => 300,
        _ => 900,
    }
}

/// A goal that waits for the internet. Only goals that wait are ever tried again.
pub fn put_online(space: &Path, goal: &str, now: i64) -> Result<(), String> {
    change(space, |all| {
        if all.iter().any(|l| l.goal == goal && l.wait == Wait::Online) {
            return Ok(());
        }
        all.retain(|l| l.goal != goal);
        if all.iter().filter(|l| !l.ready).count() >= MAX {
            return Err(format!("{MAX} goals are already waiting"));
        }
        all.push(Later { goal: goal.into(), at: now, problem: String::new(), model: None, ready: false, wait: Wait::Online, tries: 0 });
        Ok(())
    })
}

/// The Offline Lock went off: everything that waits for the internet is tried now, and counts from the start.
pub fn lock_off(space: &Path, now: i64) -> Result<(), String> {
    change(space, |all| {
        all.iter_mut().filter(|l| l.wait == Wait::Online).for_each(|l| (l.at, l.tries) = (now, 0));
        Ok(())
    })
}

/// The one waiting for the internet that is due.
pub fn due_online(space: &Path, now: i64) -> Result<Option<Later>, String> {
    Ok(load(space)?.into_iter().filter(|l| l.wait == Wait::Online && l.at <= now).min_by_key(|l| l.at))
}

/// A try failed again: the next one comes later.
pub fn tried_again(space: &Path, goal: &str, now: i64) -> Result<(), String> {
    change(space, |all| {
        for l in all.iter_mut().filter(|l| l.goal == goal && l.wait == Wait::Online) {
            l.tries += 1;
            l.at = now + backoff(l.tries);
        }
        Ok(())
    })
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

    #[test]
    fn test_a_goal_waiting_for_the_internet_is_tried_when_the_lock_goes_off_then_later_and_later() {
        let dir = std::env::temp_dir().join(format!("maya_later_online_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!([0, 1, 2, 3, 9].map(backoff), [0, 60, 300, 900, 900]);
        put_online(&dir, "g", 1_000).unwrap();
        put(&dir, "timed", 50, None).unwrap();
        assert_eq!(due(&dir, 2_000).unwrap().unwrap().goal, "timed", "a goal waiting for the internet never starts by the clock");
        assert_eq!(due_online(&dir, 1_000).unwrap().unwrap().goal, "g");
        tried_again(&dir, "g", 1_000).unwrap();
        assert_eq!(due_online(&dir, 1_059), Ok(None));
        tried_again(&dir, "g", 1_060).unwrap();
        assert_eq!(due_online(&dir, 1_359), Ok(None));
        assert_eq!(due_online(&dir, 1_360).unwrap().unwrap().tries, 2);
        lock_off(&dir, 5_000).unwrap();
        let again = due_online(&dir, 5_000).unwrap().unwrap();
        assert_eq!((again.tries, again.at), (0, 5_000), "the lock going off starts the count again");
        put_online(&dir, "g", 6_000).unwrap();
        assert_eq!(load(&dir).unwrap().len(), 2, "put twice, waits once");
        std::fs::write(dir.join("later.json"), r#"[{"goal":"old","at":5}]"#).unwrap();
        assert_eq!(load(&dir).unwrap()[0].wait, Wait::At, "a list from an earlier Maya");
        let _ = std::fs::remove_dir_all(dir);
    }
}

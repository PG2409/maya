//! What online models cost, and where it stops. Prices are what the user typed in, so the totals
//! are estimates, not a bill.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

const MONTH_SECS: u64 = 30 * 86_400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Caps {
    pub per_goal_cents: Option<f32>,
    /// Counted over the last 30 days.
    pub per_month_cents: Option<f32>,
}

#[derive(Serialize, Deserialize)]
struct Line {
    unix: u64,
    /// Empty for chat.
    #[serde(default)]
    goal: String,
    cents: f32,
}

/// No file means no caps. A file that can't be read blocks spending rather than lifting the cap.
pub fn load_caps(dir: &Path) -> Result<Caps, String> {
    let bad = || "The spending limits can't be read. Save them again in Settings".to_string();
    match std::fs::read_to_string(dir.join("caps.json")) {
        Ok(text) => serde_json::from_str(&text).map_err(|_| bad()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Caps::default()),
        Err(_) => Err(bad()),
    }
}

pub fn save_caps(dir: &Path, caps: &Caps) -> Result<(), String> {
    let ok = |c: Option<f32>| c.is_none_or(|c| c.is_finite() && c >= 0.0);
    if !ok(caps.per_goal_cents) || !ok(caps.per_month_cents) {
        return Err("A limit is a number of cents, 0 or more".into());
    }
    let text = serde_json::to_string(caps).map_err(|e| e.to_string())?;
    super::save_file(&dir.join("caps.json"), text).map_err(|e| format!("Couldn't save the limits: {e}"))
}

pub fn cost(price_per_1k: f32, tokens: usize) -> f32 {
    price_per_1k * tokens as f32 / 1000.0
}

static SPEND_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A record that can't be read is an error: "nothing spent" would lift the cap.
fn lines(dir: &Path) -> Result<Vec<Line>, String> {
    match std::fs::read_to_string(dir.join("spend.jsonl")) {
        Ok(text) => {
            let mut out = Vec::new();
            for (i, l) in text.lines().enumerate() {
                if l.trim().is_empty() {
                    continue;
                }
                let parsed: Line = serde_json::from_str(l)
                    .map_err(|e| format!("Spend record line {} is damaged: {e}", i + 1))?;
                if !parsed.cents.is_finite() || parsed.cents < 0.0 {
                    return Err(format!("Spend record line {} has an invalid amount", i + 1));
                }
                out.push(parsed);
            }
            Ok(out)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("The record of what was spent can't be read: {e}")),
    }
}

pub fn month_total(dir: &Path, now: u64) -> Result<f32, String> {
    Ok(lines(dir)?.iter().filter(|l| now.saturating_sub(l.unix) < MONTH_SECS).map(|l| l.cents).sum())
}

pub fn goal_total(dir: &Path, goal: &str) -> Result<f32, String> {
    Ok(lines(dir)?.iter().filter(|l| l.goal == goal).map(|l| l.cents).sum())
}

/// Asked before a call leaves, with the most it could cost. `goal` is empty for chat. `held` is what
/// calls of this goal that are still under way could cost.
pub fn allow(dir: &Path, now: u64, goal: &str, held: f32, price: Option<f32>, tokens: usize) -> Result<(), String> {
    let _g = SPEND_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let caps = load_caps(dir)?;
    if caps.per_goal_cents.is_none() && caps.per_month_cents.is_none() {
        return Ok(());
    }
    let price = price.ok_or("A spending limit is set, but this model has no price. Enter it in Settings")?;
    let next = held + cost(price, tokens);
    if !next.is_finite() || next < 0.0 {
        return Err("Invalid spending estimate".into());
    }
    if let Some(cap) = caps.per_goal_cents {
        let spent = if goal.is_empty() { 0.0 } else { goal_total(dir, goal)? };
        if spent + next > cap {
            return Err("This would pass your spending limit for one goal. Raise it in Settings to carry on".into());
        }
    }
    if let Some(cap) = caps.per_month_cents {
        if month_total(dir, now)? + next > cap {
            return Err("This would pass your spending limit for the month. Raise it in Settings to carry on".into());
        }
    }
    Ok(())
}

pub fn record(dir: &Path, now: u64, goal: &str, cents: f32) -> Result<(), String> {
    if !cents.is_finite() || cents < 0.0 {
        return Err("Invalid cost amount".into());
    }
    let _g = SPEND_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let line = serde_json::to_string(&Line { unix: now, goal: goal.to_string(), cents }).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("spend.jsonl")).map_err(|e| e.to_string())?;
    // One write, so lines from calls that end together never mix.
    file.write_all(format!("{line}\n").as_bytes()).map_err(|e| format!("Couldn't record the cost: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_the_caps_stop_spending_and_old_costs_drop_off() {
        let dir = std::env::temp_dir().join(format!("maya_spend_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let now = 100 * 86_400;
        assert!(allow(&dir, now, "", 0.0, None, 1_000_000).is_ok(), "no cap, no price needed");
        save_caps(&dir, &Caps { per_goal_cents: Some(5.0), per_month_cents: Some(8.0) }).unwrap();
        assert!(allow(&dir, now, "", 0.0, None, 1).unwrap_err().contains("price"));
        assert!(allow(&dir, now, "", 0.0, Some(1.0), 4_000).is_ok());
        assert!(allow(&dir, now, "", 4.0, Some(1.0), 4_000).is_err(), "a call under way counts");
        record(&dir, now - 31 * 86_400, "old", 100.0).unwrap();
        record(&dir, now - 86_400, "g", 6.0).unwrap();
        assert!(allow(&dir, now, "g", 0.0, Some(1.0), 1).unwrap_err().contains("one goal"));
        assert!((goal_total(&dir, "g").unwrap() - 6.0).abs() < 1e-3);
        assert!((month_total(&dir, now).unwrap() - 6.0).abs() < 1e-3);
        assert!(allow(&dir, now, "", 0.0, Some(1.0), 4_000).unwrap_err().contains("month"));
        assert!(save_caps(&dir, &Caps { per_goal_cents: Some(-1.0), per_month_cents: None }).is_err());
        save_caps(&dir, &Caps { per_goal_cents: None, per_month_cents: Some(100.0) }).unwrap();
        std::fs::write(dir.join("spend.jsonl"), [0xff, 0xfe, b'\n']).unwrap();
        assert!(allow(&dir, now, "", 0.0, Some(1.0), 1).is_err(), "what was spent is unknown, so the cap holds");
        std::fs::write(dir.join("caps.json"), "{broken").unwrap();
        assert!(allow(&dir, now, "", 0.0, Some(1.0), 1).is_err(), "a damaged file never lifts the cap");
        let _ = std::fs::remove_dir_all(dir);
    }
}

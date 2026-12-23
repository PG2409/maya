//! Offline, online or hybrid: where a model call may run. Chosen per personal account, and once for
//! the whole office by an administrator.

use crate::maya::accounts::AccountKind;
use crate::maya::board::Thinking;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunMode {
    #[default]
    Offline,
    Online,
    Hybrid,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunSettings {
    pub mode: RunMode,
    /// Also blocks every other use of the internet for models.
    #[serde(default)]
    pub no_internet: bool,
}

pub fn allows(s: &RunSettings, t: &Thinking) -> Result<(), &'static str> {
    let away = matches!(t, Thinking::MyServer { .. } | Thinking::Online { .. });
    if away && s.no_internet {
        return Err("\"No internet at all\" is on, so nothing can leave this computer");
    }
    match (s.mode, t) {
        (RunMode::Offline, _) if away => Err("Maya is set to work offline, so nothing can leave this computer"),
        (RunMode::Online, Thinking::ThisComputer { .. } | Thinking::LocalServer { .. }) => {
            Err("Maya is set to work online, so no model runs on this computer")
        }
        _ => Ok(()),
    }
}

fn path(root: &Path, kind: AccountKind, space: &Path) -> PathBuf {
    match kind {
        AccountKind::Personal => space.join("run_mode.json"),
        AccountKind::Office => root.join("spaces").join("office").join("_org").join("run_mode.json"),
    }
}

/// Whether anyone has answered "where should AI run" yet.
pub fn chosen(root: &Path, kind: AccountKind, space: &Path) -> bool {
    path(root, kind, space).is_file()
}

/// A missing or damaged file means offline: Maya never goes online by accident.
pub fn load(root: &Path, kind: AccountKind, space: &Path) -> RunSettings {
    std::fs::read_to_string(path(root, kind, space))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save(root: &Path, kind: AccountKind, space: &Path, s: &RunSettings) -> Result<(), String> {
    let p = path(root, kind, space);
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't save the setting: {e}"))?;
    }
    let text = serde_json::to_string(s).map_err(|e| e.to_string())?;
    std::fs::write(p, text).map_err(|e| format!("Couldn't save the setting: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_each_mode_allows_only_its_places() {
        let m = String::from("m");
        let places = [
            Thinking::None,
            Thinking::ThisComputer { model: m.clone() },
            Thinking::MyServer { id: "s".into(), model: m.clone() },
            Thinking::Online { provider: "p".into(), model: m },
        ];
        for (mode, want) in [
            (RunMode::Offline, [true, true, false, false]),
            (RunMode::Online, [true, false, true, true]),
            (RunMode::Hybrid, [true, true, true, true]),
        ] {
            let got: Vec<bool> = places.iter().map(|p| allows(&RunSettings { mode, no_internet: false }, p).is_ok()).collect();
            assert_eq!(got, want, "{mode:?}");
            let cut: Vec<bool> = places[2..].iter().map(|p| allows(&RunSettings { mode, no_internet: true }, p).is_ok()).collect();
            assert_eq!(cut, [false, false], "{mode:?} with no internet");
        }
    }

    #[test]
    fn test_a_damaged_settings_file_means_offline() {
        let dir = std::env::temp_dir().join(format!("maya_mode_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("run_mode.json"), "{not json").unwrap();
        assert_eq!(load(&dir, AccountKind::Personal, &dir), RunSettings::default());
        assert_eq!(RunSettings::default().mode, RunMode::Offline);
        let _ = std::fs::remove_dir_all(dir);
    }
}

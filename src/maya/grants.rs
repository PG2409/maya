//! Remembered desktop open grants per personal account (`allowed.json` in the account's space).
//! Opening folders, apps and websites and looking at the screen can be remembered (a look still
//! happens only when the user asks about the screen); web searches, news, computer control, drafts
//! and sending always ask.

use crate::maya::computer::Action;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Grant {
    pub key: String,
    pub name: String,
    pub at: i64,
}

fn url_host(u: &str) -> Option<String> {
    let rest = u.strip_prefix("https://").or_else(|| u.strip_prefix("http://")).unwrap_or(u);
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let host = rest[..end].trim().to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

/// Stable identifier for an action that may be remembered after its first Allow, or None if it
/// must ask every time.
pub fn key(a: &Action) -> Option<String> {
    match a {
        Action::Folder(label, _) => Some(format!("folder:{label}")),
        Action::App(label, ..) => Some(format!("app:{label}")),
        Action::Installed(_, id) => (!id.is_empty()).then(|| format!("app:{id}")),
        Action::Url(u) => url_host(u).map(|h| format!("site:{h}")),
        Action::YouTube(_) => Some("site:www.youtube.com".into()),
        Action::Screen => Some("screen".into()),
        Action::Search(_) | Action::News(_) | Action::Control(_) | Action::Draft(_) | Action::Approve(_) => None,
    }
}

/// Plain name shown on the card ("Maya won't ask again for <name>") and in Settings.
pub fn label(a: &Action) -> Option<String> {
    match a {
        Action::Folder(label, _) | Action::App(label, ..) => Some((*label).to_string()),
        Action::Installed(name, id) => (!id.is_empty()).then(|| name.clone()),
        Action::Url(u) => url_host(u),
        Action::YouTube(_) => Some("YouTube".into()),
        Action::Screen => Some("looking at your screen when you ask about it".into()),
        Action::Search(_) | Action::News(_) | Action::Control(_) | Action::Draft(_) | Action::Approve(_) => None,
    }
}

fn path(space: &Path) -> std::path::PathBuf {
    space.join("allowed.json")
}

pub fn load(space: &Path) -> Vec<Grant> {
    std::fs::read(path(space))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Vec<Grant>>(&bytes).ok())
        .unwrap_or_default()
}

pub fn has(space: &Path, grant_key: &str) -> bool {
    load(space).iter().any(|g| g.key == grant_key)
}

static GRANTS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn add(space: &Path, g: Grant) -> Result<(), String> {
    let _g = GRANTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = load(space);
    list.retain(|x| x.key != g.key);
    list.push(g);
    let bytes = serde_json::to_vec_pretty(&list).map_err(|e| e.to_string())?;
    crate::maya::save_file(&path(space), bytes).map_err(|e| e.to_string())
}

pub fn forget(space: &Path, grant_key: &str) -> Result<(), String> {
    let _g = GRANTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = load(space);
    list.retain(|x| x.key != grant_key);
    let bytes = serde_json::to_vec_pretty(&list).map_err(|e| e.to_string())?;
    crate::maya::save_file(&path(space), bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_opening_things_and_looking_can_be_remembered() {
        assert_eq!(key(&Action::Folder("Downloads", "Downloads")).as_deref(), Some("folder:Downloads"));
        assert_eq!(key(&Action::App("Notepad", "notepad.exe", "")).as_deref(), Some("app:Notepad"));
        assert_eq!(key(&Action::Installed("WhatsApp".into(), "WA!App".into())).as_deref(), Some("app:WA!App"));
        assert_eq!(key(&Action::Url("https://GitHub.com/a".into())).as_deref(), Some("site:github.com"));
        assert_eq!(key(&Action::Url("https://github.com/b".into())).as_deref(), Some("site:github.com"));
        assert_ne!(key(&Action::Url("https://github.com.evil.example".into())), key(&Action::Url("https://GitHub.com/a".into())));
        assert_eq!(key(&Action::YouTube("vyuk".into())).as_deref(), Some("site:www.youtube.com"));
        assert_eq!(key(&Action::Search("rust".into())), None);
        assert_eq!(key(&Action::News(None)), None);
        assert_eq!(key(&Action::Screen).as_deref(), Some("screen"));
        assert_eq!(key(&Action::Draft(Default::default())), None);
        assert_eq!(key(&Action::Approve(Default::default())), None, "sending is asked for every time");
        assert_eq!(key(&Action::Control("open notepad".into())), None);
    }

    #[test]
    fn test_a_damaged_list_means_ask_again() {
        let dir = std::env::temp_dir().join(format!("maya_grants_damaged_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("allowed.json"), "{not valid json").unwrap();
        assert!(load(&dir).is_empty());
        add(&dir, Grant { key: "folder:Downloads".into(), name: "Downloads".into(), at: 100 }).unwrap();
        assert_eq!(load(&dir).len(), 1);
        forget(&dir, "folder:Downloads").unwrap();
        assert!(load(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

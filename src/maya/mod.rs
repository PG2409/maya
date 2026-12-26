//! Maya cognitive & affect-aware routing layer (`Graph1`), and the
//! Maya App (accounts, privacy gateway, model plan, jobs, office hub, Neel + Vak, voice, web UI).

pub mod accounts;
pub mod agents;
pub mod board;
pub mod app;
pub mod computer;
pub mod control;
pub mod crypto;
pub mod desktop;
pub mod dispatch;
pub mod download;
pub mod drive;
pub mod gateway;
pub mod grants;
pub mod harness;
pub mod hud;
pub mod graph1;
pub mod hub;
pub mod media;
pub mod models;
pub mod online;
pub mod supervise;
pub mod swarm;
pub mod tools;
pub mod spend;
pub mod advice;
pub mod keys;
pub mod later;
pub mod log;
pub(crate) mod neel;
pub mod omni;
pub mod otp;
pub mod passkey;
pub mod taste;
pub mod trust;
pub mod planner;
pub mod project;
pub mod recipes;
pub mod provider_router;
pub mod run_mode;
pub mod screen;
pub mod scrub;
pub(crate) mod services;
pub mod setup;
pub mod shree;
pub mod skills;
pub mod style;
pub(crate) mod vak;
pub mod voice;

/// Replaces a settings file whole: a crash or a full disk leaves the old one, never half of a new one.
pub(crate) fn save_file(path: &std::path::Path, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Its own name each time, so two saves at once never write into each other's copy.
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_a_failed_save_keeps_the_old_file_and_leaves_nothing_behind() {
        let dir = std::env::temp_dir().join(format!("maya_save_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        super::save_file(&dir.join("a.json"), "one").unwrap();
        super::save_file(&dir.join("a.json"), "two").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("a.json")).unwrap(), "two");
        // A folder can't be replaced by a file, so this save fails at the last step.
        std::fs::create_dir_all(dir.join("b.json/kept")).unwrap();
        assert!(super::save_file(&dir.join("b.json"), "x").is_err());
        assert!(dir.join("b.json/kept").is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }
}

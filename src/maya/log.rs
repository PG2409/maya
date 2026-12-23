//! One small log file, so an error or a crash can be explained afterwards. It never holds what the
//! user said or typed: only error text, start, stop, and where a panic happened.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_BYTES: u64 = 1024 * 1024;

static FILE: OnceLock<PathBuf> = OnceLock::new();
static WRITE: Mutex<()> = Mutex::new(());

/// Adds one line to `path`; at `max_bytes` the file becomes `.old.log` and a new one starts.
fn append(path: &Path, max_bytes: u64, msg: &str) {
    let _one = WRITE.lock().unwrap_or_else(|e| e.into_inner());
    if std::fs::metadata(path).is_ok_and(|m| m.len() >= max_bytes) {
        let _ = std::fs::rename(path, path.with_extension("old.log"));
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{secs} [{}] {}", std::process::id(), msg.replace(['\r', '\n'], " "));
    }
}

/// Starts logging to `path`, including panics on any thread.
pub fn start(path: PathBuf) {
    if FILE.set(path).is_err() {
        return;
    }
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Only the place: a formatted panic message can quote the user's text.
        note(&format!("panic at {}", info.location().map_or_else(|| "?".to_string(), ToString::to_string)));
        before(info);
    }));
}

/// Keeps a line in the log file without printing it.
pub fn note(msg: &str) {
    if let Some(path) = FILE.get() {
        append(path, MAX_BYTES, msg);
    }
}

/// Prints an error and keeps it in the log file.
pub fn error(msg: &str) {
    eprintln!("{msg}");
    note(msg);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_log_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d.join("maya.log")
    }

    #[test]
    fn test_lines_are_kept_and_the_file_stays_small() {
        let p = tmp("size");
        append(&p, 100, "first\nline");
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.trim_end().ends_with("first line") && text.lines().count() == 1, "{text}");
        for i in 0..50 {
            append(&p, 100, &format!("message {i}"));
        }
        assert!(std::fs::metadata(&p).unwrap().len() < 200, "a new file starts at the limit");
        assert!(std::fs::read_to_string(&p).unwrap().contains("message 49"));
        assert!(p.with_extension("old.log").is_file(), "the previous file is kept");
    }

    #[test]
    fn test_a_panic_is_logged_without_user_text() {
        let p = tmp("panic");
        start(p.clone());
        let secret = String::from("my private words");
        let _ = std::thread::spawn(move || panic!("bad input: {secret}")).join();
        error("generation failed: test");
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.contains("panic at") && text.contains("log.rs"), "{text}");
        assert!(text.contains("generation failed: test"));
        assert!(!text.contains("private words"), "{text}");
    }
}

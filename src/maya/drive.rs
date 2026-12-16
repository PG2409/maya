//! Maya Drive: files kept on this laptop, per space. Personal and office "My files" live in the
//! account's space; office "Team folders" live in the shared org folder. Nothing here is sent
//! anywhere; AI features read a file only when the user asks.
//!
//! Every path from a request is checked component by component: no `..`, no drive letters, no
//! Windows-reserved characters, and no symlinks, so a request can never reach outside its root.

use serde::Serialize;
use std::path::{Path, PathBuf};

/// Text files the IDE opens and the bug locator reads.
const TEXT_EXT: [&str; 27] = [
    "py", "js", "mjs", "ts", "tsx", "jsx", "rs", "html", "htm", "css", "scss", "json", "md", "txt", "toml", "yaml", "yml", "go",
    "java", "c", "cpp", "h", "cs", "php", "rb", "sh", "sql",
];
const SKIP_DIRS: [&str; 12] = [".git", "node_modules", "target", "venv", ".venv", "__pycache__", "dist", "build", ".next", ".trash", ".idea", ".vscode"];
pub const MAX_TEXT_BYTES: u64 = 200_000;
const TRASH: &str = ".trash";

#[derive(Debug, Serialize, PartialEq)]
pub struct Entry {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub modified: u64,
}

pub fn valid_name(name: &str) -> bool {
    (1..=120).contains(&name.chars().count())
        && name != "."
        && name != ".."
        && !name.ends_with('.')
        && !name.ends_with(' ')
        && !name.chars().any(|c| c.is_control() || "<>:\"/\\|?*".contains(c))
}

/// `base` joined with a `/`-separated relative path, refusing anything that could leave `base`.
pub fn resolve(base: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut p = base.to_path_buf();
    for part in rel.split('/').filter(|s| !s.is_empty()) {
        if !valid_name(part) {
            return Err(format!("Invalid name: {part}"));
        }
        p.push(part);
        if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err("Links are not followed".into());
        }
    }
    Ok(p)
}

fn modified(m: &std::fs::Metadata) -> u64 {
    m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

/// Folder contents, folders first, then by name. The trash is hidden.
pub fn list(base: &Path, rel: &str) -> Result<Vec<Entry>, String> {
    let dir = resolve(base, rel)?;
    if !dir.exists() && rel.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir(&dir).map_err(|e| format!("Cannot open folder: {e}"))?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Ok(m) = std::fs::symlink_metadata(e.path()) else { continue };
        if name == TRASH || m.file_type().is_symlink() {
            continue;
        }
        out.push(Entry { name, dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, modified: modified(&m) });
    }
    out.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    Ok(out)
}

/// Stores an uploaded file. An existing name gets " (2)", " (3)", ... so nothing is overwritten.
pub fn save(base: &Path, rel_dir: &str, name: &str, bytes: &[u8]) -> Result<String, String> {
    if !valid_name(name) {
        return Err("Invalid file name".into());
    }
    let dir = resolve(base, rel_dir)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create folder: {e}"))?;
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_string(), format!(".{e}")),
        _ => (name.to_string(), String::new()),
    };
    for n in 1..1000 {
        let candidate = if n == 1 { name.to_string() } else { format!("{stem} ({n}){ext}") };
        let p = dir.join(&candidate);
        // create_new fails if the file exists, so two uploads cannot race onto one name.
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(mut f) => {
                use std::io::Write;
                return f.write_all(bytes).map(|()| candidate).map_err(|e| format!("Cannot write file: {e}"));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Cannot write file: {e}")),
        }
    }
    Err("Too many files with this name".into())
}

pub fn mkdir(base: &Path, rel_dir: &str, name: &str) -> Result<(), String> {
    if !valid_name(name) {
        return Err("Invalid folder name".into());
    }
    let p = resolve(base, rel_dir)?.join(name);
    if p.exists() {
        return Err("A file or folder with this name already exists".into());
    }
    std::fs::create_dir_all(p).map_err(|e| format!("Cannot create folder: {e}"))
}

/// Moves a file or folder into the hidden trash instead of deleting it.
pub fn trash(base: &Path, rel: &str) -> Result<(), String> {
    let p = resolve(base, rel)?;
    if rel.trim_matches('/').is_empty() || !p.exists() {
        return Err("Nothing to delete".into());
    }
    let bin = base.join(TRASH);
    std::fs::create_dir_all(&bin).map_err(|e| format!("Cannot create trash: {e}"))?;
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    std::fs::rename(&p, bin.join(format!("{stamp}-{name}"))).map_err(|e| format!("Cannot move to trash: {e}"))
}

pub fn read_bytes(base: &Path, rel: &str, max: u64) -> Result<Vec<u8>, String> {
    let p = resolve(base, rel)?;
    let m = std::fs::metadata(&p).map_err(|_| "File not found".to_string())?;
    if !m.is_file() {
        return Err("Not a file".into());
    }
    if m.len() > max {
        return Err(format!("File is larger than {} KB", max / 1000));
    }
    std::fs::read(&p).map_err(|e| format!("Cannot read file: {e}"))
}

/// A text file's content, or None when it is not UTF-8 text.
pub fn read_text(base: &Path, rel: &str) -> Result<Option<String>, String> {
    read_bytes(base, rel, MAX_TEXT_BYTES).map(|b| String::from_utf8(b).ok())
}

pub fn is_text_path(rel: &str) -> bool {
    rel.rsplit_once('.').is_some_and(|(_, e)| TEXT_EXT.contains(&e.to_ascii_lowercase().as_str()))
}

/// Replaces an existing text file, only if it still has the content the user saw (`expect`),
/// so an edit made elsewhere in the meantime is never silently overwritten.
pub fn write_text(base: &Path, rel: &str, text: &str, expect: &str) -> Result<(), String> {
    if !is_text_path(rel) {
        return Err("Only text and code files can be written".into());
    }
    let current = read_text(base, rel)?.ok_or("Not a text file")?;
    if current != expect {
        return Err("The file changed since you opened it; reopen it first".into());
    }
    let p = resolve(base, rel)?;
    let tmp = p.with_extension("maya-tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("Cannot write file: {e}"))?;
    std::fs::rename(&tmp, &p).map_err(|e| format!("Cannot replace file: {e}"))
}

/// Text and code files under `base` (relative, `/`-separated), for the IDE explorer.
pub fn tree(base: &Path, max_files: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![(base.to_path_buf(), String::new(), 0usize)];
    while let Some((dir, rel, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() || !valid_name(&name) {
                continue;
            }
            let child = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            if ft.is_dir() {
                if depth < 8 && !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push((e.path(), child, depth + 1));
                }
            } else if is_text_path(&name) {
                out.push(child);
                if out.len() >= max_files {
                    out.sort();
                    return out;
                }
            }
        }
    }
    out.sort();
    out
}

const STOP: [&str; 24] = [
    "the", "and", "for", "with", "that", "this", "when", "from", "find", "bug", "fix", "not", "does", "doesn", "should", "my", "page",
    "site", "website", "code", "wrong", "error", "it's", "isn",
];

/// Ranks files by how well they match a bug description: words that appear in the path count
/// most, then words in the content. A cheap local index; nothing leaves the laptop.
pub fn locate(base: &Path, query: &str, max: usize) -> Vec<(String, u32, Vec<String>)> {
    let terms: Vec<String> = query
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 3 && !STOP.contains(t))
        .map(str::to_string)
        .collect();
    if terms.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(String, u32, Vec<String>)> = tree(base, 2000)
        .into_iter()
        .filter_map(|rel| {
            let text = read_text(base, &rel).ok().flatten()?.to_lowercase();
            let path = rel.to_lowercase();
            let mut score = 0;
            let mut hits = Vec::new();
            for t in &terms {
                let n = u32::try_from(text.matches(t.as_str()).count().min(5)).unwrap_or(5) + if path.contains(t.as_str()) { 6 } else { 0 };
                if n > 0 {
                    score += n;
                    hits.push(t.clone());
                }
            }
            (score > 0).then_some((rel, score, hits))
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(max);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_drive_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_paths_cannot_escape() {
        let base = tmp("escape");
        for bad in ["..", "../x", "a/../../x", "C:", "a\\b", "x:y", "con?", "dot."] {
            assert!(resolve(&base, bad).is_err(), "{bad}");
        }
        assert_eq!(resolve(&base, "a/b.txt").unwrap(), base.join("a").join("b.txt"));
        assert_eq!(resolve(&base, "").unwrap(), base);
    }

    #[test]
    fn test_save_list_trash_write() {
        let base = tmp("ops");
        assert_eq!(save(&base, "", "notes.md", b"hello").unwrap(), "notes.md");
        assert_eq!(save(&base, "", "notes.md", b"again").unwrap(), "notes (2).md", "never overwrites");
        mkdir(&base, "", "site").unwrap();
        assert!(mkdir(&base, "", "site").is_err());
        save(&base, "site", "app.js", b"function addToCart(item) { cart.push(item) }").unwrap();
        let names: Vec<String> = list(&base, "").unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["site", "notes (2).md", "notes.md"]);

        assert_eq!(tree(&base, 10), ["notes (2).md", "notes.md", "site/app.js"]);
        let hits = locate(&base, "the add to cart button does nothing", 3);
        assert_eq!(hits[0].0, "site/app.js");

        assert!(write_text(&base, "site/app.js", "x", "stale content").is_err(), "refuses when the file changed");
        write_text(&base, "site/app.js", "fixed", "function addToCart(item) { cart.push(item) }").unwrap();
        assert_eq!(read_text(&base, "site/app.js").unwrap().unwrap(), "fixed");

        trash(&base, "notes.md").unwrap();
        assert!(!list(&base, "").unwrap().iter().any(|e| e.name == "notes.md" || e.name == ".trash"));
        assert!(trash(&base, "").is_err(), "the root cannot be trashed");
    }
}

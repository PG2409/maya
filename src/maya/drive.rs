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
/// Team folder confidentiality flags (hidden from listings).
const META: &str = ".maya-meta.json";

#[derive(Debug, Serialize, PartialEq)]
pub struct Entry {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub modified: u64,
}

pub fn is_reserved_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    low == TRASH || low.starts_with(".maya-")
}

/// `con`, `nul.txt`, `COM1` and the like open a device on Windows, not a file.
pub fn is_windows_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").trim_end().to_lowercase();
    matches!(stem.as_str(), "con" | "prn" | "aux" | "nul" | "conin$" | "conout$" | "clock$")
        || ((stem.starts_with("com") || stem.starts_with("lpt"))
            && stem.chars().count() == 4
            && stem.chars().nth(3).is_some_and(|c| c.is_ascii_digit() || matches!(c, '\u{00b9}' | '\u{00b2}' | '\u{00b3}')))
}

fn is_reparse_point(m: &std::fs::Metadata) -> bool {
    if m.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

pub fn valid_name(name: &str) -> bool {
    (1..=120).contains(&name.chars().count())
        && name != "."
        && name != ".."
        && !name.ends_with('.')
        && !name.ends_with(' ')
        && !is_reserved_name(name)
        && !is_windows_device(name)
        && !name.chars().any(|c| c.is_control() || "<>:\"/\\|?*".contains(c))
}

/// `base` joined with a `/`-separated relative path, refusing anything that could leave `base`.
pub fn resolve(base: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut p = base.to_path_buf();
    let canon_base = std::fs::canonicalize(base).ok();
    for part in rel.split('/').filter(|s| !s.is_empty()) {
        if !valid_name(part) {
            return Err(format!("Invalid name: {part}"));
        }
        p.push(part);
        if std::fs::symlink_metadata(&p).is_ok_and(|m| is_reparse_point(&m)) {
            return Err("Links are not followed".into());
        }
        if p.exists() {
            let Some(cb) = &canon_base else {
                return Err("Cannot verify base folder".into());
            };
            let canon_p = std::fs::canonicalize(&p).map_err(|_| "Cannot verify path".to_string())?;
            let rel_canon = canon_p
                .strip_prefix(cb)
                .map_err(|_| "Path leaves folder".to_string())?;
            for c in rel_canon.components() {
                if let std::path::Component::Normal(name) = c {
                    let s = name.to_string_lossy();
                    if is_reserved_name(&s) {
                        return Err(format!("Invalid name: {s}"));
                    }
                }
            }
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
        if is_reserved_name(&name) || is_reparse_point(&m) {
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
        let _one = marks_lock();
        // create_new fails if the file exists, so two uploads cannot race onto one name.
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(bytes).map_err(|e| format!("Cannot write file: {e}"))?;
                let rel_norm = norm(rel_dir);
                let cand_rel = if rel_norm.is_empty() {
                    candidate.clone()
                } else {
                    format!("{rel_norm}/{candidate}")
                };
                let key = canonical_meta_key(base, &cand_rel);
                clear_meta_entries(base, &key, false)?;
                return Ok(candidate);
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
    let _one = marks_lock();
    let p = resolve(base, rel_dir)?.join(name);
    if p.exists() {
        return Err("A file or folder with this name already exists".into());
    }
    std::fs::create_dir_all(&p).map_err(|e| format!("Cannot create folder: {e}"))?;
    let rel_norm = norm(rel_dir);
    let dir_rel = if rel_norm.is_empty() {
        name.to_string()
    } else {
        format!("{rel_norm}/{name}")
    };
    let key = canonical_meta_key(base, &dir_rel);
    clear_meta_entries(base, &key, false)
}

/// Moves a file or folder into the hidden trash instead of deleting it, saving its marks for restore.
pub fn trash(base: &Path, rel: &str) -> Result<(), String> {
    let _one = marks_lock();
    let p = resolve(base, rel)?;
    if rel.trim_matches('/').is_empty() || !p.exists() {
        return Err("Nothing to delete".into());
    }
    let key = canonical_meta_key(base, rel);
    let was_conf = confidential(base, rel);
    let prefix = format!("{key}/");
    let meta = load_meta_checked(base)?;
    let child_marks: std::collections::BTreeMap<String, bool> = meta
        .iter()
        .filter_map(|(k, &v)| k.strip_prefix(&prefix).map(|sub| (sub.to_string(), v)))
        .collect();
    let bin = base.join(TRASH);
    std::fs::create_dir_all(&bin).map_err(|e| format!("Cannot create trash: {e}"))?;
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let is_dir = p.is_dir();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    static TRASH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TRASH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let trash_id = format!("{stamp}-{seq}-{name}");
    let mut tmanifest = load_trash_manifest_checked(base)?;
    std::fs::rename(&p, bin.join(&trash_id)).map_err(|e| format!("Cannot move to trash: {e}"))?;
    tmanifest.insert(
        trash_id.clone(),
        TrashMeta {
            orig_rel: norm(rel),
            name,
            dir: is_dir,
            confidential: was_conf,
            child_marks,
        },
    );
    if let Err(e) = save_trash_manifest(base, &tmanifest) {
        let _ = std::fs::rename(bin.join(&trash_id), &p);
        return Err(e);
    }
    clear_meta_entries(base, &key, true)
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct TrashMeta {
    orig_rel: String,
    name: String,
    dir: bool,
    confidential: bool,
    #[serde(default)]
    child_marks: std::collections::BTreeMap<String, bool>,
}

#[derive(serde::Serialize)]
pub struct TrashEntry {
    pub id: String,
    pub name: String,
    pub orig_rel: String,
    pub dir: bool,
    pub bytes: u64,
    pub modified: u64,
    pub confidential: bool,
}

fn load_trash_manifest_checked(base: &Path) -> Result<std::collections::BTreeMap<String, TrashMeta>, String> {
    let path = base.join(TRASH).join(".manifest.json");
    if !path.exists() {
        return Ok(std::collections::BTreeMap::new());
    }
    let s = std::fs::read_to_string(&path).map_err(|e| format!("Cannot read trash manifest: {e}"))?;
    serde_json::from_str(&s).map_err(|e| format!("Trash manifest is damaged: {e}"))
}

fn load_trash_manifest(base: &Path) -> std::collections::BTreeMap<String, TrashMeta> {
    load_trash_manifest_checked(base).unwrap_or_default()
}

fn save_trash_manifest(base: &Path, m: &std::collections::BTreeMap<String, TrashMeta>) -> Result<(), String> {
    let bin = base.join(TRASH);
    std::fs::create_dir_all(&bin).map_err(|e| format!("Cannot create trash: {e}"))?;
    let data = serde_json::to_string_pretty(m).map_err(|e| e.to_string())?;
    crate::maya::save_file(&bin.join(".manifest.json"), data).map_err(|e| format!("Cannot save trash manifest: {e}"))
}

pub fn list_trash(base: &Path) -> Result<Vec<TrashEntry>, String> {
    let bin = base.join(TRASH);
    if !bin.exists() {
        return Ok(Vec::new());
    }
    let manifest = load_trash_manifest(base);
    let mut out = Vec::new();
    let rd = std::fs::read_dir(&bin).map_err(|e| format!("Cannot read trash: {e}"))?;
    for entry in rd.flatten() {
        let id = entry.file_name().to_string_lossy().to_string();
        if id.starts_with('.') {
            continue;
        }
        let Ok(m) = entry.metadata() else { continue };
        let tm = manifest.get(&id);
        let orig_rel = tm.map(|t| t.orig_rel.clone()).unwrap_or_else(|| id.split_once('-').map(|(_, n)| n.to_string()).unwrap_or_else(|| id.clone()));
        let name = tm.map(|t| t.name.clone()).unwrap_or_else(|| orig_rel.rsplit('/').next().unwrap_or(&orig_rel).to_string());
        let modified = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        out.push(TrashEntry {
            id,
            name,
            orig_rel,
            dir: m.is_dir(),
            bytes: if m.is_dir() { 0 } else { m.len() },
            modified,
            confidential: tm.map(|t| t.confidential).unwrap_or(true),
        });
    }
    out.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.name.cmp(&b.name)));
    Ok(out)
}

pub fn trash_is_confidential(base: &Path, id: &str) -> bool {
    load_trash_manifest(base).get(id).map(|t| t.confidential).unwrap_or(true)
}

/// True if the trashed item or any of its children was confidential.
pub fn trash_has_confidential(base: &Path, id: &str) -> bool {
    let manifest = load_trash_manifest(base);
    let Some(tm) = manifest.get(id) else {
        return true;
    };
    tm.confidential || tm.child_marks.values().any(|&v| v)
}

pub fn restore_from_trash(base: &Path, id: &str) -> Result<String, String> {
    let _one = marks_lock();
    if !list_trash(base)?.iter().any(|t| t.id == id) {
        return Err("Trash item not found".into());
    }
    let bin = base.join(TRASH);
    let src = bin.join(id);
    let mut manifest = load_trash_manifest(base);
    let tm = manifest.remove(id);
    let orig_rel = tm.as_ref().map(|t| t.orig_rel.clone()).unwrap_or_else(|| id.split_once('-').map(|(_, n)| n.to_string()).unwrap_or_else(|| id.to_string()));
    let dst = resolve(base, &orig_rel)?;
    if dst.exists() {
        return Err("A file or folder with that name already exists there".into());
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create folder: {e}"))?;
    }
    let mut meta_opt = if tm.is_some() { Some(load_meta_checked(base)?) } else { None };
    std::fs::rename(&src, &dst).map_err(|e| format!("Cannot restore item: {e}"))?;
    let new_key = canonical_meta_key(base, &orig_rel);
    if let (Some(t), Some(meta)) = (&tm, &mut meta_opt) {
        meta.insert(new_key.clone(), t.confidential);
        for (sub, &val) in &t.child_marks {
            meta.insert(format!("{new_key}/{sub}"), val);
        }
        if let Err(e) = save_meta(base, meta) {
            let _ = std::fs::rename(&dst, &src);
            return Err(e);
        }
    }
    save_trash_manifest(base, &manifest)?;
    Ok(orig_rel)
}

/// Renames or moves a file or folder, carrying its confidential mark and child marks to the new path.
pub fn move_item(base: &Path, from_rel: &str, to_rel: &str) -> Result<(), String> {
    let _one = marks_lock();
    let from_norm = norm(from_rel);
    let to_norm = norm(to_rel);
    if from_norm.is_empty() || to_norm.is_empty() {
        return Err("Invalid path".into());
    }
    let src = resolve(base, &from_norm)?;
    if !src.exists() {
        return Err("Not found".into());
    }
    let dst = resolve(base, &to_norm)?;
    let case_only_rename = from_norm.eq_ignore_ascii_case(&to_norm)
        && std::fs::canonicalize(&src).ok() == std::fs::canonicalize(&dst).ok();
    if dst.exists() && !case_only_rename {
        return Err("A file or folder with that name already exists there".into());
    }
    let old_key = canonical_meta_key(base, &from_norm);
    let to_key = canonical_meta_key(base, &to_norm);
    if !case_only_rename && (to_key == old_key || to_key.starts_with(&format!("{old_key}/"))) {
        return Err("Cannot move a folder into itself".into());
    }
    let was_conf = confidential(base, &from_norm);
    let mut meta = load_meta_checked(base)?;
    let prefix = format!("{old_key}/");
    let child_marks: std::collections::BTreeMap<String, bool> = meta
        .iter()
        .filter_map(|(k, &v)| k.strip_prefix(&prefix).map(|sub| (sub.to_string(), v)))
        .collect();
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create folder: {e}"))?;
    }
    std::fs::rename(&src, &dst).map_err(|e| format!("Cannot move: {e}"))?;
    let new_key = canonical_meta_key(base, &to_norm);
    meta.retain(|k, _| k != &old_key && !k.starts_with(&prefix));
    meta.insert(new_key.clone(), was_conf);
    for (sub, val) in child_marks {
        meta.insert(format!("{new_key}/{sub}"), val);
    }
    if let Err(e) = save_meta(base, &meta) {
        let _ = std::fs::rename(&dst, &src);
        return Err(e);
    }
    Ok(())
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
/// A missing file is created when `expect` is empty (a new file in the editor).
pub fn write_text(base: &Path, rel: &str, text: &str, expect: &str) -> Result<(), String> {
    if !is_text_path(rel) {
        return Err("Only text and code files can be written".into());
    }
    let p = resolve(base, rel)?;
    if !p.exists() && expect.is_empty() {
        if !p.parent().is_some_and(Path::is_dir) {
            return Err("Folder not found".into());
        }
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&p).map_err(|e| format!("Cannot create file: {e}"))?;
        return std::io::Write::write_all(&mut f, text.as_bytes()).map_err(|e| format!("Cannot write file: {e}"));
    }
    let _one = marks_lock();
    let current = read_text(base, rel)?.ok_or("Not a text file")?;
    if current != expect {
        return Err("The file changed since you opened it; reopen it first".into());
    }
    crate::maya::save_file(&p, text).map_err(|e| format!("Cannot replace file: {e}"))
}

fn norm(rel: &str) -> String {
    rel.split('/').filter(|s| !s.is_empty()).collect::<Vec<_>>().join("/")
}

fn canonical_meta_key(base: &Path, rel: &str) -> String {
    if let (Ok(canon_base), Ok(joined)) = (std::fs::canonicalize(base), resolve(base, rel)) {
        if let Ok(canon_target) = std::fs::canonicalize(&joined) {
            if let Ok(stripped) = canon_target.strip_prefix(&canon_base) {
                let parts: Vec<String> = stripped
                    .components()
                    .filter_map(|c| match c {
                        std::path::Component::Normal(s) => Some(s.to_string_lossy().to_lowercase()),
                        _ => None,
                    })
                    .collect();
                return parts.join("/");
            }
        }
    }
    norm(rel).to_lowercase()
}

#[cfg(test)]
fn load_meta(base: &Path) -> std::collections::BTreeMap<String, bool> {
    load_meta_checked(base).unwrap_or_default()
}

fn load_meta_checked(base: &Path) -> Result<std::collections::BTreeMap<String, bool>, String> {
    let path = base.join(META);
    if !path.exists() {
        return Ok(std::collections::BTreeMap::new());
    }
    let s = std::fs::read_to_string(&path).map_err(|e| format!("Cannot read file marks: {e}"))?;
    let raw: std::collections::BTreeMap<String, bool> =
        serde_json::from_str(&s).map_err(|e| format!("File marks are damaged: {e}"))?;
    let mut out = std::collections::BTreeMap::new();
    for (k, v) in raw {
        let key = norm(&k).to_lowercase();
        out.entry(key)
            .and_modify(|existing: &mut bool| *existing = *existing || v)
            .or_insert(v);
    }
    Ok(out)
}

/// Team files are confidential unless the office marked the file, or the nearest marked folder
/// above it, as not confidential. Confidential files can be viewed in Maya but not downloaded or edited.
pub fn confidential(base: &Path, rel: &str) -> bool {
    let Ok(meta) = load_meta_checked(base) else {
        return true;
    };
    let mut p = canonical_meta_key(base, rel);
    loop {
        if let Some(&c) = meta.get(&p) {
            return c;
        }
        match p.rsplit_once('/') {
            Some((parent, _)) => p = parent.to_string(),
            None if !p.is_empty() => p.clear(),
            None => return true,
        }
    }
}

/// Returns true if `rel` itself or any file/folder inside `rel` is confidential.
pub fn contains_confidential(base: &Path, rel: &str) -> bool {
    if confidential(base, rel) {
        return true;
    }
    let Ok(root) = resolve(base, rel) else {
        return true;
    };
    if !root.is_dir() {
        return false;
    }
    let mut stack = vec![(root, norm(rel))];
    while let Some((dir, dir_rel)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return true;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
                return true;
            };
            if is_reserved_name(&name) || is_reparse_point(&meta) {
                continue;
            }
            let child_rel = if dir_rel.is_empty() {
                name
            } else {
                format!("{dir_rel}/{name}")
            };
            if confidential(base, &child_rel) {
                return true;
            }
            if meta.is_dir() {
                stack.push((entry.path(), child_rel));
            }
        }
    }
    false
}

/// Marks and the trash list are read, changed and written back: one change at a time.
/// shortcut: one lock for every space, one per folder if many people ever share a server.
static MARKS: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn marks_lock() -> std::sync::MutexGuard<'static, ()> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn clear_meta_entries(base: &Path, key: &str, include_children: bool) -> Result<(), String> {
    if !base.join(META).exists() {
        return Ok(());
    }
    let mut meta = load_meta_checked(base)?;
    let prefix = format!("{key}/");
    let before = meta.len();
    meta.retain(|k, _| k != key && !(include_children && k.starts_with(&prefix)));
    if meta.len() == before {
        return Ok(());
    }
    save_meta(base, &meta)
}

fn save_meta(base: &Path, meta: &std::collections::BTreeMap<String, bool>) -> Result<(), String> {
    let data = serde_json::to_string_pretty(meta).map_err(|e| e.to_string())?;
    crate::maya::save_file(&base.join(META), data).map_err(|e| format!("Cannot save: {e}"))
}

pub fn set_confidential(base: &Path, rel: &str, conf: bool) -> Result<(), String> {
    let _one = marks_lock();
    if !resolve(base, rel)?.exists() {
        return Err("Not found".into());
    }
    let mut meta = load_meta_checked(base)?;
    meta.insert(canonical_meta_key(base, rel), conf);
    save_meta(base, &meta)
}

/// PDF, Word and Excel files: their text is read by Python, not as raw bytes.
pub fn is_document(rel: &str) -> bool {
    let l = rel.to_ascii_lowercase();
    [".pdf", ".docx", ".xlsx"].iter().any(|e| l.ends_with(e))
}

/// Plain text of a PDF (PyMuPDF), Word (python-docx) or Excel (openpyxl, one tab-separated line per
/// row) file, up to `max_chars`, read in an isolated Python (`-I`, file path as an argument, never
/// as code).
pub fn document_text(python: &Path, file: &Path, max_chars: usize) -> Result<String, String> {
    const SCRIPT: &str = r#"import sys
p, n = sys.argv[1], int(sys.argv[2]); low = p.lower(); out = []
def full():
    return sum(map(len, out)) >= n
if low.endswith('.pdf'):
    import fitz
    with fitz.open(p) as d:
        for page in d:
            out.append(page.get_text())
            if full(): break
elif low.endswith('.docx'):
    import docx
    d = docx.Document(p)
    lines = [x.text for x in d.paragraphs] + ['\t'.join(c.text for c in r.cells) for t in d.tables for r in t.rows]
    for x in lines:
        out.append(x + '\n')
        if full(): break
elif low.endswith('.xlsx'):
    import openpyxl
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    for ws in wb.worksheets:
        out.append('Sheet: ' + ws.title + '\n')
        for row in ws.iter_rows(values_only=True):
            out.append('\t'.join('' if v is None else str(v) for v in row).rstrip('\t') + '\n')
            if full(): break
        if full(): break
sys.stdout.buffer.write(''.join(out)[:n].encode('utf-8', 'replace'))
"#;
    let mut child = std::process::Command::new(python)
        .args(["-I", "-c", SCRIPT])
        .arg(file)
        .arg(max_chars.to_string())
        .current_dir(std::env::temp_dir())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("Cannot start the document reader: {e}"))?;
    let mut out = child.stdout.take().ok_or("Document reader has no output")?;
    // Read on a thread so a full pipe can never stall the reader.
    let reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = std::io::Read::read_to_end(&mut out, &mut v);
        v
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let status = loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(st) => break st,
            None if std::time::Instant::now() > deadline => {
                let _ = child.kill();
                return Err("Reading this file took too long".into());
            }
            None => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    };
    let bytes = reader.join().map_err(|_| "Document reader failed")?;
    if !status.success() {
        return Err("This file could not be read".into());
    }
    let text = String::from_utf8_lossy(&bytes).trim().to_string();
    let is_pdf = file.to_string_lossy().to_ascii_lowercase().ends_with(".pdf");
    if text.is_empty() {
        return Err(if is_pdf { "This PDF has no text layer (it may be scanned images)" } else { "This file has no text" }.into());
    }
    Ok(text)
}

/// One line of a project search: file, 1-based line number, the line (trimmed, at most 200 chars).
#[derive(Debug, PartialEq, serde::Serialize)]
pub struct Hit {
    pub path: String,
    pub line: usize,
    pub text: String,
}

/// Case-insensitive text search over the project's text files, in file order, up to `max_hits`.
pub fn search(base: &Path, query: &str, max_hits: usize) -> Vec<Hit> {
    let q = query.to_lowercase();
    let mut hits = Vec::new();
    for rel in tree(base, 2000) {
        let Ok(Some(text)) = read_text(base, &rel) else { continue };
        for (i, l) in text.lines().enumerate() {
            if l.to_lowercase().contains(&q) {
                hits.push(Hit { path: rel.clone(), line: i + 1, text: l.trim().chars().take(200).collect() });
                if hits.len() >= max_hits {
                    return hits;
                }
            }
        }
    }
    hits
}

/// Text and code files under `base` (relative, `/`-separated), for the IDE explorer.
pub fn tree(base: &Path, max_files: usize) -> Vec<String> {
    walk(base, max_files, is_text_path)
}

/// Every file under `base`, any type.
pub fn files(base: &Path, max_files: usize) -> Vec<String> {
    walk(base, max_files, |_| true)
}

fn walk(base: &Path, max_files: usize, keep: impl Fn(&str) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![(base.to_path_buf(), String::new(), 0usize)];
    while let Some((dir, rel, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Ok(m) = std::fs::symlink_metadata(e.path()) else { continue };
            if is_reparse_point(&m) || !valid_name(&name) {
                continue;
            }
            let child = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            if m.is_dir() {
                if depth < 8 && !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push((e.path(), child, depth + 1));
                }
            } else if name != META && keep(&name) {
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
    fn test_marks_and_trash_survive_changes_at_the_same_time() {
        let base = tmp("marks_race");
        let names: Vec<String> = (0..24).map(|i| format!("f{i}.txt")).collect();
        for n in &names {
            save(&base, "", n, b"x").unwrap();
        }
        let all = |f: &(dyn Fn(&str) -> Result<(), String> + Sync)| -> Vec<Result<(), String>> {
            std::thread::scope(|s| names.iter().map(|n| s.spawn(move || f(n))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect())
        };
        let r = all(&|n| set_confidential(&base, n, true));
        assert!(r.iter().all(Result::is_ok), "{r:?}");
        assert!(names.iter().all(|n| load_meta(&base).get(n) == Some(&true)), "a confidential mark was lost");
        let r = all(&|n| trash(&base, n));
        assert!(r.iter().all(Result::is_ok), "{r:?}");
        assert_eq!(load_trash_manifest(&base).len(), names.len());
    }

    #[test]
    fn test_paths_cannot_escape() {
        let base = tmp("escape");
        for bad in ["..", "../x", "a/../../x", "C:", "a\\b", "x:y", "con?", "dot.", "con", "NUL.txt", "a/Com1.md", "lpt9"] {
            assert!(resolve(&base, bad).is_err(), "{bad}");
        }
        assert_eq!(resolve(&base, "a/b.txt").unwrap(), base.join("a").join("b.txt"));
        assert_eq!(resolve(&base, "").unwrap(), base);
        assert!(resolve(&base, "console.txt").is_ok() && resolve(&base, "com10").is_ok());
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
        let found = search(&base, "ADDTOCART", 10);
        assert_eq!(found, [Hit { path: "site/app.js".into(), line: 1, text: "function addToCart(item) { cart.push(item) }".into() }]);
        assert_eq!(search(&base, "e", 1).len(), 1, "stops at max_hits");

        assert!(write_text(&base, "site/app.js", "x", "stale content").is_err(), "refuses when the file changed");
        write_text(&base, "site/app.js", "fixed", "function addToCart(item) { cart.push(item) }").unwrap();
        assert_eq!(read_text(&base, "site/app.js").unwrap().unwrap(), "fixed");

        trash(&base, "notes.md").unwrap();
        assert!(!list(&base, "").unwrap().iter().any(|e| e.name == "notes.md" || e.name == ".trash"));
        assert!(trash(&base, "").is_err(), "the root cannot be trashed");

        write_text(&base, "site/new.cpp", "int main() {}", "").unwrap();
        assert!(write_text(&base, "site/new.cpp", "y", "").is_err(), "an existing file is never replaced as new");
        assert!(write_text(&base, "nofolder/x.py", "y", "").is_err());
    }

    /// Reads real Word, Excel and PDF files when SRI_PYTHON points at a Python with python-docx,
    /// openpyxl and PyMuPDF; skipped otherwise.
    #[test]
    fn test_document_text_reads_word_excel_pdf() {
        let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
            return;
        };
        let dir = tmp("docs");
        std::fs::create_dir_all(&dir).unwrap();
        const MAKE: &str = "import sys, os, docx, openpyxl, fitz\nd = sys.argv[1]\nw = docx.Document(); w.add_paragraph('Quarterly plan for Maya'); t = w.add_table(rows=1, cols=2); t.rows[0].cells[0].text = 'Budget'; t.rows[0].cells[1].text = '42'; w.save(os.path.join(d, 'plan.docx'))\nb = openpyxl.Workbook(); s = b.active; s.title = 'Sales'; s.append(['Region', 'Units']); s.append(['North', 17]); b.save(os.path.join(d, 'sales.xlsx'))\np = fitz.open(); p.new_page().insert_text((72, 72), 'Lab seven observers'); p.save(os.path.join(d, 'lab.pdf'))\n";
        let made = std::process::Command::new(&python).args(["-I", "-c", MAKE]).arg(&dir).status().unwrap();
        assert!(made.success(), "test files could not be created");
        let word = document_text(&python, &dir.join("plan.docx"), 1000).unwrap();
        assert!(word.contains("Quarterly plan for Maya") && word.contains("Budget\t42"), "{word}");
        let sheet = document_text(&python, &dir.join("sales.xlsx"), 1000).unwrap();
        assert!(sheet.contains("Sheet: Sales") && sheet.contains("North\t17"), "{sheet}");
        assert!(document_text(&python, &dir.join("lab.pdf"), 1000).unwrap().contains("Lab seven observers"));
        assert_eq!(document_text(&python, &dir.join("sales.xlsx"), 8).unwrap().chars().count(), 8, "max_chars is honoured");
        assert!(is_document("A/B.XLSX") && is_document("x.docx") && !is_document("x.doc") && !is_document("notes.txt"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_confidential_by_default_and_inherited() {
        let base = std::env::temp_dir().join(format!("maya-drive-conf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("public/sub")).unwrap();
        std::fs::write(base.join("public/sub/a.txt"), "a").unwrap();
        std::fs::write(base.join("secret.txt"), "s").unwrap();
        assert!(confidential(&base, "secret.txt"), "unmarked files are confidential");
        assert!(confidential(&base, "public/sub/a.txt"));
        set_confidential(&base, "/public/", false).unwrap();
        assert!(!confidential(&base, "public/sub/a.txt"), "a folder's mark covers its files");
        set_confidential(&base, "public/sub/a.txt", true).unwrap();
        assert!(confidential(&base, "public/sub/a.txt"), "the nearest mark wins");
        assert!(confidential(&base, "secret.txt"));
        assert!(set_confidential(&base, "missing.txt", false).is_err());
        assert!(!list(&base, "").unwrap().iter().any(|e| e.name.starts_with(".maya")), "flags are hidden");
        assert!(!files(&base, 10).iter().any(|f| f.contains(".maya")));
        assert_eq!(files(&base, 10), ["public/sub/a.txt", "secret.txt"]);
    }
}

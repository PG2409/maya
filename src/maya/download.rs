//! Model downloads: the size is shown first, the user says yes once, and a stopped download
//! continues. No prompt or key is ever sent with them.

use crate::convert::Sha256;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The site sent the whole file when the rest was asked for.
pub const NO_RESUME: &str = "The site can't continue a stopped download.";
/// Free space kept beyond the download.
const SPARE_BYTES: u64 = 1 << 30;
/// A listing of a very large repository is far below this.
const MAX_LISTING_BYTES: usize = 8 << 20;
/// The ending of a model's folder while parts of it are missing. It is never listed as a model.
pub const UNFINISHED: &str = "partial";
/// Written into a folder Maya downloads: where it came from, and which files are Maya's.
const KEPT: &str = "maya-download.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileInfo {
    pub bytes: u64,
    pub sha256: Option<String>,
}

pub trait Fetch {
    /// Streams the file from byte `from` into `sink`.
    fn get(&self, url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>;
}

/// One file of a model: its path in the repository, and what is known of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub path: String,
    pub info: FileInfo,
}

impl Part {
    /// The name on this computer. llama.cpp's picture reader is found by the start of its name.
    fn file_name(&self) -> String {
        let name = self.path.rsplit('/').next().unwrap_or_default();
        if is_reader(name) && !name.to_ascii_lowercase().starts_with("mmproj") { format!("mmproj-{name}") } else { name.to_string() }
    }
}

/// One model in a repository, in one size, with all its parts and its picture reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub name: String,
    pub parts: Vec<Part>,
    pub bytes: u64,
}

impl Variant {
    /// The folder it gets, for example `Q2-Big` for `Q2/Big`.
    pub fn folder(&self) -> String {
        self.name.replace('/', "-")
    }

    pub fn is_one_file(&self) -> bool {
        self.parts.iter().filter(|p| !is_reader(&p.path)).count() == 1
    }

    pub fn checkable(&self) -> bool {
        self.parts.iter().all(|p| p.info.sha256.is_some())
    }
}

fn is_reader(path: &str) -> bool {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    name.to_ascii_lowercase().contains("mmproj")
}

/// "Big-00001-of-00006" is part 1 of the 6 that make "Big".
fn part_of(stem: &str) -> Option<(&str, usize, usize)> {
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (name, n) = rest.rsplit_once('-')?;
    let number = |s: &str| (s.len() == 5).then(|| s.parse().ok()).flatten();
    Some((name, number(n)?, number(count)?))
}

/// The models in a repository's file listing, smallest first. A set with a missing part is left out.
pub fn variants(tree: &serde_json::Value) -> Vec<Variant> {
    let mut files: Vec<Part> = tree
        .as_array()
        .into_iter()
        .flatten()
        .filter(|f| f["type"] == "file")
        .filter_map(|f| {
            let path = f["path"].as_str().filter(|p| p.to_ascii_lowercase().ends_with(".gguf") && plain_path(p))?.to_string();
            let sha256 = f["lfs"]["oid"].as_str().and_then(sha256_of_etag);
            Some(Part { path, info: FileInfo { bytes: f["size"].as_u64().filter(|b| *b > 0)?, sha256 } })
        })
        .collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let (readers, models): (Vec<Part>, Vec<Part>) = files.into_iter().partition(|p| is_reader(&p.path));
    // (name, sharded?) → (parts needed, parts found) so unsharded and sharded stems never collide.
    let mut sets: BTreeMap<(String, bool), (usize, Vec<Part>)> = BTreeMap::new();
    for part in models {
        let stem = &part.path[..part.path.len() - ".gguf".len()];
        let (key, count) = match part_of(stem) {
            Some((name, _, count)) => ((name.to_string(), true), count),
            None => ((stem.to_string(), false), 1),
        };
        let set = sets.entry(key).or_default();
        set.0 = count;
        set.1.push(part);
    }
    let mut out: Vec<Variant> = sets
        .into_iter()
        .filter(|(_, (count, parts))| parts.len() == *count)
        .map(|((name, _), (_, mut parts))| {
            parts.extend(readers.first().cloned());
            Variant { bytes: parts.iter().map(|p| p.info.bytes).sum(), name, parts }
        })
        .collect();
    out.sort_by_key(|v| v.bytes);
    out
}

/// Asks the site which models a repository holds.
pub fn list(f: &dyn Fetch, repo: &str) -> Result<Vec<Variant>, String> {
    let mut text = Vec::new();
    f.get(&tree_url(repo)?, 0, &mut |chunk| {
        text.extend_from_slice(chunk);
        if text.len() > MAX_LISTING_BYTES { Err("The site's list of files is too long.".into()) } else { Ok(()) }
    })?;
    let tree = serde_json::from_slice(&text).map_err(|_| "The site's answer couldn't be read.")?;
    let found = variants(&tree);
    if found.is_empty() {
        return Err("There is no complete .gguf model in that repository.".into());
    }
    Ok(found)
}

/// What Maya remembers about a model it downloaded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Kept {
    pub repo: String,
    pub variant: String,
    files: Vec<String>,
}

impl Kept {
    pub fn new(repo: &str, v: &Variant) -> Self {
        Self { repo: repo.into(), variant: v.name.clone(), files: v.parts.iter().map(Part::file_name).collect() }
    }

    pub fn load(dir: &Path) -> Option<Self> {
        let kept: Self = serde_json::from_str(&fs::read_to_string(dir.join(KEPT)).ok()?).ok()?;
        // The file could have been edited: a name must not lead out of the folder.
        kept.files.iter().all(|f| plain_name(f)).then_some(kept)
    }

    /// Deletes the files Maya wrote. Anything else in the folder stays, and so does the folder then.
    pub fn remove(&self, dir: &Path) -> Result<(), String> {
        for name in self.files.iter().map(String::as_str).chain([KEPT]) {
            match fs::remove_file(dir.join(name)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("{name} couldn't be deleted: {e}")),
                _ => {}
            }
        }
        let _ = fs::remove_dir(dir);
        Ok(())
    }
}

fn unfinished(dir: &Path) -> PathBuf {
    let mut name = dir.as_os_str().to_owned();
    name.push(format!(".{UNFINISHED}"));
    PathBuf::from(name)
}

/// How much of `v` is still to come, or why it can't go to `dir`.
pub fn still_needed(repo: &str, v: &Variant, dir: &Path) -> Result<u64, String> {
    let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    if dir.exists() {
        return Err(format!("There is already a folder called {name} in the models folder."));
    }
    let part = unfinished(dir);
    if part.exists() && Kept::load(&part) != Some(Kept::new(repo, v)) {
        return Err(format!("An unfinished download of something else is in the folder {name}.{UNFINISHED}. Delete that folder first."));
    }
    let size = |p: PathBuf| fs::metadata(p).map_or(0, |m| m.len());
    let have = |p: &Part| {
        let name = p.file_name();
        size(part.join(&name)).max(size(part.join(format!("{name}.part")))).min(p.info.bytes)
    };
    Ok(v.bytes - v.parts.iter().map(have).sum::<u64>())
}

/// Downloads every part, going on where an earlier try stopped. The folder gets its real name only
/// when all parts are there and checked.
pub fn download_all(f: &dyn Fetch, repo: &str, v: &Variant, dir: &Path, stop: &AtomicBool, done: &AtomicU64) -> Result<(), String> {
    let io = |e: std::io::Error| format!("Couldn't write the file: {e}");
    still_needed(repo, v, dir)?;
    let part_dir = unfinished(dir);
    fs::create_dir_all(&part_dir).map_err(io)?;
    let kept = serde_json::to_string_pretty(&Kept::new(repo, v)).map_err(|e| e.to_string())?;
    fs::write(part_dir.join(KEPT), kept).map_err(io)?;
    let mut before = 0;
    for p in &v.parts {
        let dest = part_dir.join(p.file_name());
        // A part has its real name only once it was checked.
        while !fs::metadata(&dest).is_ok_and(|m| m.len() == p.info.bytes) {
            let missing = still_needed(repo, v, dir)?;
            if let Err(e) = download(f, &hf_url(repo, &p.path)?, &dest, &p.info, stop, before, done) {
                // A dropped connection is tried again as long as each try brings something.
                if stop.load(Ordering::Relaxed) || still_needed(repo, v, dir)? >= missing {
                    return Err(e);
                }
            }
        }
        before += p.info.bytes;
        done.store(before, Ordering::Relaxed);
    }
    fs::rename(&part_dir, dir).map_err(io)
}

/// What the user has been shown and not yet said yes to.
pub struct Offer {
    pub token: String,
    pub repo: String,
    pub variant: Variant,
}

#[derive(Default)]
pub struct Downloads {
    pub offer: Option<Offer>,
    /// A download or a conversion is under way.
    pub running: bool,
    pub total: u64,
    pub done: std::sync::Arc<AtomicU64>,
    pub stop: std::sync::Arc<AtomicBool>,
    pub message: String,
    /// A finished GGUF that can be converted.
    pub ready: Option<PathBuf>,
}

fn plain_name(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('.') && s.len() <= 200 && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

/// A file name, or one folder and a file name.
fn plain_path(p: &str) -> bool {
    p.split('/').count() <= 2 && p.split('/').all(plain_name)
}

fn plain_repo(repo: &str) -> bool {
    repo.split('/').count() == 2 && plain_path(repo)
}

const BAD_NAME: &str = "Enter the repository as owner/name.";

fn tree_url(repo: &str) -> Result<String, String> {
    if !plain_repo(repo) {
        return Err(BAD_NAME.into());
    }
    Ok(format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true"))
}

/// The address of one file in a Hugging Face repository.
pub fn hf_url(repo: &str, file: &str) -> Result<String, String> {
    if !plain_repo(repo) || !plain_path(file) {
        return Err(BAD_NAME.into());
    }
    Ok(format!("https://huggingface.co/{repo}/resolve/main/{file}"))
}

/// Large files carry their SHA-256 as the entity tag; small ones carry something else.
pub fn sha256_of_etag(etag: &str) -> Option<String> {
    let e = etag.trim().trim_start_matches("W/").trim_matches('"');
    (e.len() == 64 && e.chars().all(|c| c.is_ascii_hexdigit())).then(|| e.to_ascii_lowercase())
}

/// Room for what is still to come. Converting checks for its own room.
pub fn check_room(free: u64, bytes: u64) -> Result<(), String> {
    let need = bytes.saturating_add(SPARE_BYTES);
    if free < need {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(format!("Not enough disk space: {:.1} GB is needed and {:.1} GB is free.", gb(need), gb(free)));
    }
    Ok(())
}

/// Free bytes on the drive holding `dir`.
#[cfg(windows)]
pub fn free_bytes(dir: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, free: *mut u64, total: *mut u64, total_free: *mut u64) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free = 0u64;
    // SAFETY: the path is NUL-terminated; the two unused outputs may be null.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    if ok == 0 {
        0
    } else {
        free
    }
}

#[cfg(not(windows))]
pub fn free_bytes(_dir: &Path) -> u64 {
    u64::MAX
}

/// Writes to `<dest>.part` and gives it the real name only when the size and hash match.
/// `before` is what the parts before this one add to `done`.
fn download(f: &dyn Fetch, url: &str, dest: &Path, info: &FileInfo, stop: &AtomicBool, before: u64, done: &AtomicU64) -> Result<(), String> {
    let io = |e: std::io::Error| format!("Couldn't write the file: {e}");
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir).map_err(io)?;
    }
    let mut have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > info.bytes {
        fs::remove_file(&part).map_err(io)?;
        have = 0;
    }
    while have < info.bytes {
        done.store(before + have, Ordering::Relaxed);
        let mut out = OpenOptions::new().create(true).append(true).open(&part).map_err(io)?;
        let mut written = have;
        let got = f.get(url, have, &mut |chunk| {
            if stop.load(Ordering::Relaxed) {
                return Err("Stopped. Start it again to continue from here.".into());
            }
            written += chunk.len() as u64;
            if written > info.bytes {
                return Err("The site sent more than the size it gave.".into());
            }
            out.write_all(chunk).map_err(io)?;
            done.store(before + written, Ordering::Relaxed);
            Ok(())
        });
        match got {
            Err(e) if e == NO_RESUME && have > 0 => {
                drop(out);
                fs::remove_file(&part).map_err(io)?;
                have = 0;
            }
            Err(e) => return Err(e),
            Ok(()) if written < info.bytes => return Err("The download ended early. Start it again to continue.".into()),
            Ok(()) => have = written,
        }
    }
    if let Some(want) = &info.sha256 {
        let mut file = File::open(&part).map_err(io)?;
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).map_err(io)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        if &hash.finish() != want {
            drop(file);
            fs::remove_file(&part).map_err(io)?;
            return Err("The downloaded file doesn't match the site's check value, so it was deleted.".into());
        }
    }
    fs::rename(&part, dest).map_err(io)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Site {
        data: Vec<u8>,
        /// Bytes served by the next call before the connection "drops".
        cut: RefCell<Option<usize>>,
        resumes: bool,
        asked: RefCell<Vec<u64>>,
    }

    impl Fetch for Site {
        fn get(&self, _url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
            self.asked.borrow_mut().push(from);
            if from > 0 && !self.resumes {
                return Err(NO_RESUME.into());
            }
            let rest = &self.data[from as usize..];
            match self.cut.borrow_mut().take() {
                Some(n) => {
                    sink(&rest[..n])?;
                    Err("dropped".into())
                }
                None => sink(rest),
            }
        }
    }

    fn site(cut: Option<usize>, resumes: bool) -> Site {
        Site { data: (0..200u8).collect(), cut: RefCell::new(cut), resumes, asked: RefCell::default() }
    }

    fn info(s: &Site) -> FileInfo {
        FileInfo { bytes: s.data.len() as u64, sha256: Some(crate::convert::sha256_digest(&s.data)) }
    }

    fn dest(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_download_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d.join("m.gguf")
    }

    fn run(s: &Site, d: &Path, i: &FileInfo) -> Result<(), String> {
        download(s, "https://x/y", d, i, &AtomicBool::new(false), 0, &AtomicU64::new(0))
    }

    #[test]
    fn test_a_stopped_download_continues_where_it_was() {
        for (resumes, asked) in [(true, vec![0, 90]), (false, vec![0, 90, 0])] {
            let (s, d) = (site(Some(90), resumes), dest(if resumes { "resume" } else { "restart" }));
            let i = info(&s);
            assert!(run(&s, &d, &i).is_err() && !d.exists());
            run(&s, &d, &i).unwrap();
            assert_eq!(*s.asked.borrow(), asked);
            assert_eq!(fs::read(&d).unwrap(), s.data);
            let _ = fs::remove_dir_all(d.parent().unwrap());
        }
    }

    #[test]
    fn test_a_wrong_hash_is_refused() {
        let (s, d) = (site(None, true), dest("hash"));
        let bad = FileInfo { sha256: Some("0".repeat(64)), ..info(&s) };
        assert!(run(&s, &d, &bad).is_err());
        assert!(!d.exists() && !d.with_file_name("m.gguf.part").exists());
        let _ = fs::remove_dir_all(d.parent().unwrap());
    }

    #[test]
    fn test_stop_ends_it_and_a_wrong_size_never_gets_the_name() {
        let (s, d) = (site(None, true), dest("size"));
        assert!(download(&s, "https://x/y", &d, &info(&s), &AtomicBool::new(true), 0, &AtomicU64::new(0)).is_err());
        assert!(run(&s, &d, &FileInfo { bytes: 100, sha256: None }).is_err(), "more than was shown");
        assert!(run(&s, &d, &FileInfo { bytes: 900, sha256: None }).is_err(), "less than was shown");
        assert!(!d.exists());
        let _ = fs::remove_dir_all(d.parent().unwrap());
    }

    fn listed(files: &[(&str, u64)]) -> serde_json::Value {
        let rows: Vec<_> = files.iter().map(|(p, n)| serde_json::json!({ "type": "file", "path": p, "size": n, "lfs": { "oid": "a".repeat(64) } })).collect();
        serde_json::json!(rows)
    }

    #[test]
    fn test_parts_make_one_model() {
        let tree = listed(&[
            ("Q2/Big-00002-of-00002.gguf", 30),
            ("Q2/Big-00001-of-00002.gguf", 40),
            ("Small.gguf", 5),
            ("Big.mmproj-f16.gguf", 2),
            ("Q8/Big-00001-of-00002.gguf", 90),
            ("deep/er/x.gguf", 1),
            ("README.md", 1),
        ]);
        let got = variants(&tree);
        let short: Vec<_> = got.iter().map(|v| (v.folder(), v.bytes, v.parts.len(), v.checkable())).collect();
        assert_eq!(short, [("Small".into(), 7, 2, true), ("Q2-Big".to_string(), 72, 3, true)]);
        assert_eq!(got[1].parts[0].path, "Q2/Big-00001-of-00002.gguf");
        assert_eq!(got[1].parts[2].file_name(), "mmproj-Big.mmproj-f16.gguf", "llama.cpp's reader is found by its name");
        assert_eq!(variants(&serde_json::json!({ "error": "x" })), []);
    }

    /// Serves files by the end of their address, and stops in the middle of one of them once.
    struct Repo {
        files: Vec<(&'static str, Vec<u8>)>,
        /// This file's connection drops half way, so many times.
        cut: RefCell<(&'static str, u32)>,
        asked: RefCell<Vec<(String, u64)>>,
    }

    impl Fetch for Repo {
        fn get(&self, url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
            let (name, data) = self.files.iter().find(|(n, _)| url.ends_with(n)).ok_or("404")?;
            self.asked.borrow_mut().push((name.to_string(), from));
            let mut cut = self.cut.borrow_mut();
            if cut.0 == *name && cut.1 > 0 {
                cut.1 -= 1;
                sink(&data[from as usize..data.len() / 2])?;
                return Err("dropped".into());
            }
            sink(&data[from as usize..])
        }
    }

    #[test]
    fn test_a_stopped_set_goes_on() {
        let names = ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"];
        let files: Vec<_> = names.iter().enumerate().map(|(i, n)| (*n, vec![i as u8; 100])).collect();
        let part = |(n, d): &(&str, Vec<u8>)| Part { path: n.to_string(), info: FileInfo { bytes: 100, sha256: Some(crate::convert::sha256_digest(d)) } };
        let v = Variant { name: "m".into(), parts: files.iter().map(part).collect(), bytes: 300 };
        let home = dest("set").parent().unwrap().to_path_buf();
        let dir = home.join(v.folder());
        let site = Repo { files, cut: RefCell::new((names[1], 2)), asked: RefCell::default() };
        let go = |repo: &str, done: &AtomicU64| download_all(&site, repo, &v, &dir, &AtomicBool::new(false), done);
        let done = AtomicU64::new(0);
        // It goes on by itself after the first drop, and gives up when nothing more arrives.
        assert_eq!(go("a/b", &done).unwrap_err(), "dropped");
        assert_eq!(site.asked.borrow().len(), 3);
        assert_eq!(done.load(Ordering::Relaxed), 150, "progress counts the parts before");
        let listed = || crate::maya::models::discover(&home.join("none"), Some(&home));
        assert!(listed().is_empty(), "a model with missing parts is not offered");
        assert_eq!(still_needed("a/b", &v, &dir), Ok(150));
        assert!(go("other/repo", &done).unwrap_err().contains("something else"));
        go("a/b", &done).unwrap();
        assert_eq!(*site.asked.borrow(), [(names[0].into(), 0), (names[1].into(), 0), (names[1].into(), 50), (names[1].into(), 50), (names[2].to_string(), 0)]);
        assert_eq!((done.load(Ordering::Relaxed), listed().len(), listed()[0].0.downloaded), (300, 1, true));
        assert!(still_needed("a/b", &v, &dir).unwrap_err().contains("already"));
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn test_only_downloaded_models_can_be_deleted() {
        use crate::maya::models::delete;
        let home = dest("delete").parent().unwrap().to_path_buf();
        let root = home.join("data");
        let make = |dir: &Path, ours: bool| {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("m.gguf"), b"x").unwrap();
            if ours {
                fs::write(dir.join(KEPT), r#"{"repo":"a/b","variant":"m","files":["m.gguf"]}"#).unwrap();
            }
        };
        let (own, users) = (home.join("own"), home.join("users"));
        make(&own, true);
        make(&users, false);
        make(&home.join("deep").join("er"), true);
        let outside = dest("delete_out").parent().unwrap().join("added");
        make(&outside, true);
        crate::maya::models::add(&root, Some(&home), &outside.display().to_string()).unwrap();
        let del = |id: &str, again: &str, used: Option<&Path>| delete(&root, Some(&home), id, again, used);
        assert!(del("users", "users", None).unwrap_err().contains("didn't download"));
        assert!(del("added", "added", None).is_err() && del("deep-er", "deep-er", None).is_err() && del("gone", "gone", None).is_err());
        assert!(del("own", "own", Some(&own)).unwrap_err().contains("in use"));
        assert!(del("own", "Own", None).unwrap_err().contains("exactly"));
        assert!(own.join("m.gguf").exists() && outside.join("m.gguf").exists());
        fs::write(own.join("notes.txt"), b"mine").unwrap();
        del("own", "own", None).unwrap();
        assert!(!own.join("m.gguf").exists() && own.join("notes.txt").exists(), "the user's own file stays");
        // An edited list must not reach files elsewhere.
        fs::write(own.join(KEPT), r#"{"repo":"a/b","variant":"m","files":["../users/m.gguf"]}"#).unwrap();
        assert_eq!(Kept::load(&own), None);
        for d in [home, outside.parent().unwrap().to_path_buf()] {
            let _ = fs::remove_dir_all(d);
        }
    }

    #[test]
    fn test_a_full_disk_is_refused_before_starting() {
        assert!(check_room(72 << 30, 72 << 30).is_err(), "some room is left over");
        assert!(check_room(74 << 30, 72 << 30).is_ok(), "one copy is enough");
        assert!(check_room(u64::MAX, u64::MAX).is_ok(), "no overflow");
        assert!(free_bytes(&std::env::temp_dir()) > 0);
    }

    #[test]
    fn test_a_hash_fed_in_pieces_is_the_same_hash() {
        let data: Vec<u8> = (0..1000u32).map(|n| n as u8).collect();
        for size in [1, 63, 64, 65, 999] {
            let mut h = Sha256::new();
            data.chunks(size).for_each(|c| h.update(c));
            assert_eq!(h.finish(), crate::convert::sha256_digest(&data), "pieces of {size}");
        }
    }

    #[test]
    fn test_odd_names_are_refused() {
        assert_eq!(hf_url("org/model-7B", "m.Q4_K_M.gguf").unwrap(), "https://huggingface.co/org/model-7B/resolve/main/m.Q4_K_M.gguf");
        for (repo, file) in [("../x", "a"), ("a/b/c", "a"), ("a/b", "C:\\x"), ("a/b", ""), ("a/b", "../x"), ("a/b", "x?y=1"), ("ab", "a"), ("a/..", "a")] {
            assert!(hf_url(repo, file).is_err(), "{repo} {file}");
        }
        assert!(hf_url("a/b", "Q2/x.gguf").unwrap().ends_with("/a/b/resolve/main/Q2/x.gguf"));
        for file in ["../x.gguf", "a/b/c.gguf", "C:/x.gguf", "a\\b.gguf", "Q2/../x.gguf", "/x.gguf"] {
            assert!(hf_url("a/b", file).is_err(), "{file}");
        }
        assert!(tree_url("a/b/c").is_err() && tree_url("a/..").is_err());
        assert_eq!(sha256_of_etag(&format!("\"{}\"", "A".repeat(64))), Some("a".repeat(64)));
        assert_eq!(sha256_of_etag("\"abc\""), None);
    }
}

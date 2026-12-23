//! Model downloads: the size is shown first, the user says yes once, and a stopped download
//! continues. No prompt or key is ever sent with them.

use crate::convert::Sha256;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The site sent the whole file when the rest was asked for.
pub const NO_RESUME: &str = "The site can't continue a stopped download.";
/// Free space kept beyond the download and its converted copy.
const SPARE_BYTES: u64 = 1 << 30;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileInfo {
    pub bytes: u64,
    pub sha256: Option<String>,
}

pub trait Fetch {
    fn head(&self, url: &str) -> Result<FileInfo, String>;
    /// Streams the file from byte `from` into `sink`.
    fn get(&self, url: &str, from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>;
}

/// What the user has been shown and not yet said yes to.
pub struct Offer {
    pub token: String,
    pub url: String,
    pub file: String,
    pub info: FileInfo,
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

/// The address of one file in a Hugging Face repository.
pub fn hf_url(repo: &str, file: &str) -> Result<String, String> {
    match repo.split_once('/') {
        Some((owner, name)) if plain_name(owner) && plain_name(name) && plain_name(file) => {
            Ok(format!("https://huggingface.co/{owner}/{name}/resolve/main/{file}"))
        }
        _ => Err("Enter the repository as owner/name, and the name of one file in it.".into()),
    }
}

/// Large files carry their SHA-256 as the entity tag; small ones carry something else.
pub fn sha256_of_etag(etag: &str) -> Option<String> {
    let e = etag.trim().trim_start_matches("W/").trim_matches('"');
    (e.len() == 64 && e.chars().all(|c| c.is_ascii_hexdigit())).then(|| e.to_ascii_lowercase())
}

/// Room for the file and the converted copy made from it.
pub fn check_room(free: u64, bytes: u64) -> Result<(), String> {
    let need = bytes.saturating_mul(2).saturating_add(SPARE_BYTES);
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
pub fn download(f: &dyn Fetch, url: &str, dest: &Path, info: &FileInfo, stop: &AtomicBool, done: &AtomicU64) -> Result<(), String> {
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
        done.store(have, Ordering::Relaxed);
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
            done.store(written, Ordering::Relaxed);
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
        fn head(&self, _url: &str) -> Result<FileInfo, String> {
            Ok(FileInfo { bytes: self.data.len() as u64, sha256: None })
        }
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
        download(s, "https://x/y", d, i, &AtomicBool::new(false), &AtomicU64::new(0))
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
        assert!(download(&s, "https://x/y", &d, &info(&s), &AtomicBool::new(true), &AtomicU64::new(0)).is_err());
        assert!(run(&s, &d, &FileInfo { bytes: 100, sha256: None }).is_err(), "more than was shown");
        assert!(run(&s, &d, &FileInfo { bytes: 900, sha256: None }).is_err(), "less than was shown");
        assert!(!d.exists());
        let _ = fs::remove_dir_all(d.parent().unwrap());
    }

    #[test]
    fn test_a_full_disk_is_refused_before_starting() {
        assert!(check_room(10 << 30, 5 << 30).is_err(), "the converted copy needs room too");
        assert!(check_room(12 << 30, 5 << 30).is_ok());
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
        assert_eq!(sha256_of_etag(&format!("\"{}\"", "A".repeat(64))), Some("a".repeat(64)));
        assert_eq!(sha256_of_etag("\"abc\""), None);
    }
}

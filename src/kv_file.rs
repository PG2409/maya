//! The model's memory of Maya's fixed opening words (`IDENTITY`), kept in `prompt_memory.bin` beside the model, so the first
//! answer after a fresh start does not read those words again. Only that fixed text is ever saved: never what the user wrote.
//!
//! File: format number (u32), hash of manifest.json (u64), token count (u32), value count (u64), the token ids (u32 each),
//! the F16 values (u16 each), then a checksum (u64) of everything before it. All little-endian.

use std::path::Path;
use std::sync::OnceLock;

pub const FILE_NAME: &str = "prompt_memory.bin";
const FORMAT: u32 = 1;

static IDENTITY: OnceLock<String> = OnceLock::new();

/// The fixed opening words of every chat. Set once by the app; without it nothing is saved.
pub fn set_identity(text: &str) {
    let _ = IDENTITY.set(text.to_string());
}

pub fn identity() -> Option<&'static str> {
    IDENTITY.get().map(String::as_str)
}

/// Not a security hash: it tells a changed manifest or a damaged file from a good one.
pub fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Writes to a temporary file first and then renames it, so a stop half way leaves no half file.
pub fn write(dir: &Path, manifest_hash: u64, tokens: &[u32], values: &[u16]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(32 + tokens.len() * 4 + values.len() * 2);
    out.extend(FORMAT.to_le_bytes());
    out.extend(manifest_hash.to_le_bytes());
    out.extend((tokens.len() as u32).to_le_bytes());
    out.extend((values.len() as u64).to_le_bytes());
    tokens.iter().for_each(|t| out.extend(t.to_le_bytes()));
    values.iter().for_each(|v| out.extend(v.to_le_bytes()));
    let sum = fnv64(&out);
    out.extend(sum.to_le_bytes());
    let tmp = dir.join(format!("{FILE_NAME}.tmp"));
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, dir.join(FILE_NAME)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The saved tokens and values. A missing file gives `None`; a damaged, short, foreign or other-manifest file gives `None`
/// and is deleted.
pub fn read(dir: &Path, manifest_hash: u64) -> Option<(Vec<u32>, Vec<u16>)> {
    let path = dir.join(FILE_NAME);
    let bytes = std::fs::read(&path).ok()?;
    let parsed = parse(&bytes, manifest_hash);
    if parsed.is_none() {
        let _ = std::fs::remove_file(&path);
    }
    parsed
}

fn parse(bytes: &[u8], manifest_hash: u64) -> Option<(Vec<u32>, Vec<u16>)> {
    let (body, sum) = bytes.split_at(bytes.len().checked_sub(8)?);
    if fnv64(body) != u64::from_le_bytes(sum.try_into().ok()?) || body.len() < 24 {
        return None;
    }
    let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap_or_default());
    let u64_at = |at: usize| u64::from_le_bytes(body[at..at + 8].try_into().unwrap_or_default());
    if u32_at(0) != FORMAT || u64_at(4) != manifest_hash {
        return None;
    }
    let (n_tokens, n_values) = (u32_at(12) as usize, usize::try_from(u64_at(16)).ok()?);
    let tokens_end = 24usize.checked_add(n_tokens.checked_mul(4)?)?;
    if tokens_end.checked_add(n_values.checked_mul(2)?)? != body.len() {
        return None;
    }
    let tokens = body[24..tokens_end].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let values = body[tokens_end..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    Some((tokens, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("sri_kvfile_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_a_saved_file_reads_back_and_leaves_no_temporary_file() {
        let d = temp("round");
        write(&d, 7, &[1, 2, 3], &[10, 20, 30, 40]).unwrap();
        assert_eq!(read(&d, 7), Some((vec![1, 2, 3], vec![10, 20, 30, 40])));
        assert!(!d.join(format!("{FILE_NAME}.tmp")).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn test_a_damaged_short_foreign_or_other_manifest_file_is_ignored_and_deleted() {
        let d = temp("bad");
        let good = || write(&d, 7, &[1, 2, 3], &[10, 20, 30, 40]).unwrap();
        let path = d.join(FILE_NAME);
        // Another manifest.
        good();
        assert_eq!(read(&d, 8), None);
        assert!(!path.exists());
        // One flipped byte.
        good();
        let mut b = std::fs::read(&path).unwrap();
        b[30] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(read(&d, 7), None);
        assert!(!path.exists());
        // Cut short at every length, including empty.
        good();
        let whole = std::fs::read(&path).unwrap();
        for cut in 0..whole.len() {
            std::fs::write(&path, &whole[..cut]).unwrap();
            assert_eq!(read(&d, 7), None, "cut at {cut}");
            assert!(!path.exists());
        }
        // Not our file at all.
        std::fs::write(&path, b"hello, I am a text file that is long enough to pass a length check").unwrap();
        assert_eq!(read(&d, 7), None);
        assert!(!path.exists());
        // A missing file is simply absent.
        assert_eq!(read(&d, 7), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn test_a_different_format_number_is_ignored() {
        let d = temp("format");
        write(&d, 7, &[1], &[2]).unwrap();
        let path = d.join(FILE_NAME);
        let mut b = std::fs::read(&path).unwrap();
        b[0] = 99;
        let n = b.len() - 8;
        let sum = fnv64(&b[..n]);
        b[n..].copy_from_slice(&sum.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert_eq!(read(&d, 7), None);
        let _ = std::fs::remove_dir_all(&d);
    }
}

//! Pictures and video arriving from other programs (`/v1`): size checks and frame cutting.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A picture may hold at most this many pixels; decoding more could fill the memory.
pub(crate) const MAX_PIXELS: u64 = 40_000_000;
/// Longest video taken, in seconds.
const MAX_VIDEO_SECS: f64 = 600.0;
/// How long the frame cutter may run before it is stopped.
const CUT_LIMIT: Duration = Duration::from_secs(60);

/// Cuts a video into up to 8 pictures (JPEG, at most 768 px a side) with the second each one is from.
// shortcut: time limit only, no memory cap on the child, when frames are cut from files nobody signed in for.
pub(crate) fn video_frames(bytes: &[u8], python: &Path) -> Result<Vec<(f32, Vec<u8>)>, String> {
    let file = TempVideo::write(bytes)?;
    let mut child = Command::new(python)
        .args(["-I", "-c", CUTTER])
        .arg(&file.0)
        .arg(MAX_VIDEO_SECS.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("could not start the video reader: {e}"))?;
    let out = child.stdout.take().ok_or("no video reader output")?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut std::io::BufReader::new(out), &mut s);
        s
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() < CUT_LIMIT => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("The video took too long to read".into());
            }
        }
    };
    let text = reader.join().map_err(|_| "video reader failed")?;
    let v: serde_json::Value = serde_json::from_str(text.trim()).map_err(|_| "The video could not be read".to_string())?;
    if !status.success() || v["error"].is_string() {
        return Err(v["error"].as_str().unwrap_or("The video could not be read").to_string());
    }
    v["frames"]
        .as_array()
        .ok_or("The video could not be read")?
        .iter()
        .map(|f| {
            let jpeg = crate::maya::app::decode_b64_public(f["jpeg"].as_str().unwrap_or("")).ok_or("A video frame could not be read")?;
            Ok((f["t"].as_f64().unwrap_or(0.0) as f32, jpeg))
        })
        .collect()
}

/// The video lives in a file only while it is cut; the file goes when this does.
struct TempVideo(PathBuf);

impl TempVideo {
    fn write(bytes: &[u8]) -> Result<Self, String> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("maya_video_{:x}_{:x}_{n}.bin", std::process::id(), nanos));
        std::fs::write(&path, bytes).map_err(|e| format!("could not hold the video: {e}"))?;
        Ok(Self(path))
    }
}

impl Drop for TempVideo {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

const CUTTER: &str = r#"
import sys, json, base64
try:
    import cv2
    cap = cv2.VideoCapture(sys.argv[1])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not cap.isOpened() or n <= 0 or fps <= 0:
        print(json.dumps({"error": "The video could not be read. Try an MP4 or WebM file."})); sys.exit(1)
    if n / fps > float(sys.argv[2]):
        print(json.dumps({"error": "The video is longer than 10 minutes."})); sys.exit(1)
    k = min(8, n)
    frames = []
    for i in range(k):
        at = int((i + 0.5) * n / k)
        cap.set(cv2.CAP_PROP_POS_FRAMES, at)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        s = min(1.0, 768.0 / max(h, w))
        if s < 1.0:
            img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            frames.append({"t": round(at / fps, 1), "jpeg": base64.b64encode(buf.tobytes()).decode()})
    if not frames:
        print(json.dumps({"error": "The video could not be read. Try an MP4 or WebM file."})); sys.exit(1)
    print(json.dumps({"frames": frames}))
except Exception:
    print(json.dumps({"error": "The video could not be read. Try an MP4 or WebM file."})); sys.exit(1)
"#;

/// The size in pixels a PNG, JPEG or WebP picture says it has, read from its header without decoding it.
pub(crate) fn pixels(b: &[u8]) -> Option<u64> {
    let be = |i: usize| b.get(i..i + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]]) as u64);
    let le3 = |i: usize| b.get(i..i + 3).map(|x| x[0] as u64 | (x[1] as u64) << 8 | (x[2] as u64) << 16);
    if b.starts_with(b"\x89PNG") {
        return Some(be(16)? * be(20)?);
    }
    if b.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2;
        while i + 9 < b.len() {
            if b[i] != 0xFF {
                i += 1;
                continue;
            }
            let m = b[i + 1];
            if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
                let h = u16::from_be_bytes([b[i + 5], b[i + 6]]) as u64;
                let w = u16::from_be_bytes([b[i + 7], b[i + 8]]) as u64;
                return Some(w * h);
            }
            if m == 0xFF || m == 0x01 || (0xD0..=0xD9).contains(&m) {
                i += if m == 0xFF { 1 } else { 2 };
            } else {
                i += 2 + u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
            }
        }
        return None;
    }
    match b.get(12..16)? {
        b"VP8X" => Some((le3(24)? + 1) * (le3(27)? + 1)),
        b"VP8 " => {
            let w = u16::from_le_bytes([*b.get(26)?, *b.get(27)?]) as u64 & 0x3FFF;
            let h = u16::from_le_bytes([*b.get(28)?, *b.get(29)?]) as u64 & 0x3FFF;
            Some(w * h)
        }
        b"VP8L" => {
            let v = u32::from_le_bytes([*b.get(21)?, *b.get(22)?, *b.get(23)?, *b.get(24)?]);
            Some(((v & 0x3FFF) as u64 + 1) * (((v >> 14) & 0x3FFF) as u64 + 1))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_picture_header_gives_its_size_before_anything_is_decoded() {
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend(7000u32.to_be_bytes());
        png.extend(7000u32.to_be_bytes());
        assert_eq!(pixels(&png), Some(49_000_000));
        assert!(pixels(&png).unwrap() > MAX_PIXELS);
        // JPEG: SOI, then a baseline frame header of 300 x 200.
        let jpeg = [0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8, 0, 200, 1, 44, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];
        assert_eq!(pixels(&jpeg), Some(60_000));
        assert_eq!(pixels(b"not a picture"), None);
    }

    #[test]
    fn test_a_video_that_is_not_one_is_refused_and_leaves_no_file() {
        let before = std::fs::read_dir(std::env::temp_dir()).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("maya_video_")).count();
        let Some(python) = crate::maya::setup::find_pythons(None).into_iter().next() else {
            assert!(std::env::var("SRI_REQUIRE_PYTHON").is_err(), "no Python found");
            return;
        };
        let err = video_frames(b"this is not a video", &python).unwrap_err();
        assert!(err.contains("could not be read"), "{err}");
        let after = std::fs::read_dir(std::env::temp_dir()).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with("maya_video_")).count();
        assert_eq!(before, after, "the temporary video was left behind");
    }
}

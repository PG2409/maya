//! Local speech-to-text: a resident Python sidecar running Whisper on the CPU (the GPU holds the
//! LLM). Audio never leaves the machine. The sidecar starts on first use and stays loaded.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Longest wait for a helper to load its model or answer once; after that it is stopped.
const REPLY_LIMIT: Duration = Duration::from_secs(300);

const SIDECAR: &str = r#"
import sys, json, io, wave
import numpy as np, torch
from transformers import pipeline
torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
asr = pipeline("automatic-speech-recognition", model=sys.argv[1], device="cpu", torch_dtype=torch.float32)
sys.stdout.write(json.dumps({"ready": True}) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    try:
        raw = bytes.fromhex(json.loads(line)["wav_hex"])
        with wave.open(io.BytesIO(raw)) as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise ValueError("need 16-bit mono WAV")
            rate = w.getframerate()
            if w.getnframes() > rate * 60:
                raise ValueError("clip longer than 60 s")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        # Timestamps turn on long-form decoding; without them Whisper refuses clips over 30 s.
        text = asr({"raw": x, "sampling_rate": rate}, return_timestamps=True, return_language=True, generate_kwargs={"task": "transcribe"})
        # Whisper names the language in English, for example "german".
        out = {"text": text["text"].strip(), "language": next((c["language"] for c in text.get("chunks", []) if c.get("language")), None)}
    except Exception as e:
        out = {"error": type(e).__name__ + ": " + str(e)[:200]}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
"#;

pub struct Sidecar {
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    limit: Duration,
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        if let Ok(mut c) = self.child.lock() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn read_json(r: &mut BufReader<ChildStdout>) -> Result<serde_json::Value, String> {
    let mut line = String::new();
    if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        return Err("speech sidecar exited".into());
    }
    serde_json::from_str(&line).map_err(|e| format!("bad sidecar reply: {e}"))
}

impl Sidecar {
    /// Starts `script` under isolated Python (`-I`) and waits for its `{"ready": true}` line.
    pub fn start_script(python: &Path, script: &str, args: &[&std::ffi::OsStr]) -> Result<Self, String> {
        Self::spawn(Self::command(python, script, args), REPLY_LIMIT)?.ready()
    }

    fn command(python: &Path, script: &str, args: &[&std::ffi::OsStr]) -> Command {
        let mut cmd = Command::new(python);
        cmd.args(["-I", "-c", script])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        cmd
    }

    /// Starts a helper that must answer each request within `limit`.
    fn spawn(mut cmd: Command, limit: Duration) -> Result<Self, String> {
        let mut child = cmd.spawn().map_err(|e| format!("could not start the Python helper: {e}"))?;
        let stdin = child.stdin.take().ok_or("no sidecar stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("no sidecar stdout")?);
        Ok(Self { child: Arc::new(Mutex::new(child)), stdin, stdout, limit })
    }

    /// Waits until its model is loaded.
    fn ready(mut self) -> Result<Self, String> {
        if self.timed(|s| read_json(&mut s.stdout))?["ready"] != true {
            return Err("the Python helper failed to load its model".into());
        }
        Ok(self)
    }

    /// Sends one JSON request line and reads one JSON reply line.
    pub fn ask(&mut self, req: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.timed(|s| {
            writeln!(s.stdin, "{req}").map_err(|e| e.to_string())?;
            s.stdin.flush().map_err(|e| e.to_string())?;
            read_json(&mut s.stdout)
        })
    }

    /// Runs `f`, stopping the helper at the limit; its closed pipes then end a blocked read or write.
    fn timed<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        let (done, waiting) = std::sync::mpsc::channel::<()>();
        let (child, limit) = (Arc::clone(&self.child), self.limit);
        std::thread::spawn(move || {
            if waiting.recv_timeout(limit) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                if let Ok(mut c) = child.lock() {
                    let _ = c.kill();
                }
            }
        });
        let res = f(self);
        drop(done);
        res
    }

}

pub const MUTED: &str = "The microphone is off";

/// Checks a WAV header before it is handed to the sidecar.
pub fn check_wav(b: &[u8]) -> Result<(), &'static str> {
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("Send a 16-bit mono WAV recording");
    }
    Ok(())
}

/// The helper that is transcribing right now, so switching the microphone off can end it at once.
pub type InFlight = Mutex<Option<Arc<Mutex<Child>>>>;

/// Ends the transcription under way, if any. The helper loads its model again for the next one.
pub fn abort(now: &InFlight) -> bool {
    let Some(child) = now.lock().ok().and_then(|mut n| n.take()) else { return false };
    child.lock().is_ok_and(|mut c| c.kill().is_ok())
}

pub struct Voice {
    pub python: PathBuf,
    pub model: PathBuf,
    pub sidecar: Option<Sidecar>,
}

impl Voice {
    /// The words, and the language Whisper heard (its English name, in lower case). `now` holds the
    /// helper from the moment it starts, because loading its model takes longer than most clips.
    pub fn transcribe(&mut self, wav: &[u8], now: &InFlight, wanted: impl Fn() -> bool) -> Result<(String, Option<String>), String> {
        let cmd = Sidecar::command(&self.python, SIDECAR, &[self.model.as_os_str()]);
        let res = self.run(cmd, wav, now, wanted);
        let _ = now.lock().map(|mut n| n.take());
        res
    }

    fn run(&mut self, cmd: Command, wav: &[u8], now: &InFlight, wanted: impl Fn() -> bool) -> Result<(String, Option<String>), String> {
        let (helper, loaded) = match self.sidecar.take() {
            Some(s) => (s, true),
            None => (Sidecar::spawn(cmd, REPLY_LIMIT)?, false),
        };
        if let Ok(mut n) = now.lock() {
            *n = Some(Arc::clone(&helper.child));
        }
        // After `now` is set: a switch-off from here on finds the helper to end.
        if !wanted() {
            self.sidecar = loaded.then_some(helper);
            return Err(MUTED.into());
        }
        self.sidecar = Some(if loaded { helper } else { helper.ready()? });
        let reply = self.sidecar.as_mut().ok_or("speech sidecar missing")?.ask(&serde_json::json!({ "wav_hex": crate::maya::crypto::hex(wav) }));
        if reply.is_err() {
            // The helper itself failed (an error it reports is a normal reply): start a new one next time.
            self.sidecar = None;
        }
        let reply = reply?;
        match (reply["text"].as_str(), reply["error"].as_str()) {
            (Some(t), _) => Ok((t.to_string(), reply["language"].as_str().map(str::to_string))),
            (_, Some(e)) => Err(e.to_string()),
            _ => Err("empty sidecar reply".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_wav() {
        let mut h = b"RIFF\0\0\0\0WAVE".to_vec();
        h.resize(44, 0);
        assert!(super::check_wav(&h).is_ok());
        assert!(super::check_wav(b"not audio").is_err());
    }

    /// A stand-in helper: prints the ready line, then runs `then`.
    fn helper(then: &str, limit: Duration) -> Sidecar {
        let mut cmd = Command::new("powershell.exe");
        cmd.args(["-NoProfile", "-Command", &format!("[Console]::Out.WriteLine('{{\"ready\":true}}'); {then}")]);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        Sidecar::spawn(cmd, limit).unwrap().ready().unwrap()
    }

    #[test]
    fn test_a_helper_that_died_between_requests_is_replaced() {
        let s = helper("exit", REPLY_LIMIT);
        s.child.lock().unwrap().wait().unwrap();
        let mut v = Voice { python: "no-such-python".into(), model: "none".into(), sidecar: Some(s) };
        assert!(v.transcribe(b"x", &InFlight::default(), || true).is_err());
        assert!(v.sidecar.is_none(), "the next request must start a new helper");
    }

    #[test]
    fn test_an_error_answer_keeps_the_helper() {
        let s = helper("while ($null -ne [Console]::In.ReadLine()) { [Console]::Out.WriteLine('{\"error\":\"exited early\"}') }", REPLY_LIMIT);
        let mut v = Voice { python: "no-such-python".into(), model: "none".into(), sidecar: Some(s) };
        assert_eq!(v.transcribe(b"x", &InFlight::default(), || true), Err("exited early".to_string()));
        assert!(v.sidecar.is_some(), "the helper is fine; loading its model again would be slow");
    }

    #[test]
    fn test_switching_the_mic_off_ends_a_transcription_at_once() {
        let s = helper("$null = [Console]::In.ReadLine(); Start-Sleep 20", REPLY_LIMIT);
        let mut v = Voice { python: "no-such-python".into(), model: "none".into(), sidecar: Some(s) };
        let now = InFlight::default();
        assert!(!abort(&now), "nothing to end");
        let t = std::time::Instant::now();
        std::thread::scope(|s| {
            let answer = s.spawn(|| v.transcribe(b"x", &now, || true));
            while !abort(&now) {
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(answer.join().unwrap().is_err());
        });
        assert!(t.elapsed() < Duration::from_secs(8), "waited {:?}", t.elapsed());
        // Off just before: nothing is asked of the loaded helper, and it stays for the next time.
        let mut v = Voice { python: "no-such-python".into(), model: "none".into(), sidecar: Some(helper("Start-Sleep 20", REPLY_LIMIT)) };
        assert_eq!(v.transcribe(b"x", &now, || false), Err(MUTED.to_string()));
        assert!(v.sidecar.is_some());
        // Off while the model is still loading, which takes half a minute for Whisper.
        let mut v = Voice { python: "no-such-python".into(), model: "none".into(), sidecar: None };
        let mut slow = Command::new("powershell.exe");
        slow.args(["-NoProfile", "-Command", "Start-Sleep 20"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        let (t, now) = (std::time::Instant::now(), InFlight::default());
        std::thread::scope(|s| {
            let answer = s.spawn(|| v.run(slow, b"x", &now, || true));
            while !abort(&now) {
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(answer.join().unwrap().is_err());
        });
        assert!(t.elapsed() < Duration::from_secs(8) && v.sidecar.is_none(), "waited {:?}", t.elapsed());
    }

    #[test]
    fn test_a_stuck_helper_is_stopped_at_the_limit() {
        let mut s = helper("Start-Sleep 20", Duration::from_secs(3));
        let t = std::time::Instant::now();
        // Larger than the pipe, so the write blocks too.
        assert!(s.ask(&serde_json::json!({ "wav_hex": "0".repeat(1_000_000) })).is_err());
        assert!(t.elapsed() < Duration::from_secs(10), "waited {:?}", t.elapsed());
    }
}

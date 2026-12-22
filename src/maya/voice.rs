//! Local speech-to-text: a resident Python sidecar running Whisper on the CPU (the GPU holds the
//! LLM). Audio never leaves the machine. The sidecar starts on first use and stays loaded.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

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
        text = asr({"raw": x, "sampling_rate": rate}, generate_kwargs={"language": "en", "task": "transcribe"})["text"]
        out = {"text": text.strip()}
    except Exception as e:
        out = {"error": type(e).__name__ + ": " + str(e)[:200]}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
"#;

pub struct Sidecar {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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
    pub fn start(python: &Path, model: &Path) -> Result<Self, String> {
        Self::start_script(python, SIDECAR, &[model.as_os_str()])
    }

    /// Starts `script` under isolated Python (`-I`) and waits for its `{"ready": true}` line.
    pub fn start_script(python: &Path, script: &str, args: &[&std::ffi::OsStr]) -> Result<Self, String> {
        let mut child = Command::new(python)
            .args(["-I", "-c", script])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("could not start the Python helper: {e}"))?;
        let stdin = child.stdin.take().ok_or("no sidecar stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("no sidecar stdout")?);
        let mut s = Self { child, stdin, stdout };
        let ready = read_json(&mut s.stdout)?;
        if ready["ready"] != true {
            return Err("the Python helper failed to load its model".into());
        }
        Ok(s)
    }

    /// Sends one JSON request line and reads one JSON reply line.
    pub fn ask(&mut self, req: &serde_json::Value) -> Result<serde_json::Value, String> {
        writeln!(self.stdin, "{req}").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;
        read_json(&mut self.stdout)
    }

    pub fn transcribe(&mut self, wav: &[u8]) -> Result<String, String> {
        let reply = self.ask(&serde_json::json!({ "wav_hex": crate::maya::crypto::hex(wav) }))?;
        match (reply["text"].as_str(), reply["error"].as_str()) {
            (Some(t), _) => Ok(t.to_string()),
            (_, Some(e)) => Err(e.to_string()),
            _ => Err("empty sidecar reply".into()),
        }
    }
}

/// Checks a WAV header before it is handed to the sidecar.
pub fn check_wav(b: &[u8]) -> Result<(), &'static str> {
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("Send a 16-bit mono WAV recording");
    }
    Ok(())
}

pub struct Voice {
    pub python: PathBuf,
    pub model: PathBuf,
    pub sidecar: Option<Sidecar>,
}

impl Voice {
    pub fn transcribe(&mut self, wav: &[u8]) -> Result<String, String> {
        if self.sidecar.is_none() {
            self.sidecar = Some(Sidecar::start(&self.python, &self.model)?);
        }
        let res = self.sidecar.as_mut().ok_or("speech sidecar missing")?.transcribe(wav);
        if res.as_ref().is_err_and(|e| e.contains("exited") || e.contains("bad sidecar")) {
            // Restart cleanly next time.
            self.sidecar = None;
        }
        res
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_check_wav() {
        let mut h = b"RIFF\0\0\0\0WAVE".to_vec();
        h.resize(44, 0);
        assert!(super::check_wav(&h).is_ok());
        assert!(super::check_wav(b"not audio").is_err());
    }
}

//! Local speech-to-text: a resident Python sidecar running Whisper on the CPU (the GPU holds the
//! LLM). Audio never leaves the machine. The sidecar starts on first use and stays loaded.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Longest wait for a helper to load its model or answer once; after that it is stopped.
const REPLY_LIMIT: Duration = Duration::from_secs(300);

const SIDECAR: &str = include_str!("whisper.py");
/// The wake-word helper, run by `app/wake.rs`.
pub const WAKE: &str = include_str!("wake.py");

pub struct Sidecar {
    child: Arc<Mutex<Child>>,
    stdin: ChildStdin,
    /// None for a helper that speaks on its own: a thread reads it.
    stdout: Option<BufReader<ChildStdout>>,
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

fn read_json(r: &mut Option<BufReader<ChildStdout>>) -> Result<serde_json::Value, String> {
    let r = r.as_mut().ok_or("this helper is not asked")?;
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
        let stdout = Some(BufReader::new(child.stdout.take().ok_or("no sidecar stdout")?));
        Ok(Self { child: Arc::new(Mutex::new(child)), stdin, stdout, limit })
    }

    /// Waits until its model is loaded.
    fn ready(mut self) -> Result<Self, String> {
        if self.timed(|s| read_json(&mut s.stdout))?["ready"] != true {
            return Err("the Python helper failed to load its model".into());
        }
        Ok(self)
    }

    /// Starts a helper that speaks on its own: `heard` gets each line, and None when it has ended.
    /// It returns false when nobody listens any more.
    pub fn talking(python: &Path, script: &str, args: &[&std::ffi::OsStr], heard: impl Fn(Option<serde_json::Value>) -> bool + Send + 'static) -> Result<Self, String> {
        let mut s = Self::spawn(Self::command(python, script, args), Duration::from_secs(5))?;
        let mut lines = s.stdout.take();
        std::thread::spawn(move || {
            while let Ok(e) = read_json(&mut lines) {
                if !heard(Some(e)) {
                    return;
                }
            }
            heard(None);
        });
        Ok(s)
    }

    /// Sends one JSON line.
    pub fn tell(&mut self, order: &serde_json::Value) -> Result<(), String> {
        self.timed(|s| s.send(order))
    }

    fn send(&mut self, line: &serde_json::Value) -> Result<(), String> {
        writeln!(self.stdin, "{line}").and_then(|()| self.stdin.flush()).map_err(|e| e.to_string())
    }

    /// Sends one JSON request line and reads one JSON reply line.
    pub fn ask(&mut self, req: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.timed(|s| {
            s.send(req)?;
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

/// Checks a WAV header and size ceiling before hex encoding and sending to the sidecar.
pub fn check_wav(b: &[u8]) -> Result<(), &'static str> {
    const MAX_WAV_BYTES: usize = 6 * 1024 * 1024;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("Send a 16-bit mono WAV recording");
    }
    if b.len() > MAX_WAV_BYTES {
        return Err("Recording is too long (maximum 6 MB)");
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

    /// Loads the model before there is anything to write down: that takes longer than most clips.
    pub fn prepare(&mut self, now: &InFlight, wanted: impl Fn() -> bool) -> Result<(), String> {
        let cmd = Sidecar::command(&self.python, SIDECAR, &[self.model.as_os_str()]);
        let res = self.start(cmd, now, wanted);
        let _ = now.lock().map(|mut n| n.take());
        res
    }

    fn start(&mut self, cmd: Command, now: &InFlight, wanted: impl Fn() -> bool) -> Result<(), String> {
        let (helper, loaded) = match self.sidecar.take() {
            Some(s) => (s, true),
            None => (Sidecar::spawn(cmd, REPLY_LIMIT)?, false),
        };
        if let Ok(mut n) = now.lock() {
            *n = Some(Arc::clone(&helper.child));
        }
        // After `now` is set: a switch-off from here on finds the helper to end.
        if !wanted() {
            let alive = loaded && helper.child.lock().is_ok_and(|mut c| matches!(c.try_wait(), Ok(None)));
            self.sidecar = alive.then_some(helper);
            return Err(MUTED.into());
        }
        self.sidecar = Some(if loaded { helper } else { helper.ready()? });
        Ok(())
    }

    fn run(&mut self, cmd: Command, wav: &[u8], now: &InFlight, wanted: impl Fn() -> bool) -> Result<(String, Option<String>), String> {
        self.start(cmd, now, wanted)?;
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

/// DeskDive-style voice input mode shared across both windows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    #[default]
    Off,
    PushToTalk,
    HandsFree,
}

/// Cursor location and target window captured during Hold-F8 Point-and-Talk.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PointerContext {
    pub x: i32,
    pub y: i32,
    #[serde(default)]
    pub window: String,
    #[serde(default)]
    pub control: String,
}

/// Attaches the pointed UI context to a Point-and-Talk transcript without clicking.
pub fn format_point_and_talk(transcript: &str, ptr: Option<&PointerContext>) -> String {
    let text = transcript.trim();
    let Some(p) = ptr else { return text.to_string() };
    let target = if !p.control.trim().is_empty() {
        format!("{} in {}", p.control.trim(), p.window.trim())
    } else if !p.window.trim().is_empty() {
        p.window.trim().to_string()
    } else {
        "screen".to_string()
    };
    format!("[Pointed at ({}, {}) on {target}] {text}", p.x, p.y)
}

/// The mark `format_point_and_talk` put before the words, and the words.
pub fn pointed(text: &str) -> (Option<&str>, &str) {
    match text.strip_prefix("[Pointed at ").and_then(|t| t.split_once("] ")) {
        Some((at, said)) => (Some(at), said),
        None => (None, text),
    }
}

/// "stop" or "pause" when that is all that was said: it goes to the brake, not to the model.
pub fn brake(text: &str) -> Option<&'static str> {
    let text = pointed(text).1.to_lowercase();
    let mut words = text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty() && !["maya", "hey", "ok", "okay", "please", "now", "it", "that", "everything"].contains(w));
    let first = words.next()?;
    if words.any(|w| w != first) {
        return None;
    }
    match first {
        "stop" | "cancel" => Some("stop"),
        "pause" => Some("pause"),
        _ => None,
    }
}

/// Tells when F8 is held long enough to mean "listen": a tap belongs to the app in front.
#[derive(Default)]
pub struct TalkKey {
    down: Option<Duration>,
    held: bool,
}

impl TalkKey {
    /// One look at the key, `now` counted from any fixed moment. Some(true): it is held now; Some(false): it came up.
    pub fn look(&mut self, down: bool, now: Duration) -> Option<bool> {
        if !down {
            self.down = None;
            return std::mem::take(&mut self.held).then_some(false);
        }
        let since = *self.down.get_or_insert(now);
        if self.held || now.saturating_sub(since) < Duration::from_millis(250) {
            return None;
        }
        self.held = true;
        Some(true)
    }
}

#[cfg(test)]
pub(crate) mod tests {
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
        // Getting ready keeps the helper for the words that follow, and does nothing when switched off.
        assert_eq!(v.prepare(&now, || true), Ok(()));
        assert!(v.sidecar.is_some() && v.prepare(&now, || false).is_err());
        // Off while the model is still loading, which takes ten seconds or more for Whisper.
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

    /// Stand-ins for the two packages: the first loud sound is the word. Then the real script runs.
    pub(crate) const PRETEND: &str = r#"
import sys, types, threading, time, json, numpy as np
for name in ("onnxruntime", "openwakeword", "openwakeword.model", "sounddevice"):
    sys.modules[name] = types.ModuleType(name)
class Model:
    def __init__(self, wakeword_models, inference_framework): pass
    def predict(self, x): return {"maya": 0.9 if np.abs(x).max() > 9000 else 0.0}
sys.modules["openwakeword.model"].Model = Model
class Mic:
    def __init__(self, blocksize, callback, **_): self.n, self.cb, self.on = blocksize, callback, False
    def start(self):
        self.on = True
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        # quiet, the word, (a pause and) a command, quiet
        for amp, count in SOUND:
            for _ in range(count):
                if not self.on: return
                self.cb((np.ones(self.n) * amp).astype(np.int16).tobytes(), self.n, None, None)
                time.sleep(0.001)
        while self.on:
            self.cb(bytes(self.n * 2), self.n, None, None)
            time.sleep(0.001)
    def abort(self): self.on = False
    def close(self): pass
sys.modules["sounddevice"].RawInputStream = Mic
"#;

    /// The real wake.py against pretend sound. Runs when SRI_PYTHON points at a Python with numpy; skipped otherwise.
    #[test]
    fn test_the_wake_helper_records_the_command_and_closes_the_microphone_when_paused() {
        let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
            eprintln!("skipped: set SRI_PYTHON to a Python with numpy");
            return;
        };
        let start = |sound: &str| {
            let (tx, rx) = std::sync::mpsc::channel();
            let script = format!("SOUND = {sound}\n{PRETEND}\n{WAKE}");
            let args: [&std::ffi::OsStr; 3] = ["none.onnx".as_ref(), "maya".as_ref(), "0.5".as_ref()];
            let s = Sidecar::talking(&python, &script, &args, move |e| tx.send(e).is_ok()).unwrap();
            (s, rx)
        };
        type Lines = std::sync::mpsc::Receiver<Option<serde_json::Value>>;
        let next = |rx: &Lines| rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        let name = |rx: &Lines| next(rx)["event"].as_str().unwrap().to_string();
        let order = |c: &str| serde_json::json!({ "cmd": c });
        // In one breath, and with a second of silence after the word.
        for sound in ["[(0, 20), (12000, 4), (6000, 10)]", "[(0, 20), (12000, 4), (0, 12), (6000, 10)]"] {
            let (mut s, rx) = start(sound);
            assert_eq!(name(&rx), "ready");
            assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "it starts with the microphone closed");
            s.tell(&order("resume")).unwrap();
            assert_eq!(name(&rx), "open");
            let wake = next(&rx);
            assert_eq!((wake["event"].as_str(), wake["word"].as_str()), (Some("wake"), Some("maya")));
            let done = next(&rx);
            assert_eq!(done["event"], "command", "{sound}");
            let wav = crate::maya::crypto::unhex(done["wav_hex"].as_str().unwrap()).unwrap();
            assert!(check_wav(&wav).is_ok());
            let loud = wav[44..].as_chunks::<2>().0.iter().filter(|b| i16::from_le_bytes(**b) == 6000).count();
            assert_eq!(loud, 10 * 1280, "no word of the command is lost");
            s.tell(&order("pause")).unwrap();
            assert_eq!(name(&rx), "shut");
            drop(s);
            assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), None);
        }
        // The word and then nothing; and a pause in the middle of a command throws it away.
        let (mut s, rx) = start("[(0, 20), (12000, 1)]");
        s.tell(&order("resume")).unwrap();
        assert_eq!([name(&rx), name(&rx), name(&rx), name(&rx)], ["ready", "open", "wake", "nothing"]);
        drop(s);
        let (mut s, rx) = start("[(0, 20), (12000, 100000)]");
        s.tell(&order("resume")).unwrap();
        assert_eq!([name(&rx), name(&rx), name(&rx)], ["ready", "open", "wake"]);
        s.tell(&order("pause")).unwrap();
        s.tell(&order("stop")).unwrap();
        let rest: Vec<_> = std::iter::from_fn(|| rx.recv_timeout(Duration::from_secs(10)).unwrap()).collect();
        assert!(rest.iter().all(|e| e["event"] == "shut"), "{rest:?}");
    }

    /// The model remembers the last seconds of sound; the word in them must not wake her a second time.
    #[test]
    fn test_a_word_already_heard_does_not_wake_the_helper_again() {
        let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
            eprintln!("skipped: set SRI_PYTHON to a Python with numpy");
            return;
        };
        // (what this version can do, whether silence pushes the word out of its memory)
        let kinds = [
            ("new", "class P:\n    def reset(self): Model.held = 0\nModel.preprocessor = P()\nModel.reset = lambda s: s.preprocessor.reset()", 0),
            ("old: reset() keeps the sound", "Model.reset = lambda s: None", 1),
            ("no reset()", "", 1),
            ("reset() fails", "class P:\n    def reset(self): raise ValueError\nModel.preprocessor = P()\nModel.reset = lambda s: s.preprocessor.reset()", 1),
        ];
        std::thread::scope(|all| {
            for (kind, can, fades) in kinds {
                let python = &python;
                all.spawn(move || {
                    let memory = format!("Model.held = 0\ndef predict(self, x):\n    Model.held = 16 if np.abs(x).max() > 9000 else max(0, Model.held - {fades})\n    return {{'maya': 0.9 if Model.held else 0.0}}\nModel.predict = predict\n{can}");
                    let script = format!("SOUND = [(0, 20), (12000, 1)]\n{PRETEND}\n{memory}\n{WAKE}");
                    let (tx, rx) = std::sync::mpsc::channel();
                    let mut s = Sidecar::talking(python, &script, &["m.onnx".as_ref(), "maya".as_ref(), "0.5".as_ref()], move |e| tx.send(e).is_ok()).unwrap();
                    s.tell(&serde_json::json!({ "cmd": "resume" })).unwrap();
                    for want in ["ready", "open", "wake", "nothing"] {
                        assert_eq!(rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap()["event"], want, "{kind}");
                    }
                    assert!(rx.recv_timeout(Duration::from_millis(700)).is_err(), "{kind}: it woke again");
                });
            }
        });
    }

    #[test]
    fn test_the_wake_helper_names_the_model_files_that_are_missing() {
        let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
            eprintln!("skipped: set SRI_PYTHON to a Python with numpy");
            return;
        };
        let dir = std::env::temp_dir().join(format!("maya_wake_files_{}", std::process::id()));
        let package = dir.join("package");
        std::fs::create_dir_all(package.join("resources").join("models")).unwrap();
        let fails = |error: &str| {
            let (tx, rx) = std::sync::mpsc::channel();
            let broken = format!("sys.modules['openwakeword'].__path__ = [{:?}]\ndef init(self, **_): {error}\nModel.__init__ = init", package.display().to_string());
            let script = format!("SOUND = []\n{PRETEND}\n{broken}\n{WAKE}");
            let _s = Sidecar::talking(&python, &script, &[dir.join("maya.onnx").as_os_str(), "maya".as_ref(), "0.5".as_ref()], move |e| tx.send(e).is_ok()).unwrap();
            let e = rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
            assert_eq!((e["event"].as_str(), e["again"].as_bool()), (Some("error"), Some(false)));
            e["message"].as_str().unwrap().to_string()
        };
        let both = fails("raise RuntimeError('NO_SUCHFILE')");
        assert!(both.contains("melspectrogram.onnx") && both.contains("embedding_model.onnx") && both.contains(&dir.display().to_string()), "{both}");
        // A version that tries to fetch them is still refused, and says the same.
        let fetches = fails("import socket; socket.create_connection(('127.0.0.1', 9))");
        assert!(fetches.contains("melspectrogram.onnx"), "{fetches}");
        // One beside the model, one inside the package: then it is something else, and that is what it says.
        std::fs::write(dir.join("melspectrogram.onnx"), "x").unwrap();
        let one = fails("raise RuntimeError('NO_SUCHFILE')");
        assert!(!one.contains("melspectrogram.onnx") && one.contains("embedding_model.onnx"), "{one}");
        std::fs::write(package.join("resources").join("models").join("embedding_model.onnx"), "x").unwrap();
        let other = fails("raise RuntimeError('bad graph')");
        assert!(other.contains("bad graph") && !other.contains("embedding_model.onnx"), "{other}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_the_wake_helper_names_the_missing_package() {
        let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
            eprintln!("skipped: set SRI_PYTHON to a Python");
            return;
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let script = format!("import importlib.util\nimportlib.util.find_spec = lambda m: None\n{WAKE}");
        let _s = Sidecar::talking(&python, &script, &["m.onnx".as_ref(), "maya".as_ref(), "0.5".as_ref()], move |e| tx.send(e).is_ok()).unwrap();
        let e = rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
        assert!(e["event"] == "error" && e["message"].as_str().unwrap().contains("openwakeword, sounddevice"), "{e}");
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), None);
    }

    #[test]
    fn test_a_stuck_helper_is_stopped_at_the_limit() {
        let mut s = helper("Start-Sleep 20", Duration::from_secs(3));
        let t = std::time::Instant::now();
        // Larger than the pipe, so the write blocks too.
        assert!(s.ask(&serde_json::json!({ "wav_hex": "0".repeat(1_000_000) })).is_err());
        assert!(t.elapsed() < Duration::from_secs(10), "waited {:?}", t.elapsed());
    }

    #[test]
    fn test_voice_mode_serde_defaults_and_roundtrip() {
        assert_eq!(VoiceMode::default(), VoiceMode::Off);
        for m in [VoiceMode::Off, VoiceMode::PushToTalk, VoiceMode::HandsFree] {
            let s = serde_json::to_string(&m).unwrap();
            assert_eq!(serde_json::from_str::<VoiceMode>(&s).unwrap(), m);
        }
    }

    #[test]
    fn test_f8_has_to_be_held_and_always_comes_up() {
        let ms = Duration::from_millis;
        let mut k = TalkKey::default();
        assert_eq!([k.look(true, ms(0)), k.look(true, ms(200)), k.look(false, ms(220))], [None, None, None], "a tap is the app's own F8");
        assert_eq!([k.look(true, ms(300)), k.look(true, ms(560)), k.look(true, ms(900))], [None, Some(true), None]);
        assert_eq!([k.look(false, ms(920)), k.look(false, ms(940))], [Some(false), None]);
    }

    #[test]
    fn test_only_a_bare_stop_or_pause_is_a_brake() {
        for t in ["Stop.", "stop stop stop", "Maya, please stop it!", "Cancel", "[Pointed at (1, 2) on Edge] stop"] {
            assert_eq!(brake(t), Some("stop"), "{t}");
        }
        assert_eq!(brake("OK, pause."), Some("pause"));
        for t in ["", "stop the music in Edge", "don't stop", "pause at the second page", "cancel or stop", "hello"] {
            assert_eq!(brake(t), None, "{t}");
        }
    }

    #[test]
    fn test_format_point_and_talk_includes_cursor_context() {
        let p = PointerContext { x: 420, y: 180, window: "Edge".into(), control: "Search".into() };
        let msg = format_point_and_talk("click this", Some(&p));
        assert!(msg.contains("(420, 180)") && msg.contains("Search in Edge") && msg.ends_with("click this"), "{msg}");
        assert_eq!(pointed(&msg), (Some("(420, 180) on Search in Edge"), "click this"));
        assert_eq!(pointed("hello"), (None, "hello"));
        assert_eq!(format_point_and_talk("hello", None), "hello");
    }
}

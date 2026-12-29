//! The wake word: a small helper (`wake.py`) listens for one word and records the command after it.
//! This file decides when its microphone may be open, writes the command down with Whisper and hands
//! the words to a signed-in window, which sends them like any spoken message: the approval cards and
//! the action log are the ordinary ones. Off until the person switches it on.

use super::*;
use crate::maya::hud;


/// After Esc or Stop the microphone stays closed this long.
const REST: Duration = Duration::from_secs(3);
/// The helper ends a command after 28 s, and gives up 6 s after a word with nothing behind it.
const LISTEN_LIMIT: Duration = Duration::from_secs(40);
/// How long a window has to fetch the words.
const FETCH_LIMIT: Duration = Duration::from_secs(10);
const RETRY: Duration = Duration::from_secs(15);
/// How long a problem stays on the pill.
const SHOWN: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, PartialEq, serde::Serialize, Deserialize)]
#[serde(default)]
pub(super) struct WakeSettings {
    /// None: never chosen, so `--wake-word` decides.
    on: Option<bool>,
    word: String,
    /// How sure the detector must be, 0.1 to 0.95. Lower wakes more easily.
    threshold: f32,
    model: Option<PathBuf>,
}

impl Default for WakeSettings {
    fn default() -> Self {
        Self { on: None, word: "maya".into(), threshold: 0.5, model: None }
    }
}

fn load_settings(space: &Path) -> WakeSettings {
    match std::fs::read(space.join("wake.json")) {
        // A damaged file must not open a microphone.
        Ok(b) => serde_json::from_slice(&b).unwrap_or(WakeSettings { on: Some(false), ..Default::default() }),
        Err(_) => WakeSettings::default(),
    }
}

/// A window with the live feed open.
struct Seat {
    id: u64,
    token: String,
    user_id: String,
    window: String,
    settings: WakeSettings,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Listening,
    Transcribing,
    Thinking,
}

struct Turn {
    id: u64,
    user_id: String,
    word: String,
    phase: Phase,
    since: Instant,
    /// What was said, until one window takes it.
    heard: Option<Value>,
}

struct Trouble {
    text: String,
    at: Instant,
    again: bool,
}

#[derive(Default)]
pub(super) struct Wake {
    seats: Vec<Seat>,
    count: u64,
    turn: Option<Turn>,
    trouble: Option<Trouble>,
    rest_until: Option<Instant>,
    stops: Option<u64>,
    /// Why the microphone is closed, or "ready".
    state: &'static str,
}

/// What the helper's microphone should be now. Off: no helper at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Ears {
    Off,
    Shut,
    Open,
}

/// A recorded command, waiting to be written down.
pub(super) struct Clip {
    turn: u64,
    user_id: String,
    word: String,
    pub(super) wav: Vec<u8>,
}

/// Keeps a window's place while its feed is open.
pub(super) struct SeatGuard<'a>(&'a AppState, u64);

impl Drop for SeatGuard<'_> {
    fn drop(&mut self) {
        let Ok(mut w) = self.0.wake.lock() else { return };
        let Some(i) = w.seats.iter().position(|s| s.id == self.1) else { return };
        let gone = w.seats.remove(i);
        // The same window may have opened its next feed already.
        if gone.window.is_empty() || w.seats.iter().any(|s| s.window == gone.window) {
            return;
        }
        drop(w);
        self.0.tell_windows(|m| {
            m.speaking.remove(&gone.window);
            if m.live.get(&gone.user_id).is_some_and(|(_, w)| *w == gone.window) {
                m.live.remove(&gone.user_id);
            }
        });
    }
}

/// The words after the wake word; what was said before it was not for Maya.
fn after_word<'a>(text: &'a str, word: &str) -> &'a str {
    let plain = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
    let word: Vec<String> = word.split_whitespace().map(plain).collect();
    let mut at = Vec::new(); // (where a word ends, the word)
    let mut from = 0;
    for w in text.split_whitespace() {
        let start = from + text[from..].find(w).unwrap_or(0);
        from = start + w.len();
        at.push((from, plain(w)));
    }
    // 1.2 seconds are kept from before the word was recognised: room for a few other words.
    let found = at.windows(word.len().max(1)).take(6).find(|w| w.iter().map(|(_, w)| w).eq(word.iter()));
    let rest = found.and_then(|w| w.last()).map_or(text, |(end, _)| &text[*end..]);
    rest.trim_start_matches(|c: char| !c.is_alphanumeric()).trim_end()
}

impl AppState {
    pub(super) fn wake_seat(&self, ctx: &Ctx, window: &str) -> SeatGuard<'_> {
        let settings = load_settings(&ctx.space);
        let id = self.wake.lock().map_or(0, |mut w| {
            w.count += 1;
            let id = w.count;
            w.seats.push(Seat { id, token: ctx.token.clone(), user_id: ctx.user_id.clone(), window: window.to_string(), settings });
            id
        });
        SeatGuard(self, id)
    }

    fn wake_on(&self, s: &WakeSettings) -> bool {
        self.local_files && s.on.unwrap_or(self.wake_flag)
    }

    pub(super) fn wake_chosen(&self, ctx: &Ctx) -> bool {
        self.wake_on(&load_settings(&ctx.space))
    }

    /// The window the wake word works for: the one opened last whose account wants it.
    fn wake_for(&self) -> Option<(String, String, WakeSettings)> {
        let w = self.wake.lock().ok()?;
        w.seats.iter().rev().find(|s| self.wake_on(&s.settings)).map(|s| (s.token.clone(), s.user_id.clone(), s.settings.clone()))
    }

    /// Why nothing may be heard now.
    fn wake_shut(&self, token: &str, user_id: &str, now: Instant) -> Option<&'static str> {
        // A lock that can't be read counts as a reason: the microphone stays closed.
        let session = self.sessions.lock().ok().and_then(|mut s| s.get_mut(token, now).map(|s| s.flagged.is_some()));
        if session != Some(false) {
            return Some("flagged");
        }
        let Ok(m) = self.mics.lock() else { return Some("mic off") };
        if m.off.contains(user_id) {
            return Some("mic off");
        }
        if m.speaking.values().any(|since| now.saturating_duration_since(*since) < Duration::from_secs(60)) {
            return Some("speaking");
        }
        if m.live.get(user_id).is_some_and(|(s, _)| matches!(s.as_str(), "listening" | "transcribing")) {
            return Some("in use");
        }
        drop(m);
        // Held for seconds while an allowed action runs: that is no moment to listen, nor to wait.
        let Ok(cards) = self.proposals.try_lock() else { return Some("confirm") };
        let waiting = cards.values().any(|p| p.outcome.is_none() && p.token == token && now.saturating_duration_since(p.created).as_secs() < proposal_secs(&p.action));
        waiting.then_some("confirm")
    }

    /// Ends the turn; words that come later find no turn and are dropped.
    fn wake_end(&self) {
        let ended = self.wake.lock().ok().and_then(|mut w| w.turn.take());
        let Some(t) = ended else { return };
        if self.mics.lock().is_ok_and(|m| m.hearing.as_ref() == Some(&t.user_id)) {
            crate::maya::voice::abort(&self.hearing);
        }
        let _ = hud::update_status("ready", "");
        self.tell_windows(|_| {});
    }

    fn wake_trouble(&self, text: &str, again: bool, now: Instant) {
        self.wake_end();
        crate::maya::log::error(&format!("wake word: {text}"));
        if let Ok(mut w) = self.wake.lock() {
            w.trouble = Some(Trouble { text: text.to_string(), at: now, again });
            w.state = "error";
        }
        let _ = hud::update_status("mic_error", text);
        self.tell_windows(|_| {});
    }

    /// One look, many times a second: what the helper should do now, with which settings.
    /// `stops`: how often Stop was pressed so far.
    pub(super) fn wake_step(&self, esc: bool, stops: u64, now: Instant) -> (Ears, Option<WakeSettings>) {
        let seat = self.wake_for();
        let shut = seat.as_ref().and_then(|(token, user, _)| self.wake_shut(token, user, now));
        let Ok(mut w) = self.wake.lock() else { return (Ears::Off, None) };
        let stopped = w.stops.replace(stops).is_some_and(|s| s != stops) || (esc && w.turn.is_some());
        if stopped {
            w.rest_until = Some(now + REST);
        }
        if w.rest_until.is_some_and(|t| now >= t) {
            w.rest_until = None;
        }
        if w.trouble.as_ref().is_some_and(|t| t.again && now.saturating_duration_since(t.at) >= RETRY) {
            w.trouble = None;
        }
        let resting = w.rest_until.is_some();
        let end = w.turn.as_ref().is_some_and(|t| {
            let age = now.saturating_duration_since(t.since);
            let over = match t.phase {
                Phase::Listening => age > LISTEN_LIMIT,
                Phase::Transcribing => false, // the speech helper has its own limit
                Phase::Thinking => age > FETCH_LIMIT,
            };
            over || resting || shut.is_some() || seat.as_ref().is_none_or(|(_, u, _)| *u != t.user_id)
        });
        let phase = w.turn.as_ref().filter(|_| !end).map(|t| t.phase);
        let unfetched = !resting && shut.is_none() && w.turn.as_ref().is_some_and(|t| t.phase == Phase::Thinking && now.saturating_duration_since(t.since) > FETCH_LIMIT);
        let (ears, state) = match (&seat, &w.trouble, shut, phase) {
            (None, ..) => (Ears::Off, "off"),
            (_, Some(_), ..) => (Ears::Off, "error"),
            (_, _, Some(why), _) => (Ears::Shut, why),
            _ if resting => (Ears::Shut, "stopped"),
            (.., Some(Phase::Transcribing | Phase::Thinking)) => (Ears::Shut, "ready"),
            _ => (Ears::Open, "ready"),
        };
        let news = w.state != state;
        w.state = state;
        drop(w);
        if end {
            self.wake_end();
            if unfetched {
                crate::maya::log::error("wake word: no window fetched the words");
                let _ = hud::update_status("mic_error", "Maya's window did not answer. Say it again");
            }
        } else if let Some((phase, caption)) = phase.map(shown) {
            let _ = hud::update_status(phase, caption); // the pill hides what nobody reports for 5 s
        }
        if news {
            self.tell_windows(|_| {});
        }
        (ears, seat.map(|(_, _, s)| s))
    }

    /// One line from the helper. Some: a command to write down.
    pub(super) fn wake_event(&self, e: &Value, now: Instant) -> Option<Clip> {
        match e["event"].as_str()? {
            "wake" => {
                let (token, user_id, s) = self.wake_for()?;
                if self.wake_shut(&token, &user_id, now).is_some() {
                    return None;
                }
                let mut w = self.wake.lock().ok()?;
                if w.turn.is_some() || w.trouble.is_some() || w.rest_until.is_some_and(|t| now < t) {
                    return None;
                }
                w.count += 1;
                w.turn = Some(Turn { id: w.count, user_id, word: s.word, phase: Phase::Listening, since: now, heard: None });
                drop(w);
                self.wake_shows(Phase::Listening);
            }
            "command" => {
                let wav = crate::maya::crypto::unhex(e["wav_hex"].as_str()?)?;
                let mut w = self.wake.lock().ok()?;
                let t = w.turn.as_mut().filter(|t| t.phase == Phase::Listening)?;
                (t.phase, t.since) = (Phase::Transcribing, now);
                let clip = Clip { turn: t.id, user_id: t.user_id.clone(), word: t.word.clone(), wav };
                drop(w);
                self.wake_shows(Phase::Transcribing);
                return Some(clip);
            }
            "nothing" => self.wake_end(),
            "error" => self.wake_trouble(e["message"].as_str().unwrap_or("The wake word stopped"), e["again"] == true, now),
            _ => {}
        }
        None
    }

    fn wake_shows(&self, phase: Phase) {
        let (phase, caption) = shown(phase);
        let _ = hud::update_status(phase, caption);
        self.tell_windows(|_| {});
    }

    fn wake_wants(&self, clip: &Clip) -> bool {
        self.mic_on(&clip.user_id) && self.wake.lock().is_ok_and(|w| w.turn.as_ref().is_some_and(|t| t.id == clip.turn))
    }

    /// What Whisper made of the command.
    pub(super) fn wake_heard(&self, clip: &Clip, heard: Result<(String, Option<String>), (Status, String)>) {
        if !self.wake_wants(clip) {
            return;
        }
        let (text, language) = match heard {
            Ok(h) => h,
            Err((_, why)) => return self.wake_trouble(&why, true, Instant::now()),
        };
        let text = after_word(&text, &clip.word);
        if text.is_empty() {
            return self.wake_end();
        }
        let (brake, desk) = spoken_brake(self, text).unzip();
        if desk == Some(true) {
            // The task has stopped or paused already, and its window says so.
            return self.wake_end();
        }
        let Ok(mut w) = self.wake.lock() else { return };
        // Stopped this very moment: nothing more is shown.
        let Some(t) = w.turn.as_mut().filter(|t| t.id == clip.turn) else { return };
        (t.phase, t.since) = (Phase::Thinking, Instant::now());
        t.heard = Some(json!({ "text": text, "language": language, "brake": brake, "desk": desk }));
        drop(w);
        self.wake_shows(Phase::Thinking);
    }

    /// The words of turn `id`, for the first window of that account that asks.
    pub(super) fn wake_take(&self, ctx: &Ctx, id: u64) -> Option<Value> {
        if ctx.flagged.is_some() || !self.mic_on(&ctx.user_id) {
            return None;
        }
        let mut w = self.wake.lock().ok()?;
        w.turn.as_ref().filter(|t| t.id == id && t.user_id == ctx.user_id && t.heard.is_some())?;
        let heard = w.turn.take()?.heard;
        drop(w);
        self.tell_windows(|_| {});
        heard
    }

    /// What the pill shows for the wake word, over a window that has nothing to say.
    pub(super) fn wake_pill(&self) -> Option<(&'static str, String)> {
        let w = self.wake.lock().ok()?;
        if let Some(t) = &w.turn {
            let (phase, caption) = shown(t.phase);
            return Some((phase, caption.into()));
        }
        w.trouble.as_ref().filter(|t| t.at.elapsed() < SHOWN).map(|t| ("mic_error", t.text.clone()))
    }

    /// For the live feed: never the words themselves.
    pub(super) fn wake_feed(&self, user_id: &str) -> Value {
        let Ok(w) = self.wake.lock() else { return json!({ "state": "off", "heard": 0 }) };
        let Some(s) = w.seats.iter().rev().find(|s| s.user_id == user_id && self.wake_on(&s.settings)) else {
            return json!({ "state": "off", "heard": 0 });
        };
        let turn = w.turn.as_ref().filter(|t| t.user_id == user_id);
        let state = turn.map_or(if w.state.is_empty() { "off" } else { w.state }, |t| shown(t.phase).0);
        json!({ "state": state, "word": s.settings.word, "why": w.trouble.as_ref().map(|t| &t.text), "heard": turn.filter(|t| t.heard.is_some()).map_or(0, |t| t.id) })
    }
}

fn shown(phase: Phase) -> (&'static str, &'static str) {
    match phase {
        Phase::Listening => ("listening", "Listening..."),
        Phase::Transcribing => ("transcribing", ""),
        Phase::Thinking => ("thinking", ""),
    }
}

// ---------- settings ----------

fn here(app: &AppState) -> Result<(), Refusal> {
    if app.local_files { Ok(()) } else { Err(refuse(Status::Forbidden, "The wake word works only when Maya runs on this computer")) }
}

pub(super) fn wake_view(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    here(app)?;
    let s = load_settings(&ctx.space);
    let mut v = app.wake_feed(&ctx.user_id);
    v["on"] = json!(app.wake_on(&s));
    v["word"] = json!(s.word);
    v["threshold"] = json!(s.threshold);
    v["model"] = json!(s.model.map(|p| p.display().to_string()));
    Ok(v)
}

#[derive(Deserialize)]
pub(super) struct WakeReq {
    #[serde(default)]
    on: Option<bool>,
    #[serde(default)]
    word: Option<String>,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    model: Option<String>,
}

/// Saves the account's choice; `on` starts and stops it.
pub(super) fn wake_save(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    here(app)?;
    let bad = |e: &str| refuse(Status::BadRequest, e);
    let req: WakeReq = parse(body).map_err(|e| bad(&e))?;
    let mut s = load_settings(&ctx.space);
    if let Some(word) = &req.word {
        let word = word.trim().to_lowercase();
        if !(2..=30).contains(&word.chars().count()) || !word.chars().all(|c| c.is_alphanumeric() || c == ' ') {
            return Err(bad("The wake word is 2 to 30 letters"));
        }
        s.word = word;
    }
    if let Some(t) = req.threshold {
        if !(0.1..=0.95).contains(&t) {
            return Err(bad("The sensitivity is out of range"));
        }
        s.threshold = t;
    }
    if let Some(path) = &req.model {
        s.model = setup::typed(path).map_err(|e| bad(&format!("Wake-word model: {e}")))?;
        if let Some(p) = &s.model {
            let full = std::fs::canonicalize(p).ok();
            let ours = || app.models_dir().and_then(|d| std::fs::canonicalize(d).ok()).is_some_and(|d| full.as_ref().is_some_and(|f| f.starts_with(d)));
            if may_set_up(app, ctx).is_err() && !ours() {
                return Err(refuse(Status::Forbidden, "Only an administrator can choose a wake-word model outside the models folder"));
            }
            if !p.is_file() || !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                return Err(bad("Wake-word model: choose a file that ends in .onnx"));
            }
        }
    }
    if let Some(on) = req.on {
        s.on = Some(on);
        let setup = app.setup();
        let lacks = if s.model.is_none() {
            Some("Choose a wake-word model first: an openWakeWord file that ends in .onnx")
        } else if setup.python.is_none() {
            Some("Choose a Python in Settings first")
        } else if !setup.voice.as_deref().is_some_and(setup::is_voice) {
            Some("Choose a speech model first: without it Maya can't write down what you say")
        } else {
            None
        };
        if let Some(why) = lacks.filter(|_| on) {
            return Err(bad(why));
        }
    }
    let text = serde_json::to_vec(&s).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    crate::maya::save_file(&ctx.space.join("wake.json"), text).map_err(|e| refuse(Status::Internal, &format!("The wake word was not saved: {e}")))?;
    {
        let mut w = locked(&app.wake)?;
        w.seats.iter_mut().filter(|x| x.user_id == ctx.user_id).for_each(|x| x.settings = s.clone());
        w.trouble = None;
    }
    app.wake_end();
    app.tell_windows(|_| {});
    wake_view(app, ctx)
}

// ---------- the helper ----------

/// The running helper and what it was told last.
#[cfg(windows)]
struct Helper {
    run: crate::maya::voice::Sidecar,
    of: (PathBuf, Option<PathBuf>, String),
    threshold: f32,
    open: bool,
    began: Instant,
    ready: bool,
}

/// Keeps the helper in step with `wake_step` for as long as Maya runs.
#[cfg(windows)]
pub fn watch_wake_word(app: Arc<AppState>) {
    watch(app, crate::maya::voice::WAKE.to_string());
}

#[cfg(windows)]
pub(super) fn watch(app: Arc<AppState>, script: String) {
    std::thread::spawn(move || {
        let (tell, lines) = std::sync::mpsc::channel::<(u64, Option<Value>)>();
        let (mut helper, mut number): (Option<Helper>, u64) = (None, 0);
        loop {
            let line = lines.recv_timeout(Duration::from_millis(if helper.is_some() { 40 } else { 500 })).ok();
            let now = Instant::now();
            // A line from a helper that was replaced means nothing any more.
            match line.filter(|(n, _)| *n == number && helper.is_some()) {
                Some((_, Some(e))) => {
                    if let (Some(h), true) = (helper.as_mut(), e["event"] == "ready") {
                        h.ready = true;
                    }
                    let waking = e["event"] == "wake";
                    if let Some(clip) = app.wake_event(&e, now) {
                        let app = Arc::clone(&app);
                        std::thread::spawn(move || {
                            let heard = write_down(&app, &clip.user_id, &clip.wav, || app.wake_wants(&clip));
                            app.wake_heard(&clip, heard);
                        });
                    } else if waking {
                        // Loading Whisper takes longer than most commands: it starts while the person speaks.
                        let user = app.wake.lock().ok().and_then(|w| w.turn.as_ref().map(|t| t.user_id.clone()));
                        let app = Arc::clone(&app);
                        user.map(|u| std::thread::spawn(move || get_voice_ready(&app, &u)));
                    }
                }
                Some((_, None)) => {
                    if app.wake.lock().is_ok_and(|w| w.trouble.is_none()) {
                        app.wake_trouble("The wake-word helper stopped", true, now);
                    }
                    helper = None;
                }
                None => {}
            }
            if helper.as_ref().is_some_and(|h| !h.ready && h.began.elapsed() > Duration::from_secs(60)) {
                app.wake_trouble("The wake-word model took too long to load", false, now);
            }
            let (ears, settings) = app.wake_step(crate::maya::control::esc_down(), hud::stops(), now);
            let Some(s) = settings.filter(|_| ears != Ears::Off) else {
                helper = None;
                continue;
            };
            let of = (app.python().unwrap_or_default(), s.model.clone(), s.word.clone());
            if helper.as_ref().is_some_and(|h| h.of != of) {
                helper = None;
            }
            let open = ears == Ears::Open;
            if helper.is_none() && open {
                number += 1;
                let (n, tell) = (number, tell.clone());
                let limit = s.threshold.to_string();
                let args = [s.model.as_deref().unwrap_or(Path::new("")).as_os_str(), s.word.as_ref(), limit.as_ref()];
                match crate::maya::voice::Sidecar::talking(&of.0, &script, &args, move |e| tell.send((n, e)).is_ok()) {
                    Ok(run) => helper = Some(Helper { run, of, threshold: s.threshold, open: false, began: now, ready: false }),
                    Err(e) => app.wake_trouble(&e, false, now),
                }
            }
            let Some(h) = helper.as_mut() else { continue };
            let mut orders = Vec::new();
            if h.threshold != s.threshold {
                h.threshold = s.threshold;
                orders.push(json!({ "cmd": "set_threshold", "value": s.threshold }));
            }
            if h.open != open {
                h.open = open;
                orders.push(json!({ "cmd": if open { "resume" } else { "pause" } }));
            }
            // It would keep its microphone open: a helper that can't be told is ended.
            if orders.iter().any(|o| h.run.tell(o).is_err()) {
                helper = None;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_the_words_after_the_wake_word_are_the_command() {
        for (said, want) in [
            ("Maya, open calculator.", "open calculator."),
            ("hey maya open calculator", "open calculator"),
            ("so I said. Maya! Open calculator", "Open calculator"),
            ("Maya", ""),
            ("Hey, Maya...", ""),
            // Whisper wrote the name some other way: better too much than nothing.
            ("Open calculator", "Open calculator"),
            ("maya ask maya to rest", "ask maya to rest"),
        ] {
            assert_eq!(after_word(said, "maya"), want, "{said}");
        }
        assert_eq!(after_word("Hey Jarvis, what's up?", "hey jarvis"), "what's up?");
    }

    #[test]
    fn test_old_and_damaged_settings() {
        let s: WakeSettings = serde_json::from_str("{}").unwrap();
        assert_eq!((s.on, s.word.as_str(), s.threshold), (None, "maya", 0.5));
        let dir = std::env::temp_dir().join(format!("maya_wake_file_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("wake.json"), "{oops").unwrap();
        assert_eq!(load_settings(&dir).on, Some(false), "not even --wake-word opens a microphone then");
        let _ = std::fs::remove_dir_all(dir);
    }
}

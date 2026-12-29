//! Stopping, pausing and watching a goal that runs, and the locks that keep two goals from changing
//! the same file. Only the thread that runs a goal writes its board, so everything the user does
//! meanwhile waits here for that thread.

use crate::maya::graph1::graph::Claim;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How much of the answer being written the page shows.
const TAIL_CHARS: usize = 400;

/// The user's new text for a step's result.
#[derive(Clone, Debug)]
pub struct HumanEdit {
    pub step: String,
    pub text: String,
    /// The version the user was looking at.
    pub version: u32,
    /// The step and all that build on it: whatever they are writing now is out of date.
    pub touches: Vec<String>,
}

struct Live {
    started: Instant,
    last: Instant,
    words: usize,
    tail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub seconds: u64,
    /// Since the last sign of life.
    pub quiet: u64,
    pub words: usize,
    pub tail: String,
}

#[derive(Default)]
struct Inner {
    held: BTreeSet<String>,
    cancelled: BTreeSet<String>,
    edits: Vec<HumanEdit>,
    live: BTreeMap<String, Live>,
}

/// The user's side of one running goal.
#[derive(Default)]
pub struct Control {
    stop: AtomicBool,
    inner: Mutex<Inner>,
}

impl Control {
    fn inner(&self) -> MutexGuard<'_, Inner> {
        // Every change here is one step, so what a panic left behind is still whole.
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Steps the user paused in an earlier run stay paused.
    pub fn holding(held: BTreeSet<String>) -> Self {
        Self { inner: Mutex::new(Inner { held, ..Inner::default() }), ..Self::default() }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    pub fn hold(&self, step: &str) {
        self.inner().held.insert(step.into());
    }

    pub fn release(&self, step: &str) {
        self.inner().held.remove(step);
    }

    pub fn cancel(&self, step: &str) {
        self.inner().cancelled.insert(step.into());
    }

    pub fn is_held(&self, step: &str) -> bool {
        self.inner().held.contains(step)
    }

    pub fn is_cancelled(&self, step: &str) -> bool {
        self.inner().cancelled.contains(step)
    }

    pub fn held(&self) -> BTreeSet<String> {
        self.inner().held.clone()
    }

    pub fn edit(&self, e: HumanEdit) {
        self.inner().edits.push(e);
    }

    pub fn take_edits(&self) -> Vec<HumanEdit> {
        std::mem::take(&mut self.inner().edits)
    }

    /// Whether this step must stop now, also in the middle of an answer.
    pub fn halted(&self, step: &str) -> bool {
        if self.stopped() {
            return true;
        }
        let i = self.inner();
        i.held.contains(step) || i.cancelled.contains(step) || i.edits.iter().any(|e| e.touches.iter().any(|t| t == step))
    }

    pub fn begin(&self, step: &str) {
        let now = Instant::now();
        self.inner().live.insert(step.into(), Live { started: now, last: now, words: 0, tail: String::new() });
    }

    /// A piece of the answer arrived; an empty one says the model is still at work.
    pub fn beat(&self, step: &str, piece: &str) {
        if let Some(l) = self.inner().live.get_mut(step) {
            l.last = Instant::now();
            l.words += piece.chars().filter(|c| c.is_whitespace()).count();
            l.tail.push_str(piece);
            let n = l.tail.chars().count();
            if n > 2 * TAIL_CHARS {
                l.tail = l.tail.chars().skip(n - TAIL_CHARS).collect();
            }
        }
    }

    pub fn end(&self, step: &str) {
        self.inner().live.remove(step);
    }

    pub fn progress(&self, step: &str) -> Option<Progress> {
        let i = self.inner();
        let l = i.live.get(step)?;
        let n = l.tail.chars().count();
        Some(Progress {
            seconds: l.started.elapsed().as_secs(),
            quiet: l.last.elapsed().as_secs(),
            words: l.words,
            tail: l.tail.chars().skip(n.saturating_sub(TAIL_CHARS)).collect(),
        })
    }
}

/// Files being changed, each by one goal at a time. Kept in memory: all goals run inside Maya, so
/// a restart ends every goal and its locks together.
#[derive(Clone, Default)]
pub struct Leases(Arc<Mutex<HashMap<PathBuf, Claim>>>);

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)).unwrap_or(0)
}

/// Windows doesn't tell `Cart.js` from `cart.js`, and one folder can be reached by two spellings.
fn key(path: &Path) -> PathBuf {
    let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    PathBuf::from(full.to_string_lossy().to_lowercase())
}

impl Leases {
    fn map(&self) -> MutexGuard<'_, HashMap<PathBuf, Claim>> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Takes the file, or renews it for whoever has it. A lock whose time is over counts as free.
    pub fn take(&self, path: &Path, holder: &str, time: Duration) -> Result<(), String> {
        let (now, ms) = (now_ms(), u64::try_from(time.as_millis()).unwrap_or(u64::MAX));
        let key = key(path);
        let mut map = self.map();
        if map.get(&key).is_some_and(|c| c.agent != holder && !c.is_expired(now)) {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            return Err(format!("Another goal is changing {name} right now. Start this again when that one is done."));
        }
        let node = key.to_string_lossy().into_owned();
        let claim = map.entry(key).or_insert(Claim { node, agent: String::new(), lease_until_ms: 0, last_heartbeat_ms: 0 });
        claim.reassign(holder, now, ms);
        Ok(())
    }

    pub fn free(&self, holder: &str) {
        self.map().retain(|_, c| c.agent != holder);
    }

    /// Whether anyone has this now.
    pub fn taken(&self, path: &Path) -> bool {
        self.map().get(&key(path)).is_some_and(|c| !c.is_expired(now_ms()))
    }

    /// Whether anyone has this file, or a file inside this folder, now.
    pub fn taken_within(&self, path: &Path) -> bool {
        let (now, key) = (now_ms(), key(path));
        self.map().iter().any(|(k, c)| k.starts_with(&key) && !c.is_expired(now))
    }

    pub fn holds(&self, holder: &str) -> bool {
        let now = now_ms();
        self.map().values().any(|c| c.agent == holder && !c.is_expired(now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_one_file_has_one_owner_until_it_lets_go_or_its_time_is_over() {
        let l = Leases::default();
        let long = Duration::from_secs(60);
        l.take(Path::new("x/Cart.js"), "a", long).unwrap();
        l.take(Path::new("x/Cart.js"), "a", long).unwrap();
        let no = l.take(Path::new("x/cart.js"), "b", long).unwrap_err();
        assert!(no.contains("cart.js"), "{no}");
        l.take(Path::new("x/other.js"), "b", long).unwrap();
        l.free("a");
        l.take(Path::new("x/cart.js"), "b", Duration::ZERO).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        l.take(Path::new("x/cart.js"), "c", long).unwrap();
        assert!(l.holds("c") && l.holds("b") && !l.holds("a"));
    }

    #[test]
    fn test_what_halts_a_step() {
        let c = Control::default();
        c.begin("write");
        c.beat("write", "Hello there ");
        assert_eq!(c.progress("write").map(|p| (p.words, p.tail)), Some((2, "Hello there ".into())));
        c.beat("write", &"é".repeat(3 * TAIL_CHARS));
        assert_eq!(c.progress("write").unwrap().tail.chars().count(), TAIL_CHARS);
        c.end("write");
        assert!(c.progress("write").is_none() && !c.halted("write"));
        c.edit(HumanEdit { step: "find".into(), text: "x".into(), version: 1, touches: vec!["find".into(), "write".into()] });
        assert!(c.halted("write") && !c.halted("read1"));
        assert_eq!(c.take_edits().len(), 1);
        c.hold("write");
        assert!(c.halted("write") && Control::holding(c.held()).is_held("write"));
        c.release("write");
        c.cancel("read1");
        assert!(c.halted("read1") && !c.halted("write"));
        c.stop();
        assert!(c.halted("write"));
    }
}

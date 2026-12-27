//! One JSON-lines file per goal: it is both the board and its checkpoint journal.

use super::{Board, Event, GoalNode, Record};
use crate::maya::crypto::{hex, random_bytes};
use std::io::Write;
use std::path::{Path, PathBuf};

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn path_for(space: &Path, goal_id: &str) -> Result<PathBuf, String> {
    // An id is 32 hex digits, so it can never be a path.
    if goal_id.len() != 32 || !goal_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("No such goal".into());
    }
    Ok(space.join("goals").join(format!("{goal_id}.jsonl")))
}

/// The board in a goal file, with how many of its bytes are whole lines.
fn load(space: &Path, goal_id: &str) -> Result<(PathBuf, Board, usize, usize), String> {
    let path = path_for(space, goal_id)?;
    let bytes = std::fs::read(&path).map_err(|_| "No such goal".to_string())?;
    let mut board = Board::default();
    // A line without its newline was cut off by a crash while writing: drop it.
    let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    for (n, line) in bytes[..whole].split(|&b| b == b'\n').filter(|l| !l.is_empty()).enumerate() {
        let record: Record = serde_json::from_slice(line).map_err(|e| format!("Goal file line {} is damaged: {e}", n + 1))?;
        board.apply(&record).map_err(|e| format!("Goal file line {}: {e}", n + 1))?;
    }
    Ok((path, board, whole, bytes.len()))
}

/// Adds to the end of the file, or leaves it as it was: half a line would join with the next one and
/// make the whole goal unreadable.
fn add_line(path: &Path, write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let before = f.metadata()?.len();
    write(&mut f).inspect_err(|_| {
        // Windows doesn't let a handle that only appends make a file shorter.
        let _ = std::fs::OpenOptions::new().write(true).open(path).and_then(|f| f.set_len(before));
    })
}

/// An answer of System 2, kept so that exactly the same question isn't paid for twice.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Answer {
    key: String,
    goal: String,
    source: String,
    text: String,
}

/// The newest answers kept for one space.
const MOST_ANSWERS: usize = 200;
/// Goals run side by side and share the file.
static ANSWERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Reads the kept answers, lets `change` at them, and saves them when it says so.
/// The file only saves money: one that can't be read counts as empty.
fn with_answers<T>(space: &Path, change: impl FnOnce(&mut Vec<Answer>) -> (T, bool)) -> Result<T, String> {
    let _one = ANSWERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = space.join("answers.jsonl");
    let mut all: Vec<Answer> = std::fs::read_to_string(&path).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let (out, save) = change(&mut all);
    if save {
        let extra = all.len().saturating_sub(MOST_ANSWERS);
        let text: String = all[extra..].iter().filter_map(|a| serde_json::to_string(a).ok()).map(|l| l + "\n").collect();
        let new = path.with_extension("tmp");
        std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, &path)).map_err(|e| format!("Couldn't save the answer: {e}"))?;
    }
    Ok(out)
}

// shortcut: JSON lines read whole, move to SQLite past about 50,000 nodes in one space.
pub struct BoardStore {
    path: PathBuf,
    board: Board,
}

impl BoardStore {
    pub fn create(space: &Path, text: &str, space_kind: &str, user_id: &str) -> Result<Self, String> {
        let id = hex(&random_bytes(16)?);
        let path = path_for(space, &id)?;
        std::fs::create_dir_all(space.join("goals")).map_err(|e| format!("Couldn't create the goals folder: {e}"))?;
        let mut store = Self { path, board: Board::default() };
        store.append(Event::Goal(GoalNode {
            id,
            text: text.into(),
            space: space_kind.into(),
            user_id: user_id.into(),
            unix_time: now(),
        }))?;
        Ok(store)
    }

    pub fn open(space: &Path, goal_id: &str) -> Result<Self, String> {
        let (path, board, whole, len) = load(space, goal_id)?;
        if whole < len {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .and_then(|f| f.set_len(whole as u64))
                .map_err(|e| format!("Couldn't repair the goal file: {e}"))?;
        }
        Ok(Self { path, board })
    }

    /// The board as saved, without touching the file: safe while a goal is still writing it.
    pub fn read(space: &Path, goal_id: &str) -> Result<Board, String> {
        load(space, goal_id).map(|(_, board, ..)| board)
    }

    /// Applies and saves one event. On any failure nothing changes.
    pub fn append(&mut self, event: Event) -> Result<u64, String> {
        let record = Record { seq: self.board.next_seq, unix_time: now(), event };
        let mut next = self.board.clone();
        next.apply(&record)?;
        let mut line = serde_json::to_vec(&record).map_err(|e| e.to_string())?;
        line.push(b'\n');
        add_line(&self.path, |f| f.write_all(&line)).map_err(|e| format!("Couldn't save the goal: {e}"))?;
        self.board = next;
        Ok(record.seq)
    }

    /// Removes the goal and the answers it got.
    pub fn remove(space: &Path, goal_id: &str) -> Result<(), String> {
        let path = path_for(space, goal_id)?;
        with_answers(space, |all| {
            let before = all.len();
            all.retain(|a| a.goal != goal_id);
            ((), all.len() < before)
        })?;
        std::fs::remove_file(path).map_err(|e| e.to_string())
    }

    fn space(&self) -> &Path {
        self.path.parent().and_then(Path::parent).unwrap_or(Path::new(""))
    }

    /// The kept answer to exactly this question (see `system2::answer_key`).
    pub fn recall(&self, key: &str) -> Option<String> {
        with_answers(self.space(), |all| (all.iter().find(|a| a.key == key).map(|a| a.text.clone()), false)).ok().flatten()
    }

    pub fn remember(&self, key: &str, source: super::system2::Source, text: &str) -> Result<(), String> {
        let new = Answer { key: key.into(), goal: self.id().into(), source: format!("{source:?}").to_lowercase(), text: text.into() };
        with_answers(self.space(), |all| {
            all.retain(|a| a.key != key);
            all.push(new);
            ((), true)
        })
    }

    /// Drops an answer that turned out wrong, so asking again can give a better one.
    pub fn forget(&self, key: &str) -> Result<(), String> {
        with_answers(self.space(), |all| {
            let before = all.len();
            all.retain(|a| a.key != key);
            ((), all.len() < before)
        })
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn id(&self) -> &str {
        self.board.goal.as_ref().map_or("", |g| g.id.as_str())
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::super::tests::{ctx, edge, task};
    use super::super::{ContextKind, EdgeKind};
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_board_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn filled(space: &Path) -> BoardStore {
        let mut s = BoardStore::create(space, "fix the bug", "personal", "u1").unwrap();
        for e in [task("t1", &[]), ctx("c1", ContextKind::Symbol, "fn a() {}"), edge(EdgeKind::RequiresContext, "t1", "c1")] {
            s.append(e).unwrap();
        }
        s
    }

    #[test]
    fn test_replay_rebuilds_the_same_board() {
        let dir = temp("replay");
        let s = filled(&dir);
        let again = BoardStore::open(&dir, s.id()).unwrap();
        assert_eq!(again.board(), s.board());
        assert_eq!(again.board().next_seq, 4);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_torn_last_line_is_dropped_and_the_rest_kept() {
        let dir = temp("torn");
        let s = filled(&dir);
        let id = s.id().to_string();
        let len = std::fs::metadata(&s.path).unwrap().len();
        std::fs::OpenOptions::new().write(true).open(&s.path).unwrap().set_len(len - 5).unwrap();
        let mut again = BoardStore::open(&dir, &id).unwrap();
        assert_eq!(again.board().next_seq, 3);
        again.append(edge(EdgeKind::RequiresContext, "t1", "c1")).unwrap();
        assert_eq!(BoardStore::open(&dir, &id).unwrap().board(), again.board());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_write_cut_short_by_a_full_disk_leaves_the_goal_readable() {
        let dir = temp("full");
        let mut s = filled(&dir);
        let id = s.id().to_string();
        let full = add_line(&s.path, |f| f.write_all(b"{\"seq\":").and(Err(std::io::ErrorKind::StorageFull.into())));
        assert!(full.is_err());
        s.append(edge(EdgeKind::RequiresContext, "t1", "c1")).unwrap();
        assert_eq!(BoardStore::open(&dir, &id).unwrap().board(), s.board());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_answers_are_kept_for_the_space_and_go_with_their_goal() {
        use crate::maya::board::system2::Source;
        let dir = temp("answers");
        let (a, b) = (filled(&dir), filled(&dir));
        assert_eq!(a.recall("k1"), None);
        a.remember("k1", Source::Api, "@@ one").unwrap();
        b.remember("k2", Source::Quant, "@@ two").unwrap();
        assert_eq!(b.recall("k1").as_deref(), Some("@@ one"), "another goal with the same question finds it");
        assert!(std::fs::read_to_string(dir.join("answers.jsonl")).unwrap().contains("\"source\":\"quant\""));
        b.forget("k1").unwrap();
        assert_eq!(b.recall("k1"), None);
        BoardStore::remove(&dir, b.id()).unwrap();
        assert_eq!(a.recall("k2"), None, "a removed goal leaves nothing behind");
        for i in 0..MOST_ANSWERS + 1 {
            a.remember(&format!("n{i}"), Source::Api, "x").unwrap();
        }
        assert!(a.recall("n0").is_none() && a.recall("n1").is_some());
        std::fs::write(dir.join("answers.jsonl"), "damaged").unwrap();
        assert_eq!(a.recall("n1"), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_damage_in_the_middle_is_an_error() {
        let dir = temp("damaged");
        let s = filled(&dir);
        let text = std::fs::read_to_string(&s.path).unwrap().replacen('{', "[", 2);
        std::fs::write(&s.path, text).unwrap();
        assert!(BoardStore::open(&dir, s.id()).err().unwrap().contains("line 1"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_refused_event_is_not_saved_and_ids_are_not_paths() {
        let dir = temp("refused");
        let mut s = filled(&dir);
        let before = std::fs::read(&s.path).unwrap();
        assert!(s.append(task("t1", &[])).is_err());
        assert_eq!(std::fs::read(&s.path).unwrap(), before);
        assert!(BoardStore::open(&dir, "../x").is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}

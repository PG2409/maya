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

    pub fn remove(space: &Path, goal_id: &str) -> Result<(), String> {
        std::fs::remove_file(path_for(space, goal_id)?).map_err(|e| e.to_string())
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

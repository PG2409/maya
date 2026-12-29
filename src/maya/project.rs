//! A project folder as small blocks an agent can read and rewrite one at a time, and the JavaScript
//! test sandbox. No model is used here.

use crate::maya::graph1::code_team::{run_program, TestOutcome};
use std::path::{Path, PathBuf};

/// A block bigger than this is cut at a blank line, so it stays inside a small model's window.
const BLOCK_CHARS: usize = 2_400;
/// Minified or generated code: nobody fixes it by hand.
const LONGEST_LINE: usize = 1_000;

/// Whether this line starts a function, class or similar that is worth reading on its own.
fn starts_block(line: &str) -> bool {
    if line.len() - line.trim_start().len() > 4 {
        return false;
    }
    let mut t = line.trim_start();
    for word in ["export ", "default ", "pub ", "public ", "private ", "static ", "async "] {
        t = t.strip_prefix(word).unwrap_or(t);
    }
    ["def ", "function ", "function*", "class ", "fn ", "impl ", "func ", "<script", "<style"].iter().any(|k| t.starts_with(k))
        || (["const ", "let ", "var "].iter().any(|k| t.starts_with(k)) && (t.contains("=>") || t.contains("function")))
}

fn belongs_to_next(line: &str) -> bool {
    let t = line.trim_start();
    ["@", "//", "/*", "*", "# ", "///"].iter().any(|k| t.starts_with(k))
}

/// Cuts a file into blocks. Joined together they are the file again (with `\n` line ends).
pub fn blocks(text: &str) -> Vec<String> {
    let text = text.replace("\r\n", "\n");
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    if lines.iter().any(|l| l.len() > LONGEST_LINE) {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    let mut now: Vec<&str> = Vec::new();
    let mut size = 0;
    for line in lines {
        let too_big = size > BLOCK_CHARS && line.trim().is_empty() || size > 2 * BLOCK_CHARS;
        if starts_block(line) || too_big {
            // Comments and decorators right above a function go with it.
            let mut cut = now.len();
            while !too_big && cut > 0 && belongs_to_next(now[cut - 1]) {
                cut -= 1;
            }
            let next = now.split_off(cut);
            out.push(now.concat());
            size = next.iter().map(|l| l.len()).sum();
            now = next;
        }
        size += line.len();
        now.push(line);
    }
    out.push(now.concat());
    out.retain(|b| !b.is_empty());
    out
}

fn indent(s: &str) -> &str {
    let line = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    &line[..line.len() - line.trim_start().len()]
}

/// A model's version of `old`, with the indent and the blank lines around it that `old` had.
pub fn fit(old: &str, new: &str) -> String {
    let new = new.replace("\r\n", "\n");
    let body = new.trim_matches('\n').trim_end();
    let (want, has) = (indent(old), indent(body));
    let shifted: Vec<String> = body
        .lines()
        .map(|l| if l.trim().is_empty() { String::new() } else { format!("{want}{}", l.strip_prefix(has).unwrap_or(l)) })
        .collect();
    let before = &old[..old.len() - old.trim_start_matches('\n').len()];
    let after = &old[old.trim_end().len()..];
    format!("{before}{}{after}", shifted.join("\n"))
}

/// The file with one block replaced, keeping its line ends. The block must be there exactly once.
pub fn splice(file: &str, old: &str, new: &str) -> Result<String, String> {
    let crlf = file.contains("\r\n");
    let text = file.replace("\r\n", "\n");
    match text.matches(old).count() {
        1 => {}
        0 => return Err("The file changed since this goal read it. Plan the goal again.".into()),
        _ => return Err("This code appears more than once in the file, so Maya can't tell which one to change".into()),
    }
    let out = text.replacen(old, new, 1);
    Ok(if crlf { out.replace('\n', "\r\n") } else { out })
}

/// The unified diff in a model's reply: from its first `@@` line to its end or the closing fence.
pub fn diff_in(reply: &str) -> Option<String> {
    let lines = reply.lines().skip_while(|l| !l.starts_with("@@")).take_while(|l| !l.starts_with("```"));
    let diff = lines.collect::<Vec<_>>().join("\n");
    (!diff.is_empty()).then_some(diff)
}

/// `old` with the hunks of a unified diff put in. Every unchanged and removed line must be there exactly:
/// at the line the hunk names, or in one other place only. Anything else is refused.
pub fn apply_diff(old: &str, diff: &str) -> Result<String, String> {
    const ODD: &str = "The diff can't be read";
    let crlf = old.contains("\r\n");
    let norm = old.replace("\r\n", "\n");
    let lines: Vec<&str> = norm.split('\n').collect();
    let mut hunks: Vec<(usize, Vec<&str>, Vec<&str>)> = Vec::new();
    for l in diff.lines() {
        if l.starts_with("@@") {
            let start = l.split_once('-').and_then(|(_, r)| r.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok());
            hunks.push((start.ok_or(ODD)?.saturating_sub(1), Vec::new(), Vec::new()));
            continue;
        }
        let (_, from, to) = hunks.last_mut().ok_or(ODD)?;
        match l.split_at_checked(1) {
            // Many models leave out the space of an empty line.
            None => {
                from.push("");
                to.push("");
            }
            Some((" ", rest)) => {
                from.push(rest);
                to.push(rest);
            }
            Some(("-", rest)) => from.push(rest),
            Some(("+", rest)) => to.push(rest),
            Some(("\\", _)) => {}
            Some(_) => return Err(ODD.into()),
        }
    }
    let (mut out, mut at) = (Vec::new(), 0);
    for (named, from, to) in hunks {
        if from.is_empty() {
            return Err("A hunk has no unchanged or removed line, so its place can't be checked".into());
        }
        let fits = |i: usize| lines.get(i..i + from.len()).is_some_and(|l| l == from.as_slice());
        let mut found = (at..lines.len()).filter(|&i| fits(i));
        let place = match (named >= at && fits(named), found.next(), found.next()) {
            (true, ..) => named,
            (_, Some(i), None) => i,
            (_, None, _) => return Err("The diff doesn't match the code".into()),
            _ => return Err("The diff fits in more than one place and names the wrong line".into()),
        };
        out.extend_from_slice(&lines[at..place]);
        out.extend(to);
        at = place + from.len();
    }
    out.extend_from_slice(&lines[at..]);
    let joined = out.join("\n");
    Ok(if crlf { joined.replace('\n', "\r\n") } else { joined })
}

fn ext(path: &str) -> &str {
    path.rsplit_once('.').map_or("", |(_, e)| e)
}

pub fn is_python(path: &str) -> bool {
    ext(path).eq_ignore_ascii_case("py")
}

pub fn is_js(path: &str) -> bool {
    ["js", "mjs", "cjs"].iter().any(|e| ext(path).eq_ignore_ascii_case(e))
}

/// The Node.js already on this computer, if there is one.
pub fn find_node() -> Option<PathBuf> {
    let name = if cfg!(windows) { "node.exe" } else { "node" };
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(name)).find(|p| p.is_file())
}

/// JavaScript checks in Node with its permission model on: no files, programs or network, 5 s.
/// shortcut: one file at a time, without its imports or a page; use a real browser when a bug needs one.
pub struct JsChecks<'a> {
    pub node: &'a Path,
}

impl JsChecks<'_> {
    fn ask(&self, code: &str, call: &str, expected: &str) -> (String, String) {
        const RUNNER: &str = include_str!("js_runner.js");
        let payload = serde_json::json!({ "code": code, "call": call, "expected": expected }).to_string();
        let Some((_, out, err)) = run_program(self.node, &["--permission", "-e", RUNNER], &payload, Some(&std::env::temp_dir())) else {
            return ("inconclusive".into(), "Node.js could not start".into());
        };
        match serde_json::from_str::<serde_json::Value>(out.trim()) {
            Ok(v) => (v["status"].as_str().unwrap_or("").into(), v["detail"].as_str().unwrap_or("").into()),
            Err(_) => ("inconclusive".into(), err.lines().find(|l| !l.trim().is_empty()).unwrap_or("no result").chars().take(160).collect()),
        }
    }

    /// Reads the code without running it.
    pub fn syntax(&self, code: &str) -> Option<String> {
        let (status, detail) = self.ask(code, "", "");
        (status == "syntax").then_some(detail)
    }

    pub fn run(&self, code: &str, call: &str, expected: &str) -> TestOutcome {
        let (status, detail) = self.ask(code, call, expected);
        match status.as_str() {
            "passed" => TestOutcome::Passed { actual: detail },
            "failed" => TestOutcome::Failed { actual: detail },
            "crashed" => TestOutcome::Crashed { error: detail },
            _ => TestOutcome::Inconclusive { reason: detail },
        }
    }
}

/// The cargo already on this computer, if there is one.
pub fn find_cargo() -> Option<PathBuf> {
    let name = if cfg!(windows) { "cargo.exe" } else { "cargo" };
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(name)).find(|p| p.is_file())
}

/// How a limited program ended.
#[derive(Debug, PartialEq)]
pub enum Limited {
    Ended { ok: bool, out: String },
    /// The person pressed Stop: the program and everything it started were ended.
    Stopped,
    TimedOut,
    NoStart(String),
}

/// Runs a program and what it starts for at most `time` and `memory` bytes together, and ends all of it when
/// `stop` says so. Output is read on its own threads, so a full pipe never holds the program up.
pub fn limited(program: &Path, args: &[&str], dir: &Path, memory: usize, time: std::time::Duration, stop: &dyn Fn() -> bool) -> Limited {
    limited_with(program, args, &[], dir, memory, time, stop)
}

/// `limited`, with these variables set for the program and what it starts.
fn limited_with(program: &Path, args: &[&str], env: &[(&str, &Path)], dir: &Path, memory: usize, time: std::time::Duration, stop: &dyn Fn() -> bool) -> Limited {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut child = match Command::new(program).args(args).envs(env.iter().copied()).current_dir(dir).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => return Limited::NoStart(e.to_string()),
    };
    // Ends everything the program started once this returns, and holds it to the memory limit.
    #[cfg(windows)]
    let _job = match crate::local_model::Job::holding(&child, Some(memory)) {
        Ok(job) => job,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Limited::NoStart(e);
        }
    };
    #[cfg(not(windows))]
    let _ = memory;
    fn drain(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<String> {
        const MAX_PIPE_BYTES: usize = 4 * 1024 * 1024;
        std::thread::spawn(move || {
            let mut kept = Vec::new();
            let mut buf = [0u8; 8192];
            if let Some(mut p) = pipe {
                while let Ok(n) = p.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let room = MAX_PIPE_BYTES.saturating_sub(kept.len());
                    if room > 0 {
                        kept.extend_from_slice(&buf[..n.min(room)]);
                    }
                }
            }
            String::from_utf8_lossy(&kept).into_owned()
        })
    }
    let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
    let deadline = std::time::Instant::now() + time;
    let end = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s.success()),
            Ok(None) if stop() => break None,
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Limited::TimedOut;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => return Limited::NoStart(e.to_string()),
        }
    };
    let Some(ok) = end else {
        let _ = child.kill();
        let _ = child.wait();
        return Limited::Stopped;
    };
    let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
    Limited::Ended { ok, out: format!("{out}\n{err}") }
}

/// What the tests of a Rust project said.
#[derive(Clone, Debug, PartialEq)]
pub enum RustRun {
    Passed,
    /// The names of the tests that failed (none when the project did not build), and the short trace:
    /// what the tests said, or the first error with its place.
    Failed { tests: Vec<String>, note: String },
    Stopped,
    TimedOut,
    Unavailable(String),
}

/// The tests of a Rust project: exactly `cargo test --offline` in its folder, nothing else can be asked.
/// 4 GB of memory for it and everything it starts, 5 minutes, and Stop ends all of it.
/// shortcut: the project's own build folder is used, so a first run compiles it; add a shared cache when that is slow.
pub struct RustChecks<'a> {
    pub cargo: &'a Path,
    pub dir: &'a Path,
}

/// What the failed tests said, or the first error, short enough for a small model. Without the numbers that
/// change from run to run, so the same failure always reads the same.
fn trace(out: &str, tests_ran: bool) -> String {
    const MOST: usize = 400;
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    let mut said: Vec<&str> = Vec::new();
    if tests_ran {
        for (i, l) in lines.iter().enumerate().filter(|(_, l)| l.starts_with("thread '")) {
            let Some((_, place)) = l.split_once("panicked at ") else { continue };
            said.push(place);
            said.extend(lines[i + 1..].iter().take_while(|l| !l.is_empty() && !l.starts_with("note:") && !l.starts_with("stack backtrace")).take(4));
        }
    } else if let Some(i) = lines.iter().position(|l| l.starts_with("error")) {
        said.push(lines[i]);
        said.extend(lines[i + 1..].iter().take(3).find(|l| l.starts_with("-->")));
    }
    if said.is_empty() {
        said.push("The tests did not pass");
    }
    said.join("\n").chars().take(MOST).collect()
}

const RUST_MEMORY: usize = 4 << 30;
const RUST_TIME: std::time::Duration = std::time::Duration::from_secs(300);

/// Beside System 2 only two compilers run at once, or Windows would page the model out.
fn test_args(system2: bool) -> &'static [&'static str] {
    if system2 { &["test", "--offline", "-j", "2"] } else { &["test", "--offline"] }
}

impl RustChecks<'_> {
    pub fn run(&self, stop: &dyn Fn() -> bool) -> RustRun {
        self.run_within(RUST_MEMORY, RUST_TIME, stop)
    }

    fn run_within(&self, memory: usize, time: std::time::Duration, stop: &dyn Fn() -> bool) -> RustRun {
        // A build folder set for the whole computer would be shared by checks that run at the same time,
        // and one could then get the other's result.
        let own = self.dir.join("target");
        let env = [("CARGO_TARGET_DIR", own.as_path()), ("CARGO_BUILD_BUILD_DIR", own.as_path())];
        match limited_with(self.cargo, test_args(crate::local_model::system2_runs()), &env, self.dir, memory, time, stop) {
            Limited::Ended { ok: true, .. } => RustRun::Passed,
            Limited::Ended { out, .. } => {
                // Tests run side by side, so they end in any order.
                let tests: std::collections::BTreeSet<String> = out.lines().filter_map(|l| l.trim().strip_prefix("test ")?.strip_suffix(" ... FAILED")).map(str::to_string).collect();
                let tests: Vec<String> = tests.into_iter().collect();
                let note = trace(&out, !tests.is_empty()).replace(&*self.dir.to_string_lossy(), ".");
                RustRun::Failed { tests, note }
            }
            Limited::Stopped => RustRun::Stopped,
            Limited::TimedOut => RustRun::TimedOut,
            Limited::NoStart(why) => RustRun::Unavailable(why),
        }
    }
}

const COPY_FILES: usize = 5_000;
const COPY_BYTES: u64 = 200 << 20;

/// The Rust tests of a project with one file replaced, run in a copy so the real folder is never written.
/// `None` when this is not a Rust project or the file is not a `.rs` file inside it.
/// shortcut: the copy has no build folder, so every check compiles from scratch inside the 5 minutes; share a cache when that is slow.
pub fn rust_check_patched(cargo: &Path, base: &Path, rel: &str, patched: &str, stop: &dyn Fn() -> bool) -> Option<RustRun> {
    let inside = Path::new(rel).components().all(|c| matches!(c, std::path::Component::Normal(_)));
    if !inside || !rel.ends_with(".rs") || !base.join("Cargo.toml").is_file() {
        return None;
    }
    fn copy(from: &Path, to: &Path, files: &mut usize, bytes: &mut u64) -> Result<(), String> {
        std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
        for entry in std::fs::read_dir(from).map_err(|e| e.to_string())?.flatten() {
            let (name, kind) = (entry.file_name(), entry.file_type().map_err(|e| e.to_string())?);
            if kind.is_symlink() || (kind.is_dir() && (name == "target" || name == ".git")) {
                continue;
            }
            if kind.is_dir() {
                copy(&entry.path(), &to.join(&name), files, bytes)?;
            } else {
                *files += 1;
                *bytes += entry.metadata().map_or(0, |m| m.len());
                if *files > COPY_FILES || *bytes > COPY_BYTES {
                    return Err("the project is too big to test in a copy".into());
                }
                std::fs::copy(entry.path(), to.join(&name)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
    static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("maya_rustcopy_{}_{}", std::process::id(), COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&dir);
    let made = copy(base, &dir, &mut 0, &mut 0).and_then(|()| std::fs::write(dir.join(rel), patched).map_err(|e| e.to_string()));
    let run = match made {
        Ok(()) => RustChecks { cargo, dir: &dir }.run(stop),
        Err(why) => RustRun::Unavailable(why),
    };
    let _ = std::fs::remove_dir_all(&dir);
    Some(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    const JS: &str = "import x from './x.js';\n\n// Adds the tax.\nexport function total(a) {\n  return a;\n}\n\nconst paint = () => {\n  draw();\n};\n";

    #[test]
    fn test_a_file_is_cut_into_functions_and_joins_back() {
        let b = blocks(JS);
        assert_eq!(b.concat(), JS);
        assert_eq!(b.len(), 3, "{b:?}");
        assert!(b[1].starts_with("// Adds the tax.\nexport function total"));
        let py = "class A:\n    def one(self):\n        return 1\n\n    @prop\n    def two(self):\n        return 2\n";
        let b = blocks(py);
        assert_eq!((b.concat().as_str(), b.len()), (py, 3));
        assert!(b[2].starts_with("    @prop"));
        let long = "x = 1\n\n".repeat(2_000);
        assert!(blocks(&long).iter().all(|b| b.len() <= 2 * BLOCK_CHARS + 10) && blocks(&long).concat() == long);
        assert!(blocks(&"x".repeat(5_000)).is_empty(), "minified");
        assert!(blocks("").is_empty());
    }

    #[test]
    fn test_a_new_block_takes_the_old_ones_place_and_goes_back() {
        let old = "    def two(self):\n        return 2\n\n";
        let new = fit(old, "def two(self):\n    if self:\n\n        return 3\n    return 2");
        assert_eq!(new, "    def two(self):\n        if self:\n\n            return 3\n        return 2\n\n");
        let file = format!("class A:\r\n{}x = 1\r\n", old.replace('\n', "\r\n"));
        let changed = splice(&file, old, &new).unwrap();
        assert!(changed.contains("return 3\r\n") && !changed.replace("\r\n", "").contains('\n'));
        assert_eq!(splice(&changed, &new, old).unwrap(), file, "undo gives the same file");
        assert!(splice("nothing", old, &new).unwrap_err().contains("changed"));
        assert!(splice(&format!("{old}{old}"), old, &new).unwrap_err().contains("more than once"));
    }

    #[test]
    fn test_javascript_runs_locked_down() {
        let Some(node) = find_node() else { return };
        let js = JsChecks { node: &node };
        assert_eq!(js.run("export function add(a, b) { return a - b }", "add(1, 2)", "3"), TestOutcome::Failed { actual: "-1".into() });
        assert!(matches!(js.run("import q from 'q';\nconst f = (x) => ({ a: [x] })", "f(1)", "{a: [1]}"), TestOutcome::Passed { .. }));
        assert!(matches!(js.run("function f() { return require('fs') }", "f()", "1"), TestOutcome::Crashed { .. }));
        assert!(matches!(js.run("while (true) {}", "1", "1"), TestOutcome::Inconclusive { .. }));
        assert!(js.syntax("function f( {").is_some() && js.syntax("while (true) {}").is_none(), "parsing never runs it");
    }

    #[test]
    fn test_a_diff_goes_in_only_where_it_matches_exactly() {
        let old = "    fn a() {\n        1\n    }\n\n    fn b() {\n        1\n    }\n";
        let d = "Here:\n```diff\n--- a/x.rs\n+++ b/x.rs\n@@ -5,3 +5,4 @@ fn b\n     fn b() {\n-        1\n+        // two\n+        2\n     }\n```\nDone.";
        let new = apply_diff(old, &diff_in(d).unwrap()).unwrap();
        assert_eq!(new, "    fn a() {\n        1\n    }\n\n    fn b() {\n        // two\n        2\n    }\n");
        let old_crlf = old.replace('\n', "\r\n");
        assert_eq!(apply_diff(&old_crlf, &diff_in(d).unwrap()).unwrap(), new.replace('\n', "\r\n"), "CRLF input matches LF diffs and preserves CRLF");
        // A wrong line number is fine only when the lines are in one place.
        assert_eq!(apply_diff(old, "@@ -1,2 +1,2 @@\n     fn b() {\n-        1\n+        3").unwrap(), old.replacen("b() {\n        1", "b() {\n        3", 1));
        assert!(apply_diff(old, "@@ -4,1 +4,1 @@\n-        1\n+        3").unwrap_err().contains("more than one place"));
        assert_eq!(apply_diff(old, "@@ -6,1 +6,1 @@\n-        1\n+        3").unwrap(), old.replacen("b() {\n        1", "b() {\n        3", 1), "the named line decides");
        // Two hunks, and an empty line without its space.
        let two = "@@ -2 +2 @@\n-        1\n+        7\n     }\n\n@@ -6 +6 @@\n-        1\n+        8";
        assert_eq!(apply_diff(old, two).unwrap(), "    fn a() {\n        7\n    }\n\n    fn b() {\n        8\n    }\n");
        for bad in ["@@ -1,1 +1,1 @@\n-        9\n+        3", "@@ -1,0 +1,1 @@\n+new", "@@ x @@\n-a", "@@ -1 +1 @@\nplain words", "no diff"] {
            assert!(apply_diff(old, bad).is_err(), "{bad}");
        }
        assert_eq!(diff_in("1. Change the sign\n2. Run the tests"), None, "a plan is no diff");
        assert_eq!(diff_in("```rust\nfn a() {}\n```"), None, "nor is a whole file");
    }

    #[test]
    fn test_cargo_builds_with_two_jobs_beside_the_big_model() {
        assert_eq!(test_args(true), ["test", "--offline", "-j", "2"]);
        assert_eq!(test_args(false), ["test", "--offline"], "full speed when the memory is free");
    }

    #[test]
    fn test_a_trace_is_short_and_the_same_each_time() {
        let run = |id: u32| format!("running 1 test\ntest t::adds ... FAILED\n\nfailures:\n\n---- t::adds stdout ----\n\nthread 't::adds' ({id}) panicked at src\\lib.rs:5:9:\nassertion `left == right` failed\n  left: 2\n right: 3\nnote: run with `RUST_BACKTRACE=1`\n\nerror: test failed, to rerun pass `--lib`");
        assert_eq!(trace(&run(1), true), "src\\lib.rs:5:9:\nassertion `left == right` failed\nleft: 2\nright: 3");
        assert_eq!(trace(&run(1), true), trace(&run(77), true));
        assert_eq!(trace("   Compiling x\nerror[E0308]: mismatched types\n --> src/lib.rs:5:22\n  |\n5 | let x: u8 = \"secret\";", false), "error[E0308]: mismatched types\n--> src/lib.rs:5:22", "no source line is taken along");
        assert!(trace(&"thread 'a' panicked at x\nlong long\n\n".repeat(99), true).len() <= 400);
    }

    fn crate_with(tag: &str, test_body: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_rustchecks_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("src")).unwrap();
        std::fs::write(d.join("Cargo.toml"), "[package]\nname = \"tiny\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        std::fs::write(d.join("src/lib.rs"), format!("#[cfg(test)]\nmod t {{\n    #[test]\n    fn adds() {{\n        {test_body}\n    }}\n}}\n")).unwrap();
        d
    }

    #[test]
    fn test_rust_checks_pass_fail_by_name_and_never_run_other_commands() {
        let Some(cargo) = find_cargo() else { return };
        let ok = crate_with("ok", "assert_eq!(1 + 1, 2);");
        assert_eq!(RustChecks { cargo: &cargo, dir: &ok }.run(&|| false), RustRun::Passed);
        let bad = crate_with("bad", "assert_eq!(1 + 1, 3);");
        let RustRun::Failed { tests, .. } = (RustChecks { cargo: &cargo, dir: &bad }).run(&|| false) else { panic!("should fail") };
        assert_eq!(tests, vec!["t::adds".to_string()], "the failing test is named");
        let broken = crate_with("broken", "let x: u8 = \"no\";");
        let RustRun::Failed { tests, note } = (RustChecks { cargo: &cargo, dir: &broken }).run(&|| false) else { panic!("should fail") };
        assert!(tests.is_empty() && note.starts_with("error"), "{note}");
        let gone = RustChecks { cargo: Path::new("no-such-cargo"), dir: &ok }.run(&|| false);
        assert!(matches!(gone, RustRun::Unavailable(_)));
        for d in [ok, bad, broken] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn test_a_changed_file_is_tested_in_a_copy_and_the_real_folder_is_untouched() {
        let Some(cargo) = find_cargo() else { return };
        let real = crate_with("copy", "assert_eq!(1 + 1, 2);");
        let lib = real.join("src/lib.rs");
        let before = std::fs::read_to_string(&lib).unwrap();
        let broken = before.replace("1 + 1, 2", "1 + 1, 3");
        let RustRun::Failed { tests, .. } = rust_check_patched(&cargo, &real, "src/lib.rs", &broken, &|| false).unwrap() else { panic!("should fail") };
        assert_eq!(tests, vec!["t::adds".to_string()]);
        assert_eq!(std::fs::read_to_string(&lib).unwrap(), before, "the real file is never written");
        assert!(!real.join("target").exists(), "and no build folder is made in it");
        assert_eq!(rust_check_patched(&cargo, &real, "src/lib.rs", &before, &|| false), Some(RustRun::Passed));
        assert_eq!(rust_check_patched(&cargo, &real, "src/lib.rs", &before, &|| true), Some(RustRun::Stopped), "Stop ends it");
        assert_eq!(rust_check_patched(&cargo, &real, "../x.rs", &before, &|| false), None, "outside the project");
        assert_eq!(rust_check_patched(&cargo, &real, "notes.py", &before, &|| false), None, "not Rust");
        let plain = std::env::temp_dir().join(format!("maya_notrust_{}", std::process::id()));
        std::fs::create_dir_all(&plain).unwrap();
        assert_eq!(rust_check_patched(&cargo, &plain, "a.rs", "", &|| false), None, "no Cargo.toml");
        for d in [real, plain] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// Run by the test below in a process of its own, so the variable can't reach other tests.
    #[test]
    #[ignore = "a part of test_checks_at_the_same_time_never_share_a_build_folder"]
    fn part_checks_with_a_shared_build_folder_in_the_environment() {
        let Some(cargo) = find_cargo() else { return };
        let shared = PathBuf::from(std::env::var_os("CARGO_TARGET_DIR").expect("set by the test that starts this"));
        let good = crate_with("shared_env", "assert_eq!(1 + 1, 2);");
        let right = std::fs::read_to_string(good.join("src/lib.rs")).unwrap();
        let wrong = right.replace("1 + 1, 2", "1 + 1, 3");
        let check = |file: &str| rust_check_patched(&cargo, &good, "src/lib.rs", file, &|| false).unwrap();
        for _ in 0..2 {
            let (a, b) = std::thread::scope(|s| {
                let (a, b) = (s.spawn(|| check(&right)), s.spawn(|| check(&wrong)));
                (a.join().unwrap(), b.join().unwrap())
            });
            assert_eq!(a, RustRun::Passed);
            assert!(matches!(&b, RustRun::Failed { tests, .. } if tests == &["t::adds"]), "wrong code passed: {b:?}");
        }
        assert_eq!((RustChecks { cargo: &cargo, dir: &good }).run(&|| false), RustRun::Passed);
        assert!(!shared.exists(), "a check used the build folder from the environment");
        let _ = std::fs::remove_dir_all(good);
    }

    #[test]
    fn test_checks_at_the_same_time_never_share_a_build_folder() {
        let shared = std::env::temp_dir().join(format!("maya_shared_target_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&shared);
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "maya::project::tests::part_checks_with_a_shared_build_folder_in_the_environment"])
            .env("CARGO_TARGET_DIR", &shared)
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&shared);
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && said.contains("1 passed"), "{said}");
    }

    #[cfg(windows)]
    #[test]
    fn test_a_limited_program_ends_on_stop_and_on_time_with_what_it_started() {
        let cmd = Path::new("cmd.exe");
        let long = ["/c", "ping -n 60 127.0.0.1 >nul"];
        let dir = std::env::temp_dir();
        let t = std::time::Instant::now();
        let n = std::cell::Cell::new(0);
        let stop = || {
            n.set(n.get() + 1);
            n.get() > 5
        };
        assert_eq!(limited(cmd, &long, &dir, 1 << 30, std::time::Duration::from_secs(30), &stop), Limited::Stopped);
        assert_eq!(limited(cmd, &long, &dir, 1 << 30, std::time::Duration::from_millis(200), &|| false), Limited::TimedOut);
        assert!(matches!(limited(Path::new("no-such-program"), &[], &dir, 1 << 30, std::time::Duration::from_secs(1), &|| false), Limited::NoStart(_)));
        assert!(t.elapsed() < std::time::Duration::from_secs(10), "Stop does not wait for the program");
        let Limited::Ended { ok, out } = limited(cmd, &["/c", "echo hi"], &dir, 1 << 30, std::time::Duration::from_secs(10), &|| false) else { panic!("should end") };
        assert!(ok && out.contains("hi"));
    }
}

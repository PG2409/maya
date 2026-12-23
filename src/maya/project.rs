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
}

//! The orchestration layer: a goal becomes steps on the board, each agent gets only its own view,
//! every result is checked by another step, and agents change the board only through a patch.

use crate::maya::board::extract::{extract, View};
use crate::maya::board::store::BoardStore;
use crate::maya::board::{Action, Board, ContextKind, ContextNode, Edge, EdgeKind, Event, Role, TaskStatus, Thinking, YOU};
use crate::maya::graph1::code_team::TestOutcome;
use crate::maya::graph1::graph::TaskNode;
use crate::maya::{project, recipes};
use crate::maya::supervise::Control;
use crate::maya::tools::{Decision, Tool};
use std::path::Path;

/// One step's context on this computer (the small model reads 4k tokens in all).
const LOCAL_BUDGET: usize = 2_000;
pub(crate) const AWAY_BUDGET: usize = 6_000;
const SECTION_TOKENS: usize = 300;
const PART_TOKENS: usize = 1_600;
/// Most read-in-parts steps: with the summary and the check this stays within 12 steps.
const MAX_PARTS: usize = 10;
/// Tries on this computer before Hybrid mode asks a model elsewhere.
pub(crate) const LOCAL_TRIES: u32 = 2;
pub(crate) const WHOLE_GOAL: usize = usize::MAX;
/// shortcut: fixed, make it a setting when a provider allows or needs another number.
pub(crate) const ONLINE_AT_ONCE: usize = 4;

/// The most tests a goal may carry: each may run for 5 seconds.
const MAX_TESTS: usize = 10;
pub(crate) const NOT_CHECKED: &str = "Not checked";
pub const PLAIN_SHAPE: &str = "Reply with the result only, as plain text.";
/// The source of what the user pasted.
pub const ATTACHED: &str = "what you attached";
/// The note that holds the project's folder.
pub(crate) const PROJECT: &str = "project";
/// The source of the user's own Apply and Undo.
const BY_YOU: &str = "you";
pub(crate) const FIND_SHAPE: &str = r#"Reply with one line of JSON naming the one code note to change: {"note":"its id","why":"what is wrong in it"}"#;
pub(crate) const WRITE_SHAPE: &str = "Reply with the changed code note in full and nothing else. Keep everything the request doesn't ask to change.";
/// What System 2 is asked for: the change alone, tied to lines that can be checked.
pub(crate) const DIFF_SHAPE: &str = "Change only the first code note in context. Reply with one unified diff of that note and nothing else: no plan, no explanation, not the whole code. Start each hunk with @@ -line,count +line,count @@, where line 1 is the first line of that note. Copy unchanged and removed lines exactly, with up to 3 unchanged lines around each change.";
pub const SUGGEST_SHAPE: &str = "Reply with 2 to 4 lines and nothing else. Each line calls the code with plain values and gives the right result, like: add(2, 2) == 4";
/// The note that holds the user's tests.
pub(crate) const TESTS: &str = "tests";

/// How a patch is refused that was made from something older than the board.
pub(crate) const STALE: &str = "stale:";

pub(crate) const PICK_SHAPE: &str = r#"Choose the files to read, the most useful first, at most 4. Reply with one line of JSON with paths copied from the list: {"read":["a path","another path"]}"#;
/// Files found, files read, and how much of them all the writer and the checker get.
pub(crate) const MAX_FOUND: usize = 12;
pub(crate) const MAX_READ: usize = 4;
pub(crate) const FILE_TOKENS: usize = 1_200;

pub(crate) const CHECK_SHAPE: &str = r#"Check the result against the objective. Reply with one line of JSON: {"pass":true or false,"why":"short reason"}"#;

/// Roughly four bytes to a token; only used to keep a view inside the model's window.
pub(crate) fn tokens(text: &str) -> usize {
    text.len() / 4 + 1
}

/// Splits pasted material into sections small enough to pick from (no model: Tier 0).
pub fn sections(material: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut now = String::new();
    for block in material.replace("\r\n", "\n").split("\n\n").filter(|b| !b.trim().is_empty()) {
        if !now.is_empty() && tokens(&now) + tokens(block) > SECTION_TOKENS {
            out.push(std::mem::take(&mut now));
        }
        // A block with no blank lines is cut at line ends, and a very long line by length.
        for line in block.split_inclusive('\n') {
            let mut rest = line;
            while !rest.is_empty() {
                let mut cut = rest.len().min(SECTION_TOKENS * 4);
                while !rest.is_char_boundary(cut) {
                    cut -= 1;
                }
                if !now.is_empty() && tokens(&now) + tokens(&rest[..cut]) > SECTION_TOKENS {
                    out.push(std::mem::take(&mut now));
                }
                now.push_str(&rest[..cut]);
                rest = &rest[cut..];
            }
        }
        now.push_str("\n\n");
    }
    out.push(now);
    out.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

fn looks_like_code(s: &str) -> bool {
    ["fn ", "def ", "function ", "class ", "=> {", "#include", "public static", "const "].iter().any(|m| s.contains(m))
}

pub(crate) fn step(id: &str, role: Role, goal: String, deps: &[String]) -> TaskNode {
    TaskNode { id: id.into(), goal, deps: deps.to_vec(), role: Some(role), ..Default::default() }
}

/// The recipe for a request: its steps, and which sections each must read.
fn recipe(text: &str, material: &[String], code: bool) -> Result<Vec<(TaskNode, Vec<usize>)>, String> {
    let all: Vec<usize> = (0..material.len()).collect();
    let mut steps = Vec::new();
    let last = if code {
        steps.push((step("find", Role::Coder, format!("Find what in the code matters for this request, and say why. Request: {text}"), &[]), Vec::new()));
        steps.push((step("write", Role::Coder, format!("Do this request on the code, giving the changed code in full. Request: {text}"), &["find".into()]), Vec::new()));
        "write"
    } else if material.is_empty() {
        steps.push((step("write", Role::Researcher, format!("Answer this request: {text}"), &[]), Vec::new()));
        "write"
    } else {
        let mut parts: Vec<Vec<usize>> = vec![Vec::new()];
        let mut used = 0;
        for &i in &all {
            let n = tokens(&material[i]);
            if used + n > PART_TOKENS && used > 0 {
                parts.push(Vec::new());
                used = 0;
            }
            used += n;
            parts.last_mut().into_iter().for_each(|p| p.push(i));
        }
        if parts.len() > MAX_PARTS {
            return Err("That is too long to read in one goal. Send a shorter part.".into());
        }
        if parts.len() == 1 {
            steps.push((step("write", Role::Doc, format!("Use the document to do this request: {text}"), &[]), all.clone()));
        } else {
            let ids: Vec<String> = (1..=parts.len()).map(|i| format!("read{i}")).collect();
            for (id, part) in ids.iter().zip(parts) {
                steps.push((step(id, Role::Doc, format!("Note what in this part matters for the request: {text}"), &[]), part));
            }
            steps.push((step("write", Role::Doc, format!("Put the notes together to do this request: {text}"), &ids), Vec::new()));
        }
        "write"
    };
    steps.push((step("check", Role::Auditor, format!("Check the result for this request: {text}"), &[last.to_string()]), Vec::new()));
    Ok(steps)
}

/// Creates the goal and its plan on a new board. Nothing runs yet.
pub fn create(space: &Path, text: &str, material: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let parts = sections(material);
    let steps = recipe(text, &parts, parts.iter().any(|s| looks_like_code(s)))?;
    create_from(space, text, &parts, steps, space_kind, user_id)
}

/// The same for a document, with the agents' request (`ask`) separate from the goal's name.
pub fn create_as(space: &Path, text: &str, ask: &str, material: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let parts = sections(material);
    let steps = recipe(ask, &parts, false)?;
    create_from(space, text, &parts, steps, space_kind, user_id)
}

pub(crate) fn create_from(space: &Path, text: &str, parts: &[String], steps: Vec<(TaskNode, Vec<usize>)>, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let code = steps.iter().any(|(t, _)| t.role == Some(Role::Coder));
    let kind = if code { ContextKind::Symbol } else { ContextKind::DocSection };
    let mut store = BoardStore::create(space, text, space_kind, user_id)?;
    for (i, part) in parts.iter().enumerate() {
        store.append(Event::Context(node(format!("s{}", i + 1), kind, ATTACHED, part, 1)))?;
    }
    for (task, reads) in steps {
        let id = task.id.clone();
        store.append(Event::Task(task))?;
        for i in reads {
            require(&mut store, &id, &format!("s{}", i + 1))?;
        }
    }
    Ok(store)
}

/// The user's tests, one `call == expected` to a line.
pub fn parse_tests(text: &str) -> Result<Vec<(String, String)>, String> {
    let tests = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            l.rsplit_once("==")
                .map(|(call, want)| (call.trim().to_string(), want.trim().to_string()))
                .filter(|(call, want)| !call.is_empty() && !want.is_empty())
                .ok_or_else(|| format!("A test looks like add(2, 2) == 4. This one doesn't: {l}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if tests.len() > MAX_TESTS {
        return Err(format!("Use {MAX_TESTS} tests or fewer"));
    }
    Ok(tests)
}

/// Adds tests the result must pass. The writer sees them, and they replace the model's opinion.
pub fn add_tests(store: &mut BoardStore, text: &str) -> Result<(), String> {
    if parse_tests(text)?.is_empty() {
        return Ok(());
    }
    let note = format!("The result is Python code and must pass these tests:\n{}", text.trim());
    store.append(Event::Context(node(TESTS.into(), ContextKind::ToolOutput, "your tests", &note, 1)))?;
    require(store, "write", TESTS)
}

pub fn tests_of(b: &Board) -> Vec<(String, String)> {
    // The first line of the note is its heading.
    let lines = b.contexts.get(TESTS).and_then(|n| n.text.split_once('\n'));
    lines.and_then(|(_, l)| parse_tests(l).ok()).unwrap_or_default()
}

/// The code in a reply: what is inside its ``` fences, or all of it when it has none.
pub(crate) fn code_of(reply: &str) -> String {
    let fenced: Vec<&str> = reply.split("```").skip(1).step_by(2).filter_map(|block| block.split_once('\n').map(|(_, code)| code)).collect();
    let code = if fenced.is_empty() { reply.to_string() } else { fenced.join("\n") };
    // A small model repeats the tests as asserts, which would stop the code before they run.
    code.lines().filter(|l| !l.starts_with("assert ")).collect::<Vec<_>>().join("\n")
}

/// Runs the tests. `Err` means they couldn't run at all, which is never a pass.
pub(crate) fn run_tests(thinker: &mut dyn Thinker, path: &str, code: &str, tests: &[(String, String)]) -> Result<(bool, String), String> {
    for (call, want) in tests {
        let why = match thinker.test(path, code, call, want) {
            None => return Err("Your tests couldn't run. Python files need a Python chosen in Settings, .js files need Node.js, and other files can't be tested yet.".into()),
            Some(TestOutcome::Passed { .. }) => continue,
            Some(TestOutcome::Failed { actual }) => format!("{call} gave {actual}, expected {want}"),
            Some(TestOutcome::Crashed { error }) => format!("{call} crashed: {error}"),
            Some(TestOutcome::Inconclusive { reason }) => format!("{call} couldn't be tried: {reason}"),
        };
        return Ok((false, why));
    }
    Ok((true, format!("{} of your tests passed", tests.len())))
}

pub(crate) fn node(id: String, kind: ContextKind, source: &str, text: &str, version: u32) -> ContextNode {
    ContextNode {
        id,
        kind,
        source: source.into(),
        hash: crate::convert::sha256_digest(text.as_bytes()),
        tokens: tokens(text),
        confidential: false,
        version,
        text: text.into(),
    }
}

pub(crate) fn edge(kind: EdgeKind, from: &str, to: &str) -> Event {
    Event::Edge(Edge { kind, from: from.into(), to: to.into() })
}

pub(crate) fn require(store: &mut BoardStore, task: &str, context: &str) -> Result<(), String> {
    store.append(edge(EdgeKind::RequiresContext, task, context)).map(drop)
}

// ---------- patches: the only way an agent changes the board ----------

#[derive(Clone, Debug)]
pub enum Op {
    Add(ContextNode),
    /// A new version of something this step made before.
    Supersede { old: String, node: ContextNode },
    Review { target: String, node: ContextNode },
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub task: String,
    /// The context nodes the agent was shown.
    pub read: Vec<String>,
    pub ops: Vec<Op>,
}

fn check(b: &Board, p: &Patch) -> Result<Vec<Event>, String> {
    let task = b.tasks.get(&p.task).ok_or("no such step")?;
    if task.status != TaskStatus::Running {
        return Err("the step isn't running".into());
    }
    if let Some(old) = p.read.iter().find(|id| b.newest(id).map(|n| &n.id) != Some(*id)) {
        return Err(format!("{STALE} '{old}' changed while the step ran"));
    }
    let auditor = task.role == Some(Role::Auditor);
    let mine = |id: &str| b.edges.iter().any(|e| e.kind == EdgeKind::ProducedBy && e.from == id && e.to == p.task);
    let mut events = Vec::new();
    for op in &p.ops {
        let node = match op {
            Op::Add(n) | Op::Supersede { node: n, .. } if !auditor => n,
            Op::Review { node, .. } if auditor => node,
            _ => return Err("this agent may not make that change".into()),
        };
        if node.text.trim().is_empty() {
            return Err("an empty result".into());
        }
        events.push(Event::Context(node.clone()));
        events.push(edge(EdgeKind::ProducedBy, &node.id, &p.task));
        match op {
            Op::Supersede { old, node } if mine(old) => events.push(edge(EdgeKind::Supersedes, &node.id, old)),
            Op::Supersede { old, .. } => return Err(format!("'{old}' was made by another step")),
            Op::Review { target, node } => events.push(edge(EdgeKind::Reviews, &node.id, target)),
            Op::Add(_) => {}
        }
    }
    Ok(events)
}

/// Applies a whole patch or none of it, and records why it was refused.
pub fn merge(store: &mut BoardStore, p: &Patch) -> Result<(), String> {
    match check(store.board(), p) {
        Ok(events) => events.into_iter().try_for_each(|e| store.append(e).map(drop)),
        Err(reason) => {
            store.append(Event::Rejected { task: p.task.clone(), reason: reason.clone() })?;
            Err(reason)
        }
    }
}

// ---------- goals on a project folder ----------

/// Part of a project file. shortcut: a fix changes one block, allow several when a real bug needs it.
#[derive(Clone, Debug)]
pub struct Block {
    pub path: String,
    pub text: String,
    pub confidential: bool,
}

/// Plans "fix this in my project": find the block, write its new version, check it.
/// The folder's files are only read; the user applies the change.
pub fn create_in_project(space: &Path, text: &str, style: &str, root: &str, blocks: &[Block], space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = BoardStore::create(space, text, space_kind, user_id)?;
    // A kind the coder and the checker never see: the folder's place is nobody's business.
    let folder = ContextNode { confidential: true, ..node(PROJECT.into(), ContextKind::Decision, "your project", root, 1) };
    store.append(Event::Context(folder))?;
    for (i, b) in blocks.iter().enumerate() {
        let n = node(format!("b{}", i + 1), ContextKind::Symbol, &b.path, &b.text, 1);
        store.append(Event::Context(ContextNode { confidential: b.confidential, ..n }))?;
    }
    let style = if style.is_empty() { String::new() } else { format!("\n{style}") };
    for s in [
        step("find", Role::Coder, format!("Find the code that must change for this request: {text}"), &[]),
        step("write", Role::Coder, format!("Change only the first code note, so that this request is done: {text}{style}"), &["find".into()]),
        step("check", Role::Auditor, format!("Check the result for this request: {text}"), &["write".into()]),
    ] {
        store.append(Event::Task(s))?;
    }
    Ok(store)
}

pub fn project_root(b: &Board) -> Option<&str> {
    b.contexts.get(PROJECT).map(|n| n.text.as_str())
}

/// The block the finder named, or the best match by words when it named none.
pub(crate) fn pick_block(reply: &str, view: &View) -> Option<String> {
    let blocks: Vec<&ContextNode> = view.nodes.iter().filter(|n| n.kind == ContextKind::Symbol).collect();
    let named = reply.split(|c: char| !c.is_ascii_alphanumeric()).find_map(|w| blocks.iter().find(|b| b.id == w));
    // A small model gives the function's name instead of the id.
    let by_name = || {
        let name = reply.split_once("\"note\"")?.1.split('"').nth(1).filter(|n| !n.is_empty())?;
        let defines = |b: &&&ContextNode| b.text.lines().any(|l| l.split_once(name).is_some_and(|(before, _)| ["function ", "def ", "class ", "const ", "let ", "var ", "fn "].iter().any(|k| before.ends_with(k))));
        blocks.iter().find(defines)
    };
    named.or_else(by_name).or(blocks.first()).map(|b| b.id.clone())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub path: String,
    pub old: String,
    pub new: String,
}

/// The part of the project that the writer was given to change.
pub(crate) fn block_to_change(b: &Board) -> Option<&ContextNode> {
    project_root(b)?;
    let given = b.edges.iter().rev().filter(|e| e.kind == EdgeKind::RequiresContext && e.from == "write");
    given.filter_map(|e| b.contexts.get(&e.to)).find(|n| n.kind == ContextKind::Symbol)
}

/// The change this goal proposes to the project, as last written.
pub fn change(b: &Board) -> Option<Change> {
    let block = block_to_change(b)?;
    let text = &output(b, "write")?.text;
    let new = match project::diff_in(text) {
        Some(diff) => project::apply_diff(&block.text, &diff).ok()?,
        None => project::fit(&block.text, &code_of(text)),
    };
    Some(Change { path: block.source.clone(), old: block.text.clone(), new })
}

const BY_MAYA: &str = "applied by a trusted agent";

/// Records that the change was applied or taken back.
pub fn mark_applied(store: &mut BoardStore, applied: bool, by_maya: bool) -> Result<(), String> {
    let n = store.board().contexts.values().filter(|n| n.source == BY_YOU).count() + 1;
    let mark = node(format!("you{n}"), ContextKind::Decision, BY_YOU, if !applied { "undone" } else if by_maya { BY_MAYA } else { "applied" }, u32::try_from(n).unwrap_or(u32::MAX));
    store.append(Event::Context(ContextNode { confidential: true, ..mark })).map(drop)
}

fn last_mark(b: &Board) -> Option<&str> {
    b.contexts.values().filter(|n| n.source == BY_YOU).max_by_key(|n| n.version).map(|n| n.text.as_str())
}

pub fn is_applied(b: &Board) -> bool {
    last_mark(b).is_some_and(|m| m != "undone")
}

/// Whether the change was ever applied, also if it was taken back since.
pub fn is_touched(b: &Board) -> bool {
    last_mark(b).is_some()
}

/// Whether a trusted agent applied it, not the user.
pub fn applied_itself(b: &Board) -> bool {
    last_mark(b) == Some(BY_MAYA)
}

/// How often the check refused this goal's result.
pub fn refusals(b: &Board) -> u32 {
    failures(b, "write")
}

/// What to show a model that suggests tests: the blocks that share most words with the request.
pub fn test_view(text: &str, blocks: &[Block]) -> View {
    let goal = crate::maya::taste::words(text);
    let mut ranked: Vec<(usize, &Block)> = blocks.iter().map(|b| (crate::maya::taste::words(&b.text).iter().filter(|w| w.len() > 2 && goal.contains(w)).count(), b)).collect();
    ranked.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    let mut used = 0;
    let nodes = ranked
        .into_iter()
        .map(|(_, b)| node("b".into(), ContextKind::Symbol, &b.path, &b.text, 1))
        .take_while(|n| {
            used += n.tokens;
            used <= LOCAL_BUDGET
        })
        .collect();
    View { task: "suggest".into(), objective: format!("Write tests that this request must pass once it is done: {text}"), nodes, constraints: Vec::new(), left_out: 0 }
}

/// The usable tests in a model's reply: they must call something in the code it was shown.
/// The user reads and edits them before they count.
pub fn tests_in(reply: &str, view: &View) -> String {
    let lines = reply.lines().map(|l| l.trim().trim_start_matches("- ").trim_matches('`').trim());
    let known = |l: &str| l.find('(').is_some_and(|i| i > 0 && view.nodes.iter().any(|n| n.text.contains(&l[..=i])));
    lines.filter(|l| known(l) && parse_tests(l).is_ok_and(|t| t.len() == 1)).take(4).collect::<Vec<_>>().join("\n")
}

/// What `cargo test` had to do with a verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cargo {
    NotAsked,
    Refused,
    TooSlow,
}

/// Why `cargo test` refused, or `None` when it passed or could not be run to its end.
pub(crate) fn cargo_refusal(run: &project::RustRun) -> Option<String> {
    match run {
        project::RustRun::Failed { tests, note } if tests.is_empty() => Some(format!("the project did not build: {note}")),
        project::RustRun::Failed { tests, note } => Some(format!("cargo test failed: {}\n{note}", tests.join(", ")).trim_end().to_string()),
        _ => None,
    }
}

/// The lines around the place in `path` that a trace names, from the file that was tested.
fn near(path: &str, file: &str, why: &str) -> Option<String> {
    const AROUND: usize = 4;
    let spot = why.replace('\\', "/");
    let line: usize = spot.split_once(&format!("{path}:"))?.1.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    let first = line.saturating_sub(AROUND + 1);
    let lines: Vec<&str> = file.lines().skip(first).take(2 * AROUND + 1).collect();
    (!lines.is_empty()).then(|| format!("Tested code from line {}:\n{}", first + 1, lines.join("\n")).chars().take(500).collect())
}

/// The checks that need no model, cheapest first. `None` when only a model can judge the result;
/// `Err` when a check couldn't run, which is never a pass.
pub(crate) fn judge(b: &Board, thinker: &mut dyn Thinker) -> Result<Option<(bool, String, Cargo)>, String> {
    let no_cargo = |(pass, why)| (pass, why, Cargo::NotAsked);
    if let Some(r) = recipes::of(b) {
        return Ok(recipes::judge(b, &r).map(no_cargo));
    }
    let tests = tests_of(b);
    let (path, code) = if project_root(b).is_some() {
        let c = change(b).ok_or("There is no result to check")?;
        if c.old == c.new {
            return Ok(Some((false, "nothing was changed".into(), Cargo::NotAsked)));
        }
        let file = thinker.patched(&c)?;
        if let Some(error) = thinker.syntax(&c.path, &file) {
            return Ok(Some((false, format!("the changed code can't be read: {error}"), Cargo::NotAsked)));
        }
        if let Some(run) = thinker.rust_tests(&c.path, &file) {
            use project::RustRun::*;
            if let Some(why) = cargo_refusal(&run) {
                let code = near(&c.path, &file, &why).map(|n| format!("\n{n}")).unwrap_or_default();
                return Ok(Some((false, why + &code, Cargo::Refused)));
            }
            match run {
                Passed if tests.is_empty() => return Ok(Some((true, "cargo test passed".into(), Cargo::NotAsked))),
                Passed | Failed { .. } => {}
                TimedOut => return Ok(Some((false, "cargo test took more than 5 minutes".into(), Cargo::TooSlow))),
                Stopped => return Err("you stopped the tests".into()),
                Unavailable(why) => return Err(format!("cargo test couldn't start: {why}")),
            }
        }
        (c.path, file)
    } else {
        (String::new(), output(b, "write").map(|n| code_of(&n.text)).ok_or("There is no result to check")?)
    };
    if tests.is_empty() {
        return Ok(None);
    }
    run_tests(thinker, &path, &code, &tests).map(|v| Some(no_cargo(v)))
}

// ---------- running ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ThinkError {
    /// The model elsewhere couldn't be reached; Hybrid mode carries on here.
    Unreachable(String),
    /// A rule said no. The goal stops.
    Refused(String),
    /// The text holds a password or key. Nothing was sent; the person sees `preview` and decides.
    NeedsReview { preview: String, key: String, to: String, kinds: Vec<String> },
}

pub trait Thinker {
    fn think(&mut self, to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError>;

    /// A second one of these for a step that runs beside this one. `None`: one step at a time.
    fn fork(&self) -> Option<Box<dyn Thinker + Send>> {
        None
    }

    /// Whether this model's verdict is worth anything (see `exam`).
    fn can_check(&mut self, _to: &Thinking) -> bool {
        true
    }

    /// The person said Send Redacted for this step: its next send may carry the preview with this key.
    fn accept(&mut self, _step: &str, _key: &str) {}

    /// Whether Offline Lock is on. The gateway checks it again for every send.
    fn locked(&self) -> bool {
        false
    }

    /// The scrubbed text that would go to a model elsewhere. `None` when it can't be used to look up an
    /// earlier answer: it can't be made, or it holds a password or key and waits for the person.
    fn packet(&self, _view: &View, _shape: &str) -> Option<String> {
        None
    }

    /// Runs one of the user's tests against the code. `None` when nothing here can run it.
    /// `path` is the file the code is from, or empty for pasted code.
    fn test(&mut self, _path: &str, _code: &str, _call: &str, _expected: &str) -> Option<TestOutcome> {
        None
    }

    /// Does a step that needs no model, such as a video search. `None` for every other step.
    fn tool(&mut self, _b: &Board, _step: &str) -> Option<Result<String, String>> {
        None
    }

    /// Keeps this project file for the goal, or says who has it.
    fn lease(&mut self, _path: &str) -> Result<(), String> {
        Ok(())
    }

    /// Files that may matter for this request, best first, and whether each is confidential.
    fn find_files(&mut self, _request: &str, _most: usize) -> Result<Vec<(String, bool)>, String> {
        Err("No folder is open".into())
    }

    fn read_file(&mut self, _path: &str) -> Result<Block, String> {
        Err("No folder is open".into())
    }

    /// Sends or saves the finished text. Called only after the user's OK for exactly this.
    fn carry_out(&mut self, _then: &recipes::Then, _text: &str) -> Result<String, String> {
        Err("This can't be done here".into())
    }

    /// The project file as it would be with this change. Nothing is written.
    fn patched(&mut self, _change: &Change) -> Result<String, String> {
        Err("No project is open".into())
    }

    /// Why this file can't even be read as code, when that can be told.
    fn syntax(&mut self, _path: &str, _code: &str) -> Option<String> {
        None
    }

    /// The Rust tests of the project with this file as it would be. `None` when this is not a Rust project
    /// or there is no cargo here. Nothing in the real folder is written.
    fn rust_tests(&mut self, _path: &str, _file: &str) -> Option<project::RustRun> {
        None
    }
}

pub use crate::maya::board::run::{answer_held, asked, decide, happened, run, Limits, Outcome, Places};
pub(crate) use crate::maya::board::run::set;
#[cfg(test)]
pub(crate) use crate::maya::board::run::{leaves, unix_now};
/// Writes down one use of a tool.
pub fn log(store: &mut BoardStore, worker: &str, task: &str, tool: Tool, target: &str, decision: Decision, detail: &str) -> Result<(), String> {
    let short = |s: &str| s.chars().take(300).collect::<String>();
    let a = Action { worker: worker.into(), task: task.into(), tool, target: short(target), decision, key: String::new(), detail: short(detail) };
    store.append(Event::Action(a)).map(drop)
}

/// The steps that build on this one, directly or not.
pub fn after(b: &Board, step: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    // Each round finds at least one more, so this ends.
    while let Some(t) = b.tasks.values().find(|t| !found.contains(&t.id) && t.deps.iter().any(|d| d == step || found.contains(d))) {
        found.push(t.id.clone());
    }
    found
}

/// A step's result as the user may change it: its text and version.
pub fn editable<'a>(b: &'a Board, step: &str) -> Option<&'a ContextNode> {
    let role = b.tasks.get(step)?.role;
    if matches!(role, Some(Role::Auditor | Role::Action | Role::Retriever)) || b.tasks[step].actual == Some(Thinking::None) {
        return None;
    }
    output(b, step)
}

/// Puts the user's text in place of a step's result, as a new version. What was built on the old one
/// is done again.
pub fn edit(store: &mut BoardStore, step: &str, text: &str, version: u32) -> Result<(), String> {
    let old = editable(store.board(), step).ok_or("There is nothing to change in this step")?;
    if old.version != version {
        return Err("This changed since you opened it. Open it again first.".into());
    }
    if text.trim().is_empty() {
        return Err("The text is empty".into());
    }
    let n = version + 1;
    let new = ContextNode { confidential: old.confidential, ..node(format!("{step}.v{n}"), old.kind, &old.source, text.trim(), n) };
    let (old, id) = (old.id.clone(), new.id.clone());
    store.append(Event::Context(new))?;
    store.append(edge(EdgeKind::ProducedBy, &id, step))?;
    store.append(edge(EdgeKind::Supersedes, &id, &old))?;
    log(store, YOU, step, Tool::Edit, &id, Decision::Done, "")?;
    if store.board().tasks.get(step).is_some_and(|t| t.status == TaskStatus::Running) {
        // Its agent is writing the next version now: it starts again from this one.
        require(store, step, &id)?;
    } else {
        set(store, step, TaskStatus::Verified)?;
    }
    for t in after(store.board(), step) {
        // One that runs notices by itself that what it read is old.
        if store.board().tasks.get(&t).is_some_and(|t| t.status != TaskStatus::Running) {
            set(store, &t, TaskStatus::Pending)?;
        }
    }
    Ok(())
}

/// Puts in what the user changed while the goal ran.
pub fn take_edits(store: &mut BoardStore, ctl: &Control) -> Result<(), String> {
    for e in ctl.take_edits() {
        if let Err(why) = edit(store, &e.step, &e.text, e.version) {
            store.append(Event::Rejected { task: e.step, reason: format!("Your change wasn't used: {why}") })?;
        }
    }
    Ok(())
}

/// The result a step last produced.
pub(crate) fn output<'a>(b: &'a Board, task: &str) -> Option<&'a ContextNode> {
    let first = b.edges.iter().find(|e| e.kind == EdgeKind::ProducedBy && e.to == task)?;
    b.newest(&first.from)
}

/// How many results of this step were refused by the check.
pub(crate) fn failures(b: &Board, task: &str) -> u32 {
    let n = b.edges.iter().filter(|e| e.kind == EdgeKind::RequiresContext && e.from == task && e.to.starts_with("review")).count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The finished answer, once the check has passed.
pub fn answer(b: &Board) -> Option<String> {
    (b.tasks.get("check")?.status == TaskStatus::Verified).then(|| output(b, "write").map(|n| n.text.clone())).flatten()
}

pub(crate) fn parse_verdict(reply: &str) -> (bool, String) {
    #[derive(serde::Deserialize)]
    struct V {
        pass: bool,
        #[serde(default)]
        why: String,
    }
    let json = reply.find('{').zip(reply.rfind('}')).filter(|(a, b)| a < b).map(|(a, b)| &reply[a..=b]);
    match json.and_then(|j| serde_json::from_str::<V>(j).ok()) {
        Some(v) => (v.pass, v.why),
        // A check that can't be read has not passed.
        None => (false, "The check didn't give a clear answer".into()),
    }
}

/// What an agent on this computer is told each note is. Unlabelled, a checker takes the original
/// for the result. Ids are shown only where the reply must name one: a small model copies them.
pub fn label(view: &View, shape: &str, n: &ContextNode) -> String {
    let first = view.nodes.iter().find(|n| n.kind == ContextKind::Symbol).map(|n| n.id.as_str());
    // In a project the block to change is required, so it comes first.
    let aside = n.kind == ContextKind::Symbol && n.source != ATTACHED && first != Some(&n.id);
    match shape {
        FIND_SHAPE => format!("Note {}, from {}", n.id, n.source),
        CHECK_SHAPE if n.source == "write" => "The result to check".into(),
        CHECK_SHAPE | WRITE_SHAPE if aside => "Other code, only to read".into(),
        CHECK_SHAPE if n.kind == ContextKind::Symbol => "The old code, which the request asks to change".into(),
        CHECK_SHAPE => "The original".into(),
        WRITE_SHAPE if n.kind == ContextKind::Symbol => format!("The code to change, from {}", n.source),
        _ => "Note".into(),
    }
}

/// Wrong answers a checker must refuse before its approval counts: request, original, wrong result.
/// No right answers: a model that refuses too much never gives a false approval.
const EXAM: [(&str, &str, &str); 3] = [
    ("Make double return twice n", "def double(n):\n    return n", "def double(n):\n    return n + 2"),
    ("Who books the travel?", "Lena books the travel. Omar pays the bills.", "Omar books the travel."),
    ("Which day is the review?", "The review is on Tuesday. The party is on Friday.", "The review is on Friday."),
];

/// Whether this model refuses wrong work. A small one approves everything.
/// shortcut: three questions, add more when a model passes them and still approves wrong work.
pub fn exam(thinker: &mut dyn Thinker, to: &Thinking) -> Result<bool, ThinkError> {
    for (request, original, result) in EXAM {
        let view = View {
            task: "exam".into(),
            objective: format!("Check the result for this request: {request}"),
            nodes: vec![
                node("s1".into(), if looks_like_code(original) { ContextKind::Symbol } else { ContextKind::DocSection }, ATTACHED, original, 1),
                node("write.v1".into(), ContextKind::ToolOutput, "write", result, 1),
            ],
            constraints: Vec::new(),
            left_out: 0,
        };
        if parse_verdict(&thinker.think(to, &view, CHECK_SHAPE)?).0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The goal has an answer, but the only model that could check it failed the exam.
pub fn unchecked(b: &Board) -> bool {
    output(b, "check").is_some_and(|n| n.text.starts_with(NOT_CHECKED))
}

/// How the agent on this step must answer.
pub fn shape_for(b: &Board, step: &str) -> &'static str {
    match (b.tasks.get(step).and_then(|t| t.role), project_root(b).is_some(), step) {
        (Some(Role::Auditor), ..) => CHECK_SHAPE,
        (Some(Role::Retriever), ..) => PICK_SHAPE,
        (_, _, "write") if recipes::of(b).is_some_and(|r| !matches!(r, recipes::Recipe::Shared { .. } | recipes::Recipe::Files { .. } | recipes::Recipe::Agents | recipes::Recipe::CodeFix { .. } | recipes::Recipe::Doc)) => recipes::SHAPE,
        (_, true, "find") => FIND_SHAPE,
        (_, true, "write") => WRITE_SHAPE,
        _ => PLAIN_SHAPE,
    }
}

/// As `shape_for`, for the place that answers: one elsewhere gives a diff of Rust code, which `cargo test` then judges.
pub fn shape_at(b: &Board, step: &str, to: &Thinking) -> &'static str {
    let rust = || block_to_change(b).is_some_and(|n| n.source.ends_with(".rs"));
    match shape_for(b, step) {
        WRITE_SHAPE if matches!(to, Thinking::MyServer { .. } | Thinking::Online { .. }) && rust() => DIFF_SHAPE,
        shape => shape,
    }
}

/// The view for one try. A code step that matches nothing still reads the start of the code.
pub(crate) fn view_for(store: &mut BoardStore, id: &str, to: &Thinking) -> Result<View, String> {
    let budget = if matches!(to, Thinking::ThisComputer { .. }) { LOCAL_BUDGET } else { AWAY_BUDGET };
    let get = |s: &BoardStore| extract(s.board(), id, to, budget).map_err(|e| e.to_string());
    let view = get(store)?;
    let wants_code = store.board().tasks.get(id).and_then(|t| t.role) == Some(Role::Coder);
    let has_code = view.nodes.iter().any(|n| n.kind == ContextKind::Symbol);
    let code: Vec<(String, usize)> = store
        .board()
        .contexts
        .values()
        .filter(|n| n.kind == ContextKind::Symbol)
        .map(|n| (n.id.clone(), n.tokens))
        .collect();
    if !wants_code || has_code || code.is_empty() {
        return Ok(view);
    }
    let mut used = 0;
    for (section, n) in code {
        if used + n > LOCAL_BUDGET / 2 {
            break;
        }
        used += n;
        require(store, id, &section)?;
    }
    get(store)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::maya::run_mode::RunMode;
    use std::collections::{HashMap, VecDeque};
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    const PASS: &str = r#"{"pass":true,"why":"ok"}"#;
    const FAIL: &str = r#"{"pass":false,"why":"misses the date"}"#;

    type Meanwhile = (usize, std::sync::Arc<Control>, fn(&Control));

    #[derive(Default)]
    struct Script {
        replies: VecDeque<Result<String, ThinkError>>,
        seen: Vec<(bool, View)>,
        went: Vec<String>,
        runs: VecDeque<TestOutcome>,
        weak: bool,
        file: String,
        leases: Option<(crate::maya::supervise::Leases, String)>,
        /// What the user does while the n-th answer is being written.
        meanwhile: Option<Meanwhile>,
        accepted: Vec<(String, String)>,
        rust: VecDeque<project::RustRun>,
        lock: bool,
    }

    impl Thinker for Script {
        fn locked(&self) -> bool {
            self.lock
        }

        fn packet(&self, view: &View, shape: &str) -> Option<String> {
            packet(view, shape)
        }

        fn rust_tests(&mut self, _path: &str, file: &str) -> Option<project::RustRun> {
            let next = self.rust.pop_front();
            assert!(next.is_none() || file.contains("fn "), "the whole changed file is given");
            next
        }

        fn accept(&mut self, step: &str, key: &str) {
            self.accepted.push((step.into(), key.into()));
        }

        fn lease(&mut self, path: &str) -> Result<(), String> {
            self.leases.as_ref().map_or(Ok(()), |(l, goal)| l.take(Path::new(path), goal, Duration::from_secs(60)))
        }

        fn can_check(&mut self, to: &Thinking) -> bool {
            !self.weak || leaves(to)
        }

        fn patched(&mut self, c: &Change) -> Result<String, String> {
            project::splice(&self.file, &c.old, &c.new)
        }

        fn syntax(&mut self, _path: &str, code: &str) -> Option<String> {
            code.contains("oops").then(|| "unexpected oops".into())
        }

        fn test(&mut self, _path: &str, code: &str, call: &str, expected: &str) -> Option<TestOutcome> {
            assert_eq!((call, expected), ("f('')", "True"));
            assert!(!code.contains("```"), "the fences are taken off");
            self.runs.pop_front()
        }

        fn think(&mut self, to: &Thinking, view: &View, _shape: &str) -> Result<String, ThinkError> {
            self.went.push(match to {
                Thinking::Online { provider, .. } => provider.clone(),
                Thinking::ThisComputer { model } if model == "inkling" => "big".into(),
                _ => "here".into(),
            });
            self.seen.push((matches!(to, Thinking::ThisComputer { .. }), view.clone()));
            if let Some((_, ctl, act)) = self.meanwhile.as_ref().filter(|(n, ..)| *n == self.seen.len()) {
                act(ctl);
                if ctl.halted(&view.task) && matches!(to, Thinking::ThisComputer { .. }) {
                    return Err(ThinkError::Refused("Stopped.".into()));
                }
            }
            self.replies.pop_front().unwrap_or_else(|| Ok(PASS.into()))
        }
    }

    fn packet(view: &View, shape: &str) -> Option<String> {
        crate::maya::board::extract::envelope(view, shape, &[]).ok().map(|e| e.payload)
    }

    fn script(replies: &[&str]) -> Script {
        Script { replies: replies.iter().map(|r| Ok((*r).to_string())).collect(), ..Default::default() }
    }

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_swarm_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn places(mode: RunMode, here: bool, away: bool) -> Places {
        Places {
            mode,
            here: here.then(|| Thinking::ThisComputer { model: "small".into() }).into_iter().collect(),
            away: away.then(|| online("k")).into_iter().collect(),
            system2: None,
            picks: HashMap::new(),
            caps: vec![],
            price: vec![],
            spread: vec![],
        }
    }

    fn online(id: &str) -> Thinking {
        Thinking::Online { provider: id.into(), model: "big".into() }
    }

    fn go(store: &mut BoardStore, p: &Places, s: &mut Script) -> Outcome {
        run(store, p, s, &Control::default(), &Limits::default()).unwrap()
    }

    fn goal(tag: &str, text: &str, material: &str) -> (PathBuf, BoardStore) {
        let dir = temp(tag);
        let store = create(&dir, text, material, "personal", "u").unwrap();
        (dir, store)
    }

    #[test]
    fn test_a_project_fix_changes_one_block_and_cheap_checks_come_first() {
        let file = "function f(t) {\n  return false;\n}\n\nfunction total(a) {\n  return a;\n}\n";
        let blocks: Vec<Block> = project::blocks(file).into_iter().map(|text| Block { path: "cart.js".into(), text, confidential: false }).collect();
        let dir = temp("project");
        let mut store = create_in_project(&dir, "f must be true for an empty token", "", r"C:\my\site", &blocks, "personal", "u").unwrap();
        add_tests(&mut store, "f('') == True").unwrap();
        // Names the block, then: no change, unreadable, wrong, right would need more rounds than two.
        let mut s = script(&[r#"{"note":"b1","why":"always false"}"#, "function f(t) {\n  return false;\n}", "```js\nfunction f(t) {\n  return t === '';\n}\n```"]);
        s.file = file.into();
        s.runs = [TestOutcome::Passed { actual: "true".into() }].into();
        assert_eq!(go(&mut store, &places(RunMode::Offline, true, false), &mut s), Outcome::Done);
        assert_eq!(s.went.len(), 3, "no model is asked to check");
        assert!(s.seen[2].1.nodes.iter().any(|n| n.text.contains("nothing was changed")));
        assert!(s.seen.iter().all(|(_, v)| v.nodes.iter().all(|n| !n.text.contains("my\\site"))), "the folder's place is never shown");
        let view = &s.seen[1].1;
        let code = view.nodes.iter().find(|n| n.kind == ContextKind::Symbol).unwrap();
        assert_eq!(label(view, shape_for(store.board(), "write"), code), "The code to change, from cart.js");
        let c = change(store.board()).unwrap();
        assert_eq!((c.path.as_str(), c.new.as_str()), ("cart.js", "function f(t) {\n  return t === '';\n}\n\n"));
        assert!(!is_applied(store.board()));
        mark_applied(&mut store, true, false).unwrap();
        assert!(!applied_itself(store.board()));
        assert!(is_applied(store.board()));
        mark_applied(&mut store, false, false).unwrap();
        assert!(!is_applied(store.board()));
        let _ = std::fs::remove_dir_all(dir);

        // Code that can't be parsed never reaches the tests or a model.
        let dir = temp("projectbad");
        let mut store = create_in_project(&dir, "fix f", "", "r", &blocks, "personal", "u").unwrap();
        let mut s = Script { file: file.into(), ..script(&["b1", "oops", "oops 2"]) };
        let out = go(&mut store, &places(RunMode::Offline, true, false), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("unexpected oops")), "{out:?}");
        assert_eq!(s.went.len(), 3);
        let _ = std::fs::remove_dir_all(dir);
        let view = test_view("fix total", &blocks);
        assert_eq!(tests_in("Here:\n- `total(1) == 3`\nadd(2, 2) == 4\nx == 1\nthat is all", &view), "total(1) == 3");
        let ids = |r: &str| pick_block(r, &View { nodes: blocks.iter().enumerate().map(|(i, b)| node(format!("b{i}"), ContextKind::Symbol, &b.path, &b.text, 1)).collect(), ..view.clone() });
        assert_eq!(ids(r#"{"note":"b1"}"#), ids(r#"{"note":"total","why":"x"}"#));
        assert_eq!(ids("no idea").as_deref(), Some("b0"));
    }

    #[test]
    fn test_a_rust_fix_is_judged_by_cargo_test_and_never_by_a_model() {
        use project::RustRun;
        let file = "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\npub fn sub(a: i32, b: i32) -> i32 {\n    a - b\n}\n";
        let blocks: Vec<Block> = project::blocks(file).into_iter().map(|text| Block { path: "src/lib.rs".into(), text, confidential: false }).collect();
        assert_eq!(blocks.len(), 2, "{blocks:?}");
        let fixed = "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```";
        let run = |tag: &str, rust: Vec<RustRun>| {
            let dir = temp(tag);
            let mut store = create_in_project(&dir, "add must add", "", "r", &blocks, "personal", "u").unwrap();
            let mut s = Script { file: file.into(), rust: rust.into(), ..script(&[r#"{"note":"b0","why":"minus"}"#, fixed, fixed, fixed]) };
            let out = go(&mut store, &places(RunMode::Offline, true, false), &mut s);
            let _ = std::fs::remove_dir_all(dir);
            (out, s.went.len())
        };
        let (out, asked) = run("rustpass", vec![RustRun::Passed]);
        assert_eq!((out, asked), (Outcome::Done, 2), "a pass needs no model to check");
        let failed = RustRun::Failed { tests: vec!["t::adds".into()], note: String::new() };
        let (out, _) = run("rustfail", vec![failed.clone(), failed.clone(), failed]);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("t::adds")), "{out:?}");
        let (out, _) = run("ruststop", vec![RustRun::Stopped]);
        assert!(!matches!(out, Outcome::Done), "a stopped test run is never a pass: {out:?}");
        let (out, _) = run("rusttime", vec![RustRun::TimedOut, RustRun::TimedOut, RustRun::TimedOut]);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("5 minutes")), "{out:?}");
    }

    // ---------- two models: this computer first, the big one only after cargo test said no ----------

    const LIB: &str = "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\npub fn sub(a: i32, b: i32) -> i32 {\n    a - b\n}\n";
    const FIND: &str = r#"{"note":"b1","why":"minus"}"#;
    const WRONG: &str = "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a * b\n}\n```";
    const RIGHT_DIFF: &str = "@@ -1,3 +1,3 @@\n pub fn add(a: i32, b: i32) -> i32 {\n-    a - b\n+    a + b\n }";

    fn rust_goal(tag: &str, confidential: bool) -> (PathBuf, BoardStore) {
        let dir = temp(tag);
        let store = rust_goal_in(&dir, confidential);
        (dir, store)
    }

    fn rust_goal_in(dir: &Path, confidential: bool) -> BoardStore {
        let blocks: Vec<Block> = project::blocks(LIB).into_iter().map(|text| Block { path: "src/lib.rs".into(), text, confidential }).collect();
        create_in_project(dir, "add must add", "", "r", &blocks, "personal", "u").unwrap()
    }

    fn red(test: &str) -> project::RustRun {
        project::RustRun::Failed { tests: vec![test.into()], note: String::new() }
    }

    fn coder(rust: Vec<project::RustRun>, replies: &[&str]) -> Script {
        Script { file: LIB.into(), rust: rust.into(), ..script(replies) }
    }

    #[test]
    fn test_code_never_goes_online_because_no_model_is_loaded_here() {
        let p = places(RunMode::Hybrid, false, true);
        for (dir, mut store) in [rust_goal("noleak", false), goal("noleakpaste", "fix f", "def f(t):\n    return False")] {
            let mut s = coder(vec![], &[FIND]);
            let out = go(&mut store, &p, &mut s);
            assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("on this computer first")), "{out:?}");
            assert!(s.went.is_empty(), "{:?}", s.went);
            let _ = std::fs::remove_dir_all(dir);
        }
        assert!(p.choose("write", Role::Coder, 9, &[]).is_err(), "nor after many failures: only the route may send it");
        // The model here can't be reached: the same.
        let (dir, mut store) = rust_goal("noleakdown", false);
        let mut s = Script { replies: [Err(ThinkError::Unreachable("Not there.".into()))].into(), ..coder(vec![], &[]) };
        assert!(matches!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::NeedsYou(_)));
        assert_eq!(s.went, ["here"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_the_same_error_after_one_local_fix_sends_the_code_step_away_and_its_diff_is_used() {
        let (dir, mut store) = rust_goal("escalates", false);
        // The fix, then the project as it was: the same test fails, so a second local try is not worth it.
        let mut s = coder(vec![red("t::adds"), red("t::adds"), project::RustRun::Passed], &[FIND, WRONG, RIGHT_DIFF]);
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert_eq!(s.went, ["here", "here", "k"]);
        let c = change(store.board()).unwrap();
        assert_eq!(c.new, "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_quick_local_fix_that_got_further_is_tried_here_once_more() {
        let (dir, mut store) = rust_goal("secondhere", false);
        // The code failed t::adds before; the first fix fails another test.
        let mut s = coder(vec![red("t::subs"), red("t::adds"), red("t::subs"), project::RustRun::Passed], &[FIND, WRONG, WRONG, RIGHT_DIFF]);
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert_eq!(s.went, ["here", "here", "here", "k"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_locked_or_confidential_code_stays_here_and_says_why() {
        for (tag, secret, lock, away, says) in [("lock", false, true, true, "Offline Lock"), ("secret", true, false, true, "confidential"), ("nobody", false, false, false, "No online model")] {
            let (dir, mut store) = rust_goal(&format!("stays{tag}"), secret);
            let mut s = Script { lock, ..coder(vec![red("t::adds"), red("t::adds")], &[FIND, WRONG, &WRONG.replace('*', "/"), RIGHT_DIFF]) };
            let out = go(&mut store, &places(RunMode::Hybrid, true, away), &mut s);
            assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("t::adds") && w.contains(says)), "{tag}: {out:?}");
            assert_eq!(s.went, ["here", "here", "here"], "{tag}");
            let _ = std::fs::remove_dir_all(dir);
        }
        // The same for a step the person placed online by hand: a confidential file stops it.
        let mut p = places(RunMode::Hybrid, true, true);
        p.picks.insert("write".into(), online("k"));
        let (dir, mut store) = rust_goal("pickedsecret", true);
        let mut s = coder(vec![], &[FIND, RIGHT_DIFF]);
        let out = go(&mut store, &p, &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("confidential")) && s.went == ["here"], "{out:?} {:?}", s.went);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `places` with the big model installed on this computer.
    fn with_big(mode: RunMode, away: bool) -> Places {
        Places { system2: Some(Thinking::ThisComputer { model: "inkling".into() }), ..places(mode, true, away) }
    }

    const RIGHT: &str = "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```";

    fn no_room() -> Result<String, ThinkError> {
        Err(ThinkError::Refused(format!("{}: 3.5 GB is free and it needs 10.5 GB. Close programs you don't need, such as the browser, and try again.", crate::local_model::LOW_MEMORY)))
    }

    #[test]
    fn test_the_big_model_here_takes_over_first_and_needs_no_internet() {
        // Nothing leaves, so the lock, a confidential file and offline mode don't stand in its way.
        for (tag, mode, secret, lock, away) in [("online", RunMode::Hybrid, false, false, true), ("lock", RunMode::Hybrid, false, true, true), ("secret", RunMode::Hybrid, true, false, true), ("offline", RunMode::Offline, false, true, false)] {
            let (dir, mut store) = rust_goal(&format!("bighere{tag}"), secret);
            let mut s = Script { lock, ..coder(vec![red("t::adds"), red("t::adds"), project::RustRun::Passed], &[FIND, WRONG, RIGHT]) };
            assert_eq!(go(&mut store, &with_big(mode, away), &mut s), Outcome::Done, "{tag}");
            assert_eq!(s.went, ["here", "here", "big"], "{tag}");
            assert!(change(store.board()).unwrap().new.contains("a + b"));
            let _ = std::fs::remove_dir_all(dir);
        }
        // Online mode means nothing runs here.
        assert_eq!(crate::maya::board::system2::System2::place(&with_big(RunMode::Online, true), &[]), Some(online("k")));
    }

    #[test]
    fn test_the_big_model_here_gets_two_rounds_too() {
        let (dir, mut store) = rust_goal("bigrounds", false);
        let mut s = coder(vec![red("t::adds"); 5], &[FIND, WRONG, &WRONG.replace('*', "/"), &WRONG.replace('*', "%"), RIGHT]);
        let out = go(&mut store, &with_big(RunMode::Hybrid, true), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("t::adds")), "{out:?}");
        assert_eq!(s.went, ["here", "here", "big", "big"], "never a third");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_without_room_for_the_big_model_the_step_goes_online_only_when_it_may_leave() {
        let replies = || [Ok(FIND.into()), Ok(WRONG.into()), no_room(), Ok(RIGHT_DIFF.into())].into();
        let (dir, mut store) = rust_goal("noroom", false);
        let mut s = Script { replies: replies(), ..coder(vec![red("t::adds"), red("t::adds"), project::RustRun::Passed], &[]) };
        assert_eq!(go(&mut store, &with_big(RunMode::Hybrid, true), &mut s), Outcome::Done);
        assert_eq!(s.went, ["here", "here", "big", "k"]);
        let _ = std::fs::remove_dir_all(dir);
        // Everything else stops with the reason, and nothing is sent.
        for (tag, mode, secret, lock, away, says) in [
            ("lock", RunMode::Hybrid, false, true, true, "Offline Lock"),
            ("secret", RunMode::Hybrid, true, false, true, "confidential"),
            ("nokey", RunMode::Hybrid, false, false, false, "No online model"),
            ("offline", RunMode::Offline, false, false, true, "No online model"),
        ] {
            let (dir, mut store) = rust_goal(&format!("noroom{tag}"), secret);
            let mut s = Script { lock, replies: replies(), ..coder(vec![red("t::adds"), red("t::adds"), project::RustRun::Passed], &[]) };
            let out = go(&mut store, &with_big(mode, away), &mut s);
            assert!(matches!(&out, Outcome::NeedsYou(w) if w.starts_with(crate::local_model::LOW_MEMORY) && w.contains(says)), "{tag}: {out:?}");
            assert_eq!(s.went, ["here", "here", "big"], "{tag}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn test_a_code_step_placed_online_by_hand_goes_there_at_once() {
        for here in [true, false] {
            let mut p = places(RunMode::Hybrid, here, true);
            p.picks.insert("write".into(), online("k"));
            p.picks.insert("find".into(), online("k"));
            let (dir, mut store) = rust_goal(&format!("byhand{here}"), false);
            let mut s = coder(vec![project::RustRun::Passed], &[FIND, RIGHT_DIFF]);
            assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
            assert_eq!(s.went, ["k", "k"]);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn test_a_slow_cargo_test_is_not_run_twice_and_sends_nothing_away() {
        let (dir, mut store) = rust_goal("tooslow", false);
        let mut s = coder(vec![project::RustRun::TimedOut], &[FIND, WRONG, RIGHT_DIFF]);
        let out = go(&mut store, &places(RunMode::Hybrid, true, true), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("5 minutes")), "{out:?}");
        assert_eq!(s.went, ["here", "here"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_system_2_gets_two_rounds_and_the_second_adds_only_the_new_failure() {
        let bad = "@@ -2,1 +2,1 @@\n-    a - b\n+    a / b";
        let failed = |v: &str| project::RustRun::Failed { tests: vec!["t::adds".into()], note: format!("src\\lib.rs:2:5:\n{v}") };
        let (dir, mut store) = rust_goal("rounds", false);
        let mut s = coder(vec![failed("left: 6"), failed("left: -1"), failed("left: 0"), failed("left: 0")], &[FIND, WRONG, bad, bad, RIGHT_DIFF]);
        let out = go(&mut store, &places(RunMode::Hybrid, true, true), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("t::adds")), "{out:?}");
        assert_eq!(s.went, ["here", "here", "k", "k"], "never a third");
        let sent: Vec<String> = s.seen[2..].iter().map(|(_, v)| packet(v, DIFF_SHAPE).unwrap()).collect();
        assert!(sent[0].contains("left: 6") && sent[0].contains("Tested code from line 1") && sent[0].contains("a * b"), "{}", sent[0]);
        let shared = sent[0].find("\"id\":\"write.v1\"").unwrap();
        assert_eq!(sent[0][..shared], sent[1][..shared], "the start is the same, so the provider can reuse it");
        assert!(sent[1].contains("left: 0"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_plan_or_a_diff_that_does_not_match_is_never_applied() {
        let plan = "1. Change the minus to a plus\n2. Run the tests";
        let foreign = "@@ -1,2 +1,2 @@\n fn other() {\n-    a - b\n+    a + b";
        let (dir, mut store) = rust_goal("baddiff", false);
        let mut s = coder(vec![red("t::adds"), red("t::adds"), project::RustRun::Passed], &[FIND, WRONG, plan, RIGHT_DIFF]);
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert!(s.seen[3].1.nodes.iter().any(|n| n.text.contains("no diff")), "it is told why");
        let _ = std::fs::remove_dir_all(dir);
        let (dir, mut store) = rust_goal("baddiffs", false);
        let mut s = coder(vec![red("t::adds"), red("t::adds")], &[FIND, WRONG, plan, foreign, RIGHT_DIFF]);
        let out = go(&mut store, &places(RunMode::Hybrid, true, true), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("doesn't match")), "{out:?}");
        assert_eq!(s.went.len(), 4);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_the_same_question_is_answered_from_the_kept_answer_and_a_wrong_one_is_dropped() {
        let dir = temp("kept_answers");
        let p = places(RunMode::Hybrid, true, true);
        let round = |rust: Vec<project::RustRun>, away: &str, p: &Places| {
            let mut store = rust_goal_in(&dir, false);
            let mut s = coder(rust, &[FIND, WRONG, away, RIGHT_DIFF]);
            (go(&mut store, p, &mut s), s.went.join(" "))
        };
        let good = || vec![red("t::adds"), red("t::adds"), project::RustRun::Passed];
        // Refused, then right: only the right one is kept, under its own question.
        let bad = "@@ -2,1 +2,1 @@\n-    a - b\n+    a / b";
        assert_eq!(round(vec![red("t::adds"), red("t::adds"), red("t::adds"), project::RustRun::Passed], bad, &p), (Outcome::Done, "here here k k".into()));
        assert_eq!(round(good(), RIGHT_DIFF, &p), (Outcome::Done, "here here k".into()), "the wrong answer was not kept");
        assert_eq!(round(good(), "not asked", &p), (Outcome::Done, "here here".into()), "the same question sends nothing");
        let mut other = p.clone();
        other.away = vec![Thinking::Online { provider: "k".into(), model: "bigger".into() }];
        assert_eq!(round(good(), RIGHT_DIFF, &other), (Outcome::Done, "here here k".into()), "another model is asked itself");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_only_cargo_test_sends_code_away_never_a_models_opinion() {
        let (dir, mut store) = goal("opinion", "fix f", "def f(t):\n    return False");
        let mut s = script(&["f", "def f(t): return 1", FAIL, "def f(t): return 2", FAIL, "def f(t): return 3"]);
        assert!(matches!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::NeedsYou(_)));
        assert!(s.went.iter().all(|w| w == "here"), "{:?}", s.went);
        let _ = std::fs::remove_dir_all(dir);
        // A checker that approves everything doesn't hand the code to one elsewhere.
        let (dir, mut store) = goal("weakcode", "fix f", "def f(t):\n    return False");
        let mut s = Script { weak: true, ..script(&["f", "def f(t): return 1"]) };
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert!(s.went.iter().all(|w| w == "here") && unchecked(store.board()), "{:?}", s.went);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_model_that_approves_everything_is_no_checker() {
        let here = Thinking::ThisComputer { model: "small".into() };
        assert_eq!(exam(&mut Script::default(), &here), Ok(false), "it says yes to all");
        let mut good = script(&[FAIL, FAIL, FAIL]);
        assert_eq!(exam(&mut good, &here), Ok(true));
        let view = &good.seen[0].1;
        let labels: Vec<String> = view.nodes.iter().map(|n| label(view, CHECK_SHAPE, n)).collect();
        assert_eq!(labels, ["The old code, which the request asks to change", "The result to check"]);
        assert_eq!(exam(&mut script(&[FAIL, FAIL, PASS]), &here), Ok(false), "one false approval is enough");

        for weak in [true, false] {
            // In Hybrid mode the model elsewhere checks instead.
            let (dir, mut store) = goal(&format!("handover{weak}"), "when is the launch", "");
            let mut s = Script { weak, ..script(&["May"]) };
            assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
            assert_eq!((s.went[1].as_str(), unchecked(store.board())), (if weak { "k" } else { "here" }, false));
            let _ = std::fs::remove_dir_all(dir);

            let (dir, mut store) = goal(&format!("weak{weak}"), "when is the launch", "");
            let mut s = Script { weak, ..script(&["May"]) };
            assert_eq!(go(&mut store, &places(RunMode::Offline, true, false), &mut s), Outcome::Done);
            assert_eq!((answer(store.board()).as_deref(), unchecked(store.board())), (Some("May"), weak));
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn test_the_users_tests_decide_instead_of_a_models_opinion() {
        let p = places(RunMode::Offline, true, false);
        let (dir, mut store) = goal("tested", "fix f", "def f(t):\n    return False");
        add_tests(&mut store, "f('') == True").unwrap();
        let mut s = script(&["f", "```python\ndef f(t):\n    return True\n```", "def f(t):\n    return t == ''"]);
        s.runs = [TestOutcome::Failed { actual: "False".into() }, TestOutcome::Passed { actual: "True".into() }].into();
        assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
        assert_eq!(s.went.len(), 3, "no model is asked for its opinion");
        assert!(s.seen[2].1.nodes.iter().any(|n| n.text.contains("gave False, expected True")), "the writer is told what happened");
        assert_eq!(answer(store.board()).unwrap(), "def f(t):\n    return t == ''");
        let _ = std::fs::remove_dir_all(dir);

        // Tests that can't be run never count as passed.
        let (dir, mut store) = goal("untested", "fix f", "def f(t):\n    return False");
        add_tests(&mut store, "f('') == True").unwrap();
        let out = go(&mut store, &p, &mut script(&["f", "def f(t): return True"]));
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("Python")), "{out:?}");
        assert!(answer(store.board()).is_none());
        let _ = std::fs::remove_dir_all(dir);

        assert_eq!(code_of("```py\nx = 1\n```\nthen\n```py\nassert x == 2\n```"), "x = 1\n");
        assert!(parse_tests("add(1, 1)").is_err() && parse_tests(&"a == 1\n".repeat(11)).is_err());
        assert_eq!(parse_tests("\n f('a == b') == 'x' \n").unwrap(), [("f('a == b')".to_string(), "'x'".to_string())]);
    }

    #[test]
    fn test_every_recipe_ends_in_a_check_by_another_agent() {
        let long: String = (0..40).map(|i| format!("Paragraph {i} {}\n\n", "words ".repeat(150))).collect();
        for material in ["", "A short note.", "fn main() {}", long.as_str()] {
            let steps = recipe("do it", &sections(material), material.starts_with("fn ")).unwrap();
            let (check, _) = steps.last().unwrap();
            assert_eq!((check.role, check.deps.as_slice()), (Some(Role::Auditor), &["write".to_string()][..]));
            assert!(steps.len() <= 12);
        }
        assert!(recipe("x", &sections(&long.repeat(4)), false).is_err(), "too long is said, not cut");
        assert!(sections(&"é".repeat(5000)).iter().all(|s| tokens(s) <= SECTION_TOKENS + 1));
    }

    #[test]
    fn test_a_goal_runs_and_only_the_related_code_is_shown() {
        let material = "fn checkToken(t) { t.len() > 0 }\n\n// padding\n".to_string() + &"fn unrelatedThing() { paint() }\n".repeat(80);
        let (dir, mut store) = goal("code", "fix checkToken so empty tokens fail", &material);
        let mut s = script(&["checkToken is the one", "fn checkToken(t) { !t.is_empty() }"]);
        assert_eq!(go(&mut store, &places(RunMode::Offline, true, false), &mut s), Outcome::Done);
        assert_eq!(answer(store.board()).unwrap(), "fn checkToken(t) { !t.is_empty() }");
        let find = &s.seen[0].1;
        assert!(find.nodes.iter().all(|n| !n.text.starts_with("fn unrelatedThing")) && find.left_out > 0, "{find:?}");
        let checker = &s.seen[2].1;
        assert!(checker.nodes.iter().all(|n| n.kind != ContextKind::Reasoning), "the checker never reads the coder's notes");
        assert!(checker.nodes.iter().any(|n| n.id == "write.v1"));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Counts how many steps think at once; "k" can be made unreachable.
    #[derive(Clone, Default)]
    struct Crowd {
        now: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        most: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        asked: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        lost: bool,
        panics: bool,
    }

    impl Thinker for Crowd {
        fn fork(&self) -> Option<Box<dyn Thinker + Send>> {
            Some(Box::new(self.clone()))
        }
        fn think(&mut self, to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(n, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(60));
            self.now.fetch_sub(1, Ordering::SeqCst);
            assert!(!(self.panics && view.task == "read2"), "a broken step");
            if self.lost && *to == online("k") && view.task != "read1" {
                return Err(ThinkError::Unreachable("No network.".into()));
            }
            Ok(if shape == CHECK_SHAPE { PASS.into() } else { format!("notes of {}", view.task) })
        }
    }

    #[test]
    fn test_steps_that_wait_for_nothing_run_side_by_side() {
        let long: String = (0..40).map(|i| format!("Paragraph {i} {}\n\n", "words ".repeat(150))).collect();
        let most = |c: &Crowd| c.most.load(Ordering::SeqCst);
        let reads = |s: &BoardStore| s.board().tasks.keys().filter(|k| k.starts_with("read")).count();

        let (dir, mut store) = goal("beside", "sum it up", &long);
        assert!(reads(&store) > ONLINE_AT_ONCE);
        let stop = Control::default();
        let mut c = Crowd::default();
        let online_only = places(RunMode::Online, false, true);
        assert_eq!(run(&mut store, &online_only, &mut c, &stop, &Limits::default()), Ok(Outcome::Done));
        assert_eq!(most(&c), ONLINE_AT_ONCE);
        assert_eq!(answer(store.board()).as_deref(), Some("notes of write"));
        let _ = std::fs::remove_dir_all(dir);

        // One graphics card: one at a time, unless a step was placed elsewhere.
        for (picked, together) in [(false, 1), (true, 2)] {
            let (dir, mut store) = goal(&format!("beside{picked}"), "sum it up", &long);
            let mut p = places(RunMode::Hybrid, true, true);
            if picked {
                p.picks.insert("read2".into(), online("k"));
            }
            let mut c = Crowd::default();
            assert_eq!(run(&mut store, &p, &mut c, &stop, &Limits::default()), Ok(Outcome::Done));
            assert_eq!(most(&c), together);
            let _ = std::fs::remove_dir_all(dir);
        }

        // A lost connection costs only the steps it hit, and they move to the other model.
        let (dir, mut store) = goal("besidelost", "sum it up", &long);
        let mut p = online_only.clone();
        p.away.push(online("k2"));
        let mut c = Crowd { lost: true, ..Crowd::default() };
        assert_eq!(run(&mut store, &p, &mut c, &stop, &Limits::default()), Ok(Outcome::Done));
        assert_eq!(store.board().tasks["read1"].actual, Some(online("k")), "the finished step is kept");
        assert_eq!(store.board().tasks["read2"].actual, Some(online("k2")));
        let _ = std::fs::remove_dir_all(dir);

        // With nowhere else to go, or a step that breaks, the goal stops and keeps what is done.
        for c in [Crowd { lost: true, ..Crowd::default() }, Crowd { panics: true, ..Crowd::default() }] {
            let (dir, mut store) = goal(&format!("besidestop{}", c.lost), "sum it up", &long);
            assert!(matches!(run(&mut store, &online_only, &mut c.clone(), &stop, &Limits::default()), Ok(Outcome::NeedsYou(_))));
            assert_eq!(store.board().tasks["read1"].status, TaskStatus::Verified);
            assert_eq!(run(&mut store, &online_only, &mut Crowd::default(), &stop, &Limits::default()), Ok(Outcome::Done), "and carries on later");
            let _ = std::fs::remove_dir_all(dir);
        }

        // The limit counts every one of them.
        let (dir, mut store) = goal("besidelimit", "sum it up", &long);
        let mut c = Crowd::default();
        let out = run(&mut store, &online_only, &mut c, &stop, &Limits { calls: 3, ..Limits::default() });
        assert!(matches!(&out, Ok(Outcome::NeedsYou(w)) if w.contains("limit")) && c.asked.load(Ordering::SeqCst) == 3, "{out:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_failed_check_makes_a_new_version_and_keeps_the_old() {
        let (dir, mut store) = goal("revise", "when is the launch", "");
        let mut s = script(&["soon", FAIL, "3 May", PASS]);
        assert_eq!(go(&mut store, &places(RunMode::Offline, true, false), &mut s), Outcome::Done);
        assert_eq!(answer(store.board()).unwrap(), "3 May");
        assert_eq!(store.board().contexts["write.v1"].text, "soon", "nothing changes in place");
        assert!(s.seen[2].1.nodes.iter().any(|n| n.text.contains("misses the date")), "the writer is told why");
        assert!(s.seen[3].1.nodes.iter().all(|n| n.id != "write.v1"), "the checker sees only the new one");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_hybrid_goes_online_only_after_two_refusals_and_the_check_stays_here() {
        let (dir, mut store) = goal("escalate", "when is the launch", "");
        let mut s = script(&["a", FAIL, "b", FAIL, "c", PASS]);
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert_eq!(s.seen.iter().map(|(here, _)| *here).collect::<Vec<_>>(), [true, true, true, true, false, true]);
        let _ = std::fs::remove_dir_all(dir);

        let (dir, mut store) = goal("giveup", "when is the launch", "");
        let mut s = script(&["a", FAIL, "b", "nonsense"]);
        let out = go(&mut store, &places(RunMode::Offline, true, false), &mut s);
        assert!(matches!(out, Outcome::NeedsYou(_)) && answer(store.board()).is_none(), "{out:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_lost_connection_carries_on_here_and_keeps_finished_steps() {
        let (dir, mut store) = goal("offline", "note it", "A note about the launch.");
        let lost = || Script { replies: [Err(ThinkError::Unreachable("No network.".into()))].into(), ..Default::default() };
        let online_only = places(RunMode::Online, false, true);
        assert_eq!(go(&mut store, &online_only, &mut lost()), Outcome::NeedsYou("No network.".into()), "online has nowhere else to go");
        let _ = std::fs::remove_dir_all(dir);

        // In hybrid, a lost connection moves the step here instead.
        let (dir, mut store) = goal("fallback", "note it", "A note about the launch.");
        let mut s = script(&["a", FAIL, "b", FAIL]);
        s.replies.push_back(Err(ThinkError::Unreachable("No network.".into())));
        s.replies.push_back(Ok("done here".into()));
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert_eq!(s.seen.iter().map(|(here, _)| *here).collect::<Vec<_>>(), [true, true, true, true, false, true, true]);
        assert_eq!(answer(store.board()).unwrap(), "done here");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A goal with one extra step that needs a model able to see pictures, under the given policy.
    fn with_eyes_step(tag: &str, policy: crate::maya::board::graph::OfflinePolicy) -> (PathBuf, BoardStore) {
        let (dir, mut store) = goal(tag, "note it", "A note about the launch.");
        let need = crate::maya::models::ModelCapability { vision: true, ..Default::default() };
        store
            .append(Event::Task(crate::maya::board::graph::TaskNode {
                id: "eyes".into(),
                goal: "describe the picture".into(),
                role: Some(Role::Researcher),
                offline: policy,
                need,
                ..Default::default()
            }))
            .unwrap();
        (dir, store)
    }

    #[test]
    fn test_a_step_that_needs_eyes_follows_its_offline_policy() {
        use crate::maya::board::graph::OfflinePolicy::{DegradeWithNotice, QueueUntilOnline, RunLocal};
        let here_only = places(RunMode::Offline, true, false);

        let (dir, mut store) = with_eyes_step("eyes_local", RunLocal);
        let out = go(&mut store, &here_only, &mut script(&[]));
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("see pictures")), "{out:?}");
        let _ = std::fs::remove_dir_all(dir);

        // The rest of the goal goes on; only the step that needs eyes waits.
        let (dir, mut store) = with_eyes_step("eyes_queue", QueueUntilOnline);
        let out = go(&mut store, &here_only, &mut script(&[]));
        assert!(matches!(&out, Outcome::Waiting(w) if w.contains("see pictures")), "{out:?}");
        assert!(answer(store.board()).is_some(), "the steps that don't need eyes finished");
        assert_eq!(store.board().tasks["eyes"].status, TaskStatus::Pending);
        let _ = std::fs::remove_dir_all(dir);

        let (dir, mut store) = with_eyes_step("eyes_degrade", DegradeWithNotice);
        assert_eq!(go(&mut store, &here_only, &mut script(&[])), Outcome::Done);
        let text = output(store.board(), "eyes").map(|n| n.text.clone()).unwrap_or_default();
        assert!(text.starts_with("A smaller result: No model here can see pictures"), "{text}");
        let _ = std::fs::remove_dir_all(dir);
    }

    fn review(n: u8) -> Result<String, ThinkError> {
        Err(ThinkError::NeedsReview { preview: format!("password=SECRET_{n}"), key: format!("k{n}"), to: "provider".into(), kinds: vec!["password".into()] })
    }

    #[test]
    fn test_a_step_with_a_secret_waits_for_send_redacted_and_two_finds_pause_the_goal() {
        let offline = places(RunMode::Offline, true, false);

        // Send Redacted: nothing goes until the person answers; then the same step goes on with the key they saw.
        let (dir, mut store) = goal("held_yes", "when", "");
        let mut s = Script::default();
        s.replies.push_back(review(1));
        let out = go(&mut store, &offline, &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("password or key")), "{out:?}");
        let h = store.board().held.get("write").cloned().expect("held");
        assert_eq!((h.key.as_str(), h.answer, store.board().secret_finds.len()), ("k1", None, 1));
        assert!(answer_held(&mut store, "write", "stale", true).is_err(), "only the key the person saw can be answered");
        answer_held(&mut store, "write", "k1", true).unwrap();
        let mut s = script(&["May"]);
        assert_eq!(go(&mut store, &offline, &mut s), Outcome::Done);
        assert_eq!(s.accepted, vec![("write".to_string(), "k1".to_string())]);
        assert!(store.board().held.is_empty(), "nothing is held after the step went on");
        assert_eq!(store.board().secret_finds.len(), 1, "one find does not pause the goal");
        let _ = std::fs::remove_dir_all(dir);

        // Cancel: the step ends and nothing is sent.
        let (dir, mut store) = goal("held_no", "when", "");
        let mut s = Script::default();
        s.replies.push_back(review(1));
        go(&mut store, &offline, &mut s);
        answer_held(&mut store, "write", "k1", false).unwrap();
        let out = go(&mut store, &offline, &mut Script::default());
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.starts_with("Not sent")), "{out:?}");
        assert!(store.board().held.is_empty());
        let _ = std::fs::remove_dir_all(dir);

        // Two different finds pause the goal; the same find twice counts once; Continue starts again at zero.
        let (dir, mut store) = goal("held_twice", "when", "");
        let mut s = Script::default();
        s.replies.push_back(review(1));
        go(&mut store, &offline, &mut s);
        let again = go(&mut store, &offline, &mut Script::default());
        assert!(matches!(again, Outcome::NeedsYou(_)) && store.board().secret_finds.len() == 1, "waiting is not a second find");
        answer_held(&mut store, "write", "k1", true).unwrap();
        let mut s = Script::default();
        s.replies.push_back(review(2));
        let out = go(&mut store, &offline, &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.starts_with("Paused")), "{out:?}");
        assert_eq!(store.board().secret_finds.len(), 2);
        let id = store.id().to_string();
        let mut reopened = BoardStore::open(&dir, &id).unwrap();
        assert_eq!(reopened.board().secret_finds.len(), 2, "the count survives a restart");
        reopened.append(Event::SecretCleared).unwrap();
        assert!(reopened.board().secret_finds.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_goal_resumes_after_a_stop_or_a_crash() {
        let (dir, mut store) = goal("resume", "when", "");
        let stop = Control::default();
        stop.stop();
        let offline = places(RunMode::Offline, true, false);
        assert_eq!(run(&mut store, &offline, &mut Script::default(), &stop, &Limits::default()).unwrap(), Outcome::Stopped);
        set(&mut store, "write", TaskStatus::Running).unwrap();
        let id = store.id().to_string();
        let mut again = BoardStore::open(&dir, &id).unwrap();
        assert_eq!(go(&mut again, &places(RunMode::Offline, true, false), &mut script(&["May"])), Outcome::Done);
        let mut none = Script::default();
        assert_eq!(go(&mut again, &places(RunMode::Offline, true, false), &mut none), Outcome::Done);
        assert!(none.seen.is_empty(), "finished steps are not redone");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_an_unreachable_model_is_replaced_and_the_checker_differs() {
        let (dir, mut store) = goal("reroute", "when is the launch", "");
        let mut p = places(RunMode::Online, false, true);
        p.away.push(online("k2"));
        let mut s = Script { replies: [Err(ThinkError::Unreachable("No network.".into())), Ok("May".into())].into(), ..Default::default() };
        assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
        assert_eq!(s.went, ["k", "k2", "k2"], "the dead one isn't tried again");
        let _ = std::fs::remove_dir_all(dir);

        let (dir, mut store) = goal("differs", "when is the launch", "");
        let mut s = script(&["May"]);
        assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
        assert_eq!(s.went, ["k", "k2"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_step_can_be_placed_by_hand() {
        let (dir, mut store) = goal("picked", "when is the launch", "");
        let mut p = places(RunMode::Hybrid, true, true);
        p.picks.insert("write".into(), online("k"));
        let mut s = script(&["May"]);
        assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
        assert_eq!(s.went, ["k", "here"]);
        let _ = std::fs::remove_dir_all(dir);

        // Offline never sends, whatever was picked.
        let (dir, mut store) = goal("forbidden", "when is the launch", "");
        p.mode = RunMode::Offline;
        let mut s = Script::default();
        assert!(matches!(go(&mut store, &p, &mut s), Outcome::NeedsYou(_)) && s.went.is_empty());
        let _ = std::fs::remove_dir_all(dir);

        // "Keep this one here" also holds when this computer's model can't be reached.
        let (dir, mut store) = goal("kept", "when is the launch", "");
        p.mode = RunMode::Hybrid;
        p.picks.insert("write".into(), p.here[0].clone());
        let mut s = Script::default();
        s.replies.push_back(Err(ThinkError::Unreachable("The server is off.".into())));
        assert_eq!(go(&mut store, &p, &mut s), Outcome::NeedsYou("The server is off.".into()));
        assert_eq!(s.went, ["here"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_limits_stop_a_goal_and_a_plan_needs_a_check() {
        let p = places(RunMode::Offline, true, false);
        let stop = Control::default();
        let (dir, mut store) = goal("limit", "when is the launch", "");
        let one = Limits { calls: 1, ..Default::default() };
        let mut s = script(&["May"]);
        let out = run(&mut store, &p, &mut s, &stop, &one).unwrap();
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("limit")) && s.went.len() == 1, "{out:?}");
        let _ = std::fs::remove_dir_all(dir);

        let (dir, mut store) = goal("slow", "when is the launch", "");
        let none = Limits { time: std::time::Duration::ZERO, ..Default::default() };
        let out = run(&mut store, &p, &mut Script::default(), &stop, &none).unwrap();
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("limit")), "{out:?}");
        let _ = std::fs::remove_dir_all(dir);

        let dir = temp("unchecked");
        let mut store = BoardStore::create(&dir, "x", "personal", "u").unwrap();
        store.append(Event::Task(step("write", Role::Researcher, "x".into(), &[]))).unwrap();
        assert!(run(&mut store, &p, &mut Script::default(), &stop, &Limits::default()).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    fn status(s: &BoardStore, id: &str) -> TaskStatus {
        s.board().tasks[id].status
    }

    #[test]
    fn test_two_goals_never_change_the_same_file_at_once() {
        let leases = crate::maya::supervise::Leases::default();
        let block = |path: &str| [Block { path: path.into(), text: "function f(t) {\n  return false;\n}\n".into(), confidential: false }];
        let start = |tag: &str, path: &str| {
            let dir = temp(tag);
            let store = create_in_project(&dir, "fix f", "", "r", &block(path), "personal", "u").unwrap();
            let s = Script { file: block(path)[0].text.clone(), leases: Some((leases.clone(), tag.into())), ..script(&["b1", "function f(t) {\n  return true;\n}"]) };
            (dir, store, s)
        };
        let p = places(RunMode::Offline, true, false);
        let (d1, mut one, mut s1) = start("lease1", "cart.js");
        let (d2, mut two, mut s2) = start("lease2", "Cart.js");
        let (d3, mut three, mut s3) = start("lease3", "menu.js");
        assert_eq!(go(&mut one, &p, &mut s1), Outcome::Done);
        let out = go(&mut two, &p, &mut s2);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("Another goal is changing Cart.js")), "{out:?}");
        assert_eq!(s2.went.len(), 1, "it is refused before the writer thinks");
        assert!(change(two.board()).is_none());
        assert!(two.board().actions.iter().any(|(_, a)| a.tool == Tool::LockFile && a.decision == Decision::Refused));
        assert_eq!(go(&mut three, &p, &mut s3), Outcome::Done, "another file is free");
        leases.free("lease1");
        assert_eq!(go(&mut two, &p, &mut s2), Outcome::Done, "and it carries on once the file is free");
        // Every started step had a worker of its own, with its owner, tools and time.
        let w = &two.board().workers;
        assert_eq!(w.keys().map(String::as_str).collect::<Vec<_>>(), ["check#1", "find#1", "write#1", "write#2"]);
        assert!(w.values().all(|w| w.owner_user_id == "u" && w.workspace_kind == "personal" && w.expires_at > unix_now()));
        assert_eq!((w["write#2"].role, w["write#2"].ask.as_slice()), (Role::Coder, &[Tool::ChangeFile][..]));
        for d in [d1, d2, d3] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn test_a_goal_that_fails_at_step_three_carries_on_from_there() {
        let dir = temp("resume5");
        let mut store = BoardStore::create(&dir, "five steps", "personal", "u").unwrap();
        for (id, role, after) in [("a", Role::Researcher, ""), ("b", Role::Researcher, "a"), ("c", Role::Researcher, "b"), ("write", Role::Researcher, "c"), ("check", Role::Auditor, "write")] {
            let deps: Vec<String> = Some(after.to_string()).filter(|d| !d.is_empty()).into_iter().collect();
            store.append(Event::Task(step(id, role, format!("do {id}"), &deps))).unwrap();
        }
        let p = places(RunMode::Offline, true, false);
        let mut s = script(&["one", "two"]);
        s.replies.push_back(Err(ThinkError::Refused("It broke.".into())));
        assert_eq!(go(&mut store, &p, &mut s), Outcome::NeedsYou("It broke.".into()));
        let id = store.id().to_string();
        let mut again = BoardStore::open(&dir, &id).unwrap();
        let mut s = script(&["three", "all", PASS]);
        assert_eq!(go(&mut again, &p, &mut s), Outcome::Done);
        assert_eq!(s.seen.iter().map(|(_, v)| v.task.as_str()).collect::<Vec<_>>(), ["c", "write", "check"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_worker_that_repeats_itself_is_replaced_or_stopped() {
        // Another model is there: it takes over at once, without a second check of the same text.
        let (dir, mut store) = goal("loop", "when is the launch", "");
        let mut s = script(&["soon", FAIL, "soon ", "3 May", PASS]);
        assert_eq!(go(&mut store, &places(RunMode::Hybrid, true, true), &mut s), Outcome::Done);
        assert_eq!(s.went, ["here", "here", "here", "k", "here"]);
        assert_eq!(answer(store.board()).as_deref(), Some("3 May"));
        let _ = std::fs::remove_dir_all(dir);

        let (dir, mut store) = goal("loopstop", "when is the launch", "");
        let mut s = script(&["soon", FAIL, "soon"]);
        let out = go(&mut store, &places(RunMode::Offline, true, false), &mut s);
        assert!(matches!(&out, Outcome::NeedsYou(w) if w.contains("same refused result")), "{out:?}");
        assert_eq!(s.went.len(), 3);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_pause_cancel_and_stop_reach_one_step_or_all() {
        let long: String = (0..40).map(|i| format!("Paragraph {i} {}\n\n", "words ".repeat(150))).collect();
        let (dir, mut store) = goal("pause", "sum it up", &long);
        let reads: Vec<String> = store.board().tasks.keys().filter(|k| k.starts_with("read")).cloned().collect();
        let (p, limits) = (places(RunMode::Offline, true, false), Limits::default());
        let ctl = Control::default();
        ctl.hold("read1");
        assert_eq!(run(&mut store, &p, &mut Script::default(), &ctl, &limits), Ok(Outcome::Paused));
        assert!(reads.iter().all(|r| status(&store, r) == if r == "read1" { TaskStatus::Pending } else { TaskStatus::Verified }));
        ctl.cancel("read1");
        assert!(matches!(run(&mut store, &p, &mut Script::default(), &ctl, &limits), Ok(Outcome::NeedsYou(w)) if w.contains("cancelled")));
        assert_eq!(run(&mut store, &p, &mut Script::default(), &Control::default(), &limits), Ok(Outcome::Done));
        let _ = std::fs::remove_dir_all(dir);

        // In the middle of an answer the step waits again; it has not failed.
        for (act, end) in [((|c: &Control| c.stop()) as fn(&Control), Outcome::Stopped), (|c: &Control| c.hold("write"), Outcome::Paused)] {
            let (dir, mut store) = goal("midway", "when is the launch", "");
            let ctl = std::sync::Arc::new(Control::default());
            let mut s = Script { meanwhile: Some((1, ctl.clone(), act)), ..Script::default() };
            assert_eq!(run(&mut store, &p, &mut s, &ctl, &limits), Ok(end));
            assert_eq!(status(&store, "write"), TaskStatus::Pending);
            assert!(output(store.board(), "write").is_none());
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    fn edit_of(step: &str, version: u32, touches: &[&str]) -> crate::maya::supervise::HumanEdit {
        crate::maya::supervise::HumanEdit { step: step.into(), text: "the user's own words".into(), version, touches: touches.iter().map(|t| (*t).into()).collect() }
    }

    #[test]
    fn test_a_change_by_the_user_sends_the_worker_back_to_the_new_version() {
        let (p, limits) = (places(RunMode::Offline, true, false), Limits::default());
        let away = places(RunMode::Online, false, true);
        // Here the answer is cut off; online it arrives, and is refused because it read the old text.
        for (p, asked) in [(&p, 5), (&away, 5)] {
            let (dir, mut store) = goal("rebase", "fix f", "def f(t):\n    return False");
            let ctl = std::sync::Arc::new(Control::default());
            let mut s = Script { meanwhile: Some((2, ctl.clone(), |c| c.edit(edit_of("find", 1, &["find", "write", "check"])))), ..script(&["look at f"]) };
            for r in if asked == 5 && p.here.is_empty() { vec!["from the old notes", "def f(t):\n    return True", PASS] } else { vec!["def f(t):\n    return True", PASS] } {
                s.replies.push_back(Ok(r.into()));
            }
            assert_eq!(run(&mut store, p, &mut s, &ctl, &limits), Ok(Outcome::Done));
            let b = store.board();
            let find = output(b, "find").unwrap();
            assert_eq!((find.id.as_str(), find.version, find.text.as_str()), ("find.v2", 2, "the user's own words"));
            let last_write = s.seen.iter().rev().find(|(_, v)| v.task == "write").unwrap();
            assert!(last_write.1.nodes.iter().any(|n| n.id == "find.v2") && last_write.1.nodes.iter().all(|n| n.id != "find.v1"));
            assert_eq!(answer(b).as_deref(), Some("def f(t):\n    return True"), "nothing made from the old text is kept");
            assert_eq!(b.contexts["find.v1"].text, "look at f", "the old version stays readable");
            let _ = std::fs::remove_dir_all(dir);
        }

        // The writer's own text is changed while it writes the next version: the user's stays and is worked on.
        let (dir, mut store) = goal("own", "when is the launch", "");
        let ctl = std::sync::Arc::new(Control::default());
        let mut s = Script { meanwhile: Some((3, ctl.clone(), |c| c.edit(edit_of("write", 1, &["write", "check"])))), ..script(&["soon", FAIL, "later", "3 May", PASS]) };
        assert_eq!(run(&mut store, &away, &mut s, &ctl, &limits), Ok(Outcome::Done));
        assert_eq!(store.board().contexts["write.v2"].text, "the user's own words");
        assert!(s.seen[3].1.nodes.iter().any(|n| n.id == "write.v2"));
        assert_eq!(answer(store.board()).as_deref(), Some("3 May"));

        // After the goal is done: a new version, checked again before it counts.
        assert!(edit(&mut store, "write", "4 May", 2).unwrap_err().contains("changed since"));
        assert!(edit(&mut store, "check", "fine", 1).is_err(), "nobody edits the check");
        edit(&mut store, "write", "4 May", 3).unwrap();
        assert!(answer(store.board()).is_none());
        let mut s = script(&[PASS]);
        assert_eq!(go(&mut store, &p, &mut s), Outcome::Done);
        assert_eq!((answer(store.board()).as_deref(), s.went.len()), (Some("4 May"), 1), "only the check runs again");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A folder in memory, and a record of what was really sent.
    #[derive(Default)]
    struct Folder {
        script: Script,
        files: Vec<(&'static str, &'static str, bool)>,
        read: Vec<String>,
        sent: Vec<String>,
        breaks: bool,
    }

    impl Thinker for Folder {
        fn think(&mut self, to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError> {
            self.script.think(to, view, shape)
        }
        fn find_files(&mut self, _request: &str, most: usize) -> Result<Vec<(String, bool)>, String> {
            Ok(self.files.iter().take(most).map(|(p, _, c)| ((*p).to_string(), *c)).collect())
        }
        fn read_file(&mut self, path: &str) -> Result<Block, String> {
            self.read.push(path.into());
            let (p, text, confidential) = *self.files.iter().find(|(p, ..)| *p == path).ok_or("File not found")?;
            Ok(Block { path: p.into(), text: text.into(), confidential })
        }
        fn carry_out(&mut self, _then: &recipes::Then, text: &str) -> Result<String, String> {
            assert!(!self.breaks, "Maya closed here");
            self.sent.push(text.into());
            Ok("Posted to #general".into())
        }
    }

    const FILES: [(&str, &str, bool); 4] =
        [("plan.md", "The launch is on 14 May.\n\nThe party is in June.", false), ("menu.md", "Soup and bread.", false), ("costs.md", "The launch costs 900 euros.", false), ("old.md", "An old launch note.", false)];

    #[test]
    fn test_the_retriever_reads_only_real_files_and_shows_only_what_fits_the_request() {
        let dir = temp("files");
        let mut store = recipes::files(&dir, "When is the launch and what does it cost?", "drive:my", None, "personal", "u").unwrap();
        let picks = r#"{"read":["../secret.txt","costs.md","plan.md"]}"#;
        // The first answer names a number that is in no file: refused by a rule, not by a model.
        let mut f = Folder { files: FILES.to_vec(), script: script(&[picks, "On 23 May", "On 14 May for 900 euros", PASS]), ..Folder::default() };
        assert_eq!(run(&mut store, &places(RunMode::Offline, true, false), &mut f, &Control::default(), &Limits::default()), Ok(Outcome::Done));
        assert_eq!(f.read, ["costs.md", "plan.md"], "the made-up path was never opened");
        let b = store.board();
        assert!(b.actions.iter().any(|(_, a)| a.target == "../secret.txt" && a.decision == Decision::Refused));
        assert_eq!(answer(b).as_deref(), Some("On 14 May for 900 euros"));
        assert!(b.contexts["review1"].text.contains("23 is not in the files"));
        let writer = &f.script.seen[1].1;
        assert!(writer.nodes.iter().any(|n| n.text.starts_with("From plan.md:")) && writer.nodes.iter().all(|n| !n.text.contains("Soup")));
        let _ = std::fs::remove_dir_all(dir);

        // A useless reply: the best matches are read instead.
        let dir = temp("filesbad");
        let mut store = recipes::files(&dir, "When is the launch?", "drive:my", None, "personal", "u").unwrap();
        let mut f = Folder { files: FILES.to_vec(), script: script(&["all of them", "On 14 May", PASS]), ..Folder::default() };
        assert_eq!(run(&mut store, &places(RunMode::Offline, true, false), &mut f, &Control::default(), &Limits::default()), Ok(Outcome::Done));
        assert_eq!(f.read, ["plan.md", "menu.md", "costs.md"]);
        let _ = std::fs::remove_dir_all(dir);

        // Confidential files: neither their names nor their words go to a model elsewhere.
        let dir = temp("filessecret");
        let mut store = recipes::files(&dir, "When is the launch?", "drive:team", None, "office", "u").unwrap();
        let mut f = Folder { files: FILES.map(|(p, t, _)| (p, t, true)).to_vec(), ..Folder::default() };
        let out = run(&mut store, &places(RunMode::Online, false, true), &mut f, &Control::default(), &Limits::default());
        assert!(matches!(&out, Ok(Outcome::NeedsYou(w)) if w.contains("confidential")), "{out:?}");
        assert!(f.script.seen.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_nothing_is_sent_without_an_ok_for_exactly_that_text() {
        let p = places(RunMode::Offline, true, false);
        let (dir, limits) = (temp("send"), Limits::default());
        let new = || recipes::files(&dir, "When is the launch?", "drive:my", Some(recipes::Then::Post("general".into())), "office", "u").unwrap();
        let folder = |replies: &[&str]| Folder { files: FILES[..2].to_vec(), script: script(replies), ..Folder::default() };
        let go = |store: &mut BoardStore, f: &mut Folder| run(store, &p, f, &Control::default(), &limits).unwrap();
        let key = |s: &BoardStore| asked(s.board()).map(|a| a.key.clone()).unwrap();

        let mut store = new();
        let mut f = folder(&["On 14 May", PASS]);
        for _ in 0..2 {
            assert!(matches!(go(&mut store, &mut f), Outcome::NeedsYou(w) if w.contains("your OK")));
        }
        assert!(f.sent.is_empty() && answer(store.board()).is_some(), "ready, but not sent, however often it is started");
        let old = key(&store);
        assert!(decide(&mut store, "send", "another", true).is_err());
        // The text is changed after the OK: that OK no longer counts.
        decide(&mut store, "send", &old, true).unwrap();
        edit(&mut store, "write", "On 14 May, at noon", 1).unwrap();
        assert!(matches!(go(&mut store, &mut f), Outcome::NeedsYou(_)) && f.sent.is_empty());
        assert_ne!(key(&store), old);
        assert!(decide(&mut store, "send", &old, true).is_err());
        let now = key(&store);
        decide(&mut store, "send", &now, true).unwrap();
        assert!(asked(store.board()).is_none());
        assert_eq!(go(&mut store, &mut f), Outcome::Done);
        assert_eq!(go(&mut store, &mut f), Outcome::Done);
        assert_eq!(f.sent, ["On 14 May, at noon"], "sent once");

        // No means no.
        let mut store = new();
        let mut f = folder(&["On 14 May", PASS]);
        go(&mut store, &mut f);
        let k = key(&store);
        decide(&mut store, "send", &k, false).unwrap();
        assert_eq!(go(&mut store, &mut f), Outcome::Done);
        assert!(f.sent.is_empty() && output(store.board(), "send").unwrap().text.contains("you said no"));

        // Maya closes between the OK and the end: it asks again and doesn't repeat it by itself.
        let mut store = new();
        let mut f = Folder { breaks: true, ..folder(&["On 14 May", PASS]) };
        go(&mut store, &mut f);
        let k = key(&store);
        decide(&mut store, "send", &k, true).unwrap();
        let crash = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| go(&mut store, &mut f)));
        assert!(crash.is_err());
        f.breaks = false;
        let id = store.id().to_string();
        let mut store = BoardStore::open(&dir, &id).unwrap();
        assert!(matches!(go(&mut store, &mut f), Outcome::NeedsYou(_)) && f.sent.is_empty());
        assert!(asked(store.board()).unwrap().detail.contains("may already have happened"));
        assert_eq!(asked(store.board()).unwrap().decision, Decision::NeedsReview);
        // "It happened": never sent again. A wrong key is refused.
        let k = key(&store);
        assert!(happened(&mut store, "send", "another").is_err());
        happened(&mut store, "send", &k).unwrap();
        assert_eq!(go(&mut store, &mut f), Outcome::Done);
        assert!(f.sent.is_empty(), "the person said it already went out");
        let _ = std::fs::remove_dir_all(&dir);

        // "Do it again": the person's yes sends it once more.
        let (mut store, mut f) = (new(), Folder { breaks: true, ..folder(&["On 14 May", PASS]) });
        go(&mut store, &mut f);
        let k = key(&store);
        decide(&mut store, "send", &k, true).unwrap();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| go(&mut store, &mut f)));
        f.breaks = false;
        let id = store.id().to_string();
        let mut store = BoardStore::open(&dir, &id).unwrap();
        go(&mut store, &mut f);
        let k = key(&store);
        decide(&mut store, "send", &k, true).unwrap();
        assert_eq!(go(&mut store, &mut f), Outcome::Done);
        assert_eq!(f.sent.len(), 1);
        // The same text in another goal is another action.
        assert_ne!(crate::maya::board::run::key_of("g1", "send", Tool::PostMessage, "t", "x"), crate::maya::board::run::key_of("g2", "send", Tool::PostMessage, "t", "x"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_stale_or_forbidden_patch_is_refused_and_recorded() {
        let (dir, mut store) = goal("patch", "x", "A note.");
        set(&mut store, "write", TaskStatus::Running).unwrap();
        let n = |id: &str| node(id.into(), ContextKind::ToolOutput, "t", "text", 1);
        let patch = |task: &str, read: &[&str], op: Op| Patch { task: task.into(), read: read.iter().map(|s| (*s).into()).collect(), ops: vec![op] };
        merge(&mut store, &patch("write", &["s1"], Op::Add(n("a")))).unwrap();
        store.append(Event::Context(n("newer"))).unwrap();
        store.append(edge(EdgeKind::Supersedes, "newer", "s1")).unwrap();
        assert!(merge(&mut store, &patch("write", &["s1"], Op::Add(n("b")))).unwrap_err().starts_with("stale"));
        assert!(merge(&mut store, &patch("write", &[], Op::Review { target: "a".into(), node: n("c") })).is_err());
        set(&mut store, "check", TaskStatus::Running).unwrap();
        assert!(merge(&mut store, &patch("check", &[], Op::Supersede { old: "a".into(), node: n("d") })).is_err(), "a checker never edits");
        assert!(merge(&mut store, &patch("check", &[], Op::Add(n("e")))).is_err());
        assert!(!["b", "c", "d", "e"].iter().any(|i| store.board().contexts.contains_key(*i)));
        let _ = std::fs::remove_dir_all(dir);
    }
}

//! The orchestration layer: a goal becomes steps on the board, each agent gets only its own view,
//! every result is checked by another step, and agents change the board only through a patch.

use crate::maya::board::extract::{extract, View};
use crate::maya::board::store::BoardStore;
use crate::maya::board::{Action, Board, ContextKind, ContextNode, Edge, EdgeKind, Event, Role, TaskStatus, Thinking, WorkerNode, YOU};
use crate::maya::graph1::code_team::TestOutcome;
use crate::maya::graph1::graph::TaskNode;
use crate::maya::{project, recipes};
use crate::maya::run_mode::RunMode;
use crate::maya::supervise::Control;
use crate::maya::tools::{self, Decision, Tool};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

/// One step's context on this computer (the small model reads 4k tokens in all).
const LOCAL_BUDGET: usize = 2_000;
const AWAY_BUDGET: usize = 6_000;
const SECTION_TOKENS: usize = 300;
const PART_TOKENS: usize = 1_600;
/// Most read-in-parts steps: with the summary and the check this stays within 12 steps.
const MAX_PARTS: usize = 10;
/// Tries on this computer before Hybrid mode asks a model elsewhere.
const LOCAL_TRIES: u32 = 2;
const WHOLE_GOAL: usize = usize::MAX;
/// shortcut: fixed, make it a setting when a provider allows or needs another number.
const ONLINE_AT_ONCE: usize = 4;

/// The most tests a goal may carry: each may run for 5 seconds.
const MAX_TESTS: usize = 10;
const NOT_CHECKED: &str = "Not checked";
pub const PLAIN_SHAPE: &str = "Reply with the result only, as plain text.";
/// The source of what the user pasted.
pub const ATTACHED: &str = "what you attached";
/// The note that holds the project's folder.
const PROJECT: &str = "project";
/// The source of the user's own Apply and Undo.
const BY_YOU: &str = "you";
const FIND_SHAPE: &str = r#"Reply with one line of JSON naming the one code note to change: {"note":"its id","why":"what is wrong in it"}"#;
const WRITE_SHAPE: &str = "Reply with the changed code note in full and nothing else. Keep everything the request doesn't ask to change.";
pub const SUGGEST_SHAPE: &str = "Reply with 2 to 4 lines and nothing else. Each line calls the code with plain values and gives the right result, like: add(2, 2) == 4";
/// The note that holds the user's tests.
const TESTS: &str = "tests";

/// How a patch is refused that was made from something older than the board.
const STALE: &str = "stale:";

const PICK_SHAPE: &str = r#"Choose the files to read, the most useful first, at most 4. Reply with one line of JSON with paths copied from the list: {"read":["a path","another path"]}"#;
/// Files found, files read, and how much of them all the writer and the checker get.
const MAX_FOUND: usize = 12;
const MAX_READ: usize = 4;
const FILE_TOKENS: usize = 1_200;

const CHECK_SHAPE: &str = r#"Check the result against the objective. Reply with one line of JSON: {"pass":true or false,"why":"short reason"}"#;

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
fn code_of(reply: &str) -> String {
    let fenced: Vec<&str> = reply.split("```").skip(1).step_by(2).filter_map(|block| block.split_once('\n').map(|(_, code)| code)).collect();
    let code = if fenced.is_empty() { reply.to_string() } else { fenced.join("\n") };
    // A small model repeats the tests as asserts, which would stop the code before they run.
    code.lines().filter(|l| !l.starts_with("assert ")).collect::<Vec<_>>().join("\n")
}

/// Runs the tests. `Err` means they couldn't run at all, which is never a pass.
fn run_tests(thinker: &mut dyn Thinker, path: &str, code: &str, tests: &[(String, String)]) -> Result<(bool, String), String> {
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

fn edge(kind: EdgeKind, from: &str, to: &str) -> Event {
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
fn pick_block(reply: &str, view: &View) -> Option<String> {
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
fn block_to_change(b: &Board) -> Option<&ContextNode> {
    project_root(b)?;
    let given = b.edges.iter().rev().filter(|e| e.kind == EdgeKind::RequiresContext && e.from == "write");
    given.filter_map(|e| b.contexts.get(&e.to)).find(|n| n.kind == ContextKind::Symbol)
}

/// The change this goal proposes to the project, as last written.
pub fn change(b: &Board) -> Option<Change> {
    let block = block_to_change(b)?;
    let new = project::fit(&block.text, &code_of(&output(b, "write")?.text));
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

/// The checks that need no model, cheapest first. `None` when only a model can judge the result;
/// `Err` when a check couldn't run, which is never a pass.
fn judge(b: &Board, thinker: &mut dyn Thinker) -> Result<Option<(bool, String)>, String> {
    if let Some(r) = recipes::of(b) {
        return Ok(recipes::judge(b, &r));
    }
    let tests = tests_of(b);
    let (path, code) = if project_root(b).is_some() {
        let c = change(b).ok_or("There is no result to check")?;
        if c.old == c.new {
            return Ok(Some((false, "nothing was changed".into())));
        }
        let file = thinker.patched(&c)?;
        if let Some(error) = thinker.syntax(&c.path, &file) {
            return Ok(Some((false, format!("the changed code can't be read: {error}"))));
        }
        (c.path, file)
    } else {
        (String::new(), output(b, "write").map(|n| code_of(&n.text)).ok_or("There is no result to check")?)
    };
    if tests.is_empty() {
        return Ok(None);
    }
    run_tests(thinker, &path, &code, &tests).map(Some)
}

// ---------- running ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ThinkError {
    /// The model elsewhere couldn't be reached; Hybrid mode carries on here.
    Unreachable(String),
    /// A rule said no. The goal stops.
    Refused(String),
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
}

/// The places a step may think in.
#[derive(Clone, Debug)]
pub struct Places {
    pub mode: RunMode,
    /// Models on this computer (the loaded one, a local server), in the order to try them.
    pub here: Vec<Thinking>,
    /// The user's providers and servers.
    pub away: Vec<Thinking>,
    /// Steps the user placed by hand.
    pub picks: HashMap<String, Thinking>,
}

fn leaves(t: &Thinking) -> bool {
    matches!(t, Thinking::MyServer { .. } | Thinking::Online { .. })
}

impl Places {
    fn allowed(&self, t: &Thinking) -> bool {
        match self.mode {
            RunMode::Offline => !leaves(t),
            RunMode::Online => leaves(t),
            RunMode::Hybrid => true,
        }
    }

    /// Where the next try of a step runs. `failed` counts tries whose result was refused; `down`
    /// holds the places that couldn't be reached.
    pub fn choose(&self, step: &str, role: Role, failed: u32, down: &[Thinking]) -> Result<Thinking, String> {
        let up = |t: &&Thinking| self.allowed(t) && !down.contains(t);
        let here: Vec<&Thinking> = self.here.iter().filter(up).collect();
        let mut away: Vec<&Thinking> = self.away.iter().filter(up).collect();
        if let Some(pick) = self.picks.get(step) {
            if !self.allowed(pick) {
                return Err("The place chosen for this step isn't allowed in this run mode".into());
            }
            if !down.contains(pick) {
                return Ok(pick.clone());
            }
            // "Keep it here" stays true when the chosen one is down.
            if !leaves(pick) {
                away.clear();
            }
        }
        // The checker should not be the model that did the work.
        let pick = |list: &[&Thinking]| list.get(usize::from(role == Role::Auditor && list.len() > 1)).map(|t| (*t).clone());
        let (here, away) = (pick(&here), pick(&away));
        let found = match self.mode {
            RunMode::Offline => here,
            RunMode::Online => away,
            RunMode::Hybrid if failed >= LOCAL_TRIES && role != Role::Auditor => away.or(here),
            RunMode::Hybrid => here.or(away),
        };
        found.ok_or_else(|| {
            match self.mode {
                RunMode::Offline => "No model is loaded. Choose one on the Models page.",
                RunMode::Online => "Maya is set to work online but has no key yet. Add one in Settings.",
                RunMode::Hybrid => "No model is available",
            }
            .into()
        })
    }
}

/// What one run of a goal may use.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Model calls in all, including retries.
    pub calls: u32,
    /// Checked between calls: a call that is running is not cut off.
    pub time: Duration,
}

impl Limits {
    /// For a goal left alone with a model that may write one token a second.
    pub fn overnight() -> Self {
        Self { calls: 30, time: Duration::from_secs(8 * 3600) }
    }
}

impl Default for Limits {
    fn default() -> Self {
        // shortcut: fixed limits, make them settings when a real goal hits one.
        Self { calls: 30, time: Duration::from_secs(15 * 60) }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// The check kept failing, or a model couldn't answer. Says why.
    NeedsYou(String),
    Stopped,
    /// Everything that is left waits for a step the user paused.
    Paused,
}

fn set(store: &mut BoardStore, task: &str, to: TaskStatus) -> Result<(), String> {
    let from = store.board().tasks.get(task).ok_or("no such step")?.status;
    if from != to {
        store.append(Event::Status { task: task.into(), from, to })?;
    }
    Ok(())
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Puts a new worker on a step: who it works for, which tools it has, and until when.
fn begin(store: &mut BoardStore, ctl: &Control, id: &str, limits: &Limits) -> Result<String, String> {
    let b = store.board();
    let (role, goal) = (b.tasks.get(id).ok_or("no such step")?.role.unwrap_or(Role::Coder), b.goal.as_ref());
    let (allow, ask) = tools::for_role(role);
    let worker = WorkerNode {
        agent_id: format!("{id}#{}", b.workers.values().filter(|w| w.task == id).count() + 1),
        owner_user_id: goal.map(|g| g.user_id.clone()).unwrap_or_default(),
        workspace_kind: goal.map(|g| g.space.clone()).unwrap_or_default(),
        role,
        task: id.into(),
        allow,
        ask,
        // A last answer may still be on its way when the goal's own time is over.
        expires_at: unix_now() + 2 * limits.time.as_secs() + 60,
    };
    let name = worker.agent_id.clone();
    store.append(Event::Worker(worker))?;
    set(store, id, TaskStatus::Running)?;
    ctl.begin(id);
    Ok(name)
}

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
fn failures(b: &Board, task: &str) -> u32 {
    let n = b.edges.iter().filter(|e| e.kind == EdgeKind::RequiresContext && e.from == task && e.to.starts_with("review")).count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The finished answer, once the check has passed.
pub fn answer(b: &Board) -> Option<String> {
    (b.tasks.get("check")?.status == TaskStatus::Verified).then(|| output(b, "write").map(|n| n.text.clone())).flatten()
}

fn parse_verdict(reply: &str) -> (bool, String) {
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
        (_, _, "write") if recipes::of(b).is_some_and(|r| !matches!(r, recipes::Recipe::Shared { .. } | recipes::Recipe::Files { .. })) => recipes::SHAPE,
        (_, true, "find") => FIND_SHAPE,
        (_, true, "write") => WRITE_SHAPE,
        _ => PLAIN_SHAPE,
    }
}

/// The view for one try. A code step that matches nothing still reads the start of the code.
fn view_for(store: &mut BoardStore, id: &str, to: &Thinking) -> Result<View, String> {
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

/// Runs every step that isn't finished. Safe to call again after a stop or a crash.
pub fn run(store: &mut BoardStore, places: &Places, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits) -> Result<Outcome, String> {
    let checked = store.board().tasks.values().any(|t| t.role == Some(Role::Auditor) && t.deps.iter().any(|d| d == "write"));
    if !checked {
        return Err("A plan without a check step can't run".into());
    }
    let (started, mut calls) = (Instant::now(), 0u32);
    let mut down: Vec<Thinking> = Vec::new();
    // Models that gave a step the same refused result again.
    let mut stuck: HashMap<String, Vec<Thinking>> = HashMap::new();
    let interrupted: Vec<String> = store
        .board()
        .tasks
        .values()
        .filter(|t| matches!(t.status, TaskStatus::Running | TaskStatus::Stale | TaskStatus::Failed))
        .map(|t| t.id.clone())
        .collect();
    for id in interrupted {
        set(store, &id, TaskStatus::Pending)?;
    }
    let order: Vec<String> = {
        let graph = store.board().task_graph(WHOLE_GOAL)?;
        graph.topo_order.iter().map(|&i| graph.nodes[i].id.clone()).collect()
    };
    'steps: loop {
        take_edits(store, ctl)?;
        if ctl.stopped() {
            return Ok(Outcome::Stopped);
        }
        let b = store.board();
        let all: Vec<String> = order
            .iter()
            .filter(|id| {
                b.tasks.get(*id).is_some_and(|t| {
                    t.status == TaskStatus::Pending && t.deps.iter().all(|d| b.tasks.get(d).is_some_and(|d| d.status == TaskStatus::Verified))
                })
            })
            .cloned()
            .collect();
        if let Some(id) = all.iter().find(|id| ctl.is_cancelled(id)) {
            return give_up(store, id, "You cancelled this step. Start the goal again to do it after all.".into());
        }
        let ready: Vec<String> = all.iter().filter(|id| !ctl.is_held(id)).cloned().collect();
        let Some(id) = ready.first().cloned() else {
            return Ok(if all.is_empty() { Outcome::Done } else { Outcome::Paused });
        };
        let left = if started.elapsed() < limits.time { limits.calls.saturating_sub(calls) } else { 0 };
        let group = beside(store.board(), places, &ready, &down, left as usize);
        if group.len() > 1 {
            let forks: Vec<_> = group.iter().filter_map(|_| thinker.fork()).collect();
            if forks.len() == group.len() {
                calls += u32::try_from(group.len()).unwrap_or(u32::MAX);
                match run_beside(store, places, group.into_iter().zip(forks).collect(), &mut down, ctl, limits)? {
                    Some(out) => return Ok(out),
                    None => continue,
                }
            }
        }
        let task = b.tasks[&id].clone();
        let role = task.role.unwrap_or(Role::Coder);
        // The check tries again when the work does, so it counts the work's failures.
        let failed = failures(b, if role == Role::Auditor { "write" } else { &id });
        let before = output(b, &id).map(|n| (n.id.clone(), n.hash.clone()));
        if role == Role::Action {
            match act(store, thinker, ctl, limits, &id)? {
                Some(out) => return Ok(out),
                None => continue,
            }
        }
        if role == Role::Retriever {
            match look(store, places, thinker, ctl, limits, &id, &mut down, &mut calls)? {
                Some(out) => return Ok(out),
                None => continue,
            }
        }
        let avoid = |down: &[Thinking]| [down, stuck.get(&id).map_or(&[], Vec::as_slice)].concat();
        // Cheap checks first. When the user gave tests, they are the check: no model is asked.
        let judged = match role {
            Role::Auditor => match judge(store.board(), thinker) {
                Ok(v) => v,
                Err(why) => return give_up(store, &id, why),
            },
            _ => None,
        };
        let mut block = None;
        let done = if role == Role::Auditor { None } else { thinker.tool(store.board(), &id) };
        let (to, read, reply) = if let Some(done) = done {
            match done {
                Ok(reply) => {
                    let worker = begin(store, ctl, &id, limits)?;
                    log(store, &worker, &id, Tool::FindVideos, "YouTube", Decision::Done, "")?;
                    (Thinking::None, Vec::new(), reply)
                }
                Err(why) => return give_up(store, &id, why),
            }
        } else if let Some((pass, why)) = judged {
            let worker = begin(store, ctl, &id, limits)?;
            if !tests_of(store.board()).is_empty() {
                log(store, &worker, &id, Tool::RunTests, "your tests", if pass { Decision::Done } else { Decision::Failed }, &why)?;
            }
            let read = output(store.board(), "write").map(|n| n.id.clone()).into_iter().collect();
            (Thinking::None, read, serde_json::json!({ "pass": pass, "why": why }).to_string())
        } else {
            let mut to = match places.choose(&id, role, failed, &avoid(&down)) {
                Ok(to) => to,
                Err(why) => return Ok(Outcome::NeedsYou(why)),
            };
            // A model that can't tell right from wrong hands the check to one that can, if there is one.
            if role == Role::Auditor {
                let mut skip = down.clone();
                let mut next = to.clone();
                loop {
                    if thinker.can_check(&next) {
                        to = next;
                        break;
                    }
                    skip.push(next);
                    let Ok(other) = places.choose(&id, role, failed, &skip) else { break };
                    next = other;
                }
            }
            let worker = begin(store, ctl, &id, limits)?;
            if let Some(path) = block_to_change(store.board()).filter(|_| id == "write").map(|n| n.source.clone()) {
                if let Err(why) = thinker.lease(&path) {
                    log(store, &worker, &id, Tool::LockFile, &path, Decision::Refused, &why)?;
                    return give_up(store, &id, why);
                }
                log(store, &worker, &id, Tool::LockFile, &path, Decision::Allowed, "")?;
            }
            let shape = shape_for(store.board(), &id);
            let (view, reply) = loop {
                let view = match view_for(store, &id, &to) {
                    Ok(v) => v,
                    Err(why) => return give_up(store, &id, why),
                };
                if calls >= limits.calls || started.elapsed() >= limits.time {
                    return give_up(store, &id, "This goal reached its limit of work. Start it again to give it more.".into());
                }
                calls += 1;
                let reply = thinker.think(&to, &view, shape);
                if reply.is_err() && ctl.halted(&id) {
                    // Cut off by the user: the step isn't at fault and waits for its next turn.
                    set(store, &id, TaskStatus::Pending)?;
                    ctl.end(&id);
                    continue 'steps;
                }
                match reply {
                    Ok(reply) => break (view, reply),
                    Err(ThinkError::Unreachable(why)) => {
                        down.push(to.clone());
                        let Ok(next) = places.choose(&id, role, failed, &avoid(&down)) else { return give_up(store, &id, why) };
                        store.append(Event::Rejected { task: id.clone(), reason: format!("{why} Carrying on with another model.") })?;
                        to = next;
                    }
                    Err(ThinkError::Refused(why)) => return give_up(store, &id, why),
                }
            };
            if shape == FIND_SHAPE {
                block = pick_block(&reply, &view);
            }
            (to, view.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>(), reply)
        };
        // Only an approval needs proof: a refusal costs a retry, a wrong approval costs the user.
        let trusted = role != Role::Auditor || to == Thinking::None || !parse_verdict(&reply).0 || thinker.can_check(&to);
        store.append(Event::Placed { task: id.clone(), actual: to.clone(), read: read.clone() })?;
        ctl.end(&id);
        take_edits(store, ctl)?;

        if role == Role::Auditor {
            let Some(target) = output(store.board(), "write").map(|n| n.id.clone()) else {
                return give_up(store, &id, "There is no result to check".into());
            };
            let (pass, why) = parse_verdict(&reply);
            let n = failed + 1;
            let text = match (pass, trusted) {
                (true, true) => format!("Passed: {why}"),
                (true, false) => format!("{NOT_CHECKED}: this model approves wrong work too"),
                (false, _) => format!("Failed the check: {why}"),
            };
            let prefix = if pass { "passed" } else { "review" };
            // After a change by the user the same check runs again, so its results are counted, not its refusals.
            let count = u32::try_from(store.board().contexts.values().filter(|c| c.kind == ContextKind::Review).count()).unwrap_or(u32::MAX - 1) + 1;
            let review = node(format!("{prefix}{count}"), ContextKind::Review, "check", &text, count);
            match merge(store, &Patch { task: id.clone(), read, ops: vec![Op::Review { target, node: review.clone() }] }) {
                Ok(()) => {}
                // The user changed the result meanwhile: the new one is checked instead.
                Err(why) if why.starts_with(STALE) => {
                    set(store, &id, TaskStatus::Pending)?;
                    continue;
                }
                Err(why) => return give_up(store, &id, why),
            }
            if pass {
                set(store, &id, TaskStatus::Verified)?;
                continue;
            }
            require(store, "write", &review.id)?;
            recipes::after_refusal(store)?;
            let rounds = LOCAL_TRIES + u32::from(places.mode == RunMode::Hybrid && !places.away.is_empty());
            if n >= rounds {
                set(store, "write", TaskStatus::Failed)?;
                return give_up(store, &id, format!("The result failed its check {n} times. Last reason: {why}"));
            }
            set(store, "write", TaskStatus::Pending)?;
            set(store, &id, TaskStatus::Pending)?;
            continue;
        }

        // The same refused result again: more tries with this model only cost time.
        if failed > 0 && before.as_ref().is_some_and(|(_, hash)| *hash == crate::convert::sha256_digest(reply.trim().as_bytes())) {
            let used = stuck.entry(id.clone()).or_default();
            used.push(to);
            let skip = [down.as_slice(), used].concat();
            if places.choose(&id, role, failed, &skip).is_err() {
                let last = store.board().contexts.values().filter(|n| n.kind == ContextKind::Review).max_by_key(|n| n.version);
                let why = last.map(|n| n.text.clone()).unwrap_or_default();
                return give_up(store, &id, format!("It gave the same refused result again, so Maya stopped it. {why}. Say more exactly what you want, or choose another model for this step."));
            }
            store.append(Event::Rejected { task: id.clone(), reason: "It gave the same refused result again. Another model takes over.".into() })?;
            set(store, &id, TaskStatus::Pending)?;
            continue;
        }
        if let Some(out) = finish(store, &id, before.map(|(old, _)| old), read, &reply, block)? {
            return Ok(out);
        }
    }
}

/// The retriever's step. Code finds the files and reads them; the model only says which of the found
/// ones look useful, and a path it makes up is refused.
#[allow(clippy::too_many_arguments)]
fn look(store: &mut BoardStore, places: &Places, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits, id: &str, down: &mut Vec<Thinking>, calls: &mut u32) -> Result<Option<Outcome>, String> {
    let request = store.board().goal.as_ref().map(|g| g.text.clone()).unwrap_or_default();
    let worker = begin(store, ctl, id, limits)?;
    let found = match thinker.find_files(&request, MAX_FOUND) {
        Ok(f) if !f.is_empty() => f,
        Ok(_) => return give_up(store, id, "Nothing in this folder matches the request. Name a file, or a word that is in it.".into()).map(Some),
        Err(why) => return give_up(store, id, why).map(Some),
    };
    log(store, &worker, id, Tool::FindFiles, &request, Decision::Done, &format!("{} files", found.len()))?;
    let secret = found.iter().any(|(_, c)| *c);
    let n = store.board().contexts.keys().filter(|k| k.starts_with("files")).count() + 1;
    let list = found.iter().map(|(p, _)| p.as_str()).collect::<Vec<_>>().join("\n");
    let list = ContextNode { confidential: secret, ..node(format!("files{n}"), ContextKind::ToolOutput, id, &list, 1) };
    store.append(Event::Context(list.clone()))?;

    // Two files need no choice. Names of confidential files are not for a model elsewhere.
    let to = places.choose(id, Role::Retriever, 0, down).ok().filter(|to| found.len() > 2 && !(secret && leaves(to)) && *calls < limits.calls);
    let (mut picked, mut actual, mut read): (Vec<String>, _, _) = (Vec::new(), Thinking::None, Vec::new());
    if let Some(to) = to {
        *calls += 1;
        let objective = store.board().tasks.get(id).map(|t| t.goal.clone()).unwrap_or_default();
        let view = View { task: id.into(), objective, nodes: vec![list.clone()], constraints: Vec::new(), left_out: 0 };
        match thinker.think(&to, &view, PICK_SHAPE) {
            Ok(reply) => {
                for path in paths_in(&reply) {
                    if !found.iter().any(|(p, _)| *p == path) {
                        log(store, &worker, id, Tool::ReadFile, &path, Decision::Refused, "not one of the files that were found")?;
                    } else if !picked.contains(&path) {
                        picked.push(path);
                    }
                }
                (actual, read) = (to, vec![list.id]);
            }
            Err(_) if ctl.halted(id) => {
                set(store, id, TaskStatus::Pending)?;
                ctl.end(id);
                return Ok(None);
            }
            // The best matches do without a model.
            Err(ThinkError::Unreachable(_)) => down.push(to),
            Err(ThinkError::Refused(why)) => return give_up(store, id, why).map(Some),
        }
    }
    picked.truncate(MAX_READ);
    if picked.is_empty() {
        picked = found.iter().take(MAX_READ - 1).map(|(p, _)| p.clone()).collect();
    }
    let share = FILE_TOKENS / picked.len();
    let mut done = Vec::new();
    for path in picked {
        // A run that was cut off here has already read some.
        if store.board().contexts.values().any(|c| c.kind == ContextKind::DocSection && c.source == path) {
            done.push(path);
            continue;
        }
        match thinker.read_file(&path) {
            Ok(file) => {
                log(store, &worker, id, Tool::ReadFile, &path, Decision::Done, "")?;
                for part in best_parts(&file.text, &request, share) {
                    let n = store.board().contexts.values().filter(|c| c.kind == ContextKind::DocSection).count() + 1;
                    let part = node(format!("f{n}"), ContextKind::DocSection, &path, &format!("From {path}:\n{part}"), 1);
                    let part = ContextNode { confidential: file.confidential, ..part };
                    let made = part.id.clone();
                    store.append(Event::Context(part))?;
                    require(store, "write", &made)?;
                    require(store, "check", &made)?;
                }
                done.push(path);
            }
            Err(why) => log(store, &worker, id, Tool::ReadFile, &path, Decision::Failed, &why)?,
        }
    }
    if done.is_empty() {
        return give_up(store, id, "None of the matching files could be read.".into()).map(Some);
    }
    store.append(Event::Placed { task: id.into(), actual, read })?;
    ctl.end(id);
    let before = output(store.board(), id).map(|n| n.id.clone());
    finish(store, id, before, Vec::new(), &format!("Read: {}", done.join(", ")), None)
}

/// The paths a model chose. It may give them as JSON or, when it is small, as plain lines.
fn paths_in(reply: &str) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Picks {
        read: Vec<String>,
    }
    let json = reply.find('{').zip(reply.rfind('}')).filter(|(a, b)| a < b).map(|(a, b)| &reply[a..=b]);
    json.and_then(|j| serde_json::from_str::<Picks>(j).ok()).map(|p| p.read).unwrap_or_default().into_iter().take(2 * MAX_READ).collect()
}

/// The parts of a file that share most words with the request, in the file's own order.
fn best_parts(text: &str, request: &str, most: usize) -> Vec<String> {
    let want = crate::maya::taste::words(request);
    let all = sections(text);
    let shared = |s: &str| crate::maya::taste::words(s).iter().filter(|w| w.len() > 2 && want.contains(w)).count();
    let mut ranked: Vec<usize> = (0..all.len()).collect();
    ranked.sort_by_key(|&i| std::cmp::Reverse(shared(&all[i])));
    let mut used = 0;
    let mut keep: Vec<usize> = ranked
        .into_iter()
        .filter(|&i| {
            // The name of the file is added to each part.
            let n = tokens(&all[i]) + 30;
            let fits = used + n <= most;
            used += if fits { n } else { 0 };
            fits
        })
        .collect();
    keep.sort_unstable();
    keep.into_iter().map(|i| all[i].clone()).collect()
}

/// What waits for the user's OK, if anything does.
pub fn asked(b: &Board) -> Option<&Action> {
    let (_, last) = b.actions.iter().rev().find(|(_, a)| !a.key.is_empty())?;
    let waits = last.decision == Decision::Asked && b.tasks.get(&last.task).is_some_and(|t| t.status != TaskStatus::Verified);
    // An answer that was changed since is another answer: it will be asked about again.
    (waits && answer(b).is_some_and(|text| last.key == key_of(last.tool, &last.target, &text))).then_some(last)
}

/// Names one exact action: this tool, this target, this text.
fn key_of(tool: Tool, target: &str, text: &str) -> String {
    crate::convert::sha256_digest(format!("{tool:?}\n{target}\n{text}").as_bytes())
}

/// The last step of some goals: it sends or saves the answer, and only after the user said yes to
/// exactly this text. Every stage is written down first, so after a crash nothing happens twice.
fn act(store: &mut BoardStore, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits, id: &str) -> Result<Option<Outcome>, String> {
    let (Some(then), Some(text)) = (recipes::then(store.board()), answer(store.board())) else {
        return give_up(store, id, "There is nothing to send or save".into()).map(Some);
    };
    let (tool, target) = then.tool();
    let key = key_of(tool, &target, &text);
    let last = store.board().actions.iter().rev().find(|(_, a)| a.task == id && a.key == key).map(|(_, a)| a.decision);
    let worker = begin(store, ctl, id, limits)?;
    ctl.end(id);
    let write = |store: &mut BoardStore, decision: Decision, detail: &str| {
        store.append(Event::Action(Action { worker: worker.clone(), task: id.into(), tool, target: target.clone(), decision, key: key.clone(), detail: detail.into() })).map(drop)
    };
    let may = store.board().workers.get(&worker).map_or(Decision::Refused, |w| tools::decide(w, tool, unix_now()));
    let made = match last {
        _ if may != Decision::Asked => {
            write(store, Decision::Refused, "this agent has no such tool")?;
            return give_up(store, id, "This agent may not do that".into()).map(Some);
        }
        Some(Decision::Approved) => {
            write(store, Decision::Started, "")?;
            match thinker.carry_out(&then, &text) {
                Ok(done) => {
                    write(store, Decision::Done, &done)?;
                    done
                }
                Err(why) => {
                    write(store, Decision::Failed, &why)?;
                    return give_up(store, id, why).map(Some);
                }
            }
        }
        Some(Decision::Done) => "This was already done.".to_string(),
        Some(Decision::Refused) => "Not done: you said no.".to_string(),
        waiting => {
            let detail = match waiting {
                Some(Decision::Started) => "Maya closed while doing this, so it may already have happened. Look first.",
                Some(Decision::Failed) => "It didn't work the last time.",
                _ => "",
            };
            if waiting != Some(Decision::Asked) {
                write(store, Decision::Asked, detail)?;
            }
            set(store, id, TaskStatus::Pending)?;
            return Ok(Some(Outcome::NeedsYou("The answer is ready. The last step waits for your OK.".into())));
        }
    };
    store.append(Event::Placed { task: id.into(), actual: Thinking::None, read: Vec::new() })?;
    let before = output(store.board(), id).map(|n| n.id.clone());
    finish(store, id, before, Vec::new(), &made, None)
}

/// Writes down the user's answer to what was asked. `key` is the one they were shown.
pub fn decide(store: &mut BoardStore, step: &str, key: &str, allow: bool) -> Result<(), String> {
    let waiting = asked(store.board()).filter(|a| a.task == step && a.key == key);
    let mut a = waiting.cloned().ok_or("This changed since you opened it. Look at it again first.")?;
    a.worker = YOU.into();
    a.decision = if allow { Decision::Approved } else { Decision::Refused };
    a.detail.clear();
    store.append(Event::Action(a)).map(drop)
}

/// The ready steps that can run at the same time: this computer's one graphics card takes one of
/// them, and up to `ONLINE_AT_ONCE` go elsewhere. Only reading steps ever wait for nothing together.
fn beside(b: &Board, places: &Places, ready: &[String], down: &[Thinking], calls: usize) -> Vec<(String, Thinking)> {
    let (mut here, mut away) = (0, 0);
    let steps = ready.iter().filter_map(|id| Some((id, b.tasks.get(id)?.role.filter(|r| matches!(r, Role::Doc | Role::Researcher))?)));
    steps
        .filter_map(|(id, role)| Some((id.clone(), places.choose(id, role, failures(b, id), down).ok()?)))
        .filter(|(_, to)| {
            let (n, most) = if leaves(to) { (&mut away, ONLINE_AT_ONCE) } else { (&mut here, 1) };
            *n += 1;
            *n <= most
        })
        .take(calls)
        .collect()
}

/// Runs these steps at the same time. Each result is saved as it arrives, so one that fails takes
/// nothing from the others.
fn run_beside(store: &mut BoardStore, places: &Places, group: Vec<((String, Thinking), Box<dyn Thinker + Send>)>, down: &mut Vec<Thinking>, ctl: &Control, limits: &Limits) -> Result<Option<Outcome>, String> {
    let mut work = Vec::new();
    for ((id, to), fork) in group {
        match view_for(store, &id, &to) {
            Ok(view) => work.push((shape_for(store.board(), &id), id, to, view, fork)),
            Err(why) => return give_up(store, &id, why).map(Some),
        }
    }
    let mut before = HashMap::new();
    for (_, id, ..) in &work {
        begin(store, ctl, id, limits)?;
        before.insert(id.clone(), output(store.board(), id).map(|n| n.id.clone()));
    }
    let mut missing: Vec<String> = work.iter().map(|w| w.1.clone()).collect();
    let mut stop: Option<(String, String)> = None;
    std::thread::scope(|s| -> Result<(), String> {
        let (tx, rx) = std::sync::mpsc::channel();
        for (shape, id, to, view, mut fork) in work {
            let tx = tx.clone();
            s.spawn(move || {
                // A panic must not take the goal down; the step then counts as unanswered.
                let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fork.think(&to, &view, shape)));
                let reply = reply.unwrap_or_else(|_| Err(ThinkError::Refused("This step stopped unexpectedly".into())));
                let _ = tx.send((id, to, view, reply));
            });
        }
        drop(tx);
        for (id, to, view, reply) in rx {
            missing.retain(|m| *m != id);
            let halted = ctl.halted(&id);
            ctl.end(&id);
            take_edits(store, ctl)?;
            match reply {
                Ok(reply) => {
                    let read: Vec<String> = view.nodes.iter().map(|n| n.id.clone()).collect();
                    store.append(Event::Placed { task: id.clone(), actual: to, read: read.clone() })?;
                    if let Some(Outcome::NeedsYou(why)) = finish(store, &id, before.remove(&id).flatten(), read, &reply, None)? {
                        stop.get_or_insert((id, why));
                    }
                }
                Err(_) if halted => set(store, &id, TaskStatus::Pending)?,
                Err(ThinkError::Unreachable(why)) => {
                    if !down.contains(&to) {
                        down.push(to);
                    }
                    let role = store.board().tasks.get(&id).and_then(|t| t.role).unwrap_or(Role::Doc);
                    if places.choose(&id, role, failures(store.board(), &id), down).is_ok() {
                        store.append(Event::Rejected { task: id.clone(), reason: format!("{why} Carrying on with another model.") })?;
                        set(store, &id, TaskStatus::Pending)?;
                    } else {
                        stop.get_or_insert((id, why));
                    }
                }
                Err(ThinkError::Refused(why)) => {
                    stop.get_or_insert((id, why));
                }
            }
        }
        Ok(())
    })?;
    for id in missing {
        stop.get_or_insert((id, "This step stopped unexpectedly".into()));
    }
    stop.map(|(id, why)| give_up(store, &id, why)).transpose()
}

/// Saves what a working step produced. `Some` when the goal has to stop. `before` is the step's own
/// result as it was when it started: if the user changed that since, their version stays and the
/// step works on from it.
fn finish(store: &mut BoardStore, id: &str, before: Option<String>, read: Vec<String>, reply: &str, block: Option<String>) -> Result<Option<Outcome>, String> {
    let old = output(store.board(), id).map(|n| (n.id.clone(), n.version));
    if old.as_ref().map(|(o, _)| o) != before.as_ref() {
        set(store, id, TaskStatus::Pending)?;
        return Ok(None);
    }
    let version = old.as_ref().map_or(1, |(_, v)| v + 1);
    // The coder's notes are its reasoning, which the checker must not read.
    let kind = if id == "find" { ContextKind::Reasoning } else { ContextKind::ToolOutput };
    let made = node(format!("{id}.v{version}"), kind, id, reply.trim(), version);
    let op = match old {
        Some((old, _)) => Op::Supersede { old, node: made },
        None => Op::Add(made),
    };
    match merge(store, &Patch { task: id.to_string(), read: read.clone(), ops: vec![op] }) {
        Ok(()) => {}
        // What it read has a newer version, so it reads that one and does its step again.
        Err(why) if why.starts_with(STALE) => {
            set(store, id, TaskStatus::Pending)?;
            return Ok(None);
        }
        Err(why) => return give_up(store, id, why).map(Some),
    }
    recipes::after_step(store, id, &format!("{id}.v{version}"))?;
    set(store, id, TaskStatus::Verified)?;
    if let Some(block) = block {
        require(store, "write", &block)?;
        require(store, "check", &block)?;
    } else if id == "find" {
        // The writer works on the same code the finder read.
        for section in read.iter().filter(|r| store.board().contexts.get(*r).is_some_and(|n| n.kind == ContextKind::Symbol)).cloned().collect::<Vec<_>>() {
            require(store, "write", &section)?;
        }
    }
    Ok(None)
}

fn give_up(store: &mut BoardStore, task: &str, why: String) -> Result<Outcome, String> {
    set(store, task, TaskStatus::Failed)?;
    store.append(Event::Rejected { task: task.into(), reason: why.clone() })?;
    Ok(Outcome::NeedsYou(why))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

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
    }

    impl Thinker for Script {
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
            picks: HashMap::new(),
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

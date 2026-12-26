//! Ready-made plans for goals that are not "answer this" or "change this code": a learning plan, a
//! document as a picture, meeting notes, and one goal shared by several employees' agents.
//! What code can check about a result is checked here, before any model is asked.

use crate::maya::board::store::BoardStore;
use crate::maya::board::{Board, ContextKind, ContextNode, Event, Role, TaskStatus};
use crate::maya::graph1::graph::TaskNode;
use crate::maya::graph1::mood::{Mood, MoodEvent};
use crate::maya::dispatch::{self, PlaylistItem};
use crate::maya::planner;
use crate::maya::swarm::{node, output, require, step, tokens};
use crate::maya::tools::Tool;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

/// The note that says which recipe a goal follows. No agent sees it.
const RECIPE: &str = "recipe";
/// With a full-length answer beside it this still fits what one agent may read, so the checker
/// always sees the original.
const MAX_TOKENS: usize = 1_200;
/// The source of a note that only one employee's agents may read.
pub const TEAM: &str = "team:";
const READY: &str = "ready:";
pub const MAX_TEAMS: usize = 3;
/// The note that names the channel a result was posted to.
const POSTED: &str = "posted";
pub const SHAPE: &str = "Reply in exactly the form asked for and nothing else.";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Team {
    pub user_id: String,
    pub name: String,
    pub task: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Recipe {
    Learn { minutes: u32 },
    /// `mode` is chart, table, timeline or flow.
    Picture { mode: String },
    Meeting,
    Shared { teams: Vec<Team> },
    /// A question about the files in a folder. `then`: what to do with the finished answer.
    Files {
        root: String,
        #[serde(default)]
        then: Option<Then>,
    },
    /// Multi-step team plan (formerly the `agents` background job).
    Agents,
    /// Code fix or plan (formerly the `code_fix` background job).
    CodeFix {
        #[serde(default)]
        plan_only: bool,
    },
    /// Document summary (formerly the `doc` background job).
    Doc,
}

/// Something that can't be taken back, so it waits for the user's OK.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Then {
    /// To a channel of the office.
    Post(String),
    /// As a new file in the user's own Drive.
    Save(String),
}

impl Then {
    pub fn tool(&self) -> (Tool, String) {
        match self {
            Self::Post(channel) => (Tool::PostMessage, format!("#{channel}")),
            Self::Save(path) => (Tool::SaveFile, path.clone()),
        }
    }
}

/// The folder of a question about files.
pub fn folder(b: &Board) -> Option<String> {
    if let Recipe::Files { root, .. } = of(b)? { Some(root) } else { None }
}

pub fn then(b: &Board) -> Option<Then> {
    if let Recipe::Files { then, .. } = of(b)? { then } else { None }
}

pub fn of(b: &Board) -> Option<Recipe> {
    serde_json::from_str(&b.contexts.get(RECIPE)?.text).ok()
}

/// One employee's notes are read by that employee's agents only, and those agents read nothing
/// from their teammates.
pub fn may_share(task: &TaskNode, n: &ContextNode) -> bool {
    match n.source.strip_prefix(TEAM) {
        Some(owner) => task.id.starts_with("team") && owner == task.owner,
        None => !task.id.starts_with("team"),
    }
}

/// Bookkeeping of the recipe, not a note any agent reads.
pub fn is_hidden(n: &ContextNode) -> bool {
    [RECIPE, READY, POSTED, planner::NOTE].contains(&n.source.as_str())
}

fn hidden(id: String, source: &str, text: &str) -> Event {
    Event::Context(ContextNode { confidential: true, ..node(id, ContextKind::Decision, source, text, 1) })
}

fn start(space: &Path, text: &str, r: &Recipe, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = BoardStore::create(space, text, space_kind, user_id)?;
    store.append(hidden(RECIPE.into(), RECIPE, &serde_json::to_string(r).map_err(|e| e.to_string())?))?;
    Ok(store)
}

pub fn learn(space: &Path, text: &str, minutes: u32, learner: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = start(space, text, &Recipe::Learn { minutes }, space_kind, user_id)?;
    // Taste: read only by a model on this computer.
    store.append(Event::Context(node("learner".into(), ContextKind::Taste, "you", &format!("The learner: {learner}."), 1)))?;
    // Short videos: about 20 minutes each, so 3 hours become about 9 topics.
    let count = (minutes / 20).clamp(3, 12);
    let ask = format!("Make a learning playlist for this request: {text}\nWrite exactly {count} lines and nothing else, from basics to advanced. Each line is one short video of 10 to 30 minutes, written like this example:\n1. What is machine learning | 15 | machine learning explained simply");
    store.append(Event::Task(step("write", Role::Researcher, ask, &[])))?;
    require(&mut store, "write", "learner")?;
    store.append(Event::Task(step("check", Role::Auditor, "Check that the plan fits the time".into(), &["write".into()])))?;
    store.append(Event::Task(step("videos", Role::Researcher, "Find a video for each topic".into(), &["check".into()])))?;
    Ok(store)
}

fn too_long() -> String {
    format!("That is too long for one goal. Send up to about {} characters at a time.", MAX_TOKENS * 4)
}

pub fn picture(space: &Path, text: &str, mode: &str, document: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let example = match mode {
        "table" => r#"{"kind":"table","headers":["Name","City"],"rows":[{"cells":["Asha","Pune"]}]}"#,
        "timeline" => r#"{"kind":"timeline","events":[{"label":"Launch","date":"3 May"}]}"#,
        "flow" => r#"{"kind":"flow","steps":[{"id":"s1","label":"Order arrives","next":["s2"]}]}"#,
        "chart" => r#"{"kind":"chart","title":"a short title","rows_used":"all"}"#,
        _ => return Err("Choose a chart, table, timeline or flow diagram".into()),
    };
    // Numbered, so the model can point at rows instead of copying numbers.
    let numbered: Vec<String> = document.lines().enumerate().map(|(i, l)| format!("{}: {l}", i + 1)).collect();
    let numbered = numbered.join("\n");
    if document.trim().is_empty() {
        return Err("Add the document first".into());
    }
    if tokens(&numbered) > MAX_TOKENS {
        return Err(too_long());
    }
    let mut store = start(space, text, &Recipe::Picture { mode: mode.into() }, space_kind, user_id)?;
    store.append(Event::Context(node("s1".into(), ContextKind::DocSection, crate::maya::swarm::ATTACHED, &numbered, 1)))?;
    let extra = match mode {
        "chart" => " If the request asks for only some rows, give rows_used as a list of their row numbers.",
        "timeline" => " Give one event for every date in the document.",
        _ => "",
    };
    let ask = format!("Explain this document to someone who doesn't code: {text}\nWrite a summary of one or two sentences.{extra} Then write a ```json block made like this example:\n{example}");
    store.append(Event::Task(step("write", Role::Doc, ask, &[])))?;
    require(&mut store, "write", "s1")?;
    store.append(Event::Task(step("check", Role::Auditor, format!("Check that the result says only what the document says. Request: {text}"), &["write".into()])))?;
    require(&mut store, "check", "s1")?;
    Ok(store)
}

/// A long transcript is read in parts first.
pub fn meeting(space: &Path, title: &str, transcript: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    if transcript.trim().is_empty() {
        return Err("Add the transcript first".into());
    }
    let ask = "Write exactly these sections, using only what the transcript says. Never invent an owner or a date; write \"not stated\" if it is missing:\nSummary: <two sentences>\nDecisions:\n- ...\nActions:\n- <owner or not stated>: <task> (<date or not stated>)";
    let mut store = crate::maya::swarm::create_as(space, title, ask, transcript, space_kind, user_id)?;
    store.append(hidden(RECIPE.into(), RECIPE, &serde_json::to_string(&Recipe::Meeting).map_err(|e| e.to_string())?))?;
    Ok(store)
}

/// Find the files, answer from them, check the answer, and then send or save it if asked to.
pub fn files(space: &Path, text: &str, root: &str, then: Option<Then>, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = start(space, text, &Recipe::Files { root: root.into(), then: then.clone() }, space_kind, user_id)?;
    let mut steps = vec![
        step("look", Role::Retriever, format!("Find the files that answer this request: {text}"), &[]),
        step("write", Role::Doc, format!("Answer this request from the files, and name the file each fact is from: {text}"), &["look".into()]),
        step("check", Role::Auditor, format!("Check the result for this request: {text}"), &["write".into()]),
    ];
    if let Some(then) = then {
        let (tool, target) = then.tool();
        let what = if tool == Tool::PostMessage { "Post the answer to" } else { "Save the answer as" };
        steps.push(TaskNode { irreversible: true, ..step("send", Role::Action, format!("{what} {target}, after your OK"), &["check".into()]) });
    }
    for s in steps {
        store.append(Event::Task(s))?;
    }
    Ok(store)
}

/// Multi-step team plan recipe on the unified board spine.
pub fn agents(space: &Path, text: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = start(space, text, &Recipe::Agents, space_kind, user_id)?;
    store.append(Event::Task(step("write", Role::Leader, format!("Break down and plan this request: {text}"), &[])))?;
    store.append(Event::Task(step("check", Role::Auditor, "Check that every step is clear, safe, and complete".into(), &["write".into()])))?;
    Ok(store)
}

/// Code fix (or plan-only) recipe on the unified board spine. Ends waiting for Apply.
pub fn code_fix(space: &Path, text: &str, code: &str, plan_only: bool, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = start(space, text, &Recipe::CodeFix { plan_only }, space_kind, user_id)?;
    if !code.trim().is_empty() {
        store.append(Event::Context(node("code".into(), ContextKind::Symbol, "you", code, 1)))?;
    }
    let ask = if plan_only {
        format!("Write a clear step-by-step fix plan without changing code. Request: {text}")
    } else {
        format!("Fix this code and return the changed code in full. Request: {text}")
    };
    store.append(Event::Task(step("write", Role::Coder, ask, &[])))?;
    if !code.trim().is_empty() {
        require(&mut store, "write", "code")?;
    }
    store.append(Event::Task(step("check", Role::Auditor, "Check that the fix or plan solves the request without breaking existing behavior".into(), &["write".into()])))?;
    Ok(store)
}

/// Document summary recipe on the unified board spine.
pub fn doc(space: &Path, text: &str, document: &str, space_kind: &str, user_id: &str) -> Result<BoardStore, String> {
    let mut store = start(space, text, &Recipe::Doc, space_kind, user_id)?;
    store.append(Event::Context(node("doc".into(), ContextKind::DocSection, "you", document, 1)))?;
    store.append(Event::Task(step("write", Role::Doc, format!("Summarize this document clearly. Request: {text}"), &[])))?;
    require(&mut store, "write", "doc")?;
    store.append(Event::Task(step("check", Role::Auditor, "Check that every claim in the summary comes from the document".into(), &["write".into()])))?;
    Ok(store)
}

/// One goal for several employees. Each one's agents do their part from their own notes; only the
/// finished parts are put together.
pub fn shared(org: &Path, text: &str, teams: Vec<Team>, user_id: &str) -> Result<BoardStore, String> {
    if !(2..=MAX_TEAMS).contains(&teams.len()) {
        return Err(format!("A shared goal needs 2 to {MAX_TEAMS} people"));
    }
    if teams.iter().enumerate().any(|(i, t)| teams[..i].iter().any(|o| o.user_id == t.user_id)) {
        return Err("Name each person once".into());
    }
    if teams.iter().any(|t| t.task.trim().is_empty() || t.task.chars().count() > 1_000) {
        return Err("Say what each person's agents should do, in up to 1000 characters".into());
    }
    let mut store = start(org, text, &Recipe::Shared { teams: teams.clone() }, "office", user_id)?;
    let ids: Vec<String> = (1..=teams.len()).map(|i| format!("team{i}")).collect();
    for (id, t) in ids.iter().zip(&teams) {
        let mut s = step(id, Role::Doc, format!("Do your part of the shared goal \"{text}\". Use your own notes. Your part, in at most 150 words: {}", t.task), &[]);
        s.owner.clone_from(&t.user_id);
        store.append(Event::Task(s))?;
    }
    for (id, role, goal, deps) in [
        ("write", Role::Doc, format!("Put the parts from each team together into one result, without working out new numbers, for this goal: {text}"), ids),
        ("check", Role::Auditor, format!("Check the result for this request: {text}"), vec!["write".to_string()]),
    ] {
        let mut s = step(id, role, goal, &deps);
        s.owner = user_id.into();
        store.append(Event::Task(s))?;
    }
    Ok(store)
}

pub fn teams(b: &Board) -> Vec<Team> {
    match of(b) {
        Some(Recipe::Shared { teams }) => teams,
        _ => Vec::new(),
    }
}

pub fn is_ready(b: &Board, user_id: &str) -> bool {
    b.contexts.contains_key(&format!("{READY}{user_id}"))
}

/// An employee hands their own agents what they need. Nobody else sees it.
pub fn give(store: &mut BoardStore, user_id: &str, material: &str) -> Result<(), String> {
    let n = teams(store.board()).iter().position(|t| t.user_id == user_id).ok_or("You have no part in this goal")? + 1;
    if is_ready(store.board(), user_id) {
        return Err("Your part is already handed over".into());
    }
    if tokens(material) > MAX_TOKENS {
        return Err(too_long());
    }
    if !material.trim().is_empty() {
        let id = format!("notes{n}");
        store.append(Event::Context(node(id.clone(), ContextKind::DocSection, &format!("{TEAM}{user_id}"), material, 1)))?;
        require(store, &format!("team{n}"), &id)?;
    }
    store.append(hidden(format!("{READY}{user_id}"), READY, "ready")).map(drop)
}

/// The finished parts are always read whole by the writer and the checker, or the goal says why not.
pub fn after_step(store: &mut BoardStore, step: &str, made: &str) -> Result<(), String> {
    if step.starts_with("team") && !teams(store.board()).is_empty() {
        require(store, "write", made)?;
        require(store, "check", made)?;
    }
    Ok(())
}

pub fn mark_posted(store: &mut BoardStore, channel: &str) -> Result<(), String> {
    store.append(hidden(POSTED.into(), POSTED, channel)).map(drop)
}

pub fn posted(b: &Board) -> Option<&str> {
    b.contexts.get(POSTED).map(|n| n.text.as_str())
}

/// How the team that writes the result feels about its last checks: agents only, never people.
/// It is replayed from the board, so nothing more is stored.
fn mood(b: &Board) -> Mood {
    let mut m = Mood::new(&[("care".into(), 0.3), ("calm".into(), 0.3)]);
    let mut reviews: Vec<&ContextNode> = b.contexts.values().filter(|n| n.kind == ContextKind::Review).collect();
    reviews.sort_by_key(|n| n.version);
    let mut refused = false;
    for r in reviews {
        let passed = !r.id.starts_with("review");
        m.decay();
        m.appraise(match (passed, refused) {
            (true, false) => MoodEvent::Praised,
            (true, true) => MoodEvent::RedoAccepted,
            (false, false) => MoodEvent::Rejected,
            (false, true) => MoodEvent::RedoFailed,
        });
        refused = !passed;
    }
    m
}

/// After a refused result, the shared goal's writer is told its mood. It shapes how the writer
/// works, never the verdict, and it stays on this computer.
pub fn after_refusal(store: &mut BoardStore) -> Result<(), String> {
    if teams(store.board()).is_empty() {
        return Ok(());
    }
    let m = mood(store.board());
    let n = store.board().contexts.values().filter(|n| n.kind == ContextKind::Mood).count() + 1;
    let id = format!("mood{n}");
    let text = format!("You are {}. Fix the one point that was refused and keep what was right.", m.describe());
    store.append(Event::Context(node(id.clone(), ContextKind::Mood, "mood", &text, 1)))?;
    require(store, "write", &id)
}

/// How the shared goal's agents work now, in words without feelings, for the page.
pub fn manner(b: &Board) -> &'static str {
    if mood(b).level("vigilance") >= 0.3 {
        "working extra carefully after a refused result"
    } else {
        "working normally"
    }
}

// ---------- what code can check ----------

/// The original, without the row numbers a picture's document was given.
fn source(b: &Board) -> String {
    let docs = b.contexts.values().filter(|n| n.kind == ContextKind::DocSection);
    let text = docs.map(|n| n.text.as_str()).collect::<Vec<_>>().join("\n");
    match of(b) {
        Some(Recipe::Picture { .. }) => text.lines().map(|l| l.split_once(": ").map_or("", |(_, t)| t)).collect::<Vec<_>>().join("\n"),
        _ => text,
    }
}

/// The numbers in a text; a percentage keeps its sign, as 30% is not 30.
fn numbers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(|c: char| c.is_ascii_digit()) {
        rest = &rest[start..];
        let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.' && c != ',').unwrap_or(rest.len());
        let n = rest[..end].replace(',', "").trim_matches('.').to_string();
        rest = &rest[end..];
        let unit = rest.trim_start();
        out.push(if unit.starts_with('%') || unit.starts_with("percent") || unit.starts_with("per cent") { n + "%" } else { n });
    }
    out
}

/// The first number in `text` that `source` doesn't have.
fn unknown_number(text: &str, source: &str) -> Option<String> {
    let known = numbers(source);
    numbers(text).into_iter().find(|n| !known.iter().any(|k| k == n || k.strip_suffix('%') == Some(n)))
}

/// One digit is not checked: it is usually a count or a list mark.
fn invented_number(text: &str, source: &str) -> Option<String> {
    let long: Vec<String> = numbers(text).into_iter().filter(|n| n.len() > 1).collect();
    unknown_number(&long.join(" "), source)
}

/// A report may add up or compare two numbers it was given.
fn with_sums(source: &str) -> String {
    let known: Vec<f64> = numbers(source).iter().filter_map(|n| n.parse().ok()).take(100).collect();
    let mut out = source.to_string();
    for (i, a) in known.iter().enumerate() {
        for b in &known[..i] {
            // Rounded, or 0.1 + 0.2 would not be 0.3.
            let [sum, gap] = [a + b, (a - b).abs()].map(|x| (x * 100.0).round() / 100.0);
            out.push_str(&format!(" {sum} {gap}"));
        }
    }
    out
}

/// Whether `text` holds these words. "4" is not in a text that only says 40.
fn says(text: &str, words: &str) -> bool {
    text.to_lowercase().contains(&words.trim().to_lowercase()) && unknown_number(words, text).is_none()
}

/// Everything a shared result may take its numbers from. A person without notes vouches for
/// what their own agent wrote.
fn team_source(b: &Board) -> String {
    let mut all = vec![source(b), b.goal.as_ref().map(|g| g.text.clone()).unwrap_or_default()];
    for (i, t) in teams(b).into_iter().enumerate() {
        if !b.contexts.contains_key(&format!("notes{}", i + 1)) {
            all.extend(output(b, &format!("team{}", i + 1)).map(|n| n.text.clone()));
        }
        all.push(t.task);
    }
    all.join("\n")
}

/// The label and value a document row holds: "March, 40" or "Sales in March were 40".
fn row_value(line: &str) -> Option<(String, f64)> {
    let number = |s: &str| {
        let s: String = s.trim().trim_matches(|c: char| "$€£₹%".contains(c)).chars().filter(|c| *c != ',').collect();
        s.parse::<f64>().ok().filter(|n| n.is_finite())
    };
    let cells: Vec<&str> = line.split([',', ';', '\t', '|', ':']).map(str::trim).filter(|c| !c.is_empty()).collect();
    let (label, value) = match cells.iter().skip(1).find_map(|c| number(c)) {
        Some(v) => (cells[0].to_string(), v),
        None => (line.trim().to_string(), line.split_whitespace().find_map(|w| number(w.trim_end_matches(['.', ','])))?),
    };
    Some((label.chars().take(60).collect(), value))
}

fn json_in(raw: &str) -> Option<Value> {
    let slice = raw.get(raw.find('{')?..=raw.rfind('}')?)?;
    serde_json::from_str(slice).ok()
}

/// The picture in a reply, with a chart's numbers read from the document by code.
pub fn visual(b: &Board) -> Result<Value, String> {
    let Some(Recipe::Picture { mode }) = of(b) else { return Err("not a picture".into()) };
    let raw = &output(b, "write").ok_or("There is no result to check")?.text;
    let mut v = match json_in(raw) {
        Some(v) => v,
        // A chart is read from the document, so it doesn't need the model's block.
        None if mode == "chart" => json!({ "kind": "chart" }),
        None => return Err("the json block is missing or broken".into()),
    };
    if v["kind"] != mode.as_str() {
        return Err(format!("the json must be a {mode}"));
    }
    let doc = source(b);
    let rows: Vec<&str> = doc.lines().collect();
    let has = |s: &str| says(&doc, s);
    let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();
    match mode.as_str() {
        "chart" => {
            let used: Vec<u64> = list("rows_used").iter().filter_map(Value::as_u64).collect();
            let all: Vec<(u64, Value)> = (1u64..).zip(&rows).filter_map(|(n, l)| row_value(l).map(|(label, value)| (n, json!({ "label": label, "value": value, "row": n })))).collect();
            // Without a usable choice of rows, every row is shown.
            let chosen = all.iter().filter(|(n, _)| used.contains(n)).count() >= 2;
            let (data, left_out): (Vec<_>, Vec<_>) = all.into_iter().partition(|(n, _)| !chosen || used.contains(n));
            let [data, left_out] = [data, left_out].map(|l| l.into_iter().map(|(_, v)| v).take(30).collect::<Vec<_>>());
            if data.len() < 2 {
                return Err("the document has fewer than two rows with a number".into());
            }
            v["data"] = json!(data);
            // Said on the page: a model may have forgotten a row.
            v["left_out"] = json!(left_out);
        }
        "table" => {
            let cells: Vec<String> = list("rows").iter().flat_map(|r| r["cells"].as_array().cloned().unwrap_or_default()).map(|c| c.as_str().map_or_else(|| c.to_string(), str::to_string)).collect();
            if cells.is_empty() {
                return Err("the table has no rows".into());
            }
            if let Some(c) = cells.iter().find(|c| !has(c)) {
                return Err(format!("\"{c}\" is not in the document"));
            }
        }
        "timeline" => {
            let events = list("events");
            if events.is_empty() {
                return Err("the timeline has no events".into());
            }
            if let Some(d) = events.iter().filter_map(|e| e["date"].as_str()).find(|d| *d != "not stated" && !has(d)) {
                return Err(format!("the date \"{d}\" is not in the document"));
            }
        }
        _ if list("steps").len() < 2 => return Err("the diagram needs at least two steps".into()),
        _ => {}
    }
    // Which row a part came from is found here; a model's own row numbers are often wrong.
    for key in ["rows", "events", "steps"] {
        for part in v.get_mut(key).and_then(Value::as_array_mut).into_iter().flatten().filter(|p| p.is_object()) {
            let words = |s: &str| s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_lowercase).collect::<Vec<_>>();
            let shared = |line: &str| -> usize {
                let line_words = words(line);
                let label = part["label"].as_str().map_or(0, |l| words(l).iter().filter(|w| line_words.contains(w)).count());
                let date = part["date"].as_str().is_some_and(|d| d != "not stated" && says(line, d));
                let cells = part["cells"].as_array().map_or(0, |c| c.iter().filter(|c| says(line, &c.as_str().map_or_else(|| c.to_string(), str::to_string))).count());
                label + cells + if date { 100 } else { 0 }
            };
            let best = rows.iter().enumerate().map(|(i, l)| (shared(l), std::cmp::Reverse(i))).max().filter(|(n, _)| *n > 0);
            part["row"] = json!(best.map(|(_, i)| i.0 + 1));
        }
    }
    if mode == "timeline" {
        let shown: Vec<u64> = v["events"].as_array().into_iter().flatten().filter_map(|e| e["row"].as_u64()).collect();
        let missing = (1u64..).zip(&rows).filter(|(n, l)| !shown.contains(n) && !numbers(l).is_empty());
        v["left_out"] = missing.map(|(n, l)| json!({ "label": l.chars().take(60).collect::<String>(), "row": n })).take(30).collect();
    }
    Ok(v)
}

/// The words before the json block, without the sentences about it.
pub fn summary(raw: &str) -> String {
    let words = match (raw.find("```"), raw.find('{')) {
        (Some(a), Some(b)) => &raw[..a.min(b)],
        (Some(a), None) | (None, Some(a)) => &raw[..a],
        _ => raw,
    };
    words.split_inclusive(['.', '\n']).filter(|s| !["json", "rows_used"].iter().any(|w| s.to_lowercase().contains(w))).collect::<String>().trim().to_string()
}

fn meeting_problem(notes: &str, transcript: &str) -> Option<String> {
    let lower = notes.to_lowercase();
    if let Some(part) = ["decisions:", "actions:"].iter().find(|p| !lower.contains(**p)) {
        return Some(format!("the \"{part}\" section is missing"));
    }
    if let Some(n) = invented_number(notes, transcript) {
        return Some(format!("{n} is not in the transcript"));
    }
    let said = transcript.to_lowercase();
    let actions = lower.split_once("actions:").map_or("", |(_, a)| a);
    let owners = actions.lines().filter_map(|l| l.trim().strip_prefix("- ")?.split_once(':')).map(|(o, _)| o.trim().to_string());
    owners.filter(|o| o != "not stated").find(|o| !o.split_whitespace().all(|w| said.contains(w.trim_matches(['(', ')', ',', '*'])))).map(|o| format!("the owner \"{o}\" is not in the transcript"))
}

/// The checks that need no model. `None`: nothing is wrong that code can see, so a model judges.
pub fn judge(b: &Board, r: &Recipe) -> Option<(bool, String)> {
    let Some(made) = output(b, "write").map(|n| n.text.as_str()) else { return Some((false, "There is no result to check".into())) };
    let refuse = |why: String| Some((false, why));
    match r {
        Recipe::Learn { minutes } => {
            let items = dispatch::parse_playlist(made, *minutes);
            let total: u32 = items.iter().map(|i| i.minutes).sum();
            if items.len() < 3 {
                return refuse("fewer than 3 lines look like: topic | minutes | search words".into());
            }
            if total * 2 < *minutes {
                return refuse(format!("only {total} of {minutes} minutes are planned"));
            }
            Some((true, format!("{} topics, {total} of {minutes} minutes", items.len())))
        }
        Recipe::Picture { .. } => match visual(b) {
            Err(why) => refuse(why),
            Ok(_) => invented_number(&summary(made), &source(b)).and_then(|n| refuse(format!("{n} is not in the document"))),
        },
        Recipe::Meeting => meeting_problem(made, &source(b)).and_then(refuse),
        Recipe::Files { .. } => {
            let asked = b.goal.as_ref().map(|g| g.text.as_str()).unwrap_or_default();
            invented_number(made, &with_sums(&format!("{}\n{asked}", source(b)))).and_then(|n| refuse(format!("{n} is not in the files that were read")))
        }
        Recipe::Shared { .. } => invented_number(made, &with_sums(&team_source(b))).and_then(|n| refuse(format!("{n} is not in anyone's notes. Leave it out"))),
        Recipe::Agents | Recipe::CodeFix { .. } | Recipe::Doc => None,
    }
}

/// Work that passed every fixed rule but that the checking model refused. The user may read it with
/// the refusal beside it: a strict checker also refuses right work.
pub fn refused_draft(b: &Board) -> Option<&str> {
    let r = of(b).filter(|r| matches!(r, Recipe::Picture { .. } | Recipe::Meeting))?;
    let failed = b.tasks.get("write")?.status == TaskStatus::Failed && b.contexts.values().any(|n| n.id.starts_with("review"));
    (failed && judge(b, &r).is_none()).then(|| output(b, "write").map(|n| n.text.as_str())).flatten()
}

// ---------- videos ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Video {
    pub id: String,
    pub title: String,
    pub channel: String,
    pub minutes: u32,
}

/// "PT1H2M3S" in whole minutes, rounded up.
fn iso_minutes(s: &str) -> Option<u32> {
    let mut seconds = 0u32;
    let mut n = String::new();
    for c in s.strip_prefix("PT")?.chars() {
        if c.is_ascii_digit() {
            n.push(c);
            continue;
        }
        let v: u32 = std::mem::take(&mut n).parse().ok()?;
        seconds = seconds.checked_add(v.checked_mul(match c {
            'H' => 3600,
            'M' => 60,
            'S' => 1,
            _ => return None,
        })?)?;
    }
    (seconds > 0).then(|| seconds.div_ceil(60))
}

fn plain_id(id: &str) -> bool {
    id.len() == 11 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The video ids in a search answer, best first.
pub fn ids_in(search: &Value) -> Vec<String> {
    let items = search["items"].as_array().into_iter().flatten();
    items.filter_map(|i| i["id"]["videoId"].as_str()).filter(|id| plain_id(id)).map(str::to_string).collect()
}

/// The videos in a details answer, in the order of `ids`.
pub fn videos_in(details: &Value, ids: &[String]) -> Vec<Video> {
    let short = |v: &Value| v.as_str().unwrap_or("").chars().take(120).collect::<String>();
    let mut found: Vec<Video> = details["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|i| {
            let id = i["id"].as_str().filter(|id| plain_id(id))?;
            let minutes = iso_minutes(i["contentDetails"]["duration"].as_str()?)?;
            Some(Video { id: id.into(), title: short(&i["snippet"]["title"]), channel: short(&i["snippet"]["channelTitle"]), minutes })
        })
        .collect();
    found.sort_by_key(|v| ids.iter().position(|i| *i == v.id));
    found
}

/// One video per topic, close to its planned length, never the same twice, inside the time.
/// A topic nothing was found for keeps a search link.
pub fn fit_videos(items: &[PlaylistItem], found: &[Vec<Video>], minutes: u32) -> Vec<Value> {
    let mut left = minutes;
    let mut taken: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let options = found.get(i).into_iter().flatten().filter(|v| (2..=45).contains(&v.minutes) && v.minutes <= left && !taken.contains(&v.id.as_str()));
        if let Some(v) = options.min_by_key(|v| v.minutes.abs_diff(item.minutes)) {
            left -= v.minutes;
            taken.push(&v.id);
            out.push(json!({ "topic": item.topic, "minutes": v.minutes, "title": v.title, "channel": v.channel, "url": format!("https://www.youtube.com/watch?v={}", v.id) }));
        } else if item.minutes <= left {
            left -= item.minutes;
            out.push(json!({ "topic": item.topic, "minutes": item.minutes, "url": item.url }));
        }
    }
    out
}

/// The plan's topics, for the video step and the page.
pub fn topics(b: &Board) -> Option<(Vec<PlaylistItem>, u32)> {
    let Some(Recipe::Learn { minutes }) = of(b) else { return None };
    Some((dispatch::parse_playlist(&output(b, "write")?.text, minutes), minutes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_videos_are_real_lengths_inside_the_time_and_never_twice() {
        assert_eq!((iso_minutes("PT1H2M3S"), iso_minutes("PT45S"), iso_minutes("P1D"), iso_minutes("PT0S")), (Some(63), Some(1), None, None));
        let ids = ids_in(&json!({ "items": [{ "id": { "videoId": "aaaaaaaaaaa" } }, { "id": { "videoId": "bad id/../x" } }, { "id": {} }] }));
        assert_eq!(ids, ["aaaaaaaaaaa"]);
        let details = json!({ "items": [{ "id": "aaaaaaaaaaa", "snippet": { "title": "T", "channelTitle": "C" }, "contentDetails": { "duration": "PT14M" } }] });
        let v = videos_in(&details, &ids);
        assert_eq!((v[0].minutes, v[0].channel.as_str()), (14, "C"));
        let items = dispatch::parse_playlist("A | 15 | a\nB | 15 | b\nC | 30 | c", 60);
        let long = Video { id: "bbbbbbbbbbb".into(), minutes: 300, ..v[0].clone() };
        let plan = fit_videos(&items, &[v.clone(), vec![v[0].clone(), long]], 40);
        assert_eq!(plan.len(), 2, "the last one no longer fits: {plan:?}");
        assert!(plan[0]["url"].as_str().unwrap().ends_with("watch?v=aaaaaaaaaaa"));
        assert!(plan[1]["url"].as_str().unwrap().contains("results?search_query"), "taken or too long, so a search link");
    }

    #[test]
    fn test_invented_owners_and_numbers_are_caught() {
        let said = "Ravi: we ship on 14 March. Mina will write the notes. Budget is 1,200.";
        let ok = "Summary: They ship.\nDecisions:\n- Ship on 14 March\nActions:\n- Mina: write the notes (not stated)\n- not stated: pay 1200 (not stated)";
        assert_eq!(meeting_problem(ok, said), None);
        assert!(meeting_problem(&ok.replace("Mina:", "John:"), said).unwrap().contains("john"));
        assert!(meeting_problem(&ok.replace("14", "15"), said).unwrap().contains("15"));
        assert!(meeting_problem("Summary: x\nDecisions:\n- y", said).unwrap().contains("actions"));
    }

    #[test]
    fn test_a_refused_result_changes_the_writers_mood_only_at_home() {
        use crate::maya::board::extract::extract;
        use crate::maya::board::Thinking;
        let dir = std::env::temp_dir().join(format!("maya_recipe_mood_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let team = |n: &str| Team { user_id: n.into(), name: n.into(), task: "a part".into() };
        let mut s = shared(&dir, "report", vec![team("u1"), team("u2")], "u1").unwrap();
        assert_eq!(manner(s.board()), "working normally");
        s.append(Event::Context(node("review1".into(), ContextKind::Review, "check", "Failed the check: no date", 1))).unwrap();
        after_refusal(&mut s).unwrap();
        assert_ne!(manner(s.board()), "working normally");
        let seen = |to: &Thinking| extract(s.board(), "write", to, 2_000).unwrap().nodes.iter().any(|n| n.text.contains("watchful"));
        assert!(seen(&Thinking::ThisComputer { model: "m".into() }));
        assert!(!seen(&Thinking::Online { provider: "p".into(), model: "m".into() }));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_one_persons_result_never_reaches_a_teammates_agent_and_numbers_come_from_notes() {
        use crate::maya::board::extract::extract;
        use crate::maya::board::{EdgeKind, Edge, Thinking};
        let dir = std::env::temp_dir().join(format!("maya_recipe_team_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let team = |n: &str| Team { user_id: n.into(), name: n.into(), task: "the quarter report".into() };
        let mut s = shared(&dir, "quarter report", vec![team("u1"), team("u2")], "u1").unwrap();
        give(&mut s, "u1", "The quarter report: 210 units, up from 180").unwrap();
        give(&mut s, "u2", "Two people joined").unwrap();
        let made = |s: &mut BoardStore, id: &str, text: &str| {
            s.append(Event::Context(node(format!("{id}.v1"), ContextKind::ToolOutput, id, text, 1))).unwrap();
            s.append(Event::Edge(Edge { kind: EdgeKind::ProducedBy, from: format!("{id}.v1"), to: id.into() })).unwrap();
        };
        made(&mut s, "team1", "The quarter report for your part: 210 units");
        let here = Thinking::ThisComputer { model: "m".into() };
        let v = extract(s.board(), "team2", &here, 2_000).unwrap();
        assert_eq!(v.nodes.iter().map(|n| n.text.as_str()).collect::<Vec<_>>(), ["Two people joined"]);
        made(&mut s, "write", "210 units, a 30% increase");
        let verdict = judge(s.board(), &of(s.board()).unwrap());
        assert!(matches!(&verdict, Some((false, why)) if why.contains("30%")), "{verdict:?}");
        assert!(invented_number("up by 30 units", &with_sums(&team_source(s.board()))).is_none(), "210 - 180");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_picture_names_the_rows_it_left_out_and_points_at_the_right_ones() {
        let dir = std::env::temp_dir().join(format!("maya_recipe_rows_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let show = |mode: &str, doc: &str, reply: &str| {
            let mut s = picture(&dir, "show it", mode, doc, "office", "u1").unwrap();
            assert!(!s.board().tasks["write"].goal.contains("[2,3,4]"), "an example with real row numbers gets copied");
            s.append(Event::Context(node("write.v1".into(), ContextKind::ToolOutput, "write", reply, 1))).unwrap();
            s.append(Event::Edge(crate::maya::board::Edge { kind: crate::maya::board::EdgeKind::ProducedBy, from: "write.v1".into(), to: "write".into() })).unwrap();
            visual(s.board()).unwrap()
        };
        let v = show("chart", "month,sales\nMay,40\nJune,55\nJuly,60", r#"{"kind":"chart","rows_used":[2,3]}"#);
        assert_eq!(v["left_out"], json!([{ "label": "July", "value": 60.0, "row": 4 }]));
        let all = show("chart", "month,sales\nMay,40\nJune,55", "No block at all.");
        assert_eq!((all["data"].as_array().unwrap().len(), &all["left_out"]), (2, &json!([])));
        let v = show("timeline", "Plan.\nDesign ends 3 May.\nTests start 13 May.\nLaunch 24 May.", r#"{"kind":"timeline","events":[{"label":"Tests","date":"13 May","row":1},{"label":"Design","date":"3 May","row":9}]}"#);
        assert_eq!((&v["events"][0]["row"], &v["events"][1]["row"]), (&json!(3), &json!(2)));
        assert_eq!(v["left_out"], json!([{ "label": "Launch 24 May.", "row": 4 }]));
        let v = show("flow", "Order arrives.\nPack the box.", r#"{"kind":"flow","steps":[{"id":"a","label":"Pack box","row":1},{"id":"b","label":"Celebrate","row":1}]}"#);
        assert_eq!((&v["steps"][0]["row"], &v["steps"][1]["row"]), (&json!(2), &Value::Null));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_row_gives_its_label_and_number() {
        assert_eq!(row_value("March, $1.5, 9"), Some(("March".into(), 1.5)));
        assert_eq!(row_value("Sales in March were 40."), Some(("Sales in March were 40.".into(), 40.0)));
        assert_eq!(row_value("month,sales"), None);
        assert_eq!(summary("It grew by 3.5 points.\n\nRows_used: [1, 2]\nHere's a JSON block with the data:\n```json\n{}"), "It grew by 3.5 points.");
        assert!(invented_number("up 30%", "30 units").is_some() && invented_number("up 30 %", "30 percent more").is_none());
        assert_eq!(summary("It grew.\n```json\n{\"a\":1}\n```"), "It grew.");
        assert_eq!(json_in("} {"), None);
    }

    #[test]
    fn test_job_recipes_end_in_auditor_check() {
        let dir = std::env::temp_dir().join(format!("maya_job_recipes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let a = agents(&dir, "plan the launch", "personal", "u1").unwrap();
        assert_eq!(of(a.board()), Some(Recipe::Agents));
        assert_eq!(a.board().tasks["check"].role, Some(Role::Auditor));
        let c = code_fix(&dir, "fix divide by zero", "fn f(a: i32, b: i32) -> i32 { a / b }", false, "personal", "u1").unwrap();
        assert_eq!(of(c.board()), Some(Recipe::CodeFix { plan_only: false }));
        assert_eq!(c.board().tasks["check"].role, Some(Role::Auditor));
        let p = code_fix(&dir, "plan fix", "fn f() {}", true, "office", "u1").unwrap();
        assert_eq!(of(p.board()), Some(Recipe::CodeFix { plan_only: true }));
        let d = doc(&dir, "summarize report", "Q4 sales grew 10%.", "office", "u1").unwrap();
        assert_eq!(of(d.board()), Some(Recipe::Doc));
        assert_eq!(d.board().tasks["check"].role, Some(Role::Auditor));
        let _ = std::fs::remove_dir_all(dir);
    }
}

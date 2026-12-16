//! Code team: coders write code, the Inspector reports bugs, the Leader demands fixes, checks the
//! user's intent and appreciates good, innovative work. Every outcome moves the leaderboard.
//!
//! Per coder (best-ranked first):
//! 1. Write a Python solution (low-ranked coders get Leader coaching in their prompt).
//! 2. Inspector lists bugs; a real syntax check (parse only, never executed) adds syntax errors.
//! 3. Bugs → Leader angry and disappointed → coder fixes → re-inspect (up to `max_fix_rounds`).
//! 4. Leader checks the code does what the user asked (missed intent ranks the coder down hard).
//! 5. Bug-free and on-intent: the Leader judges innovation and appreciates the work.
//!
//! The best result wins: bug-free and on-intent first, then innovative, then higher rank.

use crate::maya::graph1::mood::{Mood, MoodEvent};
use crate::maya::graph1::reputation::{Leaderboard, WorkEvent};
use crate::maya::graph1::roles::{auditor_card, follower_card, leader_card};
use crate::maya::graph1::Agent;

#[derive(Clone, Debug)]
pub struct CodeTeamOptions {
    pub coders: usize,
    pub max_fix_rounds: usize,
    /// Moods described in prompts.
    pub emotion_on: bool,
    /// Moods applied as Shree steering (needs a profile on the agent).
    pub steering_on: bool,
}

impl Default for CodeTeamOptions {
    fn default() -> Self {
        Self { coders: 2, max_fix_rounds: 2, emotion_on: true, steering_on: false }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoderOutcome {
    pub name: String,
    pub code: String,
    pub open_bugs: Vec<String>,
    pub intent_ok: bool,
    pub innovative: bool,
    pub fix_rounds: usize,
}

impl CoderOutcome {
    fn good(&self) -> bool {
        self.open_bugs.is_empty() && self.intent_ok
    }
}

#[derive(Clone, Debug)]
pub struct CodeTeamResult {
    pub trace: Vec<String>,
    pub outcomes: Vec<CoderOutcome>,
    /// Index into `outcomes` of the chosen solution.
    pub best: Option<usize>,
}

/// Code inside the first fenced block (any language tag), else the whole reply.
pub fn extract_code(reply: &str) -> String {
    let Some(start) = reply.find("```") else {
        return reply.trim().to_string();
    };
    let after = &reply[start + 3..];
    let body = after.split_once('\n').map_or("", |(_, rest)| rest);
    body.split("```").next().unwrap_or(body).trim_end().to_string()
}

/// Bug lines from an Inspector reply: lines that start with "BUG" (after list markers).
pub fn parse_bugs(reply: &str) -> Vec<String> {
    reply
        .lines()
        .map(|l| l.trim().trim_start_matches(|c: char| c == '-' || c == '*' || c == '.' || c.is_ascii_digit()).trim())
        .filter_map(|l| {
            let upper = l.to_ascii_uppercase();
            upper.starts_with("BUG").then(|| {
                l.split_once([':', '-']).map_or(l, |(_, rest)| rest).trim().to_string()
            })
        })
        .filter(|b| !b.is_empty())
        .take(3)
        .collect()
}

fn yes(reply: &str) -> bool {
    reply.trim().trim_start_matches(|c: char| !c.is_alphabetic()).to_ascii_uppercase().starts_with("YES")
}

const LEADER_SYS: &str = "You are the Leader of a small software team. You care about the user's request and about your team doing excellent work.";
const INSPECTOR_SYS: &str = "You are the Inspector of a software team. You read code line by line and report only real bugs.";

fn coder_sys(name: &str, coaching: Option<&str>, mood: &str) -> String {
    let mut s = format!("You are {name}, a careful Python developer on a small team.");
    if let Some(c) = coaching {
        s.push('\n');
        s.push_str(c);
    }
    if !mood.is_empty() {
        s.push_str(&format!("\nYour current mood: {mood}."));
    }
    s
}

fn with_mood(base: &str, mood: &str) -> String {
    if mood.is_empty() {
        base.to_string()
    } else {
        format!("{base}\nYour current mood: {mood}.")
    }
}

fn fenced(code: &str) -> String {
    format!("```python\n{code}\n```")
}

/// Runs the team on one request. `syntax_check(code)` returns a syntax error message, if any.
pub fn run_code_team(
    agent: &mut dyn Agent,
    task: &str,
    opts: &CodeTeamOptions,
    board: &mut Leaderboard,
    syntax_check: &dyn Fn(&str) -> Option<String>,
) -> Result<CodeTeamResult, String> {
    let result = run_inner(agent, task, opts, board, syntax_check);
    agent.set_persona(&[])?;
    result
}

#[allow(clippy::too_many_lines)]
fn run_inner(
    agent: &mut dyn Agent,
    task: &str,
    opts: &CodeTeamOptions,
    board: &mut Leaderboard,
    syntax_check: &dyn Fn(&str) -> Option<String>,
) -> Result<CodeTeamResult, String> {
    let steer = |m: &Mood| if opts.steering_on { m.steer() } else { Vec::new() };
    let words = |m: &Mood| if opts.emotion_on { m.describe() } else { String::new() };
    let mut trace = Vec::new();
    let mut leader_mood = Mood::new(&leader_card().persona.steer);
    let inspector_mood = Mood::new(&auditor_card().persona.steer);

    let names: Vec<String> = (1..=opts.coders.max(1)).map(|i| format!("coder-{i}")).collect();
    for n in &names {
        board.register(n);
    }
    let among: Vec<&str> = names.iter().map(String::as_str).collect();
    // Best-ranked coders go first.
    let mut order = names.clone();
    order.sort_by(|a, b| board.points(b).total_cmp(&board.points(a)).then(a.cmp(b)));
    trace.push(format!(
        "[RANKS] {}",
        order.iter().map(|n| format!("{n} {:+.0}", board.points(n))).collect::<Vec<_>>().join(", ")
    ));

    let mut outcomes = Vec::new();
    for name in &order {
        let mut mood = Mood::new(&follower_card().persona.steer);
        let coaching = board.coaching(name, &among, task);
        if let Some(c) = &coaching {
            // Induce the low-ranked coder to work more carefully: coaching + watchful mood.
            mood.appraise(MoodEvent::Rejected);
            trace.push(format!("[COACHING -> {name}] {c}"));
        }
        agent.set_persona(&steer(&mood))?;
        let reply = agent.complete(
            &coder_sys(name, coaching.as_deref(), &words(&mood)),
            &format!(
                "Write Python code for this request: {task}\n\
                 Return one complete ```python code block, then one sentence on your approach."
            ),
            320,
        )?;
        let mut code = extract_code(&reply);
        trace.push(format!("[CODE {name}]\n{}", fenced(&code)));

        let mut open_bugs: Vec<String> = Vec::new();
        let mut rounds = 0;
        loop {
            agent.set_persona(&steer(&inspector_mood))?;
            let inspection = agent.complete(
                &with_mood(INSPECTOR_SYS, &words(&inspector_mood)),
                &format!(
                    "Request: {task}\n\n{}\n\nList real bugs only, one per line, each starting with 'BUG:'. \
                     If there are none, reply exactly: NO BUGS",
                    fenced(&code)
                ),
                160,
            )?;
            let mut bugs = parse_bugs(&inspection);
            if let Some(err) = syntax_check(&code) {
                bugs.insert(0, format!("syntax error: {err}"));
            }
            let fixed = open_bugs.len().saturating_sub(bugs.len());
            if rounds > 0 && fixed > 0 {
                for _ in 0..fixed {
                    board.record(name, WorkEvent::BugFixed);
                }
                trace.push(format!("[INSPECTOR -> {name}] {fixed} bug(s) fixed"));
            }
            open_bugs = bugs;
            if open_bugs.is_empty() {
                trace.push(format!("[INSPECTOR -> {name}] NO BUGS"));
                break;
            }
            for b in &open_bugs {
                board.record(name, WorkEvent::BugReported);
                trace.push(format!("[INSPECTOR -> {name}] BUG: {b}"));
            }
            if rounds >= opts.max_fix_rounds {
                break;
            }
            rounds += 1;
            leader_mood.appraise(MoodEvent::GaveRejection);
            mood.appraise(MoodEvent::Rejected);
            let bug_list = open_bugs.iter().map(|b| format!("- {b}")).collect::<Vec<_>>().join("\n");
            agent.set_persona(&steer(&leader_mood))?;
            let said = agent.complete(
                &with_mood(LEADER_SYS, &words(&leader_mood)),
                &format!(
                    "The Inspector found bugs in {name}'s code for the request '{task}':\n{bug_list}\n\n\
                     You are angry and deeply disappointed. Write two or three sentences to {name}: show strong \
                     frustration with the work (never insult the person), name the bugs, and order a fix now."
                ),
                96,
            )?;
            trace.push(format!("[LEADER -> {name} | ANGER + DISAPPOINTMENT] {}", said.trim()));
            agent.set_persona(&steer(&mood))?;
            let fix = agent.complete(
                &coder_sys(name, coaching.as_deref(), &words(&mood)),
                &format!(
                    "Request: {task}\n\nThe Inspector found these bugs:\n{bug_list}\n\nYour Leader says: \"{}\"\n\n\
                     Your code:\n{}\n\nFix every bug. Return the complete corrected ```python code block.",
                    said.trim(),
                    fenced(&code)
                ),
                320,
            )?;
            code = extract_code(&fix);
            trace.push(format!("[FIX {name} | round {rounds}]\n{}", fenced(&code)));
        }

        agent.set_persona(&steer(&leader_mood))?;
        let intent_ok = yes(&agent.complete(
            &with_mood(LEADER_SYS, &words(&leader_mood)),
            &format!(
                "User request: {task}\n\nCode:\n{}\n\nDoes this code do what the user asked? Reply YES or NO only.",
                fenced(&code)
            ),
            3,
        )?);
        let mut innovative = false;
        if !intent_ok {
            board.record(name, WorkEvent::MissedIntent);
            leader_mood.appraise(MoodEvent::GaveRejection);
            agent.set_persona(&steer(&leader_mood))?;
            let said = agent.complete(
                &with_mood(LEADER_SYS, &words(&leader_mood)),
                &format!(
                    "{name}'s code does not do what the user asked: '{task}'.\n\n{}\n\nYou are angry and deeply \
                     disappointed. Write two or three sentences to {name}: show strong frustration (never insult the \
                     person), say exactly what the user wanted, and demand they deliver that.",
                    fenced(&code)
                ),
                96,
            )?;
            trace.push(format!("[LEADER -> {name} | MISSED USER INTENT] {}", said.trim()));
        } else if open_bugs.is_empty() {
            innovative = yes(&agent.complete(
                &with_mood(LEADER_SYS, &words(&leader_mood)),
                &format!(
                    "User request: {task}\n\nCode:\n{}\n\nIs this solution clean and notably clever or innovative \
                     compared with a plain, straightforward solution? Reply YES or NO only.",
                    fenced(&code)
                ),
                3,
            )?);
            let (event, tag, ask) = if innovative {
                (
                    WorkEvent::Innovative,
                    "APPRECIATION: INNOVATIVE",
                    format!(
                        "{name} wrote clean, bug-free and innovative code for '{task}':\n{}\n\n\
                         Write two sentences of warm, specific appreciation to {name} that name what is clever about it.",
                        fenced(&code)
                    ),
                )
            } else {
                (
                    WorkEvent::Accepted,
                    "ACCEPTED",
                    format!(
                        "{name} delivered correct, bug-free code for '{task}'. Write one sentence thanking {name} \
                         and naming one thing that would make it even better."
                    ),
                )
            };
            board.record(name, event);
            if innovative {
                board.record(name, WorkEvent::Praised);
                leader_mood.appraise(MoodEvent::GavePraise);
                mood.appraise(MoodEvent::Praised);
            }
            agent.set_persona(&steer(&leader_mood))?;
            let said = agent.complete(&with_mood(LEADER_SYS, &words(&leader_mood)), &ask, 96)?;
            trace.push(format!("[LEADER -> {name} | {tag}] {}", said.trim()));
        } else {
            board.record(name, WorkEvent::RedoFailed);
            trace.push(format!("[LEADER -> {name} | STILL BUGGY] {} open bug(s) after {rounds} fix round(s)", open_bugs.len()));
        }
        trace.push(format!("[MOOD {name}] {} | [MOOD leader] {}", mood.levels_text(), leader_mood.levels_text()));
        leader_mood.decay();
        board.finish_task(name);
        outcomes.push(CoderOutcome { name: name.clone(), code, open_bugs, intent_ok, innovative, fix_rounds: rounds });
    }

    let best = (0..outcomes.len()).max_by(|&a, &b| {
        let (oa, ob) = (&outcomes[a], &outcomes[b]);
        oa.good()
            .cmp(&ob.good())
            .then(oa.innovative.cmp(&ob.innovative))
            .then(board.points(&oa.name).total_cmp(&board.points(&ob.name)))
            .then(b.cmp(&a))
    });
    trace.push(format!("[LEADERBOARD]\n{}", board.table()));
    Ok(CodeTeamResult { trace, outcomes, best })
}

/// Syntax check with a local Python interpreter: parses the code with `ast.parse` and never runs
/// it. Returns `None` when the code parses, or when no interpreter is available.
pub fn python_syntax_check(python: &std::path::Path, code: &str) -> Option<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(python)
        .args(["-I", "-c", "import ast,sys; ast.parse(sys.stdin.read())"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(code.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    if out.status.success() {
        return None;
    }
    let err = String::from_utf8_lossy(&out.stderr);
    err.lines().rev().find(|l| !l.trim().is_empty()).map(|l| l.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    fn opts(coders: usize) -> CodeTeamOptions {
        CodeTeamOptions { coders, max_fix_rounds: 1, emotion_on: true, steering_on: false }
    }

    fn syntax(code: &str) -> Option<String> {
        code.contains("x +\n").then(|| "invalid syntax".to_string()).or_else(|| code.ends_with("x +").then(|| "invalid syntax".to_string()))
    }

    #[test]
    fn test_extract_and_parse_helpers() {
        assert_eq!(extract_code("Here:\n```python\ndef f():\n    return 1\n```\nDone."), "def f():\n    return 1");
        assert_eq!(extract_code("def g(): pass"), "def g(): pass");
        assert_eq!(parse_bugs("1. BUG: off by one\n- bug: crashes on []\nnote\nNO BUGS"), ["off by one", "crashes on []"]);
        assert!(parse_bugs("NO BUGS").is_empty());
        assert!(yes(" Yes.") && !yes("NO"));
    }

    #[test]
    fn test_bug_fix_then_innovative_appreciation() {
        let mut fake = FakeAgent::new(vec![
            "```python\ndef inc(x): return x +\n```", // coder writes buggy code
            "BUG: missing right operand",              // inspector
            "I am really disappointed, fix it now.",   // leader anger
            "```python\ndef inc(x): return x + 1\n```", // fix
            "NO BUGS",                                  // re-inspect
            "YES",                                      // intent
            "YES",                                      // innovative
            "Brilliant, clean work!",                   // appreciation
        ]);
        let mut board = Leaderboard::default();
        let res = run_code_team(&mut fake, "increment a number", &opts(1), &mut board, &syntax).expect("run");
        let trace = res.trace.join("\n");
        assert!(trace.contains("BUG: syntax error: invalid syntax"), "{trace}");
        assert!(trace.contains("BUG: missing right operand"), "{trace}");
        assert!(trace.contains("ANGER + DISAPPOINTMENT"), "{trace}");
        assert!(trace.contains("2 bug(s) fixed"), "{trace}");
        assert!(trace.contains("APPRECIATION: INNOVATIVE"), "{trace}");
        let best = &res.outcomes[res.best.expect("best")];
        assert_eq!(best.code, "def inc(x): return x + 1");
        assert!(best.open_bugs.is_empty() && best.innovative);
        // −2 (two bugs) +2 (both fixed) +2 innovative +2 praised.
        assert_eq!(board.points("coder-1"), 4.0);
        // The fix prompt carries the bug list and the leader's words.
        assert!(fake.seen_prompts[3].1.contains("missing right operand") && fake.seen_prompts[3].1.contains("really disappointed"));
    }

    #[test]
    fn test_missed_intent_ranks_lower_and_gets_coaching_next_time() {
        let mut board = Leaderboard::default();
        let mut fake = FakeAgent::new(vec![
            // coder-1: clean, on intent, not innovative
            "```python\ndef rev(s): return s[::-1]\n```", "NO BUGS", "YES", "NO", "Thanks, solid.",
            // coder-2: clean but misses intent
            "```python\ndef rev(s): return s.upper()\n```", "NO BUGS", "NO", "This is not what the user asked for!",
        ]);
        let res = run_code_team(&mut fake, "reverse a string", &opts(2), &mut board, &|_| None).expect("run");
        assert_eq!(res.outcomes[res.best.expect("best")].name, "coder-1");
        assert!(res.trace.join("\n").contains("MISSED USER INTENT"));
        assert!(board.points("coder-1") > board.points("coder-2"));

        // Next request: the higher-ranked coder goes first; the lower-ranked one is coached.
        let mut fake2 = FakeAgent::new(vec![
            "```python\ndef add(a, b): return a + b\n```", "NO BUGS", "YES", "NO", "Thanks.",
            "```python\ndef add(a, b): return a + b\n```", "NO BUGS", "YES", "NO", "Better, thanks.",
        ]);
        let res2 = run_code_team(&mut fake2, "add two numbers", &opts(2), &mut board, &|_| None).expect("run 2");
        assert!(res2.trace[0].starts_with("[RANKS] coder-1"), "{}", res2.trace[0]);
        let coached = fake2
            .seen_prompts
            .iter()
            .any(|(sys, _)| sys.contains("You are coder-2") && sys.contains("Coaching from your Leader") && sys.contains("missed the user's intent"));
        assert!(coached, "coder-2 must receive coaching");
        assert!(res2.trace.iter().any(|l| l.starts_with("[COACHING -> coder-2]")));
    }
}

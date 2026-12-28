//! Code team: coders write code, the Inspector reports bugs, the Leader demands fixes, checks the
//! user's intent and appreciates good, innovative work. Every outcome moves the leaderboard.
//!
//! Per coder (best-ranked first):
//! 1. Write a Python solution (low-ranked coders get Leader coaching in their prompt).
//! 2. Inspector lists bugs; a real syntax check (parse only, never executed) adds syntax errors.
//!    Bug court: the Leader (mood-neutral) confirms or dismisses each Inspector report. Only
//!    confirmed bugs count against the coder; the Inspector is ranked +1 / −1 per confirmed /
//!    false report, so a hallucinating Inspector loses standing.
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
    /// Language the team writes, e.g. "Python" or "JavaScript". Tests run only for Python.
    pub language: &'static str,
}

impl Default for CodeTeamOptions {
    fn default() -> Self {
        Self { coders: 2, max_fix_rounds: 2, emotion_on: true, steering_on: false, language: "Python" }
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

/// One Inspector bug report, optionally with a reproducing test.
#[derive(Clone, Debug, PartialEq)]
pub struct BugReport {
    pub desc: String,
    /// A Python call expression, e.g. `is_palindrome('A man')`.
    pub call: Option<String>,
    /// The value the call should return, as a Python literal.
    pub expected: Option<String>,
}

/// Bug lines from an Inspector reply: lines that start with "BUG" (after list markers), with
/// optional `| CALL: ... | EXPECTED: ...` parts.
pub fn parse_bug_reports(reply: &str) -> Vec<BugReport> {
    reply
        .lines()
        .map(|l| l.trim().trim_start_matches(|c: char| c == '-' || c == '*' || c == '.' || c.is_ascii_digit()).trim())
        .filter(|l| l.to_ascii_uppercase().starts_with("BUG"))
        .filter_map(|l| {
            let mut parts = l.split('|').map(str::trim);
            let head = parts.next()?;
            let desc = head.split_once([':', '-']).map_or(head, |(_, rest)| rest).trim().to_string();
            let (mut call, mut expected) = (None, None);
            for part in parts {
                let upper = part.to_ascii_uppercase();
                let value = part.split_once(':').map(|(_, v)| v.trim().trim_matches('`').to_string());
                if upper.starts_with("CALL") {
                    call = value.filter(|v| !v.is_empty());
                } else if upper.starts_with("EXPECTED") {
                    expected = value.filter(|v| !v.is_empty());
                }
            }
            (!desc.is_empty()).then_some(BugReport { desc, call, expected })
        })
        .take(3)
        .collect()
}

/// Result of running one Inspector test against the coder's code.
#[derive(Clone, Debug, PartialEq)]
pub enum TestOutcome {
    /// The call returned the expected value: the reported bug does not reproduce.
    Passed { actual: String },
    /// The call returned something else: the bug is real.
    Failed { actual: String },
    /// The coder's code raised an exception for the call: the bug is real.
    Crashed { error: String },
    /// The test could not run (sandbox block, timeout, bad test): no evidence either way.
    Inconclusive { reason: String },
}

/// What the team can check mechanically. `run` returns `None` when test running is off.
pub trait CodeChecks {
    fn syntax(&self, code: &str) -> Option<String>;
    fn run(&self, code: &str, call: &str, expected: &str) -> Option<TestOutcome>;
}

/// No mechanical checks (the Leader's bug court decides alone).
pub struct NoChecks;

impl CodeChecks for NoChecks {
    fn syntax(&self, _code: &str) -> Option<String> {
        None
    }
    fn run(&self, _code: &str, _call: &str, _expected: &str) -> Option<TestOutcome> {
        None
    }
}

fn yes(reply: &str) -> bool {
    reply.trim().trim_start_matches(|c: char| !c.is_alphabetic()).to_ascii_uppercase().starts_with("YES")
}

const LEADER_SYS: &str = "You are the Leader of a small software team. You care about the user's request and about your team doing excellent work.";
const INSPECTOR_SYS: &str = "You are the Inspector of a software team. You read code line by line and report only real bugs.";

fn coder_sys(name: &str, coaching: Option<&str>, mood: &str, language: &str) -> String {
    let mut s = format!("You are {name}, a careful {language} developer on a small team.");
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

/// Runs the team on one request with the given mechanical checks.
pub fn run_code_team(
    agent: &mut dyn Agent,
    task: &str,
    opts: &CodeTeamOptions,
    board: &mut Leaderboard,
    checks: &dyn CodeChecks,
) -> Result<CodeTeamResult, String> {
    let result = run_inner(agent, task, opts, board, checks);
    agent.set_persona(&[])?;
    result
}

#[allow(clippy::too_many_lines)]
fn run_inner(
    agent: &mut dyn Agent,
    task: &str,
    opts: &CodeTeamOptions,
    board: &mut Leaderboard,
    checks: &dyn CodeChecks,
) -> Result<CodeTeamResult, String> {
    let tests_on = checks.run("", "None", "None").is_some();
    let steer = |m: &Mood| if opts.steering_on { m.steer() } else { Vec::new() };
    let words = |m: &Mood| if opts.emotion_on { m.describe() } else { String::new() };
    let lang = opts.language;
    let tag = lang.to_ascii_lowercase();
    let fenced = |code: &str| format!("```{tag}\n{code}\n```");
    let mut trace = Vec::new();
    let mut leader_mood = Mood::new(&leader_card().persona.steer);
    let inspector_mood = Mood::new(&auditor_card().persona.steer);

    let names: Vec<String> = (1..=opts.coders.max(1)).map(|i| format!("coder-{i}")).collect();
    for n in &names {
        board.register(n);
    }
    board.register("inspector");
    let among: Vec<&str> = names.iter().map(String::as_str).collect();
    // The Inspector is ranked against the whole team, so a hallucinating Inspector gets coached too.
    let mut team: Vec<&str> = among.clone();
    team.push("inspector");
    let inspector_coaching = board.coaching("inspector", &team, task);
    if let Some(c) = &inspector_coaching {
        trace.push(format!("[COACHING -> inspector] {c}"));
    }
    let inspector_sys = match &inspector_coaching {
        Some(c) => format!("{INSPECTOR_SYS}\n{c}"),
        None => INSPECTOR_SYS.to_string(),
    };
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
            &coder_sys(name, coaching.as_deref(), &words(&mood), lang),
            &format!(
                "Write {lang} code for this request: {task}\n\
                 Return one complete ```{tag} code block, then one sentence on your approach."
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
                &with_mood(&inspector_sys, &words(&inspector_mood)),
                &if tests_on {
                    format!(
                        "Request: {task}\n\n{}\n\nList real bugs only, one per line, in exactly this form:\n\
                         BUG: <what is wrong> | CALL: <one Python call that shows it> | EXPECTED: <the correct return value>\n\
                         Every bug needs a CALL and EXPECTED value; they will be run. If there are none, reply exactly: NO BUGS",
                        fenced(&code)
                    )
                } else {
                    format!(
                        "Request: {task}\n\n{}\n\nList real bugs only, one per line, each starting with 'BUG:'. \
                         If there are none, reply exactly: NO BUGS",
                        fenced(&code)
                    )
                },
                200,
            )?;
            // Bug court: each report must be confirmed before it counts. Live on OLMoE the Inspector
            // reported "use a regular expression instead of re.sub" against correct code, and a
            // read-only Leader court rubber-stamped every report. With tests on, evidence decides:
            // the Inspector's CALL must return something other than EXPECTED (or crash).
            let mut bugs = Vec::new();
            for report in parse_bug_reports(&inspection) {
                if tests_on {
                    let verdict = match (&report.call, &report.expected) {
                        (Some(call), Some(exp)) => match checks.run(&code, call, exp) {
                            Some(TestOutcome::Failed { actual }) => Ok(format!("{call} returned {actual}, expected {exp}")),
                            Some(TestOutcome::Crashed { error }) => Ok(format!("{call} crashed: {error}")),
                            Some(TestOutcome::Passed { actual }) => Err(format!("{call} already returns {actual}")),
                            Some(TestOutcome::Inconclusive { reason }) => Err(format!("test could not run: {reason}")),
                            None => Err("tests unavailable".to_string()),
                        },
                        _ => Err("no reproducing CALL/EXPECTED given".to_string()),
                    };
                    match verdict {
                        Ok(evidence) => {
                            board.record("inspector", WorkEvent::BugConfirmed);
                            trace.push(format!("[TEST -> {name} | CONFIRMED] {evidence}"));
                            bugs.push(format!("{} (evidence: {evidence})", report.desc));
                        }
                        Err(why) => {
                            board.record("inspector", WorkEvent::FalseAlarm);
                            trace.push(format!("[TEST -> inspector | DISMISSED] {} ({why})", report.desc));
                        }
                    }
                    continue;
                }
                let report = report.desc;
                let real = yes(&agent.complete(
                    LEADER_SYS,
                    &format!(
                        "User request: {task}\n\nCode:\n{}\n\nThe Inspector reports this bug: {report}\n\n\
                         Is it a real bug, meaning the code gives a wrong result or crashes for an input the user's \
                         request covers? Answer NO if the report is a style preference, asks for something the user \
                         did not request, or is wrong about the code. Reply YES or NO only.",
                        fenced(&code)
                    ),
                    3,
                )?);
                if real {
                    board.record("inspector", WorkEvent::BugConfirmed);
                    bugs.push(report);
                } else {
                    board.record("inspector", WorkEvent::FalseAlarm);
                    trace.push(format!("[LEADER -> inspector | DISMISSED] not a real bug: {report}"));
                }
            }
            if let Some(err) = checks.syntax(&code) {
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
                150,
            )?;
            trace.push(format!("[LEADER -> {name} | ANGER + DISAPPOINTMENT] {}", said.trim()));
            agent.set_persona(&steer(&mood))?;
            let fix = agent.complete(
                &coder_sys(name, coaching.as_deref(), &words(&mood), lang),
                &format!(
                    "Request: {task}\n\nThe Inspector found these bugs:\n{bug_list}\n\nYour Leader says: \"{}\"\n\n\
                     Your code:\n{}\n\nFix every bug. Return the complete corrected ```{tag} code block.",
                    said.trim(),
                    fenced(&code)
                ),
                320,
            )?;
            code = extract_code(&fix);
            trace.push(format!("[FIX {name} | round {rounds}]\n{}", fenced(&code)));
        }

        agent.set_persona(&steer(&leader_mood))?;
        // Judgments are mood-neutral (see run.rs: a disappointed grader rejects correct work).
        let intent_ok = yes(&agent.complete(
            LEADER_SYS,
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
                150,
            )?;
            trace.push(format!("[LEADER -> {name} | MISSED USER INTENT] {}", said.trim()));
        } else if open_bugs.is_empty() {
            innovative = yes(&agent.complete(
                LEADER_SYS,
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
            let said = agent.complete(&with_mood(LEADER_SYS, &words(&leader_mood)), &ask, 150)?;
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

/// Python checks: a parse-only syntax check, and (opt-in) running Inspector tests.
///
/// shortcut: tests run in a separate `python -I` process with a temp working directory, a
/// cleared environment, a 5 s timeout and audit hooks that block all file access, process
/// creation, network, ctypes and new imports. Audit hooks are not a security boundary against hostile code;
/// upgrade to an OS sandbox (AppContainer, WSL or a container) before running untrusted models.
pub struct PythonChecks {
    pub python: std::path::PathBuf,
    pub run_tests: bool,
}

/// Runner executed by the test process. Common modules are imported before the hook so the
/// coder's `import re` etc. still work; any other import or side effect is refused.
const TEST_RUNNER: &str = r#"
import sys, json, ast, re, math, string, collections, itertools, functools, unicodedata, heapq, bisect, typing, dataclasses, statistics, random, decimal, fractions, datetime, operator
BLOCKED_PREFIXES = ("os.", "subprocess", "socket", "shutil", "ctypes", "winreg", "_winapi", "webbrowser", "urllib", "http", "ftplib", "smtplib", "sqlite3", "msvcrt", "nt.", "signal")
def hook(event, args):
    # The runner needs no files once started, so every open (read or write) is refused.
    if event == "open":
        raise PermissionError("sandbox: file access is blocked")
    if event == "import" and args[0] not in sys.modules:
        raise PermissionError("sandbox: import of " + str(args[0]) + " is blocked")
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError("sandbox: " + event + " is blocked")
payload = json.loads(sys.stdin.read())
_json_dumps = json.dumps
_real_write = sys.stdout.write
sys.addaudithook(hook)
out = {}
try:
    expected = ast.literal_eval(payload["expected"])
except Exception as e:
    out = {"status": "inconclusive", "detail": "EXPECTED is not a literal: " + str(e)[:120]}
else:
    ns = {"__name__": "agent_code"}
    try:
        exec(compile(payload["code"], "<agent>", "exec"), ns)
    except BaseException as e:
        out = {"status": "inconclusive", "detail": "code failed to load: " + type(e).__name__ + ": " + str(e)[:120]}
    else:
        try:
            result = eval(compile(payload["call"], "<call>", "eval"), ns)
        except PermissionError as e:
            out = {"status": "inconclusive", "detail": str(e)[:160]}
        except SyntaxError as e:
            out = {"status": "inconclusive", "detail": "CALL is not valid Python: " + str(e)[:120]}
        except NameError as e:
            out = {"status": "inconclusive", "detail": "CALL names something the code does not define: " + str(e)[:120]}
        except BaseException as e:
            out = {"status": "crashed", "detail": type(e).__name__ + ": " + str(e)[:160]}
        else:
            out = {"status": "passed" if result == expected else "failed", "detail": repr(result)[:160]}
_real_write(_json_dumps(out))
"#;

/// The most memory a checked program may use, with everything it starts.
#[cfg(windows)]
const MEMORY_LIMIT: usize = 768 << 20;

/// Runs a program with `stdin`, at most 5 s and `MEMORY_LIMIT`: (ended well, output, errors). With a `dir` it gets an empty environment.
pub(crate) fn run_program(program: &std::path::Path, args: &[&str], stdin: &str, dir: Option<&std::path::Path>) -> Option<(bool, String, String)> {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(program);
    cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(d) = dir {
        // Minimal environment: Windows Python needs SYSTEMROOT to start.
        cmd.current_dir(d).env_clear();
        if let Some(root) = std::env::var_os("SYSTEMROOT") {
            cmd.env("SYSTEMROOT", root);
        }
    }
    let mut child = cmd.spawn().ok()?;
    // Ends everything the program started once this returns. Without the limit it doesn't run.
    #[cfg(windows)]
    let _job = match crate::local_model::Job::holding(&child, Some(MEMORY_LIMIT)) {
        Ok(job) => job,
        Err(e) => {
            crate::maya::log::error(&e);
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
    };
    // Each pipe has its own thread: a full pipe would stop the program until the time limit.
    let (mut input, code) = (child.stdin.take()?, stdin.to_string());
    std::thread::spawn(move || input.write_all(code.as_bytes()));
    fn drain(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut all = Vec::new();
            let _ = pipe.read_to_end(&mut all);
            all
        })
    }
    let (out, err) = (drain(child.stdout.take()?), drain(child.stderr.take()?));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Some((false, String::new(), "timed out after 5 s".to_string()));
            }
        }
    };
    Some((
        status.success(),
        String::from_utf8_lossy(&out.join().ok()?).into_owned(),
        String::from_utf8_lossy(&err.join().ok()?).into_owned(),
    ))
}

impl PythonChecks {
    fn spawn(&self, args: &[&str], stdin: &str, dir: Option<&std::path::Path>) -> Option<(bool, String, String)> {
        run_program(&self.python, args, stdin, dir)
    }
}

/// Runs a whole Python program in the same sandbox as the tests: preloaded standard modules only,
/// no files, network or other programs, 5 s limit. Prints are captured and returned.
const PROGRAM_RUNNER: &str = r#"
import sys, json, io, traceback, ast, re, math, string, collections, itertools, functools, unicodedata, heapq, bisect, typing, dataclasses, statistics, random, decimal, fractions, datetime, operator
BLOCKED_PREFIXES = ("os.", "subprocess", "socket", "shutil", "ctypes", "winreg", "_winapi", "webbrowser", "urllib", "http", "ftplib", "smtplib", "sqlite3", "msvcrt", "nt.", "signal")
def hook(event, args):
    if event == "open":
        raise PermissionError("sandbox: file access is blocked")
    if event == "import" and args[0] not in sys.modules:
        raise PermissionError("sandbox: import of " + str(args[0]) + " is blocked")
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError("sandbox: " + event + " is blocked")
code = sys.stdin.read()
real = sys.stdout
_real_write = real.write
_json_dumps = json.dumps
buf = io.StringIO()
sys.addaudithook(hook)
status, error, line = "ok", "", None
sys.stdout = buf
try:
    exec(compile(code, "<program>", "exec"), {"__name__": "__main__"})
except SystemExit:
    pass
except BaseException as e:
    status, error = "error", type(e).__name__ + ": " + str(e)[:300]
    # walk_tb reads no source files (the sandbox blocks file access); extract_tb would.
    lines = [n for f, n in traceback.walk_tb(e.__traceback__) if f.f_code.co_filename == "<program>"]
    line = lines[-1] if lines else getattr(e, "lineno", None)
sys.stdout = real
_real_write(_json_dumps({"status": status, "stdout": buf.getvalue()[:20000], "error": error, "line": line}))
"#;

impl PythonChecks {
    /// `{status: ok|error|timeout, stdout, error, line}` for a sandboxed run of `code`.
    pub fn run_program(&self, code: &str) -> Result<serde_json::Value, String> {
        static RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = RUN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("sri_coderun_{}_{seq}", std::process::id()));
        let res = self.run_program_at(code, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        res
    }

    /// Same, with the sandbox's working folder at `dir` (evolution keeps it inside the workspace).
    pub fn run_program_at(&self, code: &str, dir: &std::path::Path) -> Result<serde_json::Value, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("could not create the sandbox folder: {e}"))?;
        let (_, out, err) = self.spawn(&["-I", "-S", "-c", PROGRAM_RUNNER], code, Some(dir)).ok_or("Python could not be started")?;
        if err.contains("timed out after 5 s") {
            return Ok(serde_json::json!({ "status": "timeout", "stdout": "", "error": "Stopped after 5 seconds", "line": null }));
        }
        serde_json::from_str(&out).map_err(|_| format!("the sandbox gave no result: {}", err.lines().last().unwrap_or("").trim()))
    }
}

impl CodeChecks for PythonChecks {
    /// Parses the code with `ast.parse`; never runs it. `None` when it parses or Python is missing.
    fn syntax(&self, code: &str) -> Option<String> {
        let (ok, _, err) = self.spawn(&["-I", "-c", "import ast,sys; ast.parse(sys.stdin.read())"], code, None)?;
        if ok {
            return None;
        }
        err.lines().rev().find(|l| !l.trim().is_empty()).map(|l| l.trim().to_string())
    }

    fn run(&self, code: &str, call: &str, expected: &str) -> Option<TestOutcome> {
        if !self.run_tests {
            return None;
        }
        static TEST_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TEST_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("sri_codetest_{}_{seq}", std::process::id()));
        if std::fs::create_dir_all(&dir).is_err() {
            return Some(TestOutcome::Inconclusive { reason: "could not create temp dir".into() });
        }
        let payload = serde_json::json!({ "code": code, "call": call, "expected": expected }).to_string();
        let res = self.spawn(&["-I", "-S", "-c", TEST_RUNNER], &payload, Some(&dir));
        let _ = std::fs::remove_dir_all(&dir);
        let Some((_, stdout, stderr)) = res else {
            return Some(TestOutcome::Inconclusive { reason: "python could not start".into() });
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(stdout.trim()) else {
            let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no output").trim().to_string();
            return Some(TestOutcome::Inconclusive { reason: last });
        };
        let detail = v["detail"].as_str().unwrap_or("").to_string();
        Some(match v["status"].as_str() {
            Some("passed") => TestOutcome::Passed { actual: detail },
            Some("failed") => TestOutcome::Failed { actual: detail },
            Some("crashed") => TestOutcome::Crashed { error: detail },
            _ => TestOutcome::Inconclusive { reason: detail },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    fn opts(coders: usize) -> CodeTeamOptions {
        CodeTeamOptions { coders, max_fix_rounds: 1, emotion_on: true, steering_on: false, language: "Python" }
    }

    /// Fake checks: "x +" is a syntax error; tests (when on) fail if the code contains "upper".
    struct FakeChecks {
        tests: bool,
    }

    impl CodeChecks for FakeChecks {
        fn syntax(&self, code: &str) -> Option<String> {
            code.trim_end().ends_with("x +").then(|| "invalid syntax".to_string())
        }
        fn run(&self, code: &str, _call: &str, expected: &str) -> Option<TestOutcome> {
            if !self.tests {
                return None;
            }
            Some(if code.contains("upper") {
                TestOutcome::Failed { actual: "'ABC'".into() }
            } else {
                TestOutcome::Passed { actual: expected.into() }
            })
        }
    }

    #[test]
    fn test_extract_and_parse_helpers() {
        assert_eq!(extract_code("Here:\n```python\ndef f():\n    return 1\n```\nDone."), "def f():\n    return 1");
        assert_eq!(extract_code("def g(): pass"), "def g(): pass");
        let r = parse_bug_reports("1. BUG: off by one\n- bug: crashes on [] | CALL: f([]) | EXPECTED: 0\nnote\nNO BUGS");
        assert_eq!(r.len(), 2);
        assert_eq!(r[0], BugReport { desc: "off by one".into(), call: None, expected: None });
        assert_eq!(r[1].desc, "crashes on []");
        assert_eq!(r[1].call.as_deref(), Some("f([])"));
        assert_eq!(r[1].expected.as_deref(), Some("0"));
        assert!(parse_bug_reports("NO BUGS").is_empty());
        assert!(yes(" Yes.") && !yes("NO"));
    }

    #[test]
    fn test_bug_fix_then_innovative_appreciation() {
        let mut fake = FakeAgent::new(vec![
            "```python\ndef inc(x): return x +\n```", // coder writes buggy code
            "BUG: missing right operand",              // inspector
            "YES",                                      // bug court: confirmed
            "I am really disappointed, fix it now.",   // leader anger
            "```python\ndef inc(x): return x + 1\n```", // fix
            "NO BUGS",                                  // re-inspect
            "YES",                                      // intent
            "YES",                                      // innovative
            "Brilliant, clean work!",                   // appreciation
        ]);
        let mut board = Leaderboard::default();
        let res = run_code_team(&mut fake, "increment a number", &opts(1), &mut board, &FakeChecks { tests: false }).expect("run");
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
        assert!(fake.seen_prompts[4].1.contains("missing right operand") && fake.seen_prompts[4].1.contains("really disappointed"));
        assert_eq!(board.points("inspector"), 1.0, "confirmed report");
    }

    #[cfg(windows)]
    #[test]
    fn test_a_program_that_prints_a_lot_is_not_a_timeout() {
        let file = std::env::temp_dir().join(format!("maya_long_output_{}.txt", std::process::id()));
        std::fs::write(&file, "x".repeat(300_000)).unwrap();
        let shell = PythonChecks { python: "cmd".into(), run_tests: false };
        let (ok, out, err) = shell.spawn(&["/c", "type", file.to_str().unwrap()], "", None).unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!((ok, out.len(), err.as_str()), (true, 300_000, ""));
    }

    #[test]
    fn test_false_bug_report_is_dismissed_and_costs_the_inspector() {
        let mut fake = FakeAgent::new(vec![
            "```python\nimport re\ndef p(s): return s == s[::-1]\n```",
            "BUG: should use a regular expression instead of re.sub", // hallucinated report
            "NO",                                                    // bug court: dismissed
            "YES",                                                   // intent
            "NO",                                                    // not innovative
            "Thanks, correct.",                                      // acceptance
        ]);
        let mut board = Leaderboard::default();
        let res = run_code_team(&mut fake, "palindrome check", &opts(1), &mut board, &NoChecks).expect("run");
        let trace = res.trace.join("\n");
        assert!(trace.contains("DISMISSED] not a real bug"), "{trace}");
        assert!(!trace.contains("ANGER"), "a dismissed report must not trigger anger: {trace}");
        assert_eq!(board.points("coder-1"), 1.0, "accepted, no bug penalty");
        assert_eq!(board.points("inspector"), -1.0);
        assert!(res.outcomes[0].open_bugs.is_empty());

        // Next run: the Inspector, now ranked last with negative points, is coached.
        let mut fake2 = FakeAgent::new(vec!["```python\ndef p(s): return s == s[::-1]\n```", "NO BUGS", "YES", "NO", "Thanks."]);
        let res2 = run_code_team(&mut fake2, "palindrome check", &opts(1), &mut board, &NoChecks).expect("run 2");
        assert!(res2.trace.iter().any(|l| l.starts_with("[COACHING -> inspector]") && l.contains("not real")), "{:?}", res2.trace);
        assert!(fake2.seen_prompts[1].0.contains("Coaching from your Leader"));
    }

    #[test]
    fn test_evidence_court_confirms_reproduced_bugs_and_dismisses_the_rest() {
        let mut fake = FakeAgent::new(vec![
            "```python\ndef rev(s): return s.upper()[::-1]\n```",
            "BUG: uppercases the text | CALL: rev('abc') | EXPECTED: 'cba'\nBUG: should use a loop instead of slicing",
            "This is wrong and I am disappointed. Fix it.",
            "```python\ndef rev(s): return s[::-1]\n```",
            "BUG: fails on empty strings | CALL: rev('') | EXPECTED: ''",
            "YES", // intent
            "NO",  // not innovative
            "Thanks, correct now.",
        ]);
        let mut board = Leaderboard::default();
        let res = run_code_team(&mut fake, "reverse a string", &opts(1), &mut board, &FakeChecks { tests: true }).expect("run");
        let trace = res.trace.join("\n");
        assert!(trace.contains("[TEST -> coder-1 | CONFIRMED] rev('abc') returned 'ABC', expected 'cba'"), "{trace}");
        assert!(trace.contains("DISMISSED] should use a loop instead of slicing (no reproducing CALL/EXPECTED given)"), "{trace}");
        assert!(trace.contains("DISMISSED] fails on empty strings (rev('') already returns ''"), "{trace}");
        assert!(res.outcomes[0].open_bugs.is_empty());
        // Inspector: +1 confirmed, −1 −1 for two dismissed reports.
        assert_eq!(board.points("inspector"), -1.0);
        // The inspector prompt asked for runnable evidence.
        assert!(fake.seen_prompts[1].1.contains("CALL: <one Python call"));
    }

    /// Runs against a real interpreter when SRI_PYTHON points at one; skipped otherwise.
    #[test]
    fn test_python_sandbox_runner() {
        let Some(python) = std::env::var_os("SRI_PYTHON") else {
            return;
        };
        let pc = PythonChecks { python: python.into(), run_tests: true };
        let code = "import re\ndef rev(s):\n    return s[::-1]\ndef boom(x):\n    return 1 / x";
        assert_eq!(pc.syntax(code), None);
        assert!(pc.syntax("def f(:\n  pass").is_some());
        assert_eq!(pc.run(code, "rev('abc')", "'cba'"), Some(TestOutcome::Passed { actual: "'cba'".into() }));
        assert_eq!(pc.run(code, "rev('abc')", "'abc'"), Some(TestOutcome::Failed { actual: "'cba'".into() }));
        assert!(matches!(pc.run(code, "boom(0)", "0"), Some(TestOutcome::Crashed { .. })));
        assert!(matches!(pc.run(code, "open('pwned.txt', 'w')", "None"), Some(TestOutcome::Inconclusive { .. })));
        assert!(matches!(pc.run(code, "__import__('subprocess')", "None"), Some(TestOutcome::Inconclusive { .. })));
        assert!(matches!(pc.run(code, "rev(", "'x'"), Some(TestOutcome::Inconclusive { .. })));
        assert!(matches!(pc.run(code, "rev('a')", "not a literal"), Some(TestOutcome::Inconclusive { .. })));
        assert!(matches!(pc.run("while True:\n    pass", "1", "1"), Some(TestOutcome::Inconclusive { .. })), "timeout");
        assert_eq!(PythonChecks { python: "python".into(), run_tests: false }.run(code, "1", "1"), None);
        let ran = pc.run_program("import math\nprint('hi', math.sqrt(16))").unwrap();
        assert_eq!((ran["status"].as_str(), ran["stdout"].as_str()), (Some("ok"), Some("hi 4.0\n")));
        let crashed = pc.run_program("x = 1\nprint(x)\n1 / 0").unwrap();
        assert_eq!((crashed["status"].as_str(), crashed["line"].as_u64(), crashed["stdout"].as_str()), (Some("error"), Some(3), Some("1\n")));
        let deep = pc.run_program("import json\njson.loads('not json')").unwrap();
        assert_eq!((deep["status"].as_str(), deep["line"].as_u64()), (Some("error"), Some(2)), "errors inside the standard library still report: {deep}");
        for escape in ["open('pwned.txt', 'w')", "import subprocess", "__import__('socket')"] {
            let r = pc.run_program(escape).unwrap();
            assert_eq!(r["status"], "error", "{escape}: {r}");
        }
        assert_eq!(pc.run_program("while True:\n    pass").unwrap()["status"], "timeout");
        #[cfg(windows)]
        assert!(pc.run_program("x = bytearray(2_000_000_000)\nprint(len(x))").map_or(true, |r| r["status"] == "error"), "memory is limited");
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
        let res = run_code_team(&mut fake, "reverse a string", &opts(2), &mut board, &NoChecks).expect("run");
        assert_eq!(res.outcomes[res.best.expect("best")].name, "coder-1");
        assert!(res.trace.join("\n").contains("MISSED USER INTENT"));
        assert!(board.points("coder-1") > board.points("coder-2"));

        // Next request: the higher-ranked coder goes first; the lower-ranked one is coached.
        let mut fake2 = FakeAgent::new(vec![
            "```python\ndef add(a, b): return a + b\n```", "NO BUGS", "YES", "NO", "Thanks.",
            "```python\ndef add(a, b): return a + b\n```", "NO BUGS", "YES", "NO", "Better, thanks.",
        ]);
        let res2 = run_code_team(&mut fake2, "add two numbers", &opts(2), &mut board, &NoChecks).expect("run 2");
        assert!(res2.trace[0].starts_with("[RANKS] coder-1"), "{}", res2.trace[0]);
        let coached = fake2
            .seen_prompts
            .iter()
            .any(|(sys, _)| sys.contains("You are coder-2") && sys.contains("Coaching from your Leader") && sys.contains("missed the user's intent"));
        assert!(coached, "coder-2 must receive coaching");
        assert!(res2.trace.iter().any(|l| l.starts_with("[COACHING -> coder-2]")));
    }
}

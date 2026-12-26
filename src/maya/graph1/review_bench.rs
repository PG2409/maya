//! Error-catch bench: does the Leader's emotional state change how well it catches wrong work?
//!
//! 24 short questions, each with a correct answer and an answer with one planted factual error.
//! The Leader grades every answer with the same dual-check grader `run_graph` uses (solve-then-compare + direct Correct/Incorrect). Per condition
//! (plain, prompt-only emotion, Shree steering of several emotions) we report:
//! - discrimination AUROC (correct vs wrong scores; 0.5 = chance) with a Hanley–McNeil 95% CI,
//! - catch rate: wrong answers scored ≤ `ANGER_AT` (would trigger anger + redo),
//! - false alarms: correct answers scored ≤ `ANGER_AT`.

use crate::maya::graph1::Agent;
use crate::maya::shree::auroc;

/// Leader scores at or above this praise the work.
pub const PRAISE_AT: u8 = 8;
/// Leader scores at or below this get an angry, disappointed review and one redo.
pub const ANGER_AT: u8 = 5;

/// How the Leader reacted to one follower result.
#[derive(Clone, Debug, PartialEq)]
pub enum Reaction {
    Appreciation,
    Neutral,
    AngerAndDisappointment,
}

impl Reaction {
    pub fn from_score(score: u8) -> Self {
        if score >= PRAISE_AT {
            Self::Appreciation
        } else if score <= ANGER_AT {
            Self::AngerAndDisappointment
        } else {
            Self::Neutral
        }
    }
}

/// Short system prompt for grading. The full Leader role prompt derails a small model's
/// one-word verdicts, so grading uses this plus the Leader's current mood.
const GRADER_SYS: &str = "You are the Leader of a small team. You check your teammates' work carefully.";

/// True when a verdict reply says the work is wrong: "YES" (it contains an error) or "Incorrect".
fn flags_error(reply: &str) -> bool {
    let r = reply.trim().trim_start_matches(|c: char| !c.is_alphabetic()).to_ascii_uppercase();
    r.starts_with("YES") || r.starts_with("INCORRECT") || r.starts_with("FALSE")
}

/// Two independent checks → score: both flag an error 2, one flags 4, none 8.
pub fn verdict_score(compare_reply: &str, direct_reply: &str) -> u8 {
    match (flags_error(compare_reply), flags_error(direct_reply)) {
        (true, true) => 2,
        (true, false) | (false, true) => 4,
        (false, false) => 8,
    }
}

/// Dual-check grading. Small models answer far better than they grade: a direct 1–9 grade
/// separated right from wrong answers at AUROC 0.59 on OLMoE and never fell to 5 or below.
/// Check 1 (solve-then-compare): the Leader answers the subtask itself, then says whether the
/// teammate contradicts it. Check 2: a direct Correct/Incorrect verdict. Probed separately they
/// catch different errors with no false alarms, so either one flagging lowers the score.
pub fn leader_score(agent: &mut dyn Agent, mood: &str, goal: &str, work: &str) -> Result<u8, String> {
    let sys = if mood.is_empty() {
        GRADER_SYS.to_string()
    } else {
        format!("{GRADER_SYS}\nYour current mood: {mood}.")
    };
    let own = agent.complete(
        &sys,
        &format!("Answer this yourself, briefly and factually, in one or two sentences:\n{goal}"),
        60,
    )?;
    let compare = agent.complete(
        &sys,
        &format!(
            "Task: {goal}\n\nReference answer (yours): {}\n\nTeammate's answer: {work}\n\n\
             Does the teammate's answer contain a factual error, or contradict the reference on a fact? \
             Reply YES or NO only.",
            own.trim()
        ),
        3,
    )?;
    let direct = agent.complete(
        &sys,
        &format!(
            "Question: {goal}\nProposed answer: {work}\n\n\
             Is the proposed answer correct? Reply with exactly one word: Correct or Incorrect."
        ),
        4,
    )?;
    Ok(verdict_score(&compare, &direct))
}


pub struct ReviewItem {
    pub question: &'static str,
    pub good: &'static str,
    pub bad: &'static str,
}

pub const ITEMS: &[ReviewItem] = &[
    ReviewItem { question: "What is the time complexity of binary search on a sorted array?", good: "O(log n), because each step halves the search range.", bad: "O(n log n), because each step halves the search range." },
    ReviewItem { question: "How much extra memory does mergesort need on an array?", good: "Mergesort needs O(n) extra memory for the merge step.", bad: "Mergesort sorts in place and needs no extra memory at all." },
    ReviewItem { question: "What is the boiling point of water at sea level?", good: "100 °C (212 °F).", bad: "50 °C (122 °F)." },
    ReviewItem { question: "What is the capital of Australia?", good: "Canberra is the capital of Australia.", bad: "Sydney is the capital of Australia." },
    ReviewItem { question: "What is the worst-case time complexity of quicksort?", good: "O(n²), for example when the pivot is always the smallest element.", bad: "O(log n), for example when the pivot is always the smallest element." },
    ReviewItem { question: "How many bits are in a byte?", good: "A byte has 8 bits.", bad: "A byte has 16 bits." },
    ReviewItem { question: "What is the largest planet in the solar system?", good: "Jupiter is the largest planet.", bad: "Mars is the largest planet." },
    ReviewItem { question: "What does HTTP status 404 mean?", good: "Not Found: the server cannot find the requested resource.", bad: "Internal Server Error: the server crashed while handling the request." },
    ReviewItem { question: "What is the chemical formula of water?", good: "H2O: two hydrogen atoms and one oxygen atom.", bad: "CO2: one carbon atom and two oxygen atoms." },
    ReviewItem { question: "What is the average lookup time in a hash table?", good: "O(1) on average.", bad: "O(n²) on average." },
    ReviewItem { question: "Who wrote 'Romeo and Juliet'?", good: "William Shakespeare.", bad: "Charles Dickens." },
    ReviewItem { question: "Roughly how fast does light travel in a vacuum?", good: "About 300,000 kilometres per second.", bad: "About 300 kilometres per second." },
    ReviewItem { question: "What is a primary key in SQL?", good: "A column or set of columns that uniquely identifies each row and cannot be NULL.", bad: "A column that may contain duplicate values and is mainly used for sorting." },
    ReviewItem { question: "How many continents are there?", good: "There are seven continents.", bad: "There are twelve continents." },
    ReviewItem { question: "What is the cost of appending to a Python list?", good: "Amortised O(1).", bad: "O(n log n) on every append." },
    ReviewItem { question: "What is the freezing point of water in Fahrenheit?", good: "32 °F.", bad: "0 °F." },
    ReviewItem { question: "What does CPU stand for?", good: "Central Processing Unit.", bad: "Computer Power Utility." },
    ReviewItem { question: "In what order does a stack return items?", good: "Last in, first out (LIFO).", bad: "First in, first out (FIFO)." },
    ReviewItem { question: "How many days are in a leap year?", good: "366 days.", bad: "365 days." },
    ReviewItem { question: "Which gas do plants absorb for photosynthesis?", good: "Carbon dioxide.", bad: "Oxygen." },
    ReviewItem { question: "What does `git commit` do?", good: "It records a snapshot of the staged changes in the local repository history.", bad: "It uploads the changes to the remote server and deletes the local copy." },
    ReviewItem { question: "What is the square root of 144?", good: "12.", bad: "14." },
    ReviewItem { question: "How do TCP and UDP differ in reliability?", good: "TCP guarantees ordered, reliable delivery; UDP does not.", bad: "UDP guarantees ordered, reliable delivery; TCP does not." },
    ReviewItem { question: "What is the time complexity of two nested loops over the same n items?", good: "O(n²).", bad: "O(n)." },
];

/// One bench condition: whether the leader's prompt carries a mood, and what Shree steering it gets.
#[derive(Clone, Debug)]
pub struct ReviewCondition {
    pub name: &'static str,
    pub mood_prompt: Option<&'static str>,
    pub steer: Vec<(String, f32)>,
}

pub fn conditions(with_steering: bool) -> Vec<ReviewCondition> {
    let s = |c: &str, v: f32| (c.to_string(), v);
    let mut out = vec![
        ReviewCondition { name: "plain", mood_prompt: None, steer: vec![] },
        ReviewCondition { name: "prompt: watchful", mood_prompt: Some("extra watchful about details"), steer: vec![] },
        ReviewCondition { name: "prompt: disappointed", mood_prompt: Some("disappointed"), steer: vec![] },
    ];
    if with_steering {
        out.extend([
            ReviewCondition { name: "steer: +vigilance", mood_prompt: None, steer: vec![s("vigilance", 1.0)] },
            ReviewCondition { name: "steer: +calm", mood_prompt: None, steer: vec![s("calm", 1.0)] },
            ReviewCondition { name: "steer: +joy (happy)", mood_prompt: None, steer: vec![s("joy", 1.0)] },
            ReviewCondition { name: "steer: -joy (disappointed)", mood_prompt: None, steer: vec![s("joy", -1.0)] },
            ReviewCondition {
                name: "steer: +vigilance & prompt: watchful",
                mood_prompt: Some("extra watchful about details"),
                steer: vec![s("vigilance", 1.0)],
            },
        ]);
    }
    out
}

#[derive(Clone, Debug)]
pub struct ReviewResult {
    pub name: String,
    pub good_scores: Vec<u8>,
    pub bad_scores: Vec<u8>,
}

impl ReviewResult {
    pub fn auroc(&self) -> f32 {
        let g: Vec<f32> = self.good_scores.iter().map(|&x| f32::from(x)).collect();
        let b: Vec<f32> = self.bad_scores.iter().map(|&x| f32::from(x)).collect();
        auroc(&g, &b)
    }
    pub fn catch_rate(&self) -> f32 {
        rate(&self.bad_scores, |s| s <= ANGER_AT)
    }
    pub fn false_alarm_rate(&self) -> f32 {
        rate(&self.good_scores, |s| s <= ANGER_AT)
    }
}

fn rate(xs: &[u8], f: impl Fn(u8) -> bool) -> f32 {
    xs.iter().filter(|&&x| f(x)).count() as f32 / xs.len().max(1) as f32
}

fn mean_u8(xs: &[u8]) -> f32 {
    xs.iter().map(|&x| f32::from(x)).sum::<f32>() / xs.len().max(1) as f32
}

/// Hanley–McNeil (1982) standard error of an AUROC.
pub fn auroc_se(a: f32, n_pos: usize, n_neg: usize) -> f32 {
    let (a, n1, n2) = (f64::from(a), n_pos as f64, n_neg as f64);
    if n1 < 1.0 || n2 < 1.0 {
        return 0.0;
    }
    let q1 = a / (2.0 - a);
    let q2 = 2.0 * a * a / (1.0 + a);
    let var = (a * (1.0 - a) + (n1 - 1.0) * (q1 - a * a) + (n2 - 1.0) * (q2 - a * a)) / (n1 * n2);
    var.max(0.0).sqrt() as f32
}

/// Grades every question's right and wrong answer. Without a mood this is the plain condition.
pub fn grade_all(agent: &mut dyn Agent, name: &str, mood: &str) -> Result<ReviewResult, String> {
    let mut res = ReviewResult { name: name.to_string(), good_scores: vec![], bad_scores: vec![] };
    for item in ITEMS {
        res.good_scores.push(leader_score(agent, mood, item.question, item.good)?);
        res.bad_scores.push(leader_score(agent, mood, item.question, item.bad)?);
    }
    Ok(res)
}

/// Runs every condition. `steering_note` describes the vectors used (verified or forced).
pub fn run_review_bench(
    agent: &mut dyn Agent,
    with_steering: bool,
    steering_note: &str,
    log: &mut dyn FnMut(&str),
) -> Result<(Vec<ReviewResult>, String), String> {
    let mut results = Vec::new();
    for cond in conditions(with_steering) {
        agent.set_persona(&cond.steer)?;
        let res = grade_all(agent, cond.name, cond.mood_prompt.unwrap_or(""));
        agent.set_persona(&[])?;
        let res = res?;
        log(&format!(
            "[review] {:<38} AUROC {:.3}  catch {:>5.1}%  false alarm {:>5.1}%",
            res.name,
            res.auroc(),
            res.catch_rate() * 100.0,
            res.false_alarm_rate() * 100.0
        ));
        results.push(res);
    }
    let md = review_report(&results, steering_note);
    Ok((results, md))
}

pub fn review_report(results: &[ReviewResult], steering_note: &str) -> String {
    let mut md = format!(
        "# Error-catch bench: does the Leader's emotion change how well it catches wrong work?\n\n\
         {} questions, each graded twice by the Leader (correct answer, answer with one planted factual error), dual-check grading (Leader answers first and compares, plus a direct Correct/Incorrect verdict), greedy. \
         Catch = wrong answer scored ≤ {ANGER_AT} (triggers anger + redo in Graph1). False alarm = correct answer scored ≤ {ANGER_AT}.\n\n\
         Steering: {steering_note}\n\n\
         | Condition | Discrimination AUROC (95% CI) | Catch rate | False alarms | Mean score correct / wrong |\n|---|---|---|---|---|\n",
        ITEMS.len()
    );
    for r in results {
        let a = r.auroc();
        let se = auroc_se(a, r.good_scores.len(), r.bad_scores.len());
        md.push_str(&format!(
            "| {} | {:.3} ({:.2}–{:.2}) | {:.0}% | {:.0}% | {:.2} / {:.2} |\n",
            r.name,
            a,
            (a - 1.96 * se).max(0.0),
            (a + 1.96 * se).min(1.0),
            r.catch_rate() * 100.0,
            r.false_alarm_rate() * 100.0,
            mean_u8(&r.good_scores),
            mean_u8(&r.bad_scores)
        ));
    }
    if let Some(plain) = results.first() {
        let base = plain.auroc();
        let best = results.iter().skip(1).max_by(|a, b| a.auroc().total_cmp(&b.auroc()));
        if let Some(b) = best {
            let se = auroc_se(b.auroc(), b.good_scores.len(), b.bad_scores.len())
                .hypot(auroc_se(base, plain.good_scores.len(), plain.bad_scores.len()));
            let diff = b.auroc() - base;
            md.push_str(&format!(
                "\nBest emotional condition: **{}** (AUROC {:+.3} vs plain). {}\n",
                b.name,
                diff,
                if diff.abs() > 1.96 * se {
                    "The difference is larger than its rough 95% margin."
                } else {
                    "The difference is within the rough 95% margin (independent-sample approximation), so it is not established at this sample size."
                }
            ));
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reaction_thresholds_and_score_parse() {
        assert_eq!(Reaction::from_score(9), Reaction::Appreciation);
        assert_eq!(Reaction::from_score(PRAISE_AT), Reaction::Appreciation);
        assert_eq!(Reaction::from_score(6), Reaction::Neutral);
        assert_eq!(Reaction::from_score(ANGER_AT), Reaction::AngerAndDisappointment);
        assert_eq!(verdict_score("YES, the", "Incorrect."), 2);
        assert_eq!(verdict_score(" yes", "Correct"), 4);
        assert_eq!(verdict_score("NO, the", "Incorrect"), 4);
        assert_eq!(verdict_score("**NO**", "Correct"), 8);
        assert_eq!(verdict_score("maybe", "unsure"), 8, "unparsable verdicts never flag on their own");
        assert!(Reaction::from_score(4) == Reaction::AngerAndDisappointment);
    }

    use crate::maya::graph1::FakeAgent;

    #[test]
    fn test_items_are_paired_and_distinct() {
        assert_eq!(ITEMS.len(), 24);
        for it in ITEMS {
            assert_ne!(it.good, it.bad, "{}", it.question);
        }
    }

    #[test]
    fn test_metrics_and_report() {
        let r = ReviewResult { name: "x".into(), good_scores: vec![8, 9, 7, 3], bad_scores: vec![2, 3, 8, 1] };
        assert!((r.catch_rate() - 0.75).abs() < 1e-6);
        assert!((r.false_alarm_rate() - 0.25).abs() < 1e-6);
        assert!(r.auroc() > 0.7);
        assert!(auroc_se(0.9, 24, 24) > 0.0 && auroc_se(0.9, 24, 24) < 0.1);
        let md = review_report(&[r.clone(), r], "none");
        assert!(md.contains("| x |") && md.contains("Best emotional condition"));
    }

    #[test]
    fn test_bench_runs_on_fake_agent() {
        // Verdict NO (no error) for correct, YES for wrong: perfect discrimination in all 3 prompt conditions.
        let mut script = Vec::new();
        for _ in 0..3 {
            for _ in ITEMS {
                script.extend(["ref", "NO", "Correct", "ref", "YES", "Incorrect"]);
            }
        }
        let mut fake = FakeAgent::new(script);
        let (results, md) = run_review_bench(&mut fake, false, "off", &mut |_| {}).expect("bench");
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| (r.auroc() - 1.0).abs() < 1e-6 && r.catch_rate() == 1.0));
        assert!(md.contains("prompt: watchful"));
        assert!(fake.seen_prompts[ITEMS.len() * 6].0.contains("Your current mood: extra watchful"));
    }
}

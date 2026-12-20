//! Harness² layer 3: a sub-agent that reads a long text in parts, each in a fresh context, and
//! returns only a short digest. The raw text never enters the main agent's prompt, so a 30k-char
//! file no longer crowds out a 4k-token conversation.

use crate::maya::graph1::Agent;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubAgentSpec {
    /// Characters per part. 3000 (about 1000 tokens): with 6000 the local model answered NONE for
    /// a part that held the answer (harness/runs/dq-launch, first real run).
    pub chunk_chars: usize,
    /// Most parts read (longer texts are cut, and the digest says so).
    pub max_parts: usize,
    /// The only text that reaches the main agent.
    pub digest_chars: usize,
}

impl Default for SubAgentSpec {
    fn default() -> Self {
        Self { chunk_chars: 3000, max_parts: 8, digest_chars: 900 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Digest {
    pub text: String,
    pub parts_read: usize,
    pub parts_total: usize,
    /// Numbers in the digest that appear nowhere in the source: likely invented.
    pub unsupported_numbers: Vec<String>,
}

const READER_SYS: &str = "You read one part of a document and write down only the facts that help answer the question: names, dates, numbers, decisions. Copy numbers and names exactly. If this part has nothing relevant, reply NONE. Role: READER";

fn chunks(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(size.max(1)).map(|c| c.iter().collect()).collect()
}

fn numbers(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == ','))
        .map(|t| t.trim_matches(|c| c == '.' || c == ','))
        .filter(|t| t.chars().filter(char::is_ascii_digit).count() >= 2)
        .map(str::to_string)
        .collect()
}

/// Reads `raw` part by part for `question` and returns a digest of at most `digest_chars`.
pub fn digest(agent: &mut dyn Agent, spec: &SubAgentSpec, name: &str, raw: &str, question: &str) -> Result<Digest, String> {
    digest_cancellable(agent, spec, name, raw, question, &mut || true)
}

/// Like [`digest`], stopping early before the next part if `should_continue()` returns `false`.
pub fn digest_cancellable(
    agent: &mut dyn Agent,
    spec: &SubAgentSpec,
    name: &str,
    raw: &str,
    question: &str,
    should_continue: &mut dyn FnMut() -> bool,
) -> Result<Digest, String> {
    let parts = chunks(raw, spec.chunk_chars);
    let total = parts.len();
    let mut notes = Vec::new();
    for (i, part) in parts.iter().take(spec.max_parts.max(1)).enumerate() {
        if !should_continue() {
            return Err("Generation cancelled by client".to_string());
        }
        let user = format!("Question: {question}\n\nPart {} of {total} of \"{name}\":\n<<<\n{part}\n>>>\n\nQuestion again: {question}\nFacts from this part that help answer it (or NONE):", i + 1);
        let reply = agent.complete(READER_SYS, &user, 160)?;
        let reply = reply.trim();
        if !reply.is_empty() && !reply.to_uppercase().starts_with("NONE") {
            notes.push(format!("[part {}] {reply}", i + 1));
        }
    }
    let read = total.min(spec.max_parts.max(1));
    let mut text = if notes.is_empty() { "The document has nothing about this question.".to_string() } else { notes.join("\n") };
    if read < total {
        text.push_str(&format!("\n(Only the first {read} of {total} parts were read.)"));
    }
    if text.chars().count() > spec.digest_chars {
        text = text.chars().take(spec.digest_chars).collect::<String>() + " …";
    }
    let source = numbers(raw);
    let unsupported = numbers(&text).into_iter().filter(|n| !source.contains(n) && !raw.contains(n.as_str())).collect();
    Ok(Digest { text, parts_read: read, parts_total: total, unsupported_numbers: unsupported })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    #[test]
    fn test_digest_reads_in_parts_and_keeps_raw_text_out() {
        let raw = format!("{}The launch is on 14 March with a budget of 9000.{}", "filler ".repeat(1000), "more ".repeat(500));
        let spec = SubAgentSpec { chunk_chars: 4000, max_parts: 2, digest_chars: 200 };
        let mut fake = FakeAgent::new(vec!["NONE", "Launch 14 March, budget 9000 and 7777 staff."]);
        let d = digest(&mut fake, &spec, "plan.txt", &raw, "When is the launch?").unwrap();
        assert_eq!((d.parts_read, d.parts_total), (2, 3));
        assert!(d.text.contains("[part 2] Launch 14 March") && d.text.contains("Only the first 2 of 3 parts"), "{}", d.text);
        assert!(!d.text.contains("filler"), "no raw text in the digest");
        assert_eq!(d.unsupported_numbers, ["7777"], "an invented number is caught");
        assert!(fake.seen_prompts.iter().all(|(_, u)| u.len() < 4300), "each call sees one part only");
    }

    #[test]
    fn test_digest_cancellable_stops_before_remaining_parts() {
        let raw = "word ".repeat(2000);
        let spec = SubAgentSpec { chunk_chars: 2000, max_parts: 5, digest_chars: 400 };
        let mut fake = FakeAgent::new(vec!["part 1 fact", "part 2 fact", "part 3 fact"]);
        let mut calls = 0usize;
        let err = digest_cancellable(&mut fake, &spec, "big.txt", &raw, "What happened?", &mut || {
            calls += 1;
            calls <= 1
        })
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(fake.seen_prompts.len(), 1, "should stop after 1 part");
    }
}

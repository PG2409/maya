//! Subgraph scrubber: before text may leave the machine, identifiers are replaced by stable
//! placeholders (EMAIL_1, URL_1, PATH_1, IP_1, TERM_1). The map stays local and restores the answer.

#[derive(Default, Debug)]
pub struct Scrubbed {
    pub text: String,
    /// (placeholder, original), local only.
    pub map: Vec<(String, String)>,
}

impl Scrubbed {
    /// Puts the original values back into a provider's answer.
    pub fn restore(&self, answer: &str) -> String {
        // Longest placeholder first, so TERM_1 never clobbers TERM_10.
        let mut pairs: Vec<&(String, String)> = self.map.iter().collect();
        pairs.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
        pairs.iter().fold(answer.to_string(), |acc, (p, orig)| acc.replace(p.as_str(), orig))
    }
}

fn classify(word: &str) -> Option<&'static str> {
    let core = word.trim_matches(|c: char| "()[]{}<>,;\"'`".contains(c)).trim_end_matches(['.', ':', '!', '?']);
    if core.is_empty() {
        return None;
    }
    let lower = core.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("www.") {
        return Some("URL");
    }
    if let Some((user, host)) = core.split_once('@') {
        if !user.is_empty() && host.contains('.') && !host.starts_with('.') {
            return Some("EMAIL");
        }
    }
    let bytes = core.as_bytes();
    if (bytes.len() > 2 && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/') && bytes[0].is_ascii_alphabetic())
        || core.starts_with("\\\\")
        || (core.starts_with('/') && core[1..].contains('/'))
    {
        return Some("PATH");
    }
    // 10.0.0.12:8080 and 10.0.0.0/24 name a computer or a network too.
    let host = core.split_once([':', '/']).map_or(core, |(h, rest)| if rest.bytes().all(|b| b.is_ascii_digit()) { h } else { core });
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() == 4 && parts.iter().all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u8>().is_ok()) {
        return Some("IP");
    }
    None
}

/// Scrubs `text`; `terms` are org-specific names (company, products, people) to hide too.
pub fn scrub(text: &str, terms: &[String]) -> Scrubbed {
    let mut out = Scrubbed::default();
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    let mut placeholder_for = |kind: &'static str, original: &str, map: &mut Vec<(String, String)>| -> String {
        if let Some((p, _)) = map.iter().find(|(_, o)| o == original) {
            return p.clone();
        }
        let n = counts.entry(kind).or_insert(0);
        *n += 1;
        let p = format!("{kind}_{n}");
        map.push((p.clone(), original.to_string()));
        p
    };

    // Word-level identifiers, keeping the surrounding punctuation and whitespace.
    let mut result = String::with_capacity(text.len());
    for piece in text.split_inclusive(char::is_whitespace) {
        let word = piece.trim_end_matches(char::is_whitespace);
        let ws = &piece[word.len()..];
        match classify(word) {
            Some(kind) => {
                let core = word
                    .trim_matches(|c: char| "()[]{}<>,;\"'`".contains(c))
                    .trim_end_matches(['.', ':', '!', '?']);
                let p = placeholder_for(kind, core, &mut out.map);
                result.push_str(&word.replacen(core, &p, 1));
            }
            None => result.push_str(word),
        }
        result.push_str(ws);
    }

    // Org terms, longest first, case-insensitive.
    let mut terms: Vec<&String> = terms.iter().filter(|t| t.trim().len() >= 2).collect();
    terms.sort_by_key(|t| std::cmp::Reverse(t.len()));
    for term in terms {
        let needle = term.trim().to_ascii_lowercase();
        // Search only after the last replacement, so a term inside a placeholder never loops.
        let mut from = 0;
        while let Some(rel) = result[from..].to_ascii_lowercase().find(&needle) {
            let at = from + rel;
            let original = result[at..at + needle.len()].to_string();
            let p = placeholder_for("TERM", &original, &mut out.map);
            result.replace_range(at..at + needle.len(), &p);
            from = at + p.len();
        }
    }
    out.text = result;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_an_ip_address_with_a_port_or_a_range_is_hidden_too() {
        let s = scrub("ping 10.0.0.12:8080, 10.0.0.0/24 and 10.0.0.12; version 1.2.3.4x stays", &[]);
        assert_eq!(s.text, "ping IP_1, IP_2 and IP_3; version 1.2.3.4x stays");
        assert_eq!(s.restore("IP_1"), "10.0.0.12:8080");
    }

    #[test]
    fn test_scrub_and_restore() {
        let text = "Ask ravi@acme.com about Project Falcon. Logs: C:\\acme\\falcon\\run.log, host 10.0.0.12, see https://intra.acme.com/x. Falcon ships soon.";
        let s = scrub(text, &["Project Falcon".into(), "Falcon".into(), "acme".into()]);
        for secret in ["ravi@acme.com", "Falcon", "10.0.0.12", "intra.acme.com", "C:\\acme"] {
            assert!(!s.text.contains(secret), "{secret} leaked: {}", s.text);
        }
        assert!(s.text.contains("EMAIL_1") && s.text.contains("IP_1") && s.text.contains("PATH_1") && s.text.contains("URL_1"));
        assert!(s.text.starts_with("Ask EMAIL_1 about TERM_"), "{}", s.text);
        // The same value always maps to the same placeholder, and restore is exact.
        assert_eq!(s.restore(&s.text), text);
        let answer = format!("Email {} today.", s.map.iter().find(|(_, o)| o == "ravi@acme.com").unwrap().0);
        assert_eq!(s.restore(&answer), "Email ravi@acme.com today.");
    }

    #[test]
    fn test_plain_text_untouched() {
        let s = scrub("Summarise our Q3 numbers in 3 lines: revenue up 4%.", &[]);
        assert_eq!(s.text, "Summarise our Q3 numbers in 3 lines: revenue up 4%.");
        assert!(s.map.is_empty());
    }
}

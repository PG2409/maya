//! Subgraph scrubber: before text may leave the machine, identifiers are replaced by stable
//! placeholders (EMAIL_1, URL_1, PATH_1, IP_1, TERM_1). The map stays local and restores the answer.

#[derive(Default, Debug)]
pub struct Scrubbed {
    pub text: String,
    /// (placeholder, original), local only. Secrets are never in here, so no answer gets one put back.
    pub map: Vec<(String, String)>,
    /// How many passwords, keys and tokens were replaced by `SECRET_n`.
    pub secrets: usize,
    /// How many bytes those were, for the log (never what they said).
    pub secret_bytes: usize,
    /// What kinds were found ("API key", "password"...), once each.
    pub secret_kinds: Vec<&'static str>,
    /// A private key block began and never ended. It can't be redacted safely, so nothing is sent.
    pub unclosed_key: bool,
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

fn is_windows_path(word: &str) -> bool {
    let core = word.trim_start_matches(|c: char| "()[]{}<>\"'`".contains(c));
    let b = core.as_bytes();
    (b.len() > 2 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')) || core.starts_with("\\\\")
}

fn has_extension(word: &str) -> bool {
    let w = word.trim_end_matches(|c: char| "\"'`)]>,;:!?.".contains(c));
    w.rsplit_once('.').is_some_and(|(stem, ext)| !stem.is_empty() && !ext.is_empty() && ext.len() <= 5 && ext.bytes().all(|c| c.is_ascii_alphanumeric()) && !w.ends_with(['\\', '/']))
}

/// How many words, from `at`, belong to the Windows path that starts there.
fn path_words(pieces: &[&str], at: usize) -> usize {
    let word = |k: usize| pieces[k].trim_end_matches(char::is_whitespace);
    let first = word(at);
    if let Some(q) = first.chars().next().filter(|c| "\"'".contains(*c)) {
        // Quoted: up to the word that closes the quote.
        for k in at..pieces.len().min(at + 16) {
            let w = word(k).trim_end_matches([',', ';', ')', '.', ':', '!', '?']);
            if (k > at || w.len() > 1) && w.ends_with(q) {
                return k - at + 1;
            }
        }
        return 1;
    }
    let mut len = 1;
    while at + len < pieces.len() && len < 8 && !has_extension(word(at + len - 1)) {
        let next = word(at + len);
        let carries = next.contains(['\\', '/']) || (len > 1 && has_extension(next));
        if !carries {
            break;
        }
        len += 1;
    }
    len
}

fn classify_path_or(word: &str) -> Option<&'static str> {
    classify(word.trim_start_matches(|c: char| c.is_whitespace()))
        .or_else(|| (is_windows_path(word) && word.contains(' ')).then_some("PATH"))
}

/// Words that name a secret when followed by `=` or `:` and a value.
const SECRET_WORDS: &[(&str, &str)] = &[
    ("password", "password"),
    ("passwd", "password"),
    ("pwd", "password"),
    ("api_key", "API key"),
    ("api-key", "API key"),
    ("apikey", "API key"),
    ("secret", "secret"),
    ("token", "token"),
];

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-' || c == '_'
}

/// Replaces passwords, keys and tokens by `SECRET_n`; the originals are dropped, not kept.
fn hide_secrets(text: &str, out: &mut Scrubbed) -> String {
    let found = |kind: &'static str, len: usize, out: &mut Scrubbed| -> String {
        out.secrets += 1;
        out.secret_bytes += len;
        if !out.secret_kinds.contains(&kind) {
            out.secret_kinds.push(kind);
        }
        format!("SECRET_{}", out.secrets)
    };
    // 1. Whole private key blocks.
    let mut text = text.to_string();
    while let Some(start) = text.find("-----BEGIN ") {
        let after = start + 11;
        let end_mark = text[after..].find("-----END ").and_then(|e| text[after + e + 9..].find("-----").map(|c| after + e + 9 + c + 5));
        let Some(end) = end_mark.filter(|_| text[after..].starts_with(|c: char| c.is_ascii_uppercase())) else {
            out.unclosed_key = true;
            if !out.secret_kinds.contains(&"private key") {
                out.secret_kinds.push("private key");
            }
            break;
        };
        let id = found("private key", end - start, out);
        text.replace_range(start..end, &id);
    }
    // 2. Tokens that look like keys wherever they stand.
    let mut result = String::with_capacity(text.len());
    let mut rest = text.as_str();
    'scan: while !rest.is_empty() {
        for (prefix, min, kind) in [("ghp_", 20usize, "GitHub token"), ("sk-", 20, "API key"), ("AKIA", 16, "AWS key")] {
            let word_start = result.chars().last().is_none_or(|c| !is_token_char(c));
            if word_start && rest.starts_with(prefix) {
                let n = rest[prefix.len()..].chars().take_while(|c| is_token_char(*c)).count();
                if n >= min {
                    result.push_str(&found(kind, prefix.len() + n, out));
                    rest = &rest[prefix.len() + n..];
                    continue 'scan;
                }
            }
        }
        let c = rest.chars().next().unwrap_or(' ');
        result.push(c);
        rest = &rest[c.len_utf8()..];
    }
    // 3. "Authorization: Bearer xxx" and "password = xxx".
    let lower = result.to_ascii_lowercase();
    let mut spans: Vec<(usize, usize, &'static str)> = Vec::new();
    let value_end = |from: usize| result[from..].find(|c: char| c.is_whitespace() || "\"',;)".contains(c)).map_or(result.len(), |e| from + e);
    let mut at = 0;
    while let Some(i) = lower[at..].find("bearer ") {
        let v = at + i + 7;
        let e = value_end(v);
        if e > v && !result[v..e].starts_with("SECRET_") {
            spans.push((v, e, "bearer token"));
        }
        at = v.max(e);
    }
    for (word, kind) in SECRET_WORDS {
        let mut at = 0;
        while let Some(i) = lower[at..].find(word) {
            let w_end = at + i + word.len();
            at = w_end;
            let mut v = w_end;
            let skip = |s: &str, v: usize, set: &str| v + s[v..].find(|c: char| !set.contains(c)).unwrap_or(s.len() - v);
            v = skip(&result, v, "\"' ");
            if !result[v..].starts_with(['=', ':']) {
                continue;
            }
            v = skip(&result, v + 1, "\"' ");
            let e = value_end(v);
            if e > v && !result[v..e].starts_with("SECRET_") {
                spans.push((v, e, kind));
            }
        }
    }
    spans.sort_by_key(|s| s.0);
    spans.dedup_by(|b, a| b.0 < a.1);
    for (s, e, kind) in spans.into_iter().rev() {
        let id = found(kind, e - s, out);
        result.replace_range(s..e, &id);
    }
    result
}

/// Scrubs `text`; `terms` are org-specific names (company, products, people) to hide too.
pub fn scrub(text: &str, terms: &[String]) -> Scrubbed {
    let mut out = Scrubbed::default();
    let text = hide_secrets(text, &mut out);
    let text = text.as_str();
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
    let pieces: Vec<&str> = text.split_inclusive(char::is_whitespace).collect();
    let mut i = 0;
    while i < pieces.len() {
        let mut word = pieces[i].trim_end_matches(char::is_whitespace);
        let mut ws = &pieces[i][word.len()..];
        let joined: String;
        if classify(word) == Some("PATH") && is_windows_path(word) {
            // A Windows path may hold spaces: take the words that carry on the same path.
            let len = path_words(&pieces, i);
            if len > 1 {
                joined = pieces[i..i + len - 1].concat() + pieces[i + len - 1].trim_end_matches(char::is_whitespace);
                ws = &pieces[i + len - 1][pieces[i + len - 1].trim_end_matches(char::is_whitespace).len()..];
                word = &joined;
                i += len - 1;
            }
        }
        match classify_path_or(word) {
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
        i += 1;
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

    #[test]
    fn test_paths_with_spaces_are_hidden_whole_and_the_words_after_stay() {
        for (text, left) in [
            ("open C:\\Users\\My Name\\x.txt now", "open PATH_1 now"),
            ("open \"D:\\a b\\c d.pdf\" now", "open \"PATH_1\" now"),
            ("open \\\\server\\My Share\\f.docx please", "open PATH_1 please"),
            ("it is in C:\\data\\file.txt. Then go home", "it is in PATH_1. Then go home"),
            ("see C:\\a\\b\\c and more", "see PATH_1 and more"),
        ] {
            let s = scrub(text, &[]);
            assert_eq!(s.text, left, "{text}");
            assert!(!s.text.contains("Name") && !s.text.contains("Share") && !s.text.contains("c d"), "{}", s.text);
        }
    }

    #[test]
    fn test_secrets_become_secret_n_and_are_never_kept() {
        let key = "-----BEGIN RSA PRIVATE KEY-----\nMIIEabc\n-----END RSA PRIVATE KEY-----";
        let text = format!("password=hunter2 and api_key: abcdef123456 and ghp_abcdefghijklmnopqrstuv and sk-abcdefghijklmnopqrstuvwxyz and AKIAABCDEFGHIJKLMNOP and Authorization: Bearer tok123.xyz and {key} end");
        let s = scrub(&text, &[]);
        for gone in ["hunter2", "abcdef123456", "ghp_abc", "sk-abc", "AKIAABC", "tok123", "MIIEabc", "BEGIN"] {
            assert!(!s.text.contains(gone), "{gone} stayed: {}", s.text);
        }
        assert_eq!(s.secrets, 7, "{}", s.text);
        assert!(s.text.contains("password=SECRET_") && s.text.ends_with(" end"));
        assert!(!s.unclosed_key && s.map.is_empty(), "a secret is not put back into an answer");
        assert_eq!(s.restore("SECRET_1"), "SECRET_1");
        for kind in ["password", "API key", "GitHub token", "AWS key", "bearer token", "private key"] {
            assert!(s.secret_kinds.contains(&kind), "{kind}");
        }
    }

    #[test]
    fn test_a_key_block_without_its_end_is_marked_and_ordinary_words_are_not_secrets() {
        let s = scrub("here: -----BEGIN OPENSSH PRIVATE KEY-----\nabc", &[]);
        assert!(s.unclosed_key);
        let s = scrub("The token economy and my password manager are fine; ask-me later; password=SECRET_1", &[]);
        assert_eq!((s.secrets, s.unclosed_key), (0, false), "{}", s.text);
    }
}

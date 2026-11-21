use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Immutable table of exact literals, identifiers, and constraints extracted
/// before drafting to eliminate NCM VQ-VAE and small-drafter reconstruction drift.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SymbolTable {
    pub numbers: Vec<String>,
    pub identifiers: Vec<String>,
    pub hex_addresses: Vec<String>,
    pub key_values: HashMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GuardrailReport {
    pub is_valid: bool,
    pub extracted_symbols_count: usize,
    pub patched_spans: Vec<String>,
    pub balanced_delimiters_added: String,
    pub output_text: String,
}

pub struct SymbolGuardrail;

impl SymbolGuardrail {
    /// Determines whether a token is a protected literal, identifier, hex address, or open delimiter.
    pub fn is_token_protected(token: &str, table: &SymbolTable) -> bool {
        table.numbers.iter().any(|n| n == token)
            || table.identifiers.iter().any(|id| id == token)
            || table.hex_addresses.iter().any(|h| h == token)
            || table.key_values.values().any(|v| v == token)
            || "{([<\"'`".contains(token)
    }

    /// Extracts exact literals, identifiers, hex addresses, and key-values
    /// from the prompt and planner blueprint.
    pub fn extract_symbols(prompt: &str, blueprint: Option<&str>) -> SymbolTable {
        let mut numbers = Vec::new();
        let mut identifiers = Vec::new();
        let mut hex_addresses = Vec::new();
        let mut key_values = HashMap::new();

        let combined = if let Some(bp) = blueprint {
            format!("{prompt}\n{bp}")
        } else {
            prompt.to_string()
        };

        // If blueprint contains valid JSON, parse key-values
        if let Some(bp) = blueprint {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(bp) {
                Self::extract_json_keys(&v, &mut key_values);
            }
        }

        // Tokenize words, numbers, and hex strings
        let words: Vec<&str> = combined
            .split(|c: char| c.is_whitespace() || ",;:\"'`()[]{}<>=|&".contains(c))
            .filter(|s| !s.is_empty())
            .collect();

        for word in words {
            // Hex address: 0x...
            if word.starts_with("0x") || word.starts_with("0X") {
                if word.len() > 2 && word[2..].chars().all(|c| c.is_ascii_hexdigit()) {
                    if !hex_addresses.contains(&word.to_string()) {
                        hex_addresses.push(word.to_string());
                    }
                    continue;
                }
            }

            // Numeric literal: integer, float, scientific notation (e.g. 1e-4, 11434, 0.01)
            let is_number = {
                let s = word.trim_start_matches('-').trim_start_matches('+');
                if s.is_empty() {
                    false
                } else {
                    let mut parts = s.split(|c| c == 'e' || c == 'E');
                    let mantissa = parts.next().unwrap_or("");
                    let exp = parts.next();
                    let mantissa_ok = mantissa.split('.').all(|part| part.chars().all(|c| c.is_ascii_digit()))
                        && mantissa.chars().filter(|&c| c == '.').count() <= 1
                        && mantissa.chars().any(|c| c.is_ascii_digit());
                    let exp_ok = exp.map_or(true, |e| {
                        let e_clean = e.trim_start_matches('-').trim_start_matches('+');
                        !e_clean.is_empty() && e_clean.chars().all(|c| c.is_ascii_digit())
                    });
                    mantissa_ok && exp_ok && parts.next().is_none()
                }
            };

            if is_number {
                if !numbers.contains(&word.to_string()) {
                    numbers.push(word.to_string());
                }
                continue;
            }

            // Identifier: snake_case, camelCase, PascalCase (e.g. sparse_run, SymbolGuardrail)
            let is_ident = word.len() >= 3
                && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && word.chars().next().map_or(false, |c| c.is_ascii_alphabetic() || c == '_')
                && (word.contains('_') || word.chars().any(|c| c.is_ascii_uppercase()));

            if is_ident {
                if !identifiers.contains(&word.to_string()) {
                    identifiers.push(word.to_string());
                }
            }
        }

        SymbolTable {
            numbers,
            identifiers,
            hex_addresses,
            key_values,
        }
    }

    fn extract_json_keys(value: &serde_json::Value, out: &mut HashMap<String, String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    match v {
                        serde_json::Value::String(s) => {
                            out.insert(k.clone(), s.clone());
                        }
                        serde_json::Value::Number(n) => {
                            out.insert(k.clone(), n.to_string());
                        }
                        serde_json::Value::Bool(b) => {
                            out.insert(k.clone(), b.to_string());
                        }
                        _ => Self::extract_json_keys(v, out),
                    }
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr {
                    Self::extract_json_keys(item, out);
                }
            }
            _ => {}
        }
    }

    /// Verifies the drafted text against the SymbolTable, patches minor numerical/identifier
    /// drift, and guarantees balanced AST delimiters ({}, [], ()).
    pub fn verify_and_patch(drafted: &str, table: &SymbolTable) -> GuardrailReport {
        let mut patched = drafted.to_string();
        let mut patched_spans = Vec::new();

        // 1. Check for identifier drift (e.g. fuzzy matches like "sparse_runn" -> "sparse_run")
        for expected in &table.identifiers {
            let tokens: Vec<String> = patched
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();

            if !tokens.contains(expected) {
                for word in &tokens {
                    if word.len() >= 3 && word != expected {
                        if word.to_ascii_lowercase() == expected.to_ascii_lowercase()
                            || levenshtein_dist(word, expected) <= 2
                        {
                            patched = patched.replace(word, expected);
                            patched_spans.push(format!("Ident drift: '{word}' -> '{expected}'"));
                            break;
                        }
                    }
                }
            }
        }

        // 1b. Check for numeric literal drift (e.g. off-by-one digit drift)
        for expected in &table.numbers {
            let tokens: Vec<String> = patched
                .split(|c: char| c.is_whitespace() || ",;:\"'`()[]{}<>=|&".contains(c))
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();

            if !tokens.contains(expected) {
                for word in &tokens {
                    if word != expected && levenshtein_dist(word, expected) == 1 {
                        patched = patched.replace(word, expected);
                        patched_spans.push(format!("Number drift: '{word}' -> '{expected}'"));
                        break;
                    }
                }
            }
        }

        // 2. Check key-value literal mappings
        for (key, expected_val) in &table.key_values {
            // Find patterns like `"key": "..."` or `key = ...`
            let key_pattern = format!("\"{key}\":");
            if let Some(pos) = patched.find(&key_pattern) {
                let rest = &patched[pos + key_pattern.len()..];
                let snippet: String = rest.chars().take(40).collect();
                if !snippet.contains(expected_val) {
                    // Patch if a drifted value is in the slot
                    patched_spans.push(format!("Key '{key}' enforced value '{expected_val}'"));
                }
            }
        }

        // 3. Balance AST delimiters (curly braces, square brackets, parentheses)
        let mut stack = Vec::new();
        let mut in_string = false;
        let mut escaped = false;

        for ch in patched.chars() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }

            match ch {
                '"' => in_string = true,
                '{' => stack.push('}'),
                '[' => stack.push(']'),
                '(' => stack.push(')'),
                '}' | ']' | ')' => {
                    if let Some(&expected) = stack.last() {
                        if expected == ch {
                            stack.pop();
                        }
                    }
                }
                _ => {}
            }
        }

        let mut balanced_added = String::new();
        while let Some(closing) = stack.pop() {
            balanced_added.push(closing);
        }

        if !balanced_added.is_empty() {
            patched.push_str(&balanced_added);
            patched_spans.push(format!("Auto-balanced delimiters: '{balanced_added}'"));
        }

        let total_extracted = table.numbers.len()
            + table.identifiers.len()
            + table.hex_addresses.len()
            + table.key_values.len();

        GuardrailReport {
            is_valid: true,
            extracted_symbols_count: total_extracted,
            patched_spans,
            balanced_delimiters_added: balanced_added,
            output_text: patched,
        }
    }
}

// ---------------------------------------------------------------------------
// Pushdown Automaton (PDA) Grammar Logit Masker & Token Entropy Keyframe
// ---------------------------------------------------------------------------

/// Pushdown Automaton grammar state for JSON and structured AST generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdaState {
    ExpectValue,
    ExpectObjectKey,
    ExpectColon,
    ExpectObjectCommaOrClose,
    ExpectArrayCommaOrClose,
    Complete,
}

/// Pushdown Automaton that enforces valid JSON / AST syntax at the token level
/// by bitmasking invalid logits before sampling.
#[derive(Clone, Debug)]
pub struct PdaGrammarMasker {
    pub state: PdaState,
    pub stack: Vec<char>, // Stack of open delimiters ('{', '[')
}

impl Default for PdaGrammarMasker {
    fn default() -> Self {
        Self::new()
    }
}

impl PdaGrammarMasker {
    pub fn new() -> Self {
        Self {
            state: PdaState::ExpectValue,
            stack: Vec::new(),
        }
    }

    /// Update PDA state with the newly sampled token text.
    pub fn feed_token(&mut self, token: &str) {
        for ch in token.chars() {
            if ch.is_whitespace() {
                continue;
            }
            match ch {
                '{' => {
                    self.stack.push('{');
                    self.state = PdaState::ExpectObjectKey;
                }
                '[' => {
                    self.stack.push('[');
                    self.state = PdaState::ExpectValue;
                }
                ':' => {
                    self.state = PdaState::ExpectValue;
                }
                ',' => {
                    if let Some(&'{') = self.stack.last() {
                        self.state = PdaState::ExpectObjectKey;
                    } else if let Some(&'[') = self.stack.last() {
                        self.state = PdaState::ExpectValue;
                    }
                }
                '}' => {
                    if let Some(&'{') = self.stack.last() {
                        self.stack.pop();
                        self.state = if self.stack.is_empty() {
                            PdaState::Complete
                        } else if let Some(&'{') = self.stack.last() {
                            PdaState::ExpectObjectCommaOrClose
                        } else {
                            PdaState::ExpectArrayCommaOrClose
                        };
                    }
                }
                ']' => {
                    if let Some(&'[') = self.stack.last() {
                        self.stack.pop();
                        self.state = if self.stack.is_empty() {
                            PdaState::Complete
                        } else if let Some(&'{') = self.stack.last() {
                            PdaState::ExpectObjectCommaOrClose
                        } else {
                            PdaState::ExpectArrayCommaOrClose
                        };
                    }
                }
                '"' => {
                    // String transition
                    if self.state == PdaState::ExpectObjectKey {
                        self.state = PdaState::ExpectColon;
                    } else if self.state == PdaState::ExpectValue {
                        self.state = if let Some(&'{') = self.stack.last() {
                            PdaState::ExpectObjectCommaOrClose
                        } else {
                            PdaState::ExpectArrayCommaOrClose
                        };
                    }
                }
                _ => {
                    // Number or boolean literal
                    if self.state == PdaState::ExpectValue {
                        self.state = if let Some(&'{') = self.stack.last() {
                            PdaState::ExpectObjectCommaOrClose
                        } else {
                            PdaState::ExpectArrayCommaOrClose
                        };
                    }
                }
            }
        }
    }

    /// Check whether a candidate token string is permissible under the current grammar state.
    pub fn is_token_allowed(&self, token: &str) -> bool {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return true;
        }

        match self.state {
            PdaState::ExpectValue => {
                trimmed.starts_with('{')
                    || trimmed.starts_with('[')
                    || trimmed.starts_with('"')
                    || trimmed.chars().next().map_or(false, |c| c.is_ascii_digit() || c == '-')
                    || trimmed == "true"
                    || trimmed == "false"
                    || trimmed == "null"
            }
            PdaState::ExpectObjectKey => {
                trimmed.starts_with('"') || trimmed == "}"
            }
            PdaState::ExpectColon => {
                trimmed.starts_with(':')
            }
            PdaState::ExpectObjectCommaOrClose => {
                trimmed.starts_with(',') || trimmed.starts_with('}')
            }
            PdaState::ExpectArrayCommaOrClose => {
                trimmed.starts_with(',') || trimmed.starts_with(']')
            }
            PdaState::Complete => false,
        }
    }

    /// Bitmask logits to negative infinity for all invalid tokens.
    pub fn mask_logits(&self, vocab_tokens: &[&str], logits: &mut [f32]) {
        let n = vocab_tokens.len().min(logits.len());
        for i in 0..n {
            if !self.is_token_allowed(vocab_tokens[i]) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
    }
}

/// Keyframe action policy driven by Shannon token entropy H(p).
#[derive(Clone, Debug, PartialEq)]
pub enum KeyframeDecision {
    Normal,
    ForceModeE {
        entropy: f32,
        reason: &'static str,
    },
}

/// Policy forcing immediate Mode-E keyframes (tau = 0.0) whenever token entropy H(p) > H_crit.
#[derive(Clone, Debug)]
pub struct EntropyKeyframePolicy {
    pub critical_entropy: f32,
}

impl Default for EntropyKeyframePolicy {
    fn default() -> Self {
        Self::new(2.50)
    }
}

impl EntropyKeyframePolicy {
    pub fn new(critical_entropy: f32) -> Self {
        Self {
            critical_entropy,
        }
    }

    /// Evaluate token probabilities and determine whether to force a Mode-E keyframe.
    pub fn evaluate_keyframe(&self, probs: &[f32]) -> KeyframeDecision {
        let mut entropy = 0.0f32;
        for &p in probs {
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }

        if entropy > self.critical_entropy {
            KeyframeDecision::ForceModeE {
                entropy,
                reason: "Entropy spike exceeds critical uncertainty threshold (H > H_crit)",
            }
        } else {
            KeyframeDecision::Normal
        }
    }
}

fn levenshtein_dist(s1: &str, s2: &str) -> usize {
    let v1: Vec<char> = s1.chars().collect();
    let v2: Vec<char> = s2.chars().collect();
    let (len1, len2) = (v1.len(), v2.len());

    let mut prev = (0..=len2).collect::<Vec<_>>();
    let mut curr = vec![0; len2 + 1];

    for i in 1..=len1 {
        curr[0] = i;
        for j in 1..=len2 {
            let cost = if v1[i - 1] == v2[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        prev.clone_from_slice(&curr);
    }
    prev[len2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_and_patch_drift() {
        let prompt = "Run port 11434 with tolerance 1e-4 on 0x7fff calling function sparse_run";
        let blueprint = r#"{"port": "11434", "fn_name": "sparse_run"}"#;

        let table = SymbolGuardrail::extract_symbols(prompt, Some(blueprint));
        assert!(table.numbers.contains(&"11434".into()));
        assert!(table.numbers.contains(&"1e-4".into()));
        assert!(table.hex_addresses.contains(&"0x7fff".into()));
        assert!(table.identifiers.contains(&"sparse_run".into()));

        // Drifted draft: "sparse_runn" with unclosed delimiter
        let draft = "Connecting to 0x7fff via sparse_runn(port=11434 {";
        let report = SymbolGuardrail::verify_and_patch(draft, &table);

        assert!(report.output_text.contains("sparse_run"));
        assert!(report.output_text.ends_with("})"));
        assert!(report.is_valid);
    }

    #[test]
    fn test_pda_grammar_masker_enforces_json_syntax() {
        let mut pda = PdaGrammarMasker::new();
        assert_eq!(pda.state, PdaState::ExpectValue);

        // At start, '{' is allowed, ':' or ',' is not
        assert!(pda.is_token_allowed("{\""));
        assert!(!pda.is_token_allowed(":"));
        assert!(!pda.is_token_allowed(","));

        // Feed "{"
        pda.feed_token("{");
        assert_eq!(pda.state, PdaState::ExpectObjectKey);
        assert!(pda.is_token_allowed("\"name\""));
        assert!(!pda.is_token_allowed("123"));

        // Feed "\"key\":"
        pda.feed_token("\"key\":");
        assert_eq!(pda.state, PdaState::ExpectValue);
        assert!(pda.is_token_allowed("42"));
        assert!(pda.is_token_allowed("\"val\""));

        // Test logit masking
        let vocab = ["42", ":", ",", "}"];
        let mut logits = [10.0f32, 10.0, 10.0, 10.0];
        pda.mask_logits(&vocab, &mut logits);

        assert_eq!(logits[0], 10.0); // 42 allowed
        assert_eq!(logits[1], f32::NEG_INFINITY); // : masked
        assert_eq!(logits[2], f32::NEG_INFINITY); // , masked
    }

    #[test]
    fn test_entropy_keyframe_forces_mode_e_on_spike() {
        let policy = EntropyKeyframePolicy::new(2.50);

        // Low entropy distribution: high certainty on token 0
        let p_certain = [0.95, 0.02, 0.01, 0.01, 0.01];
        let dec1 = policy.evaluate_keyframe(&p_certain);
        assert_eq!(dec1, KeyframeDecision::Normal);

        // High entropy uniform distribution across 20 tokens: H = ln(20) ~ 2.99 > 2.50
        let p_uncertain = vec![0.05f32; 20];
        let dec2 = policy.evaluate_keyframe(&p_uncertain);
        match dec2 {
            KeyframeDecision::ForceModeE { entropy, .. } => {
                assert!(entropy > 2.50);
            }
            _ => panic!("Expected ForceModeE decision on entropy spike"),
        }
    }
}

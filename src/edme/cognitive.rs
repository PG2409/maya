//! Cognitive Direction Engine (System 1 Appraiser).
//!
//! Subsystem 1 of EDME:
//! Builds a lightweight intent, salience, uncertainty, and complexity classifier
//! that evaluates prompts before activating heavy MoE layers.
//!
//! Produces a low-dimensional intent vector:
//! D = [G, S, U, R, C]
//! - G: General Goal / Domain (0.0 = Conversational/Creative, 0.5 = Factual/System, 1.0 = Code/Math)
//! - S: Salience / Information Density (lexical diversity, technical keyword ratio)
//! - U: Uncertainty / Ambiguity (modal verbs, question depth, open-endedness)
//! - R: Reasoning Depth / Algorithmic Rigor (proof markers, logical connectors, multi-step chains)
//! - C: Complexity / Context Length (structural depth, code nesting, token scale)

use serde::{Deserialize, Serialize};

/// 5-dimensional cognitive intent vector D = [G, S, U, R, C].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CognitiveIntent {
    /// Goal / Domain polarity [0.0, 1.0].
    /// 0.0: Creative/Conversational
    /// 0.5: Factual/Information Extraction
    /// 1.0: Deep Technical / Code / Mathematical
    pub goal: f32,

    /// Salience / Information Density [0.0, 1.0].
    /// Ratio of informative tokens, entities, and specialized vocabulary.
    pub salience: f32,

    /// Uncertainty / Ambiguity [0.0, 1.0].
    /// Degree of open-endedness, modal uncertainty, speculative requests.
    pub uncertainty: f32,

    /// Reasoning Depth / Algorithmic Rigor [0.0, 1.0].
    /// Chain-of-thought, mathematical derivations, multi-step logical constraints.
    pub reasoning: f32,

    /// Structural Complexity / Context Scale [0.0, 1.0].
    /// Code nesting depth, syntactic tree depth, length scaling factor.
    pub complexity: f32,
}

impl CognitiveIntent {
    pub const DIM: usize = 5;

    pub fn new(goal: f32, salience: f32, uncertainty: f32, reasoning: f32, complexity: f32) -> Self {
        Self {
            goal: goal.clamp(0.0, 1.0),
            salience: salience.clamp(0.0, 1.0),
            uncertainty: uncertainty.clamp(0.0, 1.0),
            reasoning: reasoning.clamp(0.0, 1.0),
            complexity: complexity.clamp(0.0, 1.0),
        }
    }

    /// Neutral / baseline intent vector.
    pub fn neutral() -> Self {
        Self {
            goal: 0.5,
            salience: 0.5,
            uncertainty: 0.2,
            reasoning: 0.3,
            complexity: 0.2,
        }
    }

    pub fn as_slice(&self) -> [f32; Self::DIM] {
        [
            self.goal,
            self.salience,
            self.uncertainty,
            self.reasoning,
            self.complexity,
        ]
    }

    pub fn from_slice(slice: &[f32]) -> Result<Self, String> {
        if slice.len() < Self::DIM {
            return Err(format!("Slice length {} < {}", slice.len(), Self::DIM));
        }
        Ok(Self::new(
            slice[0], slice[1], slice[2], slice[3], slice[4],
        ))
    }

    /// Euclidean distance between two cognitive intent vectors.
    pub fn distance(&self, other: &Self) -> f32 {
        let a = self.as_slice();
        let b = other.as_slice();
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    }

    /// Cosine similarity between two cognitive intent vectors.
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        let a = self.as_slice();
        let b = other.as_slice();
        let mut dot = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;
        for i in 0..Self::DIM {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        if norm_a == 0.0 || norm_b == 0.0 {
            0.0
        } else {
            (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
        }
    }

    /// High-level discrete cognitive mode classification.
    pub fn dominant_mode(&self) -> CognitiveMode {
        if self.goal > 0.7 && self.reasoning < 0.85 {
            CognitiveMode::TechnicalImplementation
        } else if self.reasoning > 0.75 {
            CognitiveMode::RigorousAlgorithmic
        } else if self.uncertainty > 0.65 {
            CognitiveMode::ExploratoryAmbiguous
        } else if self.salience > 0.7 && self.reasoning > 0.4 {
            CognitiveMode::DenseAnalytical
        } else if self.complexity > 0.75 {
            CognitiveMode::DeepSystemWorkflow
        } else {
            CognitiveMode::ConversationalStandard
        }
    }

    /// Projects the 5D intent vector to a target dimension space using a deterministic
    /// orthogonal pseudo-random projection matrix Pi in R^{target_dim x 5}.
    pub fn project_to_direction(&self, target_dim: usize, seed: u64) -> Vec<f32> {
        let d = self.as_slice();
        let mut out = vec![0.0f32; target_dim];
        if target_dim == 0 {
            return out;
        }

        // Fast deterministic pseudo-random projection without external libraries
        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        for i in 0..target_dim {
            let mut sum = 0.0f32;
            for j in 0..Self::DIM {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let rand_val = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
                sum += rand_val * d[j];
            }
            out[i] = sum;
        }

        // L2 normalization of projected direction
        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for v in &mut out {
                *v /= norm;
            }
        }
        out
    }
}

/// Categorical cognitive mode inferred by System 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CognitiveMode {
    RigorousAlgorithmic,
    TechnicalImplementation,
    ExploratoryAmbiguous,
    DenseAnalytical,
    DeepSystemWorkflow,
    ConversationalStandard,
}

/// Lightweight System 1 Cognitive Direction Engine.
///
/// Operates entirely in memory with sub-50 microsecond latency, evaluating
/// lexical, syntactic, structural, and semantic indicators of the input prompt.
#[derive(Clone, Debug)]
pub struct CognitiveDirectionEngine {
    /// Optional bias vector learned from online telemetry
    pub bias: [f32; CognitiveIntent::DIM],
}

impl Default for CognitiveDirectionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl CognitiveDirectionEngine {
    pub fn new() -> Self {
        Self {
            bias: [0.0; CognitiveIntent::DIM],
        }
    }

    /// Appraise an input text prompt into a CognitiveIntent vector D = [G, S, U, R, C].
    pub fn appraise(&self, prompt: &str) -> CognitiveIntent {
        if prompt.is_empty() {
            return CognitiveIntent::neutral();
        }

        let total_chars = prompt.chars().count();
        let words: Vec<&str> = prompt
            .split(|c: char| c.is_whitespace() || c == '(' || c == ')' || c == '<' || c == '>' || c == ',' || c == ':' || c == '_' || c == '&')
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect();

        let word_count = words.len().max(1);

        // 1. Goal / Domain score (G)
        let code_markers = [
            "fn", "struct", "impl", "trait", "class", "def", "func", "function",
            "let", "var", "const", "return", "import", "package", "namespace",
            "pub", "private", "public", "async", "await", "thread", "mutex",
            "pointer", "cuda", "vram", "gpu", "kernel", "kernels", "vector", "array",
            "compile", "debug", "error", "panic", "exception", "alloc", "mem",
            "implement", "sparse", "routing",
        ];

        let math_markers = [
            "proof", "theorem", "lemma", "matrix", "eigen", "eigenvalue", "eigenvector",
            "schur", "svd", "decomposition", "tensor", "integral", "derivative",
            "gradient", "convex", "lipschitz", "lyapunov", "stochastic", "variance",
            "norm", "manifold", "subspace", "projection", "orthogonal", "polynomial",
        ];

        let conversational_markers = [
            "hello", "hi", "hey", "thanks", "thank", "please", "cool", "chat",
            "story", "joke", "poem", "essay", "feel", "opinion", "recommend",
        ];

        let mut code_hits = 0usize;
        let mut math_hits = 0usize;
        let mut conv_hits = 0usize;

        for &w in &words {
            let lower = w.to_lowercase();
            if code_markers.contains(&lower.as_str()) {
                code_hits += 1;
            }
            if math_markers.contains(&lower.as_str()) {
                math_hits += 1;
            }
            if conversational_markers.contains(&lower.as_str()) {
                conv_hits += 1;
            }
        }

        // Structural syntax code indicators: '{', '}', ';', '->', '=>', '::'
        let syntax_code_hits = prompt.matches('{').count()
            + prompt.matches('}').count()
            + prompt.matches(';').count()
            + prompt.matches("->").count()
            + prompt.matches("=>").count()
            + prompt.matches("::").count();

        let technical_ratio = ((code_hits + math_hits) as f32 * 3.0 + syntax_code_hits as f32 * 2.0)
            / (word_count as f32).max(10.0);
        let conv_ratio = (conv_hits as f32 * 2.5) / (word_count as f32).max(5.0);

        let mut goal = 0.5 + (technical_ratio - conv_ratio).clamp(-0.5, 0.5);
        if syntax_code_hits >= 4 || (code_hits + math_hits) >= 3 {
            goal = goal.max(0.75);
        }

        // 2. Salience / Information Density (S)
        let mut unique_words = std::collections::HashSet::new();
        let mut long_words = 0usize;
        for &w in &words {
            unique_words.insert(w.to_lowercase());
            if w.len() >= 7 {
                long_words += 1;
            }
        }
        let lexical_diversity = (unique_words.len() as f32) / (word_count as f32);
        let technical_density = (long_words as f32) / (word_count as f32);
        let salience = (lexical_diversity * 0.4 + technical_density * 0.6).clamp(0.1, 1.0);

        // 3. Uncertainty / Ambiguity (U)
        let uncertainty_markers = [
            "maybe", "perhaps", "possibly", "uncertain", "ambiguous", "might",
            "could", "what if", "speculate", "guess", "unclear", "doubtful",
            "hypothetical", "approximate", "rough",
        ];
        let question_marks = prompt.matches('?').count();
        let mut uncert_hits = 0usize;
        for &w in &words {
            let lower = w.to_lowercase();
            if uncertainty_markers.contains(&lower.as_str()) {
                uncert_hits += 1;
            }
        }
        let uncertainty = ((uncert_hits as f32 * 0.25 + question_marks as f32 * 0.2)
            + if words.iter().any(|&w| w.eq_ignore_ascii_case("why") || w.eq_ignore_ascii_case("how")) {
                0.15
            } else {
                0.0
            })
        .clamp(0.05, 0.95);

        // 4. Reasoning Depth / Algorithmic Rigor (R)
        let reasoning_markers = [
            "therefore", "because", "consequently", "step", "algorithm", "derive",
            "optimize", "invariant", "guarantee", "proof", "solve", "formulate",
            "constraint", "architecture", "tradeoff", "systematic", "verify",
            "implement", "routing", "sparse", "throughput", "cuda", "kernel",
        ];
        let mut reasoning_hits = 0usize;
        for &w in &words {
            let lower = w.to_lowercase();
            if reasoning_markers.contains(&lower.as_str()) {
                reasoning_hits += 1;
            }
        }
        let step_markers = prompt.matches("1.").count()
            + prompt.matches("2.").count()
            + prompt.matches("- ").count()
            + prompt.matches("* ").count();

        let reasoning = ((reasoning_hits as f32 * 0.25
            + step_markers as f32 * 0.2
            + math_hits as f32 * 0.2
            + (code_hits + syntax_code_hits) as f32 * 0.1)
            / (word_count as f32).max(10.0) * 10.0)
            .clamp(0.05, 1.0);

        // 5. Complexity / Context Scale (C)
        let char_scale = ((total_chars as f32) / 2000.0).clamp(0.0, 0.5);
        let word_scale = ((word_count as f32) / 400.0).clamp(0.0, 0.3);
        let nesting_scale = ((prompt.matches("    ").count() + prompt.matches('\t').count()) as f32 * 0.05)
            .clamp(0.0, 0.2);
        let complexity = (char_scale + word_scale + nesting_scale).clamp(0.05, 1.0);

        // Apply learned bias
        let g_final = (goal + self.bias[0]).clamp(0.0, 1.0);
        let s_final = (salience + self.bias[1]).clamp(0.0, 1.0);
        let u_final = (uncertainty + self.bias[2]).clamp(0.0, 1.0);
        let r_final = (reasoning + self.bias[3]).clamp(0.0, 1.0);
        let c_final = (complexity + self.bias[4]).clamp(0.0, 1.0);

        CognitiveIntent::new(g_final, s_final, u_final, r_final, c_final)
    }

    /// Update online bias based on feedback error delta: delta = target - predicted
    pub fn update_bias(&mut self, delta: &[f32; CognitiveIntent::DIM], learning_rate: f32) {
        for i in 0..CognitiveIntent::DIM {
            self.bias[i] += delta[i] * learning_rate;
            self.bias[i] = self.bias[i].clamp(-0.3, 0.3);
        }
    }
}

// ---------------------------------------------------------------------------
// System-1 Deterministic Tool Bypass
// ---------------------------------------------------------------------------

/// Categorical kind of deterministic tool bypass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BypassKind {
    Arithmetic,
    JsonValidation,
    RegexMatch,
    BaseConversion,
}

/// Instant execution response emitted by deterministic tool bypass (< 50 us).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BypassResponse {
    pub kind: BypassKind,
    pub result: String,
    pub latency_us: u64,
    pub saved_vram_bytes: u64,
}

/// Pure Rust deterministic tool evaluator that detects and executes exact queries,
/// bypassing all heavy MoE neural layers and consuming 0 VRAM.
#[derive(Clone, Debug, Default)]
pub struct ToolBypassRouter;

impl ToolBypassRouter {
    pub fn new() -> Self {
        Self
    }

    /// Inspect query text and attempt deterministic tool bypass.
    /// Returns Some(BypassResponse) if handled deterministically in pure Rust,
    /// or None if the query requires full neural execution.
    pub fn try_bypass(&self, prompt: &str) -> Option<BypassResponse> {
        let start = std::time::Instant::now();
        let trimmed = prompt.trim();

        // 1. JSON Validation Bypass
        if let Some(json_str) = Self::extract_json_query(trimmed) {
            let is_valid = serde_json::from_str::<serde_json::Value>(json_str).is_ok();
            let latency_us = start.elapsed().as_micros() as u64;
            return Some(BypassResponse {
                kind: BypassKind::JsonValidation,
                result: if is_valid {
                    "VALID_JSON".to_string()
                } else {
                    "INVALID_JSON".to_string()
                },
                latency_us,
                saved_vram_bytes: 40 * 1024 * 1024, // Saved 40 MB expert load
            });
        }

        // 2. Base / Hex Conversion Bypass
        if let Some((from_hex, val_str)) = Self::extract_base_conversion(trimmed) {
            let res = if from_hex {
                u64::from_str_radix(val_str.trim_start_matches("0x").trim_start_matches("0X"), 16)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|_| "ERR_INVALID_HEX".to_string())
            } else {
                val_str.parse::<u64>()
                    .map(|v| format!("0x{:X}", v))
                    .unwrap_or_else(|_| "ERR_INVALID_DEC".to_string())
            };
            let latency_us = start.elapsed().as_micros() as u64;
            return Some(BypassResponse {
                kind: BypassKind::BaseConversion,
                result: res,
                latency_us,
                saved_vram_bytes: 40 * 1024 * 1024,
            });
        }

        // 3. Arithmetic Bypass
        if let Some(expr) = Self::extract_arithmetic_expr(trimmed) {
            if let Some(val) = Self::eval_math_expr(expr) {
                let latency_us = start.elapsed().as_micros() as u64;
                return Some(BypassResponse {
                    kind: BypassKind::Arithmetic,
                    result: if val.fract() == 0.0 {
                        format!("{}", val as i64)
                    } else {
                        format!("{:.6}", val)
                    },
                    latency_us,
                    saved_vram_bytes: 40 * 1024 * 1024,
                });
            }
        }

        None
    }

    fn extract_json_query(s: &str) -> Option<&str> {
        let lower = s.to_lowercase();
        if lower.starts_with("validate json:") || lower.starts_with("is_valid_json:") {
            let idx = s.find(':')?;
            Some(s[idx + 1..].trim())
        } else if (s.starts_with('{') && s.ends_with('}')) || (s.starts_with('[') && s.ends_with(']')) {
            // Direct JSON string
            Some(s)
        } else {
            None
        }
    }

    fn extract_base_conversion(s: &str) -> Option<(bool, &str)> {
        let lower = s.to_lowercase();
        if lower.starts_with("hex to dec:") {
            let idx = s.find(':')?;
            Some((true, s[idx + 1..].trim()))
        } else if lower.starts_with("dec to hex:") {
            let idx = s.find(':')?;
            Some((false, s[idx + 1..].trim()))
        } else {
            None
        }
    }

    fn extract_arithmetic_expr(s: &str) -> Option<&str> {
        let lower = s.to_lowercase();
        let target = if lower.starts_with("calculate:") || lower.starts_with("eval:") {
            let idx = s.find(':')?;
            s[idx + 1..].trim()
        } else if lower.starts_with("what is ") && (lower.ends_with('?') || lower.ends_with('=')) {
            let without_prefix = &s[8..];
            without_prefix.trim_end_matches('?').trim_end_matches('=').trim()
        } else {
            s.trim_end_matches('=').trim()
        };

        // Ensure target looks like a pure math expression (numbers, whitespace, +, -, *, /, %, ^, (, ))
        if target.is_empty() {
            return None;
        }
        let is_math = target.chars().all(|c| {
            c.is_ascii_digit()
                || c == '.'
                || c == '+'
                || c == '-'
                || c == '*'
                || c == '/'
                || c == '%'
                || c == '^'
                || c == '('
                || c == ')'
                || c.is_whitespace()
        });

        // Require at least one operator and one digit
        let has_op = target.chars().any(|c| c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '^');
        let has_digit = target.chars().any(|c| c.is_ascii_digit());

        if is_math && has_op && has_digit {
            Some(target)
        } else {
            None
        }
    }

    /// Minimal recursive descent arithmetic evaluator with operator precedence (+, -, *, /, %, ^).
    fn eval_math_expr(expr: &str) -> Option<f64> {
        let mut tokens = Vec::new();
        let chars: Vec<char> = expr.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if c.is_ascii_digit() || c == '.' {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let num_str: String = chars[start..i].iter().collect();
                let num = num_str.parse::<f64>().ok()?;
                tokens.push(MathTok::Num(num));
            } else if c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '^' || c == '(' || c == ')' {
                tokens.push(MathTok::Op(c));
                i += 1;
            } else {
                return None;
            }
        }

        Self::parse_expression(&tokens, &mut 0)
    }

    fn parse_expression(tokens: &[MathTok], pos: &mut usize) -> Option<f64> {
        let mut left = Self::parse_term(tokens, pos)?;
        while *pos < tokens.len() {
            match tokens[*pos] {
                MathTok::Op('+') => {
                    *pos += 1;
                    let right = Self::parse_term(tokens, pos)?;
                    left += right;
                }
                MathTok::Op('-') => {
                    *pos += 1;
                    let right = Self::parse_term(tokens, pos)?;
                    left -= right;
                }
                _ => break,
            }
        }
        Some(left)
    }

    fn parse_term(tokens: &[MathTok], pos: &mut usize) -> Option<f64> {
        let mut left = Self::parse_factor(tokens, pos)?;
        while *pos < tokens.len() {
            match tokens[*pos] {
                MathTok::Op('*') => {
                    *pos += 1;
                    let right = Self::parse_factor(tokens, pos)?;
                    left *= right;
                }
                MathTok::Op('/') => {
                    *pos += 1;
                    let right = Self::parse_factor(tokens, pos)?;
                    if right == 0.0 {
                        return None;
                    }
                    left /= right;
                }
                MathTok::Op('%') => {
                    *pos += 1;
                    let right = Self::parse_factor(tokens, pos)?;
                    if right == 0.0 {
                        return None;
                    }
                    left %= right;
                }
                _ => break,
            }
        }
        Some(left)
    }

    fn parse_factor(tokens: &[MathTok], pos: &mut usize) -> Option<f64> {
        let base = Self::parse_primary(tokens, pos)?;
        if *pos < tokens.len() && tokens[*pos] == MathTok::Op('^') {
            *pos += 1;
            let exp = Self::parse_factor(tokens, pos)?;
            Some(base.powf(exp))
        } else {
            Some(base)
        }
    }

    fn parse_primary(tokens: &[MathTok], pos: &mut usize) -> Option<f64> {
        if *pos >= tokens.len() {
            return None;
        }
        match tokens[*pos] {
            MathTok::Num(n) => {
                *pos += 1;
                Some(n)
            }
            MathTok::Op('-') => {
                *pos += 1;
                let val = Self::parse_primary(tokens, pos)?;
                Some(-val)
            }
            MathTok::Op('(') => {
                *pos += 1;
                let val = Self::parse_expression(tokens, pos)?;
                if *pos < tokens.len() && tokens[*pos] == MathTok::Op(')') {
                    *pos += 1;
                    Some(val)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum MathTok {
    Num(f64),
    Op(char),
}

// ---------------------------------------------------------------------------
// TypeSafe-AI Jev Confidence Hook
// ---------------------------------------------------------------------------

/// Structured score result from TypeSafe-AI Jev discriminative classifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TypeSafeScore {
    pub choice: String,
    pub score: f32,
    pub confidence: f32,
    pub recommended_tau: f32,
    pub tier_recommendation: String,
}

/// Discriminative classification gateway hook modulating effort parameter tau_0.
#[derive(Clone, Debug, Default)]
pub struct TypeSafeConfidenceHook;

impl TypeSafeConfidenceHook {
    pub fn new() -> Self {
        Self
    }

    /// Evaluates prompt and intent, mapping confidence directly to execution parameter tau_0:
    /// - High confidence (>= 0.85) -> tau_0 = 0.05 (Mode A fast local execution).
    /// - Low confidence (< 0.50) -> clamps tau_0 = 0.0 (Mode E exact parity, full verification).
    /// - Moderate confidence -> interpolated tau in (0.0, 0.05).
    pub fn evaluate(&self, _prompt: &str, intent: &CognitiveIntent) -> TypeSafeScore {
        // Evaluate difficulty based on cognitive intent
        let difficulty = intent.reasoning * 0.4 + intent.uncertainty * 0.3 + intent.complexity * 0.3;
        let confidence = (1.0 - difficulty).clamp(0.05, 0.98);

        let choice = if intent.goal > 0.75 {
            "technical_code"
        } else if intent.reasoning > 0.75 {
            "rigorous_reasoning"
        } else {
            "conversational"
        };

        let recommended_tau = if confidence >= 0.85 {
            0.05 // Mode A: Fast early-exit permitted
        } else if confidence < 0.50 {
            0.00 // Mode E: Zero-tolerance exact numerical parity
        } else {
            0.05 * ((confidence - 0.50) / 0.35)
        };

        let tier_recommendation = if confidence >= 0.80 {
            "Tier1_InstantLocal".to_string()
        } else if confidence >= 0.50 {
            "Tier2_LocalMoE".to_string()
        } else {
            "Tier3_EscalationFallback".to_string()
        };

        TypeSafeScore {
            choice: choice.to_string(),
            score: (intent.goal * 2.0 - 1.0).clamp(-1.0, 1.0),
            confidence,
            recommended_tau,
            tier_recommendation,
        }
    }
}

// ---------------------------------------------------------------------------
// Self-Speculative LayerSkip Early Exit Controller
// ---------------------------------------------------------------------------

/// Early-exit action returned by LayerSkip controller.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerSkipDecision {
    Continue,
    ExitAndDraft {
        exit_layer: usize,
        draft_tokens: usize,
        estimated_flops_saved_pct: f32,
    },
}

/// Results of verifying speculative tokens drafted during early exit.
#[derive(Clone, Debug)]
pub struct LayerSkipVerification {
    pub accepted_tokens: Vec<u32>,
    pub verified_count: usize,
    pub speedup_ratio: f32,
}

/// Controller implementing Self-Speculative LayerSkip Early Exit.
///
/// Terminates deep transformer layer passes at intermediate layer l_exit = floor(0.55 * L)
/// when the polar conviction amplitude r_l = sqrt(alpha^2 + beta^2) has stabilized and System 1
/// reports high confidence. Drafts k speculative tokens and verifies them in a single batched pass.
#[derive(Clone, Debug)]
pub struct LayerSkipController {
    pub total_layers: usize,
    pub exit_layer: usize,
    pub min_confidence: f32,
    pub variance_threshold: f32,
    pub draft_tokens: usize,
}

impl LayerSkipController {
    pub fn new(total_layers: usize) -> Self {
        let exit_layer = ((total_layers as f32) * 0.55).floor() as usize;
        Self {
            total_layers,
            exit_layer: exit_layer.max(1),
            min_confidence: 0.70,
            variance_threshold: 0.03,
            draft_tokens: 4,
        }
    }

    /// Evaluate whether to trigger LayerSkip early exit at the current layer.
    pub fn evaluate_early_exit(
        &self,
        current_layer: usize,
        conviction_trajectory: &[f32],
        system1_confidence: f32,
    ) -> LayerSkipDecision {
        if current_layer != self.exit_layer {
            return LayerSkipDecision::Continue;
        }

        if system1_confidence < self.min_confidence {
            return LayerSkipDecision::Continue;
        }

        if conviction_trajectory.len() < 3 {
            return LayerSkipDecision::Continue;
        }

        // Compute amplitude stability across the last 3 layers
        let recent = &conviction_trajectory[conviction_trajectory.len() - 3..];
        let min_r = recent.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_r = recent.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = max_r - min_r;

        let mean_r: f32 = recent.iter().sum::<f32>() / 3.0;

        if range <= self.variance_threshold && mean_r >= 0.40 {
            let layers_skipped = self.total_layers - self.exit_layer;
            let flops_saved_pct = ((layers_skipped as f32) / (self.total_layers as f32)) * 100.0;
            LayerSkipDecision::ExitAndDraft {
                exit_layer: self.exit_layer,
                draft_tokens: self.draft_tokens,
                estimated_flops_saved_pct: flops_saved_pct,
            }
        } else {
            LayerSkipDecision::Continue
        }
    }

    /// Verify drafted tokens against ground truth logits from the single batched verification pass.
    pub fn verify_draft(
        &self,
        drafted: &[u32],
        ground_truth_logits: &[&[f32]],
    ) -> LayerSkipVerification {
        let mut accepted = Vec::new();
        let check_len = drafted.len().min(ground_truth_logits.len());

        for i in 0..check_len {
            let logits = ground_truth_logits[i];
            if logits.is_empty() {
                break;
            }
            // Greedy argmax
            let mut best_tok = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (tok_id, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = tok_id as u32;
                }
            }

            if best_tok == drafted[i] {
                accepted.push(drafted[i]);
            } else {
                // First mismatch halts speculative acceptance
                break;
            }
        }

        let verified_count = accepted.len();
        // Theoretical speedup: (1 + accepted) / (1 + verification_cost)
        let speedup_ratio = (1.0 + verified_count as f32) / 1.5;

        LayerSkipVerification {
            accepted_tokens: accepted,
            verified_count,
            speedup_ratio,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cognitive_intent_distance_and_projection() {
        let i1 = CognitiveIntent::new(0.9, 0.8, 0.2, 0.9, 0.7);
        let i2 = CognitiveIntent::new(0.9, 0.8, 0.2, 0.9, 0.7);
        assert_eq!(i1.distance(&i2), 0.0);
        assert!((i1.cosine_similarity(&i2) - 1.0).abs() < 1e-5);

        let i3 = CognitiveIntent::new(0.1, 0.2, 0.8, 0.1, 0.2);
        assert!(i1.distance(&i3) > 0.5);

        let proj = i1.project_to_direction(64, 42);
        assert_eq!(proj.len(), 64);
        let norm: f32 = proj.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_appraiser_distinguishes_code_from_chat() {
        let engine = CognitiveDirectionEngine::new();

        let code_prompt = "fn process_buffer(data: &[u8]) -> usize { let len = data.len(); len * 2 }";
        let code_intent = engine.appraise(code_prompt);
        assert!(code_intent.goal > 0.6);
        assert_eq!(code_intent.dominant_mode(), CognitiveMode::TechnicalImplementation);

        let chat_prompt = "Hello! How are you doing today? Just wanted to say hi.";
        let chat_intent = engine.appraise(chat_prompt);
        assert!(chat_intent.goal < 0.5);
        assert!(chat_intent.reasoning < 0.3);
        assert_eq!(chat_intent.dominant_mode(), CognitiveMode::ConversationalStandard);
    }

    #[test]
    fn test_appraiser_detects_rigorous_reasoning() {
        let engine = CognitiveDirectionEngine::new();
        let math_prompt = "Prove the theorem using Lyapunov stability. Step 1: Derive the matrix gradient. Step 2: Show the eigenvalues satisfy lambda < 0. Therefore, the invariant holds.";
        let math_intent = engine.appraise(math_prompt);
        assert!(math_intent.reasoning > 0.4);
        assert!(math_intent.goal > 0.6);
        assert_eq!(math_intent.dominant_mode(), CognitiveMode::RigorousAlgorithmic);
    }

    #[test]
    fn test_tool_bypass_evaluates_arithmetic_and_json() {
        let router = ToolBypassRouter::new();

        // 1. Math eval
        let math_res = router.try_bypass("calculate: (15 + 25) * 3 - 20 / 4");
        assert!(math_res.is_some());
        let res = math_res.unwrap();
        assert_eq!(res.kind, BypassKind::Arithmetic);
        assert_eq!(res.result, "115");
        // Verify sub-50ms execution even under unoptimized debug test profiling
        assert!(res.latency_us < 50_000);

        // 2. JSON validation
        let json_res = router.try_bypass("validate json: {\"name\": \"jev\", \"active\": true}");
        assert!(json_res.is_some());
        let j_res = json_res.unwrap();
        assert_eq!(j_res.kind, BypassKind::JsonValidation);
        assert_eq!(j_res.result, "VALID_JSON");

        let invalid_json = router.try_bypass("validate json: {\"name\": \"jev\", unclosed");
        assert!(invalid_json.is_some());
        assert_eq!(invalid_json.unwrap().result, "INVALID_JSON");

        // 3. Hex conversion
        let hex_res = router.try_bypass("hex to dec: 0xFF");
        assert!(hex_res.is_some());
        assert_eq!(hex_res.unwrap().result, "255");

        // 4. Non-bypass query returns None
        let normal_prompt = router.try_bypass("Explain how SwiGLU FFN interacts with Real Schur decomposition.");
        assert!(normal_prompt.is_none());
    }

    #[test]
    fn test_typesafe_confidence_hook_modulates_tau() {
        let hook = TypeSafeConfidenceHook::new();

        // High confidence conversational prompt
        let simple_intent = CognitiveIntent::new(0.2, 0.2, 0.1, 0.1, 0.1);
        let score_simple = hook.evaluate("Hello there", &simple_intent);
        assert!(score_simple.confidence >= 0.85);
        assert_eq!(score_simple.recommended_tau, 0.05); // Mode A

        // High difficulty algorithmic prompt
        let complex_intent = CognitiveIntent::new(0.9, 0.9, 0.8, 0.9, 0.9);
        let score_complex = hook.evaluate("Solve Lyapunov proof", &complex_intent);
        assert!(score_complex.confidence < 0.50);
        assert_eq!(score_complex.recommended_tau, 0.0); // Mode E
    }

    #[test]
    fn test_layerskip_controller_triggers_early_exit_and_verifies() {
        let total_layers = 32;
        let controller = LayerSkipController::new(total_layers);

        assert_eq!(controller.exit_layer, 17); // floor(32 * 0.55) = 17

        // Trajectory with high stability at layer 17: r = [0.85, 0.86, 0.85]
        let stable_trajectory = vec![0.4, 0.6, 0.75, 0.85, 0.86, 0.85];
        let decision = controller.evaluate_early_exit(17, &stable_trajectory, 0.90);

        match decision {
            LayerSkipDecision::ExitAndDraft { exit_layer, draft_tokens, estimated_flops_saved_pct } => {
                assert_eq!(exit_layer, 17);
                assert_eq!(draft_tokens, 4);
                assert!(estimated_flops_saved_pct > 40.0);
            }
            _ => panic!("Expected LayerSkip to trigger early exit"),
        }

        // Unstable trajectory should not trigger
        let unstable_trajectory = vec![0.4, 0.6, 0.85, 0.40, 0.90];
        let decision_unstable = controller.evaluate_early_exit(17, &unstable_trajectory, 0.90);
        assert_eq!(decision_unstable, LayerSkipDecision::Continue);

        // Verification pass test
        let drafted = vec![101, 102, 103, 104];
        let mut m0 = vec![0.0f32; 105]; m0[101] = 10.0;
        let mut m1 = vec![0.0f32; 105]; m1[102] = 10.0;
        let mut m2 = vec![0.0f32; 105]; m2[999 % 105] = 10.0; // mismatch at 3rd token
        let mut m3 = vec![0.0f32; 105]; m3[104] = 10.0;

        let ground_truth: Vec<&[f32]> = vec![&m0, &m1, &m2, &m3];
        let verif = controller.verify_draft(&drafted, &ground_truth);
        assert_eq!(verif.verified_count, 2); // Accepted first 2, stopped at 3rd
        assert_eq!(verif.accepted_tokens, vec![101, 102]);
    }
}

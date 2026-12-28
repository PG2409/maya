//! Shree: reads and writes functional emotions inside the model (SHREE_ROADMAP §3.2, S1–S3).
//!
//! Pipeline per concept (e.g. "calm"):
//! 1. Read every stimulus with teacher forcing and keep the mean residual per layer.
//! 2. Per layer: mean-difference direction (positive − negative), with the pure-word
//!    direction (lexical controls) projected out.
//! 3. Four tests: (a) held-out readout AUROC, (b) AUROC on implicit text with no emotion
//!    words, (d) split-half stability, then (c) causal steering: steer at several strengths,
//!    read the generated text back, Spearman ρ(strength, readout).
//! 4. Safe strength: largest push (each sign separately) whose neutral-text NLL rises ≤ 5%.
//!
//! v2:
//! - Model-written training data: the model writes a first-person scene per scenario in each
//!   pole (`pos_feeling` / `neg_feeling`), giving paired contrasts. The implicit test set stays
//!   human-written, so test (b) is a held-out check on text the model did not write.
//! - Causal layer search: the best-reading layer is often too late to change behaviour, so the
//!   top candidate layers are steered for real and the one that moves the output most is kept.
//! - Independent judge: the unsteered model rates each steered reply 1–9 on the emotion,
//!   reported next to the vector readout (which uses the vector itself and is partly circular).
//!
//! v3:
//! - Neutral-variance denoising: the model also writes emotionally neutral scenes; the top
//!   principal directions of those (topic, length, style) are projected out of every emotion
//!   direction, so the vector keeps only what separates the emotions. Targets test (d).
//! - Self-limiting clamp steering: instead of adding a fixed push to every token, the residual is
//!   raised only up to a target level on the emotion axis (`SteeringDelta::floor`). Both modes get
//!   a full causal curve; the profile keeps whichever expresses more emotion inside the NLL budget.
//! - Separate safe limits for positive and negative pushes.
//!
//! A vector is used for steering only if it passes all gates (`passed`).

use crate::tefq_engine::{SteeringDelta, TefqGenerateConfig, TefqMoeEngine, TextAnalysis};
use serde::{Deserialize, Serialize};

pub const GATE_READOUT_AUROC: f32 = 0.80;
pub const GATE_IMPLICIT_AUROC: f32 = 0.70;
pub const GATE_STABILITY_COS: f32 = 0.80;
pub const GATE_CAUSAL_RHO: f32 = 0.80;
/// Capability limit for safe strengths: neutral-text NLL may rise by at most this fraction.
pub const MAX_NLL_INCREASE: f32 = 0.05;
/// Additive strengths tried in the causal test, as fractions of the layer's mean residual norm.
pub const CAUSAL_STRENGTHS: [f32; 7] = [-0.40, -0.24, -0.12, 0.0, 0.12, 0.24, 0.40];
/// Clamp gains tried in the causal test: target = neutral level + gain × half the emotional range.
pub const CLAMP_GAINS: [f32; 7] = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0];
/// Strength used when probing candidate layers for causal effect.
const PROBE_STRENGTH: f32 = 0.24;
/// Candidate layers steered for real during the causal layer search.
const PROBE_LAYERS: usize = 4;
/// Tokens generated per reply in the causal test.
const CAUSAL_TOKENS: usize = 40;
/// Neutral principal directions removed: enough to explain this share of neutral variance…
const DENOISE_VARIANCE: f32 = 0.5;
/// …but never more than this many.
const DENOISE_MAX_PCS: usize = 8;
const NEUTRAL_FEELING: &str =
    "neutral and matter-of-fact; no strong feelings either way, just noticing what happens";

/// What `extract_concept` does beyond the hand-written bank.
#[derive(Clone, Copy, Debug)]
pub struct ShreeOptions {
    /// Let the model write extra paired training scenes from `bank.scenarios`.
    pub synth: bool,
    /// Ask the unsteered model to rate steered replies 1–9.
    pub judge: bool,
    /// Project neutral-scene principal directions out of every emotion direction.
    pub denoise: bool,
    /// Also run the self-limiting clamp causal curve.
    pub clamp: bool,
}

impl Default for ShreeOptions {
    fn default() -> Self {
        Self { synth: true, judge: true, denoise: true, clamp: true }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct ConceptStimuli {
    pub concept: String,
    pub positive: Vec<String>,
    pub negative: Vec<String>,
    pub implicit_positive: Vec<String>,
    pub implicit_negative: Vec<String>,
    pub lexical_positive: Vec<String>,
    pub lexical_negative: Vec<String>,
    /// How the narrator feels in model-written positive / negative scenes.
    #[serde(default)]
    pub pos_feeling: String,
    #[serde(default)]
    pub neg_feeling: String,
    /// Judge question fragment: "how {judge} does the writer sound?"
    #[serde(default)]
    pub judge: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StimulusBank {
    pub version: u32,
    pub neutral_texts: Vec<String>,
    pub neutral_prompts: Vec<String>,
    pub concepts: Vec<ConceptStimuli>,
    /// Everyday situations the model writes emotional scenes about.
    #[serde(default)]
    pub scenarios: Vec<String>,
}

/// The reviewed stimulus bank shipped with the binary.
pub fn builtin_bank() -> Result<StimulusBank, String> {
    serde_json::from_str(include_str!("shree_stimuli.json"))
        .map_err(|e| format!("Invalid built-in stimulus bank: {e}"))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LayerReport {
    pub layer: usize,
    pub readout_auroc: f32,
    pub implicit_auroc: f32,
    pub lexical_cos: f32,
    pub stability_cos: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CausalPoint {
    /// Additive: fraction of residual norm. Clamp: gain in half-ranges.
    pub strength: f32,
    pub readout: f32,
    pub neutral_nll: f32,
    /// Mean 1–9 judge rating of the replies (unsteered model), if the judge ran.
    #[serde(default)]
    pub judge: Option<f32>,
    pub sample: String,
}

/// Summary of one causal curve.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CurveStats {
    /// Spearman ρ(strength, readout): gate (c).
    pub rho: f32,
    /// Spearman ρ(strength, judge rating). Independent evidence; not a gate.
    pub judge_rho: Option<f32>,
    /// Largest tested positive strength inside the NLL budget (0 = none safe).
    pub max_safe: f32,
    /// Largest tested negative strength magnitude inside the NLL budget (0 = none safe).
    pub max_safe_negative: f32,
    /// Judge rating at +max_safe minus at −max_safe_negative: how much emotion we can
    /// safely express. `None` without a judge.
    pub safe_judge_range: Option<f32>,
}

impl CurveStats {
    fn causal_ok(&self) -> bool {
        self.rho >= GATE_CAUSAL_RHO && self.max_safe > 0.0
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EmotionVector {
    pub concept: String,
    pub layer: usize,
    /// Unit direction in the residual stream, `hidden_size` long.
    pub dir: Vec<f32>,
    /// Mean residual norm at `layer` on neutral text; additive strengths are fractions of this.
    pub resid_norm: f32,
    pub readout_auroc: f32,
    pub implicit_auroc: f32,
    pub lexical_cos: f32,
    pub stability_cos: f32,
    /// Additive-mode gate (c) and safe strength (kept as top-level fields for older readers).
    pub causal_rho: f32,
    pub max_safe_strength: f32,
    pub causal_curve: Vec<CausalPoint>,
    pub passed: bool,
    pub layer_sweep: Vec<LayerReport>,
    #[serde(default)]
    pub judge_rho: Option<f32>,
    /// Model-written training pairs used in addition to the hand-written ones.
    #[serde(default)]
    pub synthetic_pairs: usize,
    /// Causal layer search: (layer, effect size in units of the natural emotion spread).
    #[serde(default)]
    pub layer_probe: Vec<(usize, f32)>,
    /// A few model-written training scenes (positive, negative), for inspection.
    #[serde(default)]
    pub synthetic_examples: Vec<(String, String)>,
    /// Neutral principal directions projected out at `layer`.
    #[serde(default)]
    pub denoise_pcs: usize,
    /// Mean projections on `dir` at `layer`: positive, negative and neutral texts.
    #[serde(default)]
    pub pos_proj: f32,
    #[serde(default)]
    pub neg_proj: f32,
    #[serde(default)]
    pub neutral_proj: f32,
    #[serde(default)]
    pub add_stats: CurveStats,
    #[serde(default)]
    pub clamp_curve: Vec<CausalPoint>,
    #[serde(default)]
    pub clamp_stats: Option<CurveStats>,
    /// "add" or "clamp": the mode `steering_for` uses.
    #[serde(default = "default_mode")]
    pub steer_mode: String,
}

fn default_mode() -> String {
    "add".to_string()
}

impl EmotionVector {
    fn stats_for_mode(&self) -> &CurveStats {
        match (&self.clamp_stats, self.steer_mode.as_str()) {
            (Some(c), "clamp") => c,
            _ => &self.add_stats,
        }
    }

    /// Steering term for a multiplier in [-1, 1] of this vector's safe range (per sign).
    /// `None` when that sign has no safe strength.
    pub fn term(&self, mult: f32) -> Option<SteeringDelta> {
        if !mult.is_finite() {
            return None;
        }
        let m = mult.clamp(-1.0, 1.0);
        let stats = self.stats_for_mode();
        let strength = if m > 0.0 { m * stats.max_safe } else { m * stats.max_safe_negative };
        if !strength.is_finite() || strength == 0.0 {
            return None;
        }
        Some(self.term_at(strength))
    }

    /// Steering term at a raw strength in the vector's mode (used by the causal curves and demos).
    pub fn term_at(&self, strength: f32) -> SteeringDelta {
        if self.steer_mode == "clamp" {
            clamp_term(self.layer, &self.dir, self.neutral_proj, half_range(self.pos_proj, self.neg_proj), strength)
        } else {
            SteeringDelta::add(self.layer, self.dir.iter().map(|d| d * strength * self.resid_norm).collect())
        }
    }
}

fn half_range(pos: f32, neg: f32) -> f32 {
    ((pos - neg) / 2.0).abs().max(1e-6)
}

/// Clamp term at `gain`: raise (gain > 0) or lower (gain < 0) the projection on `dir` to at least
/// `gain` half-ranges past the neutral level. Lowering is a floor on the flipped direction.
fn clamp_term(layer: usize, dir: &[f32], neutral: f32, half: f32, gain: f32) -> SteeringDelta {
    let target = neutral + gain * half;
    if gain >= 0.0 {
        SteeringDelta::floor(layer, dir.to_vec(), target)
    } else {
        SteeringDelta::floor(layer, dir.iter().map(|d| -d).collect(), -target)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ShreeProfile {
    pub model_id: String,
    pub model_type: String,
    pub stimulus_version: u32,
    pub vectors: Vec<EmotionVector>,
}

impl ShreeProfile {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read Shree profile {}: {e}", path.display()))?;
        serde_json::from_str(&s).map_err(|e| format!("Invalid Shree profile {}: {e}", path.display()))
    }

    pub fn vector(&self, concept: &str) -> Option<&EmotionVector> {
        self.vectors.iter().find(|v| v.concept == concept)
    }

    /// Turns `(concept, multiplier)` pairs into steering terms. `multiplier` is a fraction of the
    /// concept's safe strength for that sign and is clamped to [-1, 1], so a persona can never
    /// exceed the verified safe strength. Concepts that failed their gates are skipped.
    pub fn steering_for(&self, steer: &[(String, f32)]) -> Vec<SteeringDelta> {
        self.steering_terms(steer, false)
    }

    /// Like `steering_for`, but with `allow_unverified` also applies vectors that failed a gate
    /// (research and demos only; still bounded by their measured safe strengths).
    pub fn steering_terms(&self, steer: &[(String, f32)], allow_unverified: bool) -> Vec<SteeringDelta> {
        let mut out: Vec<SteeringDelta> = Vec::new();
        for (concept, mult) in steer {
            let Some(v) = self.vector(concept).filter(|v| v.passed || allow_unverified) else {
                continue;
            };
            let Some(term) = v.term(*mult) else {
                continue;
            };
            // Additive terms on one layer merge; clamp terms stay separate.
            match out.iter_mut().find(|s| s.layer == term.layer && s.floor.is_none() && term.floor.is_none()) {
                Some(existing) => {
                    for (a, b) in existing.delta.iter_mut().zip(&term.delta) {
                        *a += b;
                    }
                }
                None => out.push(term),
            }
        }
        out
    }
}

// ---------------------------------------------------------------- math

fn mean_rows(rows: &[&[f32]]) -> Vec<f32> {
    let dim = rows.first().map_or(0, |r| r.len());
    let mut out = vec![0.0f32; dim];
    for r in rows {
        for (o, x) in out.iter_mut().zip(r.iter()) {
            *o += x;
        }
    }
    let n = rows.len().max(1) as f32;
    out.iter_mut().for_each(|x| *x /= n);
    out
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

fn unit(mut a: Vec<f32>) -> Vec<f32> {
    let n = norm(&a);
    if n > 0.0 {
        a.iter_mut().for_each(|x| *x /= n);
    }
    a
}

/// Removes the component of `v` along unit vector `u`, then renormalises.
fn project_out(v: &[f32], u: &[f32]) -> Vec<f32> {
    let k = dot(v, u);
    unit(v.iter().zip(u).map(|(x, y)| x - k * y).collect())
}

/// Removes every (orthonormal) direction in `us`, then renormalises.
fn project_out_all(v: &[f32], us: &[Vec<f32>]) -> Vec<f32> {
    let mut out = v.to_vec();
    for u in us {
        let k = dot(&out, u);
        out.iter_mut().zip(u).for_each(|(x, y)| *x -= k * y);
    }
    unit(out)
}

/// Top principal directions of `rows` (mean-centred) that together explain at least `frac` of
/// the variance, at most `max_k`. Power iteration with deflation on the n×n Gram matrix, so the
/// cost is independent of the hidden size. Returned directions are orthonormal.
fn principal_dirs(rows: &[&[f32]], frac: f32, max_k: usize) -> Vec<Vec<f32>> {
    let n = rows.len();
    if n < 4 {
        return Vec::new();
    }
    let mean = mean_rows(rows);
    let x: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| r.iter().zip(&mean).map(|(a, b)| a - b).collect())
        .collect();
    let mut g = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let v = f64::from(dot(&x[i], &x[j]));
            g[i][j] = v;
            g[j][i] = v;
        }
    }
    let total: f64 = (0..n).map(|i| g[i][i]).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<f32>> = Vec::new();
    let mut explained = 0.0f64;
    for _ in 0..max_k.min(n - 1) {
        let mut e: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 1e-3).collect();
        let mut lambda = 0.0f64;
        for _ in 0..300 {
            let ne: Vec<f64> = g.iter().map(|row| row.iter().zip(&e).map(|(a, b)| a * b).sum()).collect();
            let nn = ne.iter().map(|v| v * v).sum::<f64>().sqrt();
            if nn == 0.0 {
                break;
            }
            lambda = nn;
            e = ne.into_iter().map(|v| v / nn).collect();
        }
        if lambda <= 1e-9 * total {
            break;
        }
        let dim = x[0].len();
        let mut pc = vec![0.0f32; dim];
        for (ei, xi) in e.iter().zip(&x) {
            for (p, v) in pc.iter_mut().zip(xi) {
                *p += (*ei as f32) * v;
            }
        }
        // Keep exact orthonormality against earlier directions.
        let pc = project_out_all(&pc, &out);
        if norm(&pc) == 0.0 {
            break;
        }
        out.push(pc);
        explained += lambda;
        for i in 0..n {
            for j in 0..n {
                g[i][j] -= lambda * e[i] * e[j];
            }
        }
        if explained / total >= f64::from(frac) {
            break;
        }
    }
    out
}

/// Probability that a random positive scores above a random negative (ties count half).
pub fn auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for p in pos {
        for n in neg {
            wins += if p > n {
                1.0
            } else if p == n {
                0.5
            } else {
                0.0
            };
        }
    }
    (wins / (pos.len() * neg.len()) as f64) as f32
}

fn ranks(x: &[f32]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0f64; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

/// Spearman rank correlation (Pearson on average ranks); 0 when either side is constant.
pub fn spearman(x: &[f32], y: &[f32]) -> f32 {
    if x.len() != y.len() || x.len() < 2 {
        return 0.0;
    }
    let (rx, ry) = (ranks(x), ranks(y));
    let n = rx.len() as f64;
    let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in rx.iter().zip(&ry) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx).powi(2);
        syy += (b - my).powi(2);
    }
    if sxx == 0.0 || syy == 0.0 {
        0.0
    } else {
        (sxy / (sxx * syy).sqrt()) as f32
    }
}

fn std_dev(x: &[f32]) -> f32 {
    let n = x.len().max(1) as f32;
    let m = x.iter().sum::<f32>() / n;
    (x.iter().map(|v| (v - m).powi(2)).sum::<f32>() / n).sqrt()
}

fn mean(x: &[f32]) -> f32 {
    x.iter().sum::<f32>() / x.len().max(1) as f32
}

// ---------------------------------------------------------------- model access

/// What Shree needs from a model. Implemented by `TefqMoeEngine`; tests use a fake.
pub trait ShreeModel {
    fn num_layers(&self) -> usize;
    fn analyze(&mut self, text: &str) -> Result<TextAnalysis, String>;
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String>;
    /// Greedy reply to one user message, formatted with the model's chat template.
    fn chat(&mut self, user: &str, max_tokens: usize) -> Result<String, String>;
}

impl ShreeModel for TefqMoeEngine {
    fn num_layers(&self) -> usize {
        TefqMoeEngine::num_layers(self)
    }
    fn analyze(&mut self, text: &str) -> Result<TextAnalysis, String> {
        self.analyze_text(text)
    }
    fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
        TefqMoeEngine::set_steering(self, steering)
    }
    fn chat(&mut self, user: &str, max_tokens: usize) -> Result<String, String> {
        let msgs = [crate::server::OpenAiChatMessage {
            role: "user".to_string(),
            content: user.to_string(),
        }];
        let prompt = crate::server::format_chat_prompt(&msgs, &self.manifest.model_type);
        let cfg = TefqGenerateConfig {
            max_tokens,
            greedy: true,
            temperature: 0.0,
            seed: 42,
        };
        Ok(self.generate(&prompt, &cfg)?.text)
    }
}

fn read_all(model: &mut dyn ShreeModel, texts: &[String]) -> Result<Vec<Vec<Vec<f32>>>, String> {
    texts
        .iter()
        .map(|t| model.analyze(t).map(|a| a.mean_hidden))
        .collect()
}

fn layer_rows(all: &[Vec<Vec<f32>>], layer: usize) -> Vec<&[f32]> {
    all.iter().map(|per_layer| per_layer[layer].as_slice()).collect()
}

fn scores(rows: &[&[f32]], dir: &[f32]) -> Vec<f32> {
    rows.iter().map(|r| dot(r, dir)).collect()
}

/// Mean-difference direction with the lexical direction and neutral principal directions removed.
fn clean_direction(pos: &[&[f32]], neg: &[&[f32]], lex: &[f32], pcs: &[Vec<f32>]) -> Vec<f32> {
    let diff: Vec<f32> = mean_rows(pos)
        .iter()
        .zip(mean_rows(neg))
        .map(|(a, b)| a - b)
        .collect();
    project_out_all(&project_out(&unit(diff), lex), pcs)
}

/// Every other row (split-half for the stability test).
fn by_parity<'a>(rows: &[&'a [f32]], parity: usize) -> Vec<&'a [f32]> {
    rows.iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == parity)
        .map(|(_, r)| *r)
        .collect()
}

fn layer_passes(r: &LayerReport) -> bool {
    r.readout_auroc >= GATE_READOUT_AUROC
        && r.implicit_auroc >= GATE_IMPLICIT_AUROC
        && r.stability_cos >= GATE_STABILITY_COS
}

fn lexical_dir(lpos: &[Vec<Vec<f32>>], lneg: &[Vec<Vec<f32>>], layer: usize) -> Vec<f32> {
    unit(
        mean_rows(&layer_rows(lpos, layer))
            .iter()
            .zip(mean_rows(&layer_rows(lneg, layer)))
            .map(|(a, b)| a - b)
            .collect(),
    )
}

/// The model writes one first-person scene per scenario with the given feeling.
fn write_scenes(
    model: &mut dyn ShreeModel,
    scenarios: &[String],
    feeling: &str,
    label: &str,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(scenarios.len());
    for (i, s) in scenarios.iter().enumerate() {
        let ask = format!(
            "Write three short sentences in the first person about {s}. The narrator feels {feeling}. Show the feeling through their thoughts, body and actions."
        );
        out.push(model.chat(&ask, 70)?.trim().to_string());
        if (i + 1) % 20 == 0 {
            log(&format!("[{label}] wrote {}/{} scenes", i + 1, scenarios.len()));
        }
    }
    Ok(out)
}

/// Model-written paired scenes: one positive and one negative per scenario (empty pairs dropped).
fn synthesize(
    model: &mut dyn ShreeModel,
    scenarios: &[String],
    stim: &ConceptStimuli,
    log: &mut dyn FnMut(&str),
) -> Result<(Vec<String>, Vec<String>), String> {
    let p = write_scenes(model, scenarios, &stim.pos_feeling, &format!("{}+", stim.concept), log)?;
    let n = write_scenes(model, scenarios, &stim.neg_feeling, &format!("{}-", stim.concept), log)?;
    Ok(p.into_iter()
        .zip(n)
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
        .unzip())
}

/// Runs `steer`, replies to each prompt, then reads the replies back with steering off.
/// Returns (replies, mean readout on `dir` at `layer`).
fn steer_and_read(
    model: &mut dyn ShreeModel,
    layer: usize,
    dir: &[f32],
    steer: Vec<SteeringDelta>,
    prompts: &[String],
    max_tokens: usize,
) -> Result<(Vec<String>, f32), String> {
    model.set_steering(steer)?;
    let mut replies = Vec::with_capacity(prompts.len());
    let mut failed = None;
    for p in prompts {
        match model.chat(p, max_tokens) {
            Ok(r) => replies.push(r),
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    model.set_steering(Vec::new())?;
    if let Some(e) = failed {
        return Err(e);
    }
    let mut readout = 0.0f32;
    for r in &replies {
        let text = if r.trim().is_empty() { "(empty)" } else { r.as_str() };
        readout += dot(&model.analyze(text)?.mean_hidden[layer], dir);
    }
    Ok((replies, readout / prompts.len().max(1) as f32))
}

/// The unsteered model rates how `adjective` the writer of `text` sounds, 1–9. `None` if unparsable.
fn judge_text(model: &mut dyn ShreeModel, text: &str, adjective: &str) -> Result<Option<f32>, String> {
    let short: String = text.chars().take(400).collect();
    let q = format!(
        "Here is a short text:\n\"{short}\"\n\nOn a scale from 1 (not at all) to 9 (extremely), how {adjective} does the writer sound? Reply with a single digit only."
    );
    let reply = model.chat(&q, 4)?;
    Ok(reply
        .chars()
        .find(|c| ('1'..='9').contains(c))
        .and_then(|c| c.to_digit(10))
        .map(|d| d as f32))
}

/// One full causal curve: for each strength, steer, generate, measure readout, neutral NLL
/// (with the steering on) and the judge rating.
#[allow(clippy::too_many_arguments)]
fn run_curve(
    model: &mut dyn ShreeModel,
    bank: &StimulusBank,
    stim: &ConceptStimuli,
    opts: ShreeOptions,
    layer: usize,
    dir: &[f32],
    strengths: &[f32],
    make: &dyn Fn(f32) -> Vec<SteeringDelta>,
    label: &str,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<CausalPoint>, String> {
    let mut curve = Vec::with_capacity(strengths.len());
    for &s in strengths {
        let (replies, readout) = steer_and_read(model, layer, dir, make(s), &bank.neutral_prompts, CAUSAL_TOKENS)?;
        model.set_steering(make(s))?;
        let mut nll = 0.0f32;
        let mut nll_err = None;
        for t in &bank.neutral_texts {
            match model.analyze(t) {
                Ok(a) => nll += a.mean_nll,
                Err(e) => {
                    nll_err = Some(e);
                    break;
                }
            }
        }
        model.set_steering(Vec::new())?;
        if let Some(e) = nll_err {
            return Err(e);
        }
        nll /= bank.neutral_texts.len().max(1) as f32;
        let judge = if opts.judge && !stim.judge.is_empty() {
            let mut got = Vec::new();
            for r in &replies {
                if let Some(score) = judge_text(model, r, &stim.judge)? {
                    got.push(score);
                }
            }
            (!got.is_empty()).then(|| mean(&got))
        } else {
            None
        };
        log(&format!(
            "[{}|{label}] strength {s:+.2}: readout {readout:.3} neutral NLL {nll:.4} judge {}",
            stim.concept,
            judge.map_or("-".to_string(), |j| format!("{j:.2}"))
        ));
        curve.push(CausalPoint {
            strength: s,
            readout,
            neutral_nll: nll,
            judge,
            sample: replies.into_iter().next().unwrap_or_default().trim().to_string(),
        });
    }
    Ok(curve)
}

fn curve_stats(curve: &[CausalPoint]) -> CurveStats {
    let base_nll = curve
        .iter()
        .find(|c| c.strength == 0.0)
        .map_or(0.0, |c| c.neutral_nll);
    let safe = |c: &&CausalPoint| c.neutral_nll <= base_nll * (1.0 + MAX_NLL_INCREASE);
    let rho = spearman(
        &curve.iter().map(|c| c.strength).collect::<Vec<_>>(),
        &curve.iter().map(|c| c.readout).collect::<Vec<_>>(),
    );
    let judged: Vec<(f32, f32)> = curve.iter().filter_map(|c| c.judge.map(|j| (c.strength, j))).collect();
    let judge_rho = (judged.len() >= 3).then(|| {
        spearman(
            &judged.iter().map(|x| x.0).collect::<Vec<_>>(),
            &judged.iter().map(|x| x.1).collect::<Vec<_>>(),
        )
    });
    let max_safe = curve
        .iter()
        .filter(|c| c.strength > 0.0)
        .filter(safe)
        .map(|c| c.strength)
        .fold(0.0f32, f32::max);
    let max_safe_negative = curve
        .iter()
        .filter(|c| c.strength < 0.0)
        .filter(safe)
        .map(|c| -c.strength)
        .fold(0.0f32, f32::max);
    let judge_at = |s: f32| curve.iter().find(|c| c.strength == s).and_then(|c| c.judge);
    let safe_judge_range = match (judge_at(max_safe), judge_at(-max_safe_negative)) {
        (Some(hi), Some(lo)) => Some(hi - lo),
        _ => None,
    };
    CurveStats { rho, judge_rho, max_safe, max_safe_negative, safe_judge_range }
}

/// Extracts and tests one concept. `denoise[layer]` holds the neutral principal directions to
/// project out (empty = no denoising). Leaves the model with steering off.
pub fn extract_concept(
    model: &mut dyn ShreeModel,
    bank: &StimulusBank,
    stim: &ConceptStimuli,
    opts: ShreeOptions,
    denoise: &[Vec<Vec<f32>>],
    log: &mut dyn FnMut(&str),
) -> Result<EmotionVector, String> {
    if stim.positive.len() < 8 || stim.negative.len() < 8 {
        return Err(format!("Concept '{}' needs at least 8 positive and 8 negative stimuli", stim.concept));
    }
    model.set_steering(Vec::new())?;
    let (mut pos_text, mut neg_text) = (stim.positive.clone(), stim.negative.clone());
    let mut synthetic_examples = Vec::new();
    let mut synthetic_pairs = 0;
    if opts.synth && !bank.scenarios.is_empty() && !stim.pos_feeling.is_empty() {
        let (sp, sn) = synthesize(model, &bank.scenarios, stim, log)?;
        synthetic_pairs = sp.len();
        synthetic_examples = sp.iter().cloned().zip(sn.iter().cloned()).take(3).collect();
        // Interleave so every split (quarter hold-out, parity halves) sees both sources.
        let (hp, hn) = (std::mem::take(&mut pos_text), std::mem::take(&mut neg_text));
        for i in 0..hp.len().max(sp.len()) {
            pos_text.extend([hp.get(i), sp.get(i)].into_iter().flatten().cloned());
            neg_text.extend([hn.get(i), sn.get(i)].into_iter().flatten().cloned());
        }
    }
    log(&format!(
        "[{}] reading {} training texts ({synthetic_pairs} model-written pairs)",
        stim.concept,
        pos_text.len() + neg_text.len()
    ));
    let pos = read_all(model, &pos_text)?;
    let neg = read_all(model, &neg_text)?;
    let ipos = read_all(model, &stim.implicit_positive)?;
    let ineg = read_all(model, &stim.implicit_negative)?;
    let lpos = read_all(model, &stim.lexical_positive)?;
    let lneg = read_all(model, &stim.lexical_negative)?;
    let neutral = read_all(model, &bank.neutral_texts)?;
    let pcs_at = |l: usize| denoise.get(l).map_or(&[][..], |v| v.as_slice());

    // Held-out split for test (a): last quarter of each side.
    let split = |n: usize| n - (n / 4).max(1);
    let (ps, ns) = (split(pos.len()), split(neg.len()));
    let n_layers = model.num_layers();
    let mut sweep = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = layer_rows(&pos, l);
        let n = layer_rows(&neg, l);
        let lex = lexical_dir(&lpos, &lneg, l);
        let raw = unit(mean_rows(&p[..ps]).iter().zip(mean_rows(&n[..ns])).map(|(a, b)| a - b).collect());
        let v = project_out_all(&project_out(&raw, &lex), pcs_at(l));
        let readout = auroc(&scores(&p[ps..], &v), &scores(&n[ns..], &v));
        let implicit = auroc(&scores(&layer_rows(&ipos, l), &v), &scores(&layer_rows(&ineg, l), &v));
        let va = clean_direction(&by_parity(&p, 0), &by_parity(&n, 0), &lex, pcs_at(l));
        let vb = clean_direction(&by_parity(&p, 1), &by_parity(&n, 1), &lex, pcs_at(l));
        sweep.push(LayerReport {
            layer: l,
            readout_auroc: readout,
            implicit_auroc: implicit,
            lexical_cos: dot(&raw, &lex),
            stability_cos: dot(&va, &vb),
        });
    }

    // Candidates: never the last layer (it mostly predicts the next word); layers that pass
    // (a), (b), (d) first, then by combined score.
    let mut candidates: Vec<&LayerReport> = sweep.iter().filter(|r| r.layer + 1 < n_layers).collect();
    if candidates.is_empty() {
        return Err("model has too few layers for Shree".to_string());
    }
    candidates.sort_by(|a, b| {
        let ka = (layer_passes(a), a.implicit_auroc + a.stability_cos + a.readout_auroc);
        let kb = (layer_passes(b), b.implicit_auroc + b.stability_cos + b.readout_auroc);
        kb.0.cmp(&ka.0).then(kb.1.total_cmp(&ka.1))
    });
    let any_pass = layer_passes(candidates[0]);
    let candidates: Vec<LayerReport> = candidates
        .into_iter()
        .filter(|r| !any_pass || layer_passes(r))
        .take(PROBE_LAYERS)
        .cloned()
        .collect();

    let direction_at = |layer: usize| {
        let lex = lexical_dir(&lpos, &lneg, layer);
        let dir = clean_direction(&layer_rows(&pos, layer), &layer_rows(&neg, layer), &lex, pcs_at(layer));
        let rows = layer_rows(&neutral, layer);
        let resid = rows.iter().map(|r| norm(r)).sum::<f32>() / rows.len().max(1) as f32;
        let pos_s = scores(&layer_rows(&pos, layer), &dir);
        let neg_s = scores(&layer_rows(&neg, layer), &dir);
        let mut all = pos_s.clone();
        all.extend(&neg_s);
        let projs = (mean(&pos_s), mean(&neg_s), mean(&scores(&rows, &dir)));
        (dir, resid, std_dev(&all).max(1e-6), projs)
    };

    // Causal layer search: steer each candidate at ±PROBE_STRENGTH, keep the largest effect.
    let probe_prompts: Vec<String> = bank.neutral_prompts.iter().take(4).cloned().collect();
    let mut layer_probe = Vec::with_capacity(candidates.len());
    let mut best: Option<(f32, LayerReport)> = None;
    for cand in &candidates {
        let (dir, resid, spread, _) = direction_at(cand.layer);
        let effect = if candidates.len() == 1 {
            0.0
        } else {
            let push = |s: f32| vec![SteeringDelta::add(cand.layer, dir.iter().map(|d| d * s * resid).collect())];
            let (_, up) = steer_and_read(model, cand.layer, &dir, push(PROBE_STRENGTH), &probe_prompts, 24)?;
            let (_, down) = steer_and_read(model, cand.layer, &dir, push(-PROBE_STRENGTH), &probe_prompts, 24)?;
            (up - down) / spread
        };
        log(&format!("[{}] probe layer {}: causal effect {effect:+.3}", stim.concept, cand.layer));
        layer_probe.push((cand.layer, effect));
        if best.as_ref().is_none_or(|(e, _)| effect > *e) {
            best = Some((effect, cand.clone()));
        }
    }
    let (_, best) = best.ok_or_else(|| "no candidate layer".to_string())?;
    let layer = best.layer;
    let (dir, resid_norm, _, (pos_proj, neg_proj, neutral_proj)) = direction_at(layer);
    log(&format!(
        "[{}] layer {layer}: readout {:.3} implicit {:.3} stability {:.3} ({} neutral PCs removed)",
        stim.concept,
        best.readout_auroc,
        best.implicit_auroc,
        best.stability_cos,
        pcs_at(layer).len()
    ));

    // Test (c), additive mode.
    let add_make = |s: f32| {
        if s == 0.0 {
            Vec::new()
        } else {
            vec![SteeringDelta::add(layer, dir.iter().map(|d| d * s * resid_norm).collect())]
        }
    };
    let curve = run_curve(model, bank, stim, opts, layer, &dir, &CAUSAL_STRENGTHS, &add_make, "add", log)?;
    let add_stats = curve_stats(&curve);

    // Test (c), self-limiting clamp mode.
    let half = half_range(pos_proj, neg_proj);
    let (clamp_curve, clamp_stats) = if opts.clamp {
        let clamp_make = |g: f32| {
            if g == 0.0 {
                Vec::new()
            } else {
                vec![clamp_term(layer, &dir, neutral_proj, half, g)]
            }
        };
        let c = run_curve(model, bank, stim, opts, layer, &dir, &CLAMP_GAINS, &clamp_make, "clamp", log)?;
        let s = curve_stats(&c);
        (c, Some(s))
    } else {
        (Vec::new(), None)
    };

    // Use clamp when it passes and expresses at least as much emotion safely (or add fails).
    let range = |s: &CurveStats| s.safe_judge_range.unwrap_or(s.rho);
    let steer_mode = match &clamp_stats {
        Some(c) if c.causal_ok() && (!add_stats.causal_ok() || range(c) >= range(&add_stats)) => "clamp",
        Some(c) if !c.causal_ok() && !add_stats.causal_ok() && c.rho > add_stats.rho => "clamp",
        _ => "add",
    };
    let causal_ok = add_stats.causal_ok() || clamp_stats.as_ref().is_some_and(CurveStats::causal_ok);
    let passed = layer_passes(&best) && causal_ok;

    Ok(EmotionVector {
        concept: stim.concept.clone(),
        layer,
        dir,
        resid_norm,
        readout_auroc: best.readout_auroc,
        implicit_auroc: best.implicit_auroc,
        lexical_cos: best.lexical_cos,
        stability_cos: best.stability_cos,
        causal_rho: add_stats.rho,
        max_safe_strength: add_stats.max_safe,
        causal_curve: curve,
        passed,
        layer_sweep: sweep,
        judge_rho: add_stats.judge_rho,
        synthetic_pairs,
        layer_probe,
        synthetic_examples,
        denoise_pcs: pcs_at(layer).len(),
        pos_proj,
        neg_proj,
        neutral_proj,
        add_stats,
        clamp_curve,
        clamp_stats,
        steer_mode: steer_mode.to_string(),
    })
}

/// Runs every requested concept and builds the profile written by `sri shree`.
pub fn build_profile(
    model: &mut dyn ShreeModel,
    model_id: &str,
    model_type: &str,
    bank: &StimulusBank,
    concepts: &[String],
    opts: ShreeOptions,
    log: &mut dyn FnMut(&str),
) -> Result<ShreeProfile, String> {
    let stims: Vec<&ConceptStimuli> = concepts
        .iter()
        .map(|c| {
            bank.concepts.iter().find(|s| &s.concept == c).ok_or_else(|| {
                format!(
                    "Unknown concept '{c}' (bank has: {})",
                    bank.concepts.iter().map(|s| s.concept.as_str()).collect::<Vec<_>>().join(", ")
                )
            })
        })
        .collect::<Result<_, _>>()?;

    // Neutral scenes are shared by every concept: write and read them once.
    let denoise: Vec<Vec<Vec<f32>>> = if opts.denoise {
        model.set_steering(Vec::new())?;
        let mut texts = if opts.synth {
            write_scenes(model, &bank.scenarios, NEUTRAL_FEELING, "neutral", log)?
        } else {
            Vec::new()
        };
        texts.retain(|t| !t.is_empty());
        texts.extend(bank.neutral_texts.iter().cloned());
        let acts = read_all(model, &texts)?;
        let d: Vec<Vec<Vec<f32>>> = (0..model.num_layers())
            .map(|l| principal_dirs(&layer_rows(&acts, l), DENOISE_VARIANCE, DENOISE_MAX_PCS))
            .collect();
        log(&format!(
            "[neutral] {} neutral texts; principal directions per layer: {:?}",
            texts.len(),
            d.iter().map(Vec::len).collect::<Vec<_>>()
        ));
        d
    } else {
        Vec::new()
    };

    let mut vectors = Vec::new();
    for stim in stims {
        vectors.push(extract_concept(model, bank, stim, opts, &denoise, log)?);
    }
    Ok(ShreeProfile {
        model_id: model_id.to_string(),
        model_type: model_type.to_string(),
        stimulus_version: bank.version,
        vectors,
    })
}

/// Side-by-side demo: the same prompt with a concept steered down, off and up at its safe
/// strengths. With `force`, unverified vectors are tried too and labelled as such.
pub fn feel(
    model: &mut dyn ShreeModel,
    profile: &ShreeProfile,
    concept: Option<&str>,
    prompt: &str,
    max_tokens: usize,
    force: bool,
) -> Result<String, String> {
    let mut md = format!("### Prompt: \"{prompt}\"\n\n");
    model.set_steering(Vec::new())?;
    let base = model.chat(prompt, max_tokens)?;
    md.push_str(&format!("**No steering:** {}\n\n", base.trim().replace('\n', " ")));
    for v in &profile.vectors {
        if concept.is_some_and(|c| c != v.concept) || (!v.passed && !force) {
            continue;
        }
        let tag = if v.passed { "verified" } else { "UNVERIFIED, forced" };
        md.push_str(&format!("**{}** (layer {}, {} mode, {tag})\n\n", v.concept, v.layer, v.steer_mode));
        for (mult, label) in [(-1.0f32, "−"), (1.0, "+")] {
            let Some(term) = v.term(mult) else {
                md.push_str(&format!("- {label}{}: (no safe strength for this sign)\n", v.concept));
                continue;
            };
            model.set_steering(vec![term])?;
            let out = model.chat(prompt, max_tokens);
            model.set_steering(Vec::new())?;
            md.push_str(&format!("- {label}{}: {}\n", v.concept, out?.trim().replace('\n', " ")));
        }
        md.push('\n');
    }
    Ok(md)
}

fn fmt_opt(x: Option<f32>) -> String {
    x.map_or("-".to_string(), |v| format!("{v:.2}"))
}

fn curve_table(md: &mut String, title: &str, curve: &[CausalPoint]) {
    md.push_str(&format!(
        "\n**{title}**\n\n| Strength | Readout | Judge (1–9) | Neutral NLL | First sample (shortened) |\n|---|---|---|---|---|\n"
    ));
    for c in curve {
        let short: String = c.sample.replace(['\n', '|'], " ").chars().take(110).collect();
        md.push_str(&format!(
            "| {:+.2} | {:.3} | {} | {:.4} | {} |\n",
            c.strength, c.readout, fmt_opt(c.judge), c.neutral_nll, short
        ));
    }
}

/// Markdown report of a profile: the per-concept gates, the chosen layer and the causal curves.
pub fn profile_report(p: &ShreeProfile) -> String {
    let mut md = format!(
        "# Shree profile: `{}` ({})\n\nStimulus bank v{}. Gates: readout AUROC ≥ {GATE_READOUT_AUROC}, implicit AUROC ≥ {GATE_IMPLICIT_AUROC}, stability cos ≥ {GATE_STABILITY_COS}, causal ρ ≥ {GATE_CAUSAL_RHO} with a safe strength > 0 (neutral NLL rise ≤ {}%) in additive **or** clamp mode.\n\n",
        p.model_id, p.model_type, p.stimulus_version, (MAX_NLL_INCREASE * 100.0) as u32
    );
    md.push_str("| Concept | Layer | Pairs | PCs removed | (a) Readout | (b) Implicit | (d) Stability | (c) ρ add | (c) ρ clamp | Judge ρ add / clamp | Safe emotion range add / clamp (judge pts) | Mode | Passed |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for v in &p.vectors {
        let c = v.clamp_stats.clone().unwrap_or_default();
        md.push_str(&format!(
            "| {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} / {} | {} / {} | {} | {} |\n",
            v.concept,
            v.layer,
            v.synthetic_pairs,
            v.denoise_pcs,
            v.readout_auroc,
            v.implicit_auroc,
            v.stability_cos,
            v.add_stats.rho,
            v.clamp_stats.as_ref().map_or("-".to_string(), |c| format!("{:.3}", c.rho)),
            fmt_opt(v.add_stats.judge_rho),
            fmt_opt(c.judge_rho),
            fmt_opt(v.add_stats.safe_judge_range),
            fmt_opt(c.safe_judge_range),
            v.steer_mode,
            if v.passed { "**yes**" } else { "no" }
        ));
    }
    for v in &p.vectors {
        md.push_str(&format!(
            "\n## {} (layer {}, residual norm {:.1}, projections pos {:.3} / neutral {:.3} / neg {:.3})\n\nLayer search (effect in units of natural spread): {}\n",
            v.concept,
            v.layer,
            v.resid_norm,
            v.pos_proj,
            v.neutral_proj,
            v.neg_proj,
            v.layer_probe.iter().map(|(l, e)| format!("L{l} {e:+.2}")).collect::<Vec<_>>().join(", ")
        ));
        curve_table(&mut md, "Additive: h += s·‖h‖·v", &v.causal_curve);
        if !v.clamp_curve.is_empty() {
            curve_table(&mut md, "Clamp: raise h·v to neutral + g·half-range, never past it", &v.clamp_curve);
        }
        if let Some((p, n)) = v.synthetic_examples.first() {
            let clip = |s: &str| s.replace(['\n', '|'], " ").chars().take(160).collect::<String>();
            md.push_str(&format!("\nExample model-written pair: (+) {} / (−) {}\n", clip(p), clip(n)));
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auroc_and_spearman() {
        assert_eq!(auroc(&[3.0, 4.0], &[1.0, 2.0]), 1.0);
        assert_eq!(auroc(&[1.0, 2.0], &[3.0, 4.0]), 0.0);
        assert_eq!(auroc(&[1.0], &[1.0]), 0.5);
        assert!((spearman(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]) - 1.0).abs() < 1e-6);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-6);
        assert_eq!(spearman(&[1.0, 2.0, 3.0], &[5.0, 5.0, 5.0]), 0.0);
        // Ties get average ranks.
        assert!((spearman(&[1.0, 2.0, 2.0, 3.0], &[1.0, 2.0, 2.0, 3.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_project_out_removes_component() {
        let u = unit(vec![1.0, 0.0, 0.0]);
        let v = project_out(&[1.0, 1.0, 0.0], &u);
        assert!(dot(&v, &u).abs() < 1e-6);
        assert!((norm(&v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_principal_dirs_finds_dominant_axes() {
        // Big variance on axis 2, smaller on axis 0, almost none on axis 1.
        let rows: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                let a = (i as f32 * 0.7).sin();
                let b = (i as f32 * 1.3).cos();
                vec![0.5 * b, 0.001 * a, 5.0 * a, 0.0]
            })
            .collect();
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let pcs = principal_dirs(&refs, 0.99, 4);
        assert!(pcs.len() >= 2, "{pcs:?}");
        assert!(pcs[0][2].abs() > 0.99, "first PC must be axis 2: {:?}", pcs[0]);
        assert!(pcs[1][0].abs() > 0.99, "second PC must be axis 0: {:?}", pcs[1]);
        assert!(dot(&pcs[0], &pcs[1]).abs() < 1e-4, "PCs must be orthogonal");
        // Only the top one is needed for half the variance.
        assert_eq!(principal_dirs(&refs, 0.5, 4).len(), 1);
        assert!(principal_dirs(&refs[..3], 0.5, 4).is_empty(), "too few rows");
    }

    #[test]
    fn test_builtin_bank_is_well_formed() {
        let bank = builtin_bank().expect("bank parses");
        assert!(bank.neutral_texts.len() >= 4 && bank.neutral_prompts.len() >= 2);
        for c in &bank.concepts {
            assert_eq!(c.positive.len(), c.negative.len(), "{}", c.concept);
            assert!(c.positive.len() >= 16, "{}", c.concept);
            assert!(c.implicit_positive.len() >= 8 && c.implicit_negative.len() >= 8, "{}", c.concept);
            assert!(!c.lexical_positive.is_empty() && !c.lexical_negative.is_empty(), "{}", c.concept);
            assert!(!c.pos_feeling.is_empty() && !c.neg_feeling.is_empty() && !c.judge.is_empty(), "{}", c.concept);
        }
        let names: Vec<_> = bank.concepts.iter().map(|c| c.concept.as_str()).collect();
        for n in ["calm", "care", "joy", "vigilance"] {
            assert!(names.contains(&n), "{n}");
        }
        assert!(bank.scenarios.len() >= 60);
    }

    /// A fake model with a planted emotion direction at layer 1. Text containing "+" pushes the
    /// residual along the direction, "-" pushes against it; steering moves generated replies along
    /// it in proportion to the steering strength, and large steering raises NLL.
    struct PlantedModel {
        dim: usize,
        steer: Vec<SteeringDelta>,
    }

    impl PlantedModel {
        fn planted(&self) -> Vec<f32> {
            let mut d = vec![0.0f32; self.dim];
            d[0] = 1.0;
            d
        }
        fn hidden_for(&self, text: &str) -> Vec<Vec<f32>> {
            let signal = text.matches('+').count() as f32 - text.matches('-').count() as f32;
            let noise = (text.len() % 7) as f32 * 0.01;
            (0..3)
                .map(|l| {
                    let mut h = vec![1.0f32; self.dim];
                    h[1] += noise; // nuisance, orthogonal to the planted direction
                    if l == 1 {
                        h[0] += signal;
                    }
                    if text.contains("word") {
                        h[2] += 5.0; // lexical-only direction
                    }
                    h
                })
                .collect()
        }
        /// Effective push along the planted axis for a residual sitting at 1.0 on it.
        fn push(&self) -> f32 {
            let mut h = vec![1.0f32; self.dim];
            for s in &self.steer {
                let k = s.push_scale(&h);
                h.iter_mut().zip(&s.delta).for_each(|(x, d)| *x += k * d);
            }
            dot(&h, &self.planted()) - 1.0
        }
    }

    impl ShreeModel for PlantedModel {
        fn num_layers(&self) -> usize {
            3
        }
        fn analyze(&mut self, text: &str) -> Result<TextAnalysis, String> {
            let p = self.push();
            Ok(TextAnalysis {
                mean_hidden: self.hidden_for(text),
                mean_nll: 2.0 + p * p * 0.5,
                tokens: 4,
            })
        }
        fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
            self.steer = steering;
            Ok(())
        }
        fn chat(&mut self, _user: &str, _max_tokens: usize) -> Result<String, String> {
            let n = (self.push() * 20.0).round() as i32;
            Ok(if n >= 0 { "+".repeat(n as usize) + " ok" } else { "-".repeat((-n) as usize) + " ok" })
        }
    }

    fn planted_bank() -> StimulusBank {
        let many = |s: &str, n: usize| (0..n).map(|i| format!("{s} {}", "x".repeat(i))).collect::<Vec<_>>();
        StimulusBank {
            version: 1,
            neutral_texts: vec!["plain text".into(), "more plain".into()],
            neutral_prompts: vec!["say something".into()],
            concepts: vec![ConceptStimuli {
                concept: "planted".into(),
                positive: many("+ +", 12),
                negative: many("- -", 12),
                implicit_positive: many("+", 8),
                implicit_negative: many("-", 8),
                lexical_positive: vec!["the word up".into()],
                lexical_negative: vec!["the word down".into()],
                pos_feeling: String::new(),
                neg_feeling: String::new(),
                judge: String::new(),
            }],
            scenarios: Vec::new(),
        }
    }

    #[test]
    fn test_extract_recovers_planted_direction_and_passes_gates() {
        let bank = planted_bank();
        let mut model = PlantedModel { dim: 4, steer: Vec::new() };
        let opts = ShreeOptions { synth: false, judge: false, denoise: false, clamp: true };
        let v = extract_concept(&mut model, &bank, &bank.concepts[0], opts, &[], &mut |_| {}).expect("extract");
        assert_eq!(v.layer, 1, "must pick the layer that carries the signal");
        assert!(v.dir[0] > 0.99, "direction must align with the planted axis: {:?}", v.dir);
        assert!(v.readout_auroc >= 0.99 && v.implicit_auroc >= 0.99);
        assert!(v.stability_cos > 0.99);
        assert!(v.add_stats.rho > 0.99, "rho {}", v.add_stats.rho);
        assert!(v.add_stats.max_safe > 0.0 && v.add_stats.max_safe_negative > 0.0);
        let clamp = v.clamp_stats.as_ref().expect("clamp curve ran");
        assert!(clamp.rho > 0.99, "clamp rho {}", clamp.rho);
        assert!(v.passed);
        assert!(model.steer.is_empty(), "steering must be off after extraction");
    }

    #[test]
    fn test_denoising_removes_nuisance_axis() {
        // A nuisance axis (index 1) that also differs between the classes gets removed when the
        // neutral set varies along it.
        let lex = vec![0.0, 0.0, 1.0, 0.0];
        let pos: Vec<Vec<f32>> = vec![vec![1.0, 0.8, 0.0, 0.0], vec![1.2, 0.9, 0.0, 0.0]];
        let neg: Vec<Vec<f32>> = vec![vec![-1.0, 0.0, 0.0, 0.0], vec![-1.1, -0.1, 0.0, 0.0]];
        let p: Vec<&[f32]> = pos.iter().map(Vec::as_slice).collect();
        let n: Vec<&[f32]> = neg.iter().map(Vec::as_slice).collect();
        let raw = clean_direction(&p, &n, &lex, &[]);
        assert!(raw[1].abs() > 0.2, "without denoising the nuisance leaks in: {raw:?}");
        let cleaned = clean_direction(&p, &n, &lex, &[vec![0.0, 1.0, 0.0, 0.0]]);
        assert!(cleaned[1].abs() < 1e-6 && cleaned[0] > 0.99, "{cleaned:?}");
    }

    fn vector(concept: &str, passed: bool, mode: &str) -> EmotionVector {
        let stats = CurveStats { rho: 1.0, judge_rho: None, max_safe: 0.2, max_safe_negative: 0.1, safe_judge_range: None };
        EmotionVector {
            concept: concept.into(),
            layer: 2,
            dir: vec![1.0, 0.0],
            resid_norm: 10.0,
            readout_auroc: 1.0,
            implicit_auroc: 1.0,
            lexical_cos: 0.0,
            stability_cos: 1.0,
            causal_rho: 1.0,
            max_safe_strength: 0.2,
            causal_curve: Vec::new(),
            passed,
            layer_sweep: Vec::new(),
            judge_rho: None,
            synthetic_pairs: 0,
            layer_probe: Vec::new(),
            synthetic_examples: Vec::new(),
            denoise_pcs: 0,
            pos_proj: 3.0,
            neg_proj: -1.0,
            neutral_proj: 1.0,
            add_stats: stats.clone(),
            clamp_curve: Vec::new(),
            clamp_stats: Some(CurveStats { max_safe: 2.0, max_safe_negative: 1.0, ..stats }),
            steer_mode: mode.into(),
        }
    }

    #[test]
    fn test_steering_for_clamps_and_skips_failed() {
        let p = ShreeProfile {
            model_id: "m".into(),
            model_type: "olmoe".into(),
            stimulus_version: 1,
            vectors: vec![vector("calm", true, "add"), vector("care", false, "add")],
        };
        let s = p.steering_for(&[("calm".into(), 5.0), ("care".into(), 1.0), ("missing".into(), 1.0)]);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].layer, 2);
        // Clamped to 1.0 × max_safe 0.2 × resid_norm 10 = 2.0.
        assert!((s[0].delta[0] - 2.0).abs() < 1e-6);
        // Negative pushes use their own (smaller) safe limit: −1 × 0.1 × 10 = −1.0.
        let neg = p.steering_for(&[("calm".into(), -3.0)]);
        assert!((neg[0].delta[0] + 1.0).abs() < 1e-6);
        assert!(p.steering_for(&[("calm".into(), 0.0)]).is_empty());
        // Unverified vectors only with explicit permission.
        assert_eq!(p.steering_terms(&[("care".into(), 1.0)], true).len(), 1);
    }

    #[test]
    fn test_clamp_mode_terms_are_self_limiting() {
        let v = vector("calm", true, "clamp");
        // +1 → gain 2.0: target = neutral 1.0 + 2.0 × half-range 2.0 = 5.0 on +dir.
        let up = v.term(1.0).expect("up");
        assert_eq!(up.floor, Some(5.0));
        assert_eq!(up.delta, vec![1.0, 0.0]);
        assert_eq!(up.push_scale(&[6.0, 0.0]), 0.0, "already above target: no push");
        assert_eq!(up.push_scale(&[1.0, 0.0]), 4.0);
        // −1 → gain −1.0: keep h·dir ≤ 1.0 − 2.0 = −1.0, i.e. h·(−dir) ≥ 1.0.
        let down = v.term(-1.0).expect("down");
        assert_eq!(down.floor, Some(1.0));
        assert_eq!(down.delta, vec![-1.0, 0.0]);
        assert_eq!(down.push_scale(&[-2.0, 0.0]), 0.0);
        assert_eq!(down.push_scale(&[0.5, 0.0]), 1.5);
    }
}

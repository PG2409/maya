//! Shree: reads and writes functional emotions inside the model (SHREE_ROADMAP §3.2, S1–S3).
//!
//! Pipeline per concept (e.g. "calm"):
//! 1. Read every stimulus with teacher forcing and keep the mean residual per layer.
//! 2. Per layer: mean-difference direction (positive − negative), with the pure-word
//!    direction (lexical controls) projected out.
//! 3. Four tests: (a) held-out readout AUROC, (b) AUROC on implicit text with no emotion
//!    words, (d) split-half stability, then (c) causal steering: steer at several strengths,
//!    read the generated text back, Spearman ρ(strength, readout).
//! 4. `max_safe_strength`: largest strength whose neutral-text NLL rises by ≤ 5%.
//!
//! A vector is used for steering only if it passes all gates (`passed`).

use crate::tefq_engine::{SteeringDelta, TefqGenerateConfig, TefqMoeEngine, TextAnalysis};
use serde::{Deserialize, Serialize};

pub const GATE_READOUT_AUROC: f32 = 0.80;
pub const GATE_IMPLICIT_AUROC: f32 = 0.70;
pub const GATE_STABILITY_COS: f32 = 0.80;
pub const GATE_CAUSAL_RHO: f32 = 0.80;
/// Capability limit for `max_safe_strength`: neutral-text NLL may rise by at most this fraction.
pub const MAX_NLL_INCREASE: f32 = 0.05;
/// Steering strengths tried in the causal test, as fractions of the layer's mean residual norm.
pub const CAUSAL_STRENGTHS: [f32; 7] = [-0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24];

#[derive(Clone, Debug, Deserialize)]
pub struct ConceptStimuli {
    pub concept: String,
    pub positive: Vec<String>,
    pub negative: Vec<String>,
    pub implicit_positive: Vec<String>,
    pub implicit_negative: Vec<String>,
    pub lexical_positive: Vec<String>,
    pub lexical_negative: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StimulusBank {
    pub version: u32,
    pub neutral_texts: Vec<String>,
    pub neutral_prompts: Vec<String>,
    pub concepts: Vec<ConceptStimuli>,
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
    pub strength: f32,
    pub readout: f32,
    pub neutral_nll: f32,
    pub sample: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EmotionVector {
    pub concept: String,
    pub layer: usize,
    /// Unit direction in the residual stream, `hidden_size` long.
    pub dir: Vec<f32>,
    /// Mean residual norm at `layer` on neutral text; strengths are fractions of this.
    pub resid_norm: f32,
    pub readout_auroc: f32,
    pub implicit_auroc: f32,
    pub lexical_cos: f32,
    pub stability_cos: f32,
    pub causal_rho: f32,
    /// Largest tested strength (fraction of `resid_norm`) with neutral NLL increase ≤ 5%.
    pub max_safe_strength: f32,
    pub causal_curve: Vec<CausalPoint>,
    pub passed: bool,
    pub layer_sweep: Vec<LayerReport>,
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
    /// concept's `max_safe_strength` and is clamped to [-1, 1], so a persona can never exceed the
    /// verified safe strength. Concepts that failed their gates are skipped, never applied.
    pub fn steering_for(&self, steer: &[(String, f32)]) -> Vec<SteeringDelta> {
        let mut out: Vec<SteeringDelta> = Vec::new();
        for (concept, mult) in steer {
            let Some(v) = self.vector(concept).filter(|v| v.passed) else {
                continue;
            };
            let scale = mult.clamp(-1.0, 1.0) * v.max_safe_strength * v.resid_norm;
            if scale == 0.0 {
                continue;
            }
            let delta: Vec<f32> = v.dir.iter().map(|d| d * scale).collect();
            if let Some(existing) = out.iter_mut().find(|s| s.layer == v.layer) {
                for (a, b) in existing.delta.iter_mut().zip(&delta) {
                    *a += b;
                }
            } else {
                out.push(SteeringDelta { layer: v.layer, delta });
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

/// Mean-difference direction at one layer with the lexical direction projected out.
fn clean_direction(pos: &[&[f32]], neg: &[&[f32]], lex: &[f32]) -> Vec<f32> {
    let diff: Vec<f32> = mean_rows(pos)
        .iter()
        .zip(mean_rows(neg))
        .map(|(a, b)| a - b)
        .collect();
    project_out(&unit(diff), lex)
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

/// Extracts and tests one concept. Leaves the model with steering off.
pub fn extract_concept(
    model: &mut dyn ShreeModel,
    bank: &StimulusBank,
    stim: &ConceptStimuli,
    log: &mut dyn FnMut(&str),
) -> Result<EmotionVector, String> {
    if stim.positive.len() < 8 || stim.negative.len() < 8 {
        return Err(format!("Concept '{}' needs at least 8 positive and 8 negative stimuli", stim.concept));
    }
    model.set_steering(Vec::new())?;
    log(&format!("[{}] reading {} stimuli", stim.concept, stim.positive.len() + stim.negative.len()
        + stim.implicit_positive.len() + stim.implicit_negative.len()
        + stim.lexical_positive.len() + stim.lexical_negative.len() + bank.neutral_texts.len()));
    let pos = read_all(model, &stim.positive)?;
    let neg = read_all(model, &stim.negative)?;
    let ipos = read_all(model, &stim.implicit_positive)?;
    let ineg = read_all(model, &stim.implicit_negative)?;
    let lpos = read_all(model, &stim.lexical_positive)?;
    let lneg = read_all(model, &stim.lexical_negative)?;
    let neutral = read_all(model, &bank.neutral_texts)?;

    // Held-out split for test (a): last quarter of each side.
    let split = |n: usize| n - (n / 4).max(1);
    let (ps, ns) = (split(pos.len()), split(neg.len()));
    let n_layers = model.num_layers();
    let mut sweep = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = layer_rows(&pos, l);
        let n = layer_rows(&neg, l);
        let lex = unit(
            mean_rows(&layer_rows(&lpos, l))
                .iter()
                .zip(mean_rows(&layer_rows(&lneg, l)))
                .map(|(a, b)| a - b)
                .collect(),
        );
        let raw = unit(mean_rows(&p[..ps]).iter().zip(mean_rows(&n[..ns])).map(|(a, b)| a - b).collect());
        let v = project_out(&raw, &lex);
        let readout = auroc(&scores(&p[ps..], &v), &scores(&n[ns..], &v));
        let implicit = auroc(&scores(&layer_rows(&ipos, l), &v), &scores(&layer_rows(&ineg, l), &v));
        let va = clean_direction(&by_parity(&p, 0), &by_parity(&n, 0), &lex);
        let vb = clean_direction(&by_parity(&p, 1), &by_parity(&n, 1), &lex);
        sweep.push(LayerReport {
            layer: l,
            readout_auroc: readout,
            implicit_auroc: implicit,
            lexical_cos: dot(&raw, &lex),
            stability_cos: dot(&va, &vb),
        });
    }

    // Prefer layers that pass (a), (b) and (d); never the last layer (it mostly predicts the next word).
    let candidates: Vec<&LayerReport> = sweep.iter().filter(|r| r.layer + 1 < n_layers).collect();
    let key = |r: &&LayerReport| (layer_passes(r), r.implicit_auroc + r.stability_cos + r.readout_auroc);
    let best = candidates
        .iter()
        .max_by(|a, b| {
            let (ka, kb) = (key(a), key(b));
            ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
        })
        .map(|r| (*r).clone())
        .ok_or_else(|| "model has too few layers for Shree".to_string())?;
    let layer = best.layer;
    log(&format!(
        "[{}] layer {layer}: readout {:.3} implicit {:.3} stability {:.3}",
        stim.concept, best.readout_auroc, best.implicit_auroc, best.stability_cos
    ));

    let lex = unit(
        mean_rows(&layer_rows(&lpos, layer))
            .iter()
            .zip(mean_rows(&layer_rows(&lneg, layer)))
            .map(|(a, b)| a - b)
            .collect(),
    );
    let dir = clean_direction(&layer_rows(&pos, layer), &layer_rows(&neg, layer), &lex);
    let neutral_rows = layer_rows(&neutral, layer);
    let resid_norm = neutral_rows.iter().map(|r| norm(r)).sum::<f32>() / neutral_rows.len().max(1) as f32;

    // Test (c): steer, generate, then read the generated text back with steering off.
    let mut curve = Vec::with_capacity(CAUSAL_STRENGTHS.len());
    for &s in &CAUSAL_STRENGTHS {
        let delta: Vec<f32> = dir.iter().map(|d| d * s * resid_norm).collect();
        let steer = if s == 0.0 { Vec::new() } else { vec![SteeringDelta { layer, delta }] };
        model.set_steering(steer.clone())?;
        let mut samples = Vec::with_capacity(bank.neutral_prompts.len());
        for prompt in &bank.neutral_prompts {
            samples.push(model.chat(prompt, 32)?);
        }
        let mut nll = 0.0f32;
        for t in &bank.neutral_texts {
            nll += model.analyze(t)?.mean_nll;
        }
        nll /= bank.neutral_texts.len().max(1) as f32;
        model.set_steering(Vec::new())?;
        let mut readout = 0.0f32;
        for text in &samples {
            let reply = if text.trim().is_empty() { "(empty)" } else { text.as_str() };
            readout += dot(&model.analyze(reply)?.mean_hidden[layer], &dir);
        }
        readout /= samples.len().max(1) as f32;
        log(&format!("[{}] strength {s:+.2}: readout {readout:.3} neutral NLL {nll:.4}", stim.concept));
        curve.push(CausalPoint {
            strength: s,
            readout,
            neutral_nll: nll,
            sample: samples.into_iter().next().unwrap_or_default().trim().to_string(),
        });
    }
    let base_nll = curve
        .iter()
        .find(|c| c.strength == 0.0)
        .map_or(0.0, |c| c.neutral_nll);
    let causal_rho = spearman(
        &curve.iter().map(|c| c.strength).collect::<Vec<_>>(),
        &curve.iter().map(|c| c.readout).collect::<Vec<_>>(),
    );
    let max_safe_strength = curve
        .iter()
        .filter(|c| c.strength > 0.0 && c.neutral_nll <= base_nll * (1.0 + MAX_NLL_INCREASE))
        .map(|c| c.strength)
        .fold(0.0f32, f32::max);
    let passed = layer_passes(&best) && causal_rho >= GATE_CAUSAL_RHO && max_safe_strength > 0.0;

    Ok(EmotionVector {
        concept: stim.concept.clone(),
        layer,
        dir,
        resid_norm,
        readout_auroc: best.readout_auroc,
        implicit_auroc: best.implicit_auroc,
        lexical_cos: best.lexical_cos,
        stability_cos: best.stability_cos,
        causal_rho,
        max_safe_strength,
        causal_curve: curve,
        passed,
        layer_sweep: sweep,
    })
}

/// Runs every requested concept and builds the profile written by `sri shree`.
pub fn build_profile(
    model: &mut dyn ShreeModel,
    model_id: &str,
    model_type: &str,
    bank: &StimulusBank,
    concepts: &[String],
    log: &mut dyn FnMut(&str),
) -> Result<ShreeProfile, String> {
    let mut vectors = Vec::new();
    for c in concepts {
        let stim = bank
            .concepts
            .iter()
            .find(|s| &s.concept == c)
            .ok_or_else(|| format!("Unknown concept '{c}' (bank has: {})",
                bank.concepts.iter().map(|s| s.concept.as_str()).collect::<Vec<_>>().join(", ")))?;
        vectors.push(extract_concept(model, bank, stim, log)?);
    }
    Ok(ShreeProfile {
        model_id: model_id.to_string(),
        model_type: model_type.to_string(),
        stimulus_version: bank.version,
        vectors,
    })
}

/// Markdown report of a profile: the per-concept gates, the chosen layer and the causal curve.
pub fn profile_report(p: &ShreeProfile) -> String {
    let mut md = format!(
        "# Shree profile: `{}` ({})\n\nStimulus bank v{}. Gates: readout AUROC ≥ {GATE_READOUT_AUROC}, implicit AUROC ≥ {GATE_IMPLICIT_AUROC}, stability cos ≥ {GATE_STABILITY_COS}, causal ρ ≥ {GATE_CAUSAL_RHO}, max_safe_strength > 0 (neutral NLL rise ≤ {}%).\n\n",
        p.model_id, p.model_type, p.stimulus_version, (MAX_NLL_INCREASE * 100.0) as u32
    );
    md.push_str("| Concept | Layer | (a) Readout AUROC | (b) Implicit AUROC | (d) Stability | (c) Causal ρ | max_safe_strength | Passed |\n|---|---|---|---|---|---|---|---|\n");
    for v in &p.vectors {
        md.push_str(&format!(
            "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {} |\n",
            v.concept, v.layer, v.readout_auroc, v.implicit_auroc, v.stability_cos, v.causal_rho,
            v.max_safe_strength, if v.passed { "yes" } else { "**no**" }
        ));
    }
    for v in &p.vectors {
        md.push_str(&format!(
            "\n## {}: causal curve (layer {}, residual norm {:.1})\n\n| Strength | Readout | Neutral NLL | First sample (shortened) |\n|---|---|---|---|\n",
            v.concept, v.layer, v.resid_norm
        ));
        for c in &v.causal_curve {
            let short: String = c.sample.replace(['\n', '|'], " ").chars().take(90).collect();
            md.push_str(&format!("| {:+.2} | {:.3} | {:.4} | {} |\n", c.strength, c.readout, c.neutral_nll, short));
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
    fn test_builtin_bank_is_well_formed() {
        let bank = builtin_bank().expect("bank parses");
        assert!(bank.neutral_texts.len() >= 4 && bank.neutral_prompts.len() >= 2);
        for c in &bank.concepts {
            assert_eq!(c.positive.len(), c.negative.len(), "{}", c.concept);
            assert!(c.positive.len() >= 16, "{}", c.concept);
            assert!(c.implicit_positive.len() >= 8 && c.implicit_negative.len() >= 8, "{}", c.concept);
            assert!(!c.lexical_positive.is_empty() && !c.lexical_negative.is_empty(), "{}", c.concept);
        }
        let names: Vec<_> = bank.concepts.iter().map(|c| c.concept.as_str()).collect();
        assert!(names.contains(&"calm") && names.contains(&"care") && names.contains(&"joy"));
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
    }

    impl ShreeModel for PlantedModel {
        fn num_layers(&self) -> usize {
            3
        }
        fn analyze(&mut self, text: &str) -> Result<TextAnalysis, String> {
            let steer_mag: f32 = self.steer.iter().map(|s| norm(&s.delta)).sum();
            Ok(TextAnalysis {
                mean_hidden: self.hidden_for(text),
                mean_nll: 2.0 + steer_mag * steer_mag * 0.5,
                tokens: 4,
            })
        }
        fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
            self.steer = steering;
            Ok(())
        }
        fn chat(&mut self, _user: &str, _max_tokens: usize) -> Result<String, String> {
            let push: f32 = self.steer.iter().map(|s| dot(&s.delta, &self.planted())).sum();
            let n = (push * 20.0).round() as i32;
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
            }],
        }
    }

    #[test]
    fn test_extract_recovers_planted_direction_and_passes_gates() {
        let bank = planted_bank();
        let mut model = PlantedModel { dim: 4, steer: Vec::new() };
        let v = extract_concept(&mut model, &bank, &bank.concepts[0], &mut |_| {}).expect("extract");
        assert_eq!(v.layer, 1, "must pick the layer that carries the signal");
        assert!(v.dir[0] > 0.99, "direction must align with the planted axis: {:?}", v.dir);
        assert!(v.readout_auroc >= 0.99 && v.implicit_auroc >= 0.99);
        assert!(v.stability_cos > 0.99);
        assert!(v.causal_rho > 0.99, "rho {}", v.causal_rho);
        assert!(v.max_safe_strength > 0.0);
        assert!(v.passed);
        assert!(model.steer.is_empty(), "steering must be off after extraction");
    }

    #[test]
    fn test_steering_for_clamps_and_skips_failed() {
        let ok = EmotionVector {
            concept: "calm".into(),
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
            passed: true,
            layer_sweep: Vec::new(),
        };
        let mut failed = ok.clone();
        failed.concept = "care".into();
        failed.passed = false;
        let p = ShreeProfile {
            model_id: "m".into(),
            model_type: "olmoe".into(),
            stimulus_version: 1,
            vectors: vec![ok, failed],
        };
        let s = p.steering_for(&[("calm".into(), 5.0), ("care".into(), 1.0), ("missing".into(), 1.0)]);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].layer, 2);
        // Clamped to 1.0 × max_safe 0.2 × resid_norm 10 = 2.0.
        assert!((s[0].delta[0] - 2.0).abs() < 1e-6);
        assert!(p.steering_for(&[("calm".into(), 0.0)]).is_empty());
    }
}

//! Bhav user-affect state (`B-1..B-5`): in-memory only, never logged or exported.

use std::fmt;

/// Plutchik-8 order:
/// 0: joy, 1: trust, 2: fear, 3: surprise, 4: sadness, 5: disgust, 6: anger, 7: anticipation.
#[derive(Clone, Copy, PartialEq)]
pub struct AffectVector {
    pub plutchik: [f32; 8],
    /// Valence, Arousal, Dominance in `[-1.0, 1.0]` (or `[0, 1]` for dominance).
    pub vad: [f32; 3],
}

impl Default for AffectVector {
    fn default() -> Self {
        Self::neutral()
    }
}

impl fmt::Debug for AffectVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // B-5: Bhav vectors are never logged in plaintext.
        f.write_str("AffectVector([REDACTED])")
    }
}

impl AffectVector {
    pub fn neutral() -> Self {
        Self {
            plutchik: [0.0; 8],
            vad: [0.0, 0.0, 0.0],
        }
    }

    pub fn blend_ema(&self, sample: &Self, eta: f32) -> Self {
        let k = eta.clamp(0.0, 1.0);
        let mut plutchik = [0.0f32; 8];
        for (i, dst) in plutchik.iter_mut().enumerate() {
            *dst = (1.0 - k) * self.plutchik[i] + k * sample.plutchik[i];
        }
        let mut vad = [0.0f32; 3];
        for (i, dst) in vad.iter_mut().enumerate() {
            *dst = (1.0 - k) * self.vad[i] + k * sample.vad[i];
        }
        Self { plutchik, vad }
    }

    pub fn is_stressed(&self) -> bool {
        // High fear/anger/sadness or negative valence with elevated arousal.
        self.plutchik[2] >= 0.25
            || self.plutchik[6] >= 0.25
            || (self.vad[0] <= -0.20 && self.vad[1] >= 0.15)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BhavMode {
    Neutral,
    Active,
}

#[derive(Clone)]
pub struct BhavState {
    pub mode: BhavMode,
    pub fast: AffectVector,
    pub slow: AffectVector,
    pub reliability: f32,
    pub user_weight: f32,
}

impl fmt::Debug for BhavState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // B-5: never print fast/slow affect vectors.
        f.debug_struct("BhavState")
            .field("mode", &self.mode)
            .field("alpha", &self.alpha())
            .finish()
    }
}

impl Default for BhavState {
    fn default() -> Self {
        Self::neutral()
    }
}

impl BhavState {
    pub fn neutral() -> Self {
        Self {
            mode: BhavMode::Neutral,
            fast: AffectVector::neutral(),
            slow: AffectVector::neutral(),
            reliability: 0.0,
            user_weight: 1.0,
        }
    }

    pub fn active(fast: AffectVector, reliability: f32, user_weight: f32) -> Self {
        Self {
            mode: BhavMode::Active,
            fast,
            slow: fast,
            reliability: reliability.clamp(0.0, 1.0),
            user_weight: user_weight.clamp(0.0, 1.0),
        }
    }

    /// B-3: Bhav weight `alpha = reliability * user_weight`.
    pub fn alpha(&self) -> f32 {
        match self.mode {
            BhavMode::Neutral => 0.0,
            BhavMode::Active => (self.reliability * self.user_weight).clamp(0.0, 1.0),
        }
    }

    /// B-4: Pause switches mode to `Neutral` without removing the Bhav code path.
    pub fn pause(&mut self) {
        self.mode = BhavMode::Neutral;
    }

    /// Updates fast mood and slow EMA trait from user text.
    pub fn observe_text(&mut self, text: &str) {
        if self.mode == BhavMode::Neutral {
            return;
        }
        let sample = read_text(text);
        self.fast = self.fast.blend_ema(&sample, 0.65);
        self.slow = self.slow.blend_ema(&sample, 0.20);
        let intensity = sample
            .plutchik
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(sample.vad[0].abs());
        self.reliability = (0.35 + 0.65 * intensity).clamp(0.0, 1.0);
    }
}

/// Lexicon-based text affect reader with simple negation window handling.
// shortcut: lexicon reader, upgrade to B1 GoEmotions heads
pub fn read_text(text: &str) -> AffectVector {
    let mut out = AffectVector::neutral();
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let mut hits = 0.0f32;
    for (idx, tok) in tokens.iter().enumerate() {
        let negated = (1..=2)
            .filter_map(|back| idx.checked_sub(back))
            .any(|j| {
                matches!(
                    tokens[j].as_str(),
                    "not" | "no" | "never" | "dont" | "don't" | "cant" | "can't" | "isnt" | "isn't"
                )
            });

        // (plutchik_idx, valence, arousal, dominance)
        let entry: Option<(usize, f32, f32, f32)> = match tok.as_str() {
            "happy" | "glad" | "great" | "excited" | "awesome" | "love" => {
                Some((0, 0.75, 0.45, 0.35))
            }
            "calm" | "steady" | "confident" | "trust" | "safe" => Some((1, 0.45, -0.25, 0.45)),
            "anxious" | "worried" | "scared" | "afraid" | "panic" | "stressed" | "nervous" => {
                Some((2, -0.65, 0.75, -0.45))
            }
            "surprised" | "shocked" | "unexpected" => Some((3, 0.05, 0.65, -0.10)),
            "sad" | "down" | "tired" | "hopeless" | "lost" => Some((4, -0.70, -0.35, -0.40)),
            "disgusted" | "awful" | "terrible" | "broken" => Some((5, -0.60, 0.25, 0.10)),
            "angry" | "frustrated" | "furious" | "annoyed" | "mad" | "hate" => {
                Some((6, -0.70, 0.70, 0.30))
            }
            "urgent" | "deadline" | "quickly" | "asap" | "eager" => Some((7, -0.10, 0.65, 0.20)),
            _ => None,
        };

        if let Some((p_idx, v, a, d)) = entry {
            hits += 1.0;
            if negated {
                // Negation flips valence and shifts toward opposite pole (e.g., "not happy" -> sadness).
                let flipped_idx = match p_idx {
                    0 => 4, // not happy -> sadness
                    1 => 2, // not safe -> fear/caution
                    2 | 6 => 1, // not anxious/angry -> calm/trust
                    4 => 0, // not sad -> mild joy
                    other => other,
                };
                out.plutchik[flipped_idx] += 0.45;
                out.vad[0] -= 0.6 * v;
                out.vad[1] += 0.3 * a;
                out.vad[2] -= 0.4 * d;
            } else {
                out.plutchik[p_idx] += 0.65;
                out.vad[0] += v;
                out.vad[1] += a;
                out.vad[2] += d;
            }
        }
    }

    if hits > 0.0 {
        for p in &mut out.plutchik {
            *p = (*p / hits).clamp(0.0, 1.0);
        }
        for v in &mut out.vad {
            *v = (*v / hits).clamp(-1.0, 1.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexicon_and_negation() {
        let happy = read_text("I am very happy and excited");
        assert!(happy.plutchik[0] > 0.4);
        assert!(happy.vad[0] > 0.5);

        let not_happy = read_text("I am not happy with this");
        assert!(not_happy.plutchik[0] < 0.05);
        assert!(not_happy.plutchik[4] > 0.3);
        assert!(not_happy.vad[0] < 0.0);
    }

    #[test]
    fn test_ema_and_alpha_and_pause() {
        let mut st = BhavState::active(AffectVector::neutral(), 0.5, 0.8);
        assert!((st.alpha() - 0.4).abs() < 1e-6);

        st.observe_text("I feel anxious and stressed about the deadline");
        assert!(st.fast.plutchik[2] > st.slow.plutchik[2]);
        assert!(st.fast.is_stressed());

        st.pause();
        assert_eq!(st.mode, BhavMode::Neutral);
        assert_eq!(st.alpha(), 0.0);
    }

    #[test]
    fn test_debug_never_prints_vectors_b5() {
        let st = BhavState::active(read_text("furious and anxious"), 0.9, 1.0);
        let dbg = format!("{st:?}");
        assert!(!dbg.contains("0.65"));
        assert!(!dbg.contains("plutchik"));
        let v_dbg = format!("{:?}", st.fast);
        assert_eq!(v_dbg, "AffectVector([REDACTED])");
    }
}

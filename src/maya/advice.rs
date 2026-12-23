//! The Doctor's advice: plain rules over hardware numbers. It never sees task content and no model
//! is asked.

use crate::maya::models::Fit;
use crate::maya::run_mode::RunMode;

/// The run mode that suits this computer, and why.
pub fn recommend(best_model: Option<Fit>, has_key: bool, free_ram_mb: usize) -> (RunMode, Vec<String>) {
    let mut lines = Vec::new();
    let mode = match (best_model, has_key) {
        (Some(Fit::Fits | Fit::Slow), true) => {
            lines.push("A model here runs, and you have a key: hybrid uses this computer first and goes online only when a result fails its check.".into());
            RunMode::Hybrid
        }
        (Some(Fit::Fits | Fit::Slow), false) => {
            lines.push("A model here runs and nothing online is set up: stay offline.".into());
            RunMode::Offline
        }
        (_, true) => {
            lines.push("No model fits this computer: work online with your key.".into());
            RunMode::Online
        }
        (_, false) => {
            lines.push("No model fits this computer yet. Add a smaller model, or add a key to work online.".into());
            RunMode::Offline
        }
    };
    if best_model == Some(Fit::Slow) {
        lines.push("The best model here will be slow.".into());
    }
    if free_ram_mb < 2048 {
        lines.push("Memory is nearly full. Close other programs before running a goal.".into());
    }
    (mode, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_the_advice_follows_what_fits_and_what_is_set_up() {
        for (fit, key, want) in [
            (Some(Fit::Fits), false, RunMode::Offline),
            (Some(Fit::Fits), true, RunMode::Hybrid),
            (Some(Fit::Slow), true, RunMode::Hybrid),
            (Some(Fit::WontFit), true, RunMode::Online),
            (None, true, RunMode::Online),
            (None, false, RunMode::Offline),
        ] {
            assert_eq!(recommend(fit, key, 8000).0, want, "{fit:?} {key}");
        }
        assert!(recommend(Some(Fit::Fits), false, 500).1.iter().any(|l| l.contains("Memory")));
    }
}

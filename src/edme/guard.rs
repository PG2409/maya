//! Fallback & Execution Guard.
//!
//! Subsystem 5 of EDME:
//! 1. ENFORCES INVARIANT 3: Preserve Original Router Authority.
//!    The target model's original routing logic remains authoritative for final token generation.
//!    EDME acts strictly as a predictive staging layer to eliminate load stalls.
//! 2. If an authoritative expert is missing from the GPU HOT cache during routing:
//!    - Triggers an immediate fallback fetch (or fast mapped CPU forward).
//!    - Logs the prediction delta to continuously retrain and adapt the direction encoder
//!      and spectral router.
//! 3. Maintains real-time telemetry tracking hit rates, stall time eliminated, and prediction error.

use crate::edme::cognitive::CognitiveDirectionEngine;
use crate::edme::residency::{AdaptiveResidencyManager, ResidencyTier};
use crate::edme::spectral::SpectralRouter;
use serde::{Deserialize, Serialize};

/// Routing execution event outcome for an authoritative expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingOutcome {
    /// Expert was already HOT in GPU VRAM (zero-stall execution).
    HotHit,
    /// Expert was in WARM System RAM (expedited DMA promotion).
    WarmFallback,
    /// Expert was in COLD SSD (on-demand streaming / mmap execution).
    ColdFallback,
}

/// Detailed log entry for an authoritative routing decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionDeltaRecord {
    pub step: u64,
    pub layer_id: usize,
    pub authoritative_experts: Vec<(usize, f32)>,
    pub prefetched_experts: Vec<usize>,
    pub outcomes: Vec<(usize, RoutingOutcome)>,
    pub false_positives: Vec<usize>,
    pub false_negatives: Vec<usize>,
    pub stall_penalty_us: u64,
    pub stall_saved_us: u64,
}

/// Real-time execution guard telemetry metrics.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GuardTelemetry {
    pub total_authoritative_evaluations: u64,
    pub hot_hits: u64,
    pub warm_fallbacks: u64,
    pub cold_fallbacks: u64,
    pub false_positives: u64,
    pub false_negatives: u64,
    pub hot_hit_ratio: f32,
    pub overall_accuracy: f32,
    pub cumulative_stall_saved_us: u64,
    pub cumulative_fallback_penalty_us: u64,
    pub expert_precision: f32,
    pub expert_recall: f32,
    pub prefetch_waste_pct: f32,
    pub transfer_overlap_pct: f32,
}

/// Fallback & Execution Guard.
pub struct ExecutionGuard {
    pub telemetry: GuardTelemetry,
    pub recent_deltas: Vec<PredictionDeltaRecord>,
    pub max_delta_history: usize,
    pub learning_rate: f32,
}

impl Default for ExecutionGuard {
    fn default() -> Self {
        Self::new(0.05, 512)
    }
}

/// Mutable references to the EDME subsystems updated by [`ExecutionGuard::audit_and_execute`].
pub struct GuardSubsystems<'a> {
    pub residency: &'a mut AdaptiveResidencyManager,
    pub spectral_router: &'a mut SpectralRouter,
    pub cognitive_engine: &'a mut CognitiveDirectionEngine,
}

impl ExecutionGuard {
    pub fn new(learning_rate: f32, max_delta_history: usize) -> Self {
        Self {
            telemetry: GuardTelemetry::default(),
            recent_deltas: Vec::new(),
            max_delta_history: max_delta_history.max(32),
            learning_rate: learning_rate.clamp(0.001, 0.5),
        }
    }

    /// Verifies authoritative routing selection against the memory residency manager.
    ///
    /// INVARIANT 3: The `authoritative_selection` passed here is the target model's
    /// canonical routing choice and is NEVER overridden. If any chosen expert is missing
    /// from HOT VRAM, triggers fallback and records the prediction delta.
    pub fn audit_and_execute(
        &mut self,
        step: u64,
        layer_id: usize,
        authoritative_selection: &[(usize, f32)],
        prefetched_experts: &[usize],
        subsystems: GuardSubsystems<'_>,
    ) -> Result<PredictionDeltaRecord, String> {
        let GuardSubsystems {
            residency,
            spectral_router,
            cognitive_engine,
        } = subsystems;
        if authoritative_selection.is_empty() {
            return Err("Authoritative selection must not be empty".into());
        }

        let mut outcomes = Vec::new();
        let mut false_negatives = Vec::new();
        let mut stall_penalty_us = 0u64;
        let mut stall_saved_us = 0u64;

        let selected_ids: Vec<usize> = authoritative_selection.iter().map(|&(e, _)| e).collect();

        // 1. Audit authoritative choices against residency tiers
        for &(expert_id, _weight) in authoritative_selection {
            let current_tier = residency
                .get_tier(layer_id, expert_id)
                .unwrap_or(ResidencyTier::Cold);

            match current_tier {
                ResidencyTier::Hot | ResidencyTier::Stage => {
                    outcomes.push((expert_id, RoutingOutcome::HotHit));
                    self.telemetry.hot_hits += 1;
                    stall_saved_us += 1800; // ~1.8 ms saved vs PCIe transfer
                }
                ResidencyTier::Warm => {
                    // Fallback: expedited promotion from RAM to VRAM
                    residency.promote_to_hot(layer_id, expert_id)?;
                    outcomes.push((expert_id, RoutingOutcome::WarmFallback));
                    self.telemetry.warm_fallbacks += 1;
                    false_negatives.push(expert_id);
                    stall_penalty_us += 1500; // ~1.5 ms PCIe transfer delay
                }
                ResidencyTier::Cold | ResidencyTier::Predicted => {
                    // Fallback: urgent promotion from SSD to HOT
                    residency.promote_to_warm(layer_id, expert_id)?;
                    residency.promote_to_hot(layer_id, expert_id)?;
                    outcomes.push((expert_id, RoutingOutcome::ColdFallback));
                    self.telemetry.cold_fallbacks += 1;
                    false_negatives.push(expert_id);
                    stall_penalty_us += 8000; // ~8 ms NVMe + PCIe delay
                }
            }
            self.telemetry.total_authoritative_evaluations += 1;
        }

        // 2. Identify false positives (prefetched into HOT but never selected by router)
        let mut false_positives = Vec::new();
        for &prefetched_id in prefetched_experts {
            if !selected_ids.contains(&prefetched_id) {
                false_positives.push(prefetched_id);
                self.telemetry.false_positives += 1;
            }
        }
        self.telemetry.false_negatives += false_negatives.len() as u64;

        // 3. Online Learning & Self-Correction Feedback Loop
        // Adapt spectral router bias and cognitive direction engine
        if !false_negatives.is_empty() || !false_positives.is_empty() {
            spectral_router.update_layer_feedback(layer_id, &selected_ids, self.learning_rate);

            // Compute small cognitive bias delta
            let mut cog_delta = [0.0f32; 5];
            if !false_negatives.is_empty() {
                // If we missed technical/math experts, slightly increase reasoning/goal bias
                cog_delta[0] += 0.05; // Goal
                cog_delta[3] += 0.05; // Reasoning
            }
            cognitive_engine.update_bias(&cog_delta, self.learning_rate);
        }

        // 4. Update Cumulative Telemetry
        self.telemetry.cumulative_stall_saved_us += stall_saved_us;
        self.telemetry.cumulative_fallback_penalty_us += stall_penalty_us;

        let total = self.telemetry.total_authoritative_evaluations as f32;
        if total > 0.0 {
            self.telemetry.hot_hit_ratio = (self.telemetry.hot_hits as f32) / total;
            let errors = (self.telemetry.warm_fallbacks + self.telemetry.cold_fallbacks) as f32;
            self.telemetry.overall_accuracy = ((total - errors) / total).clamp(0.0, 1.0);

            let true_pos = self.telemetry.hot_hits as f32;
            let false_pos = self.telemetry.false_positives as f32;
            let false_neg = self.telemetry.false_negatives as f32;

            self.telemetry.expert_precision = if true_pos + false_pos > 0.0 {
                true_pos / (true_pos + false_pos)
            } else {
                1.0
            };
            self.telemetry.expert_recall = if true_pos + false_neg > 0.0 {
                true_pos / (true_pos + false_neg)
            } else {
                1.0
            };
            self.telemetry.prefetch_waste_pct = if true_pos + false_pos > 0.0 {
                (false_pos / (true_pos + false_pos)) * 100.0
            } else {
                0.0
            };
            let total_time = (self.telemetry.cumulative_stall_saved_us
                + self.telemetry.cumulative_fallback_penalty_us)
                as f32;
            self.telemetry.transfer_overlap_pct = if total_time > 0.0 {
                ((self.telemetry.cumulative_stall_saved_us as f32) / total_time) * 100.0
            } else {
                100.0
            };
        }

        let record = PredictionDeltaRecord {
            step,
            layer_id,
            authoritative_experts: authoritative_selection.to_vec(),
            prefetched_experts: prefetched_experts.to_vec(),
            outcomes,
            false_positives,
            false_negatives,
            stall_penalty_us,
            stall_saved_us,
        };

        self.recent_deltas.push(record.clone());
        if self.recent_deltas.len() > self.max_delta_history {
            self.recent_deltas.remove(0);
        }

        Ok(record)
    }

    /// Read live execution guard telemetry.
    pub fn telemetry(&self) -> GuardTelemetry {
        self.telemetry.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guard_preserves_authority_and_handles_hot_hit_vs_fallback() {
        let mut residency = AdaptiveResidencyManager::new(200 * 1024 * 1024, 400 * 1024 * 1024)
            .expect("residency manager");
        let mut spectral = SpectralRouter::new(1, 8, 4);
        let mut cognitive = CognitiveDirectionEngine::new();
        let mut guard = ExecutionGuard::default();

        let size = 40 * 1024 * 1024;
        residency.register_expert(0, 0, size, "q4", None, false);
        residency.register_expert(0, 1, size, "q4", None, false);

        // Put Expert 0 into HOT
        residency.promote_to_hot(0, 0).expect("promote 0");

        // Authoritative router selects Expert 0 (in HOT) and Expert 1 (in COLD)
        let authoritative = vec![(0, 0.6), (1, 0.4)];
        let prefetched = vec![0];

        let delta = guard
            .audit_and_execute(
                1,
                0,
                &authoritative,
                &prefetched,
                GuardSubsystems {
                    residency: &mut residency,
                    spectral_router: &mut spectral,
                    cognitive_engine: &mut cognitive,
                },
            )
            .expect("audit execution");

        assert_eq!(delta.outcomes.len(), 2);
        assert_eq!(delta.outcomes[0], (0, RoutingOutcome::HotHit));
        assert_eq!(delta.outcomes[1], (1, RoutingOutcome::ColdFallback));

        // After fallback, Expert 1 must now be safely resident in HOT VRAM
        assert_eq!(residency.get_tier(0, 1), Some(ResidencyTier::Hot));
        assert_eq!(guard.telemetry.hot_hits, 1);
        assert_eq!(guard.telemetry.cold_fallbacks, 1);
    }

    #[test]
    fn test_guard_telemetry_precision_recall_waste() {
        let mut residency = AdaptiveResidencyManager::new(200 * 1024 * 1024, 400 * 1024 * 1024)
            .expect("residency manager");
        let mut spectral = SpectralRouter::new(1, 8, 4);
        let mut cognitive = CognitiveDirectionEngine::new();
        let mut guard = ExecutionGuard::default();

        let size = 40 * 1024 * 1024;
        residency.register_expert(0, 0, size, "q4", None, false);
        residency.register_expert(0, 1, size, "q4", None, false);
        residency.register_expert(0, 2, size, "q4", None, false);

        residency.promote_to_hot(0, 0).expect("promote 0");

        let authoritative = vec![(0, 1.0)];
        let prefetched = vec![0, 2];

        guard
            .audit_and_execute(
                1,
                0,
                &authoritative,
                &prefetched,
                GuardSubsystems {
                    residency: &mut residency,
                    spectral_router: &mut spectral,
                    cognitive_engine: &mut cognitive,
                },
            )
            .expect("audit execution");

        let telem = guard.telemetry();
        assert_eq!(telem.hot_hits, 1);
        assert_eq!(telem.false_positives, 1);
        assert_eq!(telem.false_negatives, 0);
        assert!((telem.expert_precision - 0.5).abs() < 1e-4);
        assert!((telem.expert_recall - 1.0).abs() < 1e-4);
        assert!((telem.prefetch_waste_pct - 50.0).abs() < 1e-4);
    }
}

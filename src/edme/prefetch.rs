//! Predictive Execution & Prefetch Controller.
//!
//! Subsystem 4 of EDME:
//! 1. Computes cost-aware prefetch values B_e balancing:
//!    - Activation probability P(activate_e) from the Spectral Router / Gating Network
//!    - Execution speedup benefit (GPU vs CPU fallback)
//!    - Transfer latency T_transfer (PCIe DMA from WARM vs NVMe read from COLD)
//!    - Eviction cost of replacing existing HOT residents
//! 2. Layer-level future expert prediction using internal model hidden states to
//!    anticipate required experts 1-2 layers ahead.
//! 3. Overlaps memory transfers concurrently with ongoing compute execution.

use crate::edme::residency::{AdaptiveResidencyManager, ResidencyTier};
use crate::edme::spectral::SpectralRouter;
use serde::{Deserialize, Serialize};

/// Hardware latency and bandwidth parameters for cost-aware decision making.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PrefetchHardwareProfile {
    /// Effective PCIe Host-to-Device transfer bandwidth in GB/s (e.g. 25.0 GB/s for PCIe 4.0 x16).
    pub pcie_bandwidth_gbps: f32,
    /// Effective NVMe SSD read bandwidth in GB/s (e.g. 5.0 GB/s for PCIe Gen4 NVMe).
    pub nvme_bandwidth_gbps: f32,
    /// Expected computation speedup factor for GPU kernel execution over CPU fallback (e.g. 10.0x).
    pub gpu_speedup_factor: f32,
    /// Cost weighting penalty for bus saturation / transfer latency.
    pub transfer_cost_weight: f32,
    /// Cost penalty for evicting a recently used HOT expert.
    pub eviction_penalty_weight: f32,
    /// Base execution time of a single expert on GPU in microseconds (default: ~200 us).
    pub base_gpu_exec_us: f32,
}

impl Default for PrefetchHardwareProfile {
    fn default() -> Self {
        Self {
            pcie_bandwidth_gbps: 24.0,
            nvme_bandwidth_gbps: 4.5,
            gpu_speedup_factor: 12.0,
            transfer_cost_weight: 0.8,
            eviction_penalty_weight: 0.5,
            base_gpu_exec_us: 200.0,
        }
    }
}

/// Cost-aware prefetch decision for an expert candidate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefetchDecision {
    pub layer_id: usize,
    pub expert_id: usize,
    /// Net expected value B_e. Prefetch is approved if B_e > 0.
    pub prefetch_value_b: f32,
    pub activation_probability: f32,
    pub expected_benefit_us: f32,
    pub transfer_latency_us: f32,
    pub eviction_cost: f32,
    pub source_tier: ResidencyTier,
    pub approved: bool,
}

/// Ordered execution plan of asynchronous prefetch transfers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PrefetchPlan {
    pub decisions: Vec<PrefetchDecision>,
    pub total_staged_bytes: usize,
    pub estimated_transfer_wall_us: f32,
    pub estimated_savings_us: f32,
}

/// Lookahead predictor evaluating routing for upcoming layers.
#[derive(Clone, Debug)]
pub struct LookaheadPredictor {
    pub lookahead_depth: usize,
}

impl LookaheadPredictor {
    pub fn new(lookahead_depth: usize) -> Self {
        Self {
            lookahead_depth: lookahead_depth.max(1),
        }
    }

    /// Evaluates upcoming layers (e.g. l+1 and l+2) using the current hidden state
    /// or cognitive prompt direction, returning predicted probabilities per layer.
    pub fn predict_future_layers(
        &self,
        current_layer: usize,
        total_layers: usize,
        hidden_or_direction: &[f32],
        spectral_router: &SpectralRouter,
        top_k: usize,
    ) -> Vec<(usize, Vec<(usize, f32)>)> {
        let mut predictions = Vec::new();
        for offset in 1..=self.lookahead_depth {
            let next_layer = current_layer + offset;
            if next_layer >= total_layers {
                break;
            }
            let layer_preds = spectral_router.predict_for_layer(next_layer, hidden_or_direction, top_k);
            predictions.push((next_layer, layer_preds));
        }
        predictions
    }
}

/// Predictive Execution & Prefetch Controller.
pub struct PrefetchController {
    pub hardware: PrefetchHardwareProfile,
    pub lookahead: LookaheadPredictor,
    pub threshold_b: f32,
}

impl PrefetchController {
    pub fn new(hardware: PrefetchHardwareProfile, lookahead_depth: usize) -> Self {
        Self {
            hardware,
            lookahead: LookaheadPredictor::new(lookahead_depth),
            threshold_b: 0.05, // Threshold for positive expected value
        }
    }

    /// Computes cost-aware prefetch value B_e for an expert:
    /// B_e = P(activate_e) * Benefit_e - C_transfer(T_transfer) - C_eviction
    pub fn evaluate_candidate(
        &self,
        layer_id: usize,
        expert_id: usize,
        activation_prob: f32,
        expert_bytes: usize,
        current_tier: ResidencyTier,
        is_vram_full: bool,
    ) -> PrefetchDecision {
        if current_tier == ResidencyTier::Hot {
            // Already HOT: no prefetch needed
            return PrefetchDecision {
                layer_id,
                expert_id,
                prefetch_value_b: 0.0,
                activation_probability: activation_prob,
                expected_benefit_us: 0.0,
                transfer_latency_us: 0.0,
                eviction_cost: 0.0,
                source_tier: current_tier,
                approved: false,
            };
        }

        let mb = (expert_bytes as f32) / (1024.0 * 1024.0);

        // Calculate transfer latency in microseconds
        let transfer_latency_us = match current_tier {
            ResidencyTier::Warm => {
                // PCIe DMA: bytes / PCIe bandwidth
                (mb / (self.hardware.pcie_bandwidth_gbps * 1024.0)) * 1_000_000.0
            }
            ResidencyTier::Cold => {
                // NVMe -> Host -> GPU DMA
                let nvme_us = (mb / (self.hardware.nvme_bandwidth_gbps * 1024.0)) * 1_000_000.0;
                let dma_us = (mb / (self.hardware.pcie_bandwidth_gbps * 1024.0)) * 1_000_000.0;
                nvme_us + dma_us
            }
            ResidencyTier::Predicted => {
                // Already in transit
                0.0
            }
            ResidencyTier::Stage => {
                // Staged in GPU VRAM ping-pong buffer
                50.0
            }
            ResidencyTier::Hot => 0.0,
        };

        // Benefit of executing on GPU vs CPU fallback:
        // CPU fallback takes ~gpu_speedup_factor * base_gpu_exec_us
        // Benefit = CPU_time - GPU_time
        let cpu_exec_us = self.hardware.base_gpu_exec_us * self.hardware.gpu_speedup_factor;
        let benefit_us = (cpu_exec_us - self.hardware.base_gpu_exec_us).max(10.0);

        // Normalize time costs to comparable utility scale (normalized to ms)
        let benefit_utility = (benefit_us / 1000.0) * activation_prob;
        let transfer_cost = (transfer_latency_us / 1000.0) * self.hardware.transfer_cost_weight;

        let eviction_cost = if is_vram_full {
            self.hardware.eviction_penalty_weight
        } else {
            0.0
        };

        let prefetch_value_b = benefit_utility - transfer_cost - eviction_cost;
        let approved = prefetch_value_b > self.threshold_b && activation_prob > 0.25;

        PrefetchDecision {
            layer_id,
            expert_id,
            prefetch_value_b,
            activation_probability: activation_prob,
            expected_benefit_us: benefit_us,
            transfer_latency_us,
            eviction_cost,
            source_tier: current_tier,
            approved,
        }
    }

    /// Schedules lookahead prefetch transfers for upcoming layers (1-2 layers ahead),
    /// overlapping memory staging with current layer computation.
    pub fn plan_lookahead_prefetch(
        &self,
        current_layer: usize,
        total_layers: usize,
        hidden_or_direction: &[f32],
        spectral_router: &SpectralRouter,
        residency: &AdaptiveResidencyManager,
        top_k: usize,
    ) -> PrefetchPlan {
        let future_predictions = self.lookahead.predict_future_layers(
            current_layer,
            total_layers,
            hidden_or_direction,
            spectral_router,
            top_k,
        );

        let mut plan = PrefetchPlan::default();
        let is_vram_full = residency.vram_used + (30 * 1024 * 1024) > residency.vram_capacity;

        for (next_layer, ranked_experts) in future_predictions {
            for (expert_id, prob) in ranked_experts {
                let tier = residency
                    .get_tier(next_layer, expert_id)
                    .unwrap_or(ResidencyTier::Cold);

                let size_bytes = residency
                    .catalog
                    .get(&(next_layer, expert_id))
                    .map_or(40 * 1024 * 1024, |r| r.size_bytes);

                let decision = self.evaluate_candidate(
                    next_layer,
                    expert_id,
                    prob,
                    size_bytes,
                    tier,
                    is_vram_full,
                );

                if decision.approved {
                    plan.total_staged_bytes += size_bytes;
                    plan.estimated_transfer_wall_us =
                        plan.estimated_transfer_wall_us.max(decision.transfer_latency_us);
                    plan.estimated_savings_us += decision.expected_benefit_us;
                    plan.decisions.push(decision);
                }
            }
        }

        // Sort decisions by descending prefetch value B_e
        plan.decisions.sort_by(|a, b| b.prefetch_value_b.total_cmp(&a.prefetch_value_b));
        plan
    }

    /// Hesitation Prefetching (Phase 13):
    /// When Delta g = g_(K) - g_(K+1) < 0.08, prefetch runner-up (K+1) and its
    /// Graph Laplacian neighbors for upcoming layers l+1..l+3.
    pub fn evaluate_hesitation_prefetch(
        &self,
        current_layer: usize,
        total_layers: usize,
        top_k_candidates: &[(usize, f32)],
        trace_collector: &crate::edme::spectral::ActivationTraceCollector,
        residency: &mut AdaptiveResidencyManager,
    ) -> Vec<PrefetchDecision> {
        let mut decisions = Vec::new();
        if top_k_candidates.len() < 2 {
            return decisions;
        }

        let margin = (top_k_candidates[0].1 - top_k_candidates[1].1).abs();
        if margin < 0.08 {
            let runner_up = top_k_candidates[1].0;
            let is_vram_full = residency.vram_used + (40 * 1024 * 1024) > residency.vram_capacity;

            for offset in 1..=3 {
                let target_layer = current_layer + offset;
                if target_layer >= total_layers {
                    break;
                }
                let tier = residency
                    .get_tier(target_layer, runner_up)
                    .unwrap_or(ResidencyTier::Cold);
                let size = residency
                    .catalog
                    .get(&(target_layer, runner_up))
                    .map_or(40 * 1024 * 1024, |r| r.size_bytes);
                let dec = self.evaluate_candidate(
                    target_layer,
                    runner_up,
                    0.85,
                    size,
                    tier,
                    is_vram_full,
                );
                if dec.approved {
                    decisions.push(dec);
                }

                if let Ok(family) =
                    trace_collector.extract_expert_family(target_layer, runner_up, 8, 2)
                {
                    for neighbor in family {
                        let n_tier = residency
                            .get_tier(target_layer, neighbor)
                            .unwrap_or(ResidencyTier::Cold);
                        let n_size = residency
                            .catalog
                            .get(&(target_layer, neighbor))
                            .map_or(40 * 1024 * 1024, |r| r.size_bytes);
                        let n_dec = self.evaluate_candidate(
                            target_layer,
                            neighbor,
                            0.70,
                            n_size,
                            n_tier,
                            is_vram_full,
                        );
                        if n_dec.approved {
                            decisions.push(n_dec);
                        }
                    }
                }
            }
        }
        decisions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cost_aware_prefetch_approves_high_prob_warm_expert() {
        let hw = PrefetchHardwareProfile::default();
        let controller = PrefetchController::new(hw, 2);

        let size_40mb = 40 * 1024 * 1024;

        // High probability expert in WARM tier -> high value, approved
        let decision_warm = controller.evaluate_candidate(
            1, 3, 0.95, size_40mb, ResidencyTier::Warm, false,
        );
        assert!(decision_warm.approved);
        assert!(decision_warm.prefetch_value_b > 0.0);

        // Low probability expert in COLD tier -> low/negative value, rejected
        let decision_cold_low = controller.evaluate_candidate(
            1, 5, 0.10, size_40mb, ResidencyTier::Cold, true,
        );
        assert!(!decision_cold_low.approved);
    }

    #[test]
    fn test_hesitation_prefetch_triggers_on_low_margin() {
        let hw = PrefetchHardwareProfile::default();
        let controller = PrefetchController::new(hw, 2);
        let mut residency =
            AdaptiveResidencyManager::new(1024 * 1024 * 1024, 2048 * 1024 * 1024)
                .expect("residency manager");
        let collector = crate::edme::spectral::ActivationTraceCollector::new(50);

        let size = 40 * 1024 * 1024;
        residency.register_expert(1, 5, size, "q4", None, false);
        residency.promote_to_warm(1, 5).expect("promote to warm");

        let top_k = vec![(2usize, 0.51f32), (5usize, 0.49f32)];
        let decisions =
            controller.evaluate_hesitation_prefetch(0, 4, &top_k, &collector, &mut residency);

        assert!(
            !decisions.is_empty(),
            "Hesitation prefetch should approve prefetching for runner up"
        );
        assert!(decisions.iter().any(|d| d.expert_id == 5));
    }
}


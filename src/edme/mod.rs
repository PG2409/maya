//! EDME (Eigen-Direction Guided MoE Execution) &
//! Dual-Process (System 1 / System 2) Adaptive Memory Residency Manager.
//!
//! # Architecture Overview
//!
//! EDME bridges the gap between massive quantized MoE models (e.g. 70B+ / 177B)
//! and resource-constrained local hardware (12GB VRAM GPU, 32-64GB System RAM, NVMe SSD).
//!
//! ## Subsystems:
//! 1. `cognitive`: Cognitive Direction Engine (System 1 Appraiser)
//!    - Evaluates prompts in sub-50us to generate low-dimensional intent vector D = [G, S, U, R, C].
//! 2. `spectral`: Spectral Basis & Co-Activation Router
//!    - Analyzes co-activation traces A_l = (1/N) R_l^T R_l and extracts dominant eigenvectors V_l
//!      representing principal "Eigen-Directions of Thinking".
//! 3. `residency`: Four-Level Memory Residency Manager
//!    - Manages HOT (GPU VRAM), WARM (System RAM), COLD (NVMe SSD), and PREDICTED (Staging Queue).
//!    - INVARIANT 2: Lossless Expert Retention. All model experts remain intact permanently on SSD.
//! 4. `prefetch`: Predictive Execution & Prefetch Controller
//!    - Calculates cost-aware prefetch values B_e balancing activation probability, transfer latency,
//!      and eviction costs, overlapping PCIe/NVMe staging with GPU compute 1-2 layers ahead.
//! 5. `guard`: Fallback & Execution Guard
//!    - INVARIANT 3: Preserve Original Router Authority. The model's original router gate is
//!      strictly authoritative. If an authoritative expert is missing from HOT VRAM, triggers
//!      immediate fallback and logs the prediction delta for continuous self-correcting online adaptation.

pub mod cognitive;
pub mod guard;
pub mod prefetch;
pub mod residency;
pub mod spectral;
pub mod timesfm_forecaster;

pub use cognitive::{CognitiveDirectionEngine, CognitiveIntent, CognitiveMode};
pub use guard::{ExecutionGuard, GuardSubsystems, GuardTelemetry, PredictionDeltaRecord, RoutingOutcome};
pub use prefetch::{
    LookaheadPredictor, PrefetchController, PrefetchDecision, PrefetchHardwareProfile, PrefetchPlan,
};
pub use residency::{
    AdaptiveResidencyManager, ExpertResidencyRecord, ResidencyTelemetry, ResidencyTier,
};
pub use spectral::{
    ActivationTraceCollector, EigenDirection, LayerSpectralBasis, SpectralRouter,
};
pub use timesfm_forecaster::{TimesFmForecaster, TimesFmState, TrajectoryForecast};

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Complete configuration for the EDME runtime engine.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdmeConfig {
    /// VRAM budget in bytes (e.g. 10 GB for a 12GB card).
    pub vram_capacity_bytes: usize,
    /// System RAM budget in bytes (e.g. 24 GB for a 32GB system).
    pub ram_capacity_bytes: usize,
    /// Total transformer layers in the target model (e.g. 32 for Mixtral 8x7B).
    pub num_layers: usize,
    /// Experts per layer (e.g. 8, 16, 64, or 128).
    pub num_experts_per_layer: usize,
    /// Number of spectral components to extract per layer (k).
    pub spectral_k_components: usize,
    /// Multi-layer lookahead depth (1 to 3 layers ahead).
    pub lookahead_depth: usize,
    /// Top-K authoritative routing parameter.
    pub top_k: usize,
    /// Hardware profile for cost-aware prefetching.
    pub hardware: PrefetchHardwareProfile,
    /// Online learning rate for continuous adaptation.
    pub learning_rate: f32,
}

impl Default for EdmeConfig {
    fn default() -> Self {
        Self {
            vram_capacity_bytes: 10 * 1024 * 1024 * 1024, // 10 GB (fits 12GB RTX 3060)
            ram_capacity_bytes: 24 * 1024 * 1024 * 1024,  // 24 GB (fits 32GB RAM)
            num_layers: 32,
            num_experts_per_layer: 8,
            spectral_k_components: 4,
            lookahead_depth: 2,
            top_k: 2,
            hardware: PrefetchHardwareProfile::default(),
            learning_rate: 0.05,
        }
    }
}

/// Unified telemetry report combining residency, prefetch, and guard metrics.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EdmeTelemetry {
    pub residency: ResidencyTelemetry,
    pub guard: GuardTelemetry,
    pub cognitive_intent: Option<CognitiveIntent>,
    pub current_step: u64,
}

/// The unified EDME Engine coordinating Dual-Process (System 1 / System 2) inference.
pub struct EdmeEngine {
    pub config: EdmeConfig,
    pub cognitive_engine: CognitiveDirectionEngine,
    pub spectral_router: SpectralRouter,
    pub trace_collector: ActivationTraceCollector,
    pub residency_manager: AdaptiveResidencyManager,
    pub prefetch_controller: PrefetchController,
    pub execution_guard: ExecutionGuard,
    pub last_intent: Option<CognitiveIntent>,
}

impl EdmeEngine {
    pub fn new(config: EdmeConfig) -> Result<Self, String> {
        let residency_manager = AdaptiveResidencyManager::new(
            config.vram_capacity_bytes,
            config.ram_capacity_bytes,
        )?;

        let spectral_router = SpectralRouter::new(
            config.num_layers,
            config.num_experts_per_layer,
            config.spectral_k_components,
        );

        let prefetch_controller =
            PrefetchController::new(config.hardware, config.lookahead_depth);

        let execution_guard = ExecutionGuard::new(config.learning_rate, 512);

        Ok(Self {
            config,
            cognitive_engine: CognitiveDirectionEngine::new(),
            spectral_router,
            trace_collector: ActivationTraceCollector::new(2048),
            residency_manager,
            prefetch_controller,
            execution_guard,
            last_intent: None,
        })
    }

    /// System 1 Appraiser: Appraise prompt intent before activating heavy MoE layers.
    /// Runs in sub-50 microseconds on CPU.
    pub fn appraise_prompt(&mut self, prompt: &str) -> CognitiveIntent {
        let intent = self.cognitive_engine.appraise(prompt);
        self.last_intent = Some(intent);
        intent
    }

    /// Register a canonical model expert into the residency manager.
    /// INVARIANT 2: Lossless Expert Retention.
    pub fn register_expert(
        &mut self,
        layer_id: usize,
        expert_id: usize,
        size_bytes: usize,
        format: &str,
        ssd_path: Option<PathBuf>,
        is_pinned: bool,
    ) {
        self.residency_manager.register_expert(
            layer_id,
            expert_id,
            size_bytes,
            format,
            ssd_path,
            is_pinned,
        );
    }

    /// Plan predictive prefetching for upcoming layers (1-2 layers ahead) using the current
    /// hidden state or cognitive intent direction.
    pub fn plan_prefetch(
        &mut self,
        current_layer: usize,
        hidden_state: &[f32],
    ) -> PrefetchPlan {
        let direction = if hidden_state.len() >= self.config.num_experts_per_layer {
            hidden_state.to_vec()
        } else if let Some(intent) = self.last_intent {
            intent.project_to_direction(self.config.num_experts_per_layer, 42)
        } else {
            vec![1.0; self.config.num_experts_per_layer]
        };

        let plan = self.prefetch_controller.plan_lookahead_prefetch(
            current_layer,
            self.config.num_layers,
            &direction,
            &self.spectral_router,
            &self.residency_manager,
            self.config.top_k,
        );

        // Mark planned candidates as in-flight (Predicted tier)
        for dec in &plan.decisions {
            self.residency_manager.mark_predicted(dec.layer_id, dec.expert_id);
        }

        plan
    }

    /// Execute authoritative layer routing under the Execution Guard.
    ///
    /// INVARIANT 3: Preserve Original Router Authority.
    /// `authoritative_selection` comes directly from the target model's gating network
    /// and is never altered. The guard stages any missing experts and logs prediction deltas.
    pub fn execute_layer_with_guard(
        &mut self,
        layer_id: usize,
        authoritative_selection: &[(usize, f32)],
        prefetched_experts: &[usize],
    ) -> Result<PredictionDeltaRecord, String> {
        let step = self.residency_manager.current_step;

        // Record trace for spectral router calibration
        self.trace_collector.record_activation(
            layer_id,
            self.config.num_experts_per_layer,
            authoritative_selection,
        );

        let delta = self.execution_guard.audit_and_execute(
            step,
            layer_id,
            authoritative_selection,
            prefetched_experts,
            GuardSubsystems {
                residency: &mut self.residency_manager,
                spectral_router: &mut self.spectral_router,
                cognitive_engine: &mut self.cognitive_engine,
            },
        )?;

        self.residency_manager.advance_step();
        Ok(delta)
    }

    /// Calibrate / update the spectral basis for a layer from accumulated activation traces.
    pub fn calibrate_layer_spectral_basis(&mut self, layer_id: usize) -> Result<(), String> {
        let basis = self.trace_collector.extract_spectral_basis(
            layer_id,
            self.config.num_experts_per_layer,
            self.config.spectral_k_components,
        )?;
        self.spectral_router.register_layer(basis);
        Ok(())
    }

    /// Query cumulative telemetry across all subsystems.
    pub fn telemetry(&self) -> EdmeTelemetry {
        EdmeTelemetry {
            residency: self.residency_manager.telemetry(),
            guard: self.execution_guard.telemetry(),
            cognitive_intent: self.last_intent,
            current_step: self.residency_manager.current_step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edme_end_to_end_lifecycle() {
        let config = EdmeConfig {
            vram_capacity_bytes: 150 * 1024 * 1024, // 150 MB VRAM
            ram_capacity_bytes: 500 * 1024 * 1024,  // 500 MB RAM
            num_layers: 4,
            num_experts_per_layer: 8,
            spectral_k_components: 2,
            lookahead_depth: 2,
            top_k: 2,
            ..Default::default()
        };

        let mut engine = EdmeEngine::new(config).expect("EDME Engine initialization");

        let expert_size = 40 * 1024 * 1024; // 40 MB per expert

        // Register all experts across 4 layers (32 total experts = 1.28 GB, lossless on SSD)
        for l in 0..4 {
            for e in 0..8 {
                engine.register_expert(l, e, expert_size, "q4", None, false);
            }
        }

        // 1. System 1 Appraisal
        let prompt = "Implement high-throughput real-schur sparse tensor routing with CUDA kernels.";
        let intent = engine.appraise_prompt(prompt);
        assert!(intent.goal > 0.6);
        assert!(intent.reasoning > 0.3);

        // 2. Lookahead prefetch planning
        let current_hidden = vec![0.5f32; 8];
        let plan = engine.plan_prefetch(0, &current_hidden);
        // Plan generated without failure
        println!("Prefetch decisions generated: {}", plan.decisions.len());

        // 3. Execution under Guard for Layer 0
        let authoritative_l0 = vec![(0, 0.7), (1, 0.3)];
        let prefetched_l0 = vec![0]; // Assume Expert 0 was prefetched

        // Promote 0 to HOT manually to simulate successful prefetch
        engine.residency_manager.promote_to_hot(0, 0).expect("promote 0");

        let delta = engine
            .execute_layer_with_guard(0, &authoritative_l0, &prefetched_l0)
            .expect("execute layer 0");

        assert_eq!(delta.outcomes.len(), 2);
        assert_eq!(delta.outcomes[0], (0, RoutingOutcome::HotHit));
        assert_eq!(delta.outcomes[1], (1, RoutingOutcome::ColdFallback));

        // Invariant 2 Check: All 32 experts still registered
        assert_eq!(engine.residency_manager.catalog.len(), 32);

        // Telemetry check
        let telem = engine.telemetry();
        assert_eq!(telem.guard.hot_hits, 1);
        assert_eq!(telem.guard.cold_fallbacks, 1);
    }
}


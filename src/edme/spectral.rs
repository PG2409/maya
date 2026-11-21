//! Spectral Basis & Co-Activation Router.
//!
//! Subsystem 2 of EDME:
//! 1. Captures expert activation traces R_l in {0, 1}^{N x E_l} across transformer layers.
//! 2. Computes empirical co-activation matrices A_l = (1 / N) * R_l^T * R_l.
//! 3. Performs spectral decomposition (A_l = V_l * Lambda_l * V_l^T) to extract dominant
//!    eigenvectors representing principal "Eigen-Directions of Thinking".
//! 4. Projects incoming prompt directions z_l = V_{l,k}^T * r_l to predict likely
//!    expert families and groups for prefetching.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// An individual eigen-direction of thinking.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EigenDirection {
    /// Eigenvalue lambda_i, representing the spectral energy / importance of this mode.
    pub eigenvalue: f32,
    /// Normalized eigenvector v_i in R^E.
    pub vector: Vec<f32>,
    /// Primary expert index holding the largest absolute loading in this eigenvector.
    pub primary_expert: usize,
    /// Semantic cluster / family of experts strongly associated with this direction.
    pub family_members: Vec<usize>,
}

/// The spectral basis for a specific transformer layer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerSpectralBasis {
    pub layer_id: usize,
    pub num_experts: usize,
    pub k_components: usize,
    pub eigen_directions: Vec<EigenDirection>,
    /// Bias vector in R^E for calibration
    pub bias: Vec<f32>,
}

impl LayerSpectralBasis {
    pub fn new(layer_id: usize, num_experts: usize, k_components: usize) -> Self {
        Self {
            layer_id,
            num_experts,
            k_components: k_components.min(num_experts).max(1),
            eigen_directions: Vec::new(),
            bias: vec![0.0; num_experts],
        }
    }

    /// Projects an incoming direction vector r_hat into low-dimensional spectral space:
    /// z = V_k^T * r_hat in R^k
    pub fn project(&self, direction: &[f32]) -> Vec<f32> {
        let mut z = Vec::with_capacity(self.eigen_directions.len());
        for ed in &self.eigen_directions {
            let mut dot = 0.0f32;
            let len = ed.vector.len().min(direction.len());
            for i in 0..len {
                dot += ed.vector[i] * direction[i];
            }
            z.push(dot);
        }
        z
    }

    /// Reconstructs predicted expert activation scores from spectral coordinates z:
    /// s_hat = V_k * z + bias
    /// Returns activation probabilities P(activate_e) = sigmoid(s_hat_e)
    pub fn predict_probabilities(&self, direction: &[f32]) -> Vec<f32> {
        if self.eigen_directions.is_empty() {
            // Default uniform low prior
            return vec![1.0 / (self.num_experts as f32).max(1.0); self.num_experts];
        }

        let z = self.project(direction);
        let mut scores = self.bias.clone();
        if scores.len() < self.num_experts {
            scores.resize(self.num_experts, 0.0);
        }

        for (comp_idx, ed) in self.eigen_directions.iter().enumerate() {
            let coord = z[comp_idx];
            let weight = ed.eigenvalue.sqrt(); // Scale by singular value (spectral energy)
            for (e, &val) in ed.vector.iter().enumerate().take(self.num_experts) {
                scores[e] += coord * val * weight;
            }
        }

        // Apply sigmoid to bound in [0, 1]
        scores
            .into_iter()
            .map(|s| 1.0 / (1.0 + (-s).exp()))
            .collect()
    }

    /// Predicts top-k most probable expert IDs and their predicted probabilities.
    pub fn predict_top_experts(&self, direction: &[f32], top_k: usize) -> Vec<(usize, f32)> {
        let probs = self.predict_probabilities(direction);
        let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(top_k);
        ranked
    }
}

/// Offline / telemetry collector of expert activation traces across layers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActivationTraceCollector {
    /// Layer ID -> list of binary activation vectors [0, 1]^E
    pub traces: HashMap<usize, Vec<Vec<f32>>>,
    pub max_trace_history: usize,
}

impl ActivationTraceCollector {
    pub fn new(max_trace_history: usize) -> Self {
        Self {
            traces: HashMap::new(),
            max_trace_history: if max_trace_history == 0 { 2048 } else { max_trace_history },
        }
    }

    /// Records an activation event for a layer.
    /// `active_experts` contains (expert_id, gate_weight).
    pub fn record_activation(
        &mut self,
        layer_id: usize,
        num_experts: usize,
        active_experts: &[(usize, f32)],
    ) {
        let layer_traces = self.traces.entry(layer_id).or_default();
        let mut vec = vec![0.0f32; num_experts];
        for &(id, weight) in active_experts {
            if id < num_experts {
                vec[id] = weight.max(1.0); // 1.0 or gate weight
            }
        }
        layer_traces.push(vec);
        if layer_traces.len() > self.max_trace_history {
            layer_traces.remove(0);
        }
    }

    /// Computes the empirical co-activation matrix A_l = (1 / N) * R_l^T * R_l.
    /// Output is a flat row-major symmetric matrix of shape (num_experts x num_experts).
    pub fn compute_coactivation_matrix(
        &self,
        layer_id: usize,
        num_experts: usize,
    ) -> Result<Vec<f32>, String> {
        let layer_traces = self
            .traces
            .get(&layer_id)
            .ok_or_else(|| format!("No traces recorded for layer {}", layer_id))?;

        let n = layer_traces.len();
        if n == 0 {
            return Err(format!("Empty trace set for layer {}", layer_id));
        }

        let mut a = vec![0.0f32; num_experts * num_experts];
        let inv_n = 1.0 / (n as f32);

        for trace in layer_traces {
            for i in 0..num_experts {
                let xi = trace[i];
                if xi == 0.0 {
                    continue;
                }
                let row_offset = i * num_experts;
                for j in 0..num_experts {
                    let xj = trace[j];
                    if xj != 0.0 {
                        a[row_offset + j] += xi * xj * inv_n;
                    }
                }
            }
        }

        Ok(a)
    }

    /// Performs spectral decomposition on the co-activation matrix of a layer
    /// to extract top-k dominant eigen-directions using symmetric power iteration with deflation.
    pub fn extract_spectral_basis(
        &self,
        layer_id: usize,
        num_experts: usize,
        k_components: usize,
    ) -> Result<LayerSpectralBasis, String> {
        let mut basis = LayerSpectralBasis::new(layer_id, num_experts, k_components);
        let a = self.compute_coactivation_matrix(layer_id, num_experts)?;

        let mut deflated_a = a;
        let k = basis.k_components;

        for comp in 0..k {
            // Power iteration for symmetric matrix to find largest eigenvalue and eigenvector
            let mut v = vec![0.0f32; num_experts];
            for (j, val) in v.iter_mut().enumerate() {
                *val = ((j + comp * 13 + 1) % 29) as f32 / 29.0 - 0.5;
            }
            let mut norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm < 1e-8 {
                v[0] = 1.0;
                norm = 1.0;
            }
            for val in &mut v {
                *val /= norm;
            }

            let mut lambda = 0.0f32;

            for _ in 0..24 {
                // v_next = deflated_a * v
                let mut v_next = vec![0.0f32; num_experts];
                for i in 0..num_experts {
                    let mut sum = 0.0f32;
                    let row_offset = i * num_experts;
                    for j in 0..num_experts {
                        sum += deflated_a[row_offset + j] * v[j];
                    }
                    v_next[i] = sum;
                }

                // Rayleigh quotient approximation: lambda = v^T * v_next
                lambda = v.iter().zip(&v_next).map(|(x, y)| x * y).sum::<f32>();

                let next_norm = v_next.iter().map(|x| x * x).sum::<f32>().sqrt();
                if next_norm < 1e-8 {
                    break;
                }
                for (cur, nxt) in v.iter_mut().zip(&v_next) {
                    *cur = *nxt / next_norm;
                }
            }

            if lambda <= 1e-8 {
                // Diminishing returns in eigenvalues
                break;
            }

            // Determine primary expert and co-activation family members
            let mut max_abs = 0.0f32;
            let mut primary_expert = 0usize;
            let mut family_members = Vec::new();

            for (e, &weight) in v.iter().enumerate() {
                let abs_w = weight.abs();
                if abs_w > max_abs {
                    max_abs = abs_w;
                    primary_expert = e;
                }
                if abs_w > 0.2 {
                    family_members.push(e);
                }
            }

            // Deflation: A_{deflated} = A - lambda * (v * v^T)
            for i in 0..num_experts {
                let row_offset = i * num_experts;
                let vi = v[i];
                for j in 0..num_experts {
                    deflated_a[row_offset + j] -= lambda * vi * v[j];
                }
            }

            basis.eigen_directions.push(EigenDirection {
                eigenvalue: lambda,
                vector: v,
                primary_expert,
                family_members,
            });
        }

        Ok(basis)
    }

    /// Computes the normalized symmetric Graph Laplacian L_sym = I - D^{-1/2} A D^{-1/2}.
    /// Returns a flat row-major matrix of shape (num_experts x num_experts).
    pub fn compute_graph_laplacian(
        &self,
        layer_id: usize,
        num_experts: usize,
    ) -> Result<Vec<f32>, String> {
        let a = self.compute_coactivation_matrix(layer_id, num_experts)?;

        let mut d_inv_sqrt = vec![0.0f32; num_experts];
        for i in 0..num_experts {
            let row_offset = i * num_experts;
            let mut deg = 0.0f32;
            for j in 0..num_experts {
                deg += a[row_offset + j];
            }
            d_inv_sqrt[i] = if deg > 1e-8 {
                1.0 / deg.sqrt()
            } else {
                0.0
            };
        }

        let mut l_sym = vec![0.0f32; num_experts * num_experts];
        for i in 0..num_experts {
            let row_offset = i * num_experts;
            for j in 0..num_experts {
                let a_val = a[row_offset + j];
                let normalized = d_inv_sqrt[i] * a_val * d_inv_sqrt[j];
                let id = if i == j { 1.0f32 } else { 0.0f32 };
                l_sym[row_offset + j] = id - normalized;
            }
        }

        Ok(l_sym)
    }

    /// Finds co-activation topological family members for an expert using Graph Laplacian affinities.
    pub fn extract_expert_family(
        &self,
        layer_id: usize,
        expert_id: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Vec<usize>, String> {
        let a = self.compute_coactivation_matrix(layer_id, num_experts)?;
        let row_offset = expert_id * num_experts;
        let mut affinities: Vec<(usize, f32)> = (0..num_experts)
            .filter(|&e| e != expert_id)
            .map(|e| (e, a[row_offset + e]))
            .collect();
        affinities.sort_by(|a, b| b.1.total_cmp(&a.1));
        affinities.truncate(top_k);
        Ok(affinities.into_iter().map(|(e, _)| e).collect())
    }
}

/// Multi-layer spectral router holding spectral bases across all MoE layers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralRouter {
    pub layers: HashMap<usize, LayerSpectralBasis>,
    pub num_experts: usize,
    pub k_components: usize,
}

impl SpectralRouter {
    pub fn new(num_layers: usize, num_experts: usize, k_components: usize) -> Self {
        let mut layers = HashMap::new();
        for l in 0..num_layers {
            layers.insert(l, LayerSpectralBasis::new(l, num_experts, k_components));
        }
        Self {
            layers,
            num_experts,
            k_components,
        }
    }

    /// Load or insert a layer basis.
    pub fn register_layer(&mut self, basis: LayerSpectralBasis) {
        self.layers.insert(basis.layer_id, basis);
    }

    /// Predicts likely experts for layer `layer_id` given an input direction vector.
    pub fn predict_for_layer(
        &self,
        layer_id: usize,
        direction: &[f32],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        if let Some(basis) = self.layers.get(&layer_id) {
            basis.predict_top_experts(direction, top_k)
        } else {
            Vec::new()
        }
    }

    /// Online update of bias weights for a layer based on prediction error.
    pub fn update_layer_feedback(
        &mut self,
        layer_id: usize,
        selected_experts: &[usize],
        learning_rate: f32,
    ) {
        if let Some(basis) = self.layers.get_mut(&layer_id) {
            for e in 0..basis.num_experts {
                let target = if selected_experts.contains(&e) { 1.0 } else { -1.0 };
                basis.bias[e] = (basis.bias[e] + target * learning_rate).clamp(-2.0, 2.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_collector_and_spectral_decomposition() {
        let mut collector = ActivationTraceCollector::new(100);
        let num_experts = 8;
        let layer_id = 0;

        // Simulate 40 queries activating correlated expert pairs:
        // Pair A: (0, 1), Pair B: (2, 3), Pair C: (4, 5)
        for _ in 0..20 {
            collector.record_activation(layer_id, num_experts, &[(0, 0.8), (1, 0.7)]);
            collector.record_activation(layer_id, num_experts, &[(2, 0.9), (3, 0.85)]);
        }

        let a = collector
            .compute_coactivation_matrix(layer_id, num_experts)
            .expect("coactivation computation");
        assert_eq!(a.len(), num_experts * num_experts);

        // Experts 0 and 1 should have high co-activation
        let a_0_1 = a[0 * num_experts + 1];
        let a_0_2 = a[0 * num_experts + 2];
        assert!(a_0_1 > a_0_2);

        // Extract spectral basis
        let basis = collector
            .extract_spectral_basis(layer_id, num_experts, 4)
            .expect("spectral basis extraction");

        assert!(!basis.eigen_directions.is_empty());
        assert!(basis.eigen_directions[0].eigenvalue > 0.0);

        // Test prediction
        let dir = vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let top = basis.predict_top_experts(&dir, 2);
        assert_eq!(top.len(), 2);
    }

    #[test]
    fn test_graph_laplacian_and_family_extraction() {
        let mut collector = ActivationTraceCollector::new(100);
        let num_experts = 4;
        let layer_id = 0;

        for _ in 0..20 {
            collector.record_activation(layer_id, num_experts, &[(0, 1.0), (1, 1.0)]);
            collector.record_activation(layer_id, num_experts, &[(2, 1.0), (3, 1.0)]);
        }

        let l_sym = collector
            .compute_graph_laplacian(layer_id, num_experts)
            .expect("graph laplacian computation");
        assert_eq!(l_sym.len(), 16);

        let family_0 = collector
            .extract_expert_family(layer_id, 0, num_experts, 1)
            .expect("family extraction");
        assert_eq!(family_0, vec![1], "Expert 0's top family member should be 1");

        let family_2 = collector
            .extract_expert_family(layer_id, 2, num_experts, 1)
            .expect("family extraction");
        assert_eq!(family_2, vec![3], "Expert 2's top family member should be 3");
    }
}


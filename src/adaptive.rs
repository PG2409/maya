use crate::semantic::{elapsed_us, Encoding, LearnedGate};
use crate::{
    GpuState, SriInput, MoERoutePlan, ModelProfile, RouteTiming, RouterConfig, SelectedExpert,
};
use kompact::prelude::*;
use std::collections::HashSet;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[derive(Debug)]
struct GateRequest {
    input: SriInput,
    models: Vec<ModelProfile>,
    resident: HashSet<String>,
    gpu: GpuState,
    encoding: Encoding,
    memory_context: Vec<String>,
    memory_search_us: u64,
    gate: LearnedGate,
    config: RouterConfig,
    queued_at: Instant,
    reply: mpsc::Sender<Result<MoERoutePlan, String>>,
}

#[derive(ComponentDefinition)]
struct GateComponent {
    ctx: ComponentContext<Self>,
}

impl GateComponent {
    fn new() -> Self {
        Self {
            ctx: ComponentContext::uninitialised(),
        }
    }
}

ignore_lifecycle!(GateComponent);

impl Actor for GateComponent {
    type Message = GateRequest;

    fn receive_local(&mut self, request: Self::Message) -> HandlerResult {
        let queue_us = elapsed_us(request.queued_at.elapsed());
        let affinity_pinned = core_affinity::get_core_ids().is_some_and(|ids| {
            if ids.is_empty() {
                return false;
            }
            let target_core = if let Some(target_id) = request.config.router_core_id {
                ids.iter()
                    .find(|id| id.id == target_id)
                    .copied()
                    .or_else(|| ids.first().copied())
            } else {
                // Topology-aware pinning: default to logical core 0 (dedicated Performance core on hybrid CPUs)
                ids.first().copied()
            };
            target_core.is_some_and(core_affinity::set_for_current)
        });
        let started = Instant::now();
        let mut result = semantic_route(
            &request.input,
            &request.models,
            &request.resident,
            request.gpu,
            &request.encoding.vector,
            request.memory_context,
            &request.gate,
            &request.config,
        );
        if let Ok(plan) = &mut result {
            plan.timing = RouteTiming {
                encoder_wall_us: request.encoding.wall_us,
                memory_search_us: request.memory_search_us,
                queue_us,
                gate_us: elapsed_us(started.elapsed()),
                affinity_pinned,
            };
        }
        let _ = request.reply.send(result);
        Ok(Handled::Ok)
    }
}

/// Kompact component with an explicit in-flight limit before messages enter the actor mailbox.
pub struct KompactRouter {
    system: Option<KompactSystem>,
    actor: ActorRef<GateRequest>,
    permits: Arc<(Mutex<usize>, Condvar)>,
    capacity: usize,
}

impl KompactRouter {
    pub fn start(capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("router capacity must be positive".into());
        }
        let mut config = KompactConfig::default();
        config.set_config_value(&kompact::config_keys::system::THREADS, 1usize);
        let system = config
            .build()
            .wait()
            .map_err(|e| format!("Kompact startup: {e}"))?;
        let component = system.create(GateComponent::new);
        system.start(&component);
        let actor = component.actor_ref();
        Ok(Self {
            system: Some(system),
            actor,
            permits: Arc::new((Mutex::new(0), Condvar::new())),
            capacity,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        input: SriInput,
        models: Vec<ModelProfile>,
        resident: HashSet<String>,
        gpu: GpuState,
        encoding: Encoding,
        memory_context: Vec<String>,
        memory_search_us: u64,
        gate: LearnedGate,
        config: RouterConfig,
    ) -> Result<MoERoutePlan, String> {
        let (lock, wake) = &*self.permits;
        let mut count = lock.lock().map_err(|e| e.to_string())?;
        while *count >= self.capacity {
            count = wake.wait(count).map_err(|e| e.to_string())?;
        }
        *count += 1;
        drop(count);
        let (reply, receiver) = mpsc::channel();
        self.actor.tell(GateRequest {
            input,
            models,
            resident,
            gpu,
            encoding,
            memory_context,
            memory_search_us,
            gate,
            config,
            queued_at: Instant::now(),
            reply,
        });
        let result = receiver
            .recv()
            .map_err(|e| format!("Kompact router did not reply: {e}"))?;
        let mut count = lock.lock().map_err(|e| e.to_string())?;
        *count -= 1;
        wake.notify_one();
        result
    }
}

impl Drop for KompactRouter {
    fn drop(&mut self) {
        if let Some(system) = self.system.take() {
            let _ = system.shutdown().wait();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn semantic_route(
    input: &SriInput,
    models: &[ModelProfile],
    resident: &HashSet<String>,
    gpu: GpuState,
    embedding: &[f32],
    memory_context: Vec<String>,
    gate: &LearnedGate,
    config: &RouterConfig,
) -> Result<MoERoutePlan, String> {
    if models.is_empty() {
        return Err("No installed Ollama models".into());
    }
    if embedding.is_empty() {
        return Err("empty CPU embedding".into());
    }
    let mut selected: Vec<SelectedExpert> = models
        .iter()
        .filter(|model| {
            !model.name.to_ascii_lowercase().contains("embed") && model.name != config.encoder_model
        })
        .map(|model| {
            let hot = resident.contains(&model.name);
            let size_gb = model.size_bytes as f32 / 1_000_000_000.0;
            let cold_cost = if hot {
                0.0
            } else {
                config.cold_penalty * size_gb
            };
            let load_cost = config.gpu_load_penalty * gpu.utilization * size_gb;
            let capacity_cost = if gpu.available && !hot && model.size_bytes > gpu.free_bytes {
                0.5
            } else {
                0.0
            };
            SelectedExpert {
                model: model.name.clone(),
                score: gate.score(&model.name, embedding)
                    - cold_cost
                    - load_cost
                    - capacity_cost
                    - config.latency_penalty * gate.latency_ms(&model.name) / 1000.0,
                gate_weight: 0.0,
                device: if gpu.available { "gpu" } else { "cpu" }.into(),
                in_vram: hot,
            }
        })
        .collect();
    if selected.is_empty() {
        return Err("No generative model is installed".into());
    }
    for e in &mut selected {
        if !e.score.is_finite() {
            e.score = 0.0;
        }
    }
    selected.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.model.cmp(&b.model))
    });
    selected.truncate(config.top_k.max(1));
    let max = selected[0].score;
    let exps: Vec<f32> = selected.iter().map(|e| (e.score - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let uniform = 1.0 / selected.len() as f32;
    for (selected, exp) in selected.iter_mut().zip(exps) {
        selected.gate_weight = if sum.is_finite() && sum > 0.0 { exp / sum } else { uniform };
    }
    Ok(MoERoutePlan {
        task_id: input.id(),
        active_experts: selected,
        memory_context,
        context_embedding: embedding.to_vec(),
        gpu,
        timing: RouteTiming::default(),
    })
}

/// Concept 5: Selects an Architect Model (Heavy/Capable/Cold-Tolerant for compact blueprints)
/// and a Drafter Model (Fastest/VRAM-Resident for expansion).
pub fn select_cascade_pair<'a>(
    models: &'a [ModelProfile],
    resident: &HashSet<String>,
    _gpu: &GpuState,
    gate: &LearnedGate,
    embedding: &[f32],
    config: &RouterConfig,
) -> Result<(&'a ModelProfile, &'a ModelProfile), String> {
    let generative: Vec<&ModelProfile> = models
        .iter()
        .filter(|m| {
            !m.name.to_ascii_lowercase().contains("embed") && m.name != config.encoder_model
        })
        .collect();

    if generative.is_empty() {
        return Err("No generative models installed for cascading".into());
    }

    if generative.len() == 1 {
        return Ok((generative[0], generative[0]));
    }

    // Architect: model with highest score for capacity/knowledge
    // Architect produces only 96 tokens, so cold penalty is negligible!
    let mut ranked_architect = generative.clone();
    ranked_architect.sort_by(|a, b| {
        let score_a = gate.score(&a.name, embedding) + (a.size_bytes as f32 / 1_000_000_000.0) * 0.2;
        let score_b = gate.score(&b.name, embedding) + (b.size_bytes as f32 / 1_000_000_000.0) * 0.2;
        score_b.total_cmp(&score_a)
    });
    let architect = ranked_architect[0];

    // Drafter: prefer hot VRAM models with lowest latency and smaller size for maximum tokens/sec
    let mut ranked_drafter = generative.clone();
    ranked_drafter.sort_by(|a, b| {
        let hot_a = resident.contains(&a.name);
        let hot_b = resident.contains(&b.name);
        if hot_a != hot_b {
            return hot_b.cmp(&hot_a); // hot preferred
        }
        let lat_a = gate.latency_ms(&a.name);
        let lat_b = gate.latency_ms(&b.name);
        if (lat_a - lat_b).abs() > 1.0 {
            return lat_a.total_cmp(&lat_b); // lower latency preferred
        }
        // smaller size preferred for draft expansion speed
        a.size_bytes.cmp(&b.size_bytes)
    });
    let drafter = ranked_drafter[0];

    Ok((architect, drafter))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_gate_controls_route() {
        let input = SriInput::Prompt {
            id: 1,
            text: "question".into(),
        };
        let models = vec!["a", "b"]
            .into_iter()
            .map(|name| ModelProfile {
                name: name.into(),
                size_bytes: 1,
            })
            .collect::<Vec<_>>();
        let mut gate = LearnedGate::default();
        for _ in 0..20 {
            gate.train("b", &["a".into(), "b".into()], &[1.0, 0.0], 0.5)
                .unwrap();
        }
        let plan = semantic_route(
            &input,
            &models,
            &HashSet::new(),
            GpuState::default(),
            &[1.0, 0.0],
            vec![],
            &gate,
            &RouterConfig::default(),
        )
        .unwrap();
        assert_eq!(plan.active_experts[0].model, "b");
    }

    #[test]
    fn cascade_pair_selection() {
        let models = vec![
            ModelProfile {
                name: "heavy-reasoner:14b".into(),
                size_bytes: 9_000_000_000,
            },
            ModelProfile {
                name: "fast-coder:1.5b".into(),
                size_bytes: 1_200_000_000,
            },
        ];
        let mut resident = HashSet::new();
        resident.insert("fast-coder:1.5b".into());

        let gate = LearnedGate::default();
        let config = RouterConfig::default();
        let embedding = vec![1.0, 0.0];

        let (arch, draft) = select_cascade_pair(
            &models,
            &resident,
            &GpuState::default(),
            &gate,
            &embedding,
            &config,
        )
        .unwrap();

        assert_eq!(arch.name, "heavy-reasoner:14b");
        assert_eq!(draft.name, "fast-coder:1.5b");
    }
}


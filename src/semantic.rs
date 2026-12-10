use crate::ollama_request;
use hnsw::distance::Cosine;
use hnsw::{persist, Builder, Hnsw};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Encoding {
    pub vector: Vec<f32>,
    pub wall_us: u64,
    pub model_ns: u64,
}

#[derive(Clone, Debug)]
pub struct CpuEncoder {
    pub endpoint: String,
    pub model: String,
}

impl CpuEncoder {
    pub fn encode(&self, text: &str) -> Result<Encoding, String> {
        let started = Instant::now();
        let body = serde_json::json!({
            "model": self.model,
            "input": text,
            "keep_alive": "5m",
            "options": {"num_gpu": 0}
        });
        let response = ollama_request(&self.endpoint, "/api/embed", Some(&body))?;
        let vector: Vec<f32> = response["embeddings"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|v| v.as_array())
            .ok_or("CPU encoder returned no embedding")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|n| n as f32)
                    .ok_or("invalid embedding value")
            })
            .collect::<Result<_, _>>()?;
        if vector.is_empty() || vector.iter().any(|v| !v.is_finite()) {
            return Err("CPU encoder returned an invalid embedding".into());
        }
        Ok(Encoding {
            vector: normalize(vector),
            wall_us: started.elapsed().as_micros() as u64,
            model_ns: response["total_duration"].as_u64().unwrap_or(0),
        })
    }
}

pub fn normalize(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vector {
            *v /= norm;
        }
    }
    vector
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexedMemory {
    pub text: String,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub model_tag: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MemoryFile {
    encoder_model: String,
    entries: Vec<IndexedMemory>,
}

pub struct MemoryIndex {
    path: PathBuf,
    encoder_model: String,
    entries: Vec<IndexedMemory>,
    index: Hnsw<Cosine>,
}

impl MemoryIndex {
    pub fn load(path: &Path, encoder_model: &str) -> Result<Self, String> {
        let index_path = path.with_extension("hnsw");
        let data: MemoryFile = if path.exists() {
            serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| format!("memory metadata: {e}"))?
        } else {
            MemoryFile {
                encoder_model: encoder_model.into(),
                entries: vec![],
            }
        };
        if data.encoder_model != encoder_model {
            return Err(format!(
                "memory was encoded with {}; configure that model or rebuild the index",
                data.encoder_model
            ));
        }
        let index = if index_path.exists() {
            let loaded = persist::load(&index_path, Cosine).map_err(|e| e.to_string())?;
            if loaded.len() == data.entries.len() {
                loaded
            } else {
                build_index(&data.entries)?
            }
        } else {
            build_index(&data.entries)?
        };
        Ok(Self {
            path: path.into(),
            encoder_model: encoder_model.into(),
            entries: data.entries,
            index,
        })
    }

    pub fn add(&mut self, text: String, vector: Vec<f32>) -> Result<(), String> {
        self.add_with_tag(text, vector, None)
    }

    pub fn add_with_tag(
        &mut self,
        text: String,
        vector: Vec<f32>,
        model_tag: Option<String>,
    ) -> Result<(), String> {
        if text.trim().is_empty() || vector.is_empty() || vector.iter().any(|x| !x.is_finite()) {
            return Err("memory entry or embedding is invalid".into());
        }
        if let Some(first) = self.entries.first() {
            if first.vector.len() != vector.len() {
                return Err("memory embedding dimension changed".into());
            }
        }
        self.index.insert(vector.clone());
        self.entries.push(IndexedMemory {
            text,
            vector,
            model_tag,
        });
        self.save()
    }

    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<String>, String> {
        let (contexts, _) = self.search_with_affinity(query, k)?;
        Ok(contexts)
    }

    pub fn search_with_affinity(
        &self,
        query: &[f32],
        k: usize,
    ) -> Result<(Vec<String>, HashMap<String, f32>), String> {
        if self.entries.is_empty() {
            return Ok((vec![], HashMap::new()));
        }
        if query.len() != self.entries[0].vector.len() {
            return Err("memory query dimension changed".into());
        }
        let hits = self.index.search(query, k, 64.max(k));
        let mut contexts = Vec::with_capacity(hits.len());
        let mut affinity: HashMap<String, f32> = HashMap::new();

        for hit in hits {
            let entry = &self.entries[hit.id];
            contexts.push(entry.text.clone());
            if let Some(tag) = &entry.model_tag {
                let sim: f32 = query.iter().zip(&entry.vector).map(|(a, b)| a * b).sum();
                if sim > 0.0 {
                    let boost = affinity.entry(tag.clone()).or_insert(0.0);
                    *boost += sim * 0.25;
                }
            }
        }
        Ok((contexts, affinity))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let data = MemoryFile {
            encoder_model: self.encoder_model.clone(),
            entries: self.entries.clone(),
        };
        let tmp = self.path.with_extension("json.tmp");
        fs::write(
            &tmp,
            serde_json::to_vec_pretty(&data).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        // Windows cannot rename over an existing file. The vector graph can always be rebuilt from metadata.
        fs::copy(&tmp, &self.path).map_err(|e| e.to_string())?;
        fs::remove_file(&tmp).map_err(|e| e.to_string())?;
        persist::save(&self.index, self.path.with_extension("hnsw")).map_err(|e| e.to_string())
    }
}

fn build_index(entries: &[IndexedMemory]) -> Result<Hnsw<Cosine>, String> {
    let mut index = Builder::new()
        .m(16)
        .ef_construction(100)
        .seed(42)
        .build(Cosine);
    let dim = entries.first().map(|e| e.vector.len());
    for entry in entries {
        if Some(entry.vector.len()) != dim {
            return Err("inconsistent memory dimensions".into());
        }
        index.insert(entry.vector.clone());
    }
    Ok(index)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplaySample {
    pub model: String,
    pub query: Vec<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LearnedGate {
    pub encoder_model: String,
    pub weights: HashMap<String, Vec<f32>>,
    pub training_examples: u64,
    #[serde(default)]
    pub observed_latency_ms: HashMap<String, f32>,
    #[serde(default)]
    pub replay_buffer: Vec<ReplaySample>,
    #[serde(default)]
    pub memory_affinity: HashMap<String, f32>,
}

impl LearnedGate {
    pub fn load(path: &Path, encoder_model: &str) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                encoder_model: encoder_model.into(),
                ..Self::default()
            });
        }
        let gate: Self = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if gate.encoder_model != encoder_model {
            return Err("gate encoder model mismatch".into());
        }
        Ok(gate)
    }

    pub fn set_memory_affinity(&mut self, affinity: HashMap<String, f32>) {
        self.memory_affinity = affinity;
    }

    pub fn score(&self, model: &str, query: &[f32]) -> f32 {
        let base_score = self
            .weights
            .get(model)
            .filter(|w| w.len() == query.len())
            .map(|w| w.iter().zip(query).map(|(a, b)| a * b).sum())
            .unwrap_or(0.0);
        let affinity_boost = self.memory_affinity.get(model).copied().unwrap_or(0.0);
        base_score + affinity_boost
    }

    pub fn latency_ms(&self, model: &str) -> f32 {
        self.observed_latency_ms.get(model).copied().unwrap_or(0.0)
    }

    pub fn observe_latency(&mut self, model: &str, latency_ms: f32) {
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return;
        }
        let previous = self.observed_latency_ms.get(model).copied();
        let updated = previous.map_or(latency_ms, |old| old * 0.8 + latency_ms * 0.2);
        self.observed_latency_ms.insert(model.into(), updated);
    }

    pub fn train(
        &mut self,
        target: &str,
        models: &[String],
        query: &[f32],
        learning_rate: f32,
    ) -> Result<(), String> {
        if !models.iter().any(|m| m == target) {
            return Err(format!("target model {target} is not installed"));
        }
        if query.is_empty() || !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("invalid training input".into());
        }
        for model in models {
            self.weights
                .entry(model.clone())
                .or_insert_with(|| vec![0.0; query.len()]);
        }

        // Add to Experience Replay buffer (bounded to 64 to avoid catastrophic forgetting)
        self.replay_buffer.push(ReplaySample {
            model: target.into(),
            query: query.to_vec(),
        });
        if self.replay_buffer.len() > 64 {
            self.replay_buffer.remove(0);
        }

        let l2_decay = 0.001 * learning_rate;
        let num_steps = 4;

        // Mini-batch SGD steps across current sample and samples from replay buffer
        for step in 0..num_steps {
            let (sample_target, sample_query) = if step == 0 || self.replay_buffer.is_empty() {
                (target, query)
            } else {
                let idx = (self.training_examples as usize + step) % self.replay_buffer.len();
                let sample = &self.replay_buffer[idx];
                (sample.model.as_str(), sample.query.as_slice())
            };

            if sample_query.len() != query.len() {
                continue;
            }

            let scores: Vec<f32> = models
                .iter()
                .map(|m| {
                    self.weights
                        .get(m)
                        .map(|w| w.iter().zip(sample_query).map(|(a, b)| a * b).sum())
                        .unwrap_or(0.0)
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            for (model, probability) in models.iter().zip(exp.iter().map(|e| e / sum)) {
                let label = if model == sample_target { 1.0 } else { 0.0 };
                let weights = self.weights.get_mut(model).ok_or("missing gate weights")?;
                if weights.len() != sample_query.len() {
                    return Err("gate dimension changed".into());
                }
                for (w, &x) in weights.iter_mut().zip(sample_query) {
                    let grad = (label - probability) * x - l2_decay * *w;
                    *w += learning_rate * grad;
                }
            }
        }
        self.training_examples += 1;
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(
            path,
            serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    }
}

pub fn elapsed_us(duration: Duration) -> u64 {
    duration.as_micros() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_gate_changes_ranking() {
        let mut gate = LearnedGate::default();
        let models = vec!["code".into(), "math".into()];
        for _ in 0..20 {
            gate.train("code", &models, &[1.0, 0.0], 0.5).unwrap();
        }
        assert!(gate.score("code", &[1.0, 0.0]) > gate.score("math", &[1.0, 0.0]));
    }

    #[test]
    fn persistent_index_round_trip() {
        let path = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-memory-{}.json", std::process::id()));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(path.with_extension("hnsw"));
        let mut index = MemoryIndex::load(&path, "test-encoder").unwrap();
        index.add("alpha".into(), vec![1.0, 0.0]).unwrap();
        index.add("beta".into(), vec![0.0, 1.0]).unwrap();
        drop(index);
        let loaded = MemoryIndex::load(&path, "test-encoder").unwrap();
        assert_eq!(loaded.search(&[1.0, 0.0], 1).unwrap(), vec!["alpha"]);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(path.with_extension("hnsw"));
    }
}

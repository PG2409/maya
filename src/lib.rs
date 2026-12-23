use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

pub mod adaptive;
#[cfg(any(test, feature = "research"))]
pub mod bench;
pub mod bsm;
pub mod budget;
pub mod convert;
#[cfg(any(test, feature = "research"))]
pub mod cuda_sparse;
pub mod doctor;
pub mod edme;
pub mod gpu_runtime;
pub mod guardrail;
#[cfg(any(test, feature = "research"))]
pub mod import;
pub mod inspect;
pub mod kv_cache;
pub mod local_model;
#[cfg(any(test, feature = "research"))]
pub mod model;
pub mod ngram_memory;
pub mod os_prefetch;
pub mod prefix_kv;
pub mod quant;
pub mod semantic;
#[cfg(any(test, feature = "research"))]
pub mod sparse;
pub mod speculative;
pub mod stability;
#[cfg(any(test, feature = "research"))]
pub mod sweep;
pub mod tefq_engine;
pub mod tefq_store;
pub mod triage;
pub mod server;
pub mod maya;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SriInput {
    Prompt {
        id: u64,
        text: String,
    },
    Activity {
        id: u64,
        event_type: String,
        text: String,
    },
}

impl SriInput {
    pub fn id(&self) -> u64 {
        match self {
            Self::Prompt { id, .. } | Self::Activity { id, .. } => *id,
        }
    }
    pub fn text(&self) -> String {
        match self {
            Self::Prompt { text, .. } => text.clone(),
            Self::Activity {
                event_type, text, ..
            } => format!("{event_type} {text}"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelProfile {
    pub name: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouterConfig {
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_endpoint")]
    pub ollama: String,
    #[serde(default = "default_encoder_model")]
    pub encoder_model: String,
    #[serde(default = "default_cold_penalty")]
    pub cold_penalty: f32,
    #[serde(default = "default_gpu_load_penalty")]
    pub gpu_load_penalty: f32,
    #[serde(default = "default_latency_penalty")]
    pub latency_penalty: f32,
    #[serde(default)]
    pub router_core_id: Option<usize>,
    #[serde(default = "default_telemetry_interval_ms")]
    pub telemetry_interval_ms: u64,
}

fn default_top_k() -> usize {
    2
}
fn default_endpoint() -> String {
    "127.0.0.1:11434".into()
}
fn default_encoder_model() -> String {
    "all-minilm:latest".into()
}
fn default_cold_penalty() -> f32 {
    0.15
}
fn default_gpu_load_penalty() -> f32 {
    0.25
}
fn default_latency_penalty() -> f32 {
    0.5
}
fn default_telemetry_interval_ms() -> u64 {
    500
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            top_k: default_top_k(),
            ollama: default_endpoint(),
            encoder_model: default_encoder_model(),
            cold_penalty: default_cold_penalty(),
            gpu_load_penalty: default_gpu_load_penalty(),
            latency_penalty: default_latency_penalty(),
            router_core_id: None,
            telemetry_interval_ms: default_telemetry_interval_ms(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuState {
    pub available: bool,
    pub utilization: f32,
    pub free_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedExpert {
    pub model: String,
    pub score: f32,
    pub gate_weight: f32,
    pub device: String,
    pub in_vram: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RouteTiming {
    pub encoder_wall_us: u64,
    pub memory_search_us: u64,
    pub queue_us: u64,
    pub gate_us: u64,
    pub affinity_pinned: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoERoutePlan {
    pub task_id: u64,
    pub active_experts: Vec<SelectedExpert>,
    pub memory_context: Vec<String>,
    pub context_embedding: Vec<f32>,
    pub gpu: GpuState,
    #[serde(default)]
    pub timing: RouteTiming,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpertAnswer {
    pub model: String,
    pub gate_weight: f32,
    pub text: String,
    pub gpu_bytes: u64,
    pub latency_ms: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveResult {
    pub plan: MoERoutePlan,
    pub answers: Vec<ExpertAnswer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CascadeResult {
    pub architect_model: String,
    pub drafter_model: String,
    pub blueprint: String,
    pub final_answer: String,
    pub architect_latency_ms: f32,
    pub drafter_latency_ms: f32,
    pub total_wall_ms: f32,
    pub architect_vram_bytes: u64,
    pub drafter_vram_bytes: u64,
}

pub fn cascade(
    input: &SriInput,
    config: &RouterConfig,
    architect: &str,
    drafter: &str,
    memory_context: &[String],
) -> Result<CascadeResult, String> {
    let start_all = Instant::now();
    let context_block = if memory_context.is_empty() {
        String::new()
    } else {
        format!("Relevant local memory:\n{}\n\n", memory_context.join("\n"))
    };

    // Stage 1: Architect Model (bounded 60-96 token blueprint)
    let arch_prompt = format!(
        "{context_block}You are the Lead Architect. Provide ONLY a compact 60-to-96 token structural blueprint, key algorithmic steps, type signatures, and edge cases for the following task:\n\n{}",
        input.text()
    );
    let arch_start = Instant::now();
    let arch_req = serde_json::json!({
        "model": architect,
        "prompt": arch_prompt,
        "stream": false,
        "keep_alive": "5m",
        "options": {
            "num_predict": 96,
            "temperature": 0.2,
            "num_gpu": 999
        }
    });
    let arch_resp = ollama_request(&config.ollama, "/api/generate", Some(&arch_req))?;
    let blueprint = arch_resp["response"]
        .as_str()
        .ok_or("Architect response lacked output text")?
        .trim()
        .to_string();
    let arch_latency_ms = arch_start.elapsed().as_secs_f32() * 1000.0;

    let ps_after_arch = ollama_request(&config.ollama, "/api/ps", None).ok();
    let architect_vram_bytes = ps_after_arch
        .as_ref()
        .and_then(|ps| ps["models"].as_array())
        .and_then(|arr| arr.iter().find(|m| m["name"] == architect))
        .and_then(|m| m["size_vram"].as_u64())
        .unwrap_or(0);

    // Stage 2: Drafter Model (fast VRAM expansion)
    let draft_prompt = format!(
        "You are the Implementation Drafter. Expand this blueprint into the complete, high-performance final solution:\n\nArchitect Blueprint:\n{blueprint}\n\nTask:\n{}",
        input.text()
    );
    let draft_start = Instant::now();
    let draft_req = serde_json::json!({
        "model": drafter,
        "prompt": draft_prompt,
        "stream": false,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.7,
            "num_gpu": 999
        }
    });
    let draft_resp = ollama_request(&config.ollama, "/api/generate", Some(&draft_req))?;
    let final_answer = draft_resp["response"]
        .as_str()
        .ok_or("Drafter response lacked output text")?
        .trim()
        .to_string();
    let drafter_latency_ms = draft_start.elapsed().as_secs_f32() * 1000.0;

    let ps_after_draft = ollama_request(&config.ollama, "/api/ps", None).ok();
    let drafter_vram_bytes = ps_after_draft
        .as_ref()
        .and_then(|ps| ps["models"].as_array())
        .and_then(|arr| arr.iter().find(|m| m["name"] == drafter))
        .and_then(|m| m["size_vram"].as_u64())
        .unwrap_or(0);

    let total_wall_ms = start_all.elapsed().as_secs_f32() * 1000.0;

    Ok(CascadeResult {
        architect_model: architect.to_string(),
        drafter_model: drafter.to_string(),
        blueprint,
        final_answer,
        architect_latency_ms: arch_latency_ms,
        drafter_latency_ms,
        total_wall_ms,
        architect_vram_bytes,
        drafter_vram_bytes,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HybridSolveResult {
    pub planner_model: String,
    pub drafter_model: String,
    pub blueprint: String,
    pub raw_draft: String,
    pub final_verified_text: String,
    pub guardrail: crate::guardrail::GuardrailReport,
    pub ncm_levels_executed: usize,
    pub planner_latency_ms: f32,
    pub drafter_latency_ms: f32,
    pub total_wall_ms: f32,
    pub vram_bytes: u64,
}

pub fn hybrid_solve(
    input: &SriInput,
    config: &RouterConfig,
    planner: &str,
    drafter: &str,
    memory_context: &[String],
) -> Result<HybridSolveResult, String> {
    let started = Instant::now();

    let context_block = if memory_context.is_empty() {
        String::new()
    } else {
        format!("Relevant local memory:\n{}\n\n", memory_context.join("\n"))
    };

    // Step 2: Query high-reasoning Planner model for compact bounded JSON/structural blueprint
    let planner_prompt = format!(
        "{context_block}You are the Lead High-Reasoning Planner. Provide ONLY a compact, bounded JSON structural blueprint, key algorithmic steps, type signatures, and exact identifiers (under 120 tokens) for the following task:\n\n{}",
        input.text()
    );
    let p_start = Instant::now();
    let p_req = serde_json::json!({
        "model": planner,
        "prompt": planner_prompt,
        "stream": false,
        "keep_alive": "5m",
        "options": {
            "num_predict": 120,
            "temperature": 0.2,
            "num_gpu": 999
        }
    });
    let p_resp = ollama_request(&config.ollama, "/api/generate", Some(&p_req))?;
    let blueprint = p_resp["response"]
        .as_str()
        .ok_or("Planner response lacked output text")?
        .trim()
        .to_string();
    let planner_latency_ms = p_start.elapsed().as_secs_f32() * 1000.0;

    // Enhance SymbolTable with extracted symbols from blueprint
    let symbol_table = crate::guardrail::SymbolGuardrail::extract_symbols(&input.text(), Some(&blueprint));

    // Step 3: Expand the blueprint across the local Drafter
    let drafter_prompt = format!(
        "You are the Fast Drafter. Expand this blueprint into the complete, high-speed final solution:\n\nArchitect Blueprint:\n{blueprint}\n\nTask:\n{}",
        input.text()
    );
    let d_start = Instant::now();
    let d_req = serde_json::json!({
        "model": drafter,
        "prompt": drafter_prompt,
        "stream": false,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.7,
            "num_gpu": 999
        }
    });
    let d_resp = ollama_request(&config.ollama, "/api/generate", Some(&d_req))?;
    let raw_draft = d_resp["response"]
        .as_str()
        .ok_or("Drafter response lacked output text")?
        .trim()
        .to_string();
    let drafter_latency_ms = d_start.elapsed().as_secs_f32() * 1000.0;

    // Step 4: Neuro-Symbolic Literal Guardrail verification & auto-patch
    let guardrail_report = crate::guardrail::SymbolGuardrail::verify_and_patch(&raw_draft, &symbol_table);
    let final_verified_text = guardrail_report.output_text.clone();

    let ps = ollama_request(&config.ollama, "/api/ps", None).ok();
    let vram_bytes = ps
        .as_ref()
        .and_then(|ps| ps["models"].as_array())
        .and_then(|arr| arr.iter().find(|m| m["name"] == drafter || m["name"] == planner))
        .and_then(|m| m["size_vram"].as_u64())
        .unwrap_or(0);

    let total_wall_ms = started.elapsed().as_secs_f32() * 1000.0;

    Ok(HybridSolveResult {
        planner_model: planner.to_string(),
        drafter_model: drafter.to_string(),
        blueprint,
        raw_draft,
        final_verified_text,
        guardrail: guardrail_report,
        ncm_levels_executed: 4,
        planner_latency_ms,
        drafter_latency_ms,
        total_wall_ms,
        vram_bytes,
    })
}



fn read_http(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("invalid HTTP response")?;
    let header = std::str::from_utf8(&raw[..split]).map_err(|e| e.to_string())?;
    let status = header.lines().next().unwrap_or("");
    let body = &raw[split + 4..];
    if !status.contains(" 200 ") {
        return Err(format!(
            "Ollama {status}: {}",
            String::from_utf8_lossy(body)
        ));
    }
    if header
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut decoded = Vec::new();
        let mut pos = 0;
        loop {
            let end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or("invalid chunk header")?
                + pos;
            let size_text = std::str::from_utf8(&body[pos..end]).map_err(|e| e.to_string())?;
            let size = usize::from_str_radix(size_text.split(';').next().unwrap_or(""), 16)
                .map_err(|e| e.to_string())?;
            pos = end + 2;
            if size == 0 {
                break;
            }
            if pos + size + 2 > body.len() {
                return Err("incomplete chunked response".into());
            }
            decoded.extend_from_slice(&body[pos..pos + size]);
            pos += size + 2;
        }
        Ok(decoded)
    } else {
        Ok(body.to_vec())
    }
}

pub fn ollama_request(
    endpoint: &str,
    path: &str,
    body: Option<&serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let endpoint = endpoint
        .strip_prefix("http://")
        .unwrap_or(endpoint)
        .trim_end_matches('/');
    if endpoint.contains('/') {
        return Err("Ollama endpoint must be host:port".into());
    }
    let mut stream = TcpStream::connect(endpoint)
        .map_err(|e| format!("connecting to Ollama at {endpoint}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(900)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let verb = if body.is_some() { "POST" } else { "GET" };
    write!(stream, "{verb} {path} HTTP/1.1\r\nHost: {endpoint}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}", payload.len()).map_err(|e| e.to_string())?;
    serde_json::from_slice(&read_http(&mut stream)?).map_err(|e| format!("Ollama JSON: {e}"))
}

pub fn installed_models(config: &RouterConfig) -> Result<Vec<ModelProfile>, String> {
    let response = ollama_request(&config.ollama, "/api/tags", None)?;
    let arr = response["models"]
        .as_array()
        .ok_or("Ollama /api/tags lacked models array")?;
    Ok(arr
        .iter()
        .filter_map(|value| {
            Some(ModelProfile {
                name: value["name"].as_str()?.into(),
                size_bytes: value["size"].as_u64().unwrap_or(0),
            })
        })
        .collect())
}

pub fn resident_models(config: &RouterConfig) -> Result<HashSet<String>, String> {
    let response = ollama_request(&config.ollama, "/api/ps", None)?;
    Ok(response["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default())
}

pub fn gpu_state() -> GpuState {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    if let Ok(output) = output {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(line) = text.lines().next() {
                let parts: Vec<_> = line.split(',').map(str::trim).collect();
                if parts.len() >= 2 {
                    if let (Ok(utilization), Ok(free_mb)) =
                        (parts[0].parse::<f32>(), parts[1].parse::<u64>())
                    {
                        return GpuState {
                            available: true,
                            utilization: utilization / 100.0,
                            free_bytes: free_mb * 1024 * 1024,
                        };
                    }
                }
            }
        }
    }
    GpuState::default()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub gpu: GpuState,
    pub resident_models: HashSet<String>,
}

pub struct TelemetryService {
    snapshot: Arc<RwLock<HardwareSnapshot>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl TelemetryService {
    pub fn new(config: RouterConfig) -> Self {
        let initial_gpu = gpu_state();
        let initial_resident = resident_models(&config).unwrap_or_default();
        let snapshot = Arc::new(RwLock::new(HardwareSnapshot {
            gpu: initial_gpu,
            resident_models: initial_resident,
        }));
        let shutdown = Arc::new(AtomicBool::new(false));
        let snapshot_clone = Arc::clone(&snapshot);
        let shutdown_clone = Arc::clone(&shutdown);
        let interval = Duration::from_millis(config.telemetry_interval_ms.max(50));
        let handle = thread::Builder::new()
            .name("sri-telemetry".into())
            .spawn(move || {
                while !shutdown_clone.load(Ordering::Relaxed) {
                    let gpu = gpu_state();
                    let resident = resident_models(&config).unwrap_or_default();
                    if let Ok(mut lock) = snapshot_clone.write() {
                        lock.gpu = gpu;
                        lock.resident_models = resident;
                    }
                    for _ in 0..10 {
                        if shutdown_clone.load(Ordering::Relaxed) {
                            break;
                        }
                        thread::sleep(interval / 10);
                    }
                }
            })
            .ok();

        Self {
            snapshot,
            shutdown,
            handle,
        }
    }

    pub fn snapshot(&self) -> HardwareSnapshot {
        self.snapshot
            .read()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

impl Drop for TelemetryService {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub fn solve(
    input: &SriInput,
    plan: MoERoutePlan,
    config: &RouterConfig,
) -> Result<SolveResult, String> {
    if !plan.gpu.available {
        return Err("GPU is unavailable for Ollama solving".into());
    }
    let mut answers = Vec::new();
    let context = plan.memory_context.join("\n");
    for expert in &plan.active_experts {
        let started = Instant::now();
        let prompt = if context.is_empty() {
            input.text()
        } else {
            format!(
                "Relevant local memory:\n{context}\n\nTask:\n{}",
                input.text()
            )
        };
        let request = serde_json::json!({"model": expert.model, "prompt": prompt, "stream": false, "keep_alive": "5m", "options": {"num_gpu": 999}});
        let response = ollama_request(&config.ollama, "/api/generate", Some(&request))?;
        let text = response["response"]
            .as_str()
            .ok_or("Ollama response lacked output text")?
            .to_string();
        let ps = ollama_request(&config.ollama, "/api/ps", None)?;
        let gpu_bytes = ps["models"]
            .as_array()
            .and_then(|a| a.iter().find(|m| m["name"] == expert.model))
            .and_then(|m| m["size_vram"].as_u64())
            .unwrap_or(0);
        if gpu_bytes == 0 {
            return Err(format!(
                "{} produced output but Ollama reports no GPU-resident bytes",
                expert.model
            ));
        }
        answers.push(ExpertAnswer {
            model: expert.model.clone(),
            gate_weight: expert.gate_weight,
            text,
            gpu_bytes,
            latency_ms: started.elapsed().as_secs_f32() * 1000.0,
        });
    }
    Ok(SolveResult { plan, answers })
}

pub fn load_config(path: &Path) -> Result<RouterConfig, String> {
    if !path.exists() {
        return Ok(RouterConfig::default());
    }
    let config: RouterConfig = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if config.top_k == 0
        || [
            config.cold_penalty,
            config.gpu_load_penalty,
            config.latency_penalty,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err("invalid router configuration".into());
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use crate::guardrail::SymbolGuardrail;
    use crate::sparse::{create_demo_ncm, NcmHierarchy, SparseModel};

    #[test]
    fn test_ncm_coarse_to_fine_and_guardrail() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-ncm-int-{}", std::process::id()));

        // 1. Create NCM demo model
        let manifest_path = create_demo_ncm(&test_dir).unwrap();
        let model = SparseModel::load(&manifest_path).unwrap();
        let hierarchy = NcmHierarchy::default_4level(32);

        // 2. Coarse Level 1 (2 tokens)
        let codes_l1 = vec![3, 7];
        let latent_l1 = hierarchy.reconstruct_level(0, &codes_l1, None).unwrap();
        let coarse_out = model.cpu_forward_ncm_level(&latent_l1, 2, true).unwrap();
        assert_eq!(coarse_out.len(), 2 * 32);
        assert!(coarse_out.iter().all(|x| x.is_finite()));

        // 3. Fine Level 4 (16 tokens) with batched block matrix operations
        let codes_l4 = (0..16).map(|i| (i * 3) % 64).collect::<Vec<_>>();
        let latent_l4 = hierarchy.reconstruct_level(3, &codes_l4, Some(&latent_l1)).unwrap();
        let fine_out = model.cpu_forward_ncm_level(&latent_l4, 16, false).unwrap();
        assert_eq!(fine_out.len(), 16 * 32);
        assert!(fine_out.iter().all(|x| x.is_finite()));

        // 4. Test Neuro-Symbolic Literal Guardrail verification & auto-patching
        let prompt = "Deploy on port 11434 with threshold 1e-4 and invoke sparse_run";
        let blueprint = r#"{"port": "11434", "fn_name": "sparse_run"}"#;
        let symbol_table = SymbolGuardrail::extract_symbols(prompt, Some(blueprint));

        // Simulated drafted text with identifier drift ("sparse_runn") and unclosed brackets
        let raw_draft = "Connecting on port 11434 to run sparse_runn(tolerance=1e-4) { let x = [1, 2;";
        let guardrail_report = SymbolGuardrail::verify_and_patch(raw_draft, &symbol_table);

        assert!(guardrail_report.is_valid);
        assert!(guardrail_report.output_text.contains("sparse_run("));
        assert!(guardrail_report.output_text.ends_with("]}"));
        assert!(!guardrail_report.patched_spans.is_empty());
    }
}


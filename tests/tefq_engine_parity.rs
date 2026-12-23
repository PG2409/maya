use serde::Deserialize;
use sri::tefq_engine::{TefqGenerateConfig, TefqLoadOptions, TefqMoeEngine};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

fn gpu_parity_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[derive(Debug, Deserialize)]
struct GreedyFixtureEntry {
    prompt: String,
    prompt_token_ids: Vec<u32>,
    greedy_token_ids: Vec<u32>,
}

fn require_models() -> bool {
    std::env::var("SRI_REQUIRE_MODELS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn load_fixture(path: &str) -> Option<BTreeMap<String, GreedyFixtureEntry>> {
    if !Path::new(path).exists() {
        if require_models() {
            panic!("SRI_REQUIRE_MODELS=1 set, but fixture '{path}' is missing");
        }
        eprintln!("Skipping parity test: fixture '{path}' not found");
        return None;
    }
    let raw = std::fs::read_to_string(path).expect("read greedy fixture JSON");
    let map: BTreeMap<String, GreedyFixtureEntry> =
        serde_json::from_str(&raw).expect("parse greedy fixture JSON");
    Some(map)
}

#[test]
fn test_olmoe_tefq_3x64_direct_and_capped_parity() {
    let model_dir = r"C:\onep\models\olmoe_tefq";
    let fixture_path = "tests/fixtures/olmoe_greedy_ref.json";
    if !Path::new(model_dir).exists() || !TefqMoeEngine::is_tefq_pack_dir(model_dir) {
        if require_models() {
            panic!("SRI_REQUIRE_MODELS=1 set, but OLMoE TEFQ pack '{model_dir}' is missing");
        }
        eprintln!("Skipping test_olmoe_tefq_3x64_direct_and_capped_parity: '{model_dir}' not found");
        return;
    }
    let Some(fixture) = load_fixture(fixture_path) else {
        return;
    };
    let _gpu_guard = gpu_parity_lock();

    let gen_cfg = TefqGenerateConfig {
        max_tokens: 64,
        greedy: true,
        temperature: 0.0,
        seed: 42,
    };

    // 1. Direct GPU parity (3/3 x 64 tokens)
    let mut direct_engine = TefqMoeEngine::load(
        model_dir,
        TefqLoadOptions {
            vram_cap_mb: None,
            ram_cap_mb: None,
            is_looped: false,
            force_cpu: false,
        },
    )
    .expect("load OLMoE TEFQ DirectGPU");

    // With too little free graphics memory the engine picks the capped mode, and part 1 would test part 2 again.
    let mode = direct_engine.generate("a", &TefqGenerateConfig { max_tokens: 1, ..gen_cfg }).expect("one token").telemetry.mode;
    assert!(mode == "DirectGPU" || !require_models(), "part 1 ran in {mode} mode: free some graphics memory");
    eprintln!("[OLMoE part 1] mode={mode}");

    for key in ["chat", "code", "math"] {
        let entry = fixture
            .get(key)
            .unwrap_or_else(|| panic!("missing '{key}' in {fixture_path}"));
        let enc = direct_engine
            .tokenizer
            .encode(entry.prompt.as_str(), false)
            .expect("tokenize prompt");
        assert_eq!(
            enc.get_ids(),
            entry.prompt_token_ids.as_slice(),
            "OLMoE prompt tokenization mismatch for '{key}'"
        );
        let res = direct_engine
            .generate(&entry.prompt, &gen_cfg)
            .unwrap_or_else(|e| panic!("OLMoE DirectGPU generate('{key}') failed: {e}"));
        let gen_tokens = &res.tokens[entry.prompt_token_ids.len()..];
        assert_eq!(gen_tokens.len(), 64, "OLMoE DirectGPU '{key}' expected 64 generated tokens");
        assert_eq!(
            gen_tokens,
            &entry.greedy_token_ids[..64],
            "OLMoE DirectGPU token-ID mismatch for '{key}'"
        );
        assert!(
            res.telemetry.decode_tok_per_sec > 0.0,
            "OLMoE DirectGPU '{key}' decode_tok_per_sec must be > 0"
        );
        eprintln!(
            "[OLMoE DirectGPU:{key}] decode={:.2} tok/s prefill={:.2} tok/s hot_hits={} warm_hits={} cold_reads={}",
            res.telemetry.decode_tok_per_sec,
            res.telemetry.prefill_tok_per_sec,
            res.telemetry.store.hot_hits,
            res.telemetry.store.warm_hits,
            res.telemetry.store.cold_reads
        );
    }

    // 2. Capped 4-tier streaming parity (1536 MiB VRAM / 1024 MiB RAM)
    drop(direct_engine);
    let mut capped_engine = TefqMoeEngine::load(
        model_dir,
        TefqLoadOptions {
            vram_cap_mb: Some(1536),
            ram_cap_mb: Some(1024),
            is_looped: false,
            force_cpu: false,
        },
    )
    .expect("load OLMoE TEFQ Capped 1536/1024");

    for key in ["chat", "code", "math"] {
        let entry = fixture
            .get(key)
            .unwrap_or_else(|| panic!("missing '{key}' in {fixture_path}"));
        let res = capped_engine
            .generate(&entry.prompt, &gen_cfg)
            .unwrap_or_else(|e| panic!("OLMoE Capped generate('{key}') failed: {e}"));
        let gen_tokens = &res.tokens[entry.prompt_token_ids.len()..];
        assert_eq!(gen_tokens.len(), 64, "OLMoE Capped '{key}' expected 64 generated tokens");
        assert_eq!(
            gen_tokens,
            &entry.greedy_token_ids[..64],
            "OLMoE Capped token-ID mismatch for '{key}'"
        );
        assert!(
            res.telemetry.decode_tok_per_sec > 0.0,
            "OLMoE Capped '{key}' decode_tok_per_sec must be > 0"
        );
        eprintln!(
            "[OLMoE Capped:{key}] decode={:.2} tok/s prefill={:.2} tok/s hot_hits={} warm_hits={} cold_reads={} d2h_demotions={}",
            res.telemetry.decode_tok_per_sec,
            res.telemetry.prefill_tok_per_sec,
            res.telemetry.store.hot_hits,
            res.telemetry.store.warm_hits,
            res.telemetry.store.cold_reads,
            res.telemetry.store.d2h_demotions
        );
    }
}

#[test]
fn test_qwen3_tefq_3x32_parity() {
    let model_dir = r"C:\onep\models\qwen3_30b_tefq";
    let fixture_path = "tests/fixtures/qwen3_greedy_ref.json";
    if !Path::new(model_dir).exists() || !TefqMoeEngine::is_tefq_pack_dir(model_dir) {
        if require_models() {
            panic!("SRI_REQUIRE_MODELS=1 set, but Qwen3 TEFQ pack '{model_dir}' is missing");
        }
        eprintln!("Skipping test_qwen3_tefq_3x32_parity: '{model_dir}' not found");
        return;
    }
    let Some(fixture) = load_fixture(fixture_path) else {
        return;
    };
    let _gpu_guard = gpu_parity_lock();

    let mut engine = TefqMoeEngine::load(
        model_dir,
        TefqLoadOptions {
            vram_cap_mb: Some(5632),
            ram_cap_mb: Some(9216),
            is_looped: false,
            force_cpu: false,
        },
    )
    .expect("load Qwen3 TEFQ");

    let gen_cfg = TefqGenerateConfig {
        max_tokens: 32,
        greedy: true,
        temperature: 0.0,
        seed: 42,
    };

    for key in ["chat", "code", "math"] {
        let entry = fixture
            .get(key)
            .unwrap_or_else(|| panic!("missing '{key}' in {fixture_path}"));
        let enc = engine
            .tokenizer
            .encode(entry.prompt.as_str(), false)
            .expect("tokenize prompt");
        assert_eq!(
            enc.get_ids(),
            entry.prompt_token_ids.as_slice(),
            "Qwen3 prompt tokenization mismatch for '{key}'"
        );
        let res = engine
            .generate(&entry.prompt, &gen_cfg)
            .unwrap_or_else(|e| panic!("Qwen3 generate('{key}') failed: {e}"));
        let gen_tokens = &res.tokens[entry.prompt_token_ids.len()..];
        assert_eq!(gen_tokens.len(), 32, "Qwen3 '{key}' expected 32 generated tokens");
        assert_eq!(
            gen_tokens,
            &entry.greedy_token_ids[..32],
            "Qwen3 token-ID mismatch for '{key}'"
        );
        eprintln!(
            "[Qwen3:{key}] decode={:.2} tok/s prefill={:.2} tok/s hot_hits={} warm_hits={} cold_reads={} d2h_demotions={}",
            res.telemetry.decode_tok_per_sec,
            res.telemetry.prefill_tok_per_sec,
            res.telemetry.store.hot_hits,
            res.telemetry.store.warm_hits,
            res.telemetry.store.cold_reads,
            res.telemetry.store.d2h_demotions
        );
    }
}

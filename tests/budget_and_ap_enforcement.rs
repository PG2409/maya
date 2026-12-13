//! Stage 3 CLI, Hardware Floor (`AP-01`), Pinned Stage Cap (`AP-04`), and
//! Zero-Hardcoded-Capacity Enforcement Tests.
//!
//! Uses ONLY currently public `sri`, `sri_hal`, and CLI binary (`CARGO_BIN_EXE_sri`) APIs.

use sri::bsm::RunConfig;
use sri::budget::{ConstraintStrategyPlanner, HardwareInfo};
use sri::doctor::DoctorEngine;
use sri::edme::residency::AdaptiveResidencyManager;
use sri::inspect::{ArchitectureFamily, AttentionType, ModelMetadata};
use sri_hal::{HardwareProfile, MemoryTopology, SimdIsa, STORAGE_PAGE_ALIGN};
use std::process::Command;

fn sample_hw_profile(free_vram_bytes: u64, os_reserve: u64, free_ram_bytes: u64) -> HardwareProfile {
    HardwareProfile {
        total_vram_bytes: free_vram_bytes + os_reserve,
        free_vram_bytes,
        os_vram_reserve_bytes: os_reserve,
        total_ram_bytes: free_ram_bytes * 2,
        free_ram_bytes,
        topology: MemoryTopology::DiscretePcie { gen: 4, lanes: 16 },
        p_core_physical_ids: vec![0, 2, 4, 6],
        p_core_smt_ids: vec![1, 3, 5, 7],
        e_core_ids: vec![8, 9, 10, 11],
        simd: SimdIsa::Avx2Fma,
        numa_nodes: 1,
        pcie_lspm_warning: false,
        ioring_max_sq: 1024,
        ioring_max_cq: 1024,
        top_ram_consumers: vec![],
    }
}

fn synthetic_small_moe_meta() -> ModelMetadata {
    ModelMetadata {
        model_id: "synthetic/test-moe".into(),
        format: "safetensors".into(),
        architecture_name: "MixtralForCausalLM".into(),
        arch_family: ArchitectureFamily::MoE {
            num_routed_experts: 8,
            num_shared_experts: 0,
            top_k: 2,
        },
        attention_type: AttentionType::GQA {
            num_query_heads: 16,
            num_kv_heads: 4,
        },
        num_layers: 8,
        hidden_dim: 512,
        intermediate_dim: 1024,
        vocab_size: 8192,
        context_length: 4096,
        total_parameters: 600_000_000,
        active_parameters_per_token: 150_000_000,
        is_tied_embeddings: false,
        head_dim: None,
        lora_ranks: vec![],
        tensors: vec![],
    }
}

#[test]
fn test_ap01_hardware_floor_matrix_and_doctor_consistency() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let os_reserve = sri_hal::os_reserve_vram_bytes(8 * GIB);

    // 1. Hardware ceiling breach: total_vram = 6 GiB + os_reserve - 1, free_vram = total_vram -> FAIL AP-01
    let mut ceiling_breach = sample_hw_profile(6 * GIB + os_reserve - 1, os_reserve, 8 * GIB);
    ceiling_breach.total_vram_bytes = 6 * GIB + os_reserve - 1;
    let err_ceiling = ceiling_breach
        .passes_minimum_floor()
        .expect_err("5.99 GiB VRAM ceiling must fail AP-01");
    assert!(err_ceiling.contains("AP-01"));

    // 2. Live free VRAM breach: total_vram = 8 GiB, free_vram = 6 GiB - 1 -> FAIL AP-01
    let mut free_breach = sample_hw_profile(6 * GIB - 1, os_reserve, 8 * GIB);
    free_breach.total_vram_bytes = 8 * GIB;
    let err_free = free_breach
        .passes_minimum_floor()
        .expect_err("5.99 GiB free VRAM must fail AP-01");
    assert!(err_free.contains("AP-01"));

    // 3. Exact boundary pass: total_vram = 6 GiB + os_reserve, free_vram = 6 GiB, free_ram = 4 GiB -> PASS AP-01
    let exact_vram = sample_hw_profile(6 * GIB, os_reserve, 4 * GIB);
    exact_vram
        .passes_minimum_floor()
        .expect("exact 6 GiB effective VRAM + 4 GiB free RAM must pass AP-01");

    // 4. Free RAM = 4 GiB - 1 B -> FAIL AP-01
    let below_ram = sample_hw_profile(8 * GIB, os_reserve, 4 * GIB - 1);
    let err_ram = below_ram
        .passes_minimum_floor()
        .expect_err("3.99 GiB free RAM must fail AP-01");
    assert!(err_ram.contains("AP-01"));

    // 5. DoctorEngine::probe() must agree with AP-01 floor on effective_vram & free_ram
    let doc = DoctorEngine::probe();
    let meets_ap01 = (doc.memory.effective_vram_bytes as u64) >= 6 * GIB
        && (doc.memory.free_ram_bytes as u64) >= 4 * GIB;
    assert_eq!(
        doc.is_ready_for_moe, meets_ap01,
        "DoctorEngine::is_ready_for_moe ({}) must match AP-01 floor (effective_vram={}, free_ram={})",
        doc.is_ready_for_moe, doc.memory.effective_vram_bytes, doc.memory.free_ram_bytes
    );
}

#[test]
fn test_ap04_pinned_stage_cap_across_ram_tiers_and_unified() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    let cases = [
        (2 * GIB, ((((2 * GIB) as f64) * 0.08) as usize / STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN),
        (4 * GIB, 256 * MIB as usize),
        (6 * GIB, 256 * MIB as usize),
        (6 * GIB + 4096, (((((6 * GIB + 4096) as f64) * 0.08) as usize) / STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN),
        (16 * GIB, 512 * MIB as usize),
    ];

    for (free_ram, expected_max) in cases {
        let prof = sample_hw_profile(8 * GIB, 768 * MIB, free_ram);
        let got = prof.max_pinned_stage_bytes();
        assert_eq!(
            got, expected_max,
            "AP-04 mismatch at free_ram={free_ram}: got={got}, expected={expected_max}"
        );
        if free_ram <= 6 * GIB {
            assert!(got <= 256 * MIB as usize);
        }
        let eight_pct_max = ((free_ram as f64) * 0.08) as usize;
        assert!(got <= eight_pct_max);
    }

    // Unified memory topology must reserve 0 pinned stage bytes
    let mut unified = sample_hw_profile(8 * GIB, 0, 16 * GIB);
    unified.topology = MemoryTopology::Unified { shared_pool: true };
    assert_eq!(unified.max_pinned_stage_bytes(), 0);
}

#[test]
fn test_constraint_planner_no_128mb_floor_override_and_no_640mb_hardcode() {
    let meta = synthetic_small_moe_meta();

    // 1. At 1.5 GiB free RAM, 0.08 * 1.5 GiB = ~122.88 MiB (< 128 MiB).
    //    If planner forces `.max(128 MiB)` on ap04_stage_cap, vram_req inflates above `vram_base + 122.88 MiB`.
    let free_ram_1_5g = (1536usize) * 1024 * 1024;
    let eight_pct = ((free_ram_1_5g as f64) * 0.08) as usize;
    assert!(eight_pct < 128 * 1024 * 1024);

    // Compute exact base_weight_bytes_quant + vram_scratch matching planner formula
    let base_q = (meta.num_layers * 4 * meta.hidden_dim * meta.hidden_dim * 144 / 256)
        + (meta.vocab_size * meta.hidden_dim * 144 / 256)
        + (meta.num_layers * meta.hidden_dim * 64);
    let est = sri::inspect::ModelEstimator::estimate_memory(&meta, 512);
    let exact_budget_for_8pct = base_q + est.activation_scratch_bytes + eight_pct;

    let hw_tight_1_5g = HardwareInfo {
        vram_total_bytes: exact_budget_for_8pct,
        vram_free_bytes: exact_budget_for_8pct,
        ram_total_bytes: 4 * 1024 * 1024 * 1024,
        ram_free_bytes: free_ram_1_5g,
        wddm_reserve_bytes: 0,
        os_ram_reserve_bytes: 0,
        pcie_bandwidth_gbps: 24.0,
        is_wddm: true,
    };

    let plan_1_5g = ConstraintStrategyPlanner::plan(&meta, &hw_tight_1_5g);
    let tefq = plan_1_5g
        .candidates
        .iter()
        .find(|c| c.id == "tefq_iq2_4tier")
        .expect("tefq_iq2_4tier candidate present");
    assert!(
        tefq.is_feasible,
        "tefq_iq2_4tier exceeded exact 0.08 * free_ram budget due to .max(128 MiB) override: req={} > budget={}",
        tefq.vram_required_bytes,
        exact_budget_for_8pct
    );

    // 2. Candidate 5 (`tefq_looped_moe_bsm`) must NOT hardcode 640 MiB STAGE ring when free_ram = 4 GiB
    let hw_4g = HardwareInfo {
        vram_total_bytes: 600 * 1024 * 1024,
        vram_free_bytes: 600 * 1024 * 1024,
        ram_total_bytes: 8 * 1024 * 1024 * 1024,
        ram_free_bytes: 4 * 1024 * 1024 * 1024,
        wddm_reserve_bytes: 0,
        os_ram_reserve_bytes: 0,
        pcie_bandwidth_gbps: 24.0,
        is_wddm: true,
    };
    let plan_4g = ConstraintStrategyPlanner::plan(&meta, &hw_4g);
    let looped = plan_4g
        .candidates
        .iter()
        .find(|c| c.id == "tefq_looped_moe_bsm")
        .expect("tefq_looped_moe_bsm candidate present");
    assert!(
        looped.vram_required_bytes <= 600 * 1024 * 1024,
        "tefq_looped_moe_bsm hardcoded 640 MiB STAGE ring (vram_req={} bytes > 600 MiB)",
        looped.vram_required_bytes
    );
}

#[test]
fn test_no_640mb_hardcode_in_bsm_and_residency_manager() {
    // RunConfig defaults must not hardcode 640 MB stage_ring_mb
    let exact = RunConfig::default_exact();
    let fast = RunConfig::default_fast();
    assert_ne!(
        exact.stage_ring_mb, 640,
        "RunConfig::default_exact must not hardcode stage_ring_mb = 640"
    );
    assert_ne!(
        fast.stage_ring_mb, 640,
        "RunConfig::default_fast must not hardcode stage_ring_mb = 640"
    );
    assert!(fast.stage_ring_mb <= 512);

    // AdaptiveResidencyManager with 8 GiB VRAM and 4 GiB RAM must enforce AP-04 (<= 256 MiB STAGE ring, never 640 MiB)
    let mgr = AdaptiveResidencyManager::new(8 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024)
        .expect("AdaptiveResidencyManager::new");
    let total_stage_bytes =
        mgr.stage_ring.buffer_a_capacity_bytes + mgr.stage_ring.buffer_b_capacity_bytes;
    assert!(
        total_stage_bytes <= 256 * 1024 * 1024,
        "AdaptiveResidencyManager STAGE ring violated AP-04 / hardcoded 640 MiB: got {} MiB",
        total_stage_bytes / (1024 * 1024)
    );
}

#[test]
fn test_cli_vram_and_ram_caps_e2e() {
    let dir = std::env::temp_dir().join(format!("sri_cli_caps_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Minimal Mixtral-style config.json (parsed offline by SafetensorsInspector::inspect_directory)
    let config_json = r#"{
        "architectures": ["MixtralForCausalLM"],
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 8,
        "num_experts_per_tok": 2
    }"#;
    std::fs::write(dir.join("config.json"), config_json).unwrap();

    let bin = env!("CARGO_BIN_EXE_sri");

    // 1. `sri plan <model_dir> --vram-cap-mb 1536 --ram-cap-mb 1024`
    let plan_out = Command::new(bin)
        .args([
            "plan",
            &dir.to_string_lossy(),
            "--vram-cap-mb",
            "1536",
            "--ram-cap-mb",
            "1024",
        ])
        .output()
        .expect("run sri plan");
    assert!(
        plan_out.status.success(),
        "sri plan failed: stderr={}",
        String::from_utf8_lossy(&plan_out.stderr)
    );
    let plan_stdout = String::from_utf8_lossy(&plan_out.stdout);
    assert!(plan_stdout.contains("VRAM Cap = 1536 MB"));
    assert!(plan_stdout.contains("WARM RAM Cap = 1024 MB"));
    let fp16_rejected = plan_stdout
        .lines()
        .any(|l| l.contains("[REJECTED]") && l.contains("Direct GPU FP16"));
    let q4_rejected = plan_stdout
        .lines()
        .any(|l| l.contains("[REJECTED]") && l.contains("Direct GPU Q4_K"));
    assert!(
        fp16_rejected && q4_rejected,
        "tight 1536 MB cap must reject direct_gpu_fp16 and direct_gpu_q4:\n{plan_stdout}"
    );
    assert!(
        plan_stdout.contains("RECOMMENDED EXECUTION STRATEGY: TEFQ-IQ2"),
        "expected TEFQ-IQ2 strategy under tight 1536 MB cap:\n{plan_stdout}"
    );

    // 2. `sri can-run <model_dir> --vram-cap-mb 1536 --ram-cap-mb 1024`
    let can_out = Command::new(bin)
        .args([
            "can-run",
            &dir.to_string_lossy(),
            "--vram-cap-mb",
            "1536",
            "--ram-cap-mb",
            "1024",
        ])
        .output()
        .expect("run sri can-run");
    assert!(
        can_out.status.success(),
        "sri can-run failed: stderr={}",
        String::from_utf8_lossy(&can_out.stderr)
    );
    let can_stdout = String::from_utf8_lossy(&can_out.stdout);
    assert!(can_stdout.contains("sri_cli_caps_"));

    let _ = std::fs::remove_dir_all(&dir);
}

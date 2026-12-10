//! Phase 1.0 Table-Driven Verification for `ResolvedBudget` & `kv_bytes(...)`.

use sri::budget::{kv_bytes, BudgetModelSpec, HardwareInfo, KvDtype, ResolvedBudget};
use sri_hal::{os_reserve_ram_bytes, os_reserve_vram_bytes, GIB, MIB};

fn qwen3_30b_spec() -> BudgetModelSpec {
    BudgetModelSpec {
        num_layers: 48,
        num_kv_heads: 4,
        head_dim: 128,
        context_len: 4096,
        kv_dtype: KvDtype::F16,
        base_gpu_bytes: 880 * MIB as usize,
        total_expert_bytes: 17_700 * MIB as usize,
        host_embd_bytes: 200 * MIB as usize,
    }
}

fn olmoe_spec() -> BudgetModelSpec {
    BudgetModelSpec {
        num_layers: 16,
        num_kv_heads: 16,
        head_dim: 128,
        context_len: 4096,
        kv_dtype: KvDtype::F16,
        base_gpu_bytes: 237 * MIB as usize,
        total_expert_bytes: 3_560 * MIB as usize,
        host_embd_bytes: 196 * MIB as usize,
    }
}

#[test]
fn test_resolved_budget_gpu_ram_matrix() {
    let gpu_sizes_gb = [4usize, 8, 16, 24];
    let ram_sizes_gb = [16usize, 32, 64];
    let spec = qwen3_30b_spec();

    for &gpu_gb in &gpu_sizes_gb {
        for &ram_gb in &ram_sizes_gb {
            let total_vram = gpu_gb * GIB as usize;
            let total_ram = ram_gb * GIB as usize;
            let free_vram = total_vram;
            let free_ram = total_ram;

            let budget = ResolvedBudget::resolve_envelope(
                total_vram,
                free_vram,
                total_ram,
                free_ram,
                true,
                &spec,
            );

            assert_eq!(
                budget.os_reserve_vram_bytes,
                os_reserve_vram_bytes(total_vram as u64) as usize
            );
            assert!(
                budget.os_reserve_vram_bytes >= 768 * MIB as usize
                    && budget.os_reserve_vram_bytes <= 2048 * MIB as usize
            );
            assert_eq!(
                budget.os_reserve_ram_bytes,
                os_reserve_ram_bytes(total_ram as u64) as usize
            );
            assert!(
                budget.os_reserve_ram_bytes >= 2048 * MIB as usize
                    && budget.os_reserve_ram_bytes <= 8192 * MIB as usize
            );

            assert_eq!(
                budget.vram_ceiling_bytes + budget.os_reserve_vram_bytes,
                total_vram
            );
            assert_eq!(
                budget.ram_ceiling_bytes + budget.os_reserve_ram_bytes,
                total_ram
            );

            if spec.base_gpu_bytes + budget.runtime_vram_buffers_bytes <= budget.effective_vram_bytes
            {
                assert!(
                    budget.hot_cap_bytes
                        + spec.base_gpu_bytes
                        + budget.runtime_vram_buffers_bytes
                        <= budget.effective_vram_bytes
                );
            }

            assert!(
                budget.warm_cap_bytes
                    + budget.host_base_bytes
                    + budget.stage_bytes
                    + budget.host_kv_spill_bytes
                    + budget.ram_slack_bytes
                    <= budget.effective_ram_bytes
            );
        }
    }

    // Specific reserve boundary checks:
    // 4 GiB VRAM -> ~778 MiB, 8 GiB -> ~1,556 MiB, 16/24 GiB -> 2,048 MiB
    assert_eq!(
        os_reserve_vram_bytes(4 * GIB) / MIB,
        778
    );
    assert_eq!(
        os_reserve_vram_bytes(8 * GIB) / MIB,
        1556
    );
    assert_eq!(os_reserve_vram_bytes(16 * GIB), 2048 * MIB);
    assert_eq!(os_reserve_vram_bytes(24 * GIB), 2048 * MIB);

    // 16 GiB RAM -> ~4,588 MiB, 32/64 GiB -> 8,192 MiB
    assert_eq!(os_reserve_ram_bytes(16 * GIB) / MIB, 4587);
    assert_eq!(os_reserve_ram_bytes(32 * GIB), 8192 * MIB);
    assert_eq!(os_reserve_ram_bytes(64 * GIB), 8192 * MIB);
}

#[test]
fn test_reference_machine_envelope_olmoe_and_qwen3() {
    let total_vram = 8120 * MIB as usize;
    let free_vram = 7045 * MIB as usize;
    let total_ram = 16087 * MIB as usize;
    let free_ram = 12000 * MIB as usize;

    let olmoe = ResolvedBudget::resolve_envelope(
        total_vram,
        free_vram,
        total_ram,
        free_ram,
        true,
        &olmoe_spec(),
    );
    assert_eq!((olmoe.vram_ceiling_bytes as f64 / MIB as f64).round() as usize, 6577);
    assert_eq!((olmoe.ram_ceiling_bytes as f64 / MIB as f64).round() as usize, 11583);
    assert!(olmoe.effective_vram_bytes as u64 >= 6 * GIB);
    assert_eq!(olmoe.kv_reserve_bytes, 512 * MIB as usize);
    assert_eq!(olmoe.stage_bytes, 0); // Fits DirectGPU

    let qwen3 = ResolvedBudget::resolve_envelope(
        total_vram,
        free_vram,
        total_ram,
        free_ram,
        true,
        &qwen3_30b_spec(),
    );
    assert_eq!(qwen3.kv_reserve_bytes, 384 * MIB as usize);
    assert!(qwen3.hot_cap_bytes >= 4500 * MIB as usize);
    assert!(qwen3.warm_cap_bytes >= 6000 * MIB as usize);
}

#[test]
fn test_constrained_free_memory_clamping() {
    let total_vram = 8120 * MIB as usize;
    let total_ram = 16087 * MIB as usize;
    let low_free_vram = 4096 * MIB as usize;
    let low_free_ram = 5120 * MIB as usize;

    let budget = ResolvedBudget::resolve_envelope(
        total_vram,
        low_free_vram,
        total_ram,
        low_free_ram,
        true,
        &qwen3_30b_spec(),
    );

    assert!(budget.effective_vram_bytes <= low_free_vram);
    assert_eq!(budget.effective_vram_bytes, low_free_vram);
    assert!(budget.effective_ram_bytes <= low_free_ram);
    assert_eq!(budget.effective_ram_bytes, low_free_ram);
}

#[test]
fn test_kv_bytes_metadata_accuracy() {
    // Zero inputs -> 0
    assert_eq!(kv_bytes(0, 16, 128, 4096, KvDtype::F16), 0);
    assert_eq!(kv_bytes(16, 0, 128, 4096, KvDtype::F16), 0);
    assert_eq!(kv_bytes(16, 16, 0, 4096, KvDtype::F16), 0);
    assert_eq!(kv_bytes(16, 16, 128, 0, KvDtype::F16), 0);

    // OLMoE-1B-7B @ 4096 F16 -> exact 512 MiB
    assert_eq!(
        kv_bytes(16, 16, 128, 4096, KvDtype::F16),
        512 * MIB as usize
    );
    // Qwen3-30B-A3B @ 4096 F16 -> exact 384 MiB
    assert_eq!(
        kv_bytes(48, 4, 128, 4096, KvDtype::F16),
        384 * MIB as usize
    );

    // Q8_0 and KiviQ4Q2 ordering & 4096 alignment
    let f32_b = kv_bytes(16, 4, 128, 127, KvDtype::F32);
    let f16_b = kv_bytes(16, 4, 128, 127, KvDtype::F16);
    let q8_b = kv_bytes(16, 4, 128, 127, KvDtype::Q8_0);
    let kivi_b = kv_bytes(16, 4, 128, 127, KvDtype::KiviQ4Q2);
    assert!(f32_b > f16_b && f16_b > q8_b && q8_b > kivi_b && kivi_b > 0);
    assert_eq!(f32_b % 4096, 0);
    assert_eq!(f16_b % 4096, 0);
    assert_eq!(q8_b % 4096, 0);
    assert_eq!(kivi_b % 4096, 0);
}

#[test]
fn test_explicit_cli_cap_overrides_no_double_reserve() {
    let hw = HardwareInfo {
        vram_total_bytes: 8120 * MIB as usize,
        vram_free_bytes: 7045 * MIB as usize,
        ram_total_bytes: 16087 * MIB as usize,
        ram_free_bytes: 12000 * MIB as usize,
        wddm_reserve_bytes: os_reserve_vram_bytes(8120 * MIB) as usize,
        os_ram_reserve_bytes: os_reserve_ram_bytes(16087 * MIB) as usize,
        pcie_bandwidth_gbps: 24.0,
        is_wddm: true,
    };
    let spec = olmoe_spec();
    let capped = ResolvedBudget::resolve_with_caps(&hw, &spec, Some(1536), Some(1024));

    assert_eq!(capped.os_reserve_vram_bytes, 0);
    assert_eq!(capped.os_reserve_ram_bytes, 0);
    assert_eq!(capped.cuda_ctx_bytes, 0);
    assert_eq!(capped.effective_vram_bytes, 1536 * MIB as usize);
    assert_eq!(capped.warm_cap_bytes, 1024 * MIB as usize);
    assert!(capped.hot_cap_bytes <= 1536 * MIB as usize);
}

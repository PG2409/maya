//! Environment, WDDM & Hardware Compatibility Engine.
//!
//! Probes physical hardware resources (VRAM, RAM, CPU SIMD, PCIe bus, NVMe),
//! identifies the operating system driver model (Windows WDDM vs Linux TCC/DRM vs WSL2),
//! enforces OverflowML runtime incompatibility blocks, and guarantees the WDDM safety margin.

use sri_hal::{HardwareProbe, MemoryTopology};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

/// OS driver model operating on the host machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OsDriverModel {
    /// Windows Display Driver Model (Desktop compositor shares GPU).
    /// Requires mandatory probe-scaled VRAM safety reserve (`clamp(0.19 * total, 768 MiB, 2048 MiB)`).
    WindowsWddm,
    /// Linux Tesla Compute Cluster / Direct DRM mode.
    LinuxTcc,
    /// Windows Subsystem for Linux (WSL2) CUDA passthrough.
    Wsl2Passthrough,
    /// Apple macOS Metal Unified Memory.
    MacOSMetal,
    /// Unknown or generic driver model.
    Generic,
}

/// Detailed CPU instruction set extensions and topology.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuDiagnostics {
    pub logical_cores: usize,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_avx512f: bool,
    pub has_neon: bool,
}

/// Physical memory metrics in bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryDiagnostics {
    pub total_ram_bytes: usize,
    pub free_ram_bytes: usize,
    pub os_ram_reserve_bytes: usize,
    pub ram_ceiling_bytes: usize,
    pub effective_ram_bytes: usize,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub wddm_reserve_bytes: usize,
    pub vram_ceiling_bytes: usize,
    pub effective_vram_bytes: usize,
}

/// Bus and I/O transfer metrics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IoDiagnostics {
    pub pcie_gen: u32,
    pub pcie_lanes: u32,
    pub estimated_pcie_bandwidth_gbps: f32,
    pub estimated_nvme_bandwidth_gbps: f32,
}

/// Complete diagnostic report emitted by `sri doctor`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoctorReport {
    pub os_name: String,
    pub driver_model: OsDriverModel,
    pub is_wddm: bool,
    pub cpu: CpuDiagnostics,
    pub memory: MemoryDiagnostics,
    pub io: IoDiagnostics,
    pub compatibility_blocks: Vec<String>,
    pub warnings: Vec<String>,
    pub recommended_settings: HashMap<String, String>,
    pub is_ready_for_moe: bool,
}

pub struct DoctorEngine;

impl DoctorEngine {
    /// Default TCC reserve on Linux: 128 MB
    pub const LINUX_TCC_RESERVE_BYTES: usize = 128 * 1024 * 1024;

    /// Dynamic OS/WDDM VRAM reserve: `clamp(0.19 * total_vram, 768 MiB, 2048 MiB)`.
    pub fn os_reserve_vram_bytes(total_vram_bytes: usize) -> usize {
        sri_hal::os_reserve_vram_bytes(total_vram_bytes as u64) as usize
    }

    /// Dynamic OS RAM reserve: `clamp(0.28 * total_ram, 2048 MiB, 8192 MiB)`.
    pub fn os_reserve_ram_bytes(total_ram_bytes: usize) -> usize {
        sri_hal::os_reserve_ram_bytes(total_ram_bytes as u64) as usize
    }

    /// Execute complete diagnostic scan of the host environment using live sri-hal probes.
    pub fn probe() -> DoctorReport {
        #[cfg(target_os = "windows")]
        if let Ok(hw) = sri_hal::windows_hal::WindowsHardwareProbe.probe_live() {
            let os_name = std::env::consts::OS.to_string();
            let driver_model = OsDriverModel::WindowsWddm;
            let is_wddm = true;
            let cpu = CpuDiagnostics {
                logical_cores: hw.p_core_physical_ids.len() + hw.p_core_smt_ids.len() + hw.e_core_ids.len(),
                has_avx2: is_x86_feature_detected!("avx2"),
                has_fma: is_x86_feature_detected!("fma"),
                has_avx512f: is_x86_feature_detected!("avx512f"),
                has_neon: false,
            };
            let total_ram_bytes = hw.total_ram_bytes as usize;
            let free_ram_bytes = hw.free_ram_bytes as usize;
            let os_ram_reserve_bytes = hw.os_ram_reserve_bytes() as usize;
            let ram_ceiling_bytes = hw.ram_ceiling_bytes() as usize;
            let effective_ram_bytes = hw.effective_ram_bytes() as usize;
            let total_vram_bytes = hw.total_vram_bytes as usize;
            let free_vram_bytes = hw.free_vram_bytes as usize;
            let wddm_reserve_bytes = hw.os_vram_reserve_bytes as usize;
            let vram_ceiling_bytes = hw.vram_ceiling_bytes() as usize;
            let effective_vram_bytes = hw.effective_vram_bytes() as usize;
            let memory = MemoryDiagnostics {
                total_ram_bytes,
                free_ram_bytes,
                os_ram_reserve_bytes,
                ram_ceiling_bytes,
                effective_ram_bytes,
                total_vram_bytes,
                free_vram_bytes,
                wddm_reserve_bytes,
                vram_ceiling_bytes,
                effective_vram_bytes,
            };
            let (pcie_gen, pcie_lanes) = match hw.topology {
                MemoryTopology::DiscretePcie { gen, lanes } => (gen as u32, lanes as u32),
                MemoryTopology::Unified { .. } => (0, 0),
            };
            // Theoretical per-lane unidirectional GB/s (Gen3~0.985, Gen4~1.969, Gen5~3.938), ~80% effective
            let per_lane_gbps = match pcie_gen {
                5 => 3.938 * 0.80,
                4 => 1.969 * 0.80,
                _ => 0.985 * 0.80,
            };
            let io = IoDiagnostics {
                pcie_gen,
                pcie_lanes,
                estimated_pcie_bandwidth_gbps: per_lane_gbps * (pcie_lanes.max(1) as f32),
                estimated_nvme_bandwidth_gbps: 5.0,
            };

            let compatibility_blocks = vec![
                "BLOCKED: FP8 execution with CPU offload on Windows WDDM (driver paging thrashing)".into(),
                "BLOCKED: Expandable CUDA allocator segments on Windows WDDM (triggers VA exhaustion)".into(),
            ];
            let mut warnings = Vec::new();
            if memory.free_ram_bytes < 6 * 1024 * 1024 * 1024 {
                warnings.push(format!(
                    "Low free RAM ({:.2} GiB < 6.0 GiB): AP-04 clamps pinned STAGE to {} MiB; close browser/IDE for headless WARM pool",
                    memory.free_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    hw.max_pinned_stage_bytes() / (1024 * 1024)
                ));
                if !hw.top_ram_consumers.is_empty() {
                    let top_str: Vec<String> = hw
                        .top_ram_consumers
                        .iter()
                        .map(|(n, b)| format!("{n}: {:.0} MB", *b as f64 / 1_048_576.0))
                        .collect();
                    warnings.push(format!("Top RAM consumers: {}", top_str.join(" | ")));
                }
            }
            if hw.pcie_lspm_warning {
                warnings.push("Windows PCIe Link State Power Management (LSPM) appears active — disable in Power Options before benchmarking".into());
            }

            let mut recommended_settings = HashMap::new();
            recommended_settings.insert("p_cores_physical".into(), format!("{:?}", hw.p_core_physical_ids));
            recommended_settings.insert("e_cores".into(), format!("{:?}", hw.e_core_ids));
            recommended_settings.insert("ioring_max_sq_cq".into(), format!("{}/{}", hw.ioring_max_sq, hw.ioring_max_cq));
            recommended_settings.insert("ap04_max_stage_mb".into(), (hw.max_pinned_stage_bytes() / (1024 * 1024)).to_string());
            recommended_settings.insert("wddm_reserve_mb".into(), (wddm_reserve_bytes / (1024 * 1024)).to_string());
            recommended_settings.insert("vram_ceiling_mb".into(), (vram_ceiling_bytes / (1024 * 1024)).to_string());
            recommended_settings.insert("ram_reserve_mb".into(), (os_ram_reserve_bytes / (1024 * 1024)).to_string());
            recommended_settings.insert("ram_ceiling_mb".into(), (ram_ceiling_bytes / (1024 * 1024)).to_string());

            let is_ready_for_moe = hw.passes_minimum_floor().is_ok();
            return DoctorReport {
                os_name,
                driver_model,
                is_wddm,
                cpu,
                memory,
                io,
                compatibility_blocks,
                warnings,
                recommended_settings,
                is_ready_for_moe,
            };
        }

        let os_name = std::env::consts::OS.to_string();
        let driver_model = Self::detect_driver_model();
        let is_wddm = driver_model == OsDriverModel::WindowsWddm;

        let cpu = Self::probe_cpu();
        let mut memory = Self::probe_memory(driver_model);
        let io = Self::probe_io();

        let mut compatibility_blocks = Vec::new();
        let mut warnings = Vec::new();
        let mut recommended_settings = HashMap::new();

        // 1. Enforce OverflowML Incompatibility Blocks
        if is_wddm {
            // Block FP8 + CPU offload on Windows
            compatibility_blocks.push(
                "BLOCKED: FP8 execution with CPU offload on Windows WDDM (driver paging thrashing)"
                    .to_string(),
            );
            // Block expandable CUDA allocator segments under Windows WDDM
            compatibility_blocks.push(
                "BLOCKED: Expandable CUDA allocator segments on Windows WDDM (triggers VA exhaustion)"
                    .to_string(),
            );
            // Ensure minimum safety reserve
            let min_wddm = Self::os_reserve_vram_bytes(memory.total_vram_bytes);
            if memory.wddm_reserve_bytes < min_wddm {
                memory.wddm_reserve_bytes = min_wddm;
                memory.vram_ceiling_bytes = memory.total_vram_bytes.saturating_sub(memory.wddm_reserve_bytes);
                memory.effective_vram_bytes = memory.free_vram_bytes.min(memory.vram_ceiling_bytes);
            }
        }

        // 2. Hardware Capacity Warnings
        if memory.total_vram_bytes < 6 * 1024 * 1024 * 1024 {
            warnings.push(format!(
                "Low VRAM ({:.1} GB): 70B+ models will require aggressive IQ2_XXS quantization",
                memory.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        if memory.total_ram_bytes < 16 * 1024 * 1024 * 1024 {
            warnings.push(format!(
                "System RAM is under 16 GB ({:.1} GB): KV cache bounded replay will be constrained",
                memory.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        if !cpu.has_avx2 {
            warnings.push(
                "Missing CPU AVX2: SIMD split-rescue and CPU fallback will operate at reduced throughput"
                    .to_string(),
            );
        }

        // 3. Recommended Settings Configuration
        let rec_threads = cpu.logical_cores.saturating_sub(2).max(1);
        recommended_settings.insert("omp_num_threads".to_string(), rec_threads.to_string());
        recommended_settings.insert("chunk_size".to_string(), "512".to_string());
        recommended_settings.insert(
            "wddm_reserve_mb".to_string(),
            (memory.wddm_reserve_bytes / (1024 * 1024)).to_string(),
        );
        recommended_settings.insert(
            "vram_ceiling_mb".to_string(),
            (memory.vram_ceiling_bytes / (1024 * 1024)).to_string(),
        );
        recommended_settings.insert(
            "ram_reserve_mb".to_string(),
            (memory.os_ram_reserve_bytes / (1024 * 1024)).to_string(),
        );
        recommended_settings.insert(
            "ram_ceiling_mb".to_string(),
            (memory.ram_ceiling_bytes / (1024 * 1024)).to_string(),
        );
        recommended_settings.insert(
            "ap04_max_stage_mb".to_string(),
            (crate::budget::ap04_stage_cap_bytes(memory.free_ram_bytes) / (1024 * 1024)).to_string(),
        );

        if is_wddm {
            recommended_settings.insert("primary_quant".to_string(), "IQ2_XXS".to_string());
            recommended_settings.insert("stage_ring_buffers".to_string(), "2".to_string());
        } else {
            recommended_settings.insert("primary_quant".to_string(), "Q4_K".to_string());
        }

        const GIB: u64 = 1024 * 1024 * 1024;
        let is_ready_for_moe = (memory.effective_vram_bytes as u64) >= 6 * GIB
            && (memory.free_ram_bytes as u64) >= 4 * GIB;

        DoctorReport {
            os_name,
            driver_model,
            is_wddm,
            cpu,
            memory,
            io,
            compatibility_blocks,
            warnings,
            recommended_settings,
            is_ready_for_moe,
        }
    }

    /// Detect driver model based on OS environment.
    pub fn detect_driver_model() -> OsDriverModel {
        if cfg!(target_os = "windows") {
            OsDriverModel::WindowsWddm
        } else if cfg!(target_os = "macos") {
            OsDriverModel::MacOSMetal
        } else {
            // Check if running in WSL2
            if let Ok(version) = std::fs::read_to_string("/proc/version") {
                if version.to_lowercase().contains("microsoft") || version.to_lowercase().contains("wsl") {
                    return OsDriverModel::Wsl2Passthrough;
                }
            }
            OsDriverModel::LinuxTcc
        }
    }

    /// Probe CPU features using Rust standard library x86 feature detection.
    pub fn probe_cpu() -> CpuDiagnostics {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let has_avx2 = is_x86_feature_detected!("avx2");
            let has_fma = is_x86_feature_detected!("fma");
            let has_avx512f = is_x86_feature_detected!("avx512f");
            CpuDiagnostics {
                logical_cores,
                has_avx2,
                has_fma,
                has_avx512f,
                has_neon: false,
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            CpuDiagnostics {
                logical_cores,
                has_avx2: false,
                has_fma: true,
                has_avx512f: false,
                has_neon: true,
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            CpuDiagnostics {
                logical_cores,
                has_avx2: false,
                has_fma: false,
                has_avx512f: false,
                has_neon: false,
            }
        }
    }

    /// Probe physical RAM and GPU VRAM with zero external dependencies.
    pub fn probe_memory(driver: OsDriverModel) -> MemoryDiagnostics {
        let (total_ram, free_ram) = Self::probe_system_ram();
        let (total_vram, free_vram) = Self::probe_gpu_vram();

        let wddm_reserve = match driver {
            OsDriverModel::WindowsWddm => Self::os_reserve_vram_bytes(total_vram),
            OsDriverModel::LinuxTcc => Self::LINUX_TCC_RESERVE_BYTES,
            OsDriverModel::Wsl2Passthrough => 512 * 1024 * 1024,
            _ => 256 * 1024 * 1024,
        };

        let vram_ceiling = total_vram.saturating_sub(wddm_reserve);
        let effective_vram = free_vram.min(vram_ceiling);
        let os_ram_reserve = Self::os_reserve_ram_bytes(total_ram);
        let ram_ceiling = total_ram.saturating_sub(os_ram_reserve);
        let effective_ram = free_ram.min(ram_ceiling);

        MemoryDiagnostics {
            total_ram_bytes: total_ram,
            free_ram_bytes: free_ram,
            os_ram_reserve_bytes: os_ram_reserve,
            ram_ceiling_bytes: ram_ceiling,
            effective_ram_bytes: effective_ram,
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
            wddm_reserve_bytes: wddm_reserve,
            vram_ceiling_bytes: vram_ceiling,
            effective_vram_bytes: effective_vram,
        }
    }

    #[cfg(target_os = "windows")]
    fn probe_system_ram() -> (usize, usize) {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };

        let ok = unsafe { GlobalMemoryStatusEx(&mut status as *mut _) };
        if ok != 0 {
            (status.ull_total_phys as usize, status.ull_avail_phys as usize)
        } else {
            (0, 0)
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn probe_system_ram() -> (usize, usize) {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kb = 0;
            let mut avail_kb = 0;
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    if let Some(val) = line.split_whitespace().nth(1).and_then(|v| v.parse::<usize>().ok()) {
                        total_kb = val;
                    }
                } else if line.starts_with("MemAvailable:") {
                    if let Some(val) = line.split_whitespace().nth(1).and_then(|v| v.parse::<usize>().ok()) {
                        avail_kb = val;
                    }
                }
            }
            if total_kb > 0 {
                return (total_kb * 1024, avail_kb * 1024);
            }
        }
        (0, 0)
    }

    fn probe_gpu_vram() -> (usize, usize) {
        // First try nvidia-smi query
        if let Ok(output) = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(line) = text.lines().next() {
                    let parts: Vec<_> = line.split(',').map(str::trim).collect();
                    if parts.len() >= 2 {
                        if let (Ok(total_mb), Ok(free_mb)) =
                            (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                        {
                            return (total_mb * 1024 * 1024, free_mb * 1024 * 1024);
                        }
                    }
                }
            }
        }

        // AP-06: never fabricate VRAM when nvidia-smi is unavailable.
        (0, 0)
    }

    fn probe_io() -> IoDiagnostics {
        // PCIe Gen 4 x16 default for modern gaming laptops / desktops (approx 24.0 GB/s)
        IoDiagnostics {
            pcie_gen: 4,
            pcie_lanes: 16,
            estimated_pcie_bandwidth_gbps: 24.0,
            estimated_nvme_bandwidth_gbps: 5.0,
        }
    }

    /// Evaluates if a given strategy is compatible with the detected environment.
    pub fn validate_strategy_compatibility(
        report: &DoctorReport,
        quant_format: &str,
        has_cpu_offload: bool,
    ) -> Result<(), String> {
        let quant_upper = quant_format.to_uppercase();

        // Check Rule 1: FP8 + CPU offload on Windows
        if report.is_wddm && has_cpu_offload && (quant_upper.contains("FP8") || quant_upper.contains("FLOAT8")) {
            return Err("OverflowML Block: FP8 execution with CPU offload is blocked on Windows WDDM".into());
        }

        Ok(())
    }
}

/// CLI runner for `sri doctor`.
pub fn run_doctor_cli() -> Result<(), String> {
    let report = DoctorEngine::probe();

    println!("==============================================================================");
    println!("SRI HARDWARE & ENVIRONMENT DOCTOR // COMPATIBILITY AUDIT");
    println!("==============================================================================");
    println!("Operating System:     {}", report.os_name);
    println!("Driver Model:         {:?} (is_wddm: {})", report.driver_model, report.is_wddm);
    println!("CPU Cores / Threads:  {} logical cores", report.cpu.logical_cores);
    println!("SIMD Capabilities:    AVX2: {} | FMA: {} | AVX-512: {} | Neon: {}",
        report.cpu.has_avx2, report.cpu.has_fma, report.cpu.has_avx512f, report.cpu.has_neon);

    println!("------------------------------------------------------------------------------");
    println!("PHYSICAL MEMORY TOPOLOGY:");
    const MIB_F64: f64 = 1024.0 * 1024.0;
    const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
    println!("  System RAM:         {:.2} GB total | {:.2} GB free",
        report.memory.total_ram_bytes as f64 / GIB_F64,
        report.memory.free_ram_bytes as f64 / GIB_F64);
    println!("  RAM Ceiling:        {:.0} MiB ({:.2} GiB) | OS Reserve: {:.0} MiB | Effective RAM: {:.0} MiB",
        report.memory.ram_ceiling_bytes as f64 / MIB_F64,
        report.memory.ram_ceiling_bytes as f64 / GIB_F64,
        report.memory.os_ram_reserve_bytes as f64 / MIB_F64,
        report.memory.effective_ram_bytes as f64 / MIB_F64);
    println!("  GPU VRAM:           {:.2} GB total | {:.2} GB free",
        report.memory.total_vram_bytes as f64 / GIB_F64,
        report.memory.free_vram_bytes as f64 / GIB_F64);
    println!("  VRAM Ceiling:       {:.0} MiB ({:.2} GiB) | WDDM OS Reserve: {:.0} MiB | Effective VRAM: {:.0} MiB",
        report.memory.vram_ceiling_bytes as f64 / MIB_F64,
        report.memory.vram_ceiling_bytes as f64 / GIB_F64,
        report.memory.wddm_reserve_bytes as f64 / MIB_F64,
        report.memory.effective_vram_bytes as f64 / MIB_F64);

    println!("------------------------------------------------------------------------------");
    println!("BUS & I/O BANDWIDTH CEILINGS:");
    println!("  PCIe Interface:     PCIe Gen {} x{}", report.io.pcie_gen, report.io.pcie_lanes);
    println!("  Host-Device Bandwidth: ~{:.1} GB/s", report.io.estimated_pcie_bandwidth_gbps);
    println!("  NVMe Read Throughput:  ~{:.1} GB/s", report.io.estimated_nvme_bandwidth_gbps);

    if !report.compatibility_blocks.is_empty() {
        println!("------------------------------------------------------------------------------");
        println!("ACTIVE RUNTIME COMPATIBILITY BLOCKS:");
        for block in &report.compatibility_blocks {
            println!("  [!] {block}");
        }
    }

    if !report.warnings.is_empty() {
        println!("------------------------------------------------------------------------------");
        println!("DIAGNOSTIC WARNINGS:");
        for warn in &report.warnings {
            println!("  [*] {warn}");
        }
    }

    println!("------------------------------------------------------------------------------");
    println!("RECOMMENDED DEPLOYMENT SETTINGS:");
    for (k, v) in &report.recommended_settings {
        println!("  {k:<20}: {v}");
    }
    println!("==============================================================================");
    println!("Overall Status: {}", if report.is_ready_for_moe { "READY FOR MoE INFERENCE" } else { "DEGRADED ENVIRONMENT" });
    println!("==============================================================================");

    Ok(())
}

/// CLI runner for `sri phase0` live microbenchmarks (Windows IoRing, WDDM H2D, AVX2, NVRTC Q4_K).
pub fn run_phase0_cli(shard_override: Option<&str>) -> Result<(), String> {
    #[cfg(not(target_os = "windows"))]
    {
        let _ = shard_override;
        return Err("Phase 0 Windows IoRing benchmark currently requires Windows".into());
    }
    #[cfg(target_os = "windows")]
    {
        let default_shard = r"C:\onep\models\deepseek-v4.1-flash\IQ2_XXS\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf";
        let shard_path = Path::new(shard_override.unwrap_or(default_shard));
        let prof = sri_hal::windows_hal::WindowsHardwareProbe.probe_live()?;

        println!("==============================================================================");
        println!("SRI PHASE 0 // LIVE HARDWARE, IORING, WDDM, P-CORE AVX2 & NVRTC BENCHMARK");
        println!("==============================================================================");
        println!("Cold NVMe Target Shard: {}", shard_path.display());
        println!("IoRing Capabilities:    Max SQ = {} | Max CQ = {}", prof.ioring_max_sq, prof.ioring_max_cq);
        println!("CPU Topology:           P-Phys = {:?} | P-SMT = {:?} | E-Cores = {:?}",
            prof.p_core_physical_ids, prof.p_core_smt_ids, prof.e_core_ids);
        println!("Live Free Memory:       RAM = {:.2} GiB | VRAM = {:.2} GiB | AP-04 Max STAGE = {} MiB",
            prof.free_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            prof.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            prof.max_pinned_stage_bytes() / (1024 * 1024));
        if !prof.top_ram_consumers.is_empty() {
            println!("Top 5 RAM Processes:    {:?}", prof.top_ram_consumers.iter().map(|(n, b)| format!("{n}: {:.0}MB", *b as f64 / 1048576.0)).collect::<Vec<_>>());
        }
        println!("PCIe LSPM Warning:      {}", prof.pcie_lspm_warning);

        let cal = sri_hal::phase0_bench::run_phase0_suite(&prof, shard_path)?;

        println!("\n--- 1. COLD NVMe 4K RANDOM IOPS (Registered IoRing, FILE_FLAG_NO_BUFFERING) ---");
        for &(qd, iops, p50_us) in &cal.nvme_4k_rand_iops {
            println!("  QD = {:>2}: {:>9.1} IOPS | batch p50 = {:>8.1} us", qd, iops, p50_us);
        }

        println!("\n--- 2. CHUNKED WDDM PCIe + COLD IORING + P-CORE PHYSICAL(8T) VS SMT(16T) AVX2 ---");
        for b in &cal.payload_benchmarks {
            println!("\n  [{}]", b.label);
            println!("    NVMe Cold IoRing:     p50 = {:.3} ms ({:.2} GB/s)", b.nvme_cold_ioring_p50_ms, b.nvme_cold_ioring_gbps);
            println!("    WDDM H2D (Idle):      p50 = {:.3} ms | p95 = {:.3} ms ({:.2} GB/s)", b.h2d_idle_p50_ms, b.h2d_idle_p95_ms, b.h2d_idle_gbps);
            println!("    WDDM H2D (w/ NVMe):   p50 = {:.3} ms ({:.2} GB/s)", b.h2d_under_nvme_p50_ms, b.h2d_under_nvme_gbps);
            println!("    AVX2 GEMV (L3-Cache): 8-Phys p50 = {:.3} ms (min {:.3}) | 16-SMT p50 = {:.3} ms (min {:.3}) (Phys wins: {})",
                b.cpu_physical_8t_ms, b.cpu_physical_8t_min_ms, b.cpu_smt_16t_ms, b.cpu_smt_16t_min_ms, b.prefer_physical_cores_over_smt);
            println!("    AVX2 GEMV (DDR5>64M): 8-Phys p50 = {:.3} ms (min {:.3}) | 16-SMT p50 = {:.3} ms (min {:.3}) (Phys wins: {})",
                b.cpu_ddr5_8t_ms, b.cpu_ddr5_8t_min_ms, b.cpu_ddr5_16t_ms, b.cpu_ddr5_16t_min_ms, b.cpu_ddr5_8t_ms < b.cpu_ddr5_16t_ms);
            println!("    GPU 1-Expert Meas:    {:.3} ms ({:.1} GB/s) | H2D + GPU: {:.3} ms | Prefer CPU Cold Rescue (DDR5): {}",
                b.gpu_single_expert_ms, b.gpu_effective_gbps, b.pcie_plus_gpu_ms, b.prefer_cpu_cold_rescue);
            let (t_dma_3, t_cpu_3, prefer_3) = b.evaluate_multi_miss_layer_latency(5, 3);
            println!("    Multi-Miss Layer (3M): DMA+GPU = {:.3} ms vs CPU = {:.3} ms | Prefer CPU Rescue: {}",
                t_dma_3, t_cpu_3, prefer_3);
        }

        if let Some(ref g) = cal.nvrtc_olmoe_layer {
            println!("\n--- 3. SINGLE-LAYER CUDA PTX VECTORIZED v4.u32 Q4_K WARP GEMV (RTX 5060) ---");
            println!("  Kernel:                 {}", g.expert_shape);
            println!("  1-Layer Active Top-8:   {:.3} ms ({:.1} GB/s effective GDDR BW)", g.avg_single_layer_ms, g.effective_bandwidth_gbps);
            println!("  16-Layer Extrapolated:  {:.1} tok/s (MoE FFN upper bound before attn/sync)", g.extrapolated_16layer_tg_tps);
        }
        println!("\nGlobal Verdict: 8 Physical P-Cores Beat 16 SMT = {}", cal.p_core_physical_beats_smt);
        println!("==============================================================================");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_doctor_probe_succeeds() {
        let report = DoctorEngine::probe();
        assert!(report.cpu.logical_cores > 0);
        assert!(report.memory.total_ram_bytes > 0);
        assert!(report.memory.effective_vram_bytes <= report.memory.free_vram_bytes);
        assert!(report.memory.effective_vram_bytes <= report.memory.vram_ceiling_bytes);
        assert!(report.memory.effective_ram_bytes <= report.memory.free_ram_bytes);
        assert!(report.memory.effective_ram_bytes <= report.memory.ram_ceiling_bytes);
    }

    #[test]
    fn test_doctor_wddm_blocks_fp8_cpu_offload() {
        let mut report = DoctorEngine::probe();
        report.is_wddm = true;

        let result = DoctorEngine::validate_strategy_compatibility(&report, "FP8", true);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("FP8 execution with CPU offload is blocked"));

        // Valid on non-FP8
        let result_q4 = DoctorEngine::validate_strategy_compatibility(&report, "Q4_0", true);
        assert!(result_q4.is_ok());
    }

    #[test]
    fn test_doctor_wddm_safety_margin_enforced() {
        let report = DoctorEngine::probe();
        if report.is_wddm {
            assert!(
                report.memory.wddm_reserve_bytes
                    >= DoctorEngine::os_reserve_vram_bytes(report.memory.total_vram_bytes)
            );
            assert!(report.memory.wddm_reserve_bytes >= 768 * sri_hal::MIB as usize);
        }
    }
}

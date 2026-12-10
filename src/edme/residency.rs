//! Four-Level Memory Residency Manager.
//!
//! Subsystem 3 of EDME:
//! Manages model weights across the 4 physical/logical tiers:
//! - HOT (GPU VRAM): Staging cache for shared weights (attention, base weights, compass)
//!   and high-probability predicted experts.
//! - WARM (System RAM): Pinned host buffers and active CPU-side working sets, ready for zero-copy DMA.
//! - COLD (NVMe SSD): Complete, unpruned expert checkpoint storage accessed via memory mapping (Mmap).
//!   INVARIANT 2: Lossless Expert Retention. No expert is ever pruned or discarded from storage.
//! - PREDICTED (Staging Queue): In-flight asynchronous transfer pipeline managed by the prefetcher.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

/// The memory residency tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyTier {
    /// GPU VRAM: sub-microsecond kernel execution ready.
    Hot,
    /// GPU VRAM Double-Buffered STAGE Ring (AP-04 bounded) for zero-latency overlapped PCIe transfers.
    Stage,
    /// System RAM: pinned host memory, high-bandwidth PCIe DMA ready.
    Warm,
    /// NVMe SSD: permanent unpruned on-disk storage via memory mapping.
    Cold,
    /// Staging Queue: transfer actively in flight (Cold -> Warm or Warm -> Hot).
    Predicted,
}

/// Double-buffered ping-pong STAGE ring in GPU VRAM (AP-04 bounded).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoubleBufferedStageRing {
    pub buffer_a_capacity_bytes: usize,
    pub buffer_b_capacity_bytes: usize,
    pub buffer_a_used_bytes: usize,
    pub buffer_b_used_bytes: usize,
    pub active_compute_buffer: usize, // 0 for Buffer A, 1 for Buffer B
    pub staged_experts: Vec<(usize, usize, usize)>, // (layer_id, expert_id, buffer_id)
}

impl DoubleBufferedStageRing {
    pub fn new(total_capacity_bytes: usize) -> Self {
        let half = total_capacity_bytes / 2;
        Self {
            buffer_a_capacity_bytes: half,
            buffer_b_capacity_bytes: half,
            buffer_a_used_bytes: 0,
            buffer_b_used_bytes: 0,
            active_compute_buffer: 0,
            staged_experts: Vec::new(),
        }
    }

    /// Swaps the active compute buffer and transfer buffer (Ping-Pong).
    pub fn swap_buffers(&mut self) {
        self.active_compute_buffer = 1 - self.active_compute_buffer;
        if self.active_compute_buffer == 0 {
            self.buffer_b_used_bytes = 0;
            self.staged_experts.retain(|&(_, _, b)| b == 0);
        } else {
            self.buffer_a_used_bytes = 0;
            self.staged_experts.retain(|&(_, _, b)| b == 1);
        }
    }

    /// Allocates stage memory in the background transfer buffer.
    pub fn stage_expert(
        &mut self,
        layer_id: usize,
        expert_id: usize,
        size_bytes: usize,
    ) -> Result<usize, String> {
        let transfer_buf = 1 - self.active_compute_buffer;
        if transfer_buf == 0 {
            if self.buffer_a_used_bytes + size_bytes > self.buffer_a_capacity_bytes {
                return Err("Stage Buffer A capacity exceeded".into());
            }
            self.buffer_a_used_bytes += size_bytes;
        } else {
            if self.buffer_b_used_bytes + size_bytes > self.buffer_b_capacity_bytes {
                return Err("Stage Buffer B capacity exceeded".into());
            }
            self.buffer_b_used_bytes += size_bytes;
        }
        self.staged_experts.push((layer_id, expert_id, transfer_buf));
        Ok(transfer_buf)
    }
}

/// Metadata and tracking state for an individual expert.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpertResidencyRecord {
    pub layer_id: usize,
    pub expert_id: usize,
    pub tier: ResidencyTier,
    pub size_bytes: usize,
    pub format: String,
    pub last_access_step: u64,
    pub access_count: u64,
    /// Whether this expert or tensor is permanently pinned in VRAM/RAM (e.g. shared attention, base weights).
    pub is_pinned: bool,
    /// On-disk path to canonical unpruned weight checkpoint.
    pub ssd_path: Option<PathBuf>,
}

/// Telemetry metrics for the memory residency hierarchy.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ResidencyTelemetry {
    pub vram_capacity_bytes: usize,
    pub vram_used_bytes: usize,
    pub ram_capacity_bytes: usize,
    pub ram_used_bytes: usize,
    pub ssd_total_bytes: usize,
    pub hot_expert_count: usize,
    pub warm_expert_count: usize,
    pub cold_expert_count: usize,
    pub predicted_expert_count: usize,
    pub total_promotions_cold_to_warm: u64,
    pub total_promotions_warm_to_hot: u64,
    pub total_evictions_hot_to_warm: u64,
    pub total_evictions_warm_to_cold: u64,
    pub bytes_dma_transferred: u64,
}

/// Four-Level Adaptive Memory Residency Manager.
pub struct AdaptiveResidencyManager {
    pub vram_capacity: usize,
    pub vram_used: usize,
    pub ram_capacity: usize,
    pub ram_used: usize,

    /// (layer_id, expert_id) -> Expert record
    pub catalog: HashMap<(usize, usize), ExpertResidencyRecord>,

    /// LRU tracking for HOT tier (layer_id, expert_id)
    pub hot_lru: VecDeque<(usize, usize)>,

    /// LRU tracking for WARM tier (layer_id, expert_id)
    pub warm_lru: VecDeque<(usize, usize)>,

    /// Current global execution step
    pub current_step: u64,

    /// Double-buffered STAGE ring in GPU VRAM
    pub stage_ring: DoubleBufferedStageRing,

    /// Cumulative telemetry
    pub telemetry: ResidencyTelemetry,
}

impl AdaptiveResidencyManager {
    /// Creates a new manager targeting specified hardware limits.
    /// Default profile: 12GB VRAM (e.g. RTX 3060), 32GB System RAM.
    pub fn new(vram_capacity: usize, ram_capacity: usize) -> Result<Self, String> {
        if vram_capacity == 0 || ram_capacity == 0 {
            return Err("Memory capacities must be strictly positive".into());
        }

        let ap04_cap = crate::budget::ap04_stage_cap_bytes(ram_capacity);
        let stage_capacity = (vram_capacity / 10).min(ap04_cap);

        Ok(Self {
            vram_capacity,
            vram_used: 0,
            ram_capacity,
            ram_used: 0,
            catalog: HashMap::new(),
            hot_lru: VecDeque::new(),
            warm_lru: VecDeque::new(),
            current_step: 0,
            stage_ring: DoubleBufferedStageRing::new(stage_capacity),
            telemetry: ResidencyTelemetry {
                vram_capacity_bytes: vram_capacity,
                ram_capacity_bytes: ram_capacity,
                ..Default::default()
            },
        })
    }

    /// Registers a canonical expert into the residency manager.
    /// INVARIANT 2: All registered experts remain in the catalog permanently (initially Cold).
    pub fn register_expert(
        &mut self,
        layer_id: usize,
        expert_id: usize,
        size_bytes: usize,
        format: &str,
        ssd_path: Option<PathBuf>,
        is_pinned: bool,
    ) {
        let key = (layer_id, expert_id);
        let record = ExpertResidencyRecord {
            layer_id,
            expert_id,
            tier: ResidencyTier::Cold,
            size_bytes,
            format: format.to_string(),
            last_access_step: 0,
            access_count: 0,
            is_pinned,
            ssd_path,
        };
        self.catalog.insert(key, record);
        self.telemetry.cold_expert_count += 1;
        self.telemetry.ssd_total_bytes += size_bytes;
    }

    /// Query the current tier of an expert.
    pub fn get_tier(&self, layer_id: usize, expert_id: usize) -> Option<ResidencyTier> {
        self.catalog.get(&(layer_id, expert_id)).map(|r| r.tier)
    }

    /// Mark an in-flight transfer (Predicted tier).
    pub fn mark_predicted(&mut self, layer_id: usize, expert_id: usize) {
        if let Some(record) = self.catalog.get_mut(&(layer_id, expert_id)) {
            if record.tier == ResidencyTier::Cold || record.tier == ResidencyTier::Warm {
                record.tier = ResidencyTier::Predicted;
                self.telemetry.predicted_expert_count += 1;
            }
        }
    }

    /// Promote an expert to HOT (GPU VRAM).
    /// If VRAM capacity is exceeded, evicts non-pinned HOT experts to WARM.
    pub fn promote_to_hot(&mut self, layer_id: usize, expert_id: usize) -> Result<Vec<(usize, usize)>, String> {
        let key = (layer_id, expert_id);
        let size = self
            .catalog
            .get(&key)
            .ok_or_else(|| format!("Expert {:?} not registered", key))?
            .size_bytes;

        let mut evicted = Vec::new();

        // Evict from HOT until required size fits
        while self.vram_used + size > self.vram_capacity {
            if let Some(candidate_key) = self.pop_hot_eviction_candidate(key) {
                self.demote_hot_to_warm(candidate_key.0, candidate_key.1)?;
                evicted.push(candidate_key);
            } else {
                return Err(format!(
                    "Cannot fit expert {:?} of size {} bytes in VRAM (used: {}, cap: {})",
                    key, size, self.vram_used, self.vram_capacity
                ));
            }
        }

        // Update record
        let record = self
            .catalog
            .get_mut(&key)
            .ok_or_else(|| format!("Expert {:?} missing from catalog", key))?;
        let prev_tier = record.tier;
        record.tier = ResidencyTier::Hot;
        record.last_access_step = self.current_step;
        record.access_count += 1;

        self.vram_used += size;
        self.hot_lru.retain(|&k| k != key);
        self.hot_lru.push_back(key);

        // Update counts
        match prev_tier {
            ResidencyTier::Cold => {
                self.telemetry.cold_expert_count = self.telemetry.cold_expert_count.saturating_sub(1);
            }
            ResidencyTier::Warm => {
                self.telemetry.warm_expert_count = self.telemetry.warm_expert_count.saturating_sub(1);
                self.warm_lru.retain(|&k| k != key);
            }
            ResidencyTier::Predicted => {
                self.telemetry.predicted_expert_count = self.telemetry.predicted_expert_count.saturating_sub(1);
            }
            ResidencyTier::Hot | ResidencyTier::Stage => {}
        }
        self.telemetry.hot_expert_count += 1;
        self.telemetry.total_promotions_warm_to_hot += 1;
        self.telemetry.bytes_dma_transferred += size as u64;

        Ok(evicted)
    }

    /// Promote an expert from COLD (SSD) to WARM (System RAM pinned buffer).
    pub fn promote_to_warm(&mut self, layer_id: usize, expert_id: usize) -> Result<(), String> {
        let key = (layer_id, expert_id);
        let size = self
            .catalog
            .get(&key)
            .ok_or_else(|| format!("Expert {:?} not registered", key))?
            .size_bytes;

        // Evict from WARM to COLD if RAM capacity exceeded
        while self.ram_used + size > self.ram_capacity {
            if let Some(candidate_key) = self.pop_warm_eviction_candidate(key) {
                self.demote_warm_to_cold(candidate_key.0, candidate_key.1)?;
            } else {
                return Err(format!(
                    "Cannot fit expert {:?} of size {} bytes in System RAM (used: {}, cap: {})",
                    key, size, self.ram_used, self.ram_capacity
                ));
            }
        }

        let record = self
            .catalog
            .get_mut(&key)
            .ok_or_else(|| format!("Expert {:?} missing from catalog", key))?;
        let prev_tier = record.tier;
        record.tier = ResidencyTier::Warm;
        record.last_access_step = self.current_step;

        self.ram_used += size;
        self.warm_lru.retain(|&k| k != key);
        self.warm_lru.push_back(key);

        if prev_tier == ResidencyTier::Cold {
            self.telemetry.cold_expert_count = self.telemetry.cold_expert_count.saturating_sub(1);
        } else if prev_tier == ResidencyTier::Predicted {
            self.telemetry.predicted_expert_count = self.telemetry.predicted_expert_count.saturating_sub(1);
        }
        self.telemetry.warm_expert_count += 1;
        self.telemetry.total_promotions_cold_to_warm += 1;

        Ok(())
    }

    /// Demotes an expert from HOT to WARM.
    pub fn demote_hot_to_warm(&mut self, layer_id: usize, expert_id: usize) -> Result<(), String> {
        let key = (layer_id, expert_id);
        let record = self
            .catalog
            .get_mut(&key)
            .ok_or_else(|| format!("Expert {:?} not found", key))?;

        if record.tier != ResidencyTier::Hot {
            return Ok(());
        }

        let size = record.size_bytes;
        self.vram_used = self.vram_used.saturating_sub(size);
        self.hot_lru.retain(|&k| k != key);
        self.telemetry.hot_expert_count = self.telemetry.hot_expert_count.saturating_sub(1);

        record.tier = ResidencyTier::Warm;
        self.ram_used += size;
        self.warm_lru.push_back(key);
        self.telemetry.warm_expert_count += 1;
        self.telemetry.total_evictions_hot_to_warm += 1;

        Ok(())
    }

    /// Demotes an expert from WARM to COLD.
    /// INVARIANT 2: Weight file on SSD is completely untouched. Only the RAM pinned buffer is released.
    pub fn demote_warm_to_cold(&mut self, layer_id: usize, expert_id: usize) -> Result<(), String> {
        let key = (layer_id, expert_id);
        let record = self
            .catalog
            .get_mut(&key)
            .ok_or_else(|| format!("Expert {:?} not found", key))?;

        if record.tier != ResidencyTier::Warm {
            return Ok(());
        }

        let size = record.size_bytes;
        self.ram_used = self.ram_used.saturating_sub(size);
        self.warm_lru.retain(|&k| k != key);
        self.telemetry.warm_expert_count = self.telemetry.warm_expert_count.saturating_sub(1);

        record.tier = ResidencyTier::Cold;
        self.telemetry.cold_expert_count += 1;
        self.telemetry.total_evictions_warm_to_cold += 1;

        Ok(())
    }

    fn pop_hot_eviction_candidate(&mut self, exclude: (usize, usize)) -> Option<(usize, usize)> {
        let mut idx = 0;
        while idx < self.hot_lru.len() {
            let key = self.hot_lru[idx];
            if key == exclude {
                idx += 1;
                continue;
            }
            if let Some(rec) = self.catalog.get(&key) {
                if !rec.is_pinned {
                    self.hot_lru.remove(idx);
                    return Some(key);
                }
            }
            idx += 1;
        }
        None
    }

    fn pop_warm_eviction_candidate(&mut self, exclude: (usize, usize)) -> Option<(usize, usize)> {
        let mut idx = 0;
        while idx < self.warm_lru.len() {
            let key = self.warm_lru[idx];
            if key == exclude {
                idx += 1;
                continue;
            }
            if let Some(rec) = self.catalog.get(&key) {
                if !rec.is_pinned {
                    self.warm_lru.remove(idx);
                    return Some(key);
                }
            }
            idx += 1;
        }
        None
    }

    /// Advance global clock step.
    pub fn advance_step(&mut self) {
        self.current_step += 1;
    }

    /// Read live telemetry snapshot.
    pub fn telemetry(&self) -> ResidencyTelemetry {
        let mut t = self.telemetry.clone();
        t.vram_used_bytes = self.vram_used;
        t.ram_used_bytes = self.ram_used;
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_four_level_residency_lifecycle_and_lossless_invariant() {
        // Budget: 100 MB VRAM, 200 MB RAM
        let mut manager = AdaptiveResidencyManager::new(100 * 1024 * 1024, 200 * 1024 * 1024)
            .expect("manager creation");

        let expert_size = 40 * 1024 * 1024; // 40 MB per expert

        // Register 4 experts (total 160 MB, exceeds 100 MB VRAM)
        for i in 0..4 {
            manager.register_expert(0, i, expert_size, "q4", None, false);
            assert_eq!(manager.get_tier(0, i), Some(ResidencyTier::Cold));
        }

        // Promote Expert 0 and 1 into HOT (80 MB / 100 MB used)
        manager.promote_to_hot(0, 0).expect("promote 0");
        manager.promote_to_hot(0, 1).expect("promote 1");
        assert_eq!(manager.get_tier(0, 0), Some(ResidencyTier::Hot));
        assert_eq!(manager.get_tier(0, 1), Some(ResidencyTier::Hot));

        // Promoting Expert 2 (40 MB) must evict Expert 0 to WARM (LRU)
        let evicted = manager.promote_to_hot(0, 2).expect("promote 2");
        assert_eq!(evicted, vec![(0, 0)]);
        assert_eq!(manager.get_tier(0, 0), Some(ResidencyTier::Warm));
        assert_eq!(manager.get_tier(0, 2), Some(ResidencyTier::Hot));

        // Verify Invariant 2: Lossless expert retention
        assert_eq!(manager.catalog.len(), 4);
        assert!(manager.catalog.contains_key(&(0, 0)));
        assert!(manager.catalog.contains_key(&(0, 1)));
        assert!(manager.catalog.contains_key(&(0, 2)));
        assert!(manager.catalog.contains_key(&(0, 3)));
    }

    #[test]
    fn test_double_buffered_stage_ring_ping_pong() {
        let mut ring = DoubleBufferedStageRing::new(640 * 1024 * 1024);
        assert_eq!(ring.buffer_a_capacity_bytes, 320 * 1024 * 1024);
        assert_eq!(ring.buffer_b_capacity_bytes, 320 * 1024 * 1024);
        assert_eq!(ring.active_compute_buffer, 0);

        let buf = ring.stage_expert(1, 4, 40 * 1024 * 1024).expect("stage into B");
        assert_eq!(buf, 1);
        assert_eq!(ring.buffer_b_used_bytes, 40 * 1024 * 1024);

        ring.swap_buffers();
        assert_eq!(ring.active_compute_buffer, 1);
        assert_eq!(ring.buffer_a_used_bytes, 0);

        let buf2 = ring.stage_expert(2, 6, 80 * 1024 * 1024).expect("stage into A");
        assert_eq!(buf2, 0);
        assert_eq!(ring.buffer_a_used_bytes, 80 * 1024 * 1024);
    }
}


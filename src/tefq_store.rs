//! Exclusive 4-Tier MoE Expert Store (`HOT` VRAM / `STAGE` Pinned / `WARM` RAM / `COLD` NVMe).
//!
//! Enforces the **EXCLUSIVE invariant**: an expert `(layer, expert)` resides in at most
//! one of `HOT` or `WARM` at any point in time. Cold misses promote directly to `HOT`;
//! `HOT` evictions demote asynchronously via `TefqGpuRuntime::download_u8_async_into_vec`
//! into `WARM` (or move `CpuPack` directly) without stalling the compute stream.

use crate::gpu_runtime::TefqGpuRuntime;
use cudarc::driver::CudaSlice;
use serde::{Deserialize, Serialize};
use sri_hal::{
    stage_sub_chunks, AlignedPageBuffer, IoReadRequest, PinnedBufferSlice, RegisteredBufferId,
    RegisteredFileHandle, StorageBackend, STORAGE_PAGE_ALIGN,
};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Matrix storage dtype inside a `.tefq` expert pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightDtype {
    F32,
    F16,
    BF16,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
}

impl WeightDtype {
    /// Parses a GGUF/manifest dtype string into `WeightDtype`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_uppercase().as_str() {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "Q4_K" | "Q4K" => Ok(Self::Q4K),
            "Q5_K" | "Q5K" => Ok(Self::Q5K),
            "Q6_K" | "Q6K" => Ok(Self::Q6K),
            "Q8_0" | "Q8" => Ok(Self::Q8_0),
            other => Err(format!("Unsupported weight dtype '{other}'")),
        }
    }
}

/// Byte layout and per-matrix dtype of a single expert pack inside `experts.tefq`.
#[derive(Clone, Debug)]
pub struct ExpertCatalogEntry {
    pub offset: u64,
    pub size_bytes: usize,
    pub w1_offset: usize,
    pub w1_bytes: usize,
    pub w1_dtype: WeightDtype,
    pub w3_offset: usize,
    pub w3_bytes: usize,
    pub w3_dtype: WeightDtype,
    pub w2_offset: usize,
    pub w2_bytes: usize,
    pub w2_dtype: WeightDtype,
}

/// Resident `HOT`-tier payload for one expert.
pub enum CachedExpert {
    Gpu {
        pack: CudaSlice<u8>,
        size_bytes: usize,
    },
    CpuPack(Vec<u8>),
}

impl CachedExpert {
    pub fn size_bytes(&self) -> usize {
        match self {
            Self::Gpu { size_bytes, .. } => *size_bytes,
            Self::CpuPack(v) => v.len(),
        }
    }
}

/// Residency tier hit/miss outcome for `ensure_expert_hot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Hot,
    Warm,
    Cold,
}

/// Where an expert pack resides after `prepare_expert_for_gpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLocation {
    Hot,
    Warm,
}

/// Byte-capacity caps for `HOT` (VRAM), `WARM` (RAM), and `STAGE` (pinned ring).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierCaps {
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    pub stage_bytes: u64,
}

/// Cumulative hit/miss/transfer counters for `FourTierExpertStore`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreStats {
    pub hot_hits: u64,
    pub warm_hits: u64,
    pub cold_reads: u64,
    pub cold_bytes: u64,
    pub h2d_bytes: u64,
    pub d2h_demotions: u64,
}

/// Registered `WindowsIoRingStorage` unbuffered reader with a pinned `STAGE` buffer.
pub struct ColdIoRingReader {
    backend: Box<dyn StorageBackend>,
    file_handle: RegisteredFileHandle,
    stage_buf: AlignedPageBuffer,
    stage_buf_id: RegisteredBufferId,
    stage_ring_bytes: usize,
}

impl ColdIoRingReader {
    #[cfg(target_os = "windows")]
    pub fn open(tefq_path: &Path, stage_ring_bytes: usize) -> Result<Self, String> {
        let backend = sri_hal::windows_hal::WindowsIoRingStorage::new(16)?;
        let handles = backend.register_files_batch(&[tefq_path])?;
        let file_handle = *handles
            .first()
            .ok_or_else(|| "WindowsIoRingStorage returned empty file handle list".to_string())?;
        let aligned_stage = stage_ring_bytes.max(STORAGE_PAGE_ALIGN * 2);
        let mut stage_buf = AlignedPageBuffer::try_new(aligned_stage)?;
        let slices = [PinnedBufferSlice::from_aligned_page_buf(&mut stage_buf)];
        let buf_ids = backend.register_buffers_batch(&slices)?;
        let stage_buf_id = *buf_ids
            .first()
            .ok_or_else(|| "WindowsIoRingStorage returned empty buffer ID list".to_string())?;
        Ok(Self {
            backend: Box::new(backend),
            file_handle,
            stage_buf,
            stage_buf_id,
            stage_ring_bytes: aligned_stage,
        })
    }

    #[cfg(not(target_os = "windows"))]
    pub fn open(_tefq_path: &Path, _stage_ring_bytes: usize) -> Result<Self, String> {
        Err("WindowsIoRingStorage is only available on Windows".into())
    }

    pub fn stage_ring_bytes(&self) -> usize {
        self.stage_ring_bytes
    }

    pub fn read_expert_pack(&mut self, offset: u64, size_bytes: usize) -> Result<Vec<u8>, String> {
        let mut out = self.read_expert_packs_batch(&[(offset, size_bytes)])?;
        out.pop()
            .ok_or_else(|| "IoRing single cold read returned empty result".to_string())
    }

    pub fn read_expert_packs_batch(
        &mut self,
        items: &[(u64, usize)],
    ) -> Result<Vec<Vec<u8>>, String> {
        const MAX_IORING_QD: usize = 16;
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Vec<u8>> = Vec::with_capacity(items.len());
        let mut idx = 0usize;

        while idx < items.len() {
            let mut reqs: Vec<IoReadRequest> = Vec::with_capacity(MAX_IORING_QD);
            let mut layout: Vec<(usize, usize)> = Vec::with_capacity(MAX_IORING_QD);
            let mut stage_cursor = 0usize;

            while idx < items.len() && reqs.len() < MAX_IORING_QD {
                let (offset, size_bytes) = items[idx];
                let aligned_len = size_bytes.div_ceil(STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN;
                if aligned_len > self.stage_buf.len() {
                    return Err(format!(
                        "Expert pack size {aligned_len} exceeds registered STAGE buffer {}",
                        self.stage_buf.len()
                    ));
                }
                if stage_cursor + aligned_len > self.stage_buf.len() {
                    break;
                }
                reqs.push(IoReadRequest {
                    file: self.file_handle,
                    file_offset: offset,
                    dst_buf: self.stage_buf_id,
                    dst_offset: stage_cursor as u32,
                    len: aligned_len as u32,
                    user_tag: reqs.len() as u64,
                });
                layout.push((stage_cursor, size_bytes));
                stage_cursor += aligned_len;
                idx += 1;
            }

            self.backend.submit_batch(&reqs)?;
            let mut completions = Vec::with_capacity(reqs.len());
            self.backend.poll_completions(&mut completions, reqs.len())?;
            for (_, hr) in &completions {
                if *hr < 0 {
                    return Err(format!(
                        "IoRing cold read failed: HRESULT 0x{:08x}",
                        *hr as u32
                    ));
                }
            }
            for &(dst_off, size_bytes) in &layout {
                results.push(self.stage_buf[dst_off..dst_off + size_bytes].to_vec());
            }
        }

        Ok(results)
    }
}

/// Strictly $O(\log n)$ LRU index backed by a monotonic tick `BTreeMap` and key-to-tick `HashMap`.
#[derive(Default)]
struct LruIndex {
    tick: u64,
    key_to_tick: HashMap<(usize, usize), u64>,
    tick_to_key: BTreeMap<u64, (usize, usize)>,
}

impl LruIndex {
    fn with_capacity(cap: usize) -> Self {
        Self {
            tick: 0,
            key_to_tick: HashMap::with_capacity(cap),
            tick_to_key: BTreeMap::new(),
        }
    }

    fn touch(&mut self, key: (usize, usize)) {
        if let Some(old_tick) = self.key_to_tick.get(&key).copied() {
            self.tick_to_key.remove(&old_tick);
        }
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        self.key_to_tick.insert(key, t);
        self.tick_to_key.insert(t, key);
    }

    fn remove(&mut self, key: &(usize, usize)) -> bool {
        if let Some(old_tick) = self.key_to_tick.remove(key) {
            self.tick_to_key.remove(&old_tick);
            true
        } else {
            false
        }
    }

    fn pop_lru(&mut self) -> Option<(usize, usize)> {
        let (&oldest_tick, &key) = self.tick_to_key.iter().next()?;
        self.tick_to_key.remove(&oldest_tick);
        self.key_to_tick.remove(&key);
        Some(key)
    }

    fn peek_lowest_freq_victim(
        &self,
        freq: &HashMap<(usize, usize), u32>,
        sample_k: usize,
    ) -> Option<((usize, usize), u32)> {
        let mut best: Option<((usize, usize), u32)> = None;
        for &key in self.tick_to_key.values().take(sample_k) {
            let f = freq.get(&key).copied().unwrap_or(0);
            match best {
                None => best = Some((key, f)),
                Some((_, best_f)) if f < best_f => best = Some((key, f)),
                _ => {}
            }
        }
        best
    }
}

pub struct StoreProfile {
    pub cold_io_ns: u64,
    pub h2d_ns: u64,
    pub d2h_ns: u64,
    pub hot_alloc_ns: u64,
    pub cold_calls: u64,
    pub h2d_calls: u64,
    pub d2h_calls: u64,
}

/// Exclusive 4-tier expert store with $O(\log n)$ LRU, async D2H demotion, and dynamic `shrink_to`.
pub struct FourTierExpertStore {
    catalog: Vec<Vec<ExpertCatalogEntry>>,
    caps: TierCaps,
    hot_used_bytes: u64,
    warm_used_bytes: u64,
    hot_cache: HashMap<(usize, usize), CachedExpert>,
    hot_lru: LruIndex,
    warm_cache: HashMap<(usize, usize), Vec<u8>>,
    warm_lru: LruIndex,
    freq: HashMap<(usize, usize), u32>,
    access_ticks: u64,
    ioring: Option<ColdIoRingReader>,
    fallback_file: Option<File>,
    gpu_free_pool: Vec<CudaSlice<u8>>,
    cpu_free_pool: Vec<Vec<u8>>,
    stats: StoreStats,
    pub profile: StoreProfile,
}

impl FourTierExpertStore {
    /// Creates a store from an existing `ColdIoRingReader` and/or fallback `File`.
    pub fn from_reader(
        catalog: Vec<Vec<ExpertCatalogEntry>>,
        caps: TierCaps,
        ioring: Option<ColdIoRingReader>,
        fallback_file: Option<File>,
    ) -> Self {
        let avg_pack = catalog
            .first()
            .and_then(|l| l.first())
            .map(|e| (e.size_bytes as u64).max(1))
            .unwrap_or(1);
        let est_hot = (caps.hot_bytes / avg_pack) as usize;
        let est_warm = (caps.warm_bytes / avg_pack) as usize;
        Self {
            catalog,
            caps,
            hot_used_bytes: 0,
            warm_used_bytes: 0,
            hot_cache: HashMap::with_capacity(est_hot),
            hot_lru: LruIndex::with_capacity(est_hot),
            warm_cache: HashMap::with_capacity(est_warm),
            warm_lru: LruIndex::with_capacity(est_warm),
            freq: HashMap::with_capacity(est_hot + est_warm),
            access_ticks: 0,
            ioring,
            fallback_file,
            gpu_free_pool: Vec::new(),
            cpu_free_pool: Vec::new(),
            stats: StoreStats::default(),
            profile: StoreProfile {
                cold_io_ns: 0,
                h2d_ns: 0,
                d2h_ns: 0,
                hot_alloc_ns: 0,
                cold_calls: 0,
                h2d_calls: 0,
                d2h_calls: 0,
            },
        }
    }

    pub fn catalog_entry(&self, layer: usize, expert: usize) -> Option<&ExpertCatalogEntry> {
        self.catalog.get(layer).and_then(|l| l.get(expert))
    }

    pub fn hot_expert(&self, layer: usize, expert: usize) -> Option<&CachedExpert> {
        self.hot_cache.get(&(layer, expert))
    }

    pub fn contains_hot(&self, layer: usize, expert: usize) -> bool {
        self.hot_cache.contains_key(&(layer, expert))
    }

    pub fn contains_warm(&self, layer: usize, expert: usize) -> bool {
        self.warm_cache.contains_key(&(layer, expert))
    }

    pub fn warm_pack(&self, layer: usize, expert: usize) -> Option<&[u8]> {
        self.warm_cache.get(&(layer, expert)).map(Vec::as_slice)
    }

    pub fn hot_keys(&self) -> Vec<(usize, usize)> {
        self.hot_cache.keys().copied().collect()
    }

    pub fn warm_keys(&self) -> Vec<(usize, usize)> {
        self.warm_cache.keys().copied().collect()
    }

    pub fn hot_used_bytes(&self) -> u64 {
        self.hot_used_bytes
    }

    pub fn warm_used_bytes(&self) -> u64 {
        self.warm_used_bytes
    }

    pub fn caps(&self) -> TierCaps {
        self.caps
    }

    pub fn stats(&self) -> &StoreStats {
        &self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = StoreStats::default();
        self.profile = StoreProfile {
            cold_io_ns: 0,
            h2d_ns: 0,
            d2h_ns: 0,
            hot_alloc_ns: 0,
            cold_calls: 0,
            h2d_calls: 0,
            d2h_calls: 0,
        };
    }

    /// Counts `n` extra uses, so a batched prefill (one load serving many tokens) leaves the same
    /// use counts as running the tokens one by one, and the cache keeps the right experts hot.
    pub fn record_uses(&mut self, layer: usize, expert: usize, n: usize) {
        for _ in 0..n {
            self.record_access((layer, expert));
        }
    }

    fn record_access(&mut self, key: (usize, usize)) -> u32 {
        self.access_ticks = self.access_ticks.wrapping_add(1);
        if self.access_ticks.is_multiple_of(8_192) {
            self.freq.retain(|_, v| {
                *v >>= 1;
                *v > 0
            });
        }
        let entry = self.freq.entry(key).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    /// Batch-stages cold experts into `WARM` (CPU RAM) with zero `HOT` evictions or D2H demotions.
    pub fn stage_cold_experts_to_warm_batch(
        &mut self,
        layer: usize,
        cold_ids: &[u32],
    ) -> Result<(), String> {
        if cold_ids.is_empty() {
            return Ok(());
        }
        let exp_bytes = self
            .catalog
            .get(layer)
            .and_then(|l| l.first())
            .map(|e| e.size_bytes)
            .ok_or_else(|| format!("Invalid layer {layer} in expert catalog"))?;
        if self.caps.warm_bytes < exp_bytes as u64 {
            return Ok(());
        }
        let Some(stage_bytes) = self.ioring.as_ref().map(|r| r.stage_ring_bytes()) else {
            for &eid in cold_ids {
                let key = (layer, eid as usize);
                if self.hot_cache.contains_key(&key) || self.warm_cache.contains_key(&key) {
                    continue;
                }
                let pack = self.read_cold_pack(key)?;
                self.insert_warm(key, pack);
            }
            return Ok(());
        };

        for chunk in stage_sub_chunks(cold_ids, exp_bytes, stage_bytes) {
            let mut items = Vec::with_capacity(chunk.len());
            for &eid in chunk {
                let entry = self
                    .catalog_entry(layer, eid as usize)
                    .ok_or_else(|| format!("Invalid expert ({layer}, {eid}) in catalog"))?;
                items.push((entry.offset, entry.size_bytes));
            }
            let t_io = std::time::Instant::now();
            let packs = self
                .ioring
                .as_mut()
                .ok_or_else(|| "IoRing reader missing during batch stage".to_string())?
                .read_expert_packs_batch(&items)?;
            self.profile.cold_io_ns += t_io.elapsed().as_nanos() as u64;
            self.profile.cold_calls += chunk.len() as u64;
            for (&eid, pack) in chunk.iter().zip(packs) {
                let key = (layer, eid as usize);
                self.stats.cold_reads += 1;
                self.stats.cold_bytes += pack.len() as u64;
                if self.hot_cache.contains_key(&key) {
                    self.hot_lru.touch(key);
                    if self.cpu_free_pool.len() < 32 {
                        self.cpu_free_pool.push(pack);
                    }
                    continue;
                }
                self.insert_warm(key, pack);
            }
        }
        Ok(())
    }

    /// Frequency-gated placement for GPU execution: keeps hot experts in `HOT` and streams
    /// low-frequency `WARM`/`COLD` misses via `WARM` without triggering D2H demotion thrashing.
    pub fn prepare_expert_for_gpu(
        &mut self,
        layer: usize,
        expert: usize,
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<ExpertLocation, String> {
        let key = (layer, expert);
        let cand_freq = self.record_access(key);
        if self.hot_cache.contains_key(&key) {
            self.stats.hot_hits += 1;
            self.hot_lru.touch(key);
            return Ok(ExpertLocation::Hot);
        }

        let pack_bytes = self
            .catalog_entry(layer, expert)
            .map(|e| e.size_bytes as u64)
            .ok_or_else(|| format!("Invalid expert key ({layer}, {expert})"))?;

        let has_hot_room = self.hot_used_bytes + pack_bytes <= self.caps.hot_bytes;
        let can_use_warm = self.caps.warm_bytes >= pack_bytes;
        let victim = self.hot_lru.peek_lowest_freq_victim(&self.freq, 16);
        let victim_freq = victim.map(|(_, f)| f).unwrap_or(0);
        let should_promote = has_hot_room
            || !can_use_warm
            || (cand_freq >= 6 && cand_freq > victim_freq);

        if should_promote {
            if !has_hot_room {
                if let Some((victim_key, _)) = victim {
                    if self.hot_lru.remove(&victim_key) {
                        self.evict_hot_key(victim_key, gpu)?;
                    }
                }
            }
            self.ensure_expert_hot(layer, expert, gpu)?;
            return Ok(ExpertLocation::Hot);
        }

        if self.warm_cache.contains_key(&key) {
            self.stats.warm_hits += 1;
            self.warm_lru.touch(key);
            return Ok(ExpertLocation::Warm);
        }

        let pack = self.read_cold_pack(key)?;
        self.insert_warm(key, pack);
        Ok(ExpertLocation::Warm)
    }

    /// Ensures `(layer, expert)` is resident in `HOT`, promoting from `WARM` or `COLD` if needed.
    ///
    /// Enforces the EXCLUSIVE invariant: an expert is never present in both `HOT` and `WARM`.
    pub fn ensure_expert_hot(
        &mut self,
        layer: usize,
        expert: usize,
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<Tier, String> {
        let key = (layer, expert);
        if self.hot_cache.contains_key(&key) {
            self.stats.hot_hits += 1;
            self.hot_lru.touch(key);
            return Ok(Tier::Hot);
        }

        if let Some(pack) = self.warm_cache.remove(&key) {
            self.warm_lru.remove(&key);
            self.warm_used_bytes = self.warm_used_bytes.saturating_sub(pack.len() as u64);
            self.stats.warm_hits += 1;
            self.promote_to_hot(key, &pack, gpu)?;
            if self.cpu_free_pool.len() < 32 {
                self.cpu_free_pool.push(pack);
            }
            return Ok(Tier::Warm);
        }

        let pack = self.read_cold_pack(key)?;
        // EXCLUSIVE: cold miss promotes directly into HOT (never into WARM).
        self.promote_to_hot(key, &pack, gpu)?;
        if self.cpu_free_pool.len() < 32 {
            self.cpu_free_pool.push(pack);
        }
        Ok(Tier::Cold)
    }

    /// Batch-stages cold experts via `ColdIoRingReader` and promotes them directly into `HOT`.
    pub fn stage_cold_experts_batch(
        &mut self,
        layer: usize,
        cold_ids: &[u32],
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<(), String> {
        if cold_ids.is_empty() {
            return Ok(());
        }
        let Some(stage_bytes) = self.ioring.as_ref().map(|r| r.stage_ring_bytes()) else {
            for &eid in cold_ids {
                self.ensure_expert_hot(layer, eid as usize, gpu)?;
            }
            return Ok(());
        };
        let exp_bytes = self
            .catalog
            .get(layer)
            .and_then(|l| l.first())
            .map(|e| e.size_bytes)
            .ok_or_else(|| format!("Invalid layer {layer} in expert catalog"))?;

        for chunk in stage_sub_chunks(cold_ids, exp_bytes, stage_bytes) {
            let mut items = Vec::with_capacity(chunk.len());
            for &eid in chunk {
                let entry = self
                    .catalog_entry(layer, eid as usize)
                    .ok_or_else(|| format!("Invalid expert ({layer}, {eid}) in catalog"))?;
                items.push((entry.offset, entry.size_bytes));
            }
            let t_io = std::time::Instant::now();
            let packs = self
                .ioring
                .as_mut()
                .ok_or_else(|| "IoRing reader missing during batch stage".to_string())?
                .read_expert_packs_batch(&items)?;
            self.profile.cold_io_ns += t_io.elapsed().as_nanos() as u64;
            self.profile.cold_calls += 1;
            for (&eid, pack) in chunk.iter().zip(packs) {
                let key = (layer, eid as usize);
                self.stats.cold_reads += 1;
                self.stats.cold_bytes += pack.len() as u64;
                if self.hot_cache.contains_key(&key) {
                    self.hot_lru.touch(key);
                    if self.cpu_free_pool.len() < 32 {
                        self.cpu_free_pool.push(pack);
                    }
                    continue;
                }
                if let Some(old_warm) = self.warm_cache.remove(&key) {
                    self.warm_lru.remove(&key);
                    self.warm_used_bytes = self
                        .warm_used_bytes
                        .saturating_sub(old_warm.len() as u64);
                    if self.cpu_free_pool.len() < 32 {
                        self.cpu_free_pool.push(old_warm);
                    }
                }
                self.promote_to_hot(key, &pack, gpu)?;
                if self.cpu_free_pool.len() < 32 {
                    self.cpu_free_pool.push(pack);
                }
            }
        }
        Ok(())
    }

    /// Shrinks `HOT` and `WARM` tiers to fit `caps`, demoting `HOT` LRU entries to `WARM`
    /// and evicting `WARM` LRU entries as needed.
    pub fn shrink_to(
        &mut self,
        caps: TierCaps,
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<(), String> {
        self.caps = caps;
        while self.hot_used_bytes > self.caps.hot_bytes {
            if !self.evict_one_hot(gpu)? {
                break;
            }
        }
        while self.warm_used_bytes > self.caps.warm_bytes {
            if !self.evict_one_warm() {
                break;
            }
        }
        Ok(())
    }

    /// Gives at least `bytes` of graphics memory back to the driver, if the HOT tier holds that much,
    /// and keeps the tier that much smaller from now on.
    pub(crate) fn free_gpu_memory(&mut self, bytes: usize, rt: &TefqGpuRuntime) -> Result<(), String> {
        let pooled: u64 = self.gpu_free_pool.iter().map(|b| b.len() as u64).sum();
        let largest = self.hot_cache.values().map(|e| e.size_bytes() as u64).max().unwrap_or(0);
        let hot_bytes = self.hot_used_bytes.saturating_sub((bytes as u64).saturating_sub(pooled)).max(largest);
        self.shrink_to(TierCaps { hot_bytes, ..self.caps }, Some(rt))?;
        // Evicted buffers wait in the pool for reuse; only dropping them frees the memory.
        self.gpu_free_pool.clear();
        Ok(())
    }

    fn read_cold_pack(&mut self, key: (usize, usize)) -> Result<Vec<u8>, String> {
        let entry = self
            .catalog_entry(key.0, key.1)
            .ok_or_else(|| format!("Invalid expert key ({}, {})", key.0, key.1))?;
        let offset = entry.offset;
        let size_bytes = entry.size_bytes;

        let t_io = std::time::Instant::now();
        let pack = if let Some(ioring) = &mut self.ioring {
            ioring.read_expert_pack(offset, size_bytes)?
        } else if let Some(file) = &mut self.fallback_file {
            let mut buf = vec![0u8; size_bytes];
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| e.to_string())?;
            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
            buf
        } else {
            return Err("No cold storage backend available for experts.tefq".into());
        };
        self.profile.cold_io_ns += t_io.elapsed().as_nanos() as u64;
        self.profile.cold_calls += 1;

        self.stats.cold_reads += 1;
        self.stats.cold_bytes += size_bytes as u64;
        Ok(pack)
    }

    fn promote_to_hot(
        &mut self,
        key: (usize, usize),
        pack: &[u8],
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<(), String> {
        let pack_bytes = pack.len() as u64;
        if self.caps.hot_bytes < pack_bytes {
            return Err(format!(
                "HOT tier cap {} bytes is smaller than expert pack {} bytes",
                self.caps.hot_bytes, pack_bytes
            ));
        }

        // Maintain EXCLUSIVE invariant defensively in case of direct caller misuse.
        if let Some(old_warm) = self.warm_cache.remove(&key) {
            self.warm_lru.remove(&key);
            self.warm_used_bytes = self
                .warm_used_bytes
                .saturating_sub(old_warm.len() as u64);
            if self.cpu_free_pool.len() < 32 {
                self.cpu_free_pool.push(old_warm);
            }
        }

        // Evict before allocating/uploading so pooled GPU buffers can be reused without cuMemAlloc/cuMemFree.
        while self.hot_used_bytes + pack_bytes > self.caps.hot_bytes {
            if !self.evict_one_hot(gpu)? {
                break;
            }
        }

        let cached = if let Some(rt) = gpu {
            let t_h2d = std::time::Instant::now();
            let d_pack = if let Some(idx) = self
                .gpu_free_pool
                .iter()
                .rposition(|buf| buf.len() >= pack.len())
            {
                let mut recycled = self.gpu_free_pool.swap_remove(idx);
                rt.upload_u8_into(pack, &mut recycled)?;
                recycled
            } else {
                let t_al = std::time::Instant::now();
                let res = match rt.upload_u8(pack) {
                    // The card is full: stop growing the tier and take another expert's place.
                    Err(e) if e.contains("OUT_OF_MEMORY") && !self.hot_cache.is_empty() => {
                        self.caps.hot_bytes = self.hot_used_bytes.max(pack_bytes);
                        while self.hot_used_bytes + pack_bytes > self.caps.hot_bytes && self.evict_one_hot(gpu)? {}
                        self.gpu_free_pool.clear();
                        rt.upload_u8(pack)?
                    }
                    r => r?,
                };
                self.profile.hot_alloc_ns += t_al.elapsed().as_nanos() as u64;
                res
            };
            self.profile.h2d_ns += t_h2d.elapsed().as_nanos() as u64;
            self.profile.h2d_calls += 1;
            self.stats.h2d_bytes += pack_bytes;
            CachedExpert::Gpu {
                pack: d_pack,
                size_bytes: pack.len(),
            }
        } else {
            let mut host_pack = self
                .cpu_free_pool
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(pack.len()));
            host_pack.clear();
            host_pack.extend_from_slice(pack);
            CachedExpert::CpuPack(host_pack)
        };

        self.hot_cache.insert(key, cached);
        self.hot_lru.touch(key);
        self.hot_used_bytes += pack_bytes;
        Ok(())
    }

    fn evict_one_hot(&mut self, gpu: Option<&TefqGpuRuntime>) -> Result<bool, String> {
        let Some(evicted_key) = self.hot_lru.pop_lru() else {
            return Ok(false);
        };
        self.evict_hot_key(evicted_key, gpu)
    }

    fn evict_hot_key(
        &mut self,
        evicted_key: (usize, usize),
        gpu: Option<&TefqGpuRuntime>,
    ) -> Result<bool, String> {
        let Some(evicted_val) = self.hot_cache.remove(&evicted_key) else {
            return Ok(false);
        };
        let evicted_bytes = evicted_val.size_bytes() as u64;
        self.hot_used_bytes = self.hot_used_bytes.saturating_sub(evicted_bytes);

        let need_demote = self.caps.warm_bytes >= evicted_bytes && evicted_bytes > 0;
        let demoted_pack = match evicted_val {
            CachedExpert::CpuPack(v) => {
                if need_demote {
                    Some(v)
                } else {
                    if self.cpu_free_pool.len() < 32 {
                        self.cpu_free_pool.push(v);
                    }
                    None
                }
            }
            CachedExpert::Gpu { pack, size_bytes } => {
                let res = if need_demote {
                    let rt = gpu.ok_or_else(|| {
                        "GPU runtime required for async D2H demotion of GPU CachedExpert"
                            .to_string()
                    })?;
                    let mut host_vec = self
                        .cpu_free_pool
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(size_bytes));
                    let t_d2h = std::time::Instant::now();
                    rt.download_u8_len_async_into_vec(&pack, size_bytes, &mut host_vec)?;
                    self.profile.d2h_ns += t_d2h.elapsed().as_nanos() as u64;
                    self.profile.d2h_calls += 1;
                    Some(host_vec)
                } else {
                    None
                };
                if self.gpu_free_pool.len() < 32 {
                    self.gpu_free_pool.push(pack);
                }
                res
            }
        };

        if let Some(demoted) = demoted_pack {
            self.insert_warm(evicted_key, demoted);
            self.stats.d2h_demotions += 1;
        }
        Ok(true)
    }

    fn insert_warm(&mut self, key: (usize, usize), pack: Vec<u8>) {
        let pack_bytes = pack.len() as u64;
        if self.caps.warm_bytes < pack_bytes {
            return;
        }
        if self.warm_cache.contains_key(&key) {
            self.warm_lru.touch(key);
            return;
        }
        while self.warm_used_bytes + pack_bytes > self.caps.warm_bytes {
            if !self.evict_one_warm() {
                break;
            }
        }
        self.warm_cache.insert(key, pack);
        self.warm_lru.touch(key);
        self.warm_used_bytes += pack_bytes;
    }

    fn evict_one_warm(&mut self) -> bool {
        let Some(evicted_key) = self.warm_lru.pop_lru() else {
            return false;
        };
        if let Some(evicted_pack) = self.warm_cache.remove(&evicted_key) {
            self.warm_used_bytes = self
                .warm_used_bytes
                .saturating_sub(evicted_pack.len() as u64);
            if self.cpu_free_pool.len() < 32 {
                self.cpu_free_pool.push(evicted_pack);
            }
            true
        } else {
            false
        }
    }
}

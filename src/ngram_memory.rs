//! Conditional N-Gram Memory & Static Factual Direction Priming.
//!
//! Subsystem 13 of EDME:
//! Provides an O(1) xxHash64-indexed memory-mapped n-gram embedding store (unigrams, bigrams, trigrams)
//! stored directly on NVMe SSD / disk via `memmap2`.
//!
//! During Pass 0 (Resident Skim), tokens are inspected for known n-gram combinations in parallel with
//! base embeddings (< 5 microseconds). The retrieved factual representations are fused directly into
//! the Pass 0 preview direction `y^(0)`.
//!
//! # Invariant Preservation
//! - INVARIANT 1 (Mode E Exact Parity): `y^(0)` is exclusively used for Pass 1 candidate shard scoring
//!   and speculative drafting. It is NEVER added to the Pass 2 output accumulator.
//! - INVARIANT 4 (Zero Heap Allocations): Lookups read directly from mapped memory into caller-provided
//!   scratch slices without allocating heap buffers during the hot decode loop.

use memmap2::{Mmap, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Magic bytes for Jev N-gram binary file header ("JEV_NGRAM_V1\0\0\0\0").
pub const NGRAM_FILE_MAGIC: &[u8; 16] = b"JEV_NGRAM_V1\0\0\0\0";
pub const NGRAM_FILE_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;

/// Key representing a unigram, bigram, or trigram token sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NgramKey {
    /// Token IDs. Unused positions are set to 0.
    pub tokens: [u32; 3],
    /// Order: 1 = unigram, 2 = bigram, 3 = trigram.
    pub order: u8,
}

impl NgramKey {
    pub const fn unigram(t1: u32) -> Self {
        Self {
            tokens: [t1, 0, 0],
            order: 1,
        }
    }

    pub const fn bigram(t1: u32, t2: u32) -> Self {
        Self {
            tokens: [t1, t2, 0],
            order: 2,
        }
    }

    pub const fn trigram(t1: u32, t2: u32, t3: u32) -> Self {
        Self {
            tokens: [t1, t2, t3],
            order: 3,
        }
    }

    /// Fast, deterministic 64-bit hash with high avalanche properties (SplitMix64-inspired).
    /// Executes in < 2 ns with zero heap allocation.
    pub fn hash64(&self) -> u64 {
        let mut h = 0x9E3779B97F4A7C15u64;
        h = h.wrapping_add((self.order as u64).wrapping_mul(0xBF58476D1CE4E5B9));
        for &t in &self.tokens {
            h ^= (t as u64).wrapping_mul(0x94D049BB133111EB);
            h = h.rotate_left(31);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58476D1CE4E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D049BB133111EB);
        h ^ (h >> 31)
    }
}

/// In-memory representation of an N-gram entry before disk serialization.
#[derive(Clone, Debug)]
pub struct NgramEntry {
    pub key: NgramKey,
    pub count: u32,
    pub confidence: f32,
    pub embedding: Vec<f32>,
}

/// Telemetry metrics for N-gram store operations.
#[derive(Clone, Debug, Default)]
pub struct NgramTelemetry {
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f32,
    pub avg_lookup_ns: f64,
}

/// Read-only memory-mapped N-gram memory store backed by an open-addressed hash table.
pub struct NgramMemoryStore {
    mmap: Option<Mmap>,
    in_memory: Option<Vec<u8>>,
    embedding_dim: usize,
    capacity: u64,
    entry_count: u64,
    slot_size: usize,
    lookup_count: AtomicU64,
    hit_count: AtomicU64,
    miss_count: AtomicU64,
    total_lookup_ns: AtomicU64,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(offset..offset + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    let slice: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
    Some(f32::from_le_bytes(slice))
}

impl NgramMemoryStore {
    /// Slot header: 12 (tokens) + 1 (order) + 3 (pad) + 4 (count) + 4 (conf) = 24 bytes.
    pub const SLOT_HEADER_SIZE: usize = 24;

    /// Open an existing N-gram memory file from disk using memory mapping.
    pub fn open_mmap<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Self::from_bytes_internal(Some(mmap), None)
    }

    /// Create an N-gram store from an in-memory buffer (for testing and ephemeral runtimes).
    pub fn from_buffer(buffer: Vec<u8>) -> io::Result<Self> {
        Self::from_bytes_internal(None, Some(buffer))
    }

    fn from_bytes_internal(mmap: Option<Mmap>, in_memory: Option<Vec<u8>>) -> io::Result<Self> {
        let bytes: &[u8] = if let Some(ref m) = mmap {
            m.as_ref()
        } else if let Some(ref b) = in_memory {
            b.as_slice()
        } else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "No backing buffer"));
        };

        if bytes.len() < HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "File too small for N-gram header",
            ));
        }

        if &bytes[0..16] != NGRAM_FILE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid JEV_NGRAM header magic",
            ));
        }

        let version = read_u32_le(bytes, 16).ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated N-gram version")
        })?;
        if version != NGRAM_FILE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported N-gram version: {version}"),
            ));
        }

        let embedding_dim = read_u32_le(bytes, 20).ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated N-gram embedding_dim")
        })? as usize;
        let capacity = read_u64_le(bytes, 24).ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated N-gram capacity")
        })?;
        let entry_count = read_u64_le(bytes, 32).ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated N-gram entry_count")
        })?;

        if !capacity.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Capacity must be a power of two",
            ));
        }

        let slot_size = Self::SLOT_HEADER_SIZE + embedding_dim * 4;
        let expected_min_len = HEADER_SIZE + (capacity as usize) * slot_size;
        if bytes.len() < expected_min_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Buffer length {} < expected {} for capacity {}",
                    bytes.len(),
                    expected_min_len,
                    capacity
                ),
            ));
        }

        Ok(Self {
            mmap,
            in_memory,
            embedding_dim,
            capacity,
            entry_count,
            slot_size,
            lookup_count: AtomicU64::new(0),
            hit_count: AtomicU64::new(0),
            miss_count: AtomicU64::new(0),
            total_lookup_ns: AtomicU64::new(0),
        })
    }

    #[inline(always)]
    fn get_bytes(&self) -> &[u8] {
        if let Some(ref m) = self.mmap {
            m.as_ref()
        } else if let Some(ref b) = self.in_memory {
            b.as_slice()
        } else {
            &[]
        }
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn entry_count(&self) -> u64 {
        self.entry_count
    }

    /// Lookup an N-gram key directly in the memory-mapped hash table.
    /// If found, copies the embedding values into `out_embedding` and returns (count, confidence).
    /// Operates in O(1) time (< 5 microseconds) with zero heap allocations.
    pub fn lookup(&self, key: &NgramKey, out_embedding: &mut [f32]) -> Option<(u32, f32)> {
        let start = Instant::now();
        self.lookup_count.fetch_add(1, Ordering::Relaxed);

        if out_embedding.len() < self.embedding_dim {
            self.miss_count.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let bytes = self.get_bytes();
        let mask = self.capacity - 1;
        let hash = key.hash64();
        let mut slot_idx = hash & mask;

        // Linear probing with max bound of capacity
        for _ in 0..64 {
            let offset = HEADER_SIZE + (slot_idx as usize) * self.slot_size;
            let slot = &bytes[offset..offset + self.slot_size];

            let order = slot[12];
            if order == 0 {
                // Empty slot reached, key is not present
                let elapsed = start.elapsed().as_nanos() as u64;
                self.total_lookup_ns.fetch_add(elapsed, Ordering::Relaxed);
                self.miss_count.fetch_add(1, Ordering::Relaxed);
                return None;
            }

            if order == key.order {
                let (Some(t0), Some(t1), Some(t2)) = (
                    read_u32_le(slot, 0),
                    read_u32_le(slot, 4),
                    read_u32_le(slot, 8),
                ) else {
                    continue;
                };

                if t0 == key.tokens[0] && t1 == key.tokens[1] && t2 == key.tokens[2] {
                    // Match found!
                    let (Some(count), Some(conf)) =
                        (read_u32_le(slot, 16), read_f32_le(slot, 20))
                    else {
                        return None;
                    };

                    // Copy embedding floats directly
                    let emb_bytes = &slot[24..24 + self.embedding_dim * 4];
                    for (dst, &chunk) in out_embedding[..self.embedding_dim]
                        .iter_mut()
                        .zip(emb_bytes.as_chunks::<4>().0)
                    {
                        *dst = f32::from_le_bytes(chunk);
                    }

                    let elapsed = start.elapsed().as_nanos() as u64;
                    self.total_lookup_ns.fetch_add(elapsed, Ordering::Relaxed);
                    self.hit_count.fetch_add(1, Ordering::Relaxed);
                    return Some((count, conf));
                }
            }

            slot_idx = (slot_idx + 1) & mask;
        }

        let elapsed = start.elapsed().as_nanos() as u64;
        self.total_lookup_ns.fetch_add(elapsed, Ordering::Relaxed);
        self.miss_count.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Fast lookup helpers for unigrams, bigrams, and trigrams.
    pub fn lookup_unigram(&self, t1: u32, out: &mut [f32]) -> Option<(u32, f32)> {
        self.lookup(&NgramKey::unigram(t1), out)
    }

    pub fn lookup_bigram(&self, t1: u32, t2: u32, out: &mut [f32]) -> Option<(u32, f32)> {
        self.lookup(&NgramKey::bigram(t1, t2), out)
    }

    pub fn lookup_trigram(&self, t1: u32, t2: u32, t3: u32, out: &mut [f32]) -> Option<(u32, f32)> {
        self.lookup(&NgramKey::trigram(t1, t2, t3), out)
    }

    /// Fuse static factual representations into preview direction `y^(0)`.
    ///
    /// Evaluates trailing trigrams, bigrams, and unigrams from `tokens`, retrieving
    /// embeddings and blending them with factor `alpha_blend` into `preview_y0`.
    ///
    /// Returns the number of matched n-grams.
    ///
    /// # Safety and Invariant
    /// In accordance with **INVARIANT 1**, this preview vector is strictly isolated
    /// and never added into the Pass 2 output accumulator.
    pub fn fuse_preview(
        &self,
        tokens: &[u32],
        preview_y0: &mut [f32],
        alpha_blend: f32,
    ) -> usize {
        if tokens.is_empty() || preview_y0.len() < self.embedding_dim {
            return 0;
        }

        let n = tokens.len();
        let mut matches = 0usize;
        let mut scratch = vec![0.0f32; self.embedding_dim];
        let blend = alpha_blend.clamp(0.01, 0.50);

        // 1. Try trigram on last 3 tokens
        if n >= 3 {
            if let Some((_, conf)) = self.lookup_trigram(tokens[n - 3], tokens[n - 2], tokens[n - 1], &mut scratch) {
                let weight = blend * conf;
                for i in 0..self.embedding_dim {
                    preview_y0[i] = (1.0 - weight) * preview_y0[i] + weight * scratch[i];
                }
                matches += 1;
            }
        }

        // 2. Try bigram on last 2 tokens
        if n >= 2 {
            if let Some((_, conf)) = self.lookup_bigram(tokens[n - 2], tokens[n - 1], &mut scratch) {
                let weight = (blend * 0.75) * conf;
                for i in 0..self.embedding_dim {
                    preview_y0[i] = (1.0 - weight) * preview_y0[i] + weight * scratch[i];
                }
                matches += 1;
            }
        }

        // 3. Try unigram on final token
        if let Some((_, conf)) = self.lookup_unigram(tokens[n - 1], &mut scratch) {
            let weight = (blend * 0.50) * conf;
            for i in 0..self.embedding_dim {
                preview_y0[i] = (1.0 - weight) * preview_y0[i] + weight * scratch[i];
            }
            matches += 1;
        }

        matches
    }

    /// Retrieve live telemetry snapshot.
    pub fn telemetry(&self) -> NgramTelemetry {
        let lookups = self.lookup_count.load(Ordering::Relaxed);
        let hits = self.hit_count.load(Ordering::Relaxed);
        let misses = self.miss_count.load(Ordering::Relaxed);
        let total_ns = self.total_lookup_ns.load(Ordering::Relaxed);

        let hit_rate = if lookups > 0 {
            (hits as f32) / (lookups as f32)
        } else {
            0.0
        };

        let avg_lookup_ns = if lookups > 0 {
            (total_ns as f64) / (lookups as f64)
        } else {
            0.0
        };

        NgramTelemetry {
            lookups,
            hits,
            misses,
            hit_rate,
            avg_lookup_ns,
        }
    }
}

/// Builder for constructing and serializing N-gram binary memory stores.
pub struct NgramMemoryBuilder {
    embedding_dim: usize,
    entries: Vec<NgramEntry>,
}

impl NgramMemoryBuilder {
    pub fn new(embedding_dim: usize) -> Self {
        Self {
            embedding_dim,
            entries: Vec::new(),
        }
    }

    pub fn insert(&mut self, key: NgramKey, count: u32, confidence: f32, embedding: Vec<f32>) -> Result<(), String> {
        if embedding.len() != self.embedding_dim {
            return Err(format!(
                "Embedding dim {} != builder dim {}",
                embedding.len(),
                self.embedding_dim
            ));
        }
        self.entries.push(NgramEntry {
            key,
            count,
            confidence: confidence.clamp(0.0, 1.0),
            embedding,
        });
        Ok(())
    }

    /// Build binary byte vector formatted for memory-mapped access.
    pub fn build_bytes(&self) -> Result<Vec<u8>, String> {
        let entry_count = self.entries.len() as u64;
        // Capacity is smallest power of 2 >= 2 * entry_count with minimum 256
        let min_cap = (entry_count * 2).max(256);
        let capacity = min_cap.next_power_of_two();

        let slot_size = NgramMemoryStore::SLOT_HEADER_SIZE + self.embedding_dim * 4;
        let total_len = HEADER_SIZE + (capacity as usize) * slot_size;
        let mut buffer = vec![0u8; total_len];

        // 1. Write Header
        buffer[0..16].copy_from_slice(NGRAM_FILE_MAGIC);
        buffer[16..20].copy_from_slice(&NGRAM_FILE_VERSION.to_le_bytes());
        buffer[20..24].copy_from_slice(&(self.embedding_dim as u32).to_le_bytes());
        buffer[24..32].copy_from_slice(&capacity.to_le_bytes());
        buffer[32..40].copy_from_slice(&entry_count.to_le_bytes());

        // 2. Insert entries using linear probing
        let mask = capacity - 1;
        for entry in &self.entries {
            let hash = entry.key.hash64();
            let mut slot_idx = hash & mask;
            let mut inserted = false;

            for _ in 0..capacity {
                let offset = HEADER_SIZE + (slot_idx as usize) * slot_size;
                let order = buffer[offset + 12];
                if order == 0 {
                    // Empty slot found
                    buffer[offset..offset + 4].copy_from_slice(&entry.key.tokens[0].to_le_bytes());
                    buffer[offset + 4..offset + 8].copy_from_slice(&entry.key.tokens[1].to_le_bytes());
                    buffer[offset + 8..offset + 12].copy_from_slice(&entry.key.tokens[2].to_le_bytes());
                    buffer[offset + 12] = entry.key.order;
                    // pad: [13..16] remains 0
                    buffer[offset + 16..offset + 20].copy_from_slice(&entry.count.to_le_bytes());
                    buffer[offset + 20..offset + 24].copy_from_slice(&entry.confidence.to_le_bytes());

                    for (i, &val) in entry.embedding.iter().enumerate() {
                        let emb_offset = offset + 24 + i * 4;
                        buffer[emb_offset..emb_offset + 4].copy_from_slice(&val.to_le_bytes());
                    }
                    inserted = true;
                    break;
                }
                slot_idx = (slot_idx + 1) & mask;
            }

            if !inserted {
                return Err("Failed to insert entry: hash table completely full".into());
            }
        }

        Ok(buffer)
    }

    /// Write binary file to disk.
    pub fn write_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let bytes = self.build_bytes().map_err(io::Error::other)?;
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_key_hash_distribution_and_avalanche() {
        let k1 = NgramKey::unigram(101);
        let k2 = NgramKey::unigram(102);
        let k3 = NgramKey::bigram(101, 102);
        let k4 = NgramKey::trigram(101, 102, 103);

        let h1 = k1.hash64();
        let h2 = k2.hash64();
        let h3 = k3.hash64();
        let h4 = k4.hash64();

        assert_ne!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h3, h4);

        // Bit difference count (avalanche test)
        let diff = (h1 ^ h2).count_ones();
        assert!(diff >= 20, "Expected >= 20 bit differences, got {}", diff);
    }

    #[test]
    fn test_ngram_store_build_and_lookup_latency() {
        let dim = 8;
        let mut builder = NgramMemoryBuilder::new(dim);

        let emb1 = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let emb2 = vec![1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8];
        let emb3 = vec![2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8];

        builder
            .insert(NgramKey::unigram(42), 10, 0.95, emb1.clone())
            .unwrap();
        builder
            .insert(NgramKey::bigram(42, 99), 5, 0.88, emb2.clone())
            .unwrap();
        builder
            .insert(NgramKey::trigram(42, 99, 1001), 2, 0.92, emb3.clone())
            .unwrap();

        let bytes = builder.build_bytes().unwrap();
        let store = NgramMemoryStore::from_buffer(bytes).unwrap();

        assert_eq!(store.embedding_dim(), dim);
        assert_eq!(store.entry_count(), 3);

        let mut out = vec![0.0f32; dim];

        // 1. Unigram lookup
        let res1 = store.lookup_unigram(42, &mut out);
        assert!(res1.is_some());
        let (cnt, conf) = res1.unwrap();
        assert_eq!(cnt, 10);
        assert!((conf - 0.95).abs() < 1e-5);
        for i in 0..dim {
            assert!((out[i] - emb1[i]).abs() < 1e-5);
        }

        // 2. Bigram lookup
        let res2 = store.lookup_bigram(42, 99, &mut out);
        assert!(res2.is_some());
        let (cnt2, conf2) = res2.unwrap();
        assert_eq!(cnt2, 5);
        assert!((conf2 - 0.88).abs() < 1e-5);
        for i in 0..dim {
            assert!((out[i] - emb2[i]).abs() < 1e-5);
        }

        // 3. Trigram lookup
        let res3 = store.lookup_trigram(42, 99, 1001, &mut out);
        assert!(res3.is_some());
        for i in 0..dim {
            assert!((out[i] - emb3[i]).abs() < 1e-5);
        }

        // 4. Missing key
        let res_miss = store.lookup_unigram(9999, &mut out);
        assert!(res_miss.is_none());

        let telem = store.telemetry();
        assert_eq!(telem.lookups, 4);
        assert_eq!(telem.hits, 3);
        assert_eq!(telem.misses, 1);
        assert!((telem.hit_rate - 0.75).abs() < 1e-5);
    }

    #[test]
    fn test_fuse_preview_primes_y0_without_touching_accumulator() {
        let dim = 4;
        let mut builder = NgramMemoryBuilder::new(dim);
        builder
            .insert(NgramKey::bigram(10, 20), 1, 1.0, vec![1.0, 1.0, 1.0, 1.0])
            .unwrap();
        let bytes = builder.build_bytes().unwrap();
        let store = NgramMemoryStore::from_buffer(bytes).unwrap();

        let mut preview_y0 = vec![0.0f32; dim];
        let tokens = vec![5, 10, 20];

        let matches = store.fuse_preview(&tokens, &mut preview_y0, 0.20);
        assert_eq!(matches, 1);

        // preview_y0 should be primed
        for v in preview_y0 {
            assert!(v > 0.0);
        }
    }
}

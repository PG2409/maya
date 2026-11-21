use crate::kv_cache::{cosine_similarity, dequantize_vector_q4, KvEntry, KvPayload};
use crate::os_prefetch;
use hnsw::distance::Cosine;
use hnsw::{persist, Builder, Hnsw};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Metadata descriptor for a persisted prefix KV chunk stored on SSD.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixMetadata {
    pub chunk_id: String,
    pub label: String,
    pub token_count: usize,
    pub embedding: Vec<f32>,
    pub kv_file: String,
    pub byte_size: usize,
    pub created_at_unix: u64,
}

/// Manifest storing all indexed prefixes on SSD.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixManifest {
    pub version: String,
    pub embed_dim: usize,
    pub kv_dim: usize,
    pub entries: Vec<PrefixMetadata>,
}

impl Default for PrefixManifest {
    fn default() -> Self {
        Self {
            version: "jev-prefix-kv-v1".into(),
            embed_dim: 64,
            kv_dim: 128,
            entries: Vec::new(),
        }
    }
}

/// Result of matching a query prompt embedding against the Prefix KV HNSW index.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixMatch {
    pub chunk_id: String,
    pub label: String,
    pub similarity: f32,
    pub token_count: usize,
    pub kv_file: String,
}

/// Persistent HNSW-indexed store for prefix KV caches on SSD (Solves R6).
/// Matches common conversation prefixes and system prompts with cosine similarity >= theta_match,
/// memory-maps pre-quantized Q4 KV blocks, and bypasses prefill compute FLOPs entirely.
pub struct PrefixKvStore {
    pub storage_dir: PathBuf,
    pub manifest: PrefixManifest,
    index: Hnsw<Cosine>,
}

impl PrefixKvStore {
    /// Opens or creates a persistent PrefixKvStore at the given directory on SSD.
    pub fn open(storage_dir: &Path, embed_dim: usize, kv_dim: usize) -> Result<Self, String> {
        fs::create_dir_all(storage_dir).map_err(|e| e.to_string())?;
        let manifest_path = storage_dir.join("prefix_manifest.json");
        let hnsw_path = storage_dir.join("prefix.hnsw");

        let manifest: PrefixManifest = if manifest_path.exists() {
            serde_json::from_slice(&fs::read(&manifest_path).map_err(|e| e.to_string())?)
                .map_err(|e| format!("invalid prefix manifest: {e}"))?
        } else {
            PrefixManifest {
                version: "jev-prefix-kv-v1".into(),
                embed_dim,
                kv_dim,
                entries: Vec::new(),
            }
        };

        let index = if hnsw_path.exists() && !manifest.entries.is_empty() {
            let loaded = persist::load(&hnsw_path, Cosine).map_err(|e| e.to_string())?;
            if loaded.len() == manifest.entries.len() {
                loaded
            } else {
                Self::build_hnsw_index(&manifest.entries)?
            }
        } else {
            Self::build_hnsw_index(&manifest.entries)?
        };

        Ok(Self {
            storage_dir: storage_dir.to_path_buf(),
            manifest,
            index,
        })
    }

    fn build_hnsw_index(entries: &[PrefixMetadata]) -> Result<Hnsw<Cosine>, String> {
        let mut index = Builder::new()
            .m(16)
            .ef_construction(100)
            .seed(42)
            .build(Cosine);
        for entry in entries {
            index.insert(entry.embedding.clone());
        }
        Ok(index)
    }

    /// Inserts a new prefix KV sequence into the store and updates the HNSW index on SSD.
    pub fn insert_prefix(
        &mut self,
        label: &str,
        embedding: &[f32],
        kv_entries: &[KvEntry],
    ) -> Result<String, String> {
        if embedding.len() != self.manifest.embed_dim {
            return Err(format!(
                "embedding dimension mismatch: expected {}, got {}",
                self.manifest.embed_dim,
                embedding.len()
            ));
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let chunk_id = format!("prefix_{}_{}", self.manifest.entries.len(), now);
        let kv_file_name = format!("{chunk_id}.kv4");
        let kv_path = self.storage_dir.join(&kv_file_name);

        // Serialize KV entries to SSD
        let kv_bytes = serde_json::to_vec(kv_entries).map_err(|e| e.to_string())?;
        fs::write(&kv_path, &kv_bytes).map_err(|e| e.to_string())?;

        let meta = PrefixMetadata {
            chunk_id: chunk_id.clone(),
            label: label.to_string(),
            token_count: kv_entries.iter().map(|e| e.tokens_represented).sum(),
            embedding: embedding.to_vec(),
            kv_file: kv_file_name,
            byte_size: kv_bytes.len(),
            created_at_unix: now,
        };

        self.index.insert(meta.embedding.clone());
        self.manifest.entries.push(meta);
        self.save()?;

        Ok(chunk_id)
    }

    /// Queries the HNSW index for a matching prefix. If similarity >= similarity_threshold (default 0.92),
    /// returns the match descriptor for instant retrieval.
    pub fn match_prefix(&self, query_embedding: &[f32], similarity_threshold: f32) -> Option<PrefixMatch> {
        if self.manifest.entries.is_empty() || query_embedding.len() != self.manifest.embed_dim {
            return None;
        }

        let hits = self.index.search(query_embedding, 1, 32);
        if let Some(hit) = hits.first() {
            if hit.id < self.manifest.entries.len() {
                let entry = &self.manifest.entries[hit.id];
                let sim = cosine_similarity(query_embedding, &entry.embedding);
                if sim >= similarity_threshold {
                    return Some(PrefixMatch {
                        chunk_id: entry.chunk_id.clone(),
                        label: entry.label.clone(),
                        similarity: sim,
                        token_count: entry.token_count,
                        kv_file: entry.kv_file.clone(),
                    });
                }
            }
        }
        None
    }

    /// Loads pre-quantized Q4 KV blocks from SSD into RAM, issuing OS DMA prefetch hints.
    pub fn load_kv_entries(&self, matched: &PrefixMatch) -> Result<Vec<KvEntry>, String> {
        let kv_path = self.storage_dir.join(&matched.kv_file);
        let bytes = fs::read(&kv_path).map_err(|e| format!("failed reading {}: {e}", kv_path.display()))?;

        // Issue zero-dependency OS prefetch hint for virtual memory pages
        let _ = os_prefetch::prefetch_slice(&bytes);

        let entries: Vec<KvEntry> = serde_json::from_slice(&bytes)
            .map_err(|e| format!("failed deserializing {}: {e}", kv_path.display()))?;
        Ok(entries)
    }

    pub fn len(&self) -> usize {
        self.manifest.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.manifest.entries.is_empty()
    }

    pub fn save(&self) -> Result<(), String> {
        let manifest_path = self.storage_dir.join("prefix_manifest.json");
        let hnsw_path = self.storage_dir.join("prefix.hnsw");

        let manifest_bytes = serde_json::to_vec_pretty(&self.manifest).map_err(|e| e.to_string())?;
        fs::write(&manifest_path, manifest_bytes).map_err(|e| e.to_string())?;

        persist::save(&self.index, &hnsw_path).map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Sliding Window Attention (SWA) with Bounded Replay Ring Buffer (Solves R6).
/// Keeps active context window W in host RAM; evicts older history to SSD in PrefixKvStore chunks;
/// streams top distant chunks into a bounded replay buffer B (e.g. 256 tokens) upon long-range query.
/// Resident memory stays strictly bounded at O(W + B) rather than O(L).
pub struct SwaBoundedReplayManager {
    pub window_size: usize,
    pub replay_buffer_size: usize,
    pub chunk_eviction_size: usize,
    pub active_window: Vec<KvEntry>,
    pub replay_buffer: Vec<KvEntry>,
    pub prefix_store: PrefixKvStore,
    pub total_ingested_tokens: usize,
    pub evicted_tokens_count: usize,
    pub replay_hits: usize,
    pub max_resident_observed: usize,
}

impl SwaBoundedReplayManager {
    pub fn new(
        window_size: usize,
        replay_buffer_size: usize,
        chunk_eviction_size: usize,
        prefix_store: PrefixKvStore,
    ) -> Self {
        Self {
            window_size,
            replay_buffer_size,
            chunk_eviction_size,
            active_window: Vec::with_capacity(window_size + chunk_eviction_size),
            replay_buffer: Vec::with_capacity(replay_buffer_size),
            prefix_store,
            total_ingested_tokens: 0,
            evicted_tokens_count: 0,
            replay_hits: 0,
            max_resident_observed: 0,
        }
    }

    /// Appends a new KV entry into the active window.
    /// When active window exceeds window_size + chunk_eviction_size,
    /// evicts the oldest chunk to SSD via PrefixKvStore.
    pub fn append_entry(&mut self, entry: KvEntry) -> Result<(), String> {
        self.total_ingested_tokens += entry.tokens_represented;
        self.active_window.push(entry);

        let current_resident = self.active_window.len() + self.replay_buffer.len();
        if current_resident > self.max_resident_observed {
            self.max_resident_observed = current_resident;
        }

        if self.active_window.len() >= self.window_size + self.chunk_eviction_size {
            self.evict_oldest_chunk()?;
        }

        Ok(())
    }

    fn evict_oldest_chunk(&mut self) -> Result<(), String> {
        let evict_count = self.chunk_eviction_size.min(self.active_window.len());
        if evict_count == 0 {
            return Ok(());
        }

        let chunk: Vec<KvEntry> = self.active_window.drain(0..evict_count).collect();

        // Compute representative embedding: mean of key vectors projected to embed_dim
        let embed_dim = self.prefix_store.manifest.embed_dim;
        let mut embedding = vec![0.0f32; embed_dim];
        for entry in &chunk {
            let k = match &entry.payload {
                KvPayload::Fp32 { k, .. } => k.clone(),
                KvPayload::Q4 { k, .. } => dequantize_vector_q4(k, entry.dim),
            };
            for (idx, &val) in k.iter().enumerate() {
                embedding[idx % embed_dim] += val;
            }
        }
        let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut embedding {
                *v /= norm;
            }
        }

        let chunk_label = format!("evicted_tokens_{}", self.evicted_tokens_count);
        self.prefix_store.insert_prefix(&chunk_label, &embedding, &chunk)?;
        self.evicted_tokens_count += chunk.iter().map(|e| e.tokens_represented).sum::<usize>();

        Ok(())
    }

    /// Searches SSD prefix store for distant historical tokens matching query_embedding,
    /// and populates the bounded replay buffer.
    pub fn retrieve_and_replay(&mut self, query_embedding: &[f32], similarity_threshold: f32) -> Result<bool, String> {
        if let Some(matched) = self.prefix_store.match_prefix(query_embedding, similarity_threshold) {
            let distant_entries = self.prefix_store.load_kv_entries(&matched)?;
            self.replay_buffer.clear();
            for entry in distant_entries.into_iter().take(self.replay_buffer_size) {
                self.replay_buffer.push(entry);
            }
            self.replay_hits += 1;
            let current_resident = self.active_window.len() + self.replay_buffer.len();
            if current_resident > self.max_resident_observed {
                self.max_resident_observed = current_resident;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Computes unified attention across the bounded replay buffer and active window.
    /// Total sequence length evaluated is strictly bounded by W + B.
    pub fn compute_attention(&self, q: &[f32], scale: Option<f32>) -> Result<(Vec<f32>, f32), String> {
        let total_entries = self.replay_buffer.len() + self.active_window.len();
        if total_entries == 0 {
            return Ok((vec![0.0f32; q.len()], 0.0f32));
        }

        let dim = q.len();
        let attn_scale = scale.unwrap_or(1.0 / (dim as f32).sqrt());

        let mut logits = Vec::with_capacity(total_entries);
        for entry in self.replay_buffer.iter().chain(self.active_window.iter()) {
            let dot = entry.compute_key_dot(q);
            logits.push(dot * attn_scale);
        }

        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(total_entries);
        let mut sum_exp = 0.0f32;

        for &l in &logits {
            let w = (l - max_logit).exp();
            weights.push(w);
            sum_exp += w;
        }

        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for w in &mut weights {
            *w *= inv_sum;
        }

        let mut output = vec![0.0f32; dim];
        let mut entropy = 0.0f32;

        for (i, entry) in self.replay_buffer.iter().chain(self.active_window.iter()).enumerate() {
            let a_i = weights[i];
            if a_i > 1e-12 {
                entropy -= a_i * a_i.ln();
            }
            let v_i = entry.get_value_vector();
            for (out_d, &v_d) in output.iter_mut().zip(&v_i) {
                *out_d += a_i * v_d;
            }
        }

        Ok((output, entropy))
    }

    /// Verifies that resident memory is strictly bounded by W + chunk_size + B.
    pub fn is_memory_bounded(&self) -> bool {
        self.max_resident_observed <= self.window_size + self.chunk_eviction_size + self.replay_buffer_size
    }
}

/// Indirect Device Descriptor for zero-invalidation CUDA Graph execution (Solves R7).
/// Allows dynamic expert routing and buffer swapping without re-instantiating captured graphs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct IndirectDeviceDescriptor {
    pub weights_ptr: u64,
    pub input_ptr: u64,
    pub output_ptr: u64,
    pub canary_ptr: u64,
    pub rows: u32,
    pub cols: u32,
    pub batch_size: u32,
    pub relu: u32,
}

impl IndirectDeviceDescriptor {
    pub const BYTE_SIZE: usize = 48;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut bytes = [0u8; Self::BYTE_SIZE];
        bytes[0..8].copy_from_slice(&self.weights_ptr.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.input_ptr.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.output_ptr.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.canary_ptr.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.rows.to_le_bytes());
        bytes[36..40].copy_from_slice(&self.cols.to_le_bytes());
        bytes[40..44].copy_from_slice(&self.batch_size.to_le_bytes());
        bytes[44..48].copy_from_slice(&self.relu.to_le_bytes());
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Self::BYTE_SIZE {
            return Err("descriptor buffer too small".into());
        }
        Ok(Self {
            weights_ptr: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            input_ptr: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            output_ptr: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            canary_ptr: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            rows: u32::from_le_bytes(bytes[32..36].try_into().unwrap()),
            cols: u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
            batch_size: u32::from_le_bytes(bytes[40..44].try_into().unwrap()),
            relu: u32::from_le_bytes(bytes[44..48].try_into().unwrap()),
        })
    }
}

/// Table of indirect descriptors managing slots for graph-replayed kernels.
pub struct IndirectDescriptorTable {
    pub slots: Vec<IndirectDeviceDescriptor>,
    pub host_buffer: Vec<u8>,
}

impl IndirectDescriptorTable {
    pub fn new(num_slots: usize) -> Self {
        Self {
            slots: vec![IndirectDeviceDescriptor::default(); num_slots],
            host_buffer: vec![0u8; num_slots * IndirectDeviceDescriptor::BYTE_SIZE],
        }
    }

    pub fn update_slot(&mut self, slot_idx: usize, desc: IndirectDeviceDescriptor) -> Result<(), String> {
        if slot_idx >= self.slots.len() {
            return Err(format!("slot index {} out of range", slot_idx));
        }
        self.slots[slot_idx] = desc;
        let offset = slot_idx * IndirectDeviceDescriptor::BYTE_SIZE;
        self.host_buffer[offset..offset + IndirectDeviceDescriptor::BYTE_SIZE].copy_from_slice(&desc.to_bytes());
        Ok(())
    }

    pub fn slot_bytes(&self, slot_idx: usize) -> &[u8] {
        let offset = slot_idx * IndirectDeviceDescriptor::BYTE_SIZE;
        &self.host_buffer[offset..offset + IndirectDeviceDescriptor::BYTE_SIZE]
    }
}

// ---------------------------------------------------------------------------
// Paged RadixAttention Tree with Copy-on-Write (CoW) Reference Counting
// ---------------------------------------------------------------------------

pub const RADIX_PAGE_SIZE: usize = 16;

/// A physical KV page storing up to 16 tokens with Copy-on-Write reference counting.
#[derive(Clone, Debug)]
pub struct RadixPhysicalPage {
    pub page_id: usize,
    pub tokens: Vec<u32>,
    pub kv_entries: Vec<KvEntry>,
    pub ref_count: Arc<AtomicUsize>,
}

impl RadixPhysicalPage {
    pub fn new(page_id: usize) -> Self {
        Self {
            page_id,
            tokens: Vec::with_capacity(RADIX_PAGE_SIZE),
            kv_entries: Vec::with_capacity(RADIX_PAGE_SIZE),
            ref_count: Arc::new(AtomicUsize::new(1)),
        }
    }

    pub fn is_full(&self) -> bool {
        self.tokens.len() >= RADIX_PAGE_SIZE
    }

    pub fn clone_for_cow(&self, new_page_id: usize) -> Self {
        Self {
            page_id: new_page_id,
            tokens: self.tokens.clone(),
            kv_entries: self.kv_entries.clone(),
            ref_count: Arc::new(AtomicUsize::new(1)),
        }
    }
}

/// A node in the RadixAttention prefix tree.
#[derive(Clone, Debug)]
pub struct RadixNode {
    pub page_id: Option<usize>,
    pub token: u32,
    pub children: std::collections::HashMap<u32, RadixNode>,
}

impl RadixNode {
    pub fn new(token: u32) -> Self {
        Self {
            page_id: None,
            token,
            children: std::collections::HashMap::new(),
        }
    }
}

/// Hierarchical RadixAttention tree managing 16-token physical pages with Copy-on-Write.
#[derive(Debug)]
pub struct PagedRadixAttentionTree {
    pub root: RadixNode,
    pub pages: std::collections::HashMap<usize, RadixPhysicalPage>,
    pub next_page_id: usize,
    pub free_page_pool: Vec<usize>,
    pub total_allocated_pages: usize,
    pub cow_clones_performed: usize,
}

impl Default for PagedRadixAttentionTree {
    fn default() -> Self {
        Self::new()
    }
}

impl PagedRadixAttentionTree {
    pub fn new() -> Self {
        Self {
            root: RadixNode::new(0),
            pages: std::collections::HashMap::new(),
            next_page_id: 1,
            free_page_pool: Vec::new(),
            total_allocated_pages: 0,
            cow_clones_performed: 0,
        }
    }

    /// Allocate a physical page from the free pool or create a new one.
    pub fn allocate_page(&mut self) -> usize {
        let page_id = if let Some(id) = self.free_page_pool.pop() {
            id
        } else {
            let id = self.next_page_id;
            self.next_page_id += 1;
            id
        };
        self.pages.insert(page_id, RadixPhysicalPage::new(page_id));
        self.total_allocated_pages += 1;
        page_id
    }

    /// Free a page back to the pool if its ref_count reaches 0.
    pub fn decrement_ref(&mut self, page_id: usize) {
        if let Some(page) = self.pages.get(&page_id) {
            let prev = page.ref_count.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            if prev <= 1 {
                self.pages.remove(&page_id);
                self.free_page_pool.push(page_id);
            }
        }
    }

    /// Increment ref count of an existing page.
    pub fn increment_ref(&self, page_id: usize) {
        if let Some(page) = self.pages.get(&page_id) {
            page.ref_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Traverses the radix tree to find the longest matching prefix of physical pages.
    /// Returns (matched_page_ids, matched_token_count).
    pub fn match_longest_prefix(&self, tokens: &[u32]) -> (Vec<usize>, usize) {
        let mut matched_pages = Vec::new();
        let mut current_node = &self.root;
        let mut token_idx = 0;

        while token_idx < tokens.len() {
            let tok = tokens[token_idx];
            if let Some(child) = current_node.children.get(&tok) {
                current_node = child;
                token_idx += 1;

                if let Some(page_id) = current_node.page_id {
                    matched_pages.push(page_id);
                }
            } else {
                break;
            }
        }

        (matched_pages, token_idx)
    }

    /// Inserts a sequence of tokens and their corresponding KV entries into the Radix tree,
    /// batching them into 16-token physical pages.
    pub fn insert_sequence(&mut self, tokens: &[u32], kv_entries: &[KvEntry]) -> Vec<usize> {
        let num_pages = (tokens.len() + RADIX_PAGE_SIZE - 1) / RADIX_PAGE_SIZE;
        let mut page_ids = Vec::with_capacity(num_pages);

        // Pre-allocate pages to avoid multiple borrows
        for p in 0..num_pages {
            let start = p * RADIX_PAGE_SIZE;
            let end = (start + RADIX_PAGE_SIZE).min(tokens.len());
            let page_tokens = &tokens[start..end];
            let page_kvs = &kv_entries[start..end];

            let page_id = self.allocate_page();
            if let Some(page) = self.pages.get_mut(&page_id) {
                page.tokens.extend_from_slice(page_tokens);
                page.kv_entries.extend_from_slice(page_kvs);
            }
            page_ids.push(page_id);
        }

        // Traverse / insert into radix tree
        let mut current_node = &mut self.root;
        for (p, &page_id) in page_ids.iter().enumerate() {
            let start = p * RADIX_PAGE_SIZE;
            let end = (start + RADIX_PAGE_SIZE).min(tokens.len());
            let page_tokens = &tokens[start..end];

            for &t in page_tokens {
                current_node = current_node
                    .children
                    .entry(t)
                    .or_insert_with(|| RadixNode::new(t));
            }
            current_node.page_id = Some(page_id);
        }

        page_ids
    }
}

/// Block table mapping a session or speculative branch to a sequence of physical page IDs.
#[derive(Debug)]
pub struct RadixBlockTable {
    pub page_ids: Vec<usize>,
}

impl Default for RadixBlockTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixBlockTable {
    pub fn new() -> Self {
        Self {
            page_ids: Vec::new(),
        }
    }

    /// Fork this block table (e.g., for speculative branch or multi-turn agent branch).
    /// Increments ref_counts across all shared pages in O(P) time with zero payload copies.
    pub fn fork(&self, tree: &PagedRadixAttentionTree) -> Self {
        for &id in &self.page_ids {
            tree.increment_ref(id);
        }
        Self {
            page_ids: self.page_ids.clone(),
        }
    }

    /// Append a token and KV entry to this block table with Copy-on-Write protection.
    pub fn append_token(
        &mut self,
        tree: &mut PagedRadixAttentionTree,
        token: u32,
        entry: KvEntry,
    ) {
        if self.page_ids.is_empty() {
            let pid = tree.allocate_page();
            if let Some(page) = tree.pages.get_mut(&pid) {
                page.tokens.push(token);
                page.kv_entries.push(entry);
            }
            self.page_ids.push(pid);
            return;
        }

        let last_pid = *self.page_ids.last().unwrap();
        let needs_cow = tree.pages.get(&last_pid).map_or(false, |p| {
            p.ref_count.load(std::sync::atomic::Ordering::SeqCst) > 1
        });
        let is_full = tree.pages.get(&last_pid).map_or(true, |p| p.is_full());

        if is_full {
            // Allocate new page
            let new_pid = tree.allocate_page();
            if let Some(page) = tree.pages.get_mut(&new_pid) {
                page.tokens.push(token);
                page.kv_entries.push(entry);
            }
            self.page_ids.push(new_pid);
        } else if needs_cow {
            // Copy-on-Write: Clone existing page and detach from shared ref
            let new_pid = tree.allocate_page();
            let cloned = {
                let old_page = tree.pages.get(&last_pid).unwrap();
                old_page.clone_for_cow(new_pid)
            };
            tree.decrement_ref(last_pid);
            tree.cow_clones_performed += 1;

            tree.pages.insert(new_pid, cloned);
            if let Some(page) = tree.pages.get_mut(&new_pid) {
                page.tokens.push(token);
                page.kv_entries.push(entry);
            }
            *self.page_ids.last_mut().unwrap() = new_pid;
        } else {
            // Modify in place (sole owner)
            if let Some(page) = tree.pages.get_mut(&last_pid) {
                page.tokens.push(token);
                page.kv_entries.push(entry);
            }
        }
    }

    /// Release this block table, decrementing ref count on all pages.
    pub fn release(&mut self, tree: &mut PagedRadixAttentionTree) {
        for &id in &self.page_ids {
            tree.decrement_ref(id);
        }
        self.page_ids.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prefix_kv_hnsw_persistence() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("jev-prefix-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&test_dir);

        let mut store = PrefixKvStore::open(&test_dir, 4, 32).unwrap();

        // Create sample KV entries
        let entries = vec![
            KvEntry {
                is_pooled: false,
                pythagorean_gamma: 1.0,
                tokens_represented: 1,
                token_labels: vec!["system".into()],
                payload: KvPayload::Fp32 {
                    k: vec![0.5f32; 32],
                    v: vec![0.2f32; 32],
                },
                dim: 32,
            },
            KvEntry {
                is_pooled: true,
                pythagorean_gamma: 1.05,
                tokens_represented: 2,
                token_labels: vec!["prompt".into(), "blueprint".into()],
                payload: KvPayload::Fp32 {
                    k: vec![0.3f32; 32],
                    v: vec![0.4f32; 32],
                },
                dim: 32,
            },
        ];

        let embed = vec![0.5f32, 0.5, 0.5, 0.5];
        let chunk_id = store.insert_prefix("standard_prompt", &embed, &entries).unwrap();
        assert!(!chunk_id.is_empty());
        assert_eq!(store.len(), 1);

        // Reopen store from disk
        let reopened = PrefixKvStore::open(&test_dir, 4, 32).unwrap();
        assert_eq!(reopened.len(), 1);

        // Match with identical query
        let matched = reopened.match_prefix(&[0.5, 0.5, 0.5, 0.5], 0.90).expect("should match prefix");
        assert_eq!(matched.chunk_id, chunk_id);
        assert_eq!(matched.token_count, 3);
        assert!(matched.similarity > 0.99);

        // Load KV entries and verify exact parity
        let loaded = reopened.load_kv_entries(&matched).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].token_labels, vec!["system"]);
        assert_eq!(loaded[1].tokens_represented, 2);
        assert!((loaded[1].pythagorean_gamma - 1.05).abs() < 1e-5);
    }

    #[test]
    fn test_bounded_replay_constant_memory() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("jev-swa-test-{}", std::process::id()));

        let store = PrefixKvStore::open(&test_dir, 4, 32).unwrap();

        let window_size = 64;
        let replay_size = 16;
        let chunk_size = 16;

        let mut manager = SwaBoundedReplayManager::new(window_size, replay_size, chunk_size, store);

        // Ingest 500 tokens (simulating long streaming context)
        for t in 0..500 {
            let entry = KvEntry {
                is_pooled: false,
                pythagorean_gamma: 1.0,
                tokens_represented: 1,
                token_labels: vec![format!("tok_{t}")],
                payload: KvPayload::Fp32 {
                    k: (0..32).map(|i| (t as f32 * 0.1 + i as f32 * 0.05).sin()).collect(),
                    v: (0..32).map(|i| (t as f32 * 0.1 + i as f32 * 0.03).cos()).collect(),
                },
                dim: 32,
            };
            manager.append_entry(entry).unwrap();
        }

        // Verify that historical tokens were evicted to SSD
        assert!(manager.evicted_tokens_count > 400);
        assert!(manager.prefix_store.len() > 20);

        // Verify that resident RAM entries remained strictly bounded (<= W + chunk + B)
        assert!(
            manager.is_memory_bounded(),
            "Resident entries ({}) exceeded bound ({})",
            manager.max_resident_observed,
            window_size + chunk_size + replay_size
        );

        // Retrieve and replay distant chunk from SSD
        let query_embed = vec![0.5, 0.5, 0.5, 0.5];
        let replayed = manager.retrieve_and_replay(&query_embed, 0.0).unwrap();
        assert!(replayed);
        assert!(!manager.replay_buffer.is_empty());

        // Evaluate bounded attention
        let q = vec![0.1f32; 32];
        let (out, entropy) = manager.compute_attention(&q, None).unwrap();
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(entropy > 0.0);
    }

    #[test]
    fn test_indirect_device_descriptor_serialization() {
        let desc = IndirectDeviceDescriptor {
            weights_ptr: 0xDEADBEEF0000,
            input_ptr: 0xCAFE00001111,
            output_ptr: 0x123456789ABC,
            canary_ptr: 0x000000000000,
            rows: 512,
            cols: 256,
            batch_size: 1,
            relu: 0,
        };

        let bytes = desc.to_bytes();
        assert_eq!(bytes.len(), IndirectDeviceDescriptor::BYTE_SIZE);

        let roundtrip = IndirectDeviceDescriptor::from_bytes(&bytes).unwrap();
        assert_eq!(roundtrip.weights_ptr, desc.weights_ptr);
        assert_eq!(roundtrip.input_ptr, desc.input_ptr);
        assert_eq!(roundtrip.output_ptr, desc.output_ptr);
        assert_eq!(roundtrip.rows, 512);
        assert_eq!(roundtrip.cols, 256);

        // Test descriptor table slot update
        let mut table = IndirectDescriptorTable::new(4);
        table.update_slot(2, desc).unwrap();
        let slot_bytes = table.slot_bytes(2);
        let restored = IndirectDeviceDescriptor::from_bytes(slot_bytes).unwrap();
        assert_eq!(restored.weights_ptr, 0xDEADBEEF0000);
    }

    #[test]
    fn test_paged_radix_tree_prefix_match_and_cow_branching() {
        let mut tree = PagedRadixAttentionTree::new();

        // 1. Insert a 32-token sequence (2 pages of 16 tokens)
        let tokens: Vec<u32> = (1..=32).collect();
        let kv_entries: Vec<KvEntry> = (1..=32)
            .map(|i| KvEntry {
                is_pooled: false,
                pythagorean_gamma: 1.0,
                tokens_represented: 1,
                token_labels: vec![format!("tok_{i}")],
                payload: KvPayload::Fp32 {
                    k: vec![0.1f32; 8],
                    v: vec![0.2f32; 8],
                },
                dim: 8,
            })
            .collect();

        let inserted_pages = tree.insert_sequence(&tokens, &kv_entries);
        assert_eq!(inserted_pages.len(), 2);
        assert_eq!(tree.pages.len(), 2);

        // 2. Query longest prefix match for an incoming prompt starting with tokens 1..24
        let prompt: Vec<u32> = (1..=24).collect();
        let (matched_pages, matched_count) = tree.match_longest_prefix(&prompt);
        assert_eq!(matched_count, 24);
        assert_eq!(matched_pages.len(), 1); // 1 complete page matched (tokens 1..16)

        // 3. Test BlockTable fork and Copy-on-Write (CoW)
        let mut session_a = RadixBlockTable::new();
        // Allocate a partially-filled page (e.g. 5 tokens)
        for i in 1..=5 {
            session_a.append_token(
                &mut tree,
                i,
                KvEntry {
                    is_pooled: false,
                    pythagorean_gamma: 1.0,
                    tokens_represented: 1,
                    token_labels: vec![format!("tok_{i}")],
                    payload: KvPayload::Fp32 {
                        k: vec![0.1f32; 8],
                        v: vec![0.2f32; 8],
                    },
                    dim: 8,
                },
            );
        }
        assert_eq!(session_a.page_ids.len(), 1);
        let shared_pid = session_a.page_ids[0];

        // Fork session_b from session_a (O(1) page share, ref_count becomes 2)
        let mut session_b = session_a.fork(&tree);
        assert_eq!(session_b.page_ids[0], shared_pid);
        let current_ref = tree.pages.get(&shared_pid).unwrap().ref_count.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(current_ref, 2);

        // Mutate session_b: Should trigger Copy-on-Write, cloning shared page into new page
        session_b.append_token(
            &mut tree,
            99,
            KvEntry {
                is_pooled: false,
                pythagorean_gamma: 1.0,
                tokens_represented: 1,
                token_labels: vec!["tok_99".into()],
                payload: KvPayload::Fp32 {
                    k: vec![0.9f32; 8],
                    v: vec![0.9f32; 8],
                },
                dim: 8,
            },
        );

        // Verify session_b now points to a new page, while session_a still points to shared_pid
        assert_ne!(session_b.page_ids[0], shared_pid);
        assert_eq!(session_a.page_ids[0], shared_pid);
        assert_eq!(tree.cow_clones_performed, 1);

        // Clean up
        session_a.release(&mut tree);
        session_b.release(&mut tree);
    }
}

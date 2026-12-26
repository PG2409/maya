use sri::gpu_runtime::TefqGpuRuntime;
use sri::tefq_store::{
    ExpertCatalogEntry, FourTierExpertStore, Tier, TierCaps, WeightDtype,
};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

const PACK_BYTES: usize = 4096;

fn make_synthetic_store_file(
    name: &str,
    num_experts: usize,
) -> (PathBuf, Vec<Vec<u8>>, Vec<Vec<ExpertCatalogEntry>>) {
    let dir = std::env::temp_dir().join("sri_tefq_store_tiering_tests");
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join(format!("{name}_{}.tefq", std::process::id()));

    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .expect("create synthetic tefq file");

    let mut packs = Vec::with_capacity(num_experts);
    let mut entries = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let mut pack = vec![0u8; PACK_BYTES];
        for (i, b) in pack.iter_mut().enumerate() {
            *b = ((e * 37 + i * 13 + 7) & 0xFF) as u8;
        }
        file.write_all(&pack).expect("write pack");
        packs.push(pack);

        entries.push(ExpertCatalogEntry {
            offset: (e * PACK_BYTES) as u64,
            size_bytes: PACK_BYTES,
            w1_offset: 0,
            w1_bytes: 1024,
            w1_dtype: WeightDtype::Q4K,
            w3_offset: 1024,
            w3_bytes: 1024,
            w3_dtype: WeightDtype::Q4K,
            w2_offset: 2048,
            w2_bytes: 2048,
            w2_dtype: WeightDtype::Q6K,
        });
    }
    file.flush().expect("flush synthetic file");
    (path, packs, vec![entries])
}

#[test]
fn test_exclusive_tiering_zero_redundant_cold_reads() {
    let num_experts = 16usize;
    let (path, _packs, catalog) = make_synthetic_store_file("exclusive_512", num_experts);
    let file = File::open(&path).expect("open synthetic tefq");

    let caps = TierCaps {
        hot_bytes: (8 * PACK_BYTES) as u64,
        warm_bytes: (8 * PACK_BYTES) as u64,
        stage_bytes: (64 * 1024) as u64,
    };
    let mut store = FourTierExpertStore::from_reader(catalog, caps, None, Some(file));

    let mut unique_touched = HashSet::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;

    for step in 0..512usize {
        // Mix sequential sweeps and pseudo-random jumps across all 16 experts.
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let eid = if step % 3 == 0 {
            step % num_experts
        } else {
            ((state >> 32) as usize) % num_experts
        };

        unique_touched.insert((0usize, eid));
        store
            .ensure_expert_hot(0, eid, None)
            .expect("ensure_expert_hot succeeds");

        assert!(store.contains_hot(0, eid));
        assert!(!store.contains_warm(0, eid));
        assert!(store.hot_used_bytes() <= caps.hot_bytes);
        assert!(store.warm_used_bytes() <= caps.warm_bytes);

        let hot_set: HashSet<(usize, usize)> = store.hot_keys().into_iter().collect();
        let warm_set: HashSet<(usize, usize)> = store.warm_keys().into_iter().collect();
        assert!(
            hot_set.is_disjoint(&warm_set),
            "EXCLUSIVE invariant violated at step {step}"
        );
    }

    let stats = store.stats();
    assert_eq!(
        stats.cold_reads,
        unique_touched.len() as u64,
        "Expected zero redundant cold reads across 512-step trace"
    );
    assert!(stats.warm_hits > 0, "Expected WARM hits under HOT<working_set");
    assert!(stats.d2h_demotions > 0, "Expected HOT->WARM demotions");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_demoted_pack_byte_equal_to_cold_pack() {
    let (path, packs, catalog) = make_synthetic_store_file("demote_eq", 4);

    // 1. CPU path
    {
        let file = File::open(&path).expect("open synthetic tefq");
        let caps = TierCaps {
            hot_bytes: (2 * PACK_BYTES) as u64,
            warm_bytes: (4 * PACK_BYTES) as u64,
            stage_bytes: (64 * 1024) as u64,
        };
        let mut store = FourTierExpertStore::from_reader(catalog.clone(), caps, None, Some(file));

        assert_eq!(store.ensure_expert_hot(0, 0, None).unwrap(), Tier::Cold);
        assert_eq!(store.ensure_expert_hot(0, 1, None).unwrap(), Tier::Cold);
        assert_eq!(store.ensure_expert_hot(0, 2, None).unwrap(), Tier::Cold);

        assert!(!store.contains_hot(0, 0));
        assert!(store.contains_warm(0, 0));
        assert!(store.stats().d2h_demotions >= 1);
        assert_eq!(
            store.warm_pack(0, 0).expect("expert 0 in WARM"),
            packs[0].as_slice()
        );
    }

    // 2. Optional GPU async D2H path (only if CUDA is available)
    if let Ok(rt) = TefqGpuRuntime::new() {
        let file = File::open(&path).expect("open synthetic tefq");
        let caps = TierCaps {
            hot_bytes: (2 * PACK_BYTES) as u64,
            warm_bytes: (4 * PACK_BYTES) as u64,
            stage_bytes: (64 * 1024) as u64,
        };
        let mut store = FourTierExpertStore::from_reader(catalog, caps, None, Some(file));

        assert_eq!(store.ensure_expert_hot(0, 0, Some(&rt)).unwrap(), Tier::Cold);
        assert_eq!(store.ensure_expert_hot(0, 1, Some(&rt)).unwrap(), Tier::Cold);
        assert_eq!(store.ensure_expert_hot(0, 2, Some(&rt)).unwrap(), Tier::Cold);

        assert!(!store.contains_hot(0, 0));
        assert!(store.contains_warm(0, 0));
        assert!(store.stats().h2d_bytes >= (3 * PACK_BYTES) as u64);
        assert!(store.stats().d2h_demotions >= 1);
        assert_eq!(
            store.warm_pack(0, 0).expect("GPU-demoted expert 0 in WARM"),
            packs[0].as_slice()
        );
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ologn_lru_eviction_order() {
    let (path, _packs, catalog) = make_synthetic_store_file("lru_order", 6);
    let file = File::open(&path).expect("open synthetic tefq");
    let caps = TierCaps {
        hot_bytes: (3 * PACK_BYTES) as u64,
        warm_bytes: (8 * PACK_BYTES) as u64,
        stage_bytes: (64 * 1024) as u64,
    };
    let mut store = FourTierExpertStore::from_reader(catalog, caps, None, Some(file));

    store.ensure_expert_hot(0, 0, None).unwrap();
    store.ensure_expert_hot(0, 1, None).unwrap();
    store.ensure_expert_hot(0, 2, None).unwrap();

    // Touch 0 so 1 becomes the oldest in HOT.
    assert_eq!(store.ensure_expert_hot(0, 0, None).unwrap(), Tier::Hot);

    // Loading 3 must evict 1 (not 0).
    store.ensure_expert_hot(0, 3, None).unwrap();
    assert!(!store.contains_hot(0, 1));
    assert!(store.contains_warm(0, 1));
    assert!(store.contains_hot(0, 0));
    assert!(store.contains_hot(0, 2));
    assert!(store.contains_hot(0, 3));

    // Touch 2 so 0 becomes the oldest in HOT.
    assert_eq!(store.ensure_expert_hot(0, 2, None).unwrap(), Tier::Hot);

    // Loading 4 must evict 0 (not 2).
    store.ensure_expert_hot(0, 4, None).unwrap();
    assert!(!store.contains_hot(0, 0));
    assert!(store.contains_warm(0, 0));
    assert!(store.contains_hot(0, 2));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_shrink_to_evicts_lowest_priority_first() {
    let (path, _packs, catalog) = make_synthetic_store_file("shrink_to", 6);
    let file = File::open(&path).expect("open synthetic tefq");
    let caps = TierCaps {
        hot_bytes: (4 * PACK_BYTES) as u64,
        warm_bytes: (4 * PACK_BYTES) as u64,
        stage_bytes: (64 * 1024) as u64,
    };
    let mut store = FourTierExpertStore::from_reader(catalog, caps, None, Some(file));

    // Populate HOT with 0, 1, 2, 3, then touch 0 -> LRU order: 1, 2, 3, 0.
    for e in 0..4 {
        store.ensure_expert_hot(0, e, None).unwrap();
    }
    assert_eq!(store.ensure_expert_hot(0, 0, None).unwrap(), Tier::Hot);

    // Load 4 and 5 -> 1 and 2 demote to WARM (WARM LRU: 1, 2; HOT LRU: 3, 0, 4, 5).
    store.ensure_expert_hot(0, 4, None).unwrap();
    store.ensure_expert_hot(0, 5, None).unwrap();

    let smaller = TierCaps {
        hot_bytes: (2 * PACK_BYTES) as u64,
        warm_bytes: (2 * PACK_BYTES) as u64,
        stage_bytes: (64 * 1024) as u64,
    };
    store.shrink_to(smaller, None).expect("shrink_to succeeds");

    assert!(store.hot_used_bytes() <= smaller.hot_bytes);
    assert!(store.warm_used_bytes() <= smaller.warm_bytes);

    // HOT retains newest 2: {4, 5}; 3 and 0 demoted into WARM, evicting 1 and 2.
    assert!(store.contains_hot(0, 4));
    assert!(store.contains_hot(0, 5));
    assert!(store.contains_warm(0, 3));
    assert!(store.contains_warm(0, 0));
    assert!(!store.contains_hot(0, 1) && !store.contains_warm(0, 1));
    assert!(!store.contains_hot(0, 2) && !store.contains_warm(0, 2));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_mixed_size_gpu_pool_reuse_preserves_demoted_size() {
    let Ok(rt) = TefqGpuRuntime::new() else {
        return;
    };
    let dir = std::env::temp_dir().join("sri_tefq_store_tiering_tests");
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join(format!("mixed_gpu_pool_{}.tefq", std::process::id()));

    let big_len = 8192usize;
    let small_len = 4096usize;
    let big_pack: Vec<u8> = (0..big_len).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
    let small_pack: Vec<u8> = (0..small_len).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("create mixed tefq");
        f.write_all(&big_pack).expect("write big");
        f.write_all(&small_pack).expect("write small");
        f.flush().expect("flush");
    }

    let catalog = vec![vec![
        ExpertCatalogEntry {
            offset: 0,
            size_bytes: big_len,
            w1_offset: 0,
            w1_bytes: 2048,
            w1_dtype: WeightDtype::Q4K,
            w3_offset: 2048,
            w3_bytes: 2048,
            w3_dtype: WeightDtype::Q4K,
            w2_offset: 4096,
            w2_bytes: 4096,
            w2_dtype: WeightDtype::Q6K,
        },
        ExpertCatalogEntry {
            offset: big_len as u64,
            size_bytes: small_len,
            w1_offset: 0,
            w1_bytes: 1024,
            w1_dtype: WeightDtype::Q4K,
            w3_offset: 1024,
            w3_bytes: 1024,
            w3_dtype: WeightDtype::Q4K,
            w2_offset: 2048,
            w2_bytes: 2048,
            w2_dtype: WeightDtype::Q4K,
        },
        ExpertCatalogEntry {
            offset: 0,
            size_bytes: big_len,
            w1_offset: 0,
            w1_bytes: 2048,
            w1_dtype: WeightDtype::Q4K,
            w3_offset: 2048,
            w3_bytes: 2048,
            w3_dtype: WeightDtype::Q4K,
            w2_offset: 4096,
            w2_bytes: 4096,
            w2_dtype: WeightDtype::Q6K,
        },
    ]];
    let caps = TierCaps {
        hot_bytes: big_len as u64,
        warm_bytes: (big_len * 2) as u64,
        stage_bytes: 65536,
    };
    let file = File::open(&path).expect("open mixed tefq");
    let mut store = FourTierExpertStore::from_reader(catalog, caps, None, Some(file));

    // Load big (0) -> evict big (0) into gpu_free_pool when loading small (1)
    store.ensure_expert_hot(0, 0, Some(&rt)).unwrap();
    store.ensure_expert_hot(0, 1, Some(&rt)).unwrap();
    assert_eq!(store.hot_used_bytes(), small_len as u64);

    // Load (2) -> evicts small (1) which had reused the big_len CudaSlice;
    // demoted WARM pack must retain exact small_len, not big_len!
    store.ensure_expert_hot(0, 2, Some(&rt)).unwrap();
    let demoted = store.warm_pack(0, 1).expect("small pack demoted to WARM");
    assert_eq!(demoted.len(), small_len);
    assert_eq!(demoted, small_pack.as_slice());
    assert_eq!(store.warm_used_bytes(), (big_len + small_len) as u64);

    let _ = std::fs::remove_file(&path);
}

#[cfg(windows)]
#[test]
fn test_reading_ahead_gives_the_same_packs_as_reading_directly() {
    let (path, packs, catalog) = make_synthetic_store_file("ahead", 24);
    let caps = TierCaps { hot_bytes: (4 * PACK_BYTES) as u64, warm_bytes: (6 * PACK_BYTES) as u64, stage_bytes: 128 * 1024 };
    let ring = sri::tefq_store::ColdIoRingReader::open(&path, 128 * 1024).expect("open the disk ring");
    let mut store = FourTierExpertStore::from_reader(catalog, caps, Some(ring), None);
    let whole = |s: &FourTierExpertStore, e: usize| s.warm_pack(0, e).is_some_and(|p| p == packs[e]);

    store.prefetch_to_warm(0, &[0, 1, 2]).unwrap();
    assert!(!store.contains_warm(0, 0), "nothing is used before it has arrived");
    store.finish_prefetch().unwrap();
    assert!([0, 1, 2].iter().all(|&e| whole(&store, e)));

    // Another read while one is under way must not mix the two up.
    store.prefetch_to_warm(0, &[3, 4]).unwrap();
    store.stage_cold_experts_to_warm_batch(0, &[5]).unwrap();
    assert!([3, 4, 5].iter().all(|&e| whole(&store, e)));
    store.prefetch_to_warm(0, &[6, 7]).unwrap();
    assert_eq!(store.ensure_expert_hot(0, 8, None).unwrap(), Tier::Cold);
    assert!([6, 7].iter().all(|&e| whole(&store, e)));
    // The very pack that is being fetched is asked for directly: it ends up in one place only.
    store.prefetch_to_warm(0, &[9]).unwrap();
    store.ensure_expert_hot(0, 9, None).unwrap();
    assert!(store.contains_hot(0, 9) && !store.contains_warm(0, 9));
    assert!(store.warm_used_bytes() <= caps.warm_bytes && store.hot_used_bytes() <= caps.hot_bytes);
    // Left unfinished: closing waits for it.
    store.prefetch_to_warm(0, &[10, 11]).unwrap();
    drop(store);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_the_experts_used_most_before_are_ready_at_the_start() {
    let (path, _, catalog) = make_synthetic_store_file("preload", 6);
    let caps = TierCaps { hot_bytes: (2 * PACK_BYTES) as u64, warm_bytes: (2 * PACK_BYTES) as u64, stage_bytes: 64 * 1024 };
    let open = || FourTierExpertStore::from_reader(catalog.clone(), caps, None, Some(File::open(&path).expect("open synthetic tefq")));

    let mut store = open();
    store.preload(vec![vec![5, 0, 9, 1, 8, 3]], None).unwrap();
    assert_eq!(store.hot_keys().into_iter().collect::<HashSet<_>>(), HashSet::from([(0, 2), (0, 4)]));
    assert_eq!(store.warm_keys().into_iter().collect::<HashSet<_>>(), HashSet::from([(0, 0), (0, 5)]));
    store.prepare_expert_for_gpu(0, 2, None).unwrap();
    assert_eq!(store.uses(), [vec![2, 0, 5, 0, 4, 1]], "old habits fade, new uses count");

    let mut store = open();
    store.preload(vec![vec![5, 0]], None).unwrap();
    assert!(store.hot_keys().is_empty(), "the counts of another model are ignored");
    let _ = std::fs::remove_file(&path);
}

/// A card that is busy while the store evicts and refills must never hand a kernel another expert's bytes.
#[test]
fn test_evicting_and_refilling_while_kernels_run_keeps_every_expert_whole() {
    let Ok(rt) = TefqGpuRuntime::new() else {
        assert!(std::env::var_os("SRI_REQUIRE_GPU").is_none(), "no graphics card");
        return;
    };
    const EXPERTS: usize = 6;
    let dir = std::env::temp_dir().join("sri_tefq_store_tiering_tests");
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join(format!("race_{}.tefq", std::process::id()));
    // Each pack starts with one Q8_0 row (scale 1, 32 weights of e + 1), so a kernel's result tells which expert it read.
    let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(&path).expect("create");
    let mut catalog = Vec::new();
    for e in 0..EXPERTS {
        let mut pack: Vec<u8> = (0..PACK_BYTES).map(|i| ((e * 41 + i * 7) & 0xFF) as u8).collect();
        pack[0] = 0x00;
        pack[1] = 0x3C;
        pack[2..34].fill(e as u8 + 1);
        file.write_all(&pack).expect("write");
        catalog.push(ExpertCatalogEntry {
            offset: (e * PACK_BYTES) as u64,
            size_bytes: PACK_BYTES,
            w1_offset: 0,
            w1_bytes: 1024,
            w1_dtype: WeightDtype::Q4K,
            w3_offset: 1024,
            w3_bytes: 1024,
            w3_dtype: WeightDtype::Q4K,
            w2_offset: 2048,
            w2_bytes: 2048,
            w2_dtype: WeightDtype::Q6K,
        });
    }
    file.flush().expect("flush");
    let caps = TierCaps { hot_bytes: (2 * PACK_BYTES) as u64, warm_bytes: (2 * PACK_BYTES) as u64, stage_bytes: 64 * 1024 };
    let mut store = FourTierExpertStore::from_reader(vec![catalog], caps, None, Some(File::open(&path).expect("open")));

    let n = 32 * 1024 * 1024;
    let (mut a, b) = (rt.alloc_f32(n).expect("alloc"), rt.alloc_f32(n).expect("alloc"));
    let ones = rt.upload_f32(&[1.0; 32]).expect("upload");
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let (mut outs, mut want) = (Vec::new(), Vec::new());
    for _ in 0..200 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let e = ((state >> 33) as usize) % EXPERTS;
        // A long kernel is queued first, so a missing wait shows up as the next expert's numbers.
        for _ in 0..40 {
            rt.axpy_f32_inplace(&mut a, &b, 0.0, b.len()).expect("busy");
        }
        store.ensure_expert_hot(0, e, Some(&rt)).expect("hot");
        let Some(sri::tefq_store::CachedExpert::Gpu { pack, .. }) = store.hot_expert(0, e) else { panic!("expert {e} is not on the card") };
        let mut out = rt.alloc_f32(1).expect("alloc");
        rt.matvec_q8_0_ggml_into(pack.slice(0..34), &ones, &mut out, 1, 32).expect("matvec");
        outs.push(out);
        want.push(32.0 * (e as f32 + 1.0));
    }
    for (i, (out, want)) in outs.iter().zip(&want).enumerate() {
        assert_eq!(rt.download_f32(out).expect("download"), vec![*want], "round {i}: a kernel read bytes of another expert");
    }
    let _ = std::fs::remove_file(&path);
}

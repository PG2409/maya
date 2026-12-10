//! Stage 3 Concurrency, Barrier Oversubscription & Allocation Safety Stress Tests.
//!
//! Covers:
//! - `LockFreeTelemetryBus` monotonic ordering under concurrent publishers & readers
//! - `jev_hal::SpinBarrier` oversubscribed thread stress (`>= 2x` logical cores, watchdog timeout)
//! - `jev_hal::SpinBarrier` worker-panic poison/recovery (never deadlocks waiter)
//! - Deterministic `avx2_dot_rows_checked` parallel pool reduction
//! - `AlignedPageBuffer::try_new(usize::MAX)` overflow guard & `new(0)` semantics

use jev_hal::phase0_bench::avx2_dot_rows_checked;
use jev_hal::{
    AlignedPageBuffer, LockFreeTelemetryBus, QuantKind, SpinBarrier, TelemetryBus, TelemetrySample,
    STORAGE_PAGE_ALIGN,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

#[test]
fn test_lockfree_telemetry_bus_monotonic_concurrent_publish() {
    let bus = Arc::new(LockFreeTelemetryBus::new(TelemetrySample::default()));
    let writers = 8usize;
    let writes_per_writer = 2_000usize;
    let done = Arc::new(AtomicBool::new(false));

    let mut reader_handles = Vec::new();
    for _ in 0..4 {
        let b = Arc::clone(&bus);
        let d = Arc::clone(&done);
        reader_handles.push(std::thread::spawn(move || {
            let mut last_seq = 0u64;
            while !d.load(Ordering::Acquire) {
                let snap = b.snapshot();
                assert!(
                    snap.seq >= last_seq,
                    "LockFreeTelemetryBus non-monotonic snapshot: saw seq {} after {}",
                    snap.seq,
                    last_seq
                );
                last_seq = snap.seq;
                std::hint::spin_loop();
            }
        }));
    }

    let mut writer_handles = Vec::new();
    for w in 0..writers {
        let b = Arc::clone(&bus);
        writer_handles.push(std::thread::spawn(move || {
            for i in 0..writes_per_writer {
                b.publish(TelemetrySample {
                    timestamp_ms: (w * writes_per_writer + i) as u64,
                    ..Default::default()
                });
            }
        }));
    }

    for h in writer_handles {
        h.join().expect("writer thread panicked");
    }
    done.store(true, Ordering::Release);
    for h in reader_handles {
        h.join().expect("reader thread panicked");
    }

    let final_seq = bus.seq();
    let final_snap = bus.snapshot();
    assert_eq!(final_seq, (writers * writes_per_writer) as u64);
    assert_eq!(
        final_snap.seq, final_seq,
        "quiescent snapshot seq ({}) lagged behind bus.seq() ({}) due to publish race",
        final_snap.seq, final_seq
    );
}

#[test]
fn test_aligned_page_buffer_checked_bounds() {
    assert!(
        AlignedPageBuffer::try_new(usize::MAX).is_err(),
        "try_new(usize::MAX) must return Err instead of overflowing"
    );
    assert!(
        AlignedPageBuffer::try_new(usize::MAX - STORAGE_PAGE_ALIGN + 2).is_err(),
        "try_new near usize::MAX must return Err"
    );

    let zero_buf = AlignedPageBuffer::try_new(0).expect("try_new(0) succeeds");
    assert_eq!(zero_buf.as_ptr() as usize % STORAGE_PAGE_ALIGN, 0);
}

#[test]
fn test_spin_barrier_oversubscribed_deterministic_avx2_pool() {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let workers = (logical_cores * 2).max(16);
    let rounds = 300usize;

    let rows = workers * 2;
    let blocks_per_row = 4usize; // cols = 1024
    let mut weights = vec![0u8; rows * blocks_per_row * 144];
    for (idx, b) in weights.iter_mut().enumerate() {
        *b = ((idx * 17 + 3) & 0xFF) as u8;
    }
    let mut x = vec![0.0f32; blocks_per_row * 256];
    for (idx, v) in x.iter_mut().enumerate() {
        *v = if idx % 2 == 0 { 0.125 } else { -0.0625 };
    }

    let weights = Arc::new(weights);
    let x = Arc::new(x);

    let run_once = || -> f32 {
        let start_b = Arc::new(SpinBarrier::new(workers + 1));
        let end_b = Arc::new(SpinBarrier::new(workers + 1));
        let (tx, rx) = mpsc::channel();

        let sb_main = Arc::clone(&start_b);
        let eb_main = Arc::clone(&end_b);
        let w_ref = Arc::clone(&weights);
        let x_ref = Arc::clone(&x);

        let driver = std::thread::spawn(move || {
            let mut handles = Vec::with_capacity(workers);
            for t in 0..workers {
                let sb = Arc::clone(&sb_main);
                let eb = Arc::clone(&eb_main);
                let w = Arc::clone(&w_ref);
                let xv = Arc::clone(&x_ref);
                let start_r = t * 2;
                let end_r = start_r + 2;
                handles.push(std::thread::spawn(move || {
                    let mut s1 = false;
                    let mut s2 = false;
                    let mut acc = 0.0f32;
                    for _ in 0..rounds {
                        sb.wait(&mut s1);
                        acc += avx2_dot_rows_checked(
                            &w,
                            &xv,
                            start_r,
                            end_r,
                            blocks_per_row,
                            144,
                            QuantKind::Q4_K,
                        );
                        eb.wait(&mut s2);
                    }
                    acc
                }));
            }

            let mut s1 = false;
            let mut s2 = false;
            for _ in 0..rounds {
                sb_main.wait(&mut s1);
                eb_main.wait(&mut s2);
            }

            let mut total = 0.0f32;
            for h in handles {
                total += h.join().expect("worker panicked");
            }
            let _ = tx.send(total);
        });

        let started = Instant::now();
        let total = rx
            .recv_timeout(Duration::from_secs(10))
            .unwrap_or_else(|_| {
                panic!(
                    "SpinBarrier oversubscribed ({workers} threads x {rounds} rounds) starved/deadlocked after {:?}",
                    started.elapsed()
                )
            });
        driver.join().expect("driver join");
        total
    };

    let sum_a = run_once();
    let sum_b = run_once();
    assert!(sum_a.is_finite());
    assert_eq!(
        sum_a.to_bits(),
        sum_b.to_bits(),
        "oversubscribed SpinBarrier + AVX2 pool output was non-deterministic: {sum_a} vs {sum_b}"
    );
}

#[test]
fn test_spin_barrier_worker_panic_does_not_deadlock() {
    let barrier = Arc::new(SpinBarrier::new(3));
    let (tx, rx) = mpsc::channel();

    let b1 = Arc::clone(&barrier);
    let w1 = std::thread::spawn(move || {
        let mut s = false;
        let _ = b1.wait(&mut s);
        panic!("simulated worker panic between barriers");
    });

    let b2 = Arc::clone(&barrier);
    let w2 = std::thread::spawn(move || {
        let mut s = false;
        let _ = b2.wait(&mut s);
        // Second round must abort/poison instead of spinning forever after w1 poisoned/dropped
        b2.wait(&mut s)
    });

    let b_main = Arc::clone(&barrier);
    std::thread::spawn(move || {
        let mut s = false;
        let _ = b_main.wait(&mut s);
        let _ = w1.join();
        b_main.poison();
        let r2 = w2.join();
        let _ = tx.send(r2.is_ok());
    });

    let finished = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("DEADLOCK: SpinBarrier hung after worker panic");
    assert!(finished, "survivor thread should exit cleanly after barrier poison");
}

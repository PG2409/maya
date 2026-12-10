//! Stage 3 Adversarial Direct I/O & Windows IoRing Safety Tests (`crates/jev-hal`).
//!
//! Uses ONLY currently public `jev_hal` APIs so this suite compiles and executes
//! immediately in Stage 3, exposing Win32 Error 87, alignment, OOB, queue-depth,
//! `INFINITE` deadlock, and handle-leak defects.

#![cfg(target_os = "windows")]

use core::ffi::c_void;
use jev_hal::windows_hal::{query_ioring_capabilities, WindowsIoRingStorage};
use jev_hal::{AlignedPageBuffer, IoReadRequest, PinnedBufferSlice, StorageBackend};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessHandleCount(hProcess: *mut c_void, pdwHandleCount: *mut u32) -> i32;
}

fn current_handle_count() -> u32 {
    let mut count = 0u32;
    let ok = unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut count) };
    assert_ne!(ok, 0, "GetProcessHandleCount failed");
    count
}

fn make_temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jev_ioring_adv_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write temp file");
    path
}

#[test]
fn test_ioring_rejects_unaligned_and_null_buffers() {
    let storage = WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds");
    let mut aligned = AlignedPageBuffer::new(8192);

    // 1. Unaligned buffer pointer (+ 1)
    let unaligned_ptr = unsafe { aligned.as_mut_ptr().add(1) };
    let res_ptr = storage.register_buffers_batch(&[unsafe {
        PinnedBufferSlice::from_raw_parts(unaligned_ptr, 4096)
    }]);
    assert!(
        res_ptr.is_err(),
        "register_buffers_batch must reject unaligned ptr + 1"
    );

    // 2. Null buffer pointer with aligned length
    let res_null = storage.register_buffers_batch(&[unsafe {
        PinnedBufferSlice::from_raw_parts(std::ptr::null_mut(), 4096)
    }]);
    assert!(
        res_null.is_err(),
        "register_buffers_batch must reject null buffer pointer"
    );

    // 3. Unaligned / zero buffer lengths
    for bad_len in [512usize, 4095, 4097, 0] {
        let res_len = storage.register_buffers_batch(&[unsafe {
            PinnedBufferSlice::from_raw_parts(aligned.as_mut_ptr(), bad_len)
        }]);
        assert!(
            res_len.is_err(),
            "register_buffers_batch must reject bad_len={bad_len}"
        );
    }
}

#[test]
fn test_ioring_rejects_unaligned_offsets_and_zero_len() {
    let path = make_temp_file("aligned_16k.bin", &vec![0xABu8; 16384]);
    let storage = WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds");
    let files = storage
        .register_files_batch(&[path.as_path()])
        .expect("register file");

    let mut buf = AlignedPageBuffer::new(4096);
    let bufs = storage
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
        .expect("register buffer");

    let fh = files[0];
    let bid = bufs[0];

    // Unaligned file_offset (1, 4095)
    for bad_file_off in [1u64, 4095] {
        let res = storage.submit_batch(&[IoReadRequest {
            file: fh,
            file_offset: bad_file_off,
            dst_buf: bid,
            dst_offset: 0,
            len: 4096,
            user_tag: 1,
        }]);
        assert!(
            res.is_err(),
            "submit_batch must reject unaligned file_offset={bad_file_off}"
        );
    }

    // Unaligned dst_offset (1, 2048)
    for bad_dst_off in [1u32, 2048] {
        let res = storage.submit_batch(&[IoReadRequest {
            file: fh,
            file_offset: 0,
            dst_buf: bid,
            dst_offset: bad_dst_off,
            len: 4096,
            user_tag: 2,
        }]);
        assert!(
            res.is_err(),
            "submit_batch must reject unaligned dst_offset={bad_dst_off}"
        );
    }

    // Tail / sub-page lengths (512, 4095)
    for bad_len in [512u32, 4095] {
        let res = storage.submit_batch(&[IoReadRequest {
            file: fh,
            file_offset: 0,
            dst_buf: bid,
            dst_offset: 0,
            len: bad_len,
            user_tag: 3,
        }]);
        assert!(
            res.is_err(),
            "submit_batch must reject sub-page/unaligned len={bad_len}"
        );
    }

    // Empty read (len == 0) must be rejected cleanly
    let res_zero = storage.submit_batch(&[IoReadRequest {
        file: fh,
        file_offset: 0,
        dst_buf: bid,
        dst_offset: 0,
        len: 0,
        user_tag: 4,
    }]);
    assert!(
        res_zero.is_err(),
        "submit_batch must reject zero-length IoReadRequest (len == 0)"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_rejects_oob_dst_offset() {
    let path = make_temp_file("oob_16k.bin", &vec![0xCDu8; 16384]);
    let storage = WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds");
    let files = storage
        .register_files_batch(&[path.as_path()])
        .expect("register file");

    let mut buf = AlignedPageBuffer::new(4096);
    let bufs = storage
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
        .expect("register buffer");

    let fh = files[0];
    let bid = bufs[0];

    // Out-of-bounds dst_offset + len > buf.len (including u32 overflow)
    for (dst_off, len) in [(4096u32, 4096u32), (u32::MAX - 4095, 4096u32)] {
        let res_oob = storage.submit_batch(&[IoReadRequest {
            file: fh,
            file_offset: 0,
            dst_buf: bid,
            dst_offset: dst_off,
            len,
            user_tag: 5,
        }]);
        assert!(
            res_oob.is_err(),
            "submit_batch must reject OOB dst_offset={dst_off} len={len} > buf.len={}",
            buf.len()
        );
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_empty_batch_and_tail_read_past_eof() {
    // 5000-byte file: sector 0 = [0..4096], tail sector = [4096..5000] (904 bytes)
    let mut file_bytes = vec![0u8; 5000];
    for (i, b) in file_bytes.iter_mut().enumerate() {
        *b = ((i * 13 + 7) & 0xFF) as u8;
    }
    let path = make_temp_file("tail_5000b.bin", &file_bytes);

    let storage = Arc::new(WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds"));
    let files = storage
        .register_files_batch(&[path.as_path()])
        .expect("register file");
    let mut dst = AlignedPageBuffer::new(8192);
    dst.fill(0xCC);
    let bufs = storage
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut dst)])
        .expect("register buffer");

    // Empty batch wrapped in timeout so it can never hang
    {
        let st = Arc::clone(&storage);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(st.submit_batch(&[]));
        });
        let empty_res = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("submit_batch(&[]) hung past 2s timeout");
        assert_eq!(empty_res.expect("empty batch should return Ok(0)"), 0);
    }

    // Reading [4096..8192] past EOF on a 5000B file must complete cleanly (with timeout guard)
    storage
        .submit_batch(&[IoReadRequest {
            file: files[0],
            file_offset: 4096,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: 0xBEEF,
        }])
        .expect("aligned tail read past EOF submission");

    let tags = {
        let st = Arc::clone(&storage);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut local_tags = Vec::new();
            let res = st.poll_completions(&mut local_tags, 1);
            let _ = tx.send((res, local_tags));
        });
        let (res, polled) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("poll_completions on EOF tail read hung past 2s");
        res.expect("poll_completions failed");
        polled
    };

    assert_eq!(tags.len(), 1);
    assert_eq!(tags[0].0, 0xBEEF);
    // Win32 S_OK (0) or ERROR_HANDLE_EOF (0x80070026 as i32)
    const HRESULT_EOF: i32 = 0x8007_0026u32 as i32;
    assert!(
        tags[0].1 == 0 || tags[0].1 == HRESULT_EOF,
        "unexpected CQE HRESULT for tail read past EOF: 0x{:08x}",
        tags[0].1 as u32
    );
    if tags[0].1 == 0 {
        assert_eq!(&dst[..904], &file_bytes[4096..5000]);
    }
    // Neighboring second page must stay untouched
    assert!(dst[4096..8192].iter().all(|&b| b == 0xCC));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_queue_depth_bounds_above_hw_caps() {
    let caps = query_ioring_capabilities().expect("QueryIoRingCapabilities succeeds");
    assert!(
        caps.max_submission_queue_size > 0,
        "hardware max_submission_queue_size must be positive"
    );

    // Exceeding hardware max_submission_queue_size must either error or clamp strictly <= caps.max_submission_queue_size
    let over_cap = caps.max_submission_queue_size.saturating_add(1);
    if let Ok(st) = WindowsIoRingStorage::new(over_cap) {
        let actual_qd = st.query_max_queue_depth().expect("query_max_queue_depth");
        assert!(
            actual_qd <= caps.max_submission_queue_size,
            "requested_qd={over_cap} resulted in max_qd={actual_qd} > hw max_sq={}",
            caps.max_submission_queue_size
        );
    }

    // Submitting a batch larger than query_max_queue_depth() must return AP-03 Err
    let st = WindowsIoRingStorage::new(16).expect("CreateIoRing(16)");
    let max_qd = st.query_max_queue_depth().expect("query_max_queue_depth") as usize;
    let path = make_temp_file("qd_overflow.bin", &vec![1u8; 4096]);
    let files = st.register_files_batch(&[path.as_path()]).expect("reg files");
    let mut buf = AlignedPageBuffer::new(4096);
    let bufs = st
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
        .expect("reg bufs");

    let oversized: Vec<IoReadRequest> = (0..=max_qd)
        .map(|i| IoReadRequest {
            file: files[0],
            file_offset: 0,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: i as u64,
        })
        .collect();
    let res = st.submit_batch(&oversized);
    assert!(
        res.is_err(),
        "submit_batch with {} reqs > max_qd={} must fail",
        oversized.len(),
        max_qd
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_poll_completions_min_complete_gt_in_flight_does_not_hang() {
    let storage = Arc::new(WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds"));
    let st = Arc::clone(&storage);
    let (tx, rx) = mpsc::channel();

    std::thread::spawn(move || {
        let mut out_tags = Vec::new();
        let res = st.poll_completions(&mut out_tags, 1);
        let _ = tx.send(res);
    });

    let res = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("DEADLOCK: poll_completions(min_complete=1) with 0 in-flight requests hung past 2s");
    assert!(
        res.is_err(),
        "poll_completions(min_complete > in_flight) must return Err cleanly, got {res:?}"
    );
}

#[test]
fn test_ioring_poll_completions_prepopulated_out_tags_does_not_skip_wait() {
    let path = make_temp_file("prepop_4k.bin", &vec![0x5Au8; 4096]);
    let storage = Arc::new(WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds"));
    let files = storage.register_files_batch(&[path.as_path()]).unwrap();
    let mut buf = AlignedPageBuffer::new(4096);
    let bufs = storage
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
        .unwrap();

    storage
        .submit_batch(&[IoReadRequest {
            file: files[0],
            file_offset: 0,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: 777,
        }])
        .unwrap();

    // Pre-populate out_tags with a prior tag before calling poll_completions(min_complete = 1)
    let st = Arc::clone(&storage);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut out_tags = vec![(111u64, 0i32)];
        let res = st.poll_completions(&mut out_tags, 1);
        let _ = tx.send((res, out_tags));
    });

    let (res, out_tags) = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("poll_completions hung");
    res.expect("poll_completions failed");
    assert!(
        out_tags.iter().any(|&(tag, _)| tag == 777),
        "poll_completions skipped awaiting new CQE because out_tags already had 1 prior item: {out_tags:?}"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_empty_reregister_clears_kernel_tables() {
    let path = make_temp_file("clear_reg.bin", &vec![0x11u8; 4096]);
    let storage = WindowsIoRingStorage::new(16).expect("CreateIoRing succeeds");
    let files = storage.register_files_batch(&[path.as_path()]).unwrap();
    let mut buf = AlignedPageBuffer::new(4096);
    let bufs = storage
        .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
        .unwrap();

    // Clear buffers with &[] -> old buf id must now be rejected
    let empty_bufs = storage.register_buffers_batch(&[]).expect("clear buffers");
    assert!(empty_bufs.is_empty());

    let res = storage.submit_batch(&[IoReadRequest {
        file: files[0],
        file_offset: 0,
        dst_buf: bufs[0],
        dst_offset: 0,
        len: 4096,
        user_tag: 1,
    }]);
    assert!(
        res.is_err(),
        "submit_batch must fail after register_buffers_batch(&[]) cleared buffer table"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_ioring_repeated_lifecycle_no_handle_leak() {
    let path = make_temp_file("leak_check.bin", &vec![0x7Eu8; 4096]);
    let mut buf = AlignedPageBuffer::new(4096);

    // Warm up 1 iteration so OS lazy dll/threadpool handles settle
    {
        let st = WindowsIoRingStorage::new(16).expect("CreateIoRing warmup");
        let files = st.register_files_batch(&[path.as_path()]).unwrap();
        let bufs = st
            .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
            .unwrap();
        st.submit_batch(&[IoReadRequest {
            file: files[0],
            file_offset: 0,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: 1,
        }])
        .unwrap();
        let mut tags = Vec::new();
        st.poll_completions(&mut tags, 1).unwrap();
    }

    let baseline = current_handle_count();
    for iter in 0..128u64 {
        let st = WindowsIoRingStorage::new(16).expect("CreateIoRing loop");
        let files = st.register_files_batch(&[path.as_path()]).unwrap();
        let bufs = st
            .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut buf)])
            .unwrap();
        st.submit_batch(&[IoReadRequest {
            file: files[0],
            file_offset: 0,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: iter,
        }])
        .unwrap();
        let mut tags = Vec::new();
        st.poll_completions(&mut tags, 1).unwrap();
    }
    let after = current_handle_count();
    let delta = after.saturating_sub(baseline);
    assert!(
        delta <= 16,
        "Win32 handle leak detected over 128 IoRing cycles: baseline={baseline}, after={after}, delta={delta}"
    );

    let _ = std::fs::remove_file(&path);
}

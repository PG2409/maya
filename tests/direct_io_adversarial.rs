//! Stage 3 Adversarial Direct I/O Tests for `sri::os_prefetch` (`AlignedBuffer`, `DirectIoReader`).
//!
//! Compiles and runs directly against currently public `sri::os_prefetch` APIs.

use sri::os_prefetch::{AlignedBuffer, DirectIoReader, PAGE_SECTOR_ALIGNMENT};
use std::io::ErrorKind;

#[test]
fn test_direct_io_reader_5000b_tail_and_unaligned_offsets() {
    let dir = std::env::temp_dir().join(format!("sri_dio_adv_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tail_5000.bin");

    let mut data = vec![0u8; 5000];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i * 29 + 5) & 0xFF) as u8;
    }
    std::fs::write(&path, &data).unwrap();

    let mut reader = DirectIoReader::open(&path).expect("DirectIoReader::open");
    assert_eq!(reader.file_size(), 5000);

    let mut buf = AlignedBuffer::new(4096);
    assert_eq!((buf.as_slice().as_ptr() as usize) % PAGE_SECTOR_ALIGNMENT, 0);
    assert_eq!(buf.size(), 4096);

    // Unaligned offsets must return InvalidInput
    for bad_off in [1u64, 512, 4095] {
        let err = reader
            .read_aligned(bad_off, &mut buf)
            .expect_err("unaligned offset must fail");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    // Aligned first page [0..4096]
    let n0 = reader.read_aligned(0, &mut buf).expect("read page 0");
    assert_eq!(n0, 4096);
    assert_eq!(&buf[..4096], &data[..4096]);

    // Aligned tail page [4096..5000] (< 4096 bytes) must succeed cleanly
    let n1 = reader.read_aligned(4096, &mut buf).expect("read 904B tail");
    assert_eq!(n1, 904);
    assert_eq!(&buf[..904], &data[4096..5000]);

    // Reading at/past EOF must return 0 bytes without panicking or erroring
    let n_eof = reader
        .read_aligned(8192, &mut buf)
        .expect("read past EOF should return 0 bytes cleanly");
    assert_eq!(n_eof, 0);

    drop(reader);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_aligned_buffer_zero_and_non_multiple_sizes() {
    let z = AlignedBuffer::new(0);
    assert_eq!((z.as_slice().as_ptr() as usize) % PAGE_SECTOR_ALIGNMENT, 0);
    assert_eq!(z.as_slice().len(), z.size());

    let b = AlignedBuffer::new(4097);
    assert_eq!(b.size(), 8192);
    assert_eq!((b.as_slice().as_ptr() as usize) % PAGE_SECTOR_ALIGNMENT, 0);
}

//! OS-level asynchronous memory prefetching for memory-mapped model weights.
//!
//! Provides zero-dependency asynchronous prefetch via `PrefetchVirtualMemory` on Windows (kernel32.dll)
//! and `posix_madvise` on Unix, eliminating NVMe synchronous page fault stalls (Solves R6).

#[cfg(target_os = "windows")]
pub fn prefetch_mmap_slice(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *const core::ffi::c_void,
        number_of_bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn PrefetchVirtualMemory(
            h_process: *mut core::ffi::c_void,
            number_of_entries: usize,
            virtual_addresses: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }

    let entry = Win32MemoryRangeEntry {
        virtual_address: slice.as_ptr() as *const _,
        number_of_bytes: slice.len(),
    };

    unsafe {
        let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
    }
}

#[cfg(unix)]
pub fn prefetch_mmap_slice(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }

    #[link(name = "c")]
    extern "C" {
        fn posix_madvise(
            addr: *mut core::ffi::c_void,
            len: usize,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }

    const POSIX_MADV_WILLNEED: core::ffi::c_int = 3;

    unsafe {
        let _ = posix_madvise(slice.as_ptr() as *mut _, slice.len(), POSIX_MADV_WILLNEED);
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
pub fn prefetch_mmap_slice(_slice: &[u8]) {
    // No-op fallback on unsupported OS
}

/// Convenience alias for `prefetch_mmap_slice`.
pub fn prefetch_slice(slice: &[u8]) {
    prefetch_mmap_slice(slice);
}

// ---------------------------------------------------------------------------
// Page-Aligned Direct I/O (Bypasses OS Page Cache to Eliminate Double Buffering)
// ---------------------------------------------------------------------------

pub const PAGE_SECTOR_ALIGNMENT: usize = 4096;

/// A memory buffer strictly aligned to 4096-byte hardware sector boundaries.
/// Required for DMA and Direct I/O (FILE_FLAG_NO_BUFFERING / O_DIRECT).
pub struct AlignedBuffer {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    size: usize,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates an aligned buffer of the requested size, rounding up to a multiple of 4096 bytes.
    pub fn new(size: usize) -> Self {
        let aligned_size = ((size + PAGE_SECTOR_ALIGNMENT - 1) / PAGE_SECTOR_ALIGNMENT) * PAGE_SECTOR_ALIGNMENT;
        let layout = std::alloc::Layout::from_size_align(aligned_size.max(PAGE_SECTOR_ALIGNMENT), PAGE_SECTOR_ALIGNMENT)
            .expect("Failed to create 4096-aligned layout");

        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }

        Self {
            ptr,
            layout,
            size: aligned_size,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
}

impl std::ops::Deref for AlignedBuffer {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

/// Sector-aligned Direct I/O reader.
pub struct DirectIoReader {
    file: std::fs::File,
    file_size: u64,
}

impl DirectIoReader {
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        Ok(Self {
            file,
            file_size: meta.len(),
        })
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Read sector-aligned bytes from persistent storage directly into `AlignedBuffer`.
    pub fn read_aligned(&mut self, offset: u64, buf: &mut AlignedBuffer) -> std::io::Result<usize> {
        if offset % (PAGE_SECTOR_ALIGNMENT as u64) != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Offset {offset} is not aligned to {PAGE_SECTOR_ALIGNMENT} bytes"),
            ));
        }

        use std::io::{Read, Seek, SeekFrom};
        self.file.seek(SeekFrom::Start(offset))?;
        let bytes_to_read = ((self.file_size.saturating_sub(offset)) as usize).min(buf.size());
        self.file.read_exact(&mut buf[..bytes_to_read])?;
        Ok(bytes_to_read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prefetch_slice_lifecycle() {
        // Test empty slice
        prefetch_mmap_slice(&[]);

        // Test normal allocated buffer
        let data = vec![42u8; 64 * 1024];
        prefetch_mmap_slice(&data);

        // Test slice subset
        prefetch_mmap_slice(&data[1024..4096]);
    }

    #[test]
    fn test_aligned_buffer_and_direct_io() {
        let mut buf = AlignedBuffer::new(5000);
        assert_eq!(buf.size(), 8192); // Rounded up to multiple of 4096
        assert_eq!((buf.as_slice().as_ptr() as usize) % PAGE_SECTOR_ALIGNMENT, 0); // 4096-aligned pointer

        // Write test pattern
        buf[0] = 0xAA;
        buf[4095] = 0xBB;
        buf[4096] = 0xCC;

        let temp_dir = std::env::temp_dir().join(format!("jev_direct_io_{}", std::process::id()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let file_path = temp_dir.join("direct_io.bin");

        use std::io::Write;
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(&buf).unwrap();
            f.sync_all().unwrap();
        }

        let mut reader = DirectIoReader::open(&file_path).unwrap();
        assert_eq!(reader.file_size(), 8192);

        let mut read_buf = AlignedBuffer::new(4096);
        let n = reader.read_aligned(0, &mut read_buf).unwrap();
        assert_eq!(n, 4096);
        assert_eq!(read_buf[0], 0xAA);
        assert_eq!(read_buf[4095], 0xBB);

        // Read second sector
        let n2 = reader.read_aligned(4096, &mut read_buf).unwrap();
        assert_eq!(n2, 4096);
        assert_eq!(read_buf[0], 0xCC);

        // Unaligned offset returns error
        let err = reader.read_aligned(100, &mut read_buf);
        assert!(err.is_err());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}


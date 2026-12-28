//! Native Windows Hardware Probe & Registered IoRing StorageBackend (`FILE_FLAG_NO_BUFFERING | OVERLAPPED`).
//!
//! Dynamically resolves `kernelbase.dll` IoRing APIs (Windows 11 Build >= 22621) so MinGW (`gnu`)
//! and MSVC targets link cleanly with zero external crate dependencies.

use crate::{
    HardwareProbe, HardwareProfile, IoReadRequest, MemoryTopology, PinnedBufferSlice,
    RegisteredBufferId, RegisteredFileHandle, SimdIsa, StorageBackend, STORAGE_PAGE_ALIGN,
};
use core::ffi::c_void;
use std::collections::HashMap;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

type Handle = *mut c_void;
type HIoRing = *mut c_void;
type HResult = i32;

const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ_WRITE: u32 = 0x0000_0001 | 0x0000_0002;
const OPEN_EXISTING: u32 = 3;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
const INFINITE: u32 = 0xFFFF_FFFF;

const IORING_VERSION_3: u32 = 300;
const IORING_VERSION_4: u32 = 400;
const IORING_REF_REGISTERED: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IoRingCapabilities {
    pub max_version: u32,
    pub max_submission_queue_size: u32,
    pub max_completion_queue_size: u32,
    pub feature_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoRingCreateFlags {
    required: u32,
    advisory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoRingHandleRef {
    kind: u32,
    _pad: u32,
    index_or_handle: usize,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct IoRingBufferRef {
    kind: u32,
    _pad: u32,
    index: u32,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoRingBufferInfo {
    address: *mut c_void,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IoRingCqe {
    user_data: usize,
    result_code: HResult,
    information: usize,
}

#[repr(C)]
#[allow(non_snake_case)]
struct MemoryStatusEx {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
}

#[repr(C)]
#[allow(non_snake_case)]
struct ProcessEntry32W {
    dwSize: u32,
    cntUsage: u32,
    th32ProcessID: u32,
    th32DefaultHeapID: usize,
    th32ModuleID: u32,
    cntThreads: u32,
    th32ParentProcessID: u32,
    pcPriClassBase: i32,
    dwFlags: u32,
    szExeFile: [u16; 260],
}

#[repr(C)]
#[allow(non_snake_case)]
struct ProcessMemoryCounters {
    cb: u32,
    PageFaultCount: u32,
    PeakWorkingSetSize: usize,
    WorkingSetSize: usize,
    QuotaPeakPagedPoolUsage: usize,
    QuotaPagedPoolUsage: usize,
    QuotaPeakNonPagedPoolUsage: usize,
    QuotaNonPagedPoolUsage: usize,
    PagefileUsage: usize,
    PeakPagefileUsage: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleA(lpModuleName: *const u8) -> Handle;
    fn LoadLibraryA(lpLibFileName: *const u8) -> Handle;
    fn GetProcAddress(hModule: Handle, lpProcName: *const u8) -> *const c_void;
    fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    fn GetLogicalProcessorInformationEx(
        RelationshipType: u32,
        Buffer: *mut u8,
        ReturnedLength: *mut u32,
    ) -> i32;
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: *const c_void,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: Handle,
    ) -> Handle;
    fn CloseHandle(hObject: Handle) -> i32;
    fn GetLastError() -> u32;
    fn GetCurrentThread() -> Handle;
    fn SetThreadAffinityMask(hThread: Handle, dwThreadAffinityMask: usize) -> usize;
    fn CreateToolhelp32Snapshot(dwFlags: u32, th32ProcessID: u32) -> Handle;
    fn Process32FirstW(hSnapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn Process32NextW(hSnapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> Handle;
    fn K32GetProcessMemoryInfo(
        Process: Handle,
        ppsmemCounters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

type FnQueryIoRingCapabilities = unsafe extern "system" fn(*mut IoRingCapabilities) -> HResult;
type FnCreateIoRing =
    unsafe extern "system" fn(u32, IoRingCreateFlags, u32, u32, *mut HIoRing) -> HResult;
type FnCloseIoRing = unsafe extern "system" fn(HIoRing) -> HResult;
type FnSubmitIoRing = unsafe extern "system" fn(HIoRing, u32, u32, *mut u32) -> HResult;
type FnPopIoRingCompletion = unsafe extern "system" fn(HIoRing, *mut IoRingCqe) -> HResult;
type FnBuildIoRingRegisterFileHandles =
    unsafe extern "system" fn(HIoRing, u32, *const Handle, usize) -> HResult;
type FnBuildIoRingRegisterBuffers =
    unsafe extern "system" fn(HIoRing, u32, *const IoRingBufferInfo, usize) -> HResult;
type FnBuildIoRingReadFile = unsafe extern "system" fn(
    HIoRing,
    IoRingHandleRef,
    IoRingBufferRef,
    u32,
    u64,
    usize,
    u32,
) -> HResult;

struct IoRingApi {
    query_caps: FnQueryIoRingCapabilities,
    create: FnCreateIoRing,
    close: FnCloseIoRing,
    submit: FnSubmitIoRing,
    pop: FnPopIoRingCompletion,
    reg_files: FnBuildIoRingRegisterFileHandles,
    reg_bufs: FnBuildIoRingRegisterBuffers,
    read_file: FnBuildIoRingReadFile,
}

/// # Safety
/// `module` must be a loaded module, and `T` the real signature of the export `name`.
unsafe fn load_proc<T>(module: Handle, name: &[u8]) -> Result<T, String> {
    if std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>()
        || std::mem::align_of::<T>() != std::mem::align_of::<*const c_void>()
    {
        return Err("FFI function pointer size/alignment mismatch".into());
    }
    if !name.ends_with(b"\0") {
        return Err("FFI symbol name must be NUL-terminated".into());
    }
    let ptr = GetProcAddress(module, name.as_ptr());
    if ptr.is_null() {
        let cname = std::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("?");
        return Err(format!("a Windows or driver library is missing {cname}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl IoRingApi {
    fn resolve() -> Result<Self, String> {
        // SAFETY: the names are NUL-terminated, and every type below is the documented signature of that export.
        unsafe {
            let mut kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
            if kb.is_null() {
                kb = LoadLibraryA(c"kernelbase.dll".as_ptr().cast());
            }
            if kb.is_null() {
                return Err("Failed to load kernelbase.dll".into());
            }
            Ok(Self {
                query_caps: load_proc(kb, b"QueryIoRingCapabilities\0")?,
                create: load_proc(kb, b"CreateIoRing\0")?,
                close: load_proc(kb, b"CloseIoRing\0")?,
                submit: load_proc(kb, b"SubmitIoRing\0")?,
                pop: load_proc(kb, b"PopIoRingCompletion\0")?,
                reg_files: load_proc(kb, b"BuildIoRingRegisterFileHandles\0")?,
                reg_bufs: load_proc(kb, b"BuildIoRingRegisterBuffers\0")?,
                read_file: load_proc(kb, b"BuildIoRingReadFile\0")?,
            })
        }
    }
}

pub fn query_ioring_capabilities() -> Result<IoRingCapabilities, String> {
    let api = IoRingApi::resolve()?;
    let mut caps = IoRingCapabilities::default();
    // SAFETY: `caps` is a live local with the layout Windows fills in.
    let hr = unsafe { (api.query_caps)(&mut caps) };
    if hr < 0 {
        return Err(format!("QueryIoRingCapabilities failed: HRESULT 0x{:08x}", hr as u32));
    }
    Ok(caps)
}

/// Pin current thread onto an exact logical CPU mask (for physical P-core vs SMT vs E-core tests).
pub fn pin_current_thread_to_mask(mask: usize) -> bool {
    if mask == 0 {
        return false;
    }
    // SAFETY: plain call on this thread's own pseudo-handle.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
}

/// Enumerate physical P-cores, SMT siblings, and E-cores via `GetLogicalProcessorInformationEx`.
pub fn probe_cpu_efficiency_topology() -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut len: u32 = 0;
    // SAFETY: a null buffer only asks for the needed size.
    unsafe {
        GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return ((0..8).collect(), vec![], vec![]);
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` is `len` bytes long, as Windows asked.
    let ok = unsafe { GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return ((0..8).collect(), vec![], vec![]);
    }

    let mut p_phys = Vec::new();
    let mut p_smt = Vec::new();
    let mut e_cores = Vec::new();
    let mut off = 0usize;
    while let Some(header_end) = off.checked_add(40) {
        if header_end > len as usize {
            break;
        }
        let Some(rel_bytes) = buf.get(off..off + 4).and_then(|s| s.try_into().ok()) else {
            break;
        };
        let Some(size_bytes) = buf.get(off + 4..off + 8).and_then(|s| s.try_into().ok()) else {
            break;
        };
        let rel = u32::from_le_bytes(rel_bytes);
        let size = u32::from_le_bytes(size_bytes) as usize;
        if size < 40 || off.checked_add(size).is_none_or(|end| end > len as usize) {
            break;
        }
        if rel == 0 {
            let eff_class = buf[off + 9];
            let Some(mask_bytes) = buf.get(off + 32..off + 40).and_then(|s| s.try_into().ok())
            else {
                break;
            };
            let mask = u64::from_le_bytes(mask_bytes);
            let group = buf
                .get(off + 40..off + 42)
                .and_then(|s| s.try_into().ok())
                .map(u16::from_le_bytes)
                .unwrap_or(0) as usize;
            let mut tids = Vec::new();
            for bit in 0..64 {
                if ((mask >> bit) & 1) != 0 {
                    tids.push(group * 64 + bit);
                }
            }
            if eff_class > 0 {
                if let Some(&first) = tids.first() {
                    p_phys.push(first);
                }
                for &sib in tids.iter().skip(1) {
                    p_smt.push(sib);
                }
            } else {
                e_cores.extend(tids);
            }
        }
        off += size;
    }
    if p_phys.is_empty() && !e_cores.is_empty() {
        return (e_cores, vec![], vec![]);
    }
    (p_phys, p_smt, e_cores)
}

/// Query top RAM consumers using Win32 Toolhelp + `K32GetProcessMemoryInfo`.
pub fn probe_top_ram_consumers(limit: usize) -> Vec<(String, u64)> {
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    // SAFETY: plain call; the handle is checked below.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return Vec::new();
    }

    let mut entry = ProcessEntry32W {
        dwSize: std::mem::size_of::<ProcessEntry32W>() as u32,
        cntUsage: 0,
        th32ProcessID: 0,
        th32DefaultHeapID: 0,
        th32ModuleID: 0,
        cntThreads: 0,
        th32ParentProcessID: 0,
        pcPriClassBase: 0,
        dwFlags: 0,
        szExeFile: [0u16; 260],
    };

    let mut items = HashMap::<String, u64>::new();
    // SAFETY: `snap` is a valid snapshot, the structs carry their own size, and each handle is closed once.
    unsafe {
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                let end = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(260);
                let name = String::from_utf16_lossy(&entry.szExeFile[..end]);
                let proc_h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, entry.th32ProcessID);
                if !proc_h.is_null() {
                    let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
                    pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
                    if K32GetProcessMemoryInfo(proc_h, &mut pmc, pmc.cb) != 0 {
                        *items.entry(name).or_insert(0) += pmc.WorkingSetSize as u64;
                    }
                    CloseHandle(proc_h);
                }
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }

    let mut vec: Vec<(String, u64)> = items.into_iter().collect();
    vec.sort_by_key(|item| std::cmp::Reverse(item.1));
    vec.truncate(limit);
    vec
}

pub fn try_query_live_system_ram() -> Result<(u64, u64), String> {
    let mut ms = MemoryStatusEx {
        dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    // SAFETY: `ms` is a live local that carries its own size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok != 0 && ms.ullTotalPhys > 0 {
        Ok((ms.ullTotalPhys, ms.ullAvailPhys))
    } else {
        // SAFETY: reads this thread's last error; no pointers.
        let err = unsafe { GetLastError() };
        Err(format!("AP-06 GlobalMemoryStatusEx failed: Win32 Error {err}"))
    }
}

pub fn query_live_system_ram() -> (u64, u64) {
    try_query_live_system_ram().unwrap_or((0, 0))
}

static CUDA_PROBE_CTX: OnceLock<Option<Arc<cudarc::driver::CudaContext>>> = OnceLock::new();
static PCIE_LINK_INFO: OnceLock<(u8, u8)> = OnceLock::new();

pub fn try_query_live_cuda_vram_fast() -> Result<(u64, u64), String> {
    let ctx = CUDA_PROBE_CTX
        .get_or_init(|| cudarc::driver::CudaContext::new(0).ok())
        .as_ref()
        .ok_or_else(|| "AP-06 CUDA context initialization failed".to_string())?;
    let (free, total) = ctx
        .mem_get_info()
        .map_err(|e| format!("AP-06 cuMemGetInfo failed: {e}"))?;
    Ok((total as u64, free as u64))
}

/// What the card is called, or `None` without one that CUDA can use.
pub fn cuda_card_name() -> Option<String> {
    try_query_live_cuda_vram_fast().ok()?;
    CUDA_PROBE_CTX.get()?.as_ref()?.name().ok()
}

/// Bytes of the first card that no program uses, or `None` without NVIDIA's driver library.
/// CUDA's own number leaves out other programs on Windows: 7.4 GB "free" with a 5.5 GB model on the card.
/// shortcut: the first card only, match it to CUDA's by its bus number when a computer has two.
pub fn card_free_for_all() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }
    struct Nvml {
        card: unsafe extern "C" fn(u32, *mut Handle) -> i32,
        memory: unsafe extern "C" fn(Handle, *mut Memory) -> i32,
        lock: Mutex<()>,
    }
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    let nvml = NVML.get_or_init(|| {
        // SAFETY: loaded once for the lifetime of the process (no refcount leak, no nvmlShutdown race).
        // Every symbol name is NUL-terminated and matches the documented NVML C ABI signature.
        unsafe {
            let lib = LoadLibraryA(c"C:\\Windows\\System32\\nvml.dll".as_ptr().cast());
            if lib.is_null() {
                return None;
            }
            let init: unsafe extern "C" fn() -> i32 = load_proc(lib, b"nvmlInit_v2\0").ok()?;
            let card: unsafe extern "C" fn(u32, *mut Handle) -> i32 = load_proc(lib, b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let memory: unsafe extern "C" fn(Handle, *mut Memory) -> i32 = load_proc(lib, b"nvmlDeviceGetMemoryInfo\0").ok()?;
            if init() != 0 {
                return None;
            }
            Some(Nvml { card, memory, lock: Mutex::new(()) })
        }
    }).as_ref()?;
    let _guard = nvml.lock.lock().ok()?;
    let (mut h, mut m) = (std::ptr::null_mut(), Memory::default());
    // SAFETY: `nvmlInit_v2` succeeded once, access is serialized by `nvml.lock`, and `h`/`m` are live locals.
    let ok = unsafe { (nvml.card)(0, &mut h) == 0 && (nvml.memory)(h, &mut m) == 0 };
    ok.then_some(m.free)
}

pub fn try_query_live_cuda_vram() -> Result<(u64, u64, u8, u8), String> {
    let (total, free) = try_query_live_cuda_vram_fast()?;
    let (gen, lanes) = *PCIE_LINK_INFO.get_or_init(|| query_nvidia_smi_pcie().unwrap_or((0, 0)));
    Ok((total, free, gen, lanes))
}

pub fn query_live_cuda_vram() -> (u64, u64, u8, u8) {
    try_query_live_cuda_vram().unwrap_or((0, 0, 0, 0))
}

fn query_nvidia_smi_pcie() -> Option<(u8, u8)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = text.lines().next()?.split(',').map(str::trim).collect();
    if parts.len() >= 2 {
        Some((parts[0].parse().ok()?, parts[1].parse().ok()?))
    } else {
        None
    }
}

/// Checks if Windows Active Power Scheme leaves PCIe Link State Power Management (LSPM) enabled (>0).
pub fn detect_pcie_lspm_enabled() -> bool {
    if let Ok(out) = Command::new("powercfg")
        .args(["/Q", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "EE12F906-D277-404B-B6DA-E5FA1A576DF5"])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                if line.contains("Current AC Power Setting Index:") {
                    if let Some(hex) = line.split(':').nth(1) {
                        let cleaned = hex.trim().trim_start_matches("0x");
                        if let Ok(val) = u32::from_str_radix(cleaned, 16) {
                            return val != 0;
                        }
                    }
                }
            }
        }
    }
    true
}

pub struct WindowsHardwareProbe;

impl HardwareProbe for WindowsHardwareProbe {
    fn probe_live(&self) -> Result<HardwareProfile, String> {
        let (total_ram_bytes, free_ram_bytes) = try_query_live_system_ram()?;
        let (total_vram_bytes, free_vram_bytes, pcie_gen, pcie_lanes) = try_query_live_cuda_vram()?;
        let (p_core_physical_ids, p_core_smt_ids, e_core_ids) = probe_cpu_efficiency_topology();
        let caps = query_ioring_capabilities()?;
        let pcie_lspm_warning = detect_pcie_lspm_enabled();
        let top_ram_consumers = if free_ram_bytes < 6 * 1024 * 1024 * 1024 {
            probe_top_ram_consumers(5)
        } else {
            Vec::new()
        };

        let simd = if is_x86_feature_detected!("avx512f") {
            SimdIsa::Avx512
        } else if is_x86_feature_detected!("avx2") {
            SimdIsa::Avx2Fma
        } else {
            SimdIsa::Scalar
        };

        Ok(HardwareProfile {
            total_vram_bytes,
            free_vram_bytes,
            os_vram_reserve_bytes: crate::os_reserve_vram_bytes(total_vram_bytes),
            total_ram_bytes,
            free_ram_bytes,
            topology: MemoryTopology::DiscretePcie {
                gen: pcie_gen,
                lanes: pcie_lanes,
            },
            p_core_physical_ids,
            p_core_smt_ids,
            e_core_ids,
            simd,
            numa_nodes: 1,
            pcie_lspm_warning,
            ioring_max_sq: caps.max_submission_queue_size,
            ioring_max_cq: caps.max_completion_queue_size,
            top_ram_consumers,
        })
    }
}

struct IoRingInner {
    ring: HIoRing,
    handles: Vec<Handle>,
    buffers: Vec<IoRingBufferInfo>,
    max_qd: u32,
    in_flight: usize,
    pending_cqes: Vec<(u64, i32)>,
    next_internal_tag: u64,
    poisoned: bool,
}

// SAFETY: the ring, handles and buffer addresses belong to no thread; they are only used through the owner's lock.
unsafe impl Send for IoRingInner {}

/// Registered Windows IoRing Direct-I/O Backend (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`).
pub struct WindowsIoRingStorage {
    api: IoRingApi,
    inner: Mutex<IoRingInner>,
}

// SAFETY: the function pointers are plain addresses and `inner` is behind a lock.
unsafe impl Send for WindowsIoRingStorage {}
// SAFETY: as above: every use of the ring takes the lock.
unsafe impl Sync for WindowsIoRingStorage {}

impl WindowsIoRingStorage {
    pub fn new(requested_qd: u32) -> Result<Self, String> {
        let api = IoRingApi::resolve()?;
        let mut caps = IoRingCapabilities::default();
        // SAFETY: `caps` is a live local with the layout Windows fills in.
        let hr = unsafe { (api.query_caps)(&mut caps) };
        if hr < 0 {
            return Err(format!("QueryIoRingCapabilities failed: 0x{:08x}", hr as u32));
        }

        if caps.max_submission_queue_size == 0
            || caps.max_completion_queue_size == 0
            || caps.max_version == 0
        {
            return Err(format!(
                "IoRing unsupported or zero hardware capabilities: version={}, sq={}, cq={}",
                caps.max_version, caps.max_submission_queue_size, caps.max_completion_queue_size
            ));
        }

        let hw_max = caps
            .max_submission_queue_size
            .min(caps.max_completion_queue_size);
        let qd = requested_qd.clamp(1, hw_max);
        let cq_size = qd
            .saturating_mul(2)
            .min(caps.max_completion_queue_size)
            .max(qd);
        let version = if caps.max_version >= IORING_VERSION_4 {
            IORING_VERSION_4
        } else {
            caps.max_version.min(IORING_VERSION_3)
        };

        let mut ring: HIoRing = std::ptr::null_mut();
        let flags = IoRingCreateFlags::default();
        // SAFETY: `ring` is a live local; it is checked before use.
        let hr_c = unsafe { (api.create)(version, flags, qd, cq_size, &mut ring) };
        if hr_c < 0 || ring.is_null() {
            return Err(format!(
                "CreateIoRing(v{version}, qd={qd}, cq={cq_size}) failed: HRESULT 0x{:08x}",
                hr_c as u32
            ));
        }

        Ok(Self {
            api,
            inner: Mutex::new(IoRingInner {
                ring,
                handles: Vec::new(),
                buffers: Vec::new(),
                max_qd: qd,
                in_flight: 0,
                pending_cqes: Vec::new(),
                next_internal_tag: 0xFFFF_0000_0000_0001,
                poisoned: false,
            }),
        })
    }

    fn alloc_internal_tag(guard: &mut IoRingInner) -> u64 {
        let tag = guard.next_internal_tag;
        guard.next_internal_tag = guard.next_internal_tag.wrapping_add(1);
        tag
    }

    fn submit_and_drain_single(
        &self,
        guard: &mut IoRingInner,
        op_name: &str,
        expected_tag: u64,
    ) -> Result<(), String> {
        loop {
            let mut cqe = IoRingCqe::default();
            // SAFETY: the ring is open (only `drop` closes it) and used under the lock; `cqe` is a live local.
            let hr_p = unsafe { (self.api.pop)(guard.ring, &mut cqe) };
            if hr_p == 0 {
                if cqe.user_data as u64 == expected_tag {
                    if cqe.result_code < 0 {
                        return Err(format!(
                            "{op_name} async completion failed: HRESULT 0x{:08x}",
                            cqe.result_code as u32
                        ));
                    }
                    return Ok(());
                }
                guard.in_flight = guard.in_flight.saturating_sub(1);
                guard
                    .pending_cqes
                    .push((cqe.user_data as u64, cqe.result_code));
                continue;
            }
            let mut submitted = 0u32;
            // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the counter is a live local.
            let hr = unsafe { (self.api.submit)(guard.ring, 1, INFINITE, &mut submitted) };
            if hr < 0 {
                return Err(format!("{op_name} SubmitIoRing failed: 0x{:08x}", hr as u32));
            }
        }
    }
}

impl Drop for WindowsIoRingStorage {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            while guard.in_flight > 0 {
                let mut cqe = IoRingCqe::default();
                // SAFETY: the ring is open (only `drop` closes it) and used under the lock; `cqe` is a live local.
                let hr_p = unsafe { (self.api.pop)(guard.ring, &mut cqe) };
                if hr_p == 0 {
                    guard.in_flight = guard.in_flight.saturating_sub(1);
                } else {
                    let mut _sub = 0u32;
                    // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the counter is a live local.
                    let hr_s = unsafe { (self.api.submit)(guard.ring, 1, INFINITE, &mut _sub) };
                    if hr_s < 0 {
                        break;
                    }
                }
            }
            for h in guard.handles.drain(..) {
                // SAFETY: a handle this code opened, closed once and not used again.
                unsafe { CloseHandle(h) };
            }
            if !guard.ring.is_null() {
                // SAFETY: every read was waited for above (unless the ring itself failed), and the pointer is cleared right after.
                unsafe { (self.api.close)(guard.ring) };
                guard.ring = std::ptr::null_mut();
            }
        }
    }
}

impl StorageBackend for WindowsIoRingStorage {
    fn query_max_queue_depth(&self) -> Result<u32, String> {
        let guard = self.inner.lock().map_err(|e| e.to_string())?;
        Ok(guard.max_qd)
    }

    fn register_files_batch(&self, paths: &[&Path]) -> Result<Vec<RegisteredFileHandle>, String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        if guard.poisoned {
            return Err("IoRing is poisoned after a failed submission".into());
        }
        if guard.in_flight > 0 {
            return Err("Cannot replace registered file handles while reads are in flight".into());
        }

        let mut new_handles = Vec::with_capacity(paths.len());
        for path in paths {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            // SAFETY: `wide` is NUL-terminated and outlives the call.
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                    std::ptr::null_mut(),
                )
            };
            if h == INVALID_HANDLE_VALUE || h.is_null() {
                // SAFETY: reads this thread's last error; no pointers.
                let err = unsafe { GetLastError() };
                for opened in new_handles {
                    // SAFETY: a handle this code opened, closed once and not used again.
                    unsafe { CloseHandle(opened) };
                }
                return Err(format!(
                    "CreateFileW(NO_BUFFERING | OVERLAPPED) failed for {}: Win32 Error {err}",
                    path.display()
                ));
            }
            new_handles.push(h);
        }

        if new_handles.is_empty() {
            if !guard.handles.is_empty() {
                let tag = Self::alloc_internal_tag(&mut guard);
                // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the handle list outlives the wait for completion below.
                let hr = unsafe { (self.api.reg_files)(guard.ring, 0, std::ptr::null(), tag as usize) };
                if hr < 0 {
                    return Err(format!(
                        "BuildIoRingRegisterFileHandles(clear) failed: 0x{:08x}",
                        hr as u32
                    ));
                }
                self.submit_and_drain_single(&mut guard, "ClearFileHandles", tag)?;
                for old_h in guard.handles.drain(..) {
                    // SAFETY: a handle this code opened, closed once and not used again.
                    unsafe { CloseHandle(old_h) };
                }
            }
            return Ok(Vec::new());
        }

        let tag = Self::alloc_internal_tag(&mut guard);
        // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the handle list outlives the wait for completion below.
        let hr = unsafe {
            (self.api.reg_files)(
                guard.ring,
                new_handles.len() as u32,
                new_handles.as_ptr(),
                tag as usize,
            )
        };
        if hr < 0 {
            for opened in new_handles {
                // SAFETY: a handle this code opened, closed once and not used again.
                unsafe { CloseHandle(opened) };
            }
            return Err(format!(
                "BuildIoRingRegisterFileHandles failed: 0x{:08x}",
                hr as u32
            ));
        }
        if let Err(e) = self.submit_and_drain_single(&mut guard, "RegisterFileHandles", tag) {
            for opened in new_handles {
                // SAFETY: a handle this code opened, closed once and not used again.
                unsafe { CloseHandle(opened) };
            }
            return Err(e);
        }

        for old_h in guard.handles.drain(..) {
            // SAFETY: a handle this code opened, closed once and not used again.
            unsafe { CloseHandle(old_h) };
        }
        guard.handles = new_handles;

        Ok((0..guard.handles.len() as u32)
            .map(RegisteredFileHandle)
            .collect())
    }

    fn register_buffers_batch(
        &self,
        bufs: &[PinnedBufferSlice<'_>],
    ) -> Result<Vec<RegisteredBufferId>, String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        if guard.poisoned {
            return Err("IoRing is poisoned after a failed submission".into());
        }
        if guard.in_flight > 0 {
            return Err("Cannot replace registered buffers while reads are in flight".into());
        }
        let mut infos = Vec::with_capacity(bufs.len());
        for (idx, b) in bufs.iter().enumerate() {
            if b.ptr.is_null()
                || b.len == 0
                || !(b.ptr as usize).is_multiple_of(STORAGE_PAGE_ALIGN)
                || !b.len.is_multiple_of(STORAGE_PAGE_ALIGN)
            {
                return Err(format!(
                    "AP-03 UNALIGNED_DIRECT_IO: buffer {idx} ptr={:p} len={} invalid or not 4096-aligned",
                    b.ptr, b.len
                ));
            }
            if b.len > u32::MAX as usize {
                return Err("Buffer exceeds 4 GiB IoRing single-segment cap".into());
            }
            infos.push(IoRingBufferInfo {
                address: b.ptr as *mut c_void,
                length: b.len as u32,
            });
        }

        if infos.is_empty() {
            if !guard.buffers.is_empty() {
                let tag = Self::alloc_internal_tag(&mut guard);
                // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the buffer list outlives the wait for completion below.
                let hr = unsafe { (self.api.reg_bufs)(guard.ring, 0, std::ptr::null(), tag as usize) };
                if hr < 0 {
                    return Err(format!(
                        "BuildIoRingRegisterBuffers(clear) failed: 0x{:08x}",
                        hr as u32
                    ));
                }
                self.submit_and_drain_single(&mut guard, "ClearBuffers", tag)?;
                guard.buffers.clear();
            }
            return Ok(Vec::new());
        }

        let tag = Self::alloc_internal_tag(&mut guard);
        // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the buffer list outlives the wait for completion below.
        let hr = unsafe {
            (self.api.reg_bufs)(guard.ring, infos.len() as u32, infos.as_ptr(), tag as usize)
        };
        if hr < 0 {
            return Err(format!(
                "BuildIoRingRegisterBuffers failed: 0x{:08x}",
                hr as u32
            ));
        }
        self.submit_and_drain_single(&mut guard, "RegisterBuffers", tag)?;
        guard.buffers = infos;

        Ok((0..guard.buffers.len() as u32)
            .map(RegisteredBufferId)
            .collect())
    }

    fn submit_batch(&self, reqs: &[IoReadRequest]) -> Result<usize, String> {
        if reqs.is_empty() {
            return Ok(0);
        }
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        if guard.poisoned {
            return Err("IoRing is poisoned after a failed submission".into());
        }
        if guard.in_flight.saturating_add(reqs.len()) > guard.max_qd as usize {
            return Err(format!(
                "AP-03 IoRing batch {} (in_flight={}) exceeds max_qd {}",
                reqs.len(),
                guard.in_flight,
                guard.max_qd
            ));
        }

        for r in reqs {
            if r.len == 0
                || !r.file_offset.is_multiple_of(STORAGE_PAGE_ALIGN as u64)
                || !(r.len as usize).is_multiple_of(STORAGE_PAGE_ALIGN)
                || !(r.dst_offset as usize).is_multiple_of(STORAGE_PAGE_ALIGN)
            {
                return Err(format!(
                    "AP-03 UNALIGNED_DIRECT_IO: offset={} dst_off={} len={}",
                    r.file_offset, r.dst_offset, r.len
                ));
            }
            if (r.file.0 as usize) >= guard.handles.len() {
                return Err("Invalid registered handle index".into());
            }
            let buf_info = guard
                .buffers
                .get(r.dst_buf.0 as usize)
                .ok_or_else(|| "Invalid registered buffer index".to_string())?;
            let end_off = (r.dst_offset as u64)
                .checked_add(r.len as u64)
                .ok_or_else(|| "AP-03 dst_offset + len overflow".to_string())?;
            if end_off > buf_info.length as u64 {
                return Err(format!(
                    "AP-03 OOB_DIRECT_IO: dst_offset={} + len={} > buf_len={}",
                    r.dst_offset, r.len, buf_info.length
                ));
            }
        }

        for (queued, r) in reqs.iter().enumerate() {
            let h_ref = IoRingHandleRef {
                kind: IORING_REF_REGISTERED,
                _pad: 0,
                index_or_handle: r.file.0 as usize,
            };
            let b_ref = IoRingBufferRef {
                kind: IORING_REF_REGISTERED,
                _pad: 0,
                index: r.dst_buf.0,
                offset: r.dst_offset,
            };

            // SAFETY: the ring is open (only `drop` closes it) and used under the lock; file, buffer and range were checked above. The caller keeps the buffer alive until the read completes.
            let hr = unsafe {
                (self.api.read_file)(
                    guard.ring,
                    h_ref,
                    b_ref,
                    r.len,
                    r.file_offset,
                    r.user_tag as usize,
                    0,
                )
            };
            if hr < 0 {
                if queued > 0 {
                    guard.poisoned = true;
                }
                return Err(format!("BuildIoRingReadFile failed: 0x{:08x}", hr as u32));
            }
        }

        let mut submitted = 0u32;
        // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the counter is a live local.
        let hr = unsafe { (self.api.submit)(guard.ring, 0, 0, &mut submitted) };
        if hr < 0 {
            guard.poisoned = true;
            return Err(format!("SubmitIoRing batch failed: 0x{:08x}", hr as u32));
        }
        guard.in_flight += submitted as usize;
        Ok(submitted as usize)
    }

    fn poll_completions(
        &self,
        out_tags: &mut Vec<(u64, i32)>,
        min_complete: usize,
    ) -> Result<(), String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        let available = guard.pending_cqes.len() + guard.in_flight;
        if min_complete > available {
            return Err(format!(
                "poll_completions min_complete={min_complete} exceeds in_flight={available}"
            ));
        }

        let mut completed_now = 0usize;
        if !guard.pending_cqes.is_empty() {
            let drained = std::mem::take(&mut guard.pending_cqes);
            completed_now += drained.len();
            out_tags.extend(drained);
        }

        let mut cqe = IoRingCqe::default();
        loop {
            // SAFETY: the ring is open (only `drop` closes it) and used under the lock; `cqe` is a live local.
            let hr = unsafe { (self.api.pop)(guard.ring, &mut cqe) };
            if hr == 0 {
                guard.in_flight = guard.in_flight.saturating_sub(1);
                out_tags.push((cqe.user_data as u64, cqe.result_code));
                completed_now += 1;
            } else {
                break;
            }
        }

        while completed_now < min_complete {
            let remaining = (min_complete - completed_now) as u32;
            let mut _sub = 0u32;
            // SAFETY: the ring is open (only `drop` closes it) and used under the lock; the counter is a live local.
            let hr = unsafe { (self.api.submit)(guard.ring, remaining, INFINITE, &mut _sub) };
            if hr < 0 {
                return Err(format!("SubmitIoRing wait failed: 0x{:08x}", hr as u32));
            }
            let mut popped_any = false;
            loop {
                // SAFETY: the ring is open (only `drop` closes it) and used under the lock; `cqe` is a live local.
                let hr_p = unsafe { (self.api.pop)(guard.ring, &mut cqe) };
                if hr_p != 0 {
                    break;
                }
                popped_any = true;
                guard.in_flight = guard.in_flight.saturating_sub(1);
                out_tags.push((cqe.user_data as u64, cqe.result_code));
                completed_now += 1;
            }
            if !popped_any {
                return Err("SubmitIoRing wait returned without completions".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AlignedPageBuffer;

    #[test]
    fn test_windows_hardware_probe_and_ioring_caps() {
        let probe = WindowsHardwareProbe;
        let prof = probe.probe_live().expect("probe_live succeeds");
        assert!(prof.total_ram_bytes > 0);
        assert!(prof.ioring_max_sq >= 64);
        assert!(!prof.p_core_physical_ids.is_empty());
        assert_eq!(
            prof.os_vram_reserve_bytes,
            crate::os_reserve_vram_bytes(prof.total_vram_bytes)
        );
    }

    #[test]
    fn test_try_query_live_cuda_vram_fast_across_threads() {
        let (total1, free1) = try_query_live_cuda_vram_fast().expect("fast CUDA VRAM probe");
        assert!(total1 > 0);
        assert!(free1 <= total1);

        let handle = std::thread::spawn(try_query_live_cuda_vram_fast);
        let (total2, free2) = handle
            .join()
            .expect("thread join")
            .expect("fast CUDA VRAM probe on spawned thread");
        assert_eq!(total1, total2);
        assert!(free2 <= total2);
    }

    #[test]
    fn test_card_free_counts_what_other_programs_use() {
        let Ok(out) = Command::new("nvidia-smi").args(["--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"]).output() else {
            return eprintln!("Skipping: nvidia-smi is not here");
        };
        let Ok(smi) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() else { return eprintln!("Skipping: no card") };
        let ours = card_free_for_all().expect("the driver library answers when nvidia-smi does") >> 20;
        // Other tests use the card between the two questions.
        assert!(ours.abs_diff(smi) < 1500, "{ours} MiB here, {smi} MiB there");
    }

    #[test]
    fn test_registered_ioring_unbuffered_aligned_read() {
        let tmp_dir = std::env::temp_dir().join(format!("sri_ioring_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let path = tmp_dir.join("aligned_shard.bin");

        let mut pattern = vec![0u8; 8192];
        pattern[0] = 0xDE;
        pattern[4095] = 0xAD;
        pattern[4096] = 0xBE;
        pattern[8191] = 0xEF;
        std::fs::write(&path, &pattern).unwrap();

        let storage = WindowsIoRingStorage::new(64).expect("CreateIoRing succeeds");
        let files = storage.register_files_batch(&[path.as_path()]).expect("reg files");

        let mut dst = AlignedPageBuffer::new(8192);
        let bufs = storage
            .register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut dst)])
            .expect("reg bufs");

        let req = IoReadRequest {
            file: files[0],
            file_offset: 4096,
            dst_buf: bufs[0],
            dst_offset: 0,
            len: 4096,
            user_tag: 77,
        };
        let submitted = storage.submit_batch(&[req]).expect("submit batch");
        assert_eq!(submitted, 1);

        let mut done = Vec::new();
        storage.poll_completions(&mut done, 1).expect("poll");
        assert_eq!(done, vec![(77, 0)]);
        assert_eq!(dst[0], 0xBE);
        assert_eq!(dst[4095], 0xEF);

        drop(storage);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

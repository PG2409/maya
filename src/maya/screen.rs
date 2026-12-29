//! Pictures of the screen, without Maya's own windows in them. They stay in memory: nothing here
//! writes a file or sends anything.

/// What Maya saw when the user let her look: words for any model, a picture for one that can see.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    pub text: String,
    /// PNG, at most `LONGEST` on its longer side.
    pub picture: Option<Vec<u8>>,
}

/// Longest side of a picture for a model. The reader runs on the processor: 12 s at this size, 29 s for a full
/// screen, which was also less accurate (docs/PARETO.md). Small letters come as words, read at full size.
pub const LONGEST: i32 = 1024;

#[cfg(windows)]
pub use win::{Kind, Shot, Unseen};

#[cfg(windows)]
mod win {
    use crate::maya::control::is_maya_window;
    use std::sync::Once;
    use windows_sys::core::GUID;
    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::Graphics::Dwm::DwmFlush;
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject, SetStretchBltMode, StretchBlt, HALFTONE, HBITMAP, SRCCOPY,
    };
    use windows_sys::Win32::Graphics::GdiPlus::{GdipCreateBitmapFromHBITMAP, GdipDisposeImage, GdipSaveImageToStream, GdiplusStartup, GdiplusStartupInput, GpImage};
    use windows_sys::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, GetHGlobalFromStream};
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetLayeredWindowAttributes, GetWindowLongW, GetWindowTextW, IsIconic, IsWindowVisible, SetLayeredWindowAttributes, SetWindowLongW, GWL_EXSTYLE, LWA_ALPHA, WS_EX_LAYERED,
    };

    const PNG: GUID = GUID { data1: 0x557C_F406, data2: 0x1A04, data3: 0x11D3, data4: [0x9A, 0x73, 0, 0, 0xF8, 0x1E, 0xF3, 0x2E] };
    const JPEG: GUID = GUID { data1: 0x557C_F401, data2: 0x1A04, data3: 0x11D3, data4: [0x9A, 0x73, 0, 0, 0xF8, 0x1E, 0xF3, 0x2E] };

    #[derive(Clone, Copy, PartialEq)]
    pub enum Kind {
        Png,
        Jpeg,
    }

    /// Makes Maya's windows fully clear until dropped, so what is under them is in the picture. They
    /// belong to Edge, so Windows does not let this process exclude them from captures; hiding them
    /// would take the keyboard away from the one the user is typing in.
    pub struct Unseen(Vec<(isize, i32, bool, u32, u8, u32)>);

    unsafe extern "system" fn collect(h: HWND, out: LPARAM) -> windows_sys::core::BOOL {
        let mut buf = [0u16; 64];
        // SAFETY: buf is valid for its length; `out` is the Vec passed by `start`, which outlives the call.
        unsafe {
            let n = GetWindowTextW(h, buf.as_mut_ptr(), buf.len() as i32);
            if IsWindowVisible(h) != 0 && IsIconic(h) == 0 && is_maya_window(&String::from_utf16_lossy(&buf[..n.max(0) as usize])) {
                (*(out as *mut Vec<isize>)).push(h as isize);
            }
        }
        1
    }

    impl Unseen {
        pub fn start() -> Self {
            let mut found: Vec<isize> = Vec::new();
            // SAFETY: the callback only writes to `found` while EnumWindows runs; saves exact prior layered state.
            unsafe {
                EnumWindows(Some(collect), &mut found as *mut Vec<isize> as LPARAM);
                let was = found
                    .into_iter()
                    .map(|h| {
                        let w = h as HWND;
                        let orig_style = GetWindowLongW(w, GWL_EXSTYLE);
                        let had_layered = orig_style as u32 & WS_EX_LAYERED != 0;
                        let (mut color_key, mut alpha, mut flags) = (0u32, 255u8, LWA_ALPHA);
                        if !had_layered {
                            SetWindowLongW(w, GWL_EXSTYLE, orig_style | WS_EX_LAYERED as i32);
                        } else if GetLayeredWindowAttributes(w, &mut color_key, &mut alpha, &mut flags) == 0 {
                            (color_key, alpha, flags) = (0, 255, LWA_ALPHA);
                        }
                        SetLayeredWindowAttributes(w, 0, 0, LWA_ALPHA);
                        (h, orig_style, had_layered, color_key, alpha, flags)
                    })
                    .collect::<Vec<_>>();
                if !was.is_empty() {
                    // Two frames: one to take the change over, one to have it on the screen.
                    DwmFlush();
                    DwmFlush();
                    std::thread::sleep(std::time::Duration::from_millis(30));
                }
                Unseen(was)
            }
        }
    }

    impl Drop for Unseen {
        fn drop(&mut self) {
            for &(h, orig_style, had_layered, color_key, alpha, flags) in &self.0 {
                // SAFETY: restores exact prior layered attributes and extended style on captured windows.
                unsafe {
                    if had_layered {
                        SetLayeredWindowAttributes(h as HWND, color_key, alpha, flags);
                    } else {
                        SetWindowLongW(h as HWND, GWL_EXSTYLE, orig_style);
                    }
                }
            }
        }
    }

    /// One picture of a part of the screen.
    pub struct Shot {
        bmp: HBITMAP,
        w: i32,
        h: i32,
    }

    impl Drop for Shot {
        fn drop(&mut self) {
            // SAFETY: created by `take` and deleted once.
            unsafe { DeleteObject(self.bmp) };
        }
    }

    /// Draws into a new bitmap of this size.
    fn painted(w: i32, h: i32, draw: impl FnOnce(windows_sys::Win32::Graphics::Gdi::HDC, windows_sys::Win32::Graphics::Gdi::HDC) -> bool) -> Result<Shot, String> {
        // SAFETY: the DCs are made, used and released here; the bitmap goes to the Shot, which deletes it.
        unsafe {
            let screen = GetDC(std::ptr::null_mut());
            let dc = CreateCompatibleDC(screen);
            let bmp = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(dc, bmp);
            let ok = !bmp.is_null() && draw(dc, screen);
            SelectObject(dc, old);
            DeleteDC(dc);
            ReleaseDC(std::ptr::null_mut(), screen);
            let shot = Shot { bmp, w, h };
            if ok { Ok(shot) } else { Err("Windows gave no picture of the screen (it may be locked)".into()) }
        }
    }

    impl Shot {
        /// left, top, width, height in screen pixels.
        pub fn take([x, y, w, h]: [i32; 4]) -> Result<Self, String> {
            let (w, h) = (w.max(1), h.max(1));
            // SAFETY: both DCs are valid for the call.
            painted(w, h, |dc, screen| unsafe { BitBlt(dc, 0, 0, w, h, screen, x, y, SRCCOPY) != 0 })
        }

        /// The picture as a file in memory, its longer side at most `longest`.
        pub fn encode(&self, longest: i32, kind: Kind) -> Result<Vec<u8>, String> {
            let scale = f64::from(longest) / f64::from(self.w.max(self.h));
            if scale < 1.0 {
                let side = |n: i32| ((f64::from(n) * scale).round() as i32).max(1);
                let (w, h) = (side(self.w), side(self.h));
                let small = painted(w, h, |dc, screen| {
                    // SAFETY: a second DC holds this picture for the call.
                    unsafe {
                        let from = CreateCompatibleDC(screen);
                        let old = SelectObject(from, self.bmp);
                        SetStretchBltMode(dc, HALFTONE);
                        let ok = StretchBlt(dc, 0, 0, w, h, from, 0, 0, self.w, self.h, SRCCOPY) != 0;
                        SelectObject(from, old);
                        DeleteDC(from);
                        ok
                    }
                })?;
                return small.encode(longest, kind);
            }
            static START: Once = Once::new();
            START.call_once(|| {
                let mut token = 0usize;
                let input = GdiplusStartupInput { GdiplusVersion: 1, DebugEventCallback: 0, SuppressBackgroundThread: 0, SuppressExternalCodecs: 0 };
                // SAFETY: starts GDI+ for this process; more than one start is allowed.
                unsafe { GdiplusStartup(&mut token, &input, std::ptr::null_mut()) };
            });
            let failed = || "The picture of the screen could not be saved in memory".to_string();
            // SAFETY: every object is checked before use and released here; the stream owns its memory
            // until its Release (third entry of every COM object's table).
            unsafe {
                let mut image = std::ptr::null_mut();
                if GdipCreateBitmapFromHBITMAP(self.bmp, std::ptr::null_mut(), &mut image) != 0 || image.is_null() {
                    return Err(failed());
                }
                let mut stream = std::ptr::null_mut();
                let mut out = Err(failed());
                if CreateStreamOnHGlobal(std::ptr::null_mut(), 1, &mut stream) == 0 {
                    let mut mem = std::ptr::null_mut();
                    let saved = GdipSaveImageToStream(image as *mut GpImage, stream, if kind == Kind::Png { &PNG } else { &JPEG }, std::ptr::null()) == 0;
                    if saved && GetHGlobalFromStream(stream, &mut mem) == 0 {
                        // Query exact bytes written via IStream::Seek(0, STREAM_SEEK_CUR, &mut pos) (vtable slot 5)
                        // so trailing GlobalSize heap slack is never included.
                        let vtbl = *(stream as *const *const usize);
                        let seek: unsafe extern "system" fn(*mut core::ffi::c_void, i64, u32, *mut u64) -> i32 = std::mem::transmute(*vtbl.add(5));
                        let mut exact_len = 0u64;
                        let have_len = seek(stream, 0, 1, &mut exact_len) == 0;
                        let at = GlobalLock(mem) as *const u8;
                        if !at.is_null() {
                            let cap = GlobalSize(mem);
                            out = if have_len {
                                let n = (exact_len as usize).min(cap);
                                Ok(std::slice::from_raw_parts(at, n).to_vec())
                            } else {
                                Ok(whole(std::slice::from_raw_parts(at, cap), kind))
                            };
                            GlobalUnlock(mem);
                        }
                    }
                    let table = *(stream as *const *const unsafe extern "system" fn(*mut core::ffi::c_void) -> u32);
                    (*table.add(2))(stream);
                }
                GdipDisposeImage(image as *mut GpImage);
                out
            }
        }
    }

    /// The memory block is larger than the file in it: cut after the file's own end mark.
    fn whole(block: &[u8], kind: Kind) -> Vec<u8> {
        let (mark, after): (&[u8], usize) = if kind == Kind::Png { (b"IEND", 8) } else { (&[0xFF, 0xD9], 2) };
        let end = block.windows(mark.len()).rposition(|w| w == mark).map_or(block.len(), |i| (i + after).min(block.len()));
        block[..end].to_vec()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn test_a_picture_is_a_whole_png_or_jpeg_of_the_asked_size() {
            let shot = painted(400, 200, |_, _| true).unwrap();
            let png = shot.encode(100, Kind::Png).unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n") && png.ends_with(&[0xAE, 0x42, 0x60, 0x82]), "cut right after its end");
            assert_eq!((&png[16..20], &png[20..24]), (&100u32.to_be_bytes()[..], &50u32.to_be_bytes()[..]));
            assert_eq!(&shot.encode(4000, Kind::Png).unwrap()[16..20], &400u32.to_be_bytes(), "never enlarged");
            let jpg = shot.encode(100, Kind::Jpeg).unwrap();
            assert!(jpg.starts_with(&[0xFF, 0xD8]) && jpg.ends_with(&[0xFF, 0xD9]));
        }
    }
}

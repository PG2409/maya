//! Desktop shell for `sri app`: Maya in its own window (Edge app mode with a separate profile, so
//! no browser tabs, history or extensions mix in) plus a tray icon to reopen or quit it, and a
//! Ctrl+Shift+Space hotkey that pops a small always-on-top "Ask Maya" window over any app.
//!
//! shortcut: Edge `--app` window + Win32 tray instead of Tauri v2; move to Tauri once the user
//! approves downloading its crates and the npm toolchain.

use std::path::{Path, PathBuf};

fn edge_path() -> Option<PathBuf> {
    ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"]
        .iter()
        .filter_map(std::env::var_os)
        .map(|d| PathBuf::from(d).join(r"Microsoft\Edge\Application\msedge.exe"))
        .find(|p| p.is_file())
}

/// Window title the page sets in quick mode; the hotkey finds the window by it.
pub const QUICK_TITLE: &str = "Ask Maya";
const QUICK_SIZE: (i32, i32) = (440, 620);
/// How solid that window is, of 255: the app behind it shows through, its words stay easy to read.
/// shortcut: the whole window, words too, has one strength; only-the-background needs a window that is not Edge's.
const GLASS: u8 = 205;

/// Opens Maya's window. The profile lives under Maya's data root, separate from the user's browser.
pub fn open_window(url: &str, root: &Path) -> Result<(), String> {
    launch(url, root, (1280, 860))
}

/// The small "Ask Maya" window: the same app, chat only (`?quick=1`).
pub fn open_quick(url: &str, root: &Path) -> Result<(), String> {
    launch(&quick_url(url), root, QUICK_SIZE)
}

fn quick_url(url: &str) -> String {
    format!("{}/?quick=1", url.trim_end_matches('/'))
}

/// Bottom-right corner of the work area (left, top, right, bottom), 16 px in, never off-screen.
fn corner(work: (i32, i32, i32, i32), (w, h): (i32, i32)) -> (i32, i32) {
    ((work.2 - w - 16).max(work.0), (work.3 - h - 16).max(work.1))
}

fn launch(url: &str, root: &Path, (w, h): (i32, i32)) -> Result<(), String> {
    let edge = edge_path().ok_or_else(|| format!("Microsoft Edge was not found; open {url} in a browser"))?;
    std::process::Command::new(edge)
        .arg(format!("--app={url}"))
        .arg(format!("--user-data-dir={}", root.join("webview").display()))
        .args(["--no-first-run", "--no-default-browser-check", &format!("--window-size={w},{h}")])
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not start Edge: {e}"))
}

#[cfg(windows)]
mod tray {
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use crate::maya::hud::Chat;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromRect, MONITORINFO, MONITOR_DEFAULTTONEAREST};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, VK_ESCAPE, VK_SPACE};
    use windows_sys::Win32::UI::Shell::{Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow, DispatchMessageW, EnumWindows,
        GetCursorPos, GetForegroundWindow, GetMessageW, GetWindowLongW, GetWindowPlacement, GetWindowTextW, IsIconic, IsWindowVisible, IsZoomed, LoadIconW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW,
        SetForegroundWindow, SetLayeredWindowAttributes, SetProcessDPIAware, SetWindowLongW, SetWindowPos, ShowWindow, SystemParametersInfoW, TrackPopupMenu, TranslateMessage, GWL_EXSTYLE, HWND_TOPMOST, IDI_APPLICATION, MF_STRING, MSG,
        LWA_ALPHA, SPI_GETWORKAREA, SWP_SHOWWINDOW, SW_MINIMIZE, SW_RESTORE, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, WM_APP, WM_HOTKEY, WM_LBUTTONUP,
        WINDOWPLACEMENT, WM_RBUTTONUP, WNDCLASSW, WS_EX_LAYERED,
    };

    const WM_TRAY: u32 = WM_APP + 1;
    const ID_OPEN: usize = 1;
    const ID_QUIT: usize = 2;
    const ID_ASK: usize = 3;
    const HOTKEY: i32 = 1;
    const STOP_KEY: i32 = 2;
    /// Windows sends this message when the taskbar starts again (after Explorer crashed); every tray icon is gone then.
    static TASKBAR_CREATED: OnceLock<u32> = OnceLock::new();
    static TARGET: OnceLock<(String, PathBuf)> = OnceLock::new();
    static STOP_ALL: OnceLock<super::StopAll> = OnceLock::new();

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn open() {
        if let Some((url, root)) = TARGET.get() {
            if let Err(e) = super::open_window(url, root) {
                eprintln!("{e}");
            }
        }
    }

    unsafe extern "system" fn match_quick(hwnd: HWND, found: LPARAM) -> windows_sys::core::BOOL {
        let mut buf = [0u16; 64];
        // SAFETY: buf is valid for its length; `found` is the &mut HWND passed by find_quick.
        unsafe {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if String::from_utf16_lossy(&buf[..n.max(0) as usize]) == super::QUICK_TITLE {
                *(found as *mut HWND) = hwnd;
                return 0;
            }
        }
        1
    }

    fn find_quick() -> Option<HWND> {
        let mut found: HWND = std::ptr::null_mut();
        // SAFETY: the callback only writes through the pointer while EnumWindows runs.
        unsafe { EnumWindows(Some(match_quick), &mut found as *mut HWND as LPARAM) };
        (!found.is_null()).then_some(found)
    }

    /// Screen pixels per logical pixel (this process is DPI-aware, so Win32 sizes are physical).
    fn scale() -> f32 {
        use windows_sys::Win32::Graphics::Gdi::{GetDC, GetDeviceCaps, ReleaseDC, LOGPIXELSX};
        // SAFETY: the screen DC is borrowed and released here.
        unsafe {
            let dc = GetDC(std::ptr::null_mut());
            let dpi = GetDeviceCaps(dc, LOGPIXELSX as i32);
            ReleaseDC(std::ptr::null_mut(), dc);
            if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 }
        }
    }

    /// The quick window, the place it has or comes back to, and whether it fills the screen.
    pub fn chat() -> (Chat, [i32; 4], bool) {
        let Some(hwnd) = find_quick() else { return (Chat::Closed, [0; 4], false) };
        // SAFETY: hwnd came from EnumWindows; an all-zero WINDOWPLACEMENT with its length set is valid.
        unsafe {
            let mut p: WINDOWPLACEMENT = std::mem::zeroed();
            p.length = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
            GetWindowPlacement(hwnd, &mut p);
            let r = p.rcNormalPosition;
            (if IsIconic(hwnd) != 0 { Chat::Folded } else { Chat::Open }, [r.left, r.top, r.right, r.bottom], IsZoomed(hwnd) != 0)
        }
    }

    /// The part of the screen nearest to `r` that apps may use.
    pub fn work_area(r: [i32; 4]) -> Option<[i32; 4]> {
        let r = RECT { left: r[0], top: r[1], right: r[2], bottom: r[3] };
        // SAFETY: r and the info struct are valid for the calls.
        unsafe {
            let mut info: MONITORINFO = std::mem::zeroed();
            info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            let ok = GetMonitorInfoW(MonitorFromRect(&r, MONITOR_DEFAULTTONEAREST), &mut info) != 0;
            ok.then_some([info.rcWork.left, info.rcWork.top, info.rcWork.right, info.rcWork.bottom])
        }
    }

    /// Folds the quick window; a zoomed one goes back to its own size first, so it opens small again.
    pub fn fold_quick(zoomed: bool) {
        let Some(hwnd) = find_quick() else { return };
        // SAFETY: hwnd came from EnumWindows.
        unsafe {
            if zoomed {
                ShowWindow(hwnd, SW_RESTORE);
            }
            ShowWindow(hwnd, SW_MINIMIZE);
        }
    }

    /// Pins the quick window on top of every app, bottom-right, see-through, and gives it the keyboard.
    fn pin(hwnd: HWND) {
        let mut work = RECT { left: 0, top: 0, right: 1280, bottom: 800 };
        let s = scale();
        let size = ((super::QUICK_SIZE.0 as f32 * s) as i32, (super::QUICK_SIZE.1 as f32 * s) as i32);
        // SAFETY: `work` is a valid RECT for SPI_GETWORKAREA; hwnd came from EnumWindows.
        unsafe {
            SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut RECT as *mut core::ffi::c_void, 0);
            let (x, y) = super::corner((work.left, work.top, work.right, work.bottom), size);
            SetWindowLongW(hwnd, GWL_EXSTYLE, GetWindowLongW(hwnd, GWL_EXSTYLE) | WS_EX_LAYERED as i32);
            SetLayeredWindowAttributes(hwnd, 0, super::GLASS, LWA_ALPHA);
            SetWindowPos(hwnd, HWND_TOPMOST, x, y, size.0, size.1, SWP_SHOWWINDOW);
            SetForegroundWindow(hwnd);
        }
    }

    /// The status pill was clicked: tuck the chat window away, or bring it back.
    pub fn toggle_quick() {
        let Some(hwnd) = find_quick() else { return ask() };
        // SAFETY: hwnd came from EnumWindows.
        unsafe {
            if IsIconic(hwnd) == 0 && GetForegroundWindow() == hwnd {
                ShowWindow(hwnd, SW_MINIMIZE);
            } else {
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd);
            }
        }
    }

    /// Hotkey or tray: bring the quick window back, or open it and pin it once Edge shows it.
    fn ask() {
        if let Some(hwnd) = find_quick() {
            // SAFETY: hwnd came from EnumWindows.
            unsafe {
                if IsIconic(hwnd) != 0 {
                    ShowWindow(hwnd, SW_RESTORE);
                }
                SetForegroundWindow(hwnd);
            }
            return;
        }
        let Some((url, root)) = TARGET.get() else { return };
        if let Err(e) = super::open_quick(url, root) {
            eprintln!("{e}");
            return;
        }
        std::thread::spawn(|| {
            for _ in 0..40 {
                std::thread::sleep(std::time::Duration::from_millis(250));
                if let Some(hwnd) = find_quick() {
                    pin(hwnd);
                    return;
                }
            }
        });
    }

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if msg == WM_HOTKEY {
            if wparam == STOP_KEY as WPARAM {
                crate::maya::hud::press_stop();
                // The tray must answer at once, whatever is locked elsewhere.
                std::thread::spawn(|| STOP_ALL.get().map(|stop| stop()));
            } else {
                ask();
            }
            return 0;
        }
        if TASKBAR_CREATED.get() == Some(&msg) {
            // SAFETY: a valid icon description for this thread's own window.
            unsafe { Shell_NotifyIconW(NIM_ADD, &icon(hwnd)) };
            return 0;
        }
        if msg != WM_TRAY {
            // SAFETY: forwarding the window's own message unchanged.
            return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
        }
        match (lparam & 0xffff) as u32 {
            WM_LBUTTONUP => open(),
            WM_RBUTTONUP => {
                let (open_w, ask_w, quit_w) = (wide("Open Maya"), wide("Ask Maya\tCtrl+Shift+Space"), wide("Quit Maya"));
                // SAFETY: the menu is created, shown and destroyed here; strings outlive the calls.
                let cmd = unsafe {
                    let menu = CreatePopupMenu();
                    AppendMenuW(menu, MF_STRING, ID_OPEN, open_w.as_ptr());
                    AppendMenuW(menu, MF_STRING, ID_ASK, ask_w.as_ptr());
                    AppendMenuW(menu, MF_STRING, ID_QUIT, quit_w.as_ptr());
                    let mut pt = POINT { x: 0, y: 0 };
                    GetCursorPos(&mut pt);
                    // Without this the menu does not close when the user clicks elsewhere.
                    SetForegroundWindow(hwnd);
                    let cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, std::ptr::null());
                    DestroyMenu(menu);
                    cmd
                };
                match usize::try_from(cmd).unwrap_or(0) {
                    ID_OPEN => open(),
                    ID_ASK => ask(),
                    // SAFETY: ends this thread's message loop.
                    ID_QUIT => unsafe { PostQuitMessage(0) },
                    _ => {}
                }
            }
            _ => {}
        }
        0
    }

    fn icon(hwnd: HWND) -> NOTIFYICONDATAW {
        // SAFETY: an all-zero NOTIFYICONDATAW is valid, and LoadIconW reads a built-in icon.
        unsafe {
            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = 1;
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.uCallbackMessage = WM_TRAY;
            nid.hIcon = LoadIconW(std::ptr::null_mut(), IDI_APPLICATION);
            for (dst, src) in nid.szTip.iter_mut().zip("Maya: click to open; Ctrl+Shift+Space to ask".encode_utf16()) {
                *dst = src;
            }
            nid
        }
    }

    /// Shows the tray icon and runs its message loop until the user picks "Quit Maya".
    pub fn run(url: String, root: PathBuf, stop_all: super::StopAll) -> Result<(), String> {
        let _ = TARGET.set((url, root));
        let _ = STOP_ALL.set(stop_all);
        let class = wide("MayaTray");
        let title = wide("Maya");
        // SAFETY: plain Win32 calls; every pointer passed is valid for the duration of its call, and
        // the structs are zero-initialised C structs (null handles, None window procedure) before use.
        unsafe {
            // Sharp text and true sizes on scaled screens (the pill and the quick window are sized here).
            SetProcessDPIAware();
            let hinst = GetModuleHandleW(std::ptr::null());
            let mut wc: WNDCLASSW = std::mem::zeroed();
            wc.lpfnWndProc = Some(wndproc);
            wc.hInstance = hinst;
            wc.lpszClassName = class.as_ptr();
            if RegisterClassW(&wc) == 0 {
                return Err("Could not register the tray window class".into());
            }
            // A window that is never shown; it only receives the tray icon's clicks.
            let hwnd = CreateWindowExW(0, class.as_ptr(), title.as_ptr(), 0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null());
            if hwnd.is_null() {
                return Err("Could not create the tray window".into());
            }
            let _ = TASKBAR_CREATED.set(RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()));
            let nid = icon(hwnd);
            if Shell_NotifyIconW(NIM_ADD, &nid) == 0 {
                DestroyWindow(hwnd);
                return Err("Could not add the tray icon".into());
            }
            if let Err(e) = crate::maya::hud::overlay::create() {
                println!("{e}; Maya works without the status pill.");
            }
            // Another app may already own the shortcut; the tray menu still opens the quick window.
            let hotkey = RegisterHotKey(hwnd, HOTKEY, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, u32::from(VK_SPACE)) != 0;
            if !hotkey {
                println!("Ctrl+Shift+Space is taken by another app; use the tray menu's \"Ask Maya\" instead.");
            }
            let stop_key = RegisterHotKey(hwnd, STOP_KEY, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, u32::from(VK_ESCAPE)) != 0;
            if !stop_key {
                println!("Ctrl+Alt+Esc is taken by another app; stop work with Stop all in Maya's window instead.");
            }
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if hotkey {
                UnregisterHotKey(hwnd, HOTKEY);
            }
            if stop_key {
                UnregisterHotKey(hwnd, STOP_KEY);
            }
            Shell_NotifyIconW(NIM_DELETE, &nid);
            DestroyWindow(hwnd);
        }
        Ok(())
    }
}

/// The status pill was clicked: show or tuck away the "Ask Maya" window.
#[cfg(windows)]
pub fn toggle_quick() {
    tray::toggle_quick()
}

#[cfg(windows)]
pub use tray::{chat, fold_quick, work_area};

/// What Ctrl+Alt+Esc does.
pub type StopAll = Box<dyn Fn() + Send + Sync>;

/// Runs the tray icon until the user quits. Blocks the calling thread.
#[cfg(windows)]
pub fn run_tray(url: String, root: PathBuf, stop_all: StopAll) -> Result<(), String> {
    tray::run(url, root, stop_all)
}

#[cfg(not(windows))]
pub fn run_tray(_url: String, _root: PathBuf, _stop_all: StopAll) -> Result<(), String> {
    Err("The tray icon needs Windows; the server keeps running in this terminal".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page and the window styles: see-through enough to notice, solid enough to read.
    #[test]
    fn test_the_quick_window_is_glass() {
        assert!((180..=225).contains(&GLASS), "{GLASS}");
    }

    #[test]
    fn test_quick_window_url_and_corner() {
        assert_eq!(quick_url("http://localhost:11435/"), "http://localhost:11435/?quick=1");
        assert_eq!(quick_url("http://localhost:11435"), "http://localhost:11435/?quick=1");
        assert_eq!(corner((0, 0, 1920, 1040), (440, 620)), (1464, 404));
        // A work area smaller than the window keeps the window's top-left on screen.
        assert_eq!(corner((100, 50, 400, 300), (440, 620)), (100, 50));
    }
}

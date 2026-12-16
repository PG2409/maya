//! Desktop shell for `sri app`: Maya in its own window (Edge app mode with a separate profile, so
//! no browser tabs, history or extensions mix in) plus a tray icon to reopen or quit it.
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

/// Opens Maya's window. The profile lives under Maya's data root, separate from the user's browser.
pub fn open_window(url: &str, root: &Path) -> Result<(), String> {
    let edge = edge_path().ok_or_else(|| format!("Microsoft Edge was not found; open {url} in a browser"))?;
    std::process::Command::new(edge)
        .arg(format!("--app={url}"))
        .arg(format!("--user-data-dir={}", root.join("webview").display()))
        .args(["--no-first-run", "--no-default-browser-check", "--window-size=1280,860"])
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not start Edge: {e}"))
}

#[cfg(windows)]
mod tray {
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Shell::{Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos,
        GetMessageW, LoadIconW, PostQuitMessage, RegisterClassW, SetForegroundWindow, TrackPopupMenu, TranslateMessage, IDI_APPLICATION,
        MF_STRING, MSG, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, WM_APP, WM_LBUTTONUP, WM_RBUTTONUP, WNDCLASSW,
    };

    const WM_TRAY: u32 = WM_APP + 1;
    const ID_OPEN: usize = 1;
    const ID_QUIT: usize = 2;
    static TARGET: OnceLock<(String, PathBuf)> = OnceLock::new();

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

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if msg != WM_TRAY {
            // SAFETY: forwarding the window's own message unchanged.
            return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
        }
        match (lparam & 0xffff) as u32 {
            WM_LBUTTONUP => open(),
            WM_RBUTTONUP => {
                let (open_w, quit_w) = (wide("Open Maya"), wide("Quit Maya"));
                // SAFETY: the menu is created, shown and destroyed here; strings outlive the calls.
                let cmd = unsafe {
                    let menu = CreatePopupMenu();
                    AppendMenuW(menu, MF_STRING, ID_OPEN, open_w.as_ptr());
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
                    // SAFETY: ends this thread's message loop.
                    ID_QUIT => unsafe { PostQuitMessage(0) },
                    _ => {}
                }
            }
            _ => {}
        }
        0
    }

    /// Shows the tray icon and runs its message loop until the user picks "Quit Maya".
    pub fn run(url: String, root: PathBuf) -> Result<(), String> {
        let _ = TARGET.set((url, root));
        let class = wide("MayaTray");
        let title = wide("Maya");
        // SAFETY: plain Win32 calls; every pointer passed is valid for the duration of its call, and
        // the structs are zero-initialised C structs (null handles, None window procedure) before use.
        unsafe {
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
            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = 1;
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.uCallbackMessage = WM_TRAY;
            nid.hIcon = LoadIconW(std::ptr::null_mut(), IDI_APPLICATION);
            for (dst, src) in nid.szTip.iter_mut().zip("Maya: click to open, right-click to quit".encode_utf16()) {
                *dst = src;
            }
            if Shell_NotifyIconW(NIM_ADD, &nid) == 0 {
                DestroyWindow(hwnd);
                return Err("Could not add the tray icon".into());
            }
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            Shell_NotifyIconW(NIM_DELETE, &nid);
            DestroyWindow(hwnd);
        }
        Ok(())
    }
}

/// Runs the tray icon until the user quits. Blocks the calling thread.
#[cfg(windows)]
pub fn run_tray(url: String, root: PathBuf) -> Result<(), String> {
    tray::run(url, root)
}

#[cfg(not(windows))]
pub fn run_tray(_url: String, _root: PathBuf) -> Result<(), String> {
    Err("The tray icon needs Windows; the server keeps running in this terminal".into())
}

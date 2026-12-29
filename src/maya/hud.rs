//! The see-through status pill at the top of the screen (desktop app), in the style of DeskDive's
//! HUD (https://github.com/lymvista/DeskDive, MIT OR Apache-2.0): colours, sizes and state words
//! follow its overlay. The "Ask Maya" window reports what it is doing; the pill shows it, and its
//! Stop and Confirm/Cancel clicks go back to that window, which acts on them through the normal API.
//! Idle, nothing is drawn; a folded "Ask Maya" window leaves a small ∞ there.

use std::sync::Mutex;
use std::time::{Duration, Instant};

const PHASES: [&str; 11] = ["ready", "muted", "mic_error", "listening", "transcribing", "thinking", "speaking", "confirm", "paused", "stopped", "off"];
/// The pill hides when the window stops reporting (closed or crashed).
const STALE: Duration = Duration::from_secs(5);
const MAX_CAPTION: usize = 300;
const MAX_SUMMARY: usize = 200;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    pub phase: String,
    pub caption: String,
    /// (proposal id, what will happen, seconds left)
    pub confirm: Option<(String, String, u64)>,
}

struct Hud {
    phase: String,
    caption: String,
    confirm: Option<(String, String, Instant)>,
    seen: Option<Instant>,
    version: u64,
    stop_seq: u64,
    /// When Stop was last pressed, to measure how long the brake takes.
    stop_at: Option<Instant>,
    pause_seq: u64,
    fold: bool,
    decisions: Vec<(String, bool)>,
}

static HUD: Mutex<Hud> =
    Mutex::new(Hud { phase: String::new(), caption: String::new(), confirm: None, seen: None, version: 0, stop_seq: 0, stop_at: None, pause_seq: 0, fold: false, decisions: Vec::new() });

fn clean(s: &str, max: usize) -> String {
    s.chars().map(|c| if c.is_control() { ' ' } else { c }).take(max).collect::<String>().trim().to_string()
}

/// The window's report. Returns how often Stop was pressed and the pill's Confirm/Cancel clicks.
pub fn report(phase: &str, caption: &str, confirm: Option<(&str, &str, u64)>) -> Result<(u64, Vec<(String, bool)>), String> {
    if !PHASES.contains(&phase) {
        return Err("unknown phase".into());
    }
    let confirm = match confirm {
        Some((id, summary, secs)) => {
            if id.is_empty() || id.len() > 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || secs > 120 {
                return Err("bad confirm".into());
            }
            Some((id.to_string(), clean(summary, MAX_SUMMARY), Instant::now() + Duration::from_secs(secs)))
        }
        None => None,
    };
    let caption = clean(caption, MAX_CAPTION);
    let mut h = HUD.lock().map_err(|_| "pill state poisoned".to_string())?;
    let same_confirm = match (&h.confirm, &confirm) {
        (Some(a), Some(b)) => a.0 == b.0,
        (None, None) => true,
        _ => false,
    };
    if h.phase != phase || h.caption != caption || !same_confirm || h.seen.is_none_or(|t| t.elapsed() >= STALE) {
        h.version += 1;
    }
    if !same_confirm {
        h.confirm = confirm;
    }
    h.phase = phase.to_string();
    h.caption = caption;
    h.seen = Some(Instant::now());
    Ok((h.stop_seq, std::mem::take(&mut h.decisions)))
}

/// Updates only the pill's phase and caption without draining pending user decisions.
pub fn update_status(phase: &str, caption: &str) -> Result<u64, String> {
    if !PHASES.contains(&phase) {
        return Err("unknown phase".into());
    }
    let caption = clean(caption, MAX_CAPTION);
    let mut h = HUD.lock().map_err(|_| "pill state poisoned".to_string())?;
    if h.phase != phase || h.caption != caption || h.seen.is_none_or(|t| t.elapsed() >= STALE) {
        h.version += 1;
    }
    h.phase = phase.to_string();
    h.caption = caption;
    h.seen = Some(Instant::now());
    Ok(h.stop_seq)
}

/// What to draw, or None when the pill should be hidden.
pub fn view() -> Option<(u64, View)> {
    let h = HUD.lock().ok()?;
    if h.phase == "off" || h.phase.is_empty() || h.seen.is_none_or(|t| t.elapsed() >= STALE) {
        return None;
    }
    let confirm = h.confirm.as_ref().map(|(id, s, end)| (id.clone(), s.clone(), end.saturating_duration_since(Instant::now()).as_secs()));
    let phase = if confirm.is_some() { "confirm".to_string() } else { h.phase.clone() };
    Some((h.version, View { phase, caption: h.caption.clone(), confirm }))
}

pub fn press_stop() {
    if let Ok(mut h) = HUD.lock() {
        h.stop_seq += 1;
        h.stop_at = Some(Instant::now());
    }
}

/// "Pause": ends the computer task like Stop, but nothing else, and the task can go on.
pub fn press_pause() {
    if let Ok(mut h) = HUD.lock() {
        h.pause_seq += 1;
        h.stop_at = Some(Instant::now());
    }
}

pub fn pauses() -> u64 {
    HUD.lock().map_or(0, |h| h.pause_seq)
}

/// How long ago Stop or Pause was pressed.
pub fn since_stop() -> Option<Duration> {
    HUD.lock().ok()?.stop_at.map(|t| t.elapsed())
}

/// How many times Stop was pressed so far.
pub fn stops() -> u64 {
    HUD.lock().map_or(0, |h| h.stop_seq)
}

/// The "Ask Maya" window was double-clicked; the overlay's thread folds it at its next look.
pub fn press_fold() {
    if let Ok(mut h) = HUD.lock() {
        h.fold = true;
    }
}

pub fn take_fold() -> bool {
    HUD.lock().is_ok_and(|mut h| std::mem::take(&mut h.fold))
}

pub fn press_decide(proposal: &str, allow: bool) {
    if let Ok(mut h) = HUD.lock() {
        h.decisions.push((proposal.to_string(), allow));
        h.confirm = None;
        h.version += 1;
    }
}

/// Whether the floating `∞` overlay should only highlight targets (`Guide`) or click/type (`Act`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlayMode {
    #[default]
    Act,
    Guide,
}

static OVERLAY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_mode(mode: OverlayMode) {
    OVERLAY_MODE.store(match mode { OverlayMode::Act => 0, OverlayMode::Guide => 1 }, std::sync::atomic::Ordering::Relaxed);
}

pub fn mode() -> OverlayMode {
    if OVERLAY_MODE.load(std::sync::atomic::Ordering::Relaxed) == 1 { OverlayMode::Guide } else { OverlayMode::Act }
}

pub fn is_guide() -> bool {
    mode() == OverlayMode::Guide
}

/// DeskDive's state words.
pub fn label(phase: &str) -> &'static str {
    match phase {
        "muted" => "Mic off",
        "mic_error" => "Microphone problem",
        "listening" => "Listening",
        "transcribing" => "Transcribing...",
        "thinking" => "Thinking...",
        "speaking" => "Speaking",
        "confirm" => "Confirm action",
        "paused" => "Paused",
        "stopped" => "Stopped",
        _ => "Ready",
    }
}

/// Rectangle in logical pixels: x, y, width, height.
pub type Rect = [f32; 4];

#[derive(Debug, PartialEq)]
pub struct Layout {
    pub w: f32,
    pub h: f32,
    pub stop: Option<Rect>,
    pub confirm: Option<Rect>,
    pub cancel: Option<Rect>,
}

/// The "Ask Maya" window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Chat {
    Closed,
    Open,
    /// Minimised: the mark stands for it.
    Folded,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Card,
    /// What Maya is doing, with Stop.
    Pill,
    /// The small sign.
    Mark,
}

/// What belongs on the screen now. `small`: the user folded it, so work shows as the mark too.
pub fn shape(v: Option<&View>, chat: Chat, small: bool) -> Option<Shape> {
    if v.is_some_and(|v| v.confirm.is_some()) {
        return Some(Shape::Card);
    }
    let busy = v.is_some_and(|v| is_busy(&v.phase));
    let says = busy || v.is_some_and(|v| !v.caption.is_empty());
    match chat {
        Chat::Open => None,
        _ if says && !small => Some(Shape::Pill),
        Chat::Closed if !busy => None,
        _ => Some(Shape::Mark),
    }
}

fn is_busy(phase: &str) -> bool {
    matches!(phase, "listening" | "transcribing" | "thinking" | "speaking")
}

pub const PILL_H: f32 = 44.0;
pub const CARD_W: f32 = 460.0;
const STOP_W: f32 = 68.0;

/// Pill: 44 tall, 234-448 wide, growing with the text; Stop on the right while Maya is busy.
/// Card (an action waiting for an OK): title, the action, then Confirm and Cancel at the bottom.
pub fn layout(phase: &str, text_w: f32, card_text_h: Option<f32>) -> Layout {
    if let (true, Some(th)) = (phase == "confirm", card_text_h) {
        let h = 18.0 + 22.0 + 8.0 + th + 16.0 + 36.0 + 18.0;
        let by = h - 18.0 - 36.0;
        return Layout {
            w: CARD_W,
            h,
            stop: None,
            confirm: Some([CARD_W - 18.0 - 96.0, by, 96.0, 36.0]),
            cancel: Some([CARD_W - 18.0 - 96.0 - 8.0 - 88.0, by, 88.0, 36.0]),
        };
    }
    let busy = is_busy(phase);
    let right = if busy { STOP_W + 6.0 } else { 10.0 };
    let w = (5.0 + 32.0 + 8.0 + text_w + 14.0 + right).clamp(234.0, 448.0);
    Layout { w, h: PILL_H, stop: busy.then_some([w - 6.0 - STOP_W, 6.0, STOP_W, 32.0]), confirm: None, cancel: None }
}

/// The small sign.
pub fn mark() -> Layout {
    Layout { w: PILL_H, h: PILL_H, stop: None, confirm: None, cancel: None }
}

/// Where a drawing `w` pixels wide goes on the screen (left, top, right, bottom) at `scale`.
pub fn top_middle(work: [i32; 4], w: i32, scale: f32) -> (i32, i32) {
    (work[0] + (work[2] - work[0] - w) / 2, work[1] + (18.0 * scale) as i32)
}

/// What a click does: whether it is small afterwards, and whether the window opens or closes.
/// On the mark, one click opens the folded window; a double click on the pill shrinks it to the mark.
pub fn pill_click(small: bool, double: bool, chat: Chat) -> (bool, bool) {
    (!small && double, if small { chat == Chat::Folded } else { !double })
}

pub fn hit(r: &Option<Rect>, x: f32, y: f32) -> bool {
    r.is_some_and(|[rx, ry, rw, rh]| x >= rx && x < rx + rw && y >= ry && y < ry + rh)
}

/// What a press lands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Stop,
    Confirm,
    Cancel,
    Pill,
}

/// The card can appear under a cursor that is already clicking elsewhere (DeskDive's arming delay).
pub const CONFIRM_ARM: Duration = Duration::from_millis(700);

pub fn target(l: &Layout, card: bool, x: f32, y: f32) -> Option<Target> {
    if card {
        return if hit(&l.confirm, x, y) {
            Some(Target::Confirm)
        } else if hit(&l.cancel, x, y) {
            Some(Target::Cancel)
        } else {
            None
        };
    }
    Some(if hit(&l.stop, x, y) { Target::Stop } else { Target::Pill })
}

/// Confirm is the person's own: a click some program made does not reach it, Maya's included.
pub fn by_hand(t: Option<Target>, hardware: bool) -> Option<Target> {
    t.filter(|t| hardware || *t != Target::Confirm)
}

/// A click counts only when it was pressed and released on the same button, and Confirm only once
/// the card has been on screen long enough to be read.
pub fn accept(down: Option<Target>, up: Option<Target>, card_age: Duration) -> Option<Target> {
    match (down, up) {
        (Some(d), Some(u)) if d == u && (u != Target::Confirm || card_age >= CONFIRM_ARM) => Some(u),
        _ => None,
    }
}

#[cfg(windows)]
pub mod overlay {
    //! Per-pixel transparent, always-on-top, never-focused window drawn with GDI+ (part of Windows),
    //! hidden from screen captures so Maya's own screen reading never sees it.
    use super::{accept, by_hand, is_busy, label, layout, mark, pill_click, press_decide, press_stop, shape, take_fold, target, top_middle, view, Chat, Layout, Shape, Target, View, PILL_H};
    use crate::maya::desktop;
    use std::cell::{Cell, RefCell};
    use std::time::Instant;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, GetDeviceCaps, ReleaseDC, SelectObject, AC_SRC_ALPHA, AC_SRC_OVER,
        BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, LOGPIXELSX,
    };
    use windows_sys::Win32::Graphics::GdiPlus::*;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetDoubleClickTime;
    use windows_sys::Win32::UI::Input::{GetCurrentInputMessageSource, IMO_HARDWARE, INPUT_MESSAGE_SOURCE};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, KillTimer, RegisterClassW, SetTimer, SetWindowDisplayAffinity, ShowWindow, SystemParametersInfoW, UpdateLayeredWindow,
        MA_NOACTIVATE, SPI_GETWORKAREA, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_TIMER,
        CS_DBLCLKS, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };

    // DeskDive's palette (src/overlay/render.rs), as GDI+ ARGB.
    const INK: u32 = 0xFFF4F1EA;
    const MUTED: u32 = 0xFFC2BFB8;
    const ACCENT: u32 = 0xFFD94E28;
    const AMBER: u32 = 0xFFFFD394;
    const COAL: u32 = 0xFF141518;
    const STOP_TEXT: u32 = 0xFFFFB69C;
    const CANCEL_BG: u32 = 0xFF353539;
    // See-through glass instead of DeskDive's 94%, so the screen shows through (the user asked for it).
    const FACE: u32 = 0x73141518;
    const CARD_FACE: u32 = 0xDC141518;
    const FAINT: u32 = 0x18141518;
    const RIM: u32 = 0x59747477;
    /// Around light signs, so they can be read on a white page too.
    const EDGE: u32 = 0x99141518;
    const STOP_BG: u32 = 0x40D94E28;
    const PIXEL_FORMAT_32BPP_PARGB: i32 = 0xE200B;
    /// Largest drawing in logical pixels; the window shows only the part in use.
    const MAX_W: f32 = 470.0;
    const MAX_H: f32 = 260.0;

    struct Surface {
        dc: HDC,
        bmp: HBITMAP,
        bits: *mut u8,
        w: i32,
        h: i32,
    }

    impl Drop for Surface {
        fn drop(&mut self) {
            // SAFETY: owns both the memory DC and the DIB bitmap created in `surface()`.
            unsafe {
                if !self.dc.is_null() {
                    DeleteDC(self.dc);
                }
                if !self.bmp.is_null() {
                    DeleteObject(self.bmp);
                }
            }
        }
    }

    thread_local! {
        static SCALE: Cell<f32> = const { Cell::new(1.0) };
        /// What is on the screen: report, seconds left and shape.
        static LAST: Cell<Option<Drawn>> = const { Cell::new(None) };
        static SHOWN: RefCell<Option<(Layout, View, Shape)>> = const { RefCell::new(None) };
        static SURFACE: RefCell<Option<Surface>> = const { RefCell::new(None) };
        static DOWN: Cell<Option<Target>> = const { Cell::new(None) };
        static SMALL: Cell<bool> = const { Cell::new(false) };
        /// The proposal on the card and when it first appeared.
        static CARD_SINCE: RefCell<Option<(String, Instant)>> = const { RefCell::new(None) };
    }

    type Drawn = (u64, u64, Shape);

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Creates the hidden pill window on this (message-loop) thread; it shows itself when a report comes in.
    pub fn create() -> Result<HWND, String> {
        let class = wide("MayaHud");
        // SAFETY: plain Win32/GDI+ setup with valid pointers that outlive each call.
        unsafe {
            let hinst = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null());
            let mut token = 0usize;
            let input = GdiplusStartupInput { GdiplusVersion: 1, DebugEventCallback: 0, SuppressBackgroundThread: 0, SuppressExternalCodecs: 0 };
            if GdiplusStartup(&mut token, &input, std::ptr::null_mut()) != Ok {
                return Err("Could not start Windows drawing (GDI+)".into());
            }
            let screen = GetDC(std::ptr::null_mut());
            let dpi = if screen.is_null() { 0 } else { GetDeviceCaps(screen, LOGPIXELSX as i32) };
            if !screen.is_null() {
                ReleaseDC(std::ptr::null_mut(), screen);
            }
            SCALE.set(if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 });
            let mut wc: WNDCLASSW = std::mem::zeroed();
            wc.style = CS_DBLCLKS;
            wc.lpfnWndProc = Some(wndproc);
            wc.hInstance = hinst;
            wc.lpszClassName = class.as_ptr();
            RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                class.as_ptr(),
                class.as_ptr(),
                WS_POPUP,
                0,
                0,
                1,
                1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                return Err("Could not create the status pill".into());
            }
            SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            SetTimer(hwnd, 1, 100, None);
            Result::Ok(hwnd)
        }
    }

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_TIMER if wparam == CLICK => pill(hwnd, false),
            WM_TIMER => tick(hwnd),
            // The second press of a double click on the pill. On a button it is one more press.
            WM_LBUTTONDBLCLK if at(lparam) == Some(Target::Pill) => pill(hwnd, true),
            WM_LBUTTONDBLCLK => DOWN.set(at(lparam)),
            // Clicking the pill must not take the keyboard from the app the user is in.
            WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
            WM_LBUTTONDOWN => DOWN.set(at(lparam)),
            WM_LBUTTONUP => click(hwnd, at(lparam)),
            // SAFETY: forwarding the window's own message unchanged.
            _ => return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
        0
    }

    /// What the mouse is on, from a client-area lParam (physical pixels; drawing starts at 1,1).
    fn at(lparam: LPARAM) -> Option<Target> {
        let s = SCALE.get();
        let (x, y) = ((lparam & 0xffff) as i16 as f32 / s - 1.0, ((lparam >> 16) & 0xffff) as i16 as f32 / s - 1.0);
        by_hand(SHOWN.with_borrow(|shown| shown.as_ref().and_then(|(l, v, _)| target(l, v.confirm.is_some(), x, y))), from_hardware())
    }

    /// Whether the message being handled came from a real mouse, not from `SendInput` or another program.
    fn from_hardware() -> bool {
        let mut from = INPUT_MESSAGE_SOURCE { deviceType: 0, originId: 0 };
        // SAFETY: `from` is a valid out pointer.
        unsafe { GetCurrentInputMessageSource(&mut from) != 0 && from.originId == IMO_HARDWARE }
    }

    /// The timer that waits to see whether a click becomes a double click.
    const CLICK: usize = 2;

    fn pill(hwnd: HWND, double: bool) {
        // SAFETY: hwnd is this thread's own window; ending a timer that isn't set does nothing.
        unsafe { KillTimer(hwnd, CLICK) };
        let (small, open) = pill_click(on_mark(), double, desktop::chat().0);
        SMALL.set(small);
        if open {
            desktop::toggle_quick();
        }
    }

    fn on_mark() -> bool {
        SHOWN.with_borrow(|s| matches!(s, Some((_, _, Shape::Mark))))
    }

    fn click(hwnd: HWND, up: Option<Target>) {
        let age = CARD_SINCE.with_borrow(|c| c.as_ref().map_or(std::time::Duration::ZERO, |(_, t)| t.elapsed()));
        let Some(t) = accept(DOWN.take(), up, age) else { return };
        let id = SHOWN.with_borrow(|s| s.as_ref().and_then(|(_, v, _)| v.confirm.as_ref().map(|c| c.0.clone())));
        match (t, id) {
            (Target::Confirm, Some(id)) => press_decide(&id, true),
            (Target::Cancel, Some(id)) => press_decide(&id, false),
            (Target::Stop, _) => press_stop(),
            // Nothing else can happen to the mark, so it need not wait for a second click.
            (Target::Pill, _) if on_mark() => pill(hwnd, false),
            // SAFETY: hwnd is this thread's own window.
            (Target::Pill, _) => {
                unsafe { SetTimer(hwnd, CLICK, GetDoubleClickTime(), None) };
            }
            _ => {}
        }
    }

    fn tick(hwnd: HWND) {
        let (mut chat, zoomed) = desktop::chat();
        // A double click on the window's title bar would fill the screen with it: that folds it too.
        if (take_fold() || zoomed) && chat == Chat::Open {
            desktop::fold_quick(zoomed);
            SMALL.set(true);
            chat = Chat::Folded;
        } else if chat == Chat::Open {
            SMALL.set(false);
        }
        let seen = view();
        let Some(shape) = shape(seen.as_ref().map(|s| &s.1), chat, SMALL.get()) else {
            LAST.set(None);
            if SHOWN.with_borrow(|s| s.is_some()) {
                SHOWN.set(None);
                // SAFETY: hwnd is this thread's own window.
                unsafe { ShowWindow(hwnd, SW_HIDE) };
            }
            return;
        };
        let (version, v) = seen.unwrap_or_default();
        let secs = v.confirm.as_ref().map_or(0, |c| c.2);
        let now = Some((version, secs, shape));
        if LAST.get() == now {
            return;
        }
        if paint(hwnd, shape, v).is_ok() {
            LAST.set(now);
        } else {
            eprintln!("status pill: paint failed");
        }
    }

    fn surface(s: f32) -> Result<(HDC, *mut u8, i32, i32), String> {
        SURFACE.with_borrow_mut(|slot| {
            if let Some(sf) = slot {
                return Result::Ok((sf.dc, sf.bits, sf.w, sf.h));
            }
            let (w, h) = ((MAX_W * s).ceil() as i32, (MAX_H * s).ceil() as i32);
            // SAFETY: a top-down 32-bit DIB selected into its own memory DC; both live for the process.
            unsafe {
                let mut bi: BITMAPINFO = std::mem::zeroed();
                bi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
                bi.bmiHeader.biWidth = w;
                bi.bmiHeader.biHeight = -h;
                bi.bmiHeader.biPlanes = 1;
                bi.bmiHeader.biBitCount = 32;
                let dc = CreateCompatibleDC(std::ptr::null_mut());
                let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
                let bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
                if bmp.is_null() || bits.is_null() {
                    DeleteDC(dc);
                    return Err("Could not allocate the pill picture".into());
                }
                SelectObject(dc, bmp);
                *slot = Some(Surface { dc, bmp, bits: bits as *mut u8, w, h });
                Result::Ok((dc, bits as *mut u8, w, h))
            }
        })
    }

    /// GDI+ objects freed when dropped.
    struct G(*mut GpGraphics);
    impl Drop for G {
        fn drop(&mut self) {
            // SAFETY: created by GdipGetImageGraphicsContext and used only through this wrapper.
            unsafe { GdipDeleteGraphics(self.0) };
        }
    }

    fn rounded(x: f32, y: f32, w: f32, h: f32, r: f32) -> *mut GpPath {
        let mut p = std::ptr::null_mut();
        let d = (2.0 * r).min(w).min(h);
        // SAFETY: builds a closed path; the caller deletes it.
        unsafe {
            GdipCreatePath(FillModeAlternate, &mut p);
            GdipAddPathArc(p, x, y, d, d, 180.0, 90.0);
            GdipAddPathArc(p, x + w - d, y, d, d, 270.0, 90.0);
            GdipAddPathArc(p, x + w - d, y + h - d, d, d, 0.0, 90.0);
            GdipAddPathArc(p, x, y + h - d, d, d, 90.0, 90.0);
            GdipClosePathFigure(p);
        }
        p
    }

    struct Ink {
        g: *mut GpGraphics,
        s: f32,
        semibold: *mut GpFontFamily,
        regular: *mut GpFontFamily,
        one_line: *mut GpStringFormat,
        wrap: *mut GpStringFormat,
    }

    impl Ink {
        fn fill_round(&self, [x, y, w, h]: [f32; 4], r: f32, color: u32) {
            let s = self.s;
            let p = rounded(x * s, y * s, w * s, h * s, r * s);
            let mut b = std::ptr::null_mut();
            // SAFETY: brush and path are created and deleted here.
            unsafe {
                GdipCreateSolidFill(color, &mut b);
                GdipFillPath(self.g, b as *mut GpBrush, p);
                GdipDeleteBrush(b as *mut GpBrush);
                GdipDeletePath(p);
            }
        }
        fn stroke_round(&self, [x, y, w, h]: [f32; 4], r: f32, color: u32, width: f32) {
            let s = self.s;
            let p = rounded(x * s, y * s, w * s, h * s, r * s);
            let mut pen = std::ptr::null_mut();
            // SAFETY: pen and path are created and deleted here.
            unsafe {
                GdipCreatePen1(color, width * s, UnitPixel, &mut pen);
                GdipDrawPath(self.g, pen, p);
                GdipDeletePen(pen);
                GdipDeletePath(p);
            }
        }
        fn circle(&self, cx: f32, cy: f32, r: f32, color: u32, stroke: Option<f32>) {
            let s = self.s;
            // SAFETY: brush/pen created and deleted here.
            unsafe {
                if let Some(wd) = stroke {
                    let mut pen = std::ptr::null_mut();
                    GdipCreatePen1(color, wd * s, UnitPixel, &mut pen);
                    GdipDrawEllipse(self.g, pen, (cx - r) * s, (cy - r) * s, 2.0 * r * s, 2.0 * r * s);
                    GdipDeletePen(pen);
                } else {
                    let mut b = std::ptr::null_mut();
                    GdipCreateSolidFill(color, &mut b);
                    GdipFillEllipse(self.g, b as *mut GpBrush, (cx - r) * s, (cy - r) * s, 2.0 * r * s, 2.0 * r * s);
                    GdipDeleteBrush(b as *mut GpBrush);
                }
            }
        }
        fn line(&self, x1: f32, y1: f32, x2: f32, y2: f32, color: u32, wd: f32) {
            let s = self.s;
            let mut pen = std::ptr::null_mut();
            // SAFETY: pen created and deleted here.
            unsafe {
                GdipCreatePen1(color, wd * s, UnitPixel, &mut pen);
                GdipSetPenStartCap(pen, LineCapRound);
                GdipSetPenEndCap(pen, LineCapRound);
                GdipDrawLine(self.g, pen, x1 * s, y1 * s, x2 * s, y2 * s);
                GdipDeletePen(pen);
            }
        }
        /// Text with a dark edge.
        fn edged(&self, text: &str, size: f32, color: u32, [x, y, w, h]: [f32; 4]) {
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-0.7, -0.7), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7)] {
                self.text(text, true, size, EDGE, [x + dx, y + dy, w, h], false);
            }
            self.text(text, true, size, color, [x, y, w, h], false);
        }
        fn font(&self, bold: bool, size: f32) -> *mut GpFont {
            let mut f = std::ptr::null_mut();
            // SAFETY: the family outlives the font; the caller deletes the font.
            unsafe { GdipCreateFont(if bold { self.semibold } else { self.regular }, size * self.s, FontStyleRegular, UnitPixel, &mut f) };
            f
        }
        /// Width and height (logical) of text in a box `max_w` wide.
        fn measure(&self, text: &str, bold: bool, size: f32, max_w: f32, wrap: bool) -> (f32, f32) {
            let t: Vec<u16> = text.encode_utf16().collect();
            let f = self.font(bold, size);
            let rect = RectF { X: 0.0, Y: 0.0, Width: max_w * self.s, Height: 1000.0 };
            let mut out = RectF::default();
            // SAFETY: text, font and format are valid for the call; the font is deleted after.
            unsafe {
                GdipMeasureString(self.g, t.as_ptr(), t.len() as i32, f, &rect, if wrap { self.wrap } else { self.one_line }, &mut out, std::ptr::null_mut(), std::ptr::null_mut());
                GdipDeleteFont(f);
            }
            (out.Width / self.s, out.Height / self.s)
        }
        fn text(&self, text: &str, bold: bool, size: f32, color: u32, [x, y, w, h]: [f32; 4], wrap: bool) {
            let s = self.s;
            let t: Vec<u16> = text.encode_utf16().collect();
            let f = self.font(bold, size);
            let rect = RectF { X: x * s, Y: y * s, Width: w * s, Height: h * s };
            let mut b = std::ptr::null_mut();
            // SAFETY: text, font, format and brush are valid for the call and freed after.
            unsafe {
                GdipCreateSolidFill(color, &mut b);
                GdipDrawString(self.g, t.as_ptr(), t.len() as i32, f, &rect, if wrap { self.wrap } else { self.one_line }, b as *mut GpBrush);
                GdipDeleteBrush(b as *mut GpBrush);
                GdipDeleteFont(f);
            }
        }
    }

    /// Draws into this thread's picture: its DC, pixels (32-bit BGRA rows of `bw`) and what is where.
    fn render(shape: Shape, v: &View) -> Result<(HDC, *mut u8, i32, i32, Layout), String> {
        let s = SCALE.get();
        let (dc, bits, bw, bh) = surface(s)?;
        // SAFETY: clears the DIB this thread owns (bw*bh 32-bit pixels).
        unsafe { std::ptr::write_bytes(bits, 0, (bw * bh * 4) as usize) };
        let mut bmp = std::ptr::null_mut();
        let mut g = std::ptr::null_mut();
        // SAFETY: a GDI+ bitmap over the DIB's memory (premultiplied alpha, what layered windows expect).
        unsafe {
            if GdipCreateBitmapFromScan0(bw, bh, bw * 4, PIXEL_FORMAT_32BPP_PARGB, bits, &mut bmp) != Ok {
                return Err("Could not draw the pill".into());
            }
            GdipGetImageGraphicsContext(bmp as *mut GpImage, &mut g);
            GdipSetSmoothingMode(g, SmoothingModeAntiAlias);
            GdipSetTextRenderingHint(g, TextRenderingHintAntiAlias);
        }
        let layout = {
            let _g = G(g);
            let mut ink = Ink { g, s, semibold: std::ptr::null_mut(), regular: std::ptr::null_mut(), one_line: std::ptr::null_mut(), wrap: std::ptr::null_mut() };
            let (semi, reg) = (wide("Segoe UI Semibold"), wide("Segoe UI"));
            // SAFETY: font families and formats are created here and deleted at the end of this block.
            unsafe {
                GdipCreateFontFamilyFromName(semi.as_ptr(), std::ptr::null_mut(), &mut ink.semibold);
                if ink.semibold.is_null() {
                    GdipCreateFontFamilyFromName(reg.as_ptr(), std::ptr::null_mut(), &mut ink.semibold);
                }
                GdipCreateFontFamilyFromName(reg.as_ptr(), std::ptr::null_mut(), &mut ink.regular);
                GdipCreateStringFormat(StringFormatFlagsNoWrap, 0, &mut ink.one_line);
                GdipSetStringFormatTrimming(ink.one_line, StringTrimmingEllipsisCharacter);
                GdipSetStringFormatLineAlign(ink.one_line, StringAlignmentCenter);
                GdipCreateStringFormat(0, 0, &mut ink.wrap);
                GdipSetStringFormatTrimming(ink.wrap, StringTrimmingEllipsisCharacter);
            }
            let fonts_ok = !ink.semibold.is_null() && !ink.regular.is_null();
            let l = fonts_ok.then(|| draw(&ink, shape, v));
            // SAFETY: deleting what this block created (null ones were never made), on every path.
            unsafe {
                GdipDeleteStringFormat(ink.one_line);
                GdipDeleteStringFormat(ink.wrap);
                if !ink.semibold.is_null() {
                    GdipDeleteFontFamily(ink.semibold);
                }
                if !ink.regular.is_null() {
                    GdipDeleteFontFamily(ink.regular);
                }
            }
            l
        };
        // SAFETY: the GDI+ bitmap only wrapped the DIB memory, which stays; its graphics is gone.
        unsafe { GdipDisposeImage(bmp as *mut GpImage) };
        Result::Ok((dc, bits, bw, bh, layout.ok_or("Segoe UI is missing")?))
    }

    fn size(l: &Layout) -> (i32, i32) {
        let s = SCALE.get();
        (((l.w + 2.0) * s).ceil() as i32, ((l.h + 2.0) * s).ceil() as i32)
    }

    /// The drawing's pixels (BGRA, premultiplied), width and height.
    #[cfg(test)]
    pub fn picture(shape: Shape, v: &View) -> Result<(Vec<u8>, i32, i32), String> {
        let mut token = 0usize;
        let input = GdiplusStartupInput { GdiplusVersion: 1, DebugEventCallback: 0, SuppressBackgroundThread: 0, SuppressExternalCodecs: 0 };
        // SAFETY: starts GDI+ for this process, as `create` does.
        unsafe { GdiplusStartup(&mut token, &input, std::ptr::null_mut()) };
        let (_, bits, bw, _, l) = render(shape, v)?;
        let (w, h) = size(&l);
        // SAFETY: the picture is MAX_W by MAX_H, larger than any layout, and lives as long as this thread.
        let px = (0..h).flat_map(|y| unsafe { std::slice::from_raw_parts(bits.add((y * bw * 4) as usize), (w * 4) as usize).to_vec() }).collect();
        Result::Ok((px, w, h))
    }

    fn paint(hwnd: HWND, shape: Shape, v: View) -> Result<(), String> {
        let s = SCALE.get();
        let (dc, _, bw, bh, layout) = render(shape, &v)?;
        let (w, h) = size(&layout);
        let mut work = RECT { left: 0, top: 0, right: 1280, bottom: 800 };
        // SAFETY: valid RECT for SPI_GETWORKAREA; DCs and structs are valid for the layered update.
        unsafe {
            SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut RECT as *mut core::ffi::c_void, 0);
            let (x, y) = top_middle([work.left, work.top, work.right, work.bottom], w, s);
            let pos = POINT { x, y };
            let size = SIZE { cx: w.min(bw), cy: h.min(bh) };
            let src = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION { BlendOp: AC_SRC_OVER as u8, BlendFlags: 0, SourceConstantAlpha: 255, AlphaFormat: AC_SRC_ALPHA as u8 };
            let screen = GetDC(std::ptr::null_mut());
            UpdateLayeredWindow(hwnd, screen, &pos, &size, dc, &src, 0, &blend, ULW_ALPHA);
            ReleaseDC(std::ptr::null_mut(), screen);
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }
        let card = v.confirm.as_ref().map(|c| c.0.clone());
        CARD_SINCE.with_borrow_mut(|since| match (card, since.as_ref()) {
            (Some(id), Some((old, _))) if *old == id => {}
            (Some(id), _) => *since = Some((id, Instant::now())),
            (None, _) => *since = None,
        });
        SHOWN.set(Some((layout, v, shape)));
        Result::Ok(())
    }

    /// Draws the pill or the confirm card at (1,1) and returns where its buttons are.
    fn draw(ink: &Ink, shape: Shape, v: &View) -> Layout {
        if let (Shape::Card, Some((_, summary, secs))) = (shape, &v.confirm) {
            let (_, th) = ink.measure(summary, false, 14.0, super::CARD_W - 36.0, true);
            let th = th.min(120.0);
            let l = layout("confirm", 0.0, Some(th));
            let card = [1.0, 1.0, l.w, l.h];
            ink.fill_round(card, 18.0, CARD_FACE);
            ink.stroke_round([2.0, 2.0, l.w - 2.0, l.h - 2.0], 17.0, ACCENT, 2.0);
            ink.text(label("confirm"), true, 16.0, INK, [19.0, 19.0, l.w - 36.0, 22.0], false);
            ink.text(summary, false, 14.0, MUTED, [19.0, 49.0, l.w - 36.0, th + 2.0], true);
            for (r, bg, fg, word) in [(l.confirm, INK, COAL, "Confirm"), (l.cancel, CANCEL_BG, INK, "Cancel")] {
                if let Some([x, y, w, h]) = r {
                    ink.fill_round([x + 1.0, y + 1.0, w, h], 10.0, bg);
                    let (tw, _) = ink.measure(word, true, 14.0, w, false);
                    ink.text(word, true, 14.0, fg, [x + 1.0 + (w - tw) / 2.0, y + 1.0, tw + 2.0, h], false);
                }
            }
            ink.text(&format!("Cancels in {secs}s"), false, 13.0, AMBER, [19.0, l.h - 18.0 - 36.0 + 1.0, 140.0, 36.0], false);
            return l;
        }
        if shape == Shape::Mark {
            let l = mark();
            // Nearly clear, but not fully: Windows passes clicks through pixels that are.
            ink.fill_round([1.0, 1.0, l.w, l.h], PILL_H / 2.0, FAINT);
            let (tw, _) = ink.measure("\u{221e}", true, 28.0, PILL_H, false);
            ink.edged("\u{221e}", 28.0, match v.phase.as_str() {
                p if is_busy(p) => ACCENT,
                "muted" => MUTED,
                _ => INK,
            }, [1.0 + (PILL_H - tw) / 2.0, 0.0, tw + 2.0, l.h]);
            return l;
        }
        let words = if v.caption.is_empty() { label(&v.phase).to_string() } else { v.caption.clone() };
        let (tw, _) = ink.measure(&words, true, 14.0, 340.0, false);
        let l = layout(&v.phase, tw.min(340.0), None);
        ink.fill_round([1.0, 1.0, l.w, PILL_H], PILL_H / 2.0, FACE);
        ink.stroke_round([1.0, 1.0, l.w, PILL_H], PILL_H / 2.0, RIM, 1.0);
        // The orb: DeskDive's per-state mark, centred in the 32 px control at x=5.
        let (cx, cy) = (1.0 + 5.0 + 16.0, 1.0 + PILL_H / 2.0);
        match v.phase.as_str() {
            "listening" | "speaking" => {
                let mid = if v.caption.is_empty() { INK } else { ACCENT };
                ink.line(cx - 5.0, cy - 3.0, cx - 5.0, cy + 3.0, INK, 2.4);
                ink.line(cx, cy - 6.0, cx, cy + 6.0, mid, 2.4);
                ink.line(cx + 5.0, cy - 3.0, cx + 5.0, cy + 3.0, INK, 2.4);
            }
            "thinking" | "transcribing" => {
                ink.circle(cx, cy, 6.0, ACCENT, None);
                ink.line(cx - 2.5, cy, cx + 2.5, cy, INK, 1.6);
            }
            "paused" => {
                ink.line(cx - 3.5, cy - 5.5, cx - 3.5, cy + 5.5, AMBER, 2.8);
                ink.line(cx + 3.5, cy - 5.5, cx + 3.5, cy + 5.5, AMBER, 2.8);
            }
            "stopped" => ink.circle(cx, cy, 5.0, MUTED, None),
            "mic_error" => ink.circle(cx, cy, 5.0, AMBER, None),
            _ => ink.circle(cx, cy, 5.0, INK, Some(1.8)),
        }
        let text_right = l.stop.map_or(l.w - 10.0, |r| r[0] - 8.0);
        ink.edged(&words, 14.0, INK, [1.0 + 45.0, 1.0, (text_right - 45.0).max(10.0), PILL_H]);
        if let Some([x, y, w, h]) = l.stop {
            ink.fill_round([x + 1.0, y + 1.0, w, h], 16.0, STOP_BG);
            ink.fill_round([x + 1.0 + 12.0, y + 1.0 + 11.0, 10.0, 10.0], 2.0, ACCENT);
            ink.edged("Stop", 14.0, STOP_TEXT, [x + 1.0 + 28.0, y + 1.0, w - 30.0, h]);
        }
        l
    }
}

/// Tests that use the one pill of this process.
#[cfg(test)]
pub static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pill_layout_grows_with_text_and_shows_stop_only_when_busy() {
        let idle = layout("ready", 40.0, None);
        assert_eq!((idle.w, idle.h, idle.stop), (234.0, PILL_H, None));
        let busy = layout("thinking", 200.0, None);
        assert_eq!(busy.w, 5.0 + 32.0 + 8.0 + 200.0 + 14.0 + 74.0);
        assert!(hit(&busy.stop, busy.w - 30.0, 20.0) && !hit(&busy.stop, 10.0, 20.0));
        assert_eq!(layout("speaking", 2000.0, None).w, 448.0);
        let card = layout("confirm", 0.0, Some(40.0));
        assert_eq!(card.w, CARD_W);
        let (c, x) = (card.confirm.unwrap_or_default(), card.cancel.unwrap_or_default());
        assert!(x[0] + x[2] < c[0], "Cancel sits left of Confirm without overlap");
        assert_eq!(c[1] + c[3] + 18.0, card.h);
    }

    fn seen(phase: &str, caption: &str) -> View {
        View { phase: phase.into(), caption: caption.into(), confirm: None }
    }

    #[test]
    fn test_nothing_is_drawn_while_maya_is_idle_except_the_mark_of_a_folded_window() {
        let ready = seen("ready", "");
        for small in [false, true] {
            for chat in [Chat::Closed, Chat::Open] {
                assert_eq!(shape(Some(&ready), chat, small), None, "no \"Ready\" on the screen");
                assert_eq!(shape(None, chat, small), None);
            }
            assert_eq!(shape(Some(&ready), Chat::Folded, small), Some(Shape::Mark));
            // A page in a minimised window soon stops reporting: the mark must stay.
            assert_eq!(shape(None, Chat::Folded, small), Some(Shape::Mark));
        }
    }

    #[test]
    fn test_work_shows_stop_unless_the_window_shows_it_or_the_user_folded_it() {
        for phase in ["listening", "thinking", "speaking"] {
            let v = seen(phase, "x");
            assert_eq!(shape(Some(&v), Chat::Closed, false), Some(Shape::Pill), "a task from Maya's main window");
            assert_eq!(shape(Some(&v), Chat::Folded, false), Some(Shape::Pill));
            assert_eq!(shape(Some(&v), Chat::Open, false), None, "the window itself shows it");
            assert_eq!(shape(Some(&v), Chat::Folded, true), Some(Shape::Mark));
        }
        assert_eq!(shape(Some(&seen("ready", "Done: opened Edge")), Chat::Folded, false), Some(Shape::Pill), "how a task ended");
        let mut v = seen("confirm", "");
        v.confirm = Some(("ab".into(), "Open Notepad".into(), 9));
        for chat in [Chat::Closed, Chat::Open, Chat::Folded] {
            assert_eq!(shape(Some(&v), chat, true), Some(Shape::Card), "a question is never folded away");
        }
    }

    #[test]
    fn test_a_double_click_folds_and_a_click_on_the_mark_opens() {
        assert_eq!(pill_click(false, false, Chat::Folded), (false, true), "a click on the bar opens chat, as before");
        assert_eq!(pill_click(false, true, Chat::Folded), (true, false));
        for double in [false, true] {
            assert_eq!(pill_click(true, double, Chat::Folded), (false, true));
            assert_eq!(pill_click(true, double, Chat::Closed), (false, false), "no window to open: the bar comes back");
            assert_eq!(pill_click(true, double, Chat::Open), (false, false), "the second half of a double click must not close it again");
        }
        assert_eq!(target(&mark(), false, 20.0, 20.0), Some(Target::Pill));
    }

    #[test]
    fn test_everything_sits_at_the_top_middle() {
        assert_eq!(top_middle([0, 0, 1920, 1040], 58, 1.25), (931, 22));
        assert_eq!(top_middle([100, 40, 1100, 900], 50, 1.0), (575, 58));
    }

    #[test]
    fn test_the_fold_click_is_handed_on_once() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        press_fold();
        assert!(take_fold() && !take_fold());
    }

    /// What the overlay really draws: see-through, and readable on white as well as on black.
    #[cfg(windows)]
    #[test]
    fn test_the_drawings_are_see_through() {
        let work = seen("thinking", "Using your computer");
        for (shape, v, name) in [(Shape::Mark, seen("ready", ""), "mark"), (Shape::Pill, work, "pill")] {
            let (px, w, h) = overlay::picture(shape, &v).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(px.len(), (w * h * 4) as usize);
            if let Some(dir) = std::env::var_os("MAYA_DRAWINGS") {
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{w}x{h}.bgra")), &px).unwrap_or_else(|e| panic!("{e}"));
            }
            let alpha = |lo: u8, hi: u8| px.as_chunks::<4>().0.iter().filter(|p| (lo..=hi).contains(&p[3])).count() as f32 / (w * h) as f32;
            assert!(alpha(0, 150) > 0.7, "{name}: most of it lets the screen through, {}", alpha(0, 150));
            assert!(alpha(230, 255) > 0.02, "{name}: its signs do not");
            let bright = px.as_chunks::<4>().0.iter().any(|p| p[3] > 230 && p[0] > 200 && p[1] > 200);
            let dark = px.as_chunks::<4>().0.iter().any(|p| p[3] > 150 && p[0] < 60 && p[1] < 60);
            assert!(bright && dark, "{name}: light signs with a dark edge");
        }
    }

    #[test]
    fn test_only_deliberate_clicks_count() {
        let card = layout("confirm", 0.0, Some(40.0));
        let [cx, cy, ..] = card.confirm.unwrap_or_default();
        let on_confirm = target(&card, true, cx + 5.0, cy + 5.0);
        assert_eq!(on_confirm, Some(Target::Confirm));
        assert_eq!(target(&card, true, 5.0, 5.0), None, "the card's text is not a button");
        let late = CONFIRM_ARM + Duration::from_millis(1);
        assert_eq!(accept(on_confirm, on_confirm, late), Some(Target::Confirm));
        assert_eq!(accept(on_confirm, on_confirm, Duration::from_millis(100)), None, "Confirm right after the card appeared");
        assert_eq!(accept(None, on_confirm, late), None, "press began before the card was there");
        assert_eq!(accept(Some(Target::Cancel), on_confirm, late), None, "pressed on Cancel, released on Confirm");
        assert_eq!(accept(Some(Target::Cancel), Some(Target::Cancel), Duration::ZERO), Some(Target::Cancel), "Cancel needs no wait");
        let pill = layout("thinking", 100.0, None);
        assert_eq!(target(&pill, false, pill.w - 20.0, 20.0), Some(Target::Stop));
        assert_eq!(target(&pill, false, 30.0, 20.0), Some(Target::Pill));
    }

    #[test]
    fn test_reports_are_checked_and_clicks_come_back_once() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(report("dance", "", None).is_err());
        assert!(report("confirm", "", Some(("not-hex!", "x", 30))).is_err());
        assert!(report("confirm", "", Some(("abc", "x", 999))).is_err());
        let (stop0, _) = report("listening", "hello\u{7}world", None).unwrap_or_default();
        assert_eq!(view().map(|(_, v)| v.caption), Some("hello world".to_string()));
        press_stop();
        report("confirm", "", Some(("ab12", "Open Notepad", 30))).unwrap_or_default();
        assert_eq!(view().map(|(_, v)| v.phase), Some("confirm".to_string()));
        press_decide("ab12", true);
        let (stop1, decided) = report("thinking", "", None).unwrap_or_default();
        assert_eq!(stop1, stop0 + 1);
        assert_eq!(decided, vec![("ab12".to_string(), true)]);
        assert!(report("thinking", "", None).unwrap_or_default().1.is_empty(), "a click is handed out once");
        report("off", "", None).unwrap_or_default();
        assert_eq!(view(), None);
    }

    #[test]
    fn test_a_click_made_by_a_program_never_confirms() {
        assert_eq!(by_hand(Some(Target::Confirm), true), Some(Target::Confirm));
        assert_eq!(by_hand(Some(Target::Confirm), false), None);
        assert_eq!(by_hand(Some(Target::Stop), false), Some(Target::Stop), "stopping is always allowed");
        assert_eq!(by_hand(Some(Target::Cancel), false), Some(Target::Cancel));
    }

    #[test]
    fn test_every_microphone_state_has_its_own_words() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let states = ["muted", "mic_error", "listening", "transcribing", "thinking", "speaking"];
        let words: std::collections::BTreeSet<_> = states.iter().map(|p| label(p)).collect();
        assert_eq!(words.len(), states.len(), "{words:?}");
        for p in states {
            assert!(report(p, "", None).is_ok(), "{p}");
        }
        let error = seen("mic_error", "No microphone found. Plug one in");
        assert_eq!(shape(Some(&error), Chat::Closed, false), Some(Shape::Pill), "how to get it back is shown");
        assert_eq!(shape(Some(&seen("muted", "")), Chat::Folded, false), Some(Shape::Mark), "a muted microphone does not nag");
        report("off", "", None).unwrap_or_default();
    }

    #[test]
    fn test_a_pause_is_no_stop() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (s, p) = (stops(), pauses());
        press_pause();
        assert_eq!((stops(), pauses()), (s, p + 1));
        assert!(since_stop().is_some_and(|d| d < Duration::from_secs(5)));
    }

    #[test]
    fn test_hud_guide_vs_act_toggle() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        set_mode(OverlayMode::Act);
        assert_eq!(mode(), OverlayMode::Act);
        assert!(!is_guide());
        set_mode(OverlayMode::Guide);
        assert_eq!(mode(), OverlayMode::Guide);
        assert!(is_guide());
        set_mode(OverlayMode::Act);
    }

    #[test]
    fn test_paused_phase_is_accepted_and_labelled() {
        let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(label("paused"), "Paused");
        report("paused", "You took over", None).expect("paused phase must be accepted");
        assert_eq!(view().map(|(_, v)| v.phase), Some("paused".to_string()));
        report("off", "", None).unwrap_or_default();
    }
}

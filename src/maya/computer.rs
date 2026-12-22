//! Desktop actions the user asks for by voice or text: "open downloads", "open notepad",
//! "open github.com", "search the web for rust traits". The whole request must match a fixed
//! allowlist, parsed on this laptop. The model never picks or runs an action, and nothing runs
//! until the user sees what will happen and allows it once.

use crate::maya::jobs::url_encode;

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// A known folder: (label, Windows shell folder name).
    Folder(&'static str, &'static str),
    /// A known app: (label, program, argument).
    App(&'static str, &'static str, &'static str),
    /// An http(s) address, opened in the default browser.
    Url(String),
    /// A web search, opened in the default browser.
    Search(String),
    /// Read the words on the screen and the open windows' titles, for the next answer only.
    Screen,
    /// Use the mouse and keyboard, step by step, to finish this task (see `control`).
    Control(String),
}

pub const HELP: &str = "I can open a folder (Downloads, Documents, Desktop, Pictures, Music, Videos), an app (Notepad, Calculator, Paint, File Explorer, Settings), a website (open example.com), a web search (search the web for ...) look at your screen (what's on my screen?) or do a task with your mouse and keyboard (use my computer to ...).";

const CONTROL_PREFIXES: [&str; 13] = [
    "use my computer to ", "use the computer to ", "use my pc to ", "use my laptop to ", "take control and ", "take control to ",
    "take over and ", "take over to ", "control my computer and ", "control my computer to ", "on my computer, ",
    "do this on my computer: ", "do it on my computer: ",
];

const SCREEN_VERBS: [&str; 9] = ["see ", "look at ", "read ", "check ", "what's on ", "whats on ", "what is on ", "describe ", "what do you see on "];
const SCREEN_NOUNS: [&str; 6] = ["my screen", "my desktop", "the screen", "my display", "my computer screen", "this screen"];
/// Longest screen text handed to the model.
pub const SCREEN_CHARS: usize = 3000;

const FOLDERS: [(&str, &str, &str); 6] = [
    ("downloads", "Downloads", "Downloads"),
    ("documents", "Documents", "Personal"),
    ("desktop", "Desktop", "Desktop"),
    ("pictures", "Pictures", "My Pictures"),
    ("music", "Music", "My Music"),
    ("videos", "Videos", "My Video"),
];

const APPS: [(&str, &str, &str, &str); 8] = [
    ("notepad", "Notepad", "notepad.exe", ""),
    ("calculator", "Calculator", "calc.exe", ""),
    ("calc", "Calculator", "calc.exe", ""),
    ("paint", "Paint", "mspaint.exe", ""),
    ("file explorer", "File Explorer", "explorer.exe", ""),
    ("explorer", "File Explorer", "explorer.exe", ""),
    ("files", "File Explorer", "explorer.exe", ""),
    ("settings", "Settings", "explorer.exe", "ms-settings:"),
];

const MAX_URL: usize = 300;
const FILE_EXTS: [&str; 24] = [
    "pdf", "doc", "docx", "txt", "csv", "xls", "xlsx", "ppt", "pptx", "png", "jpg", "jpeg", "gif", "mp3", "mp4", "zip", "exe", "py", "js", "rs", "md", "json", "html", "cpp",
];
const MAX_QUERY: usize = 200;

/// The action this whole request asks for, or None (then it is an ordinary chat message).
pub fn parse(text: &str) -> Option<Action> {
    let mut t = text.trim().trim_end_matches(['.', '!', '?']).trim();
    for p in ["hi ", "hey ", "hello ", "please ", "maya, ", "maya ", "can you ", "could you ", "do you ", "please "] {
        t = strip_prefix_ci(t, p).unwrap_or(t).trim_start();
    }
    for s in [" please", " for me"] {
        t = strip_suffix_ci(t, s).unwrap_or(t).trim_end();
    }
    if let Some(task) = CONTROL_PREFIXES.iter().find_map(|p| strip_prefix_ci(t, p)) {
        let task = task.trim();
        return (!task.is_empty() && task.chars().count() <= crate::maya::control::MAX_TASK_CHARS).then(|| Action::Control(task.to_string()));
    }
    if let Some(rest) = SCREEN_VERBS.iter().find_map(|v| strip_prefix_ci(t, v)) {
        return SCREEN_NOUNS.iter().any(|n| rest.trim().eq_ignore_ascii_case(n)).then_some(Action::Screen);
    }
    for p in ["search the web for ", "search online for ", "search google for ", "web search ", "google "] {
        if let Some(q) = strip_prefix_ci(t, p) {
            let q = q.trim();
            return (!q.is_empty() && q.chars().count() <= MAX_QUERY).then(|| Action::Search(q.to_string()));
        }
    }
    let rest = ["open up ", "open ", "launch ", "start ", "go to "].iter().find_map(|v| strip_prefix_ci(t, v))?.trim();
    let mut target = rest;
    for p in ["my ", "the "] {
        target = strip_prefix_ci(target, p).unwrap_or(target);
    }
    for s in [" folder", " app", " application", " website", " site"] {
        target = strip_suffix_ci(target, s).unwrap_or(target);
    }
    let key = target.trim().to_ascii_lowercase();
    if let Some((_, label, shell)) = FOLDERS.iter().find(|f| f.0 == key) {
        return Some(Action::Folder(label, shell));
    }
    if let Some((_, label, prog, arg)) = APPS.iter().find(|a| a.0 == key) {
        return Some(Action::App(label, prog, arg));
    }
    web_address(target.trim()).map(Action::Url)
}

/// What the user is asked to allow.
pub fn describe(a: &Action) -> String {
    match a {
        Action::Folder(label, _) => format!("Open your {label} folder"),
        Action::App(label, ..) => format!("Open {label}"),
        Action::Url(u) => format!("Open {u} in your browser"),
        Action::Search(q) => format!("Search the web for \u{201c}{q}\u{201d} in your browser"),
        Action::Screen => "Look at your screen: read its words and the names of open windows, on this laptop only, for one answer".into(),
        Action::Control(t) => format!("Use your mouse and keyboard to: {t} (up to {} steps; press Esc to stop)", crate::maya::control::MAX_STEPS),
    }
}

/// The address the browser will visit; None for actions that stay on this laptop.
pub fn address(a: &Action) -> Option<String> {
    match a {
        Action::Url(u) => Some(u.clone()),
        Action::Search(q) => Some(format!("https://duckduckgo.com/?q={}", url_encode(q))),
        _ => None,
    }
}

/// Runs the action. Programs get their argument directly, never through a shell.
pub fn run(a: &Action) -> Result<(), String> {
    if !cfg!(windows) {
        return Err("Desktop actions work on Windows only".into());
    }
    let (program, arg) = match a {
        Action::Folder(_, shell) => ("explorer.exe", format!("shell:{shell}")),
        Action::App(_, prog, arg) => (*prog, arg.to_string()),
        Action::Url(_) | Action::Search(_) => ("explorer.exe", address(a).unwrap_or_default()),
        Action::Screen => return Err("Use read_screen for this".into()),
        Action::Control(_) => return Err("Use control::run_task for this".into()),
    };
    let mut cmd = std::process::Command::new(program);
    if !arg.is_empty() {
        cmd.arg(arg);
    }
    let mut child = cmd.spawn().map_err(|e| format!("Could not start {program}: {e}"))?;
    // Reap it in the background; the app it opened keeps running on its own.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

// Primary screen at full resolution (DPI-aware), recognised by the OCR built into Windows. The
// picture stays in memory and is never written to disk; only the text comes back.
const SCREEN_PS: &str = "$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; \
Add-Type -AssemblyName System.Windows.Forms, System.Drawing, System.Runtime.WindowsRuntime; \
Add-Type -Name Dpi -Namespace Maya -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetProcessDPIAware();'; \
$null = [Maya.Dpi]::SetProcessDPIAware(); \
'Open windows:'; Get-Process | Where-Object { $_.MainWindowTitle } | ForEach-Object { '- ' + $_.MainWindowTitle }; \
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; \
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height; \
$g = [System.Drawing.Graphics]::FromImage($bmp); $g.CopyFromScreen($b.Left, $b.Top, 0, 0, $bmp.Size); $g.Dispose(); \
$ms = New-Object System.IO.MemoryStream; $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Bmp); $bmp.Dispose(); $ms.Position = 0; \
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]; \
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]; \
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; \
function Wait-Op($op, $type) { $task = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $null = $task.Wait(-1); $task.Result }; \
$ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms); \
$dec = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder]); \
$sb = Wait-Op ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); \
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); \
if (-not $eng) { throw 'No Windows text-recognition language is installed' }; \
$r = Wait-Op ($eng.RecognizeAsync($sb)) ([Windows.Media.Ocr.OcrResult]); \
'Words on the screen:'; $r.Lines | ForEach-Object { $_.Text }";

/// What is on the screen right now, as text: open window titles, then the words seen on screen.
/// shortcut: words only (Windows OCR), no pictures or layout; use a local vision model once the user approves downloading one.
pub fn read_screen() -> Result<String, String> {
    if !cfg!(windows) {
        return Err("Reading the screen works on Windows only".into());
    }
    let text = powershell(SCREEN_PS, 20).map_err(|e| if e.contains("too long") { "Reading the screen took too long".to_string() } else { "Could not read the screen".to_string() })?;
    tidy_screen(&text).ok_or_else(|| "No words could be read on the screen".into())
}

/// Runs a fixed PowerShell script (never user text) and returns what it printed, or an error
/// when it fails or runs past `secs`.
pub fn powershell(script: &str, secs: u64) -> Result<String, String> {
    let mut child = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("Could not start PowerShell: {e}"))?;
    let mut out = child.stdout.take().ok_or("PowerShell gave no output")?;
    // Read while it runs, so a full pipe can never stall it.
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = std::io::Read::read_to_end(&mut out, &mut buf);
        buf
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    let status = loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(st) => break st,
            None if std::time::Instant::now() > deadline => {
                let _ = child.kill();
                return Err("PowerShell took too long".into());
            }
            None => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    };
    let text = String::from_utf8_lossy(&reader.join().unwrap_or_default()).into_owned();
    if !status.success() {
        return Err("PowerShell failed".into());
    }
    Ok(text)
}

/// Trims blank lines and caps the length; None when no words were read.
fn tidy_screen(raw: &str) -> Option<String> {
    let text = raw.lines().map(str::trim_end).filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join("\n");
    let seen = text.split_once("Words on the screen:").is_some_and(|(_, w)| !w.trim().is_empty());
    seen.then(|| text.chars().take(SCREEN_CHARS).collect())
}

/// "example.com/docs" or "https://example.com": an http(s) address with a plain host name.
fn web_address(s: &str) -> Option<String> {
    if s.is_empty() || s.len() > MAX_URL || s.chars().any(|c| c.is_whitespace() || "\"'<>\\^`{}|".contains(c)) || !s.is_ascii() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    let (scheme, rest) = if lower.starts_with("https://") {
        ("https://", &s[8..])
    } else if lower.starts_with("http://") {
        ("http://", &s[7..])
    } else if lower.contains("://") {
        return None;
    } else {
        ("https://", s)
    };
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let host = rest[..host_end].to_ascii_lowercase();
    // "open report.pdf" means a file, not a website; a full https:// address still works.
    if !scheme_given(&lower) && FILE_EXTS.iter().any(|e| host.ends_with(&format!(".{e}"))) {
        return None;
    }
    let labels: Vec<&str> = host.split('.').collect();
    let tld = labels.last().copied().unwrap_or("");
    let ok = labels.len() >= 2
        && labels.iter().all(|l| !l.is_empty() && l.len() <= 63 && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        && tld.len() >= 2
        && tld.bytes().all(|b| b.is_ascii_alphabetic());
    ok.then(|| format!("{scheme}{host}{}", &rest[host_end..]))
}

fn scheme_given(lower: &str) -> bool {
    lower.starts_with("https://") || lower.starts_with("http://")
}

fn strip_prefix_ci<'a>(s: &'a str, p: &str) -> Option<&'a str> {
    (s.len() >= p.len() && s.is_char_boundary(p.len()) && s[..p.len()].eq_ignore_ascii_case(p)).then(|| &s[p.len()..])
}

fn strip_suffix_ci<'a>(s: &'a str, p: &str) -> Option<&'a str> {
    let cut = s.len().checked_sub(p.len())?;
    (s.is_char_boundary(cut) && s[cut..].eq_ignore_ascii_case(p)).then(|| &s[..cut])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_whole_allowlisted_requests_become_actions() {
        assert_eq!(parse("Open downloads"), Some(Action::Folder("Downloads", "Downloads")));
        assert_eq!(parse("please open my Documents folder."), Some(Action::Folder("Documents", "Personal")));
        assert_eq!(parse("launch the calculator app"), Some(Action::App("Calculator", "calc.exe", "")));
        assert_eq!(parse("Maya, open settings please"), Some(Action::App("Settings", "explorer.exe", "ms-settings:")));
        assert_eq!(parse("open GitHub.com/rust-lang"), Some(Action::Url("https://github.com/rust-lang".into())));
        assert_eq!(parse("open https://notes.md"), Some(Action::Url("https://notes.md".into())));
        assert_eq!(parse("go to http://example.org?q=1"), Some(Action::Url("http://example.org?q=1".into())));
        assert_eq!(parse("search the web for Rust traits"), Some(Action::Search("Rust traits".into())));
        assert_eq!(address(&Action::Search("a&b c".into())).as_deref(), Some("https://duckduckgo.com/?q=a%26b+c"));

        // Ordinary messages stay chat, and nothing outside the allowlist runs.
        for chat in [
            "open the report.pdf and summarise it",
            "what is the meaning of local llm?",
            "open cmd",
            "open powershell",
            "open C:\\Windows\\System32",
            "open file:///C:/secret.txt",
            "open javascript:alert(1)",
            "open https://user@evil.com",
            "open example.com/\"&calc",
            "open https://exa mple.com",
            "open 127.0.0.1",
            "open localhost",
            "google ",
            "start the meeting notes",
            "open report.pdf",
            "open notes.md",
        ] {
            assert_eq!(parse(chat), None, "{chat}");
        }
        assert!(describe(&parse("open notepad").unwrap_or(Action::Url(String::new()))).contains("Notepad"));
    }

    #[test]
    fn test_screen_requests_and_tidy() {
        for ask in ["hi can you see my desktop", "Can you see my screen?", "what's on my screen", "look at my screen please", "Maya, read the screen", "do you see my desktop"] {
            assert_eq!(parse(ask), Some(Action::Screen), "{ask}");
        }
        for chat in ["see my screen and delete everything", "look at my screen recorder settings", "open desktop", "read my email"] {
            assert_ne!(parse(chat), Some(Action::Screen), "{chat}");
        }
        assert_eq!(parse("open desktop"), Some(Action::Folder("Desktop", "Desktop")));
        assert_eq!(parse("Maya, use my computer to open notepad and type hello."), Some(Action::Control("open notepad and type hello".into())));
        assert_eq!(parse("take control and rename the file"), Some(Action::Control("rename the file".into())));
        assert_eq!(parse("use my computer to "), None);
        assert_eq!(parse(&format!("use my computer to {}", "x".repeat(600))), None);
        assert!(run(&Action::Control("x".into())).is_err());
        assert!(run(&Action::Screen).is_err());
        assert_eq!(tidy_screen("Open windows:\r\n- Notepad\r\n\r\nWords on the screen:\r\n  \r\n"), None);
        assert_eq!(tidy_screen("Open windows:\n- Notepad\n\nWords on the screen:\nHello  \n").as_deref(), Some("Open windows:\n- Notepad\nWords on the screen:\nHello"));
        assert_eq!(tidy_screen(&format!("Words on the screen:\n{}", "x".repeat(9000))).map(|t| t.chars().count()), Some(SCREEN_CHARS));
    }
}

//! Desktop actions the user asks for by voice or text: "open downloads", "open notepad",
//! "open github.com", "search the web for rust traits". The whole request must match a fixed
//! allowlist, parsed on this laptop. The model never picks or runs an action: Maya asks first,
//! and for personal accounts remembers opening folders, apps and websites after Allow.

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
    /// An app from the Start menu: (name, AppUserModelID). `parse` leaves the id empty;
    /// `find_app` fills it from Windows' own list, and only then is it offered.
    Installed(String, String),
    /// Top news (None) or news about a topic: opened in the browser, then read off the screen.
    News(Option<String>),
    /// A YouTube search, opened in the default browser.
    YouTube(String),
}

pub const HELP: &str = "I can open a folder (open downloads), any app on your Start menu (open WhatsApp), a website (open example.com), search the web and read you the results (search the web for ...), read today's news (give me today's news), look at your screen (what's on my screen?) or do a task with your mouse and keyboard (use my computer to ...).";

/// Polite openers removed before matching ("hi maya, can you please open ...").
const POLITE: [&str; 26] = [
    "hi ", "hey ", "hello ", "ok ", "okay ", "please ", "pls ", "maya, ", "maya ", "can you ", "could you ", "would you ", "will you ", "can u ",
    "do you ", "i want you to ", "i need you to ", "help me ", "go ahead and ", "now ", "just ", "kindly ", "your task is to ", "your job is to ",
    "you need to ", "i want to ",
];
/// Common misspellings, fixed word by word before matching ("serch youtube").
const TYPOS: [(&str, &str); 10] = [
    ("serch", "search"), ("seach", "search"), ("searh", "search"), ("sarch", "search"), ("youtub", "youtube"),
    ("whatsap", "whatsapp"), ("whatsapps", "whatsapp"), ("watsapp", "whatsapp"), ("watsap", "whatsapp"), ("whatapp", "whatsapp"),
];
/// The same, only in a request about WhatsApp: "massage" is a word of its own elsewhere.
const MESSAGE_TYPOS: [&str; 5] = ["massage", "mesage", "messege", "massege", "messgae"];
/// "open whatsapp and message me hi": opening is only the first step, so the whole task goes to computer control.
const FOLLOW_UPS: [&str; 9] = ["message ", "send ", "text ", "type ", "write ", "reply ", "msg ", "call ", "chat with "];
/// "open my browser and search for ...": the browser part is how the search happens anyway.
const VIA_BROWSER: [&str; 11] = [
    "open my browser and ", "open the browser and ", "open browser and ", "open chrome and ", "open google chrome and ", "open edge and ", "open microsoft edge and ", "open google and ", "go online and ", "use the internet to ", "use google to ",
];

const CONTROL_PREFIXES: [&str; 13] = [
    "use my computer to ", "use the computer to ", "use my pc to ", "use my laptop to ", "take control and ", "take control to ",
    "take over and ", "take over to ", "control my computer and ", "control my computer to ", "on my computer, ",
    "do this on my computer: ", "do it on my computer: ",
];

const SCREEN_VERBS: [&str; 9] = ["see ", "look at ", "read ", "check ", "what's on ", "whats on ", "what is on ", "describe ", "what do you see on "];
const SCREEN_NOUNS: [&str; 12] = [
    "my screen", "my desktop", "the screen", "my display", "my computer screen", "this screen", "my laptop screen", "my laptop", "my pc screen", "my pc", "my monitor",
    "my computer",
];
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

/// Turns the first " then " or " and then " into " and " when an opener starts the step
/// and no " and " or search word stands between them. After a search word the opener is
/// part of what to look for ("search the web for how to open a zip file then extract it").
fn join_steps(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut opener_end = None;
    for op in ["open ", "go to ", "launch ", "start "] {
        let mut from = 0;
        while let Some(rel) = lower[from..].find(op) {
            let idx = from + rel;
            let boundary = idx == 0 || matches!(lower.as_bytes()[idx - 1], b' ' | b'\t' | b',' | b':');
            if boundary {
                let end = idx + op.len();
                if opener_end.is_none_or(|cur| end < cur) {
                    opener_end = Some(end);
                }
                break;
            }
            from = idx + 1;
        }
    }
    let Some(start) = opener_end else { return text.to_string() };
    let after = &lower[start..];
    let sep = [(" and then ", 10usize), (" then ", 6usize)]
        .into_iter()
        .filter_map(|(pat, len)| after.find(pat).map(|pos| (pos, len)))
        .min_by_key(|(pos, _)| *pos);
    let Some((rel, len)) = sep else { return text.to_string() };
    // Whole words: "open media player" has no "play" in it.
    let has = |part: &str, words: &[&str]| words.iter().any(|w| format!(" {part} ").contains(&format!(" {w} ")));
    if has(&lower[..start], &["search", "find", "play", "google", "look up"]) || has(&after[..rel], &["and", "search", "find", "play"]) {
        return text.to_string();
    }
    let abs = start + rel;
    format!("{} and {}", &text[..abs], &text[abs + len..])
}

fn clean_text(text: &str) -> String {
    let fixed: String = text
        .split_whitespace()
        .map(|w| TYPOS.iter().find(|(bad, _)| w.eq_ignore_ascii_case(bad)).map_or(w, |(_, good)| good))
        .collect::<Vec<_>>()
        .join(" ")
        .replace("whats app", "whatsapp");
    let fixed = if fixed.to_ascii_lowercase().contains("whatsapp") {
        fixed.split(' ').map(|w| if MESSAGE_TYPOS.iter().any(|m| w.eq_ignore_ascii_case(m)) { "message" } else { w }).collect::<Vec<_>>().join(" ")
    } else {
        fixed
    };
    join_steps(&fixed)
}

fn strip_polite<'a>(mut t: &'a str, extra: &[&str]) -> &'a str {
    t = t.trim().trim_end_matches(['.', '!', '?']).trim();
    loop {
        let before = t;
        for p in POLITE.iter().chain(extra) {
            t = strip_prefix_ci(t, p).unwrap_or(t).trim_start();
        }
        for s in [" please", " for me", " right now", " now"] {
            t = strip_suffix_ci(t, s).unwrap_or(t).trim_end();
        }
        if t == before {
            return t;
        }
    }
}

/// Splits "open <app> and <anything>" (after joining "then" and stripping polite openers)
/// into the app name and the whole task, or None if the app name is invalid.
pub fn app_then_task(text: &str) -> Option<(String, String)> {
    let joined = clean_text(text);
    let t = strip_polite(&joined, &[]);
    let rest = ["open up ", "open ", "launch ", "start ", "go to ", "run "].iter().find_map(|v| strip_prefix_ci(t, v))?;
    let i = rest.to_ascii_lowercase().find(" and ")?;
    let after = rest[i + 5..].trim();
    if after.is_empty() || t.chars().count() > crate::maya::control::MAX_TASK_CHARS {
        return None;
    }
    let mut app = rest[..i].trim();
    for p in ["my ", "the "] {
        app = strip_prefix_ci(app, p).unwrap_or(app);
    }
    for s in [" app", " application"] {
        app = strip_suffix_ci(app, s).unwrap_or(app);
    }
    let app = app.trim();
    app_name_ok(app).then(|| (app.to_string(), t.to_string()))
}

/// The action this whole request asks for, or None (then it is an ordinary chat message).
pub fn parse(text: &str) -> Option<Action> {
    let fixed = clean_text(text);
    let t = strip_polite(&fixed, &VIA_BROWSER);
    if let Some(task) = CONTROL_PREFIXES.iter().find_map(|p| strip_prefix_ci(t, p)) {
        let task = task.trim();
        return (!task.is_empty() && task.chars().count() <= crate::maya::control::MAX_TASK_CHARS).then(|| Action::Control(task.to_string()));
    }
    if let Some(rest) = SCREEN_VERBS.iter().find_map(|v| strip_prefix_ci(t, v)) {
        return SCREEN_NOUNS.iter().any(|n| rest.trim().eq_ignore_ascii_case(n)).then_some(Action::Screen);
    }
    if let Some(q) = youtube(t) {
        return Some(Action::YouTube(q));
    }
    if let Some(n) = news(t) {
        return Some(n);
    }
    for p in ["search the web for ", "search online for ", "search google for ", "search the internet for ", "search for ", "web search ", "google ", "look up "] {
        if let Some(q) = strip_prefix_ci(t, p) {
            let q = q.trim();
            if q.eq_ignore_ascii_case("news") {
                return Some(Action::News(None));
            }
            return (!q.is_empty() && q.chars().count() <= MAX_QUERY).then(|| Action::Search(q.to_string()));
        }
    }
    // Plain "search ai ml"; "search my drive" and "search the code" are about the user's own things.
    if let Some(q) = strip_prefix_ci(t, "search ").map(str::trim) {
        let own = ["my ", "the ", "in ", "this "].iter().any(|p| strip_prefix_ci(q, p).is_some()) || q.eq_ignore_ascii_case("youtube");
        return (!own && !q.is_empty() && q.chars().count() <= MAX_QUERY).then(|| Action::Search(q.to_string()));
    }
    let messaging = FOLLOW_UPS.iter().any(|v| strip_prefix_ci(t, v).is_some()) && t.to_ascii_lowercase().contains("whatsapp");
    let rest = ["open up ", "open ", "launch ", "start ", "go to ", "run "].iter().find_map(|v| strip_prefix_ci(t, v));
    let then = rest.and_then(|r| r.to_ascii_lowercase().find(" and ").map(|i| r[i + 5..].trim_start().to_string()));
    if messaging || then.is_some_and(|after| FOLLOW_UPS.iter().any(|v| strip_prefix_ci(&after, v).is_some())) {
        return (t.chars().count() <= crate::maya::control::MAX_TASK_CHARS).then(|| Action::Control(t.to_string()));
    }
    let mut target = rest?.trim();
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
    if let Some(url) = web_address(target.trim()) {
        return Some(Action::Url(url));
    }
    app_name_ok(target.trim()).then(|| Action::Installed(target.trim().to_string(), String::new()))
}

/// "search youtube for vyuk", "open youtube and search vyuk", "play lofi on youtube", "youtube search cats".
fn youtube(t: &str) -> Option<String> {
    // A time budget ("ML videos for 3 hours") or a second request is a Learn playlist, not one search.
    if crate::maya::jobs::time_budget(t).is_some() || t.to_ascii_lowercase().contains(" also ") {
        return None;
    }
    const LEADS: [&str; 10] = [
        "open youtube and ", "go to youtube and ", "on youtube ", "in youtube ", "youtube ", "search youtube for ", "search on youtube for ", "search in youtube for ",
        "search youtube ", "search on youtube ",
    ];
    let mut q = LEADS.iter().find_map(|p| strip_prefix_ci(t, p)).map(str::trim);
    if q.is_none() {
        // "search vyuk on youtube", "play lofi on youtube"
        let inner = [" on youtube", " in youtube", " from youtube"].iter().find_map(|s| strip_suffix_ci(t, s))?;
        q = ["search for ", "search ", "play ", "find ", "look up ", "watch ", "show me "].iter().find_map(|p| strip_prefix_ci(inner, p)).map(str::trim);
    }
    let mut q = q?;
    loop {
        let before = q;
        for p in ["search for ", "search ", "for ", "play ", "find ", "watch ", "look up ", "and "] {
            q = strip_prefix_ci(q, p).unwrap_or(q).trim_start();
        }
        if q == before {
            break;
        }
    }
    let q = q.trim();
    (!q.is_empty() && !q.eq_ignore_ascii_case("search") && q.chars().count() <= MAX_QUERY).then(|| q.to_string())
}

/// "give me today's news", "what's the latest news", "news about cricket", "tell me tech news".
fn news(t: &str) -> Option<Action> {
    let mut r = t.trim().to_ascii_lowercase();
    let mut asked = false;
    loop {
        let before = r.clone();
        for p in ["give me ", "tell me ", "show me ", "get me ", "read me ", "read ", "what's ", "whats ", "what is ", "what are ", "any ", "find ", "check "] {
            if let Some(x) = r.strip_prefix(p) {
                r = x.trim_start().to_string();
                asked = true;
            }
        }
        for p in ["the ", "today's ", "todays ", "today ", "latest ", "top ", "current ", "some ", "recent ", "breaking "] {
            if let Some(x) = r.strip_prefix(p) {
                r = x.trim_start().to_string();
            }
        }
        for s in [" for today", " of today", " today", " updates", " update"] {
            if let Some(x) = r.strip_suffix(s) {
                r = x.trim_end().to_string();
            }
        }
        if r == before {
            break;
        }
    }
    if matches!(r.as_str(), "news" | "headlines" | "headline" | "news headlines") {
        return Some(Action::News(None));
    }
    let topic = ["news about ", "news on ", "news in ", "news from ", "news for ", "news of ", "headlines about ", "headlines from "]
        .iter()
        .find_map(|p| r.strip_prefix(p))
        // "tech news" only after an ask ("tell me tech news"), so "is this good news" stays chat.
        .or_else(|| r.strip_suffix(" news").filter(|x| asked && x.split_whitespace().count() <= 3))?
        .trim();
    (!topic.is_empty() && topic.chars().count() <= MAX_QUERY).then(|| Action::News(Some(topic.to_string())))
}

/// Could this be the name of an app on the Start menu? (Never a path, a file or an off-limits tool.)
fn app_name_ok(name: &str) -> bool {
    let n = name.chars().count();
    (1..=40).contains(&n)
        && name.split_whitespace().count() <= 5
        && name.chars().all(|c| c.is_alphanumeric() || " +&-'".contains(c))
        && !crate::maya::control::off_limits(name, name)
}

fn app_id_ok(id: &str) -> bool {
    !id.is_empty() && id.len() <= 300 && id.chars().all(|c| c.is_ascii_alphanumeric() || "._-!{}\\:~ ".contains(c))
}

const START_APPS_PS: &str = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-StartApps | ForEach-Object { $_.Name + \"`t\" + $_.AppID }";

/// The Start-menu app this name means, from Windows' own list; None if there is none.
pub fn find_app(name: &str) -> Option<Action> {
    let listing = powershell(START_APPS_PS, 15).ok()?;
    pick_app(name, &listing).map(|(n, id)| Action::Installed(n, id))
}

/// Exact name first, then a name starting with it, then one containing it as whole words;
/// the shortest wins ("chrome" -> "Google Chrome", "word" -> "Word", never "WordPad").
fn pick_app(want: &str, listing: &str) -> Option<(String, String)> {
    let want = want.trim().to_lowercase();
    let apps: Vec<(&str, &str)> = listing
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(n, id)| (n.trim(), id.trim()))
        .filter(|(n, id)| !n.is_empty() && app_id_ok(id) && !crate::maya::control::off_limits(n, ""))
        .collect();
    let best = |f: &dyn Fn(&str) -> bool| apps.iter().filter(|(n, _)| f(&n.to_lowercase())).min_by_key(|(n, _)| n.len()).copied();
    best(&|n| n == want)
        .or_else(|| best(&|n| n.starts_with(&format!("{want} "))))
        .or_else(|| best(&|n| format!(" {n} ").contains(&format!(" {want} "))))
        .map(|(n, id)| (n.to_string(), id.to_string()))
}

/// Actions whose result Maya reads back off the screen to answer the question.
pub fn reads_back(a: &Action) -> bool {
    matches!(a, Action::Search(_) | Action::News(_))
}

/// What the user is asked to allow.
pub fn describe(a: &Action) -> String {
    match a {
        Action::Folder(label, _) => format!("Open your {label} folder"),
        Action::App(label, ..) => format!("Open {label}"),
        Action::Url(u) => format!("Open {u} in your browser"),
        Action::Search(q) => format!("Search the web for \u{201c}{q}\u{201d} in your browser, then read the results off your screen to answer"),
        Action::News(None) => "Open today's top news in your browser, then read the headlines off your screen to answer".into(),
        Action::News(Some(t)) => format!("Open news about \u{201c}{t}\u{201d} in your browser, then read the headlines off your screen to answer"),
        Action::Installed(name, _) => format!("Open {name}"),
        Action::YouTube(q) => format!("Search YouTube for \u{201c}{q}\u{201d} in your browser"),
        Action::Screen => "Look at your screen: read its words and the names of open windows, on this laptop only, for one answer".into(),
        Action::Control(t) => format!("Use your mouse and keyboard to: {t} (up to {} steps; press Esc to stop)", crate::maya::control::MAX_STEPS),
    }
}

/// The address the browser will visit; None for actions that stay on this laptop.
pub fn address(a: &Action) -> Option<String> {
    match a {
        Action::Url(u) => Some(u.clone()),
        Action::Search(q) => Some(format!("https://duckduckgo.com/?q={}", url_encode(q))),
        Action::News(None) => Some("https://news.google.com/?hl=en".into()),
        Action::News(Some(t)) => Some(format!("https://news.google.com/search?q={}&hl=en", url_encode(t))),
        Action::YouTube(q) => Some(format!("https://www.youtube.com/results?search_query={}", url_encode(q))),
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
        Action::Url(_) | Action::Search(_) | Action::News(_) | Action::YouTube(_) => ("explorer.exe", address(a).unwrap_or_default()),
        Action::Installed(_, id) if app_id_ok(id) => ("explorer.exe", format!("shell:AppsFolder\\{id}")),
        Action::Installed(name, _) => return Err(format!("{name} was not found on this computer")),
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
            // A plain name may still be a Start-menu app; it is offered only if Windows has one.
            let unresolved = match parse(chat) {
                None => true,
                Some(Action::Installed(_, id)) => id.is_empty(),
                Some(_) => false,
            };
            assert!(unresolved, "{chat}: {:?}", parse(chat));
        }
        for tool in ["open cmd", "open powershell", "open windows terminal", "launch registry editor", "open task manager", "open C:\\x", "open notes.md"] {
            assert!(!matches!(parse(tool), Some(Action::Installed(..))), "{tool}");
        }
        assert!(describe(&parse("open notepad").unwrap_or(Action::Url(String::new()))).contains("Notepad"));
    }

    #[test]
    fn test_any_start_menu_app_news_and_friendly_asks() {
        assert_eq!(parse("can you open my whatsapp"), Some(Action::Installed("whatsapp".into(), String::new())));
        assert_eq!(parse("hey maya, could you please launch Google Chrome now"), Some(Action::Installed("Google Chrome".into(), String::new())));
        let list = "WhatsApp\t5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App\nGoogle Chrome\tChrome\nWord\tMicrosoft.Office.WINWORD.EXE.15\nWordPad\t{6D809377}\\wordpad.exe\n\
Windows PowerShell\t{1AC14E77}\\WindowsPowerShell\\v1.0\\powershell.exe\nCommand Prompt\t{1AC14E77}\\cmd.exe\nBad\tx\"; calc\n";
        assert_eq!(pick_app("whatsapp", list).map(|a| a.0).as_deref(), Some("WhatsApp"));
        assert_eq!(pick_app("chrome", list).map(|a| a.0).as_deref(), Some("Google Chrome"));
        assert_eq!(pick_app("word", list).map(|a| a.0).as_deref(), Some("Word"));
        for no in ["powershell", "windows powershell", "command prompt", "bad", "meeting notes"] {
            assert_eq!(pick_app(no, list), None, "{no}");
        }
        assert!(run(&Action::Installed("Evil".into(), "x\" & calc".into())).is_err(), "odd ids never run");

        for ask in ["can you give me today news", "give me today's news", "what's the latest news", "news", "open my browser and search for news", "Tell me the headlines today"] {
            assert_eq!(parse(ask), Some(Action::News(None)), "{ask}");
        }
        assert_eq!(parse("news about the cricket world cup"), Some(Action::News(Some("the cricket world cup".into()))));
        assert_eq!(parse("tell me tech news"), Some(Action::News(Some("tech".into()))));
        // The user's own wording, typo included; Google News copes with the spelling.
        assert_eq!(parse("what is today financeal news"), Some(Action::News(Some("financeal".into()))));
        assert_eq!(parse("can you open my whatsapp"), Some(Action::Installed("whatsapp".into(), String::new())));
        for chat in ["is this good news", "the news made me sad today, what should I do"] {
            assert!(!matches!(parse(chat), Some(Action::News(_))), "{chat}");
        }
        assert_eq!(parse("open the browser and search for rust traits"), Some(Action::Search("rust traits".into())));
        assert!(reads_back(&Action::News(None)) && reads_back(&Action::Search("x".into())) && !reads_back(&Action::Screen));
        assert_eq!(address(&Action::News(Some("a&b".into()))).as_deref(), Some("https://news.google.com/search?q=a%26b&hl=en"));
        for ask in ["can you see my laptop screen", "can you see my pc", "look at my monitor please"] {
            assert_eq!(parse(ask), Some(Action::Screen), "{ask}");
        }
    }

    /// The user's own messages: YouTube searches with typos, and "open X and message ..." tasks.
    #[test]
    fn test_youtube_typos_and_open_then_message() {
        let vyuk = Some(Action::YouTube("vyuk".into()));
        for ask in [
            "your task is to open chrome and serch youtube serch vyuk",
            "search youtube for vyuk",
            "open youtube and search vyuk",
            "search vyuk on youtube",
            "can you play vyuk on youtube",
            "youtube search vyuk",
        ] {
            assert_eq!(parse(ask), vyuk, "{ask}");
        }
        assert_eq!(address(&Action::YouTube("a b".into())).as_deref(), Some("https://www.youtube.com/results?search_query=a+b"));
        // A learning request with a time budget stays a playlist job.
        assert_eq!(parse("open youtube and find ML videos for 3 hours and also how are you?"), None);
        assert_eq!(parse("search youtube"), None);

        assert_eq!(parse("hi can you open my whatsapp and message me hi"), Some(Action::Control("open my whatsapp and message me hi".into())));
        assert_eq!(parse("open notepad and type hello"), Some(Action::Control("open notepad and type hello".into())));
        assert_eq!(parse("send hi to mom on whatsapp"), Some(Action::Control("send hi to mom on whatsapp".into())));
        // Without a follow-up verb, "and" is still an ordinary open (or nothing).
        assert!(!matches!(parse("open notepad and how are you"), Some(Action::Control(_))));
        assert_eq!(parse("serch for rust traits"), Some(Action::Search("rust traits".into())));
    }

    /// More of the user's own messages, which used to get a "please follow these steps" answer.
    #[test]
    fn test_plain_search_and_misspelled_whatsapp_requests() {
        for ask in ["open chrome and serch ai ml", "search ai ml", "open google chrome and search for ai ml", "open edge and search ai ml"] {
            assert_eq!(parse(ask), Some(Action::Search("ai ml".into())), "{ask}");
        }
        for ask in ["open whatsapp and massage mom hi", "open whatsapps and message mom hi", "open watsapp and mesage mom hi", "open whats app and message mom hi", "massage mom hi on whatsapp"] {
            let Some(Action::Control(task)) = parse(ask) else { panic!("{ask}: {:?}", parse(ask)) };
            assert_eq!(crate::maya::control::whatsapp_message(&task), Some(("mom".into(), "hi".into())), "{ask}");
        }
        // The words of a search stay as typed, and searches in the user's own things are not web searches.
        assert_eq!(parse("search massage near me"), Some(Action::Search("massage near me".into())));
        for chat in ["search my drive for the invoice", "search youtube", "search the web", "search in my notes"] {
            assert_eq!(parse(chat), None, "{chat}");
        }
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

    #[test]
    fn test_steps_joined_by_then_are_one_request() {
        for t in [
            "open edge then youtube and find vyuk",
            "open edge then youtube and search vyuk",
            "open edge and then go to youtube and search for vyuk",
            "open microsoft edge then youtube and find vyuk",
        ] {
            assert_eq!(parse(t), Some(Action::YouTube("vyuk".into())), "{t}");
        }
        assert_eq!(parse("open notepad then type hello"), Some(Action::Control("open notepad and type hello".into())));
    }

    #[test]
    fn test_then_inside_a_search_or_a_sentence_is_left_alone() {
        assert_eq!(parse("open edge and search for if then else"), Some(Action::Search("if then else".into())));
        assert_eq!(parse("what happens if I open a file then close it"), None);
        for q in ["how to open a zip file then extract it", "how to start a car then stop it"] {
            assert_eq!(parse(&format!("search the web for {q}")), Some(Action::Search(q.into())));
            assert_eq!(parse(&format!("google {q}")), Some(Action::Search(q.into())));
        }
    }

    #[test]
    fn test_a_search_word_inside_an_app_name_does_not_stop_the_join() {
        assert_eq!(parse("open media player then type hello"), Some(Action::Control("open media player and type hello".into())));
        assert_eq!(parse("open google then search for cats"), Some(Action::Search("cats".into())));
    }

    #[test]
    fn test_an_app_and_a_task_are_split() {
        assert_eq!(app_then_task("open spotify then play lofi"), Some(("spotify".into(), "open spotify and play lofi".into())));
        assert_eq!(app_then_task("open spotify"), None);
        assert_eq!(app_then_task("open C:\\x.exe and run it"), None);
    }
}

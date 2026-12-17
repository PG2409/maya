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
}

pub const HELP: &str = "I can open a folder (Downloads, Documents, Desktop, Pictures, Music, Videos), an app (Notepad, Calculator, Paint, File Explorer, Settings), a website (open example.com) or a web search (search the web for ...).";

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
    for p in ["please ", "maya, ", "maya ", "can you ", "could you ", "please "] {
        t = strip_prefix_ci(t, p).unwrap_or(t).trim_start();
    }
    for s in [" please", " for me"] {
        t = strip_suffix_ci(t, s).unwrap_or(t).trim_end();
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
}

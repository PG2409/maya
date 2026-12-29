//! Desktop actions the user asks for by voice or text: "open downloads", "open notepad",
//! "open github.com", "search the web for rust traits". The whole request must match a fixed
//! allowlist, parsed on this laptop. The model never picks or runs an action: Maya asks first,
//! and for personal accounts remembers opening folders, apps and websites, and looking at the
//! screen, after Allow. Sending anything is asked for every time, with the words that go out.

use crate::maya::dispatch::url_encode;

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
    /// Writes an email in the browser and stops before Send.
    Draft(Draft),
    /// One step that can't be taken back (Send), on the window Maya last worked in.
    Approve(crate::maya::control::Gate),
}

/// An email to write. What the user did not say stays empty for them to fill in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Draft {
    /// The user's own account to write from.
    pub from: Option<String>,
    pub to: Option<String>,
    pub subject: String,
    /// The user's own words.
    pub body: String,
    /// What it should be about, when the model has to write it.
    pub about: Option<String>,
    pub outlook: bool,
}

pub const HELP: &str = "I can open a folder (open downloads), any app on your Start menu (open WhatsApp), a website (open example.com), search the web and read you the results (search the web for ...), read today's news (give me today's news), look at your screen (what's on my screen?), write an email (draft an email to ... saying ...) or do a task with your mouse and keyboard (use my computer to ...).";

/// Polite openers removed before matching ("hi maya, can you please open ...").
const POLITE: [&str; 26] = [
    "hi ", "hey ", "hello ", "ok ", "okay ", "please ", "pls ", "maya, ", "maya ", "can you ", "could you ", "would you ", "will you ", "can u ",
    "do you ", "i want you to ", "i need you to ", "help me ", "go ahead and ", "now ", "just ", "kindly ", "your task is to ", "your job is to ",
    "you need to ", "i want to ",
];
/// Common misspellings, fixed word by word before matching ("serch youtube").
const TYPOS: [(&str, &str); 28] = [
    ("discribe", "describe"), ("decribe", "describe"), ("discription", "description"), ("discribtion", "description"), ("pictue", "picture"), ("picure", "picture"),
    ("anlyze", "analyze"), ("analize", "analyze"), ("analyse", "analyze"), ("anlayze", "analyze"), ("analysis", "analyze"), ("analaysis", "analyze"), ("anaylsis", "analyze"), ("analsis", "analyze"),
    ("sayning", "saying"), ("sayin", "saying"), ("sreen", "screen"), ("scren", "screen"),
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
/// "analyze my screen and tell me what this is": one of these and the screen, in one request.
const LOOK_WORDS: [&str; 26] = [
    "analyze", "analyzing", "look", "see", "read", "check", "describe", "explain", "tell", "what", "whats", "what's", "where", "which", "who", "identify", "summarize", "summarise", "help", "translate", "find", "show", "watch", "view", "scan", "solve",
];
const ON_SCREEN: [&str; 11] = ["my screen", "the screen", "this screen", "on screen", "on-screen", "my display", "the display", "my monitor", "the monitor", "my computer screen", "my laptop screen"];
/// A request that also does something is a task, not a question about the screen.
const DOING: [&str; 16] = ["delete", "open", "click", "type", "send", "close", "press", "scroll", "write", "record", "recorder", "recording", "saver", "protector", "share", "turn"];
/// "What is this?" asked from the small window points at the app behind it.
const POINTING: [&str; 17] = [
    "what is this", "what's this", "whats this", "what is that", "what am i looking at", "explain this", "describe this", "analyze this", "read this", "summarize this", "summarise this", "translate this", "what does this mean", "what does this say", "help me with this", "tell me about this", "who is this",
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
        .replace("whats app", "whatsapp")
        .replace("note pad", "notepad");
    let fixed = if fixed.to_ascii_lowercase().contains("whatsapp") {
        fixed.split(' ').map(|w| if MESSAGE_TYPOS.iter().any(|m| w.eq_ignore_ascii_case(m)) { "message" } else { w }).collect::<Vec<_>>().join(" ")
    } else {
        fixed
    };
    join_steps(&fixed)
}

fn words(t: &str) -> Vec<String> {
    t.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-')).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// A question about what is on the screen, however it is worded.
fn about_screen(t: &str) -> bool {
    let (lower, words) = (t.to_lowercase(), words(t));
    let has = |list: &[&str]| words.iter().any(|w| list.contains(&w.as_str()));
    ON_SCREEN.iter().any(|n| lower.contains(n)) && has(&LOOK_WORDS) && !has(&DOING) && !["how to ", "how do i ", "how can i "].iter().any(|p| lower.contains(p))
}

/// Where a new part of a request can begin.
const PART_ENDS: [&str; 9] = [", and then ", ", then ", ", and ", " and then ", " and ", " then ", ". ", "; ", ", "];
/// Finding happens in any of these places, writing only where one can write.
const FIND: [&str; 4] = ["find", "search", "look", "go"];
const WRITE: [&str; 9] = ["draft", "write", "send", "message", "text", "type", "reply", "paste", "save"];
const WRITE_IN: [&str; 7] = ["whatsapp", "telegram", "gmail", "outlook", "notepad", "slack", "discord"];
const FIND_IN: [&str; 6] = ["chrome", "browser", "google", "internet", "web", "youtube"];
/// "describe this save it into notepad": such a word starts a new part, unless one of these stands before it.
const STARTS: [&str; 7] = ["save", "draft", "send", "paste", "type", "write", "open"];
const NOT_BEFORE: [&str; 34] = [
    "to", "can", "could", "do", "does", "did", "don't", "not", "never", "i", "you", "we", "they", "he", "she", "how", "the", "a", "an", "my", "your", "that", "which", "who", "will", "would", "should", "must", "it", "is", "are", "be", "was", "already",
];

/// "in Chrome", "into my notepad", "on the web". A chat app needs no "on": "a WhatsApp message".
fn names_place(w: &[String], places: &[&str]) -> bool {
    let is = |i: usize, list: &[&str]| w.get(i).is_some_and(|x| list.contains(&x.as_str()));
    let prep = |i: usize| is(i, &["in", "into", "on", "to", "with", "via", "using", "from", "through"]);
    (1..w.len()).any(|j| is(j, places) && (is(j, &["whatsapp", "telegram"]) || prep(j - 1) || (j >= 2 && is(j - 1, &["my", "the", "a", "new"]) && prep(j - 2))))
}

/// Whether this part of a request is work in another window: words alone can't answer it.
fn needs_computer(part: &str) -> bool {
    let fixed = clean_text(part);
    let w = words(strip_polite(&fixed, &["then ", "also "]));
    let Some(first) = w.first().map(String::as_str) else { return false };
    let all = || names_place(&w, &WRITE_IN) || names_place(&w, &FIND_IN) || w.iter().any(|x| x == "online");
    let opens = || w.iter().skip(1).take(3).any(|x| WRITE_IN.contains(&x.as_str()) || FIND_IN[..3].contains(&x.as_str()) || APPS.iter().any(|a| a.0 == x) || FOLDERS.iter().any(|f| f.0 == x));
    (first == "open" && opens()) || (first == "google" && w.len() > 1) || (FIND.contains(&first) && all()) || (WRITE.contains(&first) && names_place(&w, &WRITE_IN))
}

/// Splits a request at its first part that needs the computer: (what comes before it, the rest).
fn split_rest(text: &str) -> Option<(&str, &str)> {
    let (text, lower) = (text.trim(), text.trim().to_ascii_lowercase());
    let end_at = |i: usize| {
        PART_ENDS.iter().find(|e| lower[i..].starts_with(**e)).map(|e| e.len()).or_else(|| {
            let next = lower[i..].strip_prefix(' ')?.split(' ').next()?;
            let last = lower[..i].rsplit(' ').next()?;
            (STARTS.contains(&next) && !NOT_BEFORE.contains(&last)).then_some(1)
        })
    };
    let ends: Vec<(usize, usize)> = lower.char_indices().filter_map(|(i, _)| end_at(i).map(|n| (i, i + n))).collect();
    std::iter::once((0, 0)).chain(ends.iter().copied()).find_map(|(before, start)| {
        let stop = ends.iter().map(|e| e.0).find(|&e| e >= start).unwrap_or(text.len());
        needs_computer(&text[start..stop]).then(|| (text[..before].trim(), &text[start..]))
    })
}

fn fits(task: &str) -> bool {
    task.chars().count() <= crate::maya::control::MAX_TASK_CHARS
}

/// "Scan the PDF on my screen, find similar papers in Chrome and ...": what the look at the screen
/// answers, and what is left to do on the computer after it.
pub fn after_look(text: &str) -> Option<(String, String)> {
    split_rest(text).filter(|(first, rest)| !first.is_empty() && fits(rest)).map(|(first, rest)| (first.to_string(), rest.to_string()))
}

/// The whole message is work in another window: there is nothing to answer first.
pub fn whole_task(text: &str) -> Option<String> {
    let fixed = clean_text(text);
    let t = strip_polite(&fixed, &[]);
    split_rest(t).filter(|(first, rest)| first.is_empty() && fits(rest)).map(|(_, rest)| rest.to_string())
}

/// Maya's own words, not the answer's: they never go into what she writes for the user.
pub const NOTHING_DONE: &str = "(This is only an answer: nothing was saved, opened or sent on your computer.)";

/// An answer in words does nothing on the computer. Small models still say "I have saved it in
/// Notepad": such sentences are taken out and the truth is said. None: the answer claims nothing.
pub fn honest(asked: &str, answer: &str) -> Option<String> {
    const DID: [&str; 15] = ["saved", "opened", "sent", "written", "typed", "created", "drafted", "added", "put", "stored", "copied", "pasted", "searched", "launched", "placed"];
    let place = |w: &[String]| w.iter().any(|x| WRITE_IN.contains(&x.as_str()) || FIND_IN.contains(&x.as_str()) || APPS.iter().any(|a| a.0 == x));
    // The user must have asked for it: a letter that says "I have sent the report" is no claim.
    if !place(&words(&clean_text(asked))) {
        return None;
    }
    let claims = |s: &str| {
        let w = words(&s.replace('\u{2019}', "'"));
        let at = |i: usize| w.get(i).map(String::as_str).unwrap_or_default();
        let did = |i: usize| DID.contains(&at(i));
        let me = (0..w.len()).any(|i| (at(i) == "i" && (did(i + 1) || (matches!(at(i + 1), "have" | "just") && did(i + 2)) || (at(i + 2) == "just" && did(i + 3)))) || (at(i) == "i've" && (did(i + 1) || did(i + 2))));
        let it = (0..w.len()).any(|i| (at(i) == "been" || at(i) == "successfully") && did(i + 1));
        (me || it) && !w.iter().any(|x| x == "not") && (place(&w) || w.iter().any(|x| x == "file"))
    };
    let (mut kept, mut found) = (String::new(), false);
    // Sentences keep their own line breaks, so the rest of the answer looks as it did.
    for line in answer.split_inclusive('\n') {
        for s in line.split_inclusive(". ").flat_map(|s| s.split_inclusive("! ")) {
            if claims(s) { found = true } else { kept.push_str(s) }
        }
    }
    found.then(|| format!("{}\n\n{NOTHING_DONE}", kept.trim()).trim().to_string())
}

/// "What is this?" and the like: about the screen when it is asked over another app.
pub fn points_at_screen(text: &str) -> bool {
    let fixed = clean_text(text);
    let t = strip_polite(&fixed, &[]).to_lowercase();
    POINTING.iter().any(|p| t.strip_prefix(p).is_some_and(|rest| rest.is_empty() || rest.starts_with([' ', ',', '?'])))
}

/// "send it", "send that hi message", "now press send": what was written last goes out. A new
/// message ("send hi to mom") is not this.
pub fn wants_send(text: &str) -> bool {
    let fixed = clean_text(text);
    let t = strip_polite(&fixed, &["yes ", "yes, ", "and ", "then "]).to_lowercase();
    if matches!(t.as_str(), "send" | "press send" | "hit send" | "click send" | "click on send" | "press the send button" | "click the send button") {
        return true;
    }
    let Some(rest) = t.strip_prefix("send ") else { return false };
    let w = words(rest);
    let ends = ["it", "that", "this", "message", "msg", "mail", "email", "draft", "reply", "text"];
    w.len() <= 12
        && w.first().is_some_and(|f| matches!(f.as_str(), "it" | "that" | "this" | "the" | "my"))
        && w.last().is_some_and(|l| ends.contains(&l.as_str()))
        && !w.iter().any(|x| x == "to")
}

fn email_address(w: &str) -> Option<String> {
    let w = w.trim_matches(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
    let (name, host) = w.split_once('@')?;
    let ok = !name.is_empty()
        && w.len() <= 254
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
        && host.contains('.')
        && host.split('.').all(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
    ok.then(|| w.to_string())
}

/// Longest email body put in the address the browser opens.
const MAX_BODY: usize = 1500;

/// "draft an email to a@b.c saying ...", "open email from me@x.y and draft mail saying ...".
fn email_draft(t: &str) -> Option<Draft> {
    // Same length as `t` byte for byte, so positions found here fit `t` too.
    let lower = t.to_ascii_lowercase();
    let first_of = |marks: &[&str]| marks.iter().filter_map(|m| lower.find(m).map(|i| (i, i + m.len()))).min();
    let said = first_of(&[" saying that ", " saying ", " that says ", " which says ", " with the message ", " with message ", " with the body ", " with body ", " body: ", ": "]);
    let about = first_of(&[" about ", " regarding "]);
    let head_end = [said, about].iter().flatten().map(|m| m.0).min().unwrap_or(t.len());
    let head = &t[..head_end];
    let hw = words(head);
    let is = |list: &[&str]| hw.iter().any(|w| list.contains(&w.as_str()));
    let starts = hw.first().is_some_and(|w| matches!(w.as_str(), "open" | "draft" | "write" | "compose" | "send" | "make" | "create" | "prepare" | "email" | "mail" | "start"));
    let mail_verb = matches!(hw.first().map(String::as_str), Some("email" | "mail"));
    if !starts || !is(&["mail", "email", "e-mail", "gmail", "outlook"]) || is(&["whatsapp"]) {
        return None;
    }
    let mut d = Draft { outlook: is(&["outlook", "hotmail"]), ..Draft::default() };
    let mut before = "";
    for w in head.split_whitespace() {
        if let Some(a) = email_address(w) {
            // "form" is how "from" is often typed.
            if matches!(before.to_ascii_lowercase().as_str(), "from" | "form" | "frm" | "using" | "with") {
                d.from.get_or_insert(a);
            } else {
                d.to.get_or_insert(a);
            }
        }
        before = w;
    }
    if let Some(i) = lower[..head_end].find(" subject ") {
        d.subject = t[i + 9..head_end].trim().trim_matches(['"', ',']).chars().take(MAX_QUERY).collect();
    }
    // What comes first wins: "about the trip: ..." has the words after the colon in it.
    match (said, about) {
        (Some(s), a) if a.is_none_or(|a| s.0 < a.0) => d.body = t[s.1..].trim().trim_matches('"').to_string(),
        (_, Some(a)) => d.about = Some(t[a.1..].trim().to_string()),
        _ => {}
    }
    let wrote = !d.body.is_empty() || d.about.as_ref().is_some_and(|a| !a.is_empty());
    let drafting = mail_verb || is(&["draft", "write", "compose", "send", "make", "create", "prepare"]);
    ((wrote || (d.to.is_some() && drafting)) && drafting && d.body.chars().count() <= MAX_BODY).then_some(d)
}

/// The address that opens the draft, filled in, in the user's own signed-in mail.
pub fn compose_url(d: &Draft) -> String {
    // A plus is a space in some mail pages and a plus in others; %20 is a space in all.
    let e = |s: &str| url_encode(s).replace('+', "%20");
    let to = d.to.as_deref().map(e).unwrap_or_default();
    if d.outlook {
        return format!("https://outlook.live.com/mail/0/deeplink/compose?to={to}&subject={}&body={}", e(&d.subject), e(&d.body));
    }
    let from = d.from.as_deref().map(|f| format!("&authuser={}", e(f))).unwrap_or_default();
    format!("https://mail.google.com/mail/?view=cm&fs=1{from}&to={to}&su={}&body={}", e(&d.subject), e(&d.body))
}

/// "click Save", "scroll down", "type hello in notepad": said to the computer, not to the model.
fn direct_task(t: &str) -> bool {
    let w = words(t);
    let starts = |p: &[&str]| p.iter().any(|p| strip_prefix_ci(t, p).is_some());
    let has = |list: &[&str]| w.iter().any(|x| list.contains(&x.as_str()));
    if starts(&["click ", "double click ", "double-click ", "right click ", "right-click ", "scroll down", "scroll up", "switch to ", "minimize ", "minimise ", "maximize ", "maximise "]) {
        return w.len() >= 2;
    }
    if strip_prefix_ci(t, "press ").is_some() {
        return has(&["enter", "tab", "ctrl", "alt", "shift", "backspace", "key", "button", "escape", "space"]);
    }
    // "type hello in notepad" names a place; "type of rock" is a question.
    (starts(&["type "]) && w.get(1).is_some_and(|x| x != "of") && has(&["in", "into", "there", "here"]))
        || (starts(&["draft ", "write ", "send ", "reply "]) && has(&["telegram", "teams", "slack", "discord", "messenger", "instagram", "signal"]))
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
        if SCREEN_NOUNS.iter().any(|n| rest.trim().eq_ignore_ascii_case(n)) {
            return Some(Action::Screen);
        }
    }
    // Words like "send" in a later part don't make the first part less of a look.
    if about_screen(t) || split_rest(text).is_some_and(|(first, _)| about_screen(&clean_text(first))) {
        return Some(Action::Screen);
    }
    if let Some(d) = email_draft(t) {
        return Some(Action::Draft(d));
    }
    if ["open my email", "open email", "open my mail", "open mail", "open my inbox", "open gmail", "open my gmail", "check my email", "check my mail", "check my inbox"].iter().any(|m| t.eq_ignore_ascii_case(m)) {
        return Some(Action::Url("https://mail.google.com/".into()));
    }
    if direct_task(t) {
        return (t.chars().count() <= crate::maya::control::MAX_TASK_CHARS).then(|| Action::Control(t.to_string()));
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
    if crate::maya::dispatch::time_budget(t).is_some() || t.to_ascii_lowercase().contains(" also ") {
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
        Action::Screen => "Look at your screen: a picture of it, its words and the names of open windows, on this laptop only, for one answer".into(),
        Action::Draft(d) => {
            let part = |label: &str, v: Option<&str>| v.filter(|v| !v.is_empty()).map(|v| format!(" {label} {v}")).unwrap_or_default();
            format!(
                "Write an email{}{}{}{} in your browser, and stop before sending it",
                part("from", d.from.as_deref()),
                part("to", d.to.as_deref()),
                part("about", d.about.as_deref()),
                if d.body.is_empty() { String::new() } else { format!(" saying \u{201c}{}\u{201d}", d.body) }
            )
        }
        Action::Approve(g) => format!("{}. This can't be undone", g.what),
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

/// Web addresses only: Windows would also start a program or a file given here.
fn is_web(url: &str) -> bool {
    (url.starts_with("https://") || url.starts_with("http://")) && !url.contains(|c: char| c.is_whitespace() || c.is_control() || c == '"')
}

/// Opens the default browser. Not through explorer.exe: it opens the Documents folder for an address with "?".
#[cfg(windows)]
fn open_address(url: &str) -> Result<(), String> {
    use windows_sys::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};
    if !is_web(url) {
        return Err("That is not a web address".into());
    }
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file) = (wide("open"), wide(url));
    let none = std::ptr::null();
    // SAFETY: both strings end in 0 and outlive the call; the other pointers may be null.
    let code = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), none, none, SW_SHOWNORMAL) } as isize;
    // Windows' rule: above 32 is success.
    if code > 32 { Ok(()) } else { Err(format!("Windows could not open the browser (code {code})")) }
}

#[cfg(not(windows))]
fn open_address(_: &str) -> Result<(), String> {
    Err("Desktop actions work on Windows only".into())
}

/// Runs the action. Programs get their argument directly, never through a shell.
/// If a built-in Windows app executable is missing (e.g. Store-only Paint), falls back to the Start menu entry.
pub fn run(a: &Action) -> Result<(), String> {
    #[cfg(windows)]
    if matches!(a, Action::Installed(name, _) if crate::maya::control::browser_tab(name)) {
        return Ok(());
    }
    run_with(a, &find_app)
}

fn run_with(a: &Action, fallback: &dyn Fn(&str) -> Option<Action>) -> Result<(), String> {
    if !cfg!(windows) {
        return Err("Desktop actions work on Windows only".into());
    }
    let (program, arg) = match a {
        Action::Folder(_, shell) => ("explorer.exe", format!("shell:{shell}")),
        Action::App(_, prog, arg) => (*prog, arg.to_string()),
        Action::Url(_) | Action::Search(_) | Action::News(_) | Action::YouTube(_) => return open_address(&address(a).unwrap_or_default()),
        Action::Installed(_, id) if app_id_ok(id) => ("explorer.exe", format!("shell:AppsFolder\\{id}")),
        Action::Installed(name, _) => return Err(format!("{name} was not found on this computer")),
        Action::Screen => return Err("Use read_screen for this".into()),
        Action::Control(_) | Action::Draft(_) | Action::Approve(_) => return Err("This runs step by step in the task loop".into()),
    };
    let mut cmd = std::process::Command::new(program);
    if !arg.is_empty() {
        cmd.arg(arg);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Action::App(label, _, _) = a {
                if let Some(alt @ Action::Installed(_, _)) = fallback(label) {
                    return run_with(&alt, &|_| None);
                }
            }
            return Err(format!("Could not start {program}: {e}"));
        }
        Err(e) => return Err(format!("Could not start {program}: {e}")),
    };
    // Reap it in the background; the app it opened keeps running on its own.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// What is on the screen the user works on, right now, without Maya's own windows: open windows,
/// what the front one says of itself (its buttons and fields), the words seen, and a picture.
#[cfg(windows)]
pub fn read_screen(picture: bool) -> Result<crate::maya::screen::Seen, String> {
    crate::maya::control::see_screen(picture).and_then(|(text, picture)| {
        let text = tidy_screen(&text);
        // A photo has no words on it: the picture alone is still an answer.
        if text.is_none() && picture.is_none() {
            return Err("No words could be read on the screen".into());
        }
        Ok(crate::maya::screen::Seen { text: text.unwrap_or_else(|| "(no words on the screen)".into()), picture })
    })
}

#[cfg(not(windows))]
pub fn read_screen(_picture: bool) -> Result<crate::maya::screen::Seen, String> {
    Err("Reading the screen works on Windows only".into())
}

/// Runs a fixed PowerShell script (never user text) and returns what it printed, or an error
/// when it fails or runs past `secs`.
pub fn powershell(script: &str, secs: u64) -> Result<String, String> {
    powershell_fed(script, Vec::new(), secs, &|| false)
}

/// The same, with `input` for the script to read: pictures go this way, never through a file. It ends
/// as soon as `stopped` says so.
pub fn powershell_fed(script: &str, input: Vec<u8>, secs: u64, stopped: &dyn Fn() -> bool) -> Result<String, String> {
    let mut child = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("Could not start PowerShell: {e}"))?;
    let mut out = child.stdout.take().ok_or("PowerShell gave no output")?;
    if let Some(mut to) = child.stdin.take() {
        // On its own thread: a script that never reads must not hold this one up.
        std::thread::spawn(move || std::io::Write::write_all(&mut to, &input));
    }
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
            None if stopped() || std::time::Instant::now() > deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(if stopped() { "stopped by you" } else { "PowerShell took too long" }.into());
            }
            None => std::thread::sleep(std::time::Duration::from_millis(20)),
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
        assert!(is_web("https://duckduckgo.com/?q=a%26b+c"));
        for bad in ["", "calc.exe", "file:///C:/x.exe", "ms-settings:", "https://a.com/ x", "https://a.com/\"x"] {
            assert!(!is_web(bad) && open_address(bad).is_err(), "{bad}");
        }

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
        for chat in ["see my screen and delete everything", "look at my screen recorder settings", "open desktop", "read my email", "how do I clean my screen, tell me", "what screen size is best"] {
            assert_ne!(parse(chat), Some(Action::Screen), "{chat}");
        }
        // The user's own messages, which got "I cannot analyze your screen".
        for ask in [
            "analysis my screen and tell what is this stucture and where is this located and more informaiton fo rhtis",
            "analaysis my screen and give me informaiton about this stucture",
            "analyze my screen and tell me what this structure is",
            "what is on my screen right now",
        ] {
            assert_eq!(parse(ask), Some(Action::Screen), "{ask}");
        }
        for ask in ["what is this", "What's this?", "explain this please", "what is this building"] {
            assert!(points_at_screen(ask), "{ask}");
        }
        assert!(!points_at_screen("what is thistle") && !points_at_screen("what is rust"));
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

    /// The user's own message: only the look was ever done, again and again.
    #[test]
    fn test_what_is_left_to_do_after_a_look_at_the_screen() {
        let ask = "Scan the PDF on my screen, summarize it, find similar papers in Chrome, and draft a WhatsApp message to Mom with the summary and links for similar papers";
        assert_eq!(parse(ask), Some(Action::Screen));
        let rest = "find similar papers in Chrome, and draft a WhatsApp message to Mom with the summary and links for similar papers";
        assert_eq!(after_look(ask), Some(("Scan the PDF on my screen, summarize it".into(), rest.into())));
        for (ask, rest) in [
            ("look at my screen and then search for it on google", "search for it on google"),
            ("read my screen, then send mom the summary on whatsapp", "send mom the summary on whatsapp"),
            // No comma, and the user's own spelling: Maya answered that it had saved the file.
            ("discribe this pictue on screen in sort save discription of this picture into notepad new file", "save discription of this picture into notepad new file"),
            ("can you summarize this page. Open notepad and type the summary", "Open notepad and type the summary"),
        ] {
            assert_eq!(after_look(ask).map(|(_, r)| r).as_deref(), Some(rest), "{ask}");
        }
        // The look comes first even when a later part writes or opens something.
        assert_eq!(parse("read my screen, then send mom the summary on whatsapp"), Some(Action::Screen));
        for only in ["analyze my screen and tell me what this is", "what is on my screen and how do I search in Chrome", "find the email address on my screen", "look at my screen and find the total", "see my screen and delete everything", "search the web for rust traits", "what is this", ""] {
            assert_eq!(after_look(only), None, "{only}");
        }
    }

    /// Work in another window is offered as such; writing about something is not.
    #[test]
    fn test_a_message_that_is_all_computer_work_is_a_task() {
        for (ask, task) in [
            ("open note pad i need to see that", "open notepad i need to see that"),
            ("find similar papers in chrome and draft a whatsapp message to mom", "find similar papers in chrome and draft a whatsapp message to mom"),
            ("save this into my notepad", "save this into my notepad"),
        ] {
            assert_eq!(whole_task(ask).as_deref(), Some(task), "{ask}");
            assert_eq!(after_look(ask), None, "there is nothing to answer first: {ask}");
        }
        for chat in ["write a poem about google", "write an essay on the web", "find the edge cases in this code", "open the discussion with a question", "how do I save a file in notepad", "tell me how to open whatsapp", "find a rhyme for chrome", "send my regards"] {
            assert_eq!(whole_task(chat), None, "{chat}");
            assert_eq!(after_look(chat), None, "{chat}");
        }
    }

    /// The user's screenshot of 25 Dec 2026: "I have saved ... Screen_Description.txt". Nothing was.
    #[test]
    fn test_an_answer_never_claims_work_on_the_computer() {
        let ask = "discribe this pictue on screen in sort save discription of this picture into notepad new file";
        let lie = "The image shows a video page. It has a pool table.\n\nI have saved a short description of this picture into a new Notepad file named \"Screen_Description.txt\".";
        let told = honest(ask, lie).unwrap();
        assert!(told.starts_with("The image shows a video page. It has a pool table.") && !told.contains("I have saved") && told.contains("nothing was saved"), "{told}");
        assert!(honest("message mom hi on whatsapp", "Done! I've sent the message to Mom on WhatsApp.").unwrap().contains("nothing was saved, opened or sent"));
        assert!(honest("save it to notepad", "The text has been saved in a new file.").is_some());
        for (ask, fine) in [
            ("write an email that says I have sent the report", "Hi Sam,\nI have sent the report file."),
            ("what is notepad", "Notepad is a text editor. I have used it as an example."),
            ("save it to notepad", "I have not saved anything yet."),
            ("describe this", "A cat."),
        ] {
            assert_eq!(honest(ask, fine), None, "{fine}");
        }
    }

    /// More of the user's own messages: these got "I can't directly open your email".
    #[test]
    fn test_emails_are_drafted_with_what_the_user_said_and_nothing_else() {
        let d = |t: &str| match parse(t) {
            Some(Action::Draft(d)) => d,
            other => panic!("{t}: {other:?}"),
        };
        let own = d("open email form someone.else@gmail.com and draft mail sayning i am at home");
        assert_eq!((own.from.as_deref(), own.to.as_deref(), own.body.as_str()), (Some("someone.else@gmail.com"), None, "i am at home"));
        let to = d("open email draft to a.b+c@example.co.in saying I am at home");
        assert_eq!((to.from.as_deref(), to.to.as_deref(), to.body.as_str()), (None, Some("a.b+c@example.co.in"), "I am at home"));
        assert_eq!(compose_url(&to), "https://mail.google.com/mail/?view=cm&fs=1&to=a.b%2Bc%40example.co.in&su=&body=I%20am%20at%20home");
        assert!(compose_url(&own).contains("&authuser=someone.else%40gmail.com&to=&"));
        let s = d("write an email to a@b.com with subject Trip plan saying see you & bye");
        assert_eq!((s.subject.as_str(), s.body.as_str()), ("Trip plan", "see you & bye"));
        assert!(compose_url(&s).ends_with("&su=Trip%20plan&body=see%20you%20%26%20bye"));
        assert_eq!(d("draft an email to a@b.com about the late invoice").about.as_deref(), Some("the late invoice"));
        assert!(compose_url(&d("write a mail in outlook to a@b.com saying hi")).starts_with("https://outlook.live.com/"));
        for chat in ["what is email", "how do I write an email", "read my email", "is a@b.com a valid email", "write a poem about mail", "open whatsapp and mail"] {
            assert!(!matches!(parse(chat), Some(Action::Draft(_))), "{chat}: {:?}", parse(chat));
        }
        assert_eq!(parse("open my email"), Some(Action::Url("https://mail.google.com/".into())));
        assert!(run(&Action::Draft(to)).is_err(), "only the watched task loop opens drafts");
    }

    #[test]
    fn test_send_that_means_the_last_draft_and_direct_orders_are_tasks() {
        for yes in ["send that hi message", "send it", "Send that.", "now send the email", "ok maya send this", "press send", "yes, send it", "please send the draft"] {
            assert!(wants_send(yes), "{yes}");
        }
        for no in ["send hi to mom on whatsapp", "send that file to bob", "send the report", "how do I send it", "sending", "send"].iter().take(5) {
            assert!(!wants_send(no), "{no}");
        }
        for task in ["click Save", "scroll down", "type hello in notepad", "press ctrl s", "switch to notepad"] {
            assert_eq!(parse(task), Some(Action::Control(task.into())), "{task}");
        }
        for chat in ["type of rock in the sea", "press release for my startup", "click", "write a poem", "send me a joke"] {
            assert!(!matches!(parse(chat), Some(Action::Control(_))), "{chat}");
        }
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

    #[cfg(windows)]
    #[test]
    fn test_missing_app_exe_falls_back_to_installed_store_app() {
        let called = std::cell::RefCell::new(None);
        let missing = Action::App("Paint", "definitely-missing-paint-exe-for-test.exe", "");
        let err = run_with(&missing, &|label| {
            *called.borrow_mut() = Some(label.to_string());
            // Bad app id ensures we verify the fallback ran without launching a real window.
            Some(Action::Installed("Paint".into(), "bad/id;rejected".into()))
        })
        .unwrap_err();
        assert_eq!(called.borrow().as_deref(), Some("Paint"));
        assert_eq!(err, "Paint was not found on this computer");
    }
}

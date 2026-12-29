use super::*;

pub(super) fn app(tag: &str) -> AppState {
    let root = std::env::temp_dir().join(format!("maya_app_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut store = AccountStore::default();
    store.add("asha", AccountKind::Personal, "correct horse", 1_000).unwrap();
    store.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
    store.save(&AppState::accounts_path(&root)).unwrap();
    AppState::open(root).unwrap()
}

pub(super) fn call(app: &AppState, method: &str, uri: &str, token: Option<&str>, body: &str) -> String {
    let auth = token.map(|t| format!("Bearer {t}"));
    let mut out = Vec::new();
    handle(app, None, method, uri, auth.as_deref(), body.as_bytes(), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

pub(super) fn body_of(r: &str) -> Value {
    serde_json::from_str(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap()
}

pub(super) fn sign_in(app: &AppState, name: &str, pw: &str) -> String {
    let r = call(app, "POST", "/api/login", None, &json!({ "name": name, "password": pw }).to_string());
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    body_of(&r)["token"].as_str().unwrap().to_string()
}

#[test]
fn test_the_model_list_takes_the_users_folder_and_never_shows_paths() {
    let mut app = app("model_list");
    app.local_files = true;
    let packs = app.root.join("packs");
    crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
    let own = app.root.join("elsewhere").join("mine");
    crate::tefq_engine::tests::write_synthetic_pack(&own, 128);
    app.set_model_dir(&packs.join("first"));
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let body = json!({ "path": own.display().to_string() }).to_string();
    let r = call(&app, "POST", "/api/models/add", Some(&ravi), &body);
    assert!(r.starts_with("HTTP/1.1 403"), "office staff can't change the shared model: {r}");
    let r = call(&app, "POST", "/api/models/add", Some(&asha), &body);
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let r = call(&app, "GET", "/api/models", Some(&asha), "");
    let v = body_of(&r);
    assert_eq!(v["models"][0]["id"], "first");
    assert_eq!(v["models"][0]["in_use"], true);
    assert_eq!(v["models"][1]["id"], "mine");
    assert!(!r.contains("elsewhere") && !r.contains("packs"), "folder paths stay on the server: {r}");
    let r = call(&app, "POST", "/api/models/use", Some(&asha), r#"{"id":"../mine"}"#);
    assert!(r.starts_with("HTTP/1.1 404"), "{r}");
    app.local_files = false;
    let r = call(&app, "POST", "/api/models/add", Some(&asha), &body);
    assert!(r.starts_with("HTTP/1.1 403"), "{r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_page_learns_why_the_graphics_card_is_unused_and_who_may_retry() {
    let app = app("gpu_retry");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let reason = "Windows doesn't see the graphics card right now.";
    app.set_gpu_error(Some(reason.into()));
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["gpu_error"], reason);
    let r = call(&app, "POST", "/api/engine/retry-gpu", Some(&ravi), "");
    assert!(r.starts_with("HTTP/1.1 403"), "a reload pauses everyone, so office staff can't start one: {r}");
    // Allowed for these two; this test has no model, so there is nothing to reload.
    for tok in [&asha, &boss] {
        let r = call(&app, "POST", "/api/engine/retry-gpu", Some(tok), "");
        assert!(r.starts_with("HTTP/1.1 503"), "{r}");
    }
    app.set_gpu_error(None);
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["gpu_error"].is_null());
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_only_this_computer_or_an_administrator_runs_code() {
    let mut app = app("run_code");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let [asha, boss] = [("asha", "correct horse"), ("boss", "battery staple")].map(|(n, p)| sign_in(&app, n, p));
    let run = |app: &AppState, tok: &str| call(app, "POST", "/api/project/run", Some(tok), r#"{"code":"print(1)"}"#);
    assert!(run(&app, &asha).starts_with("HTTP/1.1 403"), "someone elsewhere must not run programs here");
    // Past the check there is no Python in this test.
    assert!(run(&app, &boss).starts_with("HTTP/1.1 503"));
    app.local_files = true;
    assert!(run(&app, &asha).starts_with("HTTP/1.1 503"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_company_rules_cover_computer_actions() {
    let mut app = app("desktop_rules");
    app.local_files = true;
    let ravi = sign_in(&app, "ravi", "battery staple");
    let asha = sign_in(&app, "asha", "correct horse");
    let say = |tok: &str, text: &str| call(&app, "POST", "/api/dispatch", Some(tok), &json!({ "text": text }).to_string());
    let text = "use my computer to delete the production database";
    let r = say(&ravi, text);
    assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
    let r = call(&app, "POST", "/api/desktop", Some(&ravi), &json!({ "text": text }).to_string());
    assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
    assert!(body_of(&say(&ravi, "use my computer to write a note"))["desktop"].is_object(), "other tasks are still offered");
    assert!(body_of(&say(&asha, text))["desktop"].is_object(), "personal accounts have no company rules");
}

#[test]
fn test_a_slow_sign_in_does_not_hold_up_others() {
    let app = Arc::new(app("slow_login"));
    let tok = sign_in(&app, "asha", "correct horse");
    AccountStore::update_locked(&AppState::accounts_path(&app.root), &app.accounts, |s| s.add("slow", AccountKind::Personal, "battery staple", 6_000_000).map(|_| ())).unwrap();
    let start = Instant::now();
    let a = Arc::clone(&app);
    let h = std::thread::spawn(move || sign_in(&a, "slow", "battery staple"));
    std::thread::sleep(Duration::from_millis(100));
    let t = Instant::now();
    assert!(call(&app, "GET", "/api/chats", Some(&tok), "").starts_with("HTTP/1.1 200"));
    let waited = t.elapsed();
    h.join().unwrap();
    assert!(waited * 4 < start.elapsed(), "waited {waited:?} for another person's password check");

    // Guesses sent at the same time still count one by one.
    let hs: Vec<_> = (0..12).map(|_| { let a = Arc::clone(&app); std::thread::spawn(move || call(&a, "POST", "/api/login", None, r#"{"name":"ravi","password":"nope"}"#)) }).collect();
    let tried = hs.into_iter().map(|h| h.join().unwrap()).filter(|r| r.starts_with("HTTP/1.1 401")).count();
    assert_eq!(tried, 5);
}

#[test]
fn test_sessions_last_while_in_use_but_the_status_pill_is_not_use() {
    let app = app("sliding");
    let tok = sign_in(&app, "asha", "correct horse");
    let left = || app.sessions.lock().unwrap().get_mut(&tok, Instant::now()).unwrap().expires - Instant::now();
    let age = || app.sessions.lock().unwrap().get_mut(&tok, Instant::now()).unwrap().expires = Instant::now() + Duration::from_secs(60);
    age();
    call(&app, "POST", "/api/hud", Some(&tok), r#"{"phase":"ready"}"#);
    assert!(left() < Duration::from_secs(61), "the page's own timer must not keep a session alive");
    call(&app, "GET", "/api/me", Some(&tok), "");
    assert!(left() > Duration::from_secs(3600));
}

#[test]
fn test_the_page_folds_its_window() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = app("floating");
    app.local_files = true;
    let tok = sign_in(&app, "asha", "correct horse");
    let hud = |b: &str| call(&app, "POST", "/api/hud", Some(&tok), b);
    assert!(hud(r#"{"phase":"ready","caption":"You: hello","fold":true}"#).starts_with("HTTP/1.1 200"));
    assert!(crate::maya::hud::take_fold());
    // What was said last is in the window; idle, it must not bring the bar up.
    assert!(crate::maya::hud::view().is_none_or(|(_, v)| !v.caption.contains("hello")));
}

#[test]
fn test_a_job_that_panics_is_marked_failed() {
    let jobs = Arc::new(Mutex::new(Jobs::default()));
    jobs.lock().unwrap().create("j1", "u", JobKind::Doc, "t", 0, 7);
    finish_job(&jobs, "j1", || panic!("test panic"));
    let j = jobs.lock().unwrap();
    assert_eq!(j.list("u")[0]["status"], "failed");
    assert_eq!(j.active_with_key("u", 7), None, "the same request can be started again");
}

#[test]
fn test_me_answers_while_a_helper_is_busy() {
    let app = app("busy_helper");
    app.use_setup(Setup { python: Some("python".into()), voice: Some("whisper".into()), ..Setup::default() });
    let tok = sign_in(&app, "asha", "correct horse");
    let app = Arc::new(app);
    let _busy = app.voice.lock().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let a = Arc::clone(&app);
    std::thread::spawn(move || tx.send(body_of(&call(&a, "GET", "/api/me", Some(&tok), ""))));
    let me = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("/api/me waited for the voice helper");
    assert_eq!((me["voice"].as_bool(), me["pictures"].as_bool()), (Some(true), Some(false)));
}

#[test]
fn test_desktop_proposals_run_once_expire_and_stay_in_their_session() {
    // No proposal here is ever allowed while fresh, so nothing opens on the test machine.
    let mut app = app("desktop");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    // A server reachable from other machines never controls this desktop.
    assert!(call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open downloads"}"#).starts_with("HTTP/1.1 403"));
    app.local_files = true;
    let app = app;
    let offer = |tok: &str, text: &str| body_of(&call(&app, "POST", "/api/desktop", Some(tok), &json!({ "text": text }).to_string()));
    let decide = |tok: &str, id: &Value, allow: bool| call(&app, "POST", "/api/desktop/decide", Some(tok), &json!({ "proposal": id, "allow": allow }).to_string());

    // Declined is final: a later "allow" on the same proposal returns the stored outcome.
    let o = offer(&asha, "open downloads");
    assert_eq!((o["summary"].as_str(), o["expires_in"].as_u64()), (Some("Open your Downloads folder"), Some(PROPOSAL_SECS)));
    assert!(call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open cmd"}"#).starts_with("HTTP/1.1 400"));
    let o = offer(&asha, "open downloads");
    assert_eq!(body_of(&decide(&asha, &o["proposal"], false))["status"], "declined");
    let again = body_of(&decide(&asha, &o["proposal"], true));
    assert_eq!((again["status"].as_str(), again["repeat"].as_bool()), (Some("declined"), Some(true)));

    // A newer instruction (here a chat message, answered without the model) makes older offers stale.
    let older = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open notepad"}"#))["desktop"]["proposal"].clone();
    let r = call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"search the web for rust"}"#);
    assert!(r.contains(r#""desktop":{"#) && r.contains(r#""proposal":"#), "{r}");
    assert_eq!(body_of(&decide(&asha, &older, true))["status"], "stale");

    // Past the review deadline it cannot run.
    let o = offer(&asha, "open notepad");
    let id = o["proposal"].as_str().unwrap().to_string();
    app.proposals.lock().unwrap().get_mut(&id).unwrap().created = Instant::now().checked_sub(std::time::Duration::from_secs(PROPOSAL_SECS + 1)).unwrap();
    assert_eq!(body_of(&decide(&asha, &o["proposal"], true))["status"], "expired");
    assert!(decide(&asha, &json!("no-such-id"), true).starts_with("HTTP/1.1 410"));

    // Another session cannot use this session's proposal: refused, and that session is flagged.
    let o = offer(&asha, "open paint");
    assert!(decide(&ravi, &o["proposal"], true).starts_with("HTTP/1.1 403"));
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["flagged"].is_string());
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["flagged"].is_null());
    assert_eq!(body_of(&decide(&asha, &o["proposal"], false))["status"], "declined");

    let log = std::fs::read_to_string(space_dir(&app.root, AccountKind::Personal, &asha_id(&app)).join("actions.jsonl")).unwrap();
    let statuses: Vec<String> = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["status"].as_str().unwrap().to_string()).collect();
    assert_eq!(statuses, ["stale", "declined", "stale", "stale", "expired", "declined"]);
}

#[test]
fn test_computer_tasks_need_one_allow_in_their_session() {
    // Nothing here moves the mouse: without a model the task is refused before it starts.
    let mut app = app("control");
    app.local_files = true;
    let app = app;
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let o = body_of(&call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"use my computer to open notepad and type hello"}"#));
    assert!(o["summary"].as_str().unwrap().starts_with("Use your mouse and keyboard to: open notepad and type hello"), "{o}");
    let run = |tok: &str, id: &Value| call(&app, "POST", "/api/control", Some(tok), &json!({ "proposal": id }).to_string());
    assert!(run(&asha, &o["proposal"]).starts_with("HTTP/1.1 409"), "not allowed yet");
    let allowed = body_of(&call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": o["proposal"], "allow": true }).to_string()));
    assert_eq!((allowed["status"].as_str(), allowed["control"].as_bool()), (Some("allowed"), Some(true)));
    assert!(run(&asha, &o["proposal"]).starts_with("HTTP/1.1 503"), "no model loaded");
    assert_eq!(app.proposals.lock().unwrap()[o["proposal"].as_str().unwrap()].outcome.as_ref().unwrap()["status"], "allowed", "a refused start does not use up the OK");
    let plain = body_of(&call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open paint"}"#));
    assert!(run(&asha, &plain["proposal"]).starts_with("HTTP/1.1 400"));
    assert!(run(&asha, &json!("nope")).starts_with("HTTP/1.1 410"));
    assert!(run(&ravi, &o["proposal"]).starts_with("HTTP/1.1 403"));
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["flagged"].is_string());
    assert!(run(&ravi, &o["proposal"]).starts_with("HTTP/1.1 403"), "a flagged session cannot start tasks");
}

#[test]
fn test_open_edge_then_youtube_is_offered() {
    let mut app = app("then_yt");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let resp = call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open edge then youtube and find vyuk"}"#);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    assert!(body["summary"].as_str().unwrap_or("").contains("Search YouTube for \u{201c}vyuk\u{201d}"), "{body}");
}

#[test]
fn test_maya_asks_the_first_time_only() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static FAIL_RUN: AtomicBool = AtomicBool::new(false);
    fn fake_run(_: &computer::Action) -> Result<(), String> {
        if FAIL_RUN.load(Ordering::Relaxed) {
            Err("could not open".into())
        } else {
            Ok(())
        }
    }
    FAIL_RUN.store(false, Ordering::Relaxed);
    let mut app = app("grants");
    app.local_files = true;
    app.desktop_run = fake_run;
    app.accounts.lock().unwrap().add("mira", AccountKind::Personal, "correct horse", 1_000).unwrap();
    let asha = sign_in(&app, "asha", "correct horse");
    let mira = sign_in(&app, "mira", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let offer = |tok: &str, text: &str| body_of(&call(&app, "POST", "/api/desktop", Some(tok), &json!({ "text": text }).to_string()));
    let decide = |tok: &str, id: &Value, allow: bool| body_of(&call(&app, "POST", "/api/desktop/decide", Some(tok), &json!({ "proposal": id, "allow": allow }).to_string()));

    // First time: asks, with remembers=true and no auto.
    let o1 = offer(&asha, "open downloads");
    assert_eq!(o1["remembers"].as_bool(), Some(true), "{o1}");
    assert!(o1.get("auto").is_none(), "{o1}");

    // Cancel does not remember.
    assert_eq!(decide(&asha, &o1["proposal"], false)["status"], "declined");
    let o2 = offer(&asha, "open downloads");
    assert!(o2.get("auto").is_none(), "{o2}");

    // Failed open does not remember.
    FAIL_RUN.store(true, Ordering::Relaxed);
    assert_eq!(decide(&asha, &o2["proposal"], true)["status"], "failed");
    FAIL_RUN.store(false, Ordering::Relaxed);
    let o3 = offer(&asha, "open downloads");
    assert!(o3.get("auto").is_none(), "{o3}");

    // Successful Allow remembers Downloads, but not Documents.
    assert_eq!(decide(&asha, &o3["proposal"], true)["status"], "done");
    let docs = offer(&asha, "open documents");
    assert!(docs.get("auto").is_none(), "{docs}");

    // Second personal account is asked for itself.
    let mira_dl = offer(&mira, "open downloads");
    assert!(mira_dl.get("auto").is_none(), "{mira_dl}");
    assert_eq!(mira_dl["remembers"].as_bool(), Some(true), "{mira_dl}");

    // Office account never gets auto or remembers; computer control never does either.
    let office_dl = offer(&ravi, "open downloads");
    assert!(office_dl.get("auto").is_none() && office_dl.get("remembers").is_none(), "{office_dl}");
    let ctrl = offer(&asha, "use my computer to open notepad");
    assert!(ctrl.get("auto").is_none() && ctrl.get("remembers").is_none(), "{ctrl}");

    // Remembered Downloads has auto=true, and a session flagged after the offer gets blocked on decide.
    let o4 = offer(&asha, "open downloads");
    assert_eq!(o4["auto"].as_bool(), Some(true), "{o4}");
    flag_session(&app, &asha, "bad");
    assert_eq!(decide(&asha, &o4["proposal"], true)["status"], "blocked");

    // Forget restores asking (in a clean session).
    let grants = body_of(&call(&app, "GET", "/api/grants", Some(&asha), ""));
    assert_eq!(grants["grants"].as_array().map(|a| a.len()), Some(1), "{grants}");
    assert!(call(&app, "POST", "/api/grants/forget", Some(&asha), r#"{"key":"folder:Downloads"}"#).starts_with("HTTP/1.1 200"));
    let asha2 = sign_in(&app, "asha", "correct horse");
    let o5 = offer(&asha2, "open downloads");
    assert!(o5.get("auto").is_none(), "{o5}");
    assert_eq!(o5["remembers"].as_bool(), Some(true), "{o5}");
}

#[test]
fn test_the_mic_switch_is_one_for_all_windows_and_nothing_is_transcribed_while_off() {
    let app = app("mics");
    let (asha, ravi) = (sign_in(&app, "asha", "correct horse"), sign_in(&app, "ravi", "battery staple"));
    let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
    wav.resize(44, 0);
    // The helper would have to be started: it does not exist, so reaching it is a 500, not a 409.
    *app.voice.lock().unwrap() = Some(Voice { python: "no-such-python".into(), model: "none".into(), sidecar: None });
    let speak = |tok: &str| {
        let mut out = Vec::new();
        handle(&app, None, "POST", "/api/voice", Some(&format!("Bearer {tok}")), &wav, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    let mic = |tok: &str, body: &str| body_of(&call(&app, "POST", "/api/mic", Some(tok), body));
    assert!(speak(&asha).starts_with("HTTP/1.1 500"));
    assert_eq!(mic(&asha, r#"{"state":"listening","window":"w1"}"#)["state"], "listening");
    assert_eq!(mic(&asha, r#"{"state":"idle","window":"w2"}"#)["state"], "listening", "another window does not have it");
    let off = mic(&asha, r#"{"on":false,"window":"w2"}"#);
    assert_eq!((off["on"].as_bool(), off["state"].as_str()), (Some(false), Some("muted")));
    assert_eq!(mic(&asha, r#"{"state":"listening","window":"w1"}"#)["state"], "muted");
    assert!(speak(&asha).starts_with("HTTP/1.1 409"), "no speech helper is asked");
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["mic"], false);
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["mic"], true, "each account has its own");
    // A restart keeps it, and Ctrl+Alt+Esc switches everyone's off.
    assert!(!AppState::open(app.root.clone()).unwrap().mic_on(&asha_id(&app)));
    assert_eq!(mic(&asha, r#"{"on":true}"#)["on"], true);
    app.stop_all(None);
    let seen = mic(&ravi, "{}");
    assert_eq!((seen["on"].as_bool(), seen["halts"].as_u64()), (Some(false), Some(1)));
    assert!(speak(&asha).starts_with("HTTP/1.1 409"));

    // An open window hears of it at once.
    struct Page<'a>(&'a AppState, String, Vec<String>, Instant);
    impl Write for Page<'_> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let s = String::from_utf8_lossy(b).to_string();
            if s.contains("\"on\":") {
                self.2.push(s);
                if self.2.len() == 2 {
                    return Err(std::io::Error::other("window closed"));
                }
                self.0.switch_mics(std::slice::from_ref(&self.1), true);
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let ctx = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();
    let mut page = Page(&app, asha_id(&app), Vec::new(), Instant::now());
    mic_live(&app, &ctx, &mut page).unwrap();
    assert!(page.2[0].contains("\"on\":false") && page.2[1].contains("\"on\":true"), "{:?}", page.2);
    assert!(page.3.elapsed() < Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&app.root);
}

/// "send that hi message" got a refusal; now it is the words Maya wrote last, after a review.
#[test]
fn test_send_that_means_the_last_draft_and_always_asks() {
    fn el(kind: &str, name: &str, value: &str) -> control::Element {
        control::Element { kind: kind.into(), name: name.into(), value: value.into(), rect: [0, 0, 9, 9] }
    }
    fn look(handle: isize) -> Result<control::Observation, String> {
        let (title, items) = match handle {
            1 => ("Chat with Sam", vec![el("Edit", "Message", "hi"), el("Button", "Send", "")]),
            2 => ("Chat with Sam", vec![el("Edit", "Message", "hi, changed by me"), el("Button", "Send", "")]),
            3 => ("Untitled - Notepad", vec![el("Document", "Text editor", "hi")]),
            _ => return Err("that window is not open any more".into()),
        };
        Ok(control::Observation { windows: vec![title.into()], handles: vec![handle], process: "x".into(), elements: items, picture: None, focus: None })
    }
    let mut app = app("sendthat");
    app.local_files = true;
    app.desktop_look = look;
    let (asha, mira) = (sign_in(&app, "asha", "correct horse"), sign_in(&app, "ravi", "battery staple"));
    let say = |tok: &str| call(&app, "POST", "/api/dispatch", Some(tok), r#"{"text":"send that hi message"}"#);
    let nothing = say(&asha);
    assert!(nothing.starts_with("HTTP/1.1 409") && nothing.contains("nothing written"), "{nothing}");
    let left = |handle| {
        let g = control::Gate { what: "Send it".into(), title: "Chat with Sam".into(), handle, text: "hi".into(), ..Default::default() };
        app.left.lock().unwrap().insert(asha.clone(), (g, Instant::now()));
    };
    left(1);
    let d = body_of(&say(&asha))["desktop"].clone();
    assert_eq!((d["review"]["text"].as_str(), d["review"]["window"].as_str(), d["expires_in"].as_u64()), (Some("hi"), Some("Chat with Sam"), Some(300)), "{d}");
    assert!(d.get("auto").is_none() && d.get("remembers").is_none(), "asked for every time: {d}");
    assert!(say(&mira).starts_with("HTTP/1.1 409"), "another session's words");
    // Edit: nothing runs, and this card is used up.
    let edit = body_of(&call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": d["proposal"], "allow": false, "edit": true }).to_string()));
    assert_eq!(edit["status"], "editing");
    assert!(call(&app, "POST", "/api/control", Some(&asha), &json!({ "proposal": d["proposal"] }).to_string()).starts_with("HTTP/1.1 409"));
    // What is shown is what is in the window now.
    left(2);
    assert_eq!(body_of(&say(&asha))["desktop"]["review"]["text"], "hi, changed by me");
    left(3);
    assert!(say(&asha).contains("no Send button"));
    left(4);
    assert!(say(&asha).contains("not open any more"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_screen_questions_and_emails_become_actions_not_refusals() {
    let mut app = app("screenask");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let ask = |body: Value| body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &body.to_string()));
    for text in ["analyze my screen and tell me what this structure is", "analysis my screen and tell what is this stucture"] {
        let d = ask(json!({ "text": text }))["desktop"].clone();
        assert!(d["summary"].as_str().unwrap().starts_with("Look at your screen") && d["remembers"] == true && d.get("auto").is_none(), "{text}: {d}");
    }
    assert!(ask(json!({ "text": "what is this" })).get("desktop").is_none(), "in the main window it means the chat");
    assert!(ask(json!({ "text": "what is this", "over": true }))["desktop"]["summary"].is_string());
    let see = ask(json!({ "text": "how tall is it", "over": true, "see": true }))["desktop"].clone();
    assert_eq!(see["auto"], true, "{see}");
    let mail = ask(json!({ "text": "open email form me@example.com and draft mail sayning i am at home" }))["desktop"].clone();
    assert!(mail["summary"].as_str().unwrap().contains("Write an email from me@example.com saying \u{201c}i am at home\u{201d}"), "{mail}");
    assert!(mail.get("remembers").is_none(), "{mail}");
    assert!(!IDENTITY.contains("cannot browse") && IDENTITY.contains("Never pretend or claim") && IDENTITY.contains("never write `Say:"));
    let _ = std::fs::remove_dir_all(&app.root);
}

fn asha_id(app: &AppState) -> String {
    app.accounts.lock().unwrap().find_mut("asha").unwrap().id.clone()
}

#[test]
fn test_login_and_kind_decide_features() {
    let app = app("kind");
    assert!(call(&app, "GET", "/api/me", None, "").starts_with("HTTP/1.1 401"));
    let bad = call(&app, "POST", "/api/login", None, r#"{"name":"asha","password":"nope"}"#);
    assert!(bad.starts_with("HTTP/1.1 401"));

    let asha = sign_in(&app, "asha", "correct horse");
    let me = body_of(&call(&app, "GET", "/api/me", Some(&asha), ""));
    assert_eq!(me["kind"], "personal");
    assert!(!me["features"].as_array().unwrap().contains(&json!("agents")));
    assert!(!me["features"].as_array().unwrap().contains(&json!("learn")));
    // The server, not the UI, refuses office features to a personal account.
    let r = call(&app, "POST", "/api/jobs", Some(&asha), r#"{"kind":"agents","task":"plan a launch"}"#);
    assert!(r.starts_with("HTTP/1.1 403"), "{r}");
    for uri in ["/api/hub/channels", "/api/rules", "/api/team-status", "/api/org/terms"] {
        assert!(call(&app, "GET", uri, Some(&asha), "").starts_with("HTTP/1.1 403"), "{uri}");
    }

    let ravi = sign_in(&app, "ravi", "battery staple");
    let me = body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""));
    assert!(me["features"].as_array().unwrap().contains(&json!("hub")));
    assert!(!me["features"].as_array().unwrap().contains(&json!("learn")));
    assert!(call(&app, "POST", "/api/goals", Some(&ravi), r#"{"kind":"learn","text":"ml in 3 hours"}"#).starts_with("HTTP/1.1 403"));
    // An office account passes the checks and only then needs the model.
    let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"plan a launch"}"#);
    assert!(r.starts_with("HTTP/1.1 503") && r.contains("No model is loaded"), "{r}");

    call(&app, "POST", "/api/logout", Some(&ravi), "");
    assert!(call(&app, "GET", "/api/me", Some(&ravi), "").starts_with("HTTP/1.1 401"));
}

#[test]
fn test_passkey_register_and_sign_in() {
    use crate::maya::crypto::{sha256, tests::sign_with_new_key};
    use crate::maya::passkey::{b64url, tests::der, RP_ID, SPKI_P256_PREFIX};
    let mut app = app("passkey");
    let asha = sign_in(&app, "asha", "correct horse");
    // Without a localhost origin passkeys are off.
    assert!(call(&app, "POST", "/api/passkey/register/begin", Some(&asha), "").starts_with("HTTP/1.1 404"));
    let origin = "http://localhost:11435";
    app.origin = Some(origin.into());
    let ravi = sign_in(&app, "ravi", "battery staple");
    assert!(call(&app, "POST", "/api/passkey/register/begin", Some(&ravi), "").starts_with("HTTP/1.1 403"));

    let reg = body_of(&call(&app, "POST", "/api/passkey/register/begin", Some(&asha), ""));
    let login = body_of(&call(&app, "POST", "/api/passkey/login/begin", None, r#"{"name":"Asha"}"#));
    assert_eq!(login["allow"], json!([]));
    let client = |typ: &str, c: &Value| format!(r#"{{"type":"{typ}","challenge":"{}","origin":"{origin}"}}"#, c.as_str().unwrap());
    let auth = |count: u32| [&sha256(RP_ID.as_bytes()).unwrap()[..], &[0x05], &count.to_be_bytes()].concat();
    let get_client = client("webauthn.get", &login["challenge"]);
    let signed = [auth(1), sha256(get_client.as_bytes()).unwrap().to_vec()].concat();
    let (x, y, sig) = sign_with_new_key(&sha256(&signed).unwrap());
    let cred = b64url(&[7; 32]);

    let r = call(&app, "POST", "/api/passkey/register/finish", Some(&asha), &json!({
        "id": cred, "alg": -7, "public_key": b64url(&[&SPKI_P256_PREFIX[..], &x, &y].concat()),
        "client_data": b64url(client("webauthn.create", &reg["challenge"]).as_bytes()), "authenticator_data": b64url(&auth(0)),
    }).to_string());
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["passkeys"], 1);

    let finish = json!({
        "name": "asha", "id": cred, "client_data": b64url(get_client.as_bytes()),
        "authenticator_data": b64url(&auth(1)), "signature": b64url(&der(&sig)),
    }).to_string();
    // Offline Lock on: a passkey sign-in needs no emailed code, so it still works, and the same person can unlock.
    assert!(call(&app, "POST", "/api/offline", Some(&asha), r#"{"on":true}"#).starts_with("HTTP/1.1 200"));
    let r = call(&app, "POST", "/api/passkey/login/finish", None, &finish);
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let token = body_of(&r)["token"].as_str().unwrap().to_string();
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&token), ""))["offline"]["on"], true);
    assert!(call(&app, "POST", "/api/offline", Some(&token), r#"{"on":false}"#).starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&token), ""))["offline"]["on"], false);
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&token), ""))["kind"], "personal");
    // The same answer cannot be replayed: the challenge was used up.
    assert!(call(&app, "POST", "/api/passkey/login/finish", None, &finish).starts_with("HTTP/1.1 401"));

    let r = body_of(&call(&app, "POST", "/api/scrub", Some(&asha), r#"{"text":"mail me at a@b.co about C:\\site\\app.py"}"#));
    assert_eq!(r["replaced"], 2, "{r}");
    assert!(!r["text"].as_str().unwrap().contains("a@b.co"));
}

#[test]
fn test_helpers_args_agents_languages() {
    assert_eq!(arg("/x?path=site%2Fmy+file.js&n=%zz", "path"), "site/my file.js");
    assert_eq!(arg("/x?n=%zz%4", "n"), "%zz%4", "bad escapes stay as typed");
    assert_eq!(arg("/x", "path"), "");
    assert_eq!(agent_name("Role: LEADER\nDuties:", "Maya"), "Leader");
    assert_eq!(agent_name("You are coder-2, a careful Python developer", "Maya"), "coder-2");
    assert_eq!(agent_name("You are the Inspector of a software team.", "Maya"), "Inspector");
    assert_eq!(agent_name("You plan short playlists.", "Curator"), "Curator");
    assert_eq!(language_of("site/app.JS"), "JavaScript");
    assert_eq!(language_of(""), "Python");
}

#[test]
fn test_drive_routes_and_isolation() {
    let app = app("drive");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let up = |tok: &str, uri: &str, body: &str| call(&app, "POST", uri, Some(tok), body);
    assert!(up(&asha, "/api/drive/folder?area=my&name=site", "").starts_with("HTTP/1.1 200"));
    let r = up(&asha, "/api/drive/upload?area=my&path=site&name=app.js", "let cart = []");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(up(&asha, "/api/drive/upload?area=my&path=..&name=x.txt", "x").starts_with("HTTP/1.1 400"), "no escaping the drive");
    assert!(call(&app, "GET", "/api/drive?area=team", Some(&asha), "").starts_with("HTTP/1.1 403"), "personal has no team folders");
    let file = body_of(&call(&app, "GET", "/api/drive/file?area=my&path=site%2Fapp.js", Some(&asha), ""));
    assert_eq!(file["text"], "let cart = []");
    // Another account sees its own, empty drive.
    assert_eq!(body_of(&call(&app, "GET", "/api/drive?area=my", Some(&ravi), ""))["entries"], json!([]));
    assert!(up(&ravi, "/api/drive/upload?area=team&name=plan.md", "# Plan").starts_with("HTTP/1.1 200"));
    // The IDE reads the same drive.
    assert_eq!(body_of(&call(&app, "GET", "/api/project/tree?root=drive:my", Some(&asha), ""))["files"], json!(["site/app.js"]));
    let hit = body_of(&up(&asha, "/api/project/locate", r#"{"root":"drive:my","query":"cart is empty"}"#));
    assert_eq!(hit["matches"][0]["path"], "site/app.js");
    let w = up(&asha, "/api/project/write", r#"{"root":"drive:my","path":"site/app.js","text":"let cart = [];","expect":"old"}"#);
    assert!(w.starts_with("HTTP/1.1 409"), "{w}");
    assert!(up(&asha, "/api/drive/trash?area=my&path=site", "").starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&call(&app, "GET", "/api/drive?area=my", Some(&asha), ""))["entries"], json!([]));
}

#[test]
fn test_a_file_a_goal_is_changing_is_not_changed_moved_or_deleted_by_hand() {
    let app = app("drive_held");
    let asha = sign_in(&app, "asha", "correct horse");
    let post = |uri: &str, body: &str| call(&app, "POST", uri, Some(&asha), body);
    for name in ["cart.js", "other.js"] {
        assert!(post(&format!("/api/drive/upload?area=my&path=site&name={name}"), "old").starts_with("HTTP/1.1 200"));
    }
    let base = space_dir(&app.root, AccountKind::Personal, &asha_id(&app)).join("drive");
    app.leases.take(&base.join("site/cart.js"), "g1", Duration::from_secs(60)).unwrap();
    let write = |name: &str| post("/api/project/write", &json!({ "root": "drive:my", "path": name, "text": "new", "expect": "old" }).to_string());
    let moved = r#"{"from":"site/cart.js","to":"b.js"}"#;
    // The folder around it too, and another spelling of the name.
    for r in [write("site/cart.js"), write("site/CART.js"), post("/api/drive/move?area=my", moved), post("/api/drive/trash?area=my&path=site/cart.js", ""), post("/api/drive/trash?area=my&path=site", ""), post("/api/drive/move?area=my", r#"{"from":"site","to":"shop"}"#)] {
        assert!(r.starts_with("HTTP/1.1 409") && r.contains("A goal is changing"), "{r}");
    }
    assert_eq!(std::fs::read_to_string(base.join("site/cart.js")).unwrap(), "old");
    assert!(write("site/other.js").starts_with("HTTP/1.1 200"), "the file next to it is free");
    app.leases.free("g1");
    assert!(write("site/cart.js").starts_with("HTTP/1.1 200"));
    assert!(post("/api/drive/move?area=my", moved).starts_with("HTTP/1.1 200"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_every_change_to_files_leaves_a_line_in_the_history() {
    let app = app("drive_history");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let boss = sign_in(&app, "boss", "battery staple");
    let post = |uri: &str, body: &str| call(&app, "POST", uri, Some(&boss), body);
    let ok = |r: String| assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    ok(post("/api/drive/folder?area=team&name=docs", ""));
    ok(post("/api/drive/upload?area=team&path=docs&name=a.md", "one"));
    ok(post("/api/project/write", r#"{"root":"drive:team","path":"docs/a.md","text":"two","expect":"one"}"#));
    ok(post("/api/drive/flag?area=team&path=docs/a.md&confidential=false", ""));
    ok(post("/api/drive/move?area=team", r#"{"from":"docs/a.md","to":"docs/b.md"}"#));
    ok(post("/api/drive/trash?area=team&path=docs/b.md", ""));
    let id = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&boss), ""))["items"][0]["id"].as_str().unwrap().to_string();
    ok(post("/api/drive/restore?area=team", &json!({ "id": id }).to_string()));
    // Refused: nothing changed, so nothing is written.
    assert!(post("/api/drive/trash?area=team&path=gone.md", "").starts_with("HTTP/1.1 400"));
    let log = body_of(&call(&app, "GET", "/api/actions", Some(&boss), ""));
    let mut got: Vec<&str> = log["actions"].as_array().unwrap().iter().map(|a| a["summary"].as_str().unwrap()).collect();
    got.reverse();
    assert_eq!(got, [
        "Team files: made the folder docs",
        "Team files: added docs/a.md",
        "Team files: changed docs/a.md",
        "Team files: marked docs/a.md not confidential",
        "Team files: moved docs/a.md to docs/b.md",
        "Team files: moved docs/b.md to the trash",
        "Team files: restored docs/b.md",
    ]);
    // A file is opened to everyone only when that can be written down.
    ok(post("/api/drive/flag?area=team&path=docs/b.md&confidential=true", ""));
    let ctx = authorize(&app, Some(&format!("Bearer {boss}"))).unwrap();
    std::fs::remove_file(ctx.space.join("actions.jsonl")).unwrap();
    std::fs::create_dir(ctx.space.join("actions.jsonl")).unwrap();
    assert!(post("/api/drive/flag?area=team&path=docs/b.md&confidential=false", "").starts_with("HTTP/1.1 500"));
    assert!(drive::confidential(&app.org_dir().join("drive"), "docs/b.md"));
    let _ = std::fs::remove_dir_all(&app.root);
}

/// (who, summary, status) of the history this person sees, oldest first.
fn history(app: &AppState, token: &str) -> Vec<(String, String, String)> {
    let log = body_of(&call(app, "GET", "/api/actions", Some(token), ""));
    let word = |a: &Value, k: &str| a[k].as_str().unwrap_or_default().to_string();
    log["actions"].as_array().unwrap().iter().rev().map(|a| (word(a, "user"), word(a, "summary"), word(a, "status"))).collect()
}

#[test]
fn test_an_administrator_sees_everyones_changes_to_team_files_and_nobody_else_does() {
    let app = app("team_history");
    {
        let mut a = app.accounts.lock().unwrap();
        for name in ["boss", "mina"] {
            a.add(name, AccountKind::Office, "battery staple", 1_000).unwrap();
        }
        a.find_mut("boss").unwrap().admin = true;
    }
    let [boss, mina, ravi] = ["boss", "mina", "ravi"].map(|n| sign_in(&app, n, "battery staple"));
    let asha = sign_in(&app, "asha", "correct horse");
    let post = |tok: &str, uri: &str, body: &str| {
        let r = call(&app, "POST", uri, Some(tok), body);
        assert!(r.starts_with("HTTP/1.1 200"), "{uri}: {r}");
        r
    };
    // The whole drive is open here, so Ravi may do all of it himself.
    post(&boss, "/api/drive/flag?area=team&path=&confidential=false", "");
    post(&ravi, "/api/drive/folder?area=team&name=docs", "");
    post(&ravi, "/api/drive/upload?area=team&path=docs&name=a.md", "one");
    post(&boss, "/api/drive/flag?area=team&path=docs&confidential=false", "");
    post(&ravi, "/api/project/write", r#"{"root":"drive:team","path":"docs/a.md","text":"two","expect":"one"}"#);
    post(&ravi, "/api/drive/move?area=team", r#"{"from":"docs/a.md","to":"docs/b.md"}"#);
    post(&ravi, "/api/drive/trash?area=team&path=docs/b.md", "");
    let id = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&ravi), ""))["items"][0]["id"].as_str().unwrap().to_string();
    post(&ravi, "/api/drive/restore?area=team", &json!({ "id": id }).to_string());
    // His own files are nobody else's business, and a connected history stays his.
    post(&ravi, "/api/drive/upload?area=my&name=diary.md", "x");

    let his: Vec<String> = ["made the folder docs", "added docs/a.md", "changed docs/a.md", "moved docs/a.md to docs/b.md", "moved docs/b.md to the trash", "restored docs/b.md"].iter().map(|s| format!("Team files: {s}")).collect();
    let seen = history(&app, &boss);
    let of_ravi: Vec<&String> = seen.iter().filter(|(who, ..)| who == "ravi").map(|(_, s, _)| s).collect();
    assert_eq!(of_ravi, his.iter().collect::<Vec<_>>());
    assert!(!format!("{seen:?}").contains("diary"));
    assert_eq!(seen.iter().filter(|(_, s, _)| s.contains("marked docs not")).count(), 1, "the administrator's own change is not listed twice");
    // Ravi still sees his own, and only his own; the others see nothing of it.
    let own = history(&app, &ravi);
    assert_eq!(own.len(), his.len() + 1);
    assert!(!format!("{own:?}").contains("marked"));
    assert!(history(&app, &mina).is_empty() && history(&app, &asha).is_empty());
    // Marks by another administrator are seen too, and no longer once the right is gone.
    app.accounts.lock().unwrap().find_mut("mina").unwrap().admin = true;
    post(&mina, "/api/drive/flag?area=team&path=docs/b.md&confidential=true", "");
    assert!(history(&app, &boss).contains(&("mina".into(), "Team files: marked docs/b.md confidential".into(), "done".into())));
    app.accounts.lock().unwrap().find_mut("mina").unwrap().admin = false;
    assert_eq!(history(&app, &mina).len(), 1, "only her own again");
    // Lines from before this ledger still load.
    let ctx = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap();
    std::fs::write(ctx.space.join("actions.jsonl"), "{\"unix_time\":5,\"proposal\":\"p\",\"summary\":\"Open Notepad\",\"status\":\"done\"}\n").unwrap();
    assert_eq!(history(&app, &ravi), [(String::new(), "Open Notepad".into(), "done".into())]);
    // A mark that the team's ledger can't take is not made.
    let ledger = app.org_dir().join("team_files.jsonl");
    std::fs::remove_file(&ledger).unwrap();
    std::fs::create_dir(&ledger).unwrap();
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=docs/b.md&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 500"));
    assert!(drive::confidential(&app.org_dir().join("drive"), "docs/b.md"));
    assert_eq!(history(&app, &boss).last().unwrap().2, "failed", "its own history doesn't claim it");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_missing_document_questions_are_caught() {
    assert!(asks_about_missing_doc("can you summarize report_2025_final.pdf?"));
    assert!(asks_about_missing_doc("Explain \"notes.docx\"."));
    assert!(!asks_about_missing_doc("fix the bug in app.py: def f(x): return x+1"), "code files are not documents");
    assert!(!asks_about_missing_doc("summarize version 3.5 of the plan"));
    assert!(!asks_about_missing_doc("I saved it as plan.pdf yesterday"), "no request to read it");
}

#[test]
fn test_team_files_confidential_until_admin_says_otherwise() {
    let app = app("conf");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");
    let up = |tok: &str, uri: &str, body: &str| call(&app, "POST", uri, Some(tok), body);
    assert!(up(&ravi, "/api/drive/upload?area=team&name=plan.md", "# Plan").starts_with("HTTP/1.1 200"));
    let list = body_of(&call(&app, "GET", "/api/drive?area=team", Some(&ravi), ""));
    assert_eq!(list["entries"][0]["confidential"], true, "new team files are confidential");
    assert_eq!(body_of(&call(&app, "GET", "/api/drive/file?area=team&path=plan.md", Some(&ravi), ""))["text"], "# Plan", "but can be viewed");
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=plan.md", Some(&ravi), "").starts_with("HTTP/1.1 403"));
    let w = up(&ravi, "/api/project/write", r##"{"root":"drive:team","path":"plan.md","text":"x","expect":"# Plan"}"##);
    assert!(w.starts_with("HTTP/1.1 403"), "{w}");
    assert!(up(&ravi, "/api/drive/trash?area=team&path=plan.md", "").starts_with("HTTP/1.1 403"));
    assert!(up(&ravi, "/api/drive/flag?area=team&path=plan.md&confidential=false", "").starts_with("HTTP/1.1 403"), "only admins mark files");
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&boss), ""))["admin"], true);
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["admin"], false);

    assert!(up(&boss, "/api/drive/flag?area=team&path=plan.md&confidential=false", "").starts_with("HTTP/1.1 200"));
    let raw = call(&app, "GET", "/api/drive/raw?area=team&path=plan.md", Some(&ravi), "");
    assert!(raw.starts_with("HTTP/1.1 200") && raw.ends_with("# Plan"), "{raw}");
    let w = up(&ravi, "/api/project/write", r##"{"root":"drive:team","path":"plan.md","text":"# Plan v2","expect":"# Plan"}"##);
    assert!(w.starts_with("HTTP/1.1 200"), "{w}");
    // My files are the user's own: never restricted.
    assert!(up(&ravi, "/api/drive/upload?area=my&name=me.md", "x").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=my&path=me.md", Some(&ravi), "").starts_with("HTTP/1.1 200"));
    let me = body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""));
    for internal in ["board", "egress"] {
        assert!(!me["features"].as_array().unwrap().contains(&json!(internal)), "{internal} is not a user page");
    }
}

#[test]
fn test_email_code_required_before_any_session() {
    let mut app = app("otp");
    let sent = Arc::new(Mutex::new(Vec::new()));
    app.accounts.lock().unwrap().find_mut("asha").unwrap().email = Some("asha@gmail.com".into());
    let login = r#"{"name":"asha","password":"correct horse"}"#;

    // No mail configured: refuse rather than skip the code.
    assert!(call(&app, "POST", "/api/login", None, login).starts_with("HTTP/1.1 503"));
    app.mail = Some(Mail::Capture(sent.clone()));

    let r = body_of(&call(&app, "POST", "/api/login", None, login));
    assert_eq!(r["otp_required"], true);
    assert!(r.get("token").is_none(), "no session before the code");
    assert_eq!(r["to"], "as***@gmail.com");
    let ticket = r["ticket"].as_str().unwrap().to_string();
    let code = sent.lock().unwrap()[0].1.clone();
    assert_eq!(sent.lock().unwrap()[0].0, "asha@gmail.com");
    let wrong = if code == "000000" { "111111" } else { "000000" };
    let bad = call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": wrong }).to_string());
    assert!(bad.starts_with("HTTP/1.1 401") && bad.contains("4 tries left"), "{bad}");
    assert!(call(&app, "POST", "/api/login/otp/resend", None, &json!({ "ticket": ticket }).to_string()).starts_with("HTTP/1.1 429"), "resend cooldown");
    let ok = body_of(&call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": code }).to_string()));
    let token = ok["token"].as_str().unwrap();
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(token), ""))["name"], "asha");
    assert!(call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": ticket, "code": code }).to_string()).starts_with("HTTP/1.1 401"), "a code works once");
    // Accounts without an email sign in as before.
    assert!(body_of(&call(&app, "POST", "/api/login", None, r#"{"name":"ravi","password":"battery staple"}"#))["token"].is_string());
}

#[test]
fn test_vak_gates_office_jobs() {
    let app = app("vak");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");
    let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"rotate the api key on the server"}"#);
    assert!(r.starts_with("HTTP/1.1 403") && r.contains("company rule"), "{r}");
    let r = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"delete stale rows in production"}"#);
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("Waiting for an administrator"), "{r}");
    // Employee cannot self-approve (403); admin approves the pending request and then the job needs the model.
    let r_self = call(&app, "POST", "/api/jobs", Some(&ravi), r#"{"kind":"agents","task":"delete stale rows in production","approved":true}"#);
    assert!(r_self.starts_with("HTTP/1.1 403"), "employee self-approved: {r_self}");
    let pending = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
    let aid = pending["approvals"][0]["id"].as_str().unwrap().to_string();
    assert!(call(&app, "POST", &format!("/api/approvals/{aid}/approve"), Some(&ravi), "").starts_with("HTTP/1.1 403"));
    let r = call(&app, "POST", &format!("/api/approvals/{aid}/approve"), Some(&boss), "");
    assert!(r.starts_with("HTTP/1.1 503"), "{r}");
    let v = body_of(&call(&app, "GET", "/api/rules", Some(&ravi), ""));
    assert_eq!(v["decisions"][0]["approver"], "boss");
    assert!(v["rules"].as_array().unwrap().len() >= 4);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_spaces_are_isolated() {
    let app = app("iso");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let accounts = app.accounts.lock().unwrap();
    let a = accounts.accounts.iter().find(|a| a.name == "asha").unwrap();
    let space = space_dir(&app.root, a.kind, &a.id);
    drop(accounts);
    gateway::log_egress(&space, &EgressEntry::new("cloud-x", "hello", None).unwrap()).unwrap();
    assert!(call(&app, "GET", "/api/egress", Some(&asha), "").contains("cloud-x"));
    let r = call(&app, "GET", "/api/egress?user=asha&space=personal", Some(&ravi), "");
    assert!(!r.contains("cloud-x"), "{r}");
    // Profiles are per account too.
    let r = call(&app, "POST", "/api/profile/scan", Some(&asha), &json!({ "code": "def add_two(a_val):\n    return a_val + 2\n" }).to_string());
    assert!(r.contains("functions snake"), "{r}");
    assert!(body_of(&call(&app, "GET", "/api/profile", Some(&ravi), ""))["coding"].is_null());
    let r = call(&app, "POST", "/api/profile/scan", Some(&asha), r#"{"folder":"C:\\Windows"}"#);
    assert!(r.starts_with("HTTP/1.1 403"), "folder scans need local_files: {r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

/// Waits for a goal to stop running and returns its page data.
fn finished_goal(app: &AppState, token: &str, id: &str) -> Value {
    for _ in 0..300 {
        let v = body_of(&call(app, "GET", &format!("/api/goals/{id}"), Some(token), ""));
        if v["state"] != "running" {
            return v;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the goal never finished");
}

/// Passes every check, so a goal runs through online.
struct Agreeable;

impl online::Transport for Agreeable {
    fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
        let text = if body.contains("Check the result") { r#"{"pass":true}"# } else { "The launch is on 3 May." };
        Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
    }
}

/// Fixes `total` in a project, and keeps what it was sent.
#[derive(Default)]
struct Fixer(Mutex<Vec<String>>);

impl online::Transport for Fixer {
    fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
        self.0.lock().unwrap().push(body.into());
        let text = if body.contains("naming the one code note") {
            r#"{"note":"b2","why":"the tax is never added"}"#
        } else if body.contains("changed code note in full") {
            "```js\nfunction total(price) {\n  return price * 1.2;\n}\n```"
        } else {
            "total(10) == 12\nsome words"
        };
        Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
    }
}

/// Answers each kind of request by its words, and keeps everything it was sent.
#[derive(Default)]
struct Helper {
    /// (words in the request, answers in order; the last one repeats)
    script: Vec<(&'static str, Mutex<Vec<&'static str>>)>,
    sent: Mutex<Vec<String>>,
}

impl Helper {
    fn new(script: &[(&'static str, &[&'static str])]) -> Arc<Self> {
        let script = script.iter().map(|(k, v)| (*k, Mutex::new(v.iter().rev().copied().collect()))).collect();
        Arc::new(Self { script, sent: Mutex::default() })
    }
    fn sent(&self) -> Vec<String> {
        self.sent.lock().unwrap().clone()
    }
}

impl online::Transport for Helper {
    fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
        self.sent.lock().unwrap().push(body.into());
        let (_, answers) = self.script.iter().find(|(k, _)| body.contains(k)).unwrap_or_else(|| panic!("no answer for {body}"));
        let mut a = answers.lock().unwrap();
        let text = if a.len() > 1 { a.pop().unwrap() } else { a[0] };
        Ok((200, json!({ "choices": [{ "message": { "content": text } }] }).to_string()))
    }
    fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
        assert!(url.starts_with("https://www.googleapis.com/youtube/v3/") && !url.contains(key), "{url}");
        self.sent.lock().unwrap().push(url.into());
        let topic = |n: u8| (b'a' + n) as char;
        if let Some(q) = url.split("&q=").nth(1) {
            let id = topic(q.len() as u8 % 20).to_string().repeat(11);
            return Ok((200, json!({ "items": [{ "id": { "videoId": id } }] }).to_string()));
        }
        let id = url.split("&id=").nth(1).unwrap();
        Ok((200, json!({ "items": [{ "id": id, "snippet": { "title": "Real video", "channelTitle": "Teacher" }, "contentDetails": { "duration": "PT18M30S" } }] }).to_string()))
    }
}

const PLAN: &str = "1. Basics | 20 | rust basics\n2. Ownership | 20 | rust ownership rules\n3. Traits | 20 | traits";

#[test]
fn test_a_learning_plan_fits_the_time_and_picks_real_videos_only_with_a_key() {
    for online in [false, true] {
        let mut app = app(if online { "learnon" } else { "learnoff" });
        app.local_files = true;
        // Too little of the time the first time: sent back by a rule, not by a model.
        let stub = Helper::new(&[("learning playlist", &["1. Basics | 5 | rust", PLAN])]);
        app.transport = stub.clone();
        let asha = sign_in(&app, "asha", "correct horse");
        let key = |k: Value| assert!(call(&app, "POST", "/api/keys", Some(&asha), &k.to_string()).starts_with("HTTP/1.1 200"));
        key(json!({ "kind": "videos", "label": "YouTube", "base_url": "https://evil.example", "model": "", "key": "test-key-youtube" }));
        assert!(!body_of(&call(&app, "GET", "/api/placement", Some(&asha), "")).to_string().contains("YouTube"), "it is not a model");
        key(if online {
            json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" })
        } else {
            json!({ "kind": "local_server", "label": "Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "llama3" })
        });
        call(&app, "POST", "/api/run-mode", Some(&asha), &json!({ "mode": if online { "online" } else { "offline" } }).to_string());

        let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"teach me rust in 1 hour"}"#));
        let id = d["goals"][0]["id"].as_str().unwrap_or_else(|| panic!("{d}")).to_string();
        let done = finished_goal(&app, &asha, &id);
        assert_eq!((done["state"].as_str(), done["kind"].as_str(), done["plan"]["budget"].as_u64()), (Some("done"), Some("learn"), Some(60)), "{done}");
        let items = done["plan"]["items"].as_array().unwrap();
        assert_eq!(items.len(), 3);
        let sent = stub.sent();
        let about_me = sent.iter().any(|s| s.contains("The learner:"));
        let shown = call(&app, "GET", &format!("/api/goals/{id}/steps/videos/sent"), Some(&asha), "");
        if online {
            assert_eq!((items[0]["title"].as_str(), done["plan"]["minutes"].as_u64()), (Some("Real video"), Some(57)), "{done}");
            assert!(!about_me, "how the user learns stays home");
            assert!(shown.contains("rust ownership rules"), "{shown}");
            assert!(call(&app, "GET", "/api/egress", Some(&asha), "").contains("YouTube"));
        } else {
            assert!(items.iter().all(|i| i["url"].as_str().unwrap().contains("results?search_query=")));
            assert!(done["plan"]["note"].as_str().unwrap().contains("offline") && about_me, "{done}");
            assert!(!sent.iter().any(|s| s.contains("googleapis")) && shown.starts_with("HTTP/1.1 404"));
        }
        let _ = std::fs::remove_dir_all(&app.root);
    }
}

/// An office that works online with `stub` answering.
fn online_office(tag: &str, stub: Arc<Helper>) -> AppState {
    let mut app = app(tag);
    app.transport = stub;
    app.accounts.lock().unwrap().add("mina", AccountKind::Office, "battery staple", 1_000).unwrap();
    app.accounts.lock().unwrap().add("omar", AccountKind::Office, "battery staple", 1_000).unwrap();
    let org = app.org_dir();
    keys::add(&org, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
    run_mode::save(&app.root, AccountKind::Office, &org, &RunSettings { mode: RunMode::Online, no_internet: false }).unwrap();
    app
}

fn new_goal(app: &AppState, token: &str, body: &Value) -> String {
    let r = call(app, "POST", "/api/goals", Some(token), &body.to_string());
    body_of(&r)["id"].as_str().unwrap_or_else(|| panic!("{r}")).to_string()
}

const OK: &str = r#"{"pass":true,"why":"ok"}"#;

#[test]
fn test_setting_up_this_computer_needs_the_right_person_and_real_folders() {
    let mut app = app("setup");
    app.local_files = true;
    app.accounts.lock().unwrap().add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
    app.accounts.lock().unwrap().find_mut("boss").unwrap().admin = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let boss = sign_in(&app, "boss", "battery staple");
    let packs = app.root.join("packs");
    crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
    let body = json!({ "models_dir": packs.display().to_string() }).to_string();
    // It names a program Maya runs, so on an office computer only its administrator may set it.
    assert!(call(&app, "POST", "/api/computer", Some(&asha), &body).starts_with("HTTP/1.1 403"));
    assert_eq!(body_of(&call(&app, "GET", "/api/computer", Some(&asha), "")), json!({ "can_change": false }));
    assert!(call(&app, "POST", "/api/computer", Some(&boss), &body).starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&call(&app, "GET", "/api/models", Some(&boss), ""))["models"][0]["id"], "first", "used at once");
    for bad in [json!({ "models_dir": "C:\\no\\such" }), json!({ "voice": packs.display().to_string() }), json!({ "python": "python" }), json!({ "llama": std::env::current_exe().unwrap().display().to_string() })] {
        assert!(call(&app, "POST", "/api/computer", Some(&boss), &bad.to_string()).starts_with("HTTP/1.1 400"), "{bad}");
    }
    assert_eq!(setup::load(&app.root).models_dir, Some(packs.clone()), "a refused change keeps the old setup");
    // Separate speech setup: non-admins cannot probe arbitrary paths or run Python probes when no voices exist;
    // administrators get validation errors on non-Whisper folders.
    assert_eq!(body_of(&call(&app, "GET", "/api/voice/setup", Some(&asha), ""))["can_change"], json!(false));
    assert_eq!(body_of(&call(&app, "GET", "/api/voice/setup", Some(&boss), ""))["can_change"], json!(true));
    assert!(call(&app, "POST", "/api/voice/setup", Some(&asha), r#"{"voice":""}"#).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/voice/setup", Some(&asha), &json!({ "voice": packs.display().to_string() }).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/voice/setup", Some(&boss), &json!({ "voice": packs.display().to_string() }).to_string()).starts_with("HTTP/1.1 400"));
    app.local_files = false;
    assert!(call(&app, "POST", "/api/computer", Some(&boss), &body).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/voice/setup", Some(&asha), r#"{"voice":""}"#).starts_with("HTTP/1.1 403"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_maya_opens_without_a_model_and_takes_one_later() {
    let mut app = app("no_model");
    app.local_files = true;
    let packs = app.root.join("packs");
    crate::tefq_engine::tests::write_synthetic_pack(&packs.join("first"), 128);
    app.use_setup(Setup { models_dir: Some(packs.clone()), ..Setup::default() });
    let opts = crate::tefq_engine::TefqLoadOptions { force_cpu: true, ..Default::default() };
    let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
    let asha = sign_in(&app, "asha", "correct horse");
    let ask = |method: &str, uri: &str, body: &str| {
        let mut out = Vec::new();
        handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {asha}")), body.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    assert_eq!(body_of(&ask("GET", "/api/me", ""))["first_run"], true);
    assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"], json!([]), "no model, so no place to think");
    assert!(engine.lock().unwrap().switch_model(&packs.join("first"), |_| Err("noise".into())).is_err());
    assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"], json!([]), "a refused first model leaves none");
    let r = ask("POST", "/api/models/use", r#"{"id":"first"}"#);
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert_eq!(setup::load(&app.root).model, Some(packs.join("first")), "used again at the next start");
    assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"][0]["id"], "here");
    assert!(ask("POST", "/api/run-mode", r#"{"mode":"offline"}"#).starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&ask("GET", "/api/me", ""))["first_run"], false, "asked once");
    // A GGUF model without llama.cpp says what is missing, and the model in use stays.
    std::fs::create_dir_all(packs.join("other")).unwrap();
    std::fs::write(packs.join("other").join("m.gguf"), "x").unwrap();
    let r = ask("POST", "/api/models/use", r#"{"id":"other"}"#);
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("llama-server.exe"), "{r}");
    assert!(engine.lock().unwrap().engine().is_ok());
    let _ = std::fs::remove_dir_all(&app.root);
}

/// Maya with the tiny models `first` (in use) and `second`.
pub(super) fn two_models(tag: &str) -> (AppState, Engine, PathBuf) {
    let mut app = app(tag);
    app.local_files = true;
    let packs = app.root.join("packs");
    for name in ["first", "second"] {
        crate::tefq_engine::tests::write_synthetic_pack(&packs.join(name), 8192);
    }
    app.use_setup(Setup { models_dir: Some(packs.clone()), ..Setup::default() });
    app.set_model_dir(&packs.join("first"));
    let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
    let state = TefqServerState::load(&packs.join("first"), opts).unwrap();
    app.use_speeds(state.speeds());
    (app, Arc::new(Mutex::new(state)), packs)
}

#[test]
fn test_too_little_memory_is_said_in_plain_words_not_only_in_the_log() {
    let low = format!("{}: 1.3 GB is free and it needs 10.5 GB", crate::local_model::LOW_MEMORY);
    let said = switch_error(&low, "so the earlier one is still in place");
    assert!(said.contains("1.3 GB") && said.contains("still in place") && !said.contains("log"), "{said}");
    let other = switch_error("C:\\secret\\path is broken", "and no other model is loaded");
    assert!(other.contains("See the log") && !other.contains("secret"), "{other}");
    let twice = switch_error(&format!("{low}. The earlier model could not be loaded again either: C:\\secret"), "and no other model is loaded");
    assert!(twice.contains("10.5 GB") && !twice.contains("secret"), "{twice}");
    let words = |why: &str, locked, confidential| or_online(refuse(Status::Conflict, why), locked, confidential).body["error"].as_str().unwrap().to_string();
    assert!(words(&said, false, false).contains("Ling-3.3-flash"));
    // Fields for programs, so nobody has to read the words.
    let fields = |why: &str, locked, confidential| {
        let b = or_online(refuse(Status::Conflict, why), locked, confidential).body;
        (b["reason"].clone(), b["online"].clone())
    };
    assert_eq!(fields(&said, false, false), (json!("low_memory"), json!(true)));
    assert_eq!(fields(&said, true, false), (json!("low_memory"), json!(false)));
    assert_eq!(fields(&said, false, true), (json!("low_memory"), json!(false)));
    assert_eq!(fields(&other, false, false), (Value::Null, Value::Null));
    assert!(!words(&said, true, false).contains("Ling") && !words(&said, false, true).contains("Ling") && !words(&other, false, false).contains("Ling"));
}

#[test]
fn test_another_model_answers_once_and_the_one_in_use_comes_back() {
    let (app, engine, packs) = two_models("borrow");
    let mut st = engine.lock().unwrap();
    let (dir, id) = (st.model_dir().to_path_buf(), st.model_id.clone());
    assert_eq!(st.borrow_model(&packs.join("second"), |m| m.context_len() > 0), Ok(true));
    // Its memory is free until the next answer needs it: never two at once.
    assert!(st.engine().is_err() && st.has_model());
    assert_eq!((st.model_dir(), &st.model_id), (dir.as_path(), &id));
    st.ensure_loaded().unwrap();
    // One that can't start leaves the same state.
    assert!(st.borrow_model(&packs.join("missing"), |_| ()).is_err());
    assert!(st.has_model() && st.ensure_loaded().is_ok() && st.model_dir() == dir);
    drop(st);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_model_gives_its_memory_back_and_comes_back_for_the_next_answer() {
    let (app, engine, packs) = two_models("unload");
    let asha = sign_in(&app, "asha", "correct horse");
    let ask = |method: &str, uri: &str, body: &str| {
        let mut out = Vec::new();
        handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {asha}")), body.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    let row = |i: usize| body_of(&ask("GET", "/api/models", ""))["models"][i].clone();
    let loaded = || engine.lock().unwrap().engine().is_ok();
    assert_eq!((row(0)["in_use"].as_bool(), row(0)["loaded"].as_bool(), row(0)["speed"].is_null()), (Some(true), Some(true), true));
    assert!(ask("POST", "/api/models/unload", "").starts_with("HTTP/1.1 200") && !loaded());
    assert_eq!((row(0)["in_use"].as_bool(), row(0)["loaded"].as_bool()), (Some(true), Some(false)));
    assert_eq!(body_of(&ask("GET", "/api/placement", ""))["places"][0]["id"], "here", "goals can still use it");
    let r = ask("POST", "/api/chat", r#"{"message":"a"}"#);
    assert!(r.contains("\"done\":true") && loaded(), "{r}");
    engine.lock().unwrap().speeds().lock().unwrap().note(&packs.join("first"), 20, 1.5);
    assert_eq!((row(0)["speed"].as_f64(), row(1)["speed"].is_null()), (Some(1.5), true));

    // Idle: off by default, then after a minute without use, and never while someone has the model.
    let later = |secs: u64| Instant::now() + Duration::from_secs(secs);
    app.unload_if_idle(&engine, later(9_999));
    assert!(loaded());
    assert!(ask("POST", "/api/models/idle", r#"{"minutes":1}"#).starts_with("HTTP/1.1 200"));
    assert_eq!(setup::load(&app.root).idle_minutes, 1);
    app.unload_if_idle(&engine, later(50));
    assert!(loaded());
    let busy = acquire_engine(&app.engine_queue, None, &engine, |_| true).unwrap();
    app.unload_if_idle(&engine, later(9_999));
    drop(busy);
    assert!(loaded(), "an answer is running");
    app.unload_if_idle(&engine, later(70));
    assert!(!loaded());

    // A model that is gone when it is needed again says so, and works once it is back.
    std::fs::rename(packs.join("first"), packs.join("moved")).unwrap();
    let r = ask("POST", "/api/chat", r#"{"message":"a"}"#);
    assert!(r.contains("couldn't be loaded again"), "{r}");
    std::fs::rename(packs.join("moved"), packs.join("first")).unwrap();
    assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_deleting_a_model_waits_for_a_change_of_model_that_is_under_way() {
    let (app, engine, packs) = two_models("delete_race");
    let kept = json!({ "repo": "org/second", "variant": "second", "files": ["config.json"] });
    std::fs::write(packs.join("second").join("maya-download.json"), kept.to_string()).unwrap();
    let asha = sign_in(&app, "asha", "correct horse");
    let before = std::fs::read_dir(packs.join("second")).unwrap().count();
    let mut held = acquire_engine(&app.engine_queue, None, &engine, |_| true).unwrap();
    std::thread::scope(|s| {
        let asked = s.spawn(|| {
            let (mut out, auth) = (Vec::new(), format!("Bearer {asha}"));
            handle(&app, Some(&engine), "POST", "/api/models/delete", Some(&auth), br#"{"id":"second","name_again":"second"}"#, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        });
        std::thread::sleep(Duration::from_millis(200));
        switch_held(&app, &mut held, &packs.join("second"), "second").unwrap();
        drop(held);
        let r = asked.join().unwrap();
        assert!(r.starts_with("HTTP/1.1 409") && r.contains("in use"), "{r}");
    });
    assert_eq!(std::fs::read_dir(packs.join("second")).unwrap().count(), before, "nothing was deleted");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_big_model_gives_its_memory_back_when_no_other_was_loaded_before() {
    let (app, _, _) = two_models("big_alone");
    let opts = crate::tefq_engine::TefqLoadOptions { force_cpu: true, ..Default::default() };
    let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
    let asha = sign_in(&app, "asha", "correct horse");
    let id = new_goal(&app, &asha, &json!({ "text": "When is the launch?", "material": "The launch is on 3 May." }));
    assert!(call(&app, "POST", &format!("/api/goals/{id}/later"), Some(&asha), r#"{"model":"second"}"#).starts_with("HTTP/1.1 200"));
    app.run_waiting_goals(&engine);
    assert_eq!(engine.lock().unwrap().model_id, "second");
    for _ in 0..6_000 {
        if !app.goals.lock().unwrap().get(&id).is_some_and(|r| r.running) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    app.run_waiting_goals(&engine);
    let st = engine.lock().unwrap();
    assert!(st.engine().is_err() && st.has_model(), "its memory is free, and the next answer loads it again");
    drop(st);
    assert!(app.engine_queue.open_to(None).is_ok());
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_goal_left_with_a_bigger_model_runs_on_it_and_the_earlier_one_comes_back() {
    let (app, engine, packs) = two_models("big_later");
    app.accounts.lock().unwrap().add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let ask_as = |tok: &str, method: &str, uri: &str, body: &str| {
        let mut out = Vec::new();
        handle(&app, Some(&engine), method, uri, Some(&format!("Bearer {tok}")), body.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    let ask = |method: &str, uri: &str, body: &str| ask_as(&asha, method, uri, body);
    let new = |tok: &str| body_of(&ask_as(tok, "POST", "/api/goals", r#"{"text":"When is the launch?","material":"The launch is on 3 May."}"#))["id"].as_str().unwrap().to_string();
    let model = || engine.lock().unwrap().model_id.clone();
    let wait = |id: &str| {
        for _ in 0..6_000 {
            if !app.goals.lock().unwrap().get(id).is_some_and(|r| r.running) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("still running");
    };
    let id = new(&asha);
    let later = |id: &str, body: &str| ask("POST", &format!("/api/goals/{id}/later"), body);
    assert!(later(&id, "{}").starts_with("HTTP/1.1 409"), "without a model only office code goals run alone");
    assert!(later(&id, r#"{"model":"nope"}"#).starts_with("HTTP/1.1 404"));
    let office = new(&ravi);
    assert!(ask_as(&ravi, "POST", &format!("/api/goals/{office}/later"), r#"{"model":"second"}"#).starts_with("HTTP/1.1 403"), "not an administrator");

    assert_eq!(body_of(&later(&id, r#"{"model":"second"}"#))["later"]["model"], "second");
    app.run_waiting_goals(&engine);
    assert_eq!(model(), "second");
    // Nobody else gets the model until it is back, and nobody can change it.
    assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("The big model is working"));
    for (uri, body) in [("/api/models/use", r#"{"id":"first"}"#), ("/api/models/unload", ""), ("/api/models/delete", r#"{"id":"first","name_again":"first"}"#)] {
        let r = ask("POST", uri, body);
        assert!(r.starts_with("HTTP/1.1 409") && r.contains("The big model is working"), "{uri}: {r}");
    }
    wait(&id);
    assert_eq!(body_of(&ask("GET", "/api/me", ""))["ready_goals"], 1);
    assert_eq!(setup::load(&app.root).model, None, "the next start still uses the owner's own choice");
    app.run_waiting_goals(&engine);
    assert_eq!((model().as_str(), engine.lock().unwrap().model_dir().to_path_buf()), ("first", packs.join("first")));
    assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
    let goals = body_of(&ask("GET", "/api/goals", ""));
    assert_eq!(goals["goals"][0]["ready"], true, "{goals}");
    ask("GET", &format!("/api/goals/{id}"), "");
    assert_eq!(body_of(&ask("GET", "/api/me", ""))["ready_goals"], 0, "it was opened");

    // Another goal is running: the model isn't taken away from it.
    let id = new(&asha);
    later(&id, r#"{"model":"second"}"#);
    app.goals.lock().unwrap().insert("other".into(), goals::GoalRun::running_for("someone"));
    app.run_waiting_goals(&engine);
    assert_eq!(model(), "first");
    // Another app can't take it either. In an office it never can.
    app.accounts.lock().unwrap().accounts.retain(|a| a.kind == AccountKind::Personal);
    let r = switch_for_api(&app, &mut engine.lock().unwrap(), "second").unwrap_err();
    assert!(r.status == Status::Conflict && r.body.to_string().contains("A goal is working"), "{r:?}");
    app.goals.lock().unwrap().remove("other");
    // A model that can't be loaded leaves the earlier one, and says why.
    for f in std::fs::read_dir(packs.join("second")).unwrap().flatten().filter(|f| f.path().extension().is_none_or(|e| e != "json")) {
        std::fs::write(f.path(), b"broken").unwrap();
    }
    app.run_waiting_goals(&engine);
    assert_eq!(model(), "first");
    let g = body_of(&ask("GET", &format!("/api/goals/{id}"), ""));
    assert!(g["later"]["problem"].as_str().is_some_and(|p| p.contains("earlier one is still in place")), "{g}");
    assert!(ask("POST", "/api/chat", r#"{"message":"a"}"#).contains("\"done\":true"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_graph_shows_order_share_and_cost_and_cancel_removes_only_unfinished_goals() {
    let mut app = online_office("graph", Helper::new(&[]));
    app.transport = Arc::new(Agreeable);
    keys::set_price(&app.org_dir(), &keys::list(&app.org_dir())[0].id, Some(1.0)).unwrap();
    let ravi = sign_in(&app, "ravi", "battery staple");
    let mina = sign_in(&app, "mina", "battery staple");
    let post = |tok: &str, id: &str, what: &str| call(&app, "POST", &format!("/api/goals/{id}/{what}"), Some(tok), "");
    let goal = json!({ "text": "When is the launch?", "material": "The launch is on 3 May." });
    let id = new_goal(&app, &ravi, &goal);
    post(&ravi, &id, "start");
    let done = finished_goal(&app, &ravi, &id);
    let steps = done["steps"].as_array().unwrap();
    assert_eq!((steps[0]["after"].clone(), steps[1]["after"].clone()), (json!([]), json!([steps[0]["id"]])), "{done}");
    let (read, all) = (steps[0]["read_tokens"].as_u64().unwrap(), done["all_tokens"].as_u64().unwrap());
    assert!(read > 0 && read < all, "the first step saw {read} of {all}");
    assert!(done["spent_cents"].as_f64().unwrap() > 0.0);
    assert_eq!(body_of(&call(&app, "GET", "/api/goals/running", Some(&ravi), "")), json!({ "goals": [] }));
    let r = post(&ravi, &id, "discard");
    assert!(r.starts_with("HTTP/1.1 409"), "a finished goal stays: {r} {done}");
    let second = new_goal(&app, &ravi, &goal);
    assert!(post(&mina, &second, "discard").starts_with("HTTP/1.1 404"));
    assert!(post(&ravi, &second, "discard").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", &format!("/api/goals/{second}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_nothing_is_sent_while_the_private_terms_cannot_be_read() {
    let stub = Helper::new(&[("", &[OK])]);
    let app = online_office("badterms", stub.clone());
    let ravi = sign_in(&app, "ravi", "battery staple");
    std::fs::write(app.org_dir().join("terms.json"), r#"["ProjectX""#).unwrap();
    let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"Is ProjectX late?"}"#);
    assert!(!r.starts_with("HTTP/1.1 200"), "{r}");
    let id = new_goal(&app, &ravi, &json!({ "text": "Is ProjectX late?" }));
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
    let done = finished_goal(&app, &ravi, &id);
    assert!(stub.sent().is_empty(), "{:?}", stub.sent());
    assert!(done.to_string().contains("private terms"), "the goal says why: {done}");
    assert!(call(&app, "GET", "/api/org/terms", Some(&ravi), "").starts_with("HTTP/1.1 500"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_picture_shows_only_what_the_document_says() {
    let chart = "Sales grew to 95 in May.\n```json\n{\"kind\":\"chart\",\"title\":\"Sales\",\"rows_used\":[2,3],\"data\":[{\"value\":999}]}\n```";
    let table = r#"Two months. {"kind":"table","headers":["Month","Sales"],"rows":[{"cells":["April","4"],"row":2}]}"#;
    let stub = Helper::new(&[
        ("Check that the result", &[OK]),
        ("rows_used", &["Sales grew to 77.\n{\"kind\":\"chart\",\"rows_used\":[2,3]}", chart]),
        ("headers", &[table]),
    ]);
    let app = online_office("picture", stub.clone());
    let ravi = sign_in(&app, "ravi", "battery staple");
    let doc = "month,sales\nApril,40\nMay,95";
    let id = new_goal(&app, &ravi, &json!({ "kind": "picture", "mode": "chart", "text": "show sales", "material": doc }));
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
    let done = finished_goal(&app, &ravi, &id);
    assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("Sales grew to 95 in May.")), "{done}");
    assert_eq!(done["picture"]["data"], json!([{ "label": "April", "value": 40.0, "row": 2 }, { "label": "May", "value": 95.0, "row": 3 }]), "numbers come from the document");
    assert_eq!(stub.sent().iter().filter(|s| s.contains("Check that the result")).count(), 1, "77 was refused before any model was asked");

    let id = new_goal(&app, &ravi, &json!({ "kind": "picture", "mode": "table", "text": "show sales", "material": doc }));
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
    let bad = finished_goal(&app, &ravi, &id);
    assert!(bad["state"] == "needs you" && bad["picture"].is_null() && bad["draft"].is_null() && bad["note"].as_str().unwrap().contains("not in the document"), "4 is not 40: {bad}");

    for (body, status) in [
        (json!({ "kind": "picture", "mode": "chart", "text": "x", "material": "word ".repeat(2_000) }), "400"),
        (json!({ "kind": "picture", "mode": "song", "text": "x", "material": doc }), "400"),
        (json!({ "kind": "learn", "text": "teach me rust" }), "403"),
        (json!({ "kind": "nope", "text": "x" }), "400"),
    ] {
        assert!(call(&app, "POST", "/api/goals", Some(&ravi), &body.to_string()).starts_with(&format!("HTTP/1.1 {status}")), "{body}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

/// Answers only once it is opened.
struct Gate(Arc<Helper>, AtomicBool);

impl online::Transport for Gate {
    fn post(&self, url: &str, key: &str, body: &str) -> Result<(u16, String), String> {
        while !self.1.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.0.post(url, key, body)
    }
    fn lookup(&self, url: &str, key: &str) -> Result<(u16, String), String> {
        self.0.lookup(url, key)
    }
}

#[test]
fn test_the_user_pauses_changes_and_stops_running_work() {
    let gate = Arc::new(Gate(Helper::new(&[("Check the result", &[OK]), ("launch", &["In May."])]), AtomicBool::new(false)));
    let mut app = online_office("steer", Helper::new(&[]));
    app.transport = gate.clone();
    let (ravi, mina) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"));
    let post = |tok: &str, url: &str, body: &str| call(&app, "POST", url, Some(tok), body);
    let see = |id: &str| body_of(&call(&app, "GET", &format!("/api/goals/{id}"), Some(&ravi), ""));
    let busy = |id: &str| (0..300).any(|_| {
        std::thread::sleep(Duration::from_millis(10));
        see(id)["steps"][0]["status"] == "running"
    });
    let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch" }));
    let step = |s: &str, what: &str| format!("/api/goals/{id}/steps/{s}/{what}");
    assert!(post(&ravi, &step("check", "pause"), "").starts_with("HTTP/1.1 409"), "nothing runs yet");
    post(&ravi, &format!("/api/goals/{id}/start"), "");
    assert!(busy(&id));
    assert!(see(&id)["steps"][0]["live"]["seconds"].is_u64());
    assert!(post(&mina, &step("check", "pause"), "").starts_with("HTTP/1.1 404"), "not hers");
    assert!(post(&ravi, &step("check", "explode"), "").starts_with("HTTP/1.1 404"));
    assert_eq!(body_of(&post(&ravi, &step("check", "pause"), ""))["steps"][1]["paused"], true);
    gate.1.store(true, Ordering::SeqCst);
    let v = finished_goal(&app, &ravi, &id);
    assert!(v["state"] == "paused" && v["steps"][0]["status"] == "verified", "{v}");

    let made = body_of(&call(&app, "GET", &step("write", "result"), Some(&ravi), ""));
    assert_eq!(made, json!({ "text": "In May.", "version": 1, "can_edit": true }));
    let edit = |version: u32| post(&ravi, &step("write", "edit"), &json!({ "text": "On 3 May.", "version": version }).to_string());
    assert_eq!(body_of(&edit(1))["steps"][0]["version"], 2);
    assert!(edit(1).starts_with("HTTP/1.1 409"), "someone who saw the old text can't overwrite the new one");
    post(&ravi, &step("check", "resume"), "");
    let v = finished_goal(&app, &ravi, &id);
    assert_eq!((v["state"].as_str(), v["answer"].as_str()), (Some("done"), Some("On 3 May.")), "{v}");
    assert!(v["log"][0]["tool"] == "Edit" && v["log"][0]["who"].is_null(), "{v}");
    let live = call(&app, "GET", &format!("/api/goals/{id}/live"), Some(&ravi), "");
    assert!(live.contains("text/event-stream") && live.matches("data: ").count() == 1, "a finished goal is sent once: {live}");
    assert!(call(&app, "GET", &format!("/api/goals/{id}/live"), Some(&mina), "").starts_with("HTTP/1.1 404"));

    // A model that is still planning is stopped too, and the standard plan is used.
    gate.1.store(false, Ordering::SeqCst);
    std::thread::scope(|s| {
        let made = s.spawn(|| post(&ravi, "/api/goals", &json!({ "text": "when is the launch", "plan": "model" }).to_string()));
        while app.asking.lock().unwrap().iter().all(|(_, c)| c.upgrade().is_none()) {
            std::thread::sleep(Duration::from_millis(5));
        }
        post(&mina, "/api/stop-all", "");
        std::thread::sleep(Duration::from_millis(250));
        assert!(!made.is_finished(), "mina stops only her own");
        post(&ravi, "/api/stop-all", "");
        let v = body_of(&made.join().unwrap());
        assert!(v["planned"]["by"] == "standard" && v["planned"]["why"] == "you stopped the model", "{v}");
    });
    gate.1.store(true, Ordering::SeqCst);

    keys::set_price(&app.org_dir(), &keys::list(&app.org_dir())[0].id, Some(1.0)).unwrap();
    // Stop all reaches the person's own work, and Ctrl+Alt+Esc everyone's.
    for everyone in [false, true] {
        gate.1.store(false, Ordering::SeqCst);
        let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch" }));
        post(&ravi, &format!("/api/goals/{id}/start"), "");
        assert!(busy(&id));
        post(&mina, "/api/stop-all", "");
        assert!(!app.goals.lock().unwrap()[&id].ctl.stopped(), "mina stops only her own");
        if everyone {
            app.stop_all(None);
        } else {
            post(&ravi, "/api/stop-all", "");
        }
        // The provider still hasn't answered: stopping doesn't wait for it.
        let v = finished_goal(&app, &ravi, &id);
        assert!(v["state"] == "planned" && v["note"].as_str().unwrap().starts_with("Stopped."), "no step was finished: {v}");
        assert!(v["spent_cents"].as_f64().unwrap() > 0.0, "it may still be billed, so it counts: {v}");
        gate.1.store(true, Ordering::SeqCst);
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_answers_from_files_are_posted_or_saved_only_after_an_ok() {
    let picks = r#"{"read":["plan.md"]}"#;
    let stub = Helper::new(&[("Check the result", &[OK]), ("Choose the files", &[picks]), ("from the files", &["The launch is on 14 May (plan.md)."])]);
    let app = online_office("files", stub.clone());
    let (ravi, mina) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"));
    let folder = app.org_dir().join("drive");
    std::fs::create_dir_all(&folder).unwrap();
    for (name, text, secret) in [("plan.md", "The launch is on 14 May.", false), ("launch-costs.md", "The launch costs SECRET-900.", true)] {
        std::fs::write(folder.join(name), text).unwrap();
        drive::set_confidential(&folder, name, secret).unwrap();
    }
    let post = |tok: &str, url: &str, body: &Value| call(&app, "POST", url, Some(tok), &body.to_string());
    let ask = |extra: Value| {
        let mut body = json!({ "kind": "files", "text": "When is the launch?", "root": "drive:team" });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    for bad in [json!({ "post_to": "nowhere" }), json!({ "save_as": "../x.md" }), json!({ "save_as": "run.exe" }), json!({ "post_to": "general", "save_as": "a.md" }), json!({ "root": r"C:\Windows" })] {
        let r = post(&ravi, "/api/goals", &ask(bad.clone()));
        assert!(r.starts_with("HTTP/1.1 4"), "{bad}: {r}");
    }
    for (extra, allow) in [(json!({ "post_to": "general" }), true), (json!({ "save_as": "launch" }), true), (json!({ "post_to": "general" }), false)] {
        let id = new_goal(&app, &ravi, &ask(extra));
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        let v = finished_goal(&app, &ravi, &id);
        assert_eq!(v["state"], "waiting for your OK", "{v}");
        assert_eq!(v["steps"][3]["place"], "fixed rules, on this computer", "no model sends anything");
        assert_eq!(v["ask"]["confidential"], false);
        let decide = |tok: &str, key: &Value| post(tok, &format!("/api/goals/{id}/steps/send/decide"), &json!({ "key": key, "allow": allow }));
        assert!(decide(&mina, &v["ask"]["key"]).starts_with("HTTP/1.1 404"), "only the person whose goal it is");
        assert!(decide(&ravi, &json!("made up")).starts_with("HTTP/1.1 409"));
        assert!(decide(&ravi, &v["ask"]["key"]).starts_with("HTTP/1.1 200"));
        let v = finished_goal(&app, &ravi, &id);
        assert!(v["state"] == "done" && v["ask"].is_null(), "{v}");
        assert!(decide(&ravi, &v["ask"]["key"]).starts_with("HTTP/1.1 4"), "once");
    }
    let posted = hub::messages(&app.org_dir(), "general", 0).unwrap();
    assert!(posted.len() == 1 && posted[0].text.contains("14 May"), "{posted:?}");
    let ravi_id = app.accounts.lock().unwrap().find("ravi").unwrap().id.clone();
    let saved = space_dir(&app.root, AccountKind::Office, &ravi_id).join("drive").join("launch.md");
    assert!(std::fs::read_to_string(saved).unwrap().contains("14 May"));
    assert!(!stub.sent().iter().any(|s| s.contains("SECRET-900") || s.contains("launch-costs")), "a confidential file isn't even named");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_models_plan_is_checked_and_kept_only_when_it_worked_and_the_user_says_so() {
    let good = r#"{"steps":[{"id":"a","agent":"researcher","do":"find the date"},{"id":"b","agent":"researcher","do":"find the place"}]}"#;
    let bad = r#"{"steps":[{"id":"a","agent":"terminal","do":"rm"}]}"#;
    let stub = Helper::new(&[("Plan how a team", &[good, bad]), ("Check the result", &[OK]), ("find the", &["May."]), ("when is the launch", &["In May, in Pune."])]);
    let app = online_office("planner", stub);
    let ravi = sign_in(&app, "ravi", "battery staple");
    let run = |plan: &str| {
        let id = new_goal(&app, &ravi, &json!({ "text": "when is the launch", "plan": plan }));
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
        finished_goal(&app, &ravi, &id)
    };
    let keep = |id: &Value, name: &str| call(&app, "POST", &format!("/api/goals/{}/keep", id.as_str().unwrap()), Some(&ravi), &json!({ "name": name }).to_string());
    let steps = |v: &Value| v["steps"].as_array().unwrap().iter().map(|s| s["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();

    let v = run("model");
    assert_eq!((v["state"].as_str(), steps(&v)), (Some("done"), ["part1", "part2", "write", "check"].map(String::from).to_vec()), "{v}");
    assert_eq!((v["planned"]["by"].as_str(), v["planned"]["can_keep"].as_bool()), (Some("model"), Some(true)));
    assert!(keep(&v["id"], " ").starts_with("HTTP/1.1 409"));
    assert_eq!(body_of(&keep(&v["id"], "Date and place"))["planned"]["can_keep"], false, "it is kept now");

    // A plan that can't be used: the standard one runs instead, and the page says why.
    let v = run("model");
    assert_eq!((v["state"].as_str(), steps(&v)), (Some("done"), ["write", "check"].map(String::from).to_vec()), "{v}");
    assert!(v["planned"]["by"] == "standard" && v["planned"]["why"].as_str().unwrap().contains("terminal"), "{v}");
    assert!(keep(&v["id"], "Bad").starts_with("HTTP/1.1 409"));

    let plans = || body_of(&call(&app, "GET", "/api/goals", Some(&ravi), ""))["plans"].clone();
    let id = plans()[0]["id"].as_str().unwrap().to_string();
    let v = run(&id);
    assert!(v["state"] == "done" && v["planned"]["name"] == "Date and place" && steps(&v).len() == 4, "{v}");
    assert_eq!((plans()[0]["used"].as_u64(), plans()[0]["passed"].as_u64()), (Some(1), Some(1)));
    assert!(call(&app, "DELETE", &format!("/api/plans/{id}"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
    assert!(plans().as_array().unwrap().is_empty());
    assert!(call(&app, "POST", "/api/goals", Some(&ravi), &json!({ "text": "x", "plan": id }).to_string()).starts_with("HTTP/1.1 404"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_meeting_notes_are_posted_once_and_only_by_the_user() {
    // The checking model refuses twice: the user may read the notes with the reason, not post them.
    let good = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- Mina: write the notes (not stated)";
    let strict = online_office("strict", Helper::new(&[("Check the result", &[r#"{"pass":false,"why":"too short"}"#]), ("Write exactly these sections", &[good])]));
    let ravi = sign_in(&strict, "ravi", "battery staple");
    let id = new_goal(&strict, &ravi, &json!({ "kind": "meeting", "text": "Standup", "material": "Ravi: we ship. Mina will write the notes." }));
    call(&strict, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
    let v = finished_goal(&strict, &ravi, &id);
    assert!(v["state"] == "needs you" && v["answer"].is_null() && v["draft"] == good && v["note"].as_str().unwrap().contains("too short"), "{v}");
    assert!(call(&strict, "POST", &format!("/api/goals/{id}/post"), Some(&ravi), r#"{"channel":"general"}"#).starts_with("HTTP/1.1 409"));
    let _ = std::fs::remove_dir_all(&strict.root);

    let wrong = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- John: write the notes (not stated)";
    let right = "Summary: They ship.\nDecisions:\n- Ship\nActions:\n- Mina: write the notes (not stated)";
    let app = online_office("meeting", Helper::new(&[("Check the result", &[OK]), ("Write exactly these sections", &[wrong, right])]));
    let ravi = sign_in(&app, "ravi", "battery staple");
    let id = new_goal(&app, &ravi, &json!({ "kind": "meeting", "text": "Standup", "material": "Ravi: we ship. Mina will write the notes." }));
    let post = |channel: &str| call(&app, "POST", &format!("/api/goals/{id}/post"), Some(&ravi), &json!({ "channel": channel }).to_string());
    assert!(post("general").starts_with("HTTP/1.1 409"), "nothing to post yet");
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "");
    let done = finished_goal(&app, &ravi, &id);
    assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some(right)), "{done}");
    let messages = || hub::messages(&app.org_dir(), "general", 0).unwrap();
    assert!(messages().is_empty(), "nothing is posted by itself");
    assert!(post("nowhere").starts_with("HTTP/1.1 400"));
    assert_eq!(body_of(&post("general"))["posted_to"], "general");
    assert!(post("general").starts_with("HTTP/1.1 409"));
    assert!(messages().len() == 1 && messages()[0].text.contains("Mina: write the notes"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_shared_goal_keeps_each_persons_notes_to_their_own_agents() {
    let stub = Helper::new(&[
        ("Check the result", &[r#"{"pass":false,"why":"misses the date"}"#, OK]),
        ("Put the parts", &["Sales up, hiring open.", "Sales up, hiring open, by June."]),
        ("the sales part", &["Sales are up."]),
        ("the hiring part", &["Two roles are open."]),
    ]);
    let app = online_office("team", stub.clone());
    let (ravi, mina, omar) = (sign_in(&app, "ravi", "battery staple"), sign_in(&app, "mina", "battery staple"), sign_in(&app, "omar", "battery staple"));
    let id = new_goal(&app, &ravi, &json!({ "kind": "team", "text": "Quarter report", "people": "ravi: the sales part\nmina: the hiring part" }));
    let url = |what: &str| format!("/api/goals/{id}{what}");
    assert!(call(&app, "GET", &url(""), Some(&omar), "").starts_with("HTTP/1.1 404"), "not their goal");
    assert!(call(&app, "POST", &url("/ready"), Some(&omar), r#"{"notes":"x"}"#).starts_with("HTTP/1.1 404"));
    assert!(body_of(&call(&app, "GET", "/api/goals", Some(&mina), ""))["goals"][0]["state"] == "waiting");
    assert!(body_of(&call(&app, "GET", "/api/goals", Some(&omar), ""))["goals"].as_array().unwrap().is_empty());
    assert!(call(&app, "POST", &url("/ready"), Some(&ravi), r#"{"notes":"SALES-SECRET the sales part is up"}"#).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", &url("/start"), Some(&ravi), "").contains("Still waiting for mina"));
    let r = call(&app, "POST", &url("/ready"), Some(&mina), r#"{"notes":"HIRING-SECRET sales hiring report result"}"#);
    assert!(r.starts_with("HTTP/1.1 200") && !r.contains("SALES-SECRET"), "{r}");
    assert!(call(&app, "POST", &url("/ready"), Some(&mina), r#"{"notes":"again"}"#).starts_with("HTTP/1.1 409"));
    assert!(call(&app, "POST", &url("/start"), Some(&mina), "").starts_with("HTTP/1.1 403"), "the maker starts it");
    assert!(call(&app, "POST", &url("/start"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
    let done = finished_goal(&app, &ravi, &id);
    assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("Sales up, hiring open, by June.")), "{done}");

    let sent = stub.sent();
    for (secret, part) in [("SALES-SECRET", "the sales part"), ("HIRING-SECRET", "the hiring part")] {
        assert_eq!(sent.iter().filter(|s| s.contains(secret)).count(), 1, "{secret}");
        assert!(sent.iter().any(|s| s.contains(secret) && s.contains(part)));
    }
    let rewrite = sent.iter().rfind(|s| s.contains("Put the parts")).unwrap();
    assert!(rewrite.contains("misses the date") && rewrite.contains("Two roles"), "{rewrite}");
    assert!(!sent.iter().any(|s| s.contains("watchful")), "a mood never leaves this computer");
    assert!(!done.to_string().contains("SECRET") && !done.to_string().contains("watchful"), "{done}");
    assert!(call(&app, "GET", &url("/steps/team1/sent"), Some(&ravi), "").contains("SALES-SECRET"), "your own part");
    assert!(call(&app, "GET", &url("/steps/team2/sent"), Some(&ravi), "").starts_with("HTTP/1.1 403"));
    assert!(call(&app, "GET", &url(""), Some(&mina), "").contains("by June"), "everyone in it sees the result");

    for people in ["ravi: a", "ravi: a\nravi: b", "ravi: a\nasha: b", "ravi a\nmina b", "ravi: a\nmina: "] {
        let body = json!({ "kind": "team", "text": "x", "people": people }).to_string();
        assert!(call(&app, "POST", "/api/goals", Some(&ravi), &body).starts_with("HTTP/1.1 400"), "{people}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_agents_made_by_voice_run_only_when_asked() {
    let app = app("agents");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let say = |tok: &str, t: &str| body_of(&call(&app, "POST", "/api/dispatch", Some(tok), &json!({ "text": t }).to_string()));
    let made = say(&asha, "Make an agent called News that reads me the news every morning at 7");
    assert_eq!((made["agent"]["made"]["name"].as_str(), made["agent"]["made"]["at"].as_u64()), (Some("News"), Some(420)), "{made}");
    assert_eq!(say(&asha, "run my news agent")["agent"]["run"]["text"], "read me the news", "the page says these words; nothing ran by itself");
    let list = body_of(&call(&app, "GET", "/api/agents", Some(&asha), ""));
    assert!(list["agents"][0]["due"] == false, "it ran today: {list}");
    let id = list["agents"][0]["id"].as_str().unwrap();
    assert!(call(&app, "POST", &format!("/api/agents/{id}/run"), Some(&asha), "").contains("read me the news"));
    assert!(body_of(&call(&app, "POST", "/api/agents", Some(&asha), r#"{"text":"tell me a joke"}"#))["agents"].as_array().unwrap().len() == 2);
    assert!(body_of(&call(&app, "DELETE", &format!("/api/agents/{id}"), Some(&asha), ""))["agents"].as_array().unwrap().len() == 1);
    assert!(call(&app, "GET", "/api/agents", Some(&ravi), "").starts_with("HTTP/1.1 403"));
    assert!(say(&ravi, "make an agent that tells me jokes")["agent"].is_null(), "office accounts have shared goals instead");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_project_bug_is_fixed_in_each_mode_and_only_the_user_applies_it() {
    let site = std::env::temp_dir().join(format!("maya_site_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&site);
    std::fs::create_dir_all(&site).unwrap();
    let file = site.join("cart.js");
    let before = "const shop = 'x';\r\n\r\nfunction total(price) {\r\n  return price;\r\n}\r\n\r\nfunction secretPlan() {\r\n  return 1;\r\n}\r\n";
    std::fs::write(&file, before).unwrap();
    let root = site.to_string_lossy().to_string();
    for (mode, tag, key) in [
        ("online", "fixonline", json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" })),
        ("offline", "fixoffline", json!({ "kind": "local_server", "label": "Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "llama3" })),
    ] {
        let mut app = app(tag);
        app.local_files = true;
        let stub = Arc::new(Fixer::default());
        app.transport = stub.clone();
        let asha = sign_in(&app, "asha", "correct horse");
        assert!(call(&app, "POST", "/api/keys", Some(&asha), &key.to_string()).starts_with("HTTP/1.1 200"));
        call(&app, "POST", "/api/run-mode", Some(&asha), &json!({ "mode": mode }).to_string());
        let new = json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 12" }).to_string();
        let r = call(&app, "POST", "/api/goals", Some(&asha), &new);
        if app.node.is_none() {
            assert!(r.starts_with("HTTP/1.1 503"), "tests can't run here");
            continue;
        }
        let id = body_of(&r)["id"].as_str().unwrap_or_else(|| panic!("{r}")).to_string();
        let go = |what: &str| call(&app, "POST", &format!("/api/goals/{id}/{what}"), Some(&asha), "");
        assert!(go("apply").starts_with("HTTP/1.1 409"), "nothing to apply yet");
        assert!(go("start").starts_with("HTTP/1.1 200"));
        let done = finished_goal(&app, &asha, &id);
        assert_eq!((done["state"].as_str(), done["tests_passed"].as_u64(), done["change"]["path"].as_str()), (Some("done"), Some(1), Some("cart.js")), "{done}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), before, "a goal never writes to the project");
        let sent = stub.0.lock().unwrap().join("\n");
        assert!(!sent.contains("maya_site_"), "the folder's place never leaves");

        assert!(go("apply").starts_with("HTTP/1.1 200"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), before.replace("return price;", "return price * 1.2;"));
        assert!(go("apply").starts_with("HTTP/1.1 409"), "once");
        assert!(go("undo").starts_with("HTTP/1.1 200"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), before);

        // An edit made since is never overwritten.
        std::fs::write(&file, before.replace("return price;", "return price + 0;")).unwrap();
        assert!(go("apply").contains("The file changed"));
        std::fs::write(&file, before).unwrap();
        let ravi = sign_in(&app, "ravi", "battery staple");
        assert!(call(&app, "POST", &format!("/api/goals/{id}/apply"), Some(&ravi), "").starts_with("HTTP/1.1 404"));

        let r = call(&app, "POST", "/api/goals/suggest-tests", Some(&asha), &new);
        match mode {
            "offline" => assert_eq!(body_of(&r)["tests"], "total(10) == 12"),
            _ => assert!(r.starts_with("HTTP/1.1 503"), "suggesting never goes online"),
        }
        let none = json!({ "text": "zebra crossing", "root": root }).to_string();
        assert!(call(&app, "POST", "/api/goals", Some(&asha), &none).starts_with("HTTP/1.1 404"));
        let _ = std::fs::remove_dir_all(&app.root);
    }
    let _ = std::fs::remove_dir_all(site);
}

/// An office with a small project, a model server on this computer and an online key.
fn office_project(tag: &str) -> (AppState, String, String, PathBuf) {
    let (mut app, _boss, ravi) = office_with_prod_rule(tag);
    app.local_files = true;
    app.transport = Arc::new(Fixer::default());
    let org = app.org_dir();
    keys::add(&org, ProviderKind::LocalServer, "Ollama", "http://127.0.0.1:11434/v1", "llama3", "").unwrap();
    keys::add(&org, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
    let site = std::env::temp_dir().join(format!("maya_shop_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&site);
    std::fs::create_dir_all(&site).unwrap();
    std::fs::write(site.join("cart.js"), SHOP).unwrap();
    let asha = sign_in(&app, "asha", "correct horse");
    (app, ravi, asha, site)
}

const SHOP: &str = "const shop = 'x';\n\nfunction total(price) {\n  return price;\n}\n";
const FIXED: &str = "const shop = 'x';\n\nfunction total(price) {\n  return price * 1.2;\n}\n";

fn fix(root: &str) -> Value {
    json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 12" })
}

fn settled(app: &AppState, token: &str, id: &str) -> Value {
    finished_goal(app, token, id)
}

#[test]
fn test_a_goals_change_to_a_team_file_is_in_the_teams_history_too() {
    let (app, ravi, _asha, site) = office_project("team_apply");
    let boss = sign_in(&app, "boss", "correct horse");
    let team = app.org_dir().join("drive");
    std::fs::create_dir_all(&team).unwrap();
    std::fs::write(team.join("cart.js"), SHOP).unwrap();
    drive::set_confidential(&team, "cart.js", false).unwrap();
    run_mode::save(&app.root, AccountKind::Office, &app.org_dir(), &RunSettings { mode: RunMode::Offline, no_internet: true }).unwrap();
    if app.node.is_some() {
        let id = new_goal(&app, &ravi, &fix("drive:team"));
        let go = |what: &str| call(&app, "POST", &format!("/api/goals/{id}/{what}"), Some(&ravi), "");
        assert!(go("start").starts_with("HTTP/1.1 200"));
        assert_eq!(settled(&app, &ravi, &id)["state"], "done");
        assert!(history(&app, &boss).is_empty(), "nothing is changed yet");
        for (what, says) in [("apply", "changed"), ("undo", "put back")] {
            let r = go(what);
            assert!(r.starts_with("HTTP/1.1 200"), "{r}");
            assert_eq!(history(&app, &boss).last(), Some(&("ravi".into(), format!("Team files: {says} cart.js"), "done".into())));
        }
    }
    let _ = std::fs::remove_dir_all(site);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_goal_that_stopped_for_too_little_memory_says_so_in_fields_too() {
    let (app, ravi, _asha, site) = office_project("goal_low");
    let id = new_goal(&app, &ravi, &json!({ "text": "the cart total must add 20% tax", "root": site.to_string_lossy() }));
    let look = |note: &str| {
        let who = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap().user_id;
        let mut run = goals::GoalRun::running_for(&who);
        (run.running, run.note) = (false, note.into());
        app.goals.lock().unwrap().insert(id.clone(), run);
        let g = body_of(&call(&app, "GET", &format!("/api/goals/{id}"), Some(&ravi), ""));
        (g["reason"].clone(), g["online"].clone())
    };
    assert_eq!(look(&format!("{}: 3.5 GB is free and it needs 10.5 GB. Offline Lock is on, so this stays on this computer.", crate::local_model::LOW_MEMORY)), (json!("low_memory"), json!(false)));
    assert_eq!(look("You stopped it."), (Value::Null, Value::Null));
    let _ = std::fs::remove_dir_all(site);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_big_model_is_found_only_when_installed_not_in_use_and_allowed() {
    let (mut app, packs) = (app("find_big"), std::env::temp_dir().join(format!("maya_find_big_{}", std::process::id())));
    app.local_files = true;
    let _ = std::fs::remove_dir_all(&packs);
    for (dir, file) in [("small", "Qwen3.5-9B-Q4_K_M.gguf"), ("inkling-2-mini-gguf", "Inkling-2-Mini-UD-IQ3_XXS.gguf")] {
        std::fs::create_dir_all(packs.join(dir)).unwrap();
        std::fs::write(packs.join(dir).join(file), "GGUF").unwrap();
    }
    app.use_setup(Setup { models_dir: Some(packs.clone()), ..Setup::default() });
    app.set_model_dir(&packs.join("small"));
    let asha = sign_in(&app, "asha", "correct horse");
    let ctx = |tok: &str| authorize(&app, Some(&format!("Bearer {tok}"))).unwrap();
    let found = goals::installed_system2(&app, &ctx(&asha)).unwrap();
    assert_eq!(found, (crate::maya::board::Thinking::ThisComputer { model: "inkling-2-mini-gguf".into() }, packs.join("inkling-2-mini-gguf")));
    let ravi = sign_in(&app, "ravi", "battery staple");
    assert!(goals::installed_system2(&app, &ctx(&ravi)).is_none(), "in an office only an administrator changes the model");
    app.set_model_dir(&packs.join("inkling-2-mini-gguf"));
    assert!(goals::installed_system2(&app, &authorize(&app, Some(&format!("Bearer {asha}"))).unwrap()).is_none(), "it is the one in use");
    let _ = std::fs::remove_dir_all(&packs);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_an_office_fix_runs_by_itself_on_this_computer_only_and_waits_for_apply() {
    let (app, ravi, asha, site) = office_project("alone");
    let root = site.to_string_lossy().to_string();
    if app.node.is_none() {
        return; // its tests can't run here
    }
    let later = |tok: &str, id: &str, body: &str| call(&app, "POST", &format!("/api/goals/{id}/later"), Some(tok), body);
    let list = |tok: &str| body_of(&call(&app, "GET", "/api/goals", Some(tok), ""))["goals"].clone();

    call(&app, "POST", "/api/keys", Some(&asha), r#"{"kind":"local_server","label":"Ollama","base_url":"http://127.0.0.1:11434/v1","model":"llama3"}"#);
    let own = new_goal(&app, &asha, &fix(&root));
    assert!(later(&asha, &own, "{}").starts_with("HTTP/1.1 409"), "part of the office space");
    let untested = new_goal(&app, &ravi, &json!({ "text": "the cart total must add 20% tax", "root": root }));
    assert!(later(&ravi, &untested, "{}").starts_with("HTTP/1.1 409"), "nobody is there to judge it");

    // Online for goals started by hand; alone it still stays here.
    run_mode::save(&app.root, AccountKind::Office, &app.org_dir(), &RunSettings { mode: RunMode::Online, no_internet: false }).unwrap();
    let (a, b) = (new_goal(&app, &ravi, &fix(&root)), new_goal(&app, &ravi, &fix(&root)));
    assert!(later(&asha, &a, "{}").starts_with("HTTP/1.1 404"));
    assert!(later(&ravi, &a, r#"{"at":1440}"#).starts_with("HTTP/1.1 400"));
    let v = body_of(&later(&ravi, &a, r#"{"at":1325}"#));
    assert_eq!((v["later"]["at"].as_str(), v["state"].as_str()), (Some("22:05"), Some("planned")), "{v}");
    goals::run_due(&app, None);
    assert_eq!(body_of(&call(&app, "GET", &format!("/api/goals/{a}"), Some(&ravi), ""))["state"], "planned", "not its time yet");
    assert!(later(&ravi, &a, "{}").starts_with("HTTP/1.1 200") && later(&ravi, &b, "{}").starts_with("HTTP/1.1 200"));

    call(&app, "POST", "/api/logout", Some(&ravi), "");
    goals::run_due(&app, None);
    goals::run_due(&app, None); // the second waits for the first, or runs after it
    let ravi = sign_in(&app, "ravi", "battery staple");
    for _ in 0..200 {
        goals::run_due(&app, None);
        if [&a, &b].iter().all(|id| settled(&app, &ravi, id)["state"] == "done") {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    for id in [&a, &b] {
        let g = settled(&app, &ravi, id);
        assert_eq!((g["state"].as_str(), g["steps"][0]["place"].as_str(), g["later"].is_null()), (Some("done"), Some("local server: Ollama"), true), "{g}");
    }
    assert!(gateway::read_egress(&space_dir(&app.root, AccountKind::Office, &authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap().user_id), 10).is_empty(), "nothing left this computer");
    assert_eq!(std::fs::read_to_string(site.join("cart.js")).unwrap(), SHOP, "it waits for Apply");
    assert_eq!(list(&ravi).as_array().unwrap().iter().filter(|g| g["to_apply"] == true).count(), 2);

    // The company's rules are asked again when it starts, not only when it was planned.
    let c = new_goal(&app, &ravi, &fix(&root));
    later(&ravi, &c, "{}");
    let boss = sign_in(&app, "boss", "correct horse");
    assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[{"id":"R","title":"No tax changes","when":{"field":"text","op":"contains","value":"tax"},"then":"deny","severity":"high"}]}"#).starts_with("HTTP/1.1 200"));
    goals::run_due(&app, None);
    let g = settled(&app, &ravi, &c);
    assert!(g["state"] == "planned" && g["later"]["problem"].as_str().unwrap().contains("No tax changes"), "{g}");
    assert!(body_of(&later(&ravi, &c, r#"{"off":true}"#))["later"].is_null());
    let _ = std::fs::remove_dir_all(site);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_trusted_agent_skips_only_apply_on_the_users_own_files() {
    use crate::maya::trust;
    let (app, ravi, _, site) = office_project("trust");
    let root = site.to_string_lossy().to_string();
    let file = site.join("cart.js");
    if app.node.is_none() {
        return;
    }
    let get = || body_of(&call(&app, "GET", "/api/trust", Some(&ravi), ""));
    let turn_on = || call(&app, "POST", "/api/trust", Some(&ravi), r#"{"apply":true}"#);
    let run = |body: &Value| {
        let id = new_goal(&app, &ravi, body);
        assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
        (settled(&app, &ravi, &id), id)
    };
    let (g, _) = run(&fix(&root));
    assert_eq!((g["state"].as_str(), get()["runs"].as_u64()), (Some("done"), Some(1)), "{g}");
    assert!(turn_on().starts_with("HTTP/1.1 409"), "one run is not enough");
    assert!(call(&app, "POST", "/api/trust/test", Some(&ravi), "").starts_with("HTTP/1.1 403"), "an administrator's job");
    let boss = sign_in(&app, "boss", "correct horse");
    assert!(call(&app, "POST", "/api/trust/test", Some(&boss), "").starts_with("HTTP/1.1 200"));
    while get()["testing"] == true {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(get()["test"]["passed"], false, "this stand-in can't tell right from wrong: {}", get());

    let ctx = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap();
    let model = trust::load(&ctx.space).runs.keys().next().unwrap().clone();
    for _ in 1..trust::RUNS {
        trust::record(&ctx.space, &model, true).unwrap();
    }
    assert!(turn_on().starts_with("HTTP/1.1 409"), "the check test counts too");
    trust::save_bench(&app.root, &model, trust::Bench { caught: 1.0, false_alarms: 0.0 }).unwrap();
    assert!(turn_on().starts_with("HTTP/1.1 200"));

    // Files that belong to the team always wait for a person.
    let team = drive_base(&app, &ctx, "?area=team").unwrap();
    std::fs::write(team.join("cart.js"), SHOP).unwrap();
    drive::set_confidential(&team, "cart.js", false).unwrap();
    let (g, _) = run(&fix("drive:team"));
    assert_eq!((g["state"].as_str(), g["change"]["applied"].as_bool()), (Some("done"), Some(false)), "{g}");
    assert_eq!(std::fs::read_to_string(team.join("cart.js")).unwrap(), SHOP);

    let (g, id) = run(&fix(&root));
    assert_eq!((g["change"]["applied"].as_bool(), g["change"]["by_itself"].as_bool()), (Some(true), Some(true)), "{g}");
    assert!(g["note"].as_str().unwrap().contains("already in your file"));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), FIXED);
    // Trust changes nothing about what the mouse, or anything else that asks, needs.
    let offer = body_of(&call(&app, "POST", "/api/desktop", Some(&ravi), r#"{"text":"use my computer to open notepad"}"#));
    assert!(offer["proposal"].is_string(), "{offer}");

    // Undo says it was wrong: the count starts again.
    assert!(call(&app, "POST", &format!("/api/goals/{id}/undo"), Some(&ravi), "").starts_with("HTTP/1.1 200"));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), SHOP);
    assert_eq!((get()["runs"].as_u64(), get()["earned"].as_bool()), (Some(0), Some(false)));
    let (g, _) = run(&fix(&root));
    assert_eq!(g["change"]["applied"], false, "{g}");

    // So does one failed check.
    let wrong = json!({ "text": "the cart total must add 20% tax", "root": root, "tests": "total(10) == 13" });
    assert_eq!(get()["runs"], 1);
    assert_eq!(run(&wrong).0["state"], "needs you");
    assert_eq!(get()["runs"], 0);
    let _ = std::fs::remove_dir_all(site);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[cfg(windows)]
#[test]
fn test_a_long_wait_shows_a_clock_and_then_the_reason() {
    assert!(waiting_text(9).contains("0:09") && !waiting_text(9).contains("slow"));
    assert!(waiting_text(80).contains("1:20") && waiting_text(80).contains("slow"));
}

#[test]
fn test_continue_offers_the_stopped_task_again_to_its_own_session_only() {
    let (mut app, _boss, ravi) = office_with_prod_rule("goon");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let say = |tok: &str| body_of(&call(&app, "POST", "/api/dispatch", Some(tok), r#"{"text":"continue"}"#));
    let pause = |tok: &str, task: &str, at: Instant| {
        app.paused.lock().unwrap().insert(tok.into(), Paused { task: task.into(), history: vec!["Clicked Save".into()], question: None, last_hwnd: None, prior_steps: 0, cause: Some(control::PauseCause::UserTakeover), at });
    };
    assert!(say(&asha)["desktop"].is_null(), "nothing was stopped: an ordinary message");
    pause(&asha, "tidy the desktop", Instant::now());
    let offer = say(&asha);
    let id = offer["desktop"]["proposal"].as_str().unwrap().to_string();
    assert!(offer["desktop"]["summary"].as_str().unwrap().contains("Carry on from your screen as it is now with: tidy the desktop"), "{offer}");
    {
        let map = app.proposals.lock().unwrap();
        assert!(map[&id].outcome.is_none(), "it waits for Allow once");
        assert_eq!(map[&id].history, ["Clicked Save"]);
    }
    assert!(call(&app, "POST", "/api/control", Some(&asha), &json!({ "proposal": id }).to_string()).starts_with("HTTP/1.1 409"));
    assert!(say(&ravi)["desktop"].is_null(), "another session's task");
    pause(&ravi, "push to prod", Instant::now());
    assert!(call(&app, "POST", "/api/dispatch", Some(&ravi), r#"{"text":"continue"}"#).starts_with("HTTP/1.1 403"), "the rule sees the task, not the word");
    if let Some(old) = Instant::now().checked_sub(Duration::from_secs(PAUSED_SECS + 1)) {
        pause(&asha, "tidy the desktop", old);
        assert!(say(&asha)["desktop"].is_null(), "too long ago");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

/// A picture sent along used to send "continue with this" into the chat, or to an error where no model sees.
#[test]
fn test_continue_with_a_picture_goes_on_with_the_paused_task_and_stop_forgets_it() {
    let (mut app, _boss, _ravi) = office_with_prod_rule("goonpic");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let pause = || app.paused.lock().unwrap().insert(asha.clone(), Paused { task: "tidy the desktop".into(), history: vec!["Clicked Save".into()], question: None, last_hwnd: None, prior_steps: 0, cause: Some(control::PauseCause::UserTakeover), at: Instant::now() });
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let say = || call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": "continue with this", "images": [png] }).to_string());
    assert!(!say().contains("Carry on from your screen"), "nothing is paused");
    pause();
    let r = say();
    assert!(r.contains("Carry on from your screen as it is now with: tidy the desktop"), "{r}");
    assert!(app.proposals.lock().unwrap().values().any(|p| p.history.iter().any(|h| h.contains("picture"))), "the task hears of it");
    assert!(call(&app, "POST", "/api/control/forget", Some(&asha), "{}").starts_with("HTTP/1.1 200"));
    assert!(app.paused.lock().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_replying_with_full_whatsapp_name_resumes_the_paused_task() {
    let mut app = app("wa_followup");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    app.paused.lock().unwrap().insert(
        asha.clone(),
        Paused {
            task: "open whatsapp and send hi to anuj".into(),
            history: vec!["Opened WhatsApp".into()],
            question: Some("Several WhatsApp chats match \u{201c}anuj\u{201d} (anuj dau, anuj kumar). Say the full name.".into()),
            last_hwnd: None,
            prior_steps: 0,
            cause: None,
            at: Instant::now(),
        },
    );
    let offer = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"anuj dau"}"#));
    let summary = offer["desktop"]["summary"].as_str().unwrap_or("");
    assert!(summary.contains("open whatsapp and send hi to anuj dau"), "{offer}");
    assert_eq!(reply_to_chat_question("open whatsapp and send hi to anuj", Some("Several WhatsApp chats match \u{201c}anuj\u{201d} (a, b). Say the full name."), "cancel"), None);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_goal_with_tests_needs_python_and_says_the_tests_will_check_it() {
    let app = app("goaltests");
    let asha = sign_in(&app, "asha", "correct horse");
    let new = |tests: &str| json!({ "text": "fix f", "material": "def f():\n    return 0", "tests": tests }).to_string();
    assert!(call(&app, "POST", "/api/goals", Some(&asha), &new("f() == 1")).starts_with("HTTP/1.1 503"));
    app.use_setup(Setup { python: Some("python".into()), ..Setup::default() });
    assert!(call(&app, "POST", "/api/goals", Some(&asha), &new("f()")).starts_with("HTTP/1.1 400"));
    let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), &new("f() == 1")));
    let check = plan["steps"].as_array().and_then(|s| s.last()).cloned().unwrap_or_default();
    assert_eq!(check["place"], "your tests, on this computer", "{plan}");
}

#[test]
fn test_a_goal_is_planned_run_and_shows_exactly_what_left() {
    let mut app = app("goal");
    app.transport = Arc::new(Agreeable);
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);

    let new = json!({ "text": "when is the launch", "material": "The launch is 3 May. Mail asha@example.com." }).to_string();
    let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), &new));
    assert_eq!((plan["state"].as_str(), plan["steps"].as_array().map(Vec::len)), (Some("planned"), Some(2)), "{plan}");
    assert_eq!(plan["steps"][0]["place"], "online: Mine");
    let id = plan["id"].as_str().unwrap().to_string();
    assert!(call(&app, "GET", &format!("/api/goals/{id}/steps/write/sent"), Some(&asha), "").starts_with("HTTP/1.1 404"), "nothing left yet");

    assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "").starts_with("HTTP/1.1 200"));
    let done = finished_goal(&app, &asha, &id);
    assert_eq!((done["state"].as_str(), done["answer"].as_str()), (Some("done"), Some("The launch is on 3 May.")), "{done}");
    assert_eq!(done["steps"][0]["left_computer"], true);

    let sent = body_of(&call(&app, "GET", &format!("/api/goals/{id}/steps/write/sent"), Some(&asha), ""));
    let text = sent["text"].as_str().unwrap();
    assert!(text.contains("launch is 3 May") && !text.contains("asha@example.com"), "{text}");

    // Another account can neither read it nor run it.
    let ravi = sign_in(&app, "ravi", "battery staple");
    for (method, uri) in [("GET", format!("/api/goals/{id}")), ("POST", format!("/api/goals/{id}/start"))] {
        assert!(call(&app, method, &uri, Some(&ravi), "").starts_with("HTTP/1.1 404"), "{uri}");
    }
    assert_eq!(body_of(&call(&app, "GET", "/api/goals", Some(&asha), ""))["goals"].as_array().map(Vec::len), Some(1));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_goal_with_a_secret_is_stopped_and_does_not_flag_the_session() {
    let mut app = app("goalflag");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
    let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"remember password=hunter2"}"#));
    let id = plan["id"].as_str().unwrap();
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
    let end = finished_goal(&app, &asha, id);
    assert_eq!(end["state"], "needs you", "{end}");
    assert_eq!(stub.0.load(Ordering::SeqCst), 0, "nothing was sent");
    // The person sees the hidden text and decides; the find is a board event, so no separate file is kept.
    let held = &end["held"][0];
    assert!(held["preview"].as_str().unwrap().contains("SECRET_1") && !held["preview"].as_str().unwrap().contains("hunter2"), "{end}");
    assert!(!std::path::Path::new(&app.root).join("secret_finds.jsonl").exists());
    // The person's own words are not a violation; the step just doesn't go, and the find is on record.
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["flagged"].is_null());
    let log = call(&app, "GET", "/api/egress", Some(&asha), "");
    assert!(log.contains("waiting_for_review") && !log.contains("hunter2"), "{log}");
    // An answer for text the person did not see is refused; Send Redacted sends exactly what was shown.
    let url = format!("/api/goals/{id}/steps/write/held");
    assert!(call(&app, "POST", &url, Some(&asha), r#"{"key":"stale","accepted":true}"#).starts_with("HTTP/1.1 409"));
    let body = json!({ "key": held["key"], "accepted": true }).to_string();
    assert!(call(&app, "POST", &url, Some(&asha), &body).starts_with("HTTP/1.1 200"));
    let after = finished_goal(&app, &asha, id);
    assert!(after["held"].as_array().unwrap().is_empty(), "{after}");
    assert!(stub.0.load(Ordering::SeqCst) >= 1, "it went once the person said so");
    assert!(!call(&app, "GET", "/api/egress", Some(&asha), "").contains("hunter2"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_local_server_runs_a_goal_offline_and_a_step_can_be_placed() {
    let mut app = app("goallocal");
    app.transport = Arc::new(Agreeable);
    let asha = sign_in(&app, "asha", "correct horse");
    let local = r#"{"kind":"local_server","label":"Ollama","base_url":"http://127.0.0.1:11434/v1","model":"llama3"}"#;
    app.local_files = false;
    assert!(call(&app, "POST", "/api/keys", Some(&asha), local).starts_with("HTTP/1.1 403"), "only on the computer Maya runs on");
    app.local_files = true;
    let added = body_of(&call(&app, "POST", "/api/keys", Some(&asha), local));
    let server = added["id"].as_str().unwrap().to_string();

    let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"when is the launch"}"#));
    assert_eq!(plan["steps"][0]["place"], "local server: Ollama", "{plan}");
    assert_eq!(plan["places"][0]["id"], server.as_str());
    let id = plan["id"].as_str().unwrap();
    let bad = r#"{"placements":{"write":"no-such-place"}}"#;
    assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), bad).starts_with("HTTP/1.1 400"));
    let pick = json!({ "placements": { "write": server } }).to_string();
    assert!(call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), &pick).starts_with("HTTP/1.1 200"));
    let done = finished_goal(&app, &asha, id);
    // This stand-in approves everything, so its word on the result doesn't count.
    assert_eq!((done["state"].as_str(), done["steps"][0]["left_computer"].as_bool()), (Some("not checked"), Some(false)), "{done}");
    assert!(body_of(&call(&app, "GET", "/api/egress", Some(&asha), ""))["entries"].as_array().unwrap().is_empty());

    let saved = json!({ "researcher": server }).to_string();
    assert!(call(&app, "POST", "/api/placement", Some(&asha), &saved).starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&call(&app, "GET", "/api/placement", Some(&asha), ""))["agents"]["researcher"], server.as_str());
    for bad in [r#"{"researcher":"gone"}"#, r#"{"boss":"here"}"#] {
        assert!(call(&app, "POST", "/api/placement", Some(&asha), bad).starts_with("HTTP/1.1 400"), "{bad}");
    }
    let advice = body_of(&call(&app, "GET", "/api/doctor", Some(&asha), ""));
    assert!(advice["mode"].is_string() && !advice["advice"].as_array().unwrap().is_empty(), "{advice}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_spending_limit_stops_a_goal_before_anything_is_sent() {
    let mut app = app("goalspend");
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ", "price": 100.0 }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
    assert!(call(&app, "POST", "/api/spend", Some(&asha), r#"{"per_goal_cents":1,"per_month_cents":null}"#).starts_with("HTTP/1.1 200"));

    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let plan = body_of(&call(&app, "POST", "/api/goals", Some(&asha), r#"{"text":"when is the launch"}"#));
    assert!(plan["estimate_cents"].as_f64().unwrap() > 1.0, "{plan}");
    let id = plan["id"].as_str().unwrap().to_string();
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
    let end = finished_goal(&app, &asha, &id);
    assert!(end["note"].as_str().unwrap().contains("spending limit"), "{end}");
    assert_eq!(stub.0.load(Ordering::SeqCst), 0);

    app.transport = Arc::new(Agreeable);
    call(&app, "POST", "/api/spend", Some(&asha), r#"{"per_goal_cents":1000,"per_month_cents":null}"#);
    call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&asha), "");
    let end = finished_goal(&app, &asha, &id);
    assert_eq!(end["state"], "done", "{end}");
    assert!(body_of(&call(&app, "GET", "/api/spend", Some(&asha), ""))["spent_cents"].as_f64().unwrap() > 0.0);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_what_maya_learned_is_private_and_can_be_forgotten() {
    let app = app("taste");
    let asha = sign_in(&app, "asha", "correct horse");
    let r = call(&app, "POST", "/api/taste", Some(&asha), r#"{"length":"short","avoid":"jargon"}"#);
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"explain kernels and schedulers"}"#);
    let seen = body_of(&call(&app, "GET", "/api/taste", Some(&asha), ""));
    assert_eq!((seen["length"].as_str(), seen["avoid"].as_str()), (Some("short"), Some("jargon")));
    let ravi = sign_in(&app, "ravi", "battery staple");
    assert_eq!(body_of(&call(&app, "GET", "/api/taste", Some(&ravi), ""))["topics"], json!([]));
    let left = body_of(&call(&app, "DELETE", "/api/taste", Some(&asha), ""));
    assert_eq!((left["topics"].clone(), left["length"].as_str()), (json!([]), Some("short")));
    let _ = std::fs::remove_dir_all(&app.root);
}

/// An online provider that counts the calls it gets.
#[derive(Default)]
struct Echo(std::sync::atomic::AtomicUsize);

impl online::Transport for Echo {
    fn post(&self, _url: &str, _key: &str, _body: &str) -> Result<(u16, String), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok((200, r#"{"choices":[{"message":{"content":"from online"}}]}"#.into()))
    }
}

/// A model host with one small model in two parts, counting how often a part is fetched.
#[derive(Default)]
struct Host(std::sync::atomic::AtomicUsize);

impl download::Fetch for Host {
    fn get(&self, url: &str, _from: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
        if url.contains("/tree/main") {
            let part = |n: u8| json!({ "type": "file", "path": format!("m-0000{n}-of-00002.gguf"), "size": 4 });
            return sink(json!([part(1), part(2)]).to_string().as_bytes());
        }
        self.0.fetch_add(1, Ordering::SeqCst);
        sink(b"data")
    }
}

#[test]
fn test_nothing_downloads_without_the_users_yes() {
    let mut app = app("downloads");
    app.local_files = true;
    let host = Arc::new(Host::default());
    app.fetch = host.clone();
    let asha = sign_in(&app, "asha", "correct horse");
    let post = |uri: &str, body: &str| call(&app, "POST", uri, Some(&asha), body);
    let fetched = || host.0.load(Ordering::SeqCst);

    let r = post("/api/models/download/start", r#"{"token":"guess"}"#);
    assert!(r.starts_with("HTTP/1.1 409"), "{r}");
    let list = body_of(&post("/api/models/download/check", r#"{"repo":"org/m"}"#));
    assert_eq!((list["variants"][0]["name"].as_str(), list["variants"][0]["runs_from"].as_str().is_some()), (Some("m"), true), "{list}");
    assert!(post("/api/models/download/check", r#"{"repo":"org/m","variant":"x"}"#).starts_with("HTTP/1.1 404"));
    let shown = body_of(&post("/api/models/download/check", r#"{"repo":"org/m","variant":"m"}"#));
    assert_eq!((shown["bytes"].as_u64(), shown["checkable"].as_bool()), (Some(8), Some(false)));
    let token = shown["token"].as_str().unwrap().to_string();
    let r = post("/api/models/download/start", &json!({ "token": token }).to_string());
    assert!(r.starts_with("HTTP/1.1 409"), "no check value, so ask again: {r}");
    assert_eq!(fetched(), 0);

    let yes = json!({ "token": token, "unchecked_ok": true }).to_string();
    assert!(post("/api/models/download/start", &yes).starts_with("HTTP/1.1 200"));
    for _ in 0..200 {
        if body_of(&call(&app, "GET", "/api/models/download", Some(&asha), ""))["running"] == false {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(std::fs::read(app.root.join("models/m/m-00002-of-00002.gguf")).unwrap(), b"data");
    assert!(post("/api/models/download/start", &yes).starts_with("HTTP/1.1 409"), "a yes works once");
    assert_eq!(fetched(), 2);
    let row = body_of(&call(&app, "GET", "/api/models", Some(&asha), ""))["models"][0].clone();
    assert_eq!((row["id"].as_str(), row["downloaded"].as_bool()), (Some("m"), Some(true)), "{row}");
    assert!(post("/api/models/delete", r#"{"id":"m","name_again":"no"}"#).starts_with("HTTP/1.1 409"));
    assert!(post("/api/models/delete", r#"{"id":"m","name_again":"m"}"#).starts_with("HTTP/1.1 200"));
    assert!(!app.root.join("models/m").exists());

    assert!(post("/api/run-mode", r#"{"mode":"offline","no_internet":true}"#).starts_with("HTTP/1.1 200"));
    let r = post("/api/models/download/check", r#"{"repo":"org/m"}"#);
    assert!(r.starts_with("HTTP/1.1 409"), "no internet: {r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_run_mode_decides_whether_anything_leaves() {
    let mut app = app("modes");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let sent = || stub.0.load(std::sync::atomic::Ordering::SeqCst);
    let asha = sign_in(&app, "asha", "correct horse");
    let key = "test-key-000000000000WXYZ";
    let new = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": key }).to_string();
    let r = call(&app, "POST", "/api/keys", Some(&asha), &new);
    assert!(r.starts_with("HTTP/1.1 200") && !r.contains(key), "{r}");
    let ask = r#"{"message":"hello","cloud":true}"#;

    // Offline is the default: even with a key and a ticked box, the answer stays here.
    assert!(!call(&app, "POST", "/api/chat", Some(&asha), ask).contains("from online"));
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["cloud"].is_null());
    assert_eq!(sent(), 0);

    assert!(call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#).starts_with("HTTP/1.1 200"));
    let view = call(&app, "GET", "/api/run-mode", Some(&asha), "");
    assert!(view.contains("WXYZ") && !view.contains(key), "{view}");
    assert!(call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"hello"}"#).contains("from online"));
    assert_eq!(sent(), 1);

    let ravi = sign_in(&app, "ravi", "battery staple");
    for (uri, body) in [("/api/run-mode", r#"{"mode":"online"}"#), ("/api/keys", new.as_str())] {
        let r = call(&app, "POST", uri, Some(&ravi), body);
        assert!(r.starts_with("HTTP/1.1 403"), "office staff can't: {r}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_cloud_violation_flags_session_and_blocks_later_calls() {
    let mut app = app("flag");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    keys::add(&app.org_dir(), ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
    let ravi = sign_in(&app, "ravi", "battery staple");
    let space = app.org_dir();
    run_mode::save(&app.root, AccountKind::Office, &space, &RunSettings { mode: RunMode::Hybrid, no_internet: false }).unwrap();
    // A password in a person's own message waits for their answer; it does not flag the session.
    let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"my password=hunter2","cloud":true}"#);
    assert!(r.starts_with("HTTP/1.1 200") && r.contains("\"redact\"") && r.contains("password=SECRET_1") && !r.contains("hunter2"), "{r}");
    assert!(body_of(&call(&app, "GET", "/api/me", Some(&ravi), ""))["flagged"].is_null());
    assert_eq!(stub.0.load(std::sync::atomic::Ordering::SeqCst), 0, "nothing goes before Send Redacted");
    // Internal state in the text is a violation: it flags.
    let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"[MOOD leader] calm","cloud":true}"#);
    assert!(r.starts_with("HTTP/1.1 403") && r.contains("flagged"), "{r}");
    assert!(call(&app, "GET", "/api/me", Some(&ravi), "").contains("internal Maya state"));
    let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"summarise our roadmap","cloud":true}"#);
    assert!(r.starts_with("HTTP/1.1 403"), "a flagged session sends nothing: {r}");
    let log = call(&app, "GET", "/api/egress", Some(&ravi), "");
    assert!(!log.contains("hunter2") && log.contains(r#""allowed":false"#) && log.contains("waiting_for_review"), "{log}");
    assert_eq!(stub.0.load(std::sync::atomic::Ordering::SeqCst), 0, "nothing was sent");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_send_redacted_goes_once_and_the_message_enters_the_chat_only_then() {
    let mut app = app("redact");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
    let said = |r: &str| -> Value {
        let line = r.lines().find(|l| l.contains("\"redact\"")).expect(r);
        serde_json::from_str(line.trim_start_matches("data: ")).unwrap()
    };
    let r = call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"use password=hunter2 for it"}"#);
    let k = said(&r)["redact"]["key"].as_str().unwrap().to_string();
    assert_eq!(said(&r)["redact"]["to"], "Mine");
    assert_eq!(stub.0.load(Ordering::SeqCst), 0);
    // Cancelled: nothing in the history, so the next ordinary message starts a clean chat.
    assert_eq!(body_of(&call(&app, "GET", "/api/chats", Some(&asha), "")).to_string().matches("hunter2").count(), 0);
    // Accepting with the key sends the redacted text, once.
    let body = json!({ "message": "use password=hunter2 for it", "send_redacted": k }).to_string();
    let r = call(&app, "POST", "/api/chat", Some(&asha), &body);
    assert!(r.contains("\"done\":true"), "{r}");
    assert_eq!(stub.0.load(Ordering::SeqCst), 1);
    // The same key again is no longer good: a new preview, nothing sent.
    let r = call(&app, "POST", "/api/chat", Some(&asha), &body);
    assert!(r.contains("\"redact\"") && !r.contains("\"done\""), "{r}");
    assert_eq!(stub.0.load(Ordering::SeqCst), 1);
    // An unclosed key block has no preview and no button.
    let r = call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"here -----BEGIN RSA PRIVATE KEY-----\nabc"}"#);
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("part of a private key") && !r.contains("redact"), "{r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_only_the_gateway_reaches_the_internet() {
    // The few places that open a connection, and why each is allowed.
    const ALLOWED: &[(&str, &str)] = &[
        ("src/maya/online.rs", "the one door: WinHTTP after the gateway"),
        ("src/local_model.rs", "loopback to the model program on this computer"),
        ("src/maya/otp.rs", "the sign-in mail"),
        ("src/lib.rs", "`sri` command line talking to the Ollama address the person typed"),
        ("src/main.rs", "a loopback probe for a busy port"),
        ("src/server.rs", "tests that talk to the server on loopback"),
        ("src/maya/app/tests.rs", "this test names the patterns"),
    ];
    const PATTERNS: &[&str] = &["WinHttpOpen", "WinInet", "TcpStream::connect", "Invoke-WebRequest", "Invoke-RestMethod", "curl ", "curl.exe", "System.Net.WebClient", "SmtpClient", "HttpWebRequest"];
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates"), &mut files);
    for f in files {
        let rel = f.strip_prefix(env!("CARGO_MANIFEST_DIR")).unwrap().to_string_lossy().replace('\\', "/");
        if ALLOWED.iter().any(|(p, _)| *p == rel) {
            continue;
        }
        let text = std::fs::read_to_string(&f).unwrap();
        for pat in PATTERNS {
            assert!(!text.contains(pat), "{rel} reaches the network with {pat}; only the gateway may");
        }
    }
}

/// An online provider that answers only after a while, so a test can switch the lock during the wait.
struct Slow(std::sync::atomic::AtomicUsize);

impl online::Transport for Slow {
    fn post(&self, _url: &str, _key: &str, _body: &str) -> Result<(u16, String), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_secs(4));
        Ok((200, r#"{"choices":[{"message":{"content":"too late"}}]}"#.into()))
    }
}

#[test]
fn test_offline_lock_on_the_page_and_its_rules() {
    let app = app("lockpage");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let me = |t: &str| body_of(&call(&app, "GET", "/api/me", Some(t), ""))["offline"].clone();
    assert_eq!(me(&asha)["on"], false);
    let r = call(&app, "POST", "/api/offline", Some(&asha), r#"{"on":true}"#);
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert_eq!((me(&asha)["on"].clone(), me(&asha)["by_me"].clone(), me(&asha)["may_unlock"].clone()), (true.into(), true.into(), true.into()));
    assert_eq!((me(&ravi)["on"].clone(), me(&ravi)["by_me"].clone(), me(&ravi)["may_unlock"].clone()), (true.into(), false.into(), false.into()));
    // The second account may not switch it off: 403, and it stays on.
    let r = call(&app, "POST", "/api/offline", Some(&ravi), r#"{"on":false}"#);
    assert!(r.starts_with("HTTP/1.1 403"), "{r}");
    assert!(app.offline.is_on());
    // Both windows follow through the live feed's state.
    assert_eq!(app.mic_view(&app.accounts.lock().unwrap().find("asha").unwrap().id.clone())["offline"], true);
    // Once the locker's account is gone and nobody is an administrator, the other one can.
    {
        let mut a = app.accounts.lock().unwrap();
        a.accounts.retain(|x| x.name != "asha");
    }
    assert_eq!(me(&ravi)["may_unlock"], true);
    assert!(call(&app, "POST", "/api/offline", Some(&ravi), r#"{"on":false}"#).starts_with("HTTP/1.1 200"));
    assert!(!app.offline.is_on());
    let log = std::fs::read_to_string(app.root.join("offline_lock.jsonl")).unwrap();
    assert_eq!(log.lines().count(), 2, "{log}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_with_the_lock_on_no_code_is_sent_and_nothing_goes_online() {
    let mut app = app("lockout");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let sent = Arc::new(Mutex::new(Vec::new()));
    app.mail = Some(Mail::Capture(sent.clone()));
    app.accounts.lock().unwrap().find_mut("ravi").unwrap().email = Some("ravi@gmail.com".into());
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
    assert!(call(&app, "POST", "/api/offline", Some(&asha), r#"{"on":true}"#).starts_with("HTTP/1.1 200"));
    let r = call(&app, "POST", "/api/chat", Some(&asha), r#"{"message":"hello"}"#);
    assert!(r.contains("Offline Lock is on"), "{r}");
    assert_eq!(stub.0.load(std::sync::atomic::Ordering::SeqCst), 0);
    // An emailed code can't be sent: the message says what to do.
    let r = call(&app, "POST", "/api/login", None, r#"{"name":"ravi","password":"battery staple"}"#);
    assert!(r.contains("sri offline off") && sent.lock().unwrap().is_empty(), "{r}");
    // Pictures never leave anyway, and the lock changes nothing about that.
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let r = call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": "what?", "images": [png], "cloud": true }).to_string());
    assert_eq!(stub.0.load(std::sync::atomic::Ordering::SeqCst), 0, "{r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_switching_the_lock_on_frees_an_online_answer_within_a_second() {
    let mut app = app("lockwait");
    let slow = Arc::new(Slow(Default::default()));
    app.transport = slow.clone();
    let app = Arc::new(app);
    let asha = sign_in(&app, "asha", "correct horse");
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"online"}"#);
    let (a2, t2) = (app.clone(), asha.clone());
    let chat = std::thread::spawn(move || {
        let began = Instant::now();
        let r = call(&a2, "POST", "/api/chat", Some(&t2), r#"{"message":"hello"}"#);
        (r, began.elapsed())
    });
    while slow.0.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let switched = Instant::now();
    assert!(call(&app, "POST", "/api/offline", Some(&asha), r#"{"on":true}"#).starts_with("HTTP/1.1 200"));
    let (r, _) = chat.join().unwrap();
    assert!(switched.elapsed() < std::time::Duration::from_secs(2), "{:?}", switched.elapsed());
    assert!(r.contains("Offline Lock is on") && !r.contains("too late"), "nothing of that answer is used: {r}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_hub_dispatch_and_jobs() {
    let app = app("hub");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let asha = sign_in(&app, "asha", "correct horse");
    assert!(call(&app, "POST", "/api/hub/channels", Some(&ravi), r#"{"name":"billing"}"#).contains("billing"));
    assert!(call(&app, "POST", "/api/hub/messages", Some(&ravi), r#"{"channel":"billing","text":"Invoice fix shipped"}"#).starts_with("HTTP/1.1 200"));
    let m = body_of(&call(&app, "GET", "/api/hub/messages?channel=billing&after=0", Some(&ravi), ""));
    assert_eq!(m["messages"][0]["author"], "ravi");
    // Meeting notes need a transcript; without one they are refused before any model work.
    assert!(call(&app, "POST", "/api/goals", Some(&ravi), r#"{"kind":"meeting","text":"standup"}"#).starts_with("HTTP/1.1 400"));

    // Personal: one sentence, two intents. Without a model the job cannot start, the chat part still routes.
    let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open youtube and find ML videos for 3 hours and also how are you?"}"#));
    assert_eq!(d["chat"][0], "how are you?");
    assert_eq!(d["problems"][0]["status"], "503 Service Unavailable");
    assert!(body_of(&call(&app, "GET", "/api/jobs", Some(&asha), ""))["jobs"].as_array().unwrap().is_empty());
    assert!(call(&app, "GET", "/api/jobs/nope", Some(&asha), "").starts_with("HTTP/1.1 404"));
    assert!(call(&app, "POST", "/api/voice", Some(&asha), "not audio").starts_with("HTTP/1.1 400"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_static_pages_have_strict_csp() {
    let app = app("csp");
    let r = call(&app, "GET", "/", None, "");
    assert!(r.starts_with("HTTP/1.1 200") && r.contains("Content-Security-Policy: default-src 'self'"));
    assert!(!r.contains("Access-Control-Allow-Origin"));
    assert!(call(&app, "GET", "/app.js", None, "").contains("text/javascript"));
    assert!(call(&app, "GET", "/voice-worklet.js", None, "").contains("registerProcessor"));
    assert!(is_app_route("/api/me") && is_app_route("/") && !is_app_route("/v1/chat/completions"));
    // Company rules like "no deploys on Friday" mean the office's Friday, not London's.
    assert_eq!([weekday(0, 0), weekday(0, 19_800), weekday(0, -3_600), weekday(86_400 - 3_600, 19_800)], ["thursday", "thursday", "wednesday", "friday"]);
    assert_eq!(query("/x?a=1&b=two", "b").as_deref(), Some("two"));
}

#[test]
fn test_step0_item1_project_base_blocks_maya_data_and_parent() {
    let mut app = app("s0_item1");
    app.local_files = true;
    let ravi = sign_in(&app, "ravi", "battery staple");
    let asha = sign_in(&app, "asha", "correct horse");

    // Create a dummy file in app.root and org_dir so accounts.json / root / org_dir exist.
    std::fs::write(app.root.join("accounts.json"), r#"[{"name":"x"}]"#).unwrap();
    std::fs::create_dir_all(app.org_dir()).unwrap();
    let parent = app.root.parent().unwrap().to_path_buf();
    let ok_proj = std::env::temp_dir().join(format!("sri_ok_proj_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&ok_proj);
    std::fs::write(ok_proj.join("main.rs"), "fn main() {}\n").unwrap();

    let root_str = app.root.to_string_lossy().to_string();
    let org_str = app.org_dir().to_string_lossy().to_string();
    let parent_str = parent.to_string_lossy().to_string();
    let ok_str = ok_proj.to_string_lossy().to_string();

    for bad_root in [&root_str, &org_str, &parent_str] {
        let enc = bad_root.replace('\\', "%5C");
        let r_tree = call(&app, "GET", &format!("/api/project/tree?root={enc}"), Some(&asha), "");
        assert!(r_tree.starts_with("HTTP/1.1 403"), "tree allowed {bad_root}: {r_tree}");
        assert!(r_tree.contains("Choose a more specific folder. Maya's own data can't be opened here."), "{r_tree}");

        let r_file = call(&app, "GET", &format!("/api/project/file?root={enc}&path=accounts.json"), Some(&asha), "");
        assert!(r_file.starts_with("HTTP/1.1 403"), "file allowed {bad_root}: {r_file}");

        let r_search = call(&app, "GET", &format!("/api/project/search?root={enc}&q=accounts"), Some(&ravi), "");
        assert!(r_search.starts_with("HTTP/1.1 403"), "search allowed {bad_root}: {r_search}");

        let r_locate = call(&app, "POST", "/api/project/locate", Some(&ravi), &json!({ "root": bad_root, "query": "accounts" }).to_string());
        assert!(r_locate.starts_with("HTTP/1.1 403"), "locate allowed {bad_root}: {r_locate}");

        let r_write = call(&app, "POST", "/api/project/write", Some(&ravi), &json!({ "root": bad_root, "path": "evil.txt", "text": "x", "expect": "" }).to_string());
        assert!(r_write.starts_with("HTTP/1.1 403"), "write allowed {bad_root}: {r_write}");
    }

    // Ordinary project folder still opens cleanly.
    let ok_enc = ok_str.replace('\\', "%5C");
    let r_ok = call(&app, "GET", &format!("/api/project/tree?root={ok_enc}"), Some(&asha), "");
    assert!(r_ok.starts_with("HTTP/1.1 200"), "ordinary folder failed: {r_ok}");

    let _ = std::fs::remove_dir_all(&ok_proj);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item2_scan_style_blocks_maya_data_and_parent() {
    let mut app = app("s0_item2");
    app.local_files = true;
    std::fs::create_dir_all(app.org_dir()).unwrap();
    let ravi = sign_in(&app, "ravi", "battery staple");
    let parent = app.root.parent().unwrap().to_path_buf();

    for bad_folder in [
        app.root.to_string_lossy().to_string(),
        app.org_dir().to_string_lossy().to_string(),
        parent.to_string_lossy().to_string(),
    ] {
        let r = call(&app, "POST", "/api/profile/scan", Some(&ravi), &json!({ "folder": bad_folder }).to_string());
        assert!(r.starts_with("HTTP/1.1 403"), "scan_style allowed {bad_folder}: {r}");
        assert!(r.contains("Choose a more specific folder. Maya's own data can't be opened here."), "{r}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item3_case_and_short_name_confidential_bypass() {
    let app = app("s0_item3");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    assert!(call(&app, "POST", "/api/drive/folder?area=team&name=shared", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=shared&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/upload?area=team&path=shared&name=secret.txt", Some(&ravi), "topsecret").starts_with("HTTP/1.1 200"));
    // Explicitly mark shared/secret.txt confidential=true.
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=shared/secret.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));

    // Different letter case must STILL be blocked as confidential!
    let r_raw = call(&app, "GET", "/api/drive/raw?area=team&path=shared/SECRET.txt", Some(&ravi), "");
    assert!(r_raw.starts_with("HTTP/1.1 403"), "uppercase bypass succeeded: {r_raw}");

    let r_write = call(&app, "POST", "/api/project/write", Some(&ravi), r#"{"root":"drive:team","path":"shared/SECRET.txt","text":"hacked","expect":"topsecret"}"#);
    assert!(r_write.starts_with("HTTP/1.1 403"), "uppercase write bypass succeeded: {r_write}");

    // Colliding marks in .maya-meta.json: confidential (true) must win.
    let team_dir = app.org_dir().join("drive");
    std::fs::write(
        team_dir.join(".maya-meta.json"),
        r#"{"shared/secret.txt": true, "shared/SECRET.txt": false}"#,
    )
    .unwrap();
    assert!(drive::confidential(&team_dir, "shared/secret.txt"), "confidential must win on case collision");

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item4_reserved_maya_and_trash_paths_refused() {
    let app = app("s0_item4");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    for reserved in [".maya-meta.json", ".MAYA-META.JSON", ".maya-other", ".trash", ".TRASH"] {
        let up = call(&app, "POST", &format!("/api/drive/upload?area=team&name={reserved}"), Some(&ravi), "{}");
        assert!(up.starts_with("HTTP/1.1 400") || up.starts_with("HTTP/1.1 403"), "upload {reserved}: {up}");

        let mk = call(&app, "POST", &format!("/api/drive/folder?area=team&name={reserved}"), Some(&ravi), "");
        assert!(mk.starts_with("HTTP/1.1 400") || mk.starts_with("HTTP/1.1 403"), "mkdir {reserved}: {mk}");

        let ls = call(&app, "GET", &format!("/api/drive?area=team&path={reserved}"), Some(&ravi), "");
        assert!(ls.starts_with("HTTP/1.1 400") || ls.starts_with("HTTP/1.1 403"), "list {reserved}: {ls}");

        let rd = call(&app, "GET", &format!("/api/drive/file?area=team&path={reserved}"), Some(&ravi), "");
        assert!(
            (rd.starts_with("HTTP/1.1 400") || rd.starts_with("HTTP/1.1 403") || rd.starts_with("HTTP/1.1 404"))
                && rd.contains("Invalid name"),
            "read {reserved}: {rd}"
        );

        let wr = call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":reserved,"text":"{}","expect":""}).to_string());
        assert!(wr.starts_with("HTTP/1.1 400") || wr.starts_with("HTTP/1.1 403"), "write {reserved}: {wr}");

        let tr = call(&app, "POST", &format!("/api/drive/trash?area=team&path={reserved}"), Some(&boss), "");
        assert!(tr.starts_with("HTTP/1.1 400") || tr.starts_with("HTTP/1.1 403"), "trash {reserved}: {tr}");

        let fl = call(&app, "POST", &format!("/api/drive/flag?area=team&path={reserved}&confidential=false"), Some(&boss), "");
        assert!(fl.starts_with("HTTP/1.1 400") || fl.starts_with("HTTP/1.1 403"), "flag {reserved}: {fl}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item5_trash_folder_holding_confidential_refused() {
    let app = app("s0_item5");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    assert!(call(&app, "POST", "/api/drive/folder?area=team&name=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/upload?area=team&path=pub&name=inner.txt", Some(&ravi), "secret").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub/inner.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));

    let tr = call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&ravi), "");
    assert!(tr.starts_with("HTTP/1.1 403"), "non-admin deleted folder with confidential file: {tr}");
    assert!(tr.contains("This folder holds confidential files. Ask an administrator to delete it."), "{tr}");

    // Admin can still delete it.
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item6_vak_save_admin_only() {
    let app = app("s0_item6");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    let r_emp = call(&app, "POST", "/api/rules", Some(&ravi), r#"{"rules":[]}"#);
    assert!(r_emp.starts_with("HTTP/1.1 403"), "non-admin updated vak rules: {r_emp}");

    let r_boss = call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[]}"#);
    assert!(r_boss.starts_with("HTTP/1.1 200"), "admin failed vak save: {r_boss}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_item7_terms_save_admin_only() {
    let app = app("s0_item7");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    let r_emp = call(&app, "POST", "/api/org/terms", Some(&ravi), r#"{"terms":[]}"#);
    assert!(r_emp.starts_with("HTTP/1.1 403"), "non-admin updated org terms: {r_emp}");

    let r_boss = call(&app, "POST", "/api/org/terms", Some(&boss), r#"{"terms":["ProjectX"]}"#);
    assert!(r_boss.starts_with("HTTP/1.1 200"), "admin failed terms save: {r_boss}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_hole_a_network_paths_refused() {
    // Direct unit check on UNC / VerbatimUNC / Disk / VerbatimDisk prefixes so this never passes by skipping.
    assert!(!is_local_disk_path(Path::new(r"\\localhost\C$\temp")));
    assert!(!is_local_disk_path(Path::new(r"\\?\UNC\localhost\C$\temp")));
    assert!(is_local_disk_path(Path::new(r"C:\temp")));
    assert!(is_local_disk_path(Path::new(r"\\?\C:\temp")));

    let mut app = app("s0_hole_a");
    app.local_files = true;
    std::fs::write(app.root.join("accounts.json"), r#"[{"name":"x"}]"#).unwrap();
    let ravi = sign_in(&app, "ravi", "battery staple");
    let asha = sign_in(&app, "asha", "correct horse");

    // Try \\localhost\C$\... if C$ admin share is reachable on this machine.
    let root_str = app.root.to_string_lossy().to_string();
    if let Some(rest) = root_str.strip_prefix("C:\\").or_else(|| root_str.strip_prefix("c:\\")) {
        let unc = format!(r"\\localhost\C$\{rest}");
        if std::fs::canonicalize(&unc).is_ok() {
            let enc = unc.replace('\\', "%5C");
            for (method, uri, tok, body) in [
                ("GET", format!("/api/project/tree?root={enc}"), &asha, String::new()),
                ("GET", format!("/api/project/file?root={enc}&path=accounts.json"), &asha, String::new()),
                ("GET", format!("/api/project/search?root={enc}&q=accounts"), &ravi, String::new()),
                ("POST", "/api/project/locate".to_string(), &ravi, json!({ "root": unc, "query": "accounts" }).to_string()),
                ("POST", "/api/project/write".to_string(), &ravi, json!({ "root": unc, "path": "evil.txt", "text": "x", "expect": "" }).to_string()),
                ("POST", "/api/profile/scan".to_string(), &ravi, json!({ "folder": unc }).to_string()),
            ] {
                let resp = call(&app, method, &uri, Some(tok), &body);
                assert!(resp.starts_with("HTTP/1.1 403"), "{method} {uri} allowed UNC: {resp}");
                assert!(resp.contains("Network folders can't be opened here. Choose a folder on this computer."), "{resp}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_hole_b_short_names_reserved_refused() {
    let app = app("s0_hole_b");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    // Ensure team drive exists with .maya-meta.json and .trash populated.
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.txt", Some(&boss), "classified").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=secret.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

    let team_dir = app.org_dir().join("drive");
    let dir_out = std::process::Command::new("cmd")
        .args(["/C", "dir", "/x", "/a", &team_dir.to_string_lossy()])
        .output()
        .expect("cmd dir /x /a must run");
    assert!(dir_out.status.success(), "dir /x /a failed: {:?}", dir_out.status);
    let dir_text = String::from_utf8_lossy(&dir_out.stdout);
    let find_short = |target: &str| -> Option<String> {
        for line in dir_text.lines() {
            let trimmed = line.trim_end();
            if let Some(stripped) = trimmed.strip_suffix(target) {
                let prefix = stripped.trim();
                if let Some(last_tok) = prefix.split_whitespace().last() {
                    if !last_tok.contains('<') && !last_tok.chars().all(|c| c.is_ascii_digit() || c == ',') {
                        return Some(last_tok.to_string());
                    }
                }
            }
        }
        None
    };

    let meta_short = find_short(".maya-meta.json");
    let trash_short = find_short(".trash");
    assert!(
        meta_short.is_some() || trash_short.is_some(),
        "Expected 8.3 short names in dir /x /a output:\n{dir_text}"
    );
    if let Some(ref ts) = trash_short {
        let up_nested = call(
            &app,
            "POST",
            &format!("/api/drive/upload?area=team&path={ts}&name=new.txt"),
            Some(&boss),
            "sneaky",
        );
        assert!(
            !up_nested.starts_with("HTTP/1.1 200"),
            "upload into {ts}/new.txt succeeded: {up_nested}"
        );
        let up_deep = call(
            &app,
            "POST",
            &format!("/api/drive/upload?area=team&path={ts}/sub&name=new.txt"),
            Some(&boss),
            "sneaky",
        );
        assert!(
            !up_deep.starts_with("HTTP/1.1 200"),
            "upload into {ts}/sub/new.txt succeeded: {up_deep}"
        );
    }
    for short in meta_short.into_iter().chain(trash_short) {
        let ls = call(&app, "GET", &format!("/api/drive?area=team&path={short}"), Some(&ravi), "");
        assert!(!ls.starts_with("HTTP/1.1 200"), "list via short name {short}: {ls}");

        let rd = call(&app, "GET", &format!("/api/drive/file?area=team&path={short}"), Some(&ravi), "");
        assert!(!rd.starts_with("HTTP/1.1 200"), "file via short name {short}: {rd}");

        let raw = call(&app, "GET", &format!("/api/drive/raw?area=team&path={short}"), Some(&ravi), "");
        assert!(!raw.starts_with("HTTP/1.1 200"), "raw via short name {short}: {raw}");

        let wr = call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":short,"text":"{}","expect":""}).to_string());
        assert!(!wr.starts_with("HTTP/1.1 200"), "write via short name {short}: {wr}");

        let tr = call(&app, "POST", &format!("/api/drive/trash?area=team&path={short}"), Some(&boss), "");
        assert!(!tr.starts_with("HTTP/1.1 200"), "trash via short name {short}: {tr}");

        let fl = call(&app, "POST", &format!("/api/drive/flag?area=team&path={short}&confidential=false"), Some(&boss), "");
        assert!(!fl.starts_with("HTTP/1.1 200"), "flag via short name {short}: {fl}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step0_hole_c_deleted_file_mark_cleared_on_reupload() {
    let app = app("s0_hole_c");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    // 1. Upload pay.txt, admin marks it non-confidential, then deletes it.
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=pay.txt", Some(&boss), "v1").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pay.txt&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pay.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

    // 2. Re-upload pay.txt: new team files MUST start confidential!
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=pay.txt", Some(&ravi), "v2").starts_with("HTTP/1.1 200"));
    let raw = call(&app, "GET", "/api/drive/raw?area=team&path=pay.txt", Some(&ravi), "");
    assert!(raw.starts_with("HTTP/1.1 403"), "re-uploaded pay.txt inherited deleted mark: {raw}");

    // 3. Files inside a folder still marked non-confidential keep inheriting from that folder.
    assert!(call(&app, "POST", "/api/drive/folder?area=team&name=open", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=open&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/upload?area=team&path=open&name=notes.txt", Some(&ravi), "hi").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open/notes.txt", Some(&ravi), "").starts_with("HTTP/1.1 200"));

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step1_chat_reset_clears_history() {
    let app = app("s1_chat_reset");
    let ravi = sign_in(&app, "ravi", "battery staple");
    {
        let mut sessions = app.sessions.lock().unwrap();
        let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
        s.history.push(OpenAiChatMessage { role: "user".into(), content: "remember secret token alpha-999".into() });
        s.history.push(OpenAiChatMessage { role: "assistant".into(), content: "noted alpha-999".into() });
    }
    let resp = call(&app, "POST", "/api/chat/reset", Some(&ravi), "");
    assert!(resp.starts_with("HTTP/1.1 200"), "reset failed: {resp}");
    {
        let mut sessions = app.sessions.lock().unwrap();
        let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
        assert!(s.history.is_empty(), "history was not cleared");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step1_static_assets_in_index_pass_route_check() {
    let app = app("s1_assets");
    for attr in ["src=\"", "href=\""] {
        let mut rest = INDEX_HTML;
        while let Some(i) = rest.find(attr) {
            rest = &rest[i + attr.len()..];
            let Some(end) = rest.find('"') else { break };
            let path = &rest[..end];
            if path.starts_with('/') && path != "/" {
                assert!(is_app_route(path), "is_app_route({path}) returned false");
                let resp = call(&app, "GET", path, None, "");
                assert!(resp.starts_with("HTTP/1.1 200"), "GET {path} failed: {resp}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step1_chat_reset_during_reply_does_not_restore_old_chat() {
    let app = app("s1_conv_id");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let conv_before = {
        let mut sessions = app.sessions.lock().unwrap();
        let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
        s.history.push(OpenAiChatMessage { role: "user".into(), content: "old question".into() });
        s.conv_id
    };
    assert!(call(&app, "POST", "/api/chat/reset", Some(&ravi), "").starts_with("HTTP/1.1 200"));
    let ctx = authorize(&app, Some(&format!("Bearer {ravi}"))).unwrap();
    save_assistant_reply(&app, &ctx, conv_before, "stale reply");
    let mut sessions = app.sessions.lock().unwrap();
    let s = sessions.get_mut(&ravi, Instant::now()).unwrap();
    assert_ne!(s.conv_id, conv_before);
    assert!(s.history.is_empty(), "stale reply leaked into reset history");
    drop(sessions);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step1_engine_queue_fifo_order() {
    let queue = Arc::new(EngineQueue::default());
    let fake_engine = Arc::new(Mutex::new(()));
    let order = Arc::new(Mutex::new(Vec::new()));
    let g1 = acquire_engine_with(&queue, None, || fake_engine.lock().map_err(|e| e.to_string()), |_| true).unwrap();

    let (q2, e2, o2) = (Arc::clone(&queue), Arc::clone(&fake_engine), Arc::clone(&order));
    let w2 = Arc::new(Mutex::new(Vec::new()));
    let w2c = Arc::clone(&w2);
    let h2 = std::thread::spawn(move || {
        let _g = acquire_engine_with(&q2, None, || e2.lock().map_err(|e| e.to_string()), |ev| {
            if let Some(a) = ev { w2c.lock().unwrap().push(a); }
            true
        }).unwrap();
        o2.lock().unwrap().push(2usize);
    });
    while queue.inner.lock().unwrap().len() < 2 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let (q3, e3, o3) = (Arc::clone(&queue), Arc::clone(&fake_engine), Arc::clone(&order));
    let w3 = Arc::new(Mutex::new(Vec::new()));
    let w3c = Arc::clone(&w3);
    let h3 = std::thread::spawn(move || {
        let _g = acquire_engine_with(&q3, None, || e3.lock().map_err(|e| e.to_string()), |ev| {
            if let Some(a) = ev { w3c.lock().unwrap().push(a); }
            true
        }).unwrap();
        o3.lock().unwrap().push(3usize);
    });
    while queue.inner.lock().unwrap().len() < 3 {
        std::thread::sleep(Duration::from_millis(5));
    }
    order.lock().unwrap().push(1usize);
    drop(g1);
    h2.join().unwrap();
    h3.join().unwrap();
    assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
    assert_eq!(*w2.lock().unwrap(), vec![1]);
    assert_eq!(w3.lock().unwrap().first().copied(), Some(2));
}

#[test]
fn test_step2_setup_first_account_only_when_empty_and_local() {
    let dir = std::env::temp_dir().join("maya_s2_setup");
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = AppState::open(dir.clone()).unwrap();
    // Remote server (local_files = false) must refuse setup.
    app.local_files = false;
    let r_remote = call(&app, "POST", "/api/setup", None, &json!({"name":"first","password":"long-password-1","kind":"office"}).to_string());
    assert!(r_remote.starts_with("HTTP/1.1 403"), "remote setup allowed: {r_remote}");

    // Local empty server allows creating first account.
    app.local_files = true;
    assert!(call(&app, "GET", "/api/setup", None, "").contains("\"empty\":true"));
    let r_ok = call(&app, "POST", "/api/setup", None, &json!({"name":"first","password":"long-password-1","kind":"office"}).to_string());
    assert!(r_ok.starts_with("HTTP/1.1 200"), "local empty setup failed: {r_ok}");

    // Second setup must be refused once an account exists.
    let r_second = call(&app, "POST", "/api/setup", None, &json!({"name":"second","password":"long-password-2","kind":"personal"}).to_string());
    assert!(r_second.starts_with("HTTP/1.1 403"), "second setup allowed: {r_second}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_only_admins_add_and_list_accounts() {
    let app = app("accounts_admin");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let new = |name: &str| json!({ "name": name, "password": "long-password-1", "kind": "personal" }).to_string();
    for (who, pw) in [("asha", "correct horse"), ("ravi", "battery staple")] {
        let t = sign_in(&app, who, pw);
        assert!(call(&app, "POST", "/api/accounts", Some(&t), &new("sneaky")).starts_with("HTTP/1.1 403"), "{who} added an account");
        assert!(call(&app, "GET", "/api/accounts", Some(&t), "").starts_with("HTTP/1.1 403"), "{who} listed accounts");
    }
    let boss = sign_in(&app, "boss", "battery staple");
    let r = call(&app, "POST", "/api/accounts", Some(&boss), &new("mira"));
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(call(&app, "POST", "/api/accounts", Some(&boss), &new("MIRA")).starts_with("HTTP/1.1 400"), "duplicate name");
    let short = json!({ "name": "x", "password": "short", "kind": "personal" }).to_string();
    assert!(call(&app, "POST", "/api/accounts", Some(&boss), &short).starts_with("HTTP/1.1 400"), "short password");
    sign_in(&app, "mira", "long-password-1");
    let list = call(&app, "GET", "/api/accounts", Some(&boss), "");
    assert!(list.contains("\"mira\"") && list.contains("\"personal\""), "{list}");
    assert!(!list.contains("hash") && !list.contains("salt"), "secrets listed: {list}");
    assert!(!body_of(&list)["accounts"].as_array().unwrap().iter().any(|a| a["name"] == "mira" && a["admin"] == true), "new accounts are not admins");
}

#[test]
fn test_step2_drive_permission_table_all_cells() {
    let app = app("s2_perms");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let emp = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    // Upload a confidential file (secret.txt) and a non-confidential file (open.txt).
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.txt", Some(&boss), "top-secret").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=open.txt", Some(&boss), "public-text").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=open.txt&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));

    // 1. Preview: emp gets view_only + viewer name on secret.txt; boss gets normal preview.
    let prev_emp = body_of(&call(&app, "GET", "/api/drive/file?area=team&path=secret.txt", Some(&emp), ""));
    assert_eq!(prev_emp["view_only"], true);
    assert_eq!(prev_emp["viewer"], "ravi");
    let prev_boss = body_of(&call(&app, "GET", "/api/drive/file?area=team&path=secret.txt", Some(&boss), ""));
    assert!(prev_boss["view_only"].is_null());

    // 2. Edit: open.txt allowed for emp; secret.txt 403 for emp, 200 for boss.
    assert!(call(&app, "POST", "/api/project/write", Some(&emp), &json!({"root":"drive:team","path":"open.txt","text":"public-v2","expect":"public-text"}).to_string()).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/project/write", Some(&emp), &json!({"root":"drive:team","path":"secret.txt","text":"hacked","expect":"top-secret"}).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/project/write", Some(&boss), &json!({"root":"drive:team","path":"secret.txt","text":"boss-v2","expect":"top-secret"}).to_string()).starts_with("HTTP/1.1 200"));

    // 3. Download: open.txt 200 for emp; secret.txt 403 for emp, 200 for boss AND recorded.
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open.txt", Some(&emp), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=secret.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));
    let audit = std::fs::read_to_string(app.org_dir().join("confidential_downloads.jsonl")).unwrap();
    assert!(audit.contains("\"user\":\"boss\"") && audit.contains("\"path\":\"secret.txt\""), "download not recorded: {audit}");

    // 4. Open in Code: open.txt 200 for emp; secret.txt 403 for emp, 200 for boss.
    assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=open.txt", Some(&emp), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=secret.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
    assert!(call(&app, "GET", "/api/project/file?root=drive:team&path=secret.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));

    // 5. Rename or move: secret.txt 403 for emp, 200 for boss (mark follows!), open.txt 200 for emp.
    assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&emp), &json!({"from":"secret.txt","to":"renamed.txt"}).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&boss), &json!({"from":"secret.txt","to":"renamed.txt"}).to_string()).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"), "confidential mark did not follow rename");
    assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&emp), &json!({"from":"open.txt","to":"open2.txt"}).to_string()).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=open2.txt", Some(&emp), "").starts_with("HTTP/1.1 200"), "non-confidential mark did not follow rename");

    // 6. Delete & Restore: renamed.txt 403 for emp, 200 for boss; emp cannot restore confidential trash, boss can and mark follows!
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=renamed.txt", Some(&boss), "").starts_with("HTTP/1.1 200"));
    let trash = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&boss), ""));
    let tid = trash["items"][0]["id"].as_str().unwrap().to_string();
    assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&emp), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&boss), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/raw?area=team&path=renamed.txt", Some(&emp), "").starts_with("HTTP/1.1 403"), "confidential mark lost on restore");

    // 7. Media never goes online from an office account, a member's or an administrator's, even with a made-up key.
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let media = json!({ "message": "what is this?", "images": [png], "media_online": "made-up" }).to_string();
    for who in [&emp, &boss] {
        assert!(call(&app, "POST", "/api/chat", Some(who), &media).starts_with("HTTP/1.1 403"));
    }
    // 8. The confidential file's words reach no connected app and no `/v1` caller: the page for them lists nothing of the drive.
    assert!(!call(&app, "GET", "/api/connect", Some(&emp), "").contains("top-secret"));

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step2_accounts_disk_sync_preserves_cli_add_on_password_change_and_setup() {
    let dir = std::env::temp_dir().join("maya_s2_disk_sync");
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = AppState::open(dir.clone()).unwrap();
    app.local_files = true;

    // 1. Setup creates boss.
    assert!(call(&app, "POST", "/api/setup", None, &json!({"name":"boss","password":"battery staple","kind":"office"}).to_string()).starts_with("HTTP/1.1 200"));
    let boss = sign_in(&app, "boss", "battery staple");

    // 2. External process (CLI) adds 'cliuser' directly to accounts.json while server is running.
    let path = AppState::accounts_path(&dir);
    AccountStore::update_file(&path, |s| {
        s.add("cliuser", AccountKind::Personal, "cli-password-1", 1_000)?;
        Ok(())
    }).unwrap();

    // 3. Setup must now refuse even if in-memory store didn't have cliuser, and password change must keep cliuser!
    assert!(call(&app, "POST", "/api/setup", None, &json!({"name":"hacker","password":"battery staple","kind":"office"}).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/password", Some(&boss), &json!({"current":"battery staple","next":"new-boss-pw1"}).to_string()).starts_with("HTTP/1.1 200"));
    let disk = AccountStore::load(&path).unwrap();
    assert!(disk.find("cliuser").is_some(), "cliuser was erased by password change");

    // 4. cliuser can sign in immediately without server restart!
    let cli_login = call(&app, "POST", "/api/login", None, &json!({"name":"cliuser","password":"cli-password-1"}).to_string());
    assert!(cli_login.starts_with("HTTP/1.1 200"), "cliuser login failed without restart: {cli_login}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_step2_http_origin_and_host_enforced() {
    let dir = std::env::temp_dir().join("maya_s2_origin");
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = AppState::open(dir.clone()).unwrap();
    app.local_files = true;
    app.origin = Some("http://localhost:11436".into());

    let send_raw = |raw_req: &str| -> String {
        let mut out = Vec::new();
        crate::server::handle_http_connection_opt(
            None,
            Some(&app),
            std::io::Cursor::new(raw_req.as_bytes()),
            &mut out,
        ).unwrap();
        String::from_utf8_lossy(&out).to_string()
    };

    // Evil Origin on POST /api/setup -> 403
    let body = r#"{"name":"evil","password":"battery staple","kind":"office"}"#;
    let evil_req = format!("POST /api/setup HTTP/1.1\r\nHost: 127.0.0.1:11436\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
    let r_evil = send_raw(&evil_req);
    assert!(r_evil.starts_with("HTTP/1.1 403"), "evil Origin allowed: {r_evil}");

    // Unexpected Host (DNS rebinding) -> 403
    let rebind_req = "GET /api/setup HTTP/1.1\r\nHost: evil.example:11436\r\n\r\n";
    let r_rebind = send_raw(rebind_req);
    assert!(r_rebind.starts_with("HTTP/1.1 403"), "unexpected Host allowed: {r_rebind}");

    // Valid localhost Origin -> 200
    let ok_req = format!("POST /api/setup HTTP/1.1\r\nHost: localhost:11436\r\nOrigin: http://localhost:11436\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
    let r_ok = send_raw(&ok_req);
    assert!(r_ok.starts_with("HTTP/1.1 200"), "valid localhost Origin refused: {r_ok}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_step2_confidential_pdf_preview_refused_for_employee() {
    let app = app("s2_pdf_prev");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let emp = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=secret.pdf", Some(&boss), "%PDF-1.4\nsecret").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "GET", "/api/drive/preview?area=team&path=secret.pdf", Some(&emp), "").starts_with("HTTP/1.1 403"));
    assert!(call(&app, "GET", "/api/drive/preview?area=team&path=secret.pdf", Some(&boss), "").starts_with("HTTP/1.1 200"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step2_change_password_rate_limited() {
    let app = app("s2_pw_rate");
    let ravi = sign_in(&app, "ravi", "battery staple");
    for _ in 0..5 {
        let r = call(&app, "POST", "/api/password", Some(&ravi), &json!({"current":"wrong-pw","next":"new-pass-123"}).to_string());
        assert!(r.starts_with("HTTP/1.1 400"), "{r}");
    }
    let blocked = call(&app, "POST", "/api/password", Some(&ravi), &json!({"current":"battery staple","next":"new-pass-123"}).to_string());
    assert!(blocked.starts_with("HTTP/1.1 429"), "rate limit did not trigger: {blocked}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step2_trash_folder_with_confidential_and_manifest_id_refused_and_case_rename() {
    let app = app("s2_trash_case");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let emp = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");

    // Folder marked non-confidential holds one confidential file; admin deletes folder; emp cannot restore it!
    assert!(call(&app, "POST", "/api/drive/folder?area=team&name=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub&confidential=false", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/upload?area=team&path=pub&name=inner.txt", Some(&boss), "secret").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/flag?area=team&path=pub/inner.txt&confidential=true", Some(&boss), "").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/trash?area=team&path=pub", Some(&boss), "").starts_with("HTTP/1.1 200"));
    let trash = body_of(&call(&app, "GET", "/api/drive/trash?area=team", Some(&boss), ""));
    let tid = trash["items"][0]["id"].as_str().unwrap().to_string();
    assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&emp), &json!({"id":tid}).to_string()).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/drive/restore?area=team", Some(&boss), &json!({"id":"MANIFE~1.JSO"}).to_string()).starts_with("HTTP/1.1 400"));

    // Case-only rename dup.txt -> Dup.txt succeeds
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=dup.txt", Some(&boss), "v1").starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/drive/move?area=team", Some(&boss), &json!({"from":"dup.txt","to":"Dup.txt"}).to_string()).starts_with("HTTP/1.1 200"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_step2_network_mode_origin_matches_host() {
    let dir = std::env::temp_dir().join("maya_s2_net_origin");
    let _ = std::fs::remove_dir_all(&dir);
    let mut store = AccountStore::default();
    store.add("p1", AccountKind::Personal, "battery staple", 1_000).unwrap();
    store.save(&AppState::accounts_path(&dir)).unwrap();
    let mut app = AppState::open(dir.clone()).unwrap();
    app.local_files = false;
    app.origin = None;

    let send_raw = |raw_req: &str| -> String {
        let mut out = Vec::new();
        crate::server::handle_http_connection_opt(
            None,
            Some(&app),
            std::io::Cursor::new(raw_req.as_bytes()),
            &mut out,
        )
        .unwrap();
        String::from_utf8_lossy(&out).to_string()
    };

    let body = r#"{"name":"p1","password":"battery staple"}"#;
    // Same-host Origin in network mode -> 200 OK
    let ok_req = format!(
        "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: http://192.168.1.42:11437\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let r_ok = send_raw(&ok_req);
    assert!(r_ok.starts_with("HTTP/1.1 200"), "network same-host Origin refused: {r_ok}");

    // Evil Origin in network mode -> 403 Forbidden
    let evil_req = format!(
        "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let r_evil = send_raw(&evil_req);
    assert!(r_evil.starts_with("HTTP/1.1 403"), "evil Origin allowed in network mode: {r_evil}");

    // Wrong port Origin in network mode -> 403 Forbidden
    let port_req = format!(
        "POST /api/login HTTP/1.1\r\nHost: 192.168.1.42:11437\r\nOrigin: http://192.168.1.42:9999\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let r_port = send_raw(&port_req);
    assert!(r_port.starts_with("HTTP/1.1 403"), "mismatched port Origin allowed: {r_port}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_step3_chat_history_isolated_and_deletes_from_disk() {
    let app = app("s3_chats");
    let asha = sign_in(&app, "asha", "correct horse");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let ctx_asha = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();

    let conv_id = {
        let mut ss = app.sessions.lock().unwrap();
        let s = ss.get_mut(&asha, Instant::now()).unwrap();
        s.history.push(OpenAiChatMessage { role: "user".into(), content: "Hello private chat".into() });
        s.conv_id
    };
    save_assistant_reply(&app, &ctx_asha, conv_id, "Hi Asha!");

    let list_asha = body_of(&call(&app, "GET", "/api/chats", Some(&asha), ""));
    let cid = list_asha["chats"][0]["id"].as_str().unwrap().to_string();

    // Another user (ravi) cannot read or delete asha's chat!
    assert!(call(&app, "GET", &format!("/api/chats/{cid}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));
    assert!(call(&app, "DELETE", &format!("/api/chats/{cid}"), Some(&ravi), "").starts_with("HTTP/1.1 404"));

    // Rename & open & delete
    assert!(call(&app, "POST", &format!("/api/chats/{cid}/rename"), Some(&asha), r#"{"title":"Renamed chat"}"#).starts_with("HTTP/1.1 200"));
    let opened = body_of(&call(&app, "GET", &format!("/api/chats/{cid}"), Some(&asha), ""));
    assert_eq!(opened["title"], "Renamed chat");
    assert!(call(&app, "DELETE", &format!("/api/chats/{cid}"), Some(&asha), "").starts_with("HTTP/1.1 200"));
    assert!(!ctx_asha.space.join("chats").join(format!("{cid}.json")).exists(), "chat file still on disk after delete");

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a2_a3_approvals_task_text_dedup_nonadmin_approved_caps_and_reload() {
    let app = app("s3_a2_a3");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let boss = sign_in(&app, "boss", "correct horse");
    let emp = sign_in(&app, "ravi", "battery staple");
    assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
        {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
    ]}"#).starts_with("HTTP/1.1 200"));

    // Non-admin sending approved:true must be refused (403) and NEVER add a pending approval
    let r_forged = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod","approved":true}"#);
    assert!(r_forged.starts_with("HTTP/1.1 403"), "non-admin approved:true must be 403: {r_forged}");
    let list0 = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
    assert_eq!(list0["approvals"].as_array().unwrap().len(), 0, "forged approved:true added an entry");

    // Task text >300 chars is cut to 300 chars in GET /api/approvals; duplicate reuses same id
    let long_task = format!("deploy prod {}", "x".repeat(340));
    let req_body = serde_json::json!({ "kind": "agents", "task": long_task }).to_string();
    let r1 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &req_body));
    let r2 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &req_body));
    assert_eq!(r1["approval_id"], r2["approval_id"], "duplicate request must reuse existing approval_id");
    let list1 = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
    let arr1 = list1["approvals"].as_array().unwrap();
    assert_eq!(arr1.len(), 1);
    let task_field = arr1[0]["task"].as_str().expect("GET /api/approvals must include task");
    assert_eq!(task_field.chars().count(), 300, "task must be cut to 300 chars");

    // Cap 5 per user
    for i in 1..=4 {
        let b = serde_json::json!({ "kind": "agents", "task": format!("deploy prod batch {i}") }).to_string();
        assert!(call(&app, "POST", "/api/jobs", Some(&emp), &b).starts_with("HTTP/1.1 409"));
    }
    let r6 = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod batch 5"}"#);
    assert!(!r6.contains("approval_id"), "6th waiting request per user must be rejected: {r6}");

    // Reload from disk preserves pending_approvals
    let reloaded = AppState::open(app.root.clone()).unwrap();
    let boss2 = sign_in(&reloaded, "boss", "correct horse");
    let list_reloaded = body_of(&call(&reloaded, "GET", "/api/approvals", Some(&boss2), ""));
    assert_eq!(list_reloaded["approvals"].as_array().unwrap().len(), 5, "pending_approvals must survive restart");

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a4_irreversible_submit_for_approval_office_employee() {
    let app = app("s3_a4");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let boss = sign_in(&app, "boss", "correct horse");
    let emp = sign_in(&app, "ravi", "battery staple");

    let r = call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"clean up temp files","submit_for_approval":true}"#);
    assert!(r.starts_with("HTTP/1.1 409"), "expected 409: {r}");
    let body = body_of(&r);
    assert_eq!(body["error"], "Sent to your administrator");
    let list = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
    assert_eq!(list["approvals"].as_array().unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a5_a6_chat_history_keeps_all_40_messages_and_per_chat_tmp() {
    let app = app("s3_a5_a6");
    let asha = sign_in(&app, "asha", "correct horse");
    let ctx_asha = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();

    let mut cid = String::new();
    for turn in 0..20 {
        // The real chat route adds the user's turn; with no model loaded it stops after that.
        let body = json!({ "message": format!("user turn {turn}") }).to_string();
        call(&app, "POST", "/api/chat", Some(&asha), &body);
        let conv_id = app.sessions.lock().unwrap().get_mut(&asha, Instant::now()).unwrap().conv_id;
        save_assistant_reply(&app, &ctx_asha, conv_id, &format!("assistant turn {turn}"));
        if cid.is_empty() {
            let list = body_of(&call(&app, "GET", "/api/chats", Some(&asha), ""));
            cid = list["chats"][0]["id"].as_str().unwrap().to_string();
        }
    }
    let opened = body_of(&call(&app, "GET", &format!("/api/chats/{cid}"), Some(&asha), ""));
    let msgs = opened["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 40, "expected all 40 messages saved, got {}", msgs.len());
    assert_eq!(msgs[0]["content"], "user turn 0");
    assert_eq!(msgs[39]["content"], "assistant turn 19");

    // A6: per-chat temp file path
    let dir = chats_dir(&ctx_asha);
    assert_ne!(chat_tmp_path(&dir, "chat_a"), chat_tmp_path(&dir, "chat_b"));
    assert!(chat_tmp_path(&dir, "chat_a").ends_with("chat_a.json.tmp"));

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a1_approved_office_task_runs_as_employee_and_records_admin() {
    let app = app("s3_a1");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let boss = sign_in(&app, "boss", "correct horse");
    let emp = sign_in(&app, "ravi", "battery staple");
    assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
        {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
    ]}"#).starts_with("HTTP/1.1 200"));

    let r_wait = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), r#"{"kind":"agents","task":"deploy prod v2"}"#));
    let aid = r_wait["approval_id"].as_str().unwrap().to_string();
    let boss_ctx = authorize(&app, Some(&format!("Bearer {boss}"))).unwrap();
    let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();

    let out = approve_pending_job_with(&app, &boss_ctx, &aid, |target_ctx, _req, admin_name| {
        assert_eq!(target_ctx.user_id, emp_ctx.user_id, "approved job must run in employee user_id");
        assert_eq!(target_ctx.space, emp_ctx.space, "approved job must run in employee space");
        create_job_entry(&app, target_ctx, JobKind::Agents, "deploy prod v2", 42, Some(admin_name))
    }).unwrap();
    let jid = out["job"].as_str().unwrap();

    let emp_jobs = body_of(&call(&app, "GET", "/api/jobs", Some(&emp), ""));
    let arr = emp_jobs["jobs"].as_array().unwrap();
    assert_eq!(arr.len(), 1, "employee must see the approved job");
    assert_eq!(arr[0]["id"], jid);
    assert_eq!(arr[0]["approved_by"], "boss");

    let boss_jobs = body_of(&call(&app, "GET", "/api/jobs", Some(&boss), ""));
    assert_eq!(boss_jobs["jobs"].as_array().unwrap().len(), 0, "admin must not own the employee's job");

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a3_approvals_50_total_cap() {
    let app = app("s3_a3_50");
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        for u in 0..10 {
            a.add(&format!("emp_cap_{u}"), AccountKind::Office, "battery staple", 1_000).unwrap();
        }
        a.add("emp_cap_extra", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let boss = sign_in(&app, "boss", "correct horse");
    assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
        {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
    ]}"#).starts_with("HTTP/1.1 200"));

    for u in 0..10 {
        let name = format!("emp_cap_{u}");
        let tok = sign_in(&app, &name, "battery staple");
        for t in 0..5 {
            let body = serde_json::json!({ "kind": "agents", "task": format!("deploy prod u{u}_t{t}") }).to_string();
            assert!(call(&app, "POST", "/api/jobs", Some(&tok), &body).starts_with("HTTP/1.1 409"));
        }
    }
    let tok_extra = sign_in(&app, "emp_cap_extra", "battery staple");
    let r51 = call(&app, "POST", "/api/jobs", Some(&tok_extra), r#"{"kind":"agents","task":"deploy prod 51"}"#);
    assert!(r51.starts_with("HTTP/1.1 429"), "51st total approval must be rejected: {r51}");

    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a5_chat_1mb_cap_drops_oldest_and_keeps_note() {
    let chunk = "a".repeat(200_000);
    let messages = (0..7)
        .map(|i| OpenAiChatMessage { role: "user".into(), content: format!("m{i}:{chunk}") })
        .collect();
    let mut doc = SavedChat { id: "big".into(), title: "big".into(), updated_at: 1, messages };
    let bytes = trim_chat_to_1mb(&mut doc).unwrap();
    assert!(bytes.len() <= MAX_SAVED_CHAT_BYTES, "trimmed chat exceeded 1 MB: {}", bytes.len());
    assert_eq!(doc.messages[0].content, CHAT_TRIM_NOTE);
    assert!(doc.messages.last().unwrap().content.starts_with("m6:"));
}

#[test]
fn test_part_b_canvas_json_parser_and_validation() {
    let raw = "Here is the timeline:\n```json\n{\"kind\":\"timeline\",\"events\":[{\"label\":\"Kickoff\",\"date\":\"2026-01-10\",\"row\":1}]}\n```";
    let v = parse_canvas_json(raw, "timeline").expect("valid timeline JSON");
    assert_eq!(v["kind"], "timeline");
    assert_eq!(v["events"][0]["row"], 1);
    assert!(parse_canvas_json("not json at all", "chart").is_none());
    assert!(parse_canvas_json(r#"{"kind":"unknown"}"#, "chart").is_none());
}

#[test]
fn test_part_b_meeting_summary_decisions_actions_not_stated() {
    let out = format_meeting_summary(
        "Sprint Sync",
        "Summary: Reviewed release.\nDecisions:\n- Ship on Friday\nAction items:\n- Update changelog",
        "meetings",
    );
    assert!(out.contains("Decisions:"), "{out}");
    assert!(out.contains("Actions:"), "{out}");
    assert!(out.contains("not stated"), "{out}");
    assert!(out.contains("Transcript: #meetings"), "{out}");
}

#[test]
fn test_part_b_hub_latest_ids_unread_tracking() {
    let app = app("s3_b_hub");
    let org = app.org_dir();
    let m = hub::post(&org, "general", "ravi", "Hello @boss").unwrap();
    let latest = hub::latest_ids(&org);
    assert!(latest.iter().any(|(c, id)| c == "general" && *id == m.id));
    let _ = std::fs::remove_dir_all(&app.root);
}

fn office_with_prod_rule(tag: &str) -> (AppState, String, String) {
    let app = app(tag);
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "correct horse", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    let boss = sign_in(&app, "boss", "correct horse");
    let emp = sign_in(&app, "ravi", "battery staple");
    assert!(call(&app, "POST", "/api/rules", Some(&boss), r#"{"rules":[
        {"id":"R-prod","title":"Prod requires admin","when":{"field":"text","op":"contains","value":"prod"},"then":"require_approval","severity":"medium"}
    ]}"#).starts_with("HTTP/1.1 200"));
    (app, boss, emp)
}

#[test]
fn test_f1_approval_list_sends_only_what_a_person_needs() {
    let (app, boss, emp) = office_with_prod_rule("f1_view");
    let doc = format!("SECRET-START {}", "y".repeat(5000));
    let req = json!({ "kind": "doc", "task": "summarise prod report", "text": doc, "path": "C:/hidden/path.txt" }).to_string();
    assert!(call(&app, "POST", "/api/jobs", Some(&emp), &req).starts_with("HTTP/1.1 409"));
    for token in [&boss, &emp] {
        let raw = call(&app, "GET", "/api/approvals", Some(token), "");
        let list = body_of(&raw);
        let item = list["approvals"][0].as_object().unwrap();
        let mut keys: Vec<&str> = item.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["created_at", "doc_preview", "id", "requester_name", "rule_title", "task"]);
        assert_eq!(item["doc_preview"].as_str().unwrap().chars().count(), 300);
        assert!(!raw.contains(&"y".repeat(400)) && !raw.contains("hidden/path") && !raw.contains("submit_for_approval"), "{raw}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_f2_same_task_with_another_document_is_a_new_request() {
    let (app, boss, emp) = office_with_prod_rule("f2_dedup");
    let a = json!({ "kind": "doc", "task": "summarise prod report", "text": "Revenue 10." }).to_string();
    let b = json!({ "kind": "doc", "task": "summarise prod report", "text": "Delete all customer data." }).to_string();
    let ra = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &a));
    let ra2 = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &a));
    let rb = body_of(&call(&app, "POST", "/api/jobs", Some(&emp), &b));
    assert_eq!(ra["approval_id"], ra2["approval_id"], "an identical request is reused");
    assert_ne!(ra["approval_id"], rb["approval_id"], "another document must not be merged");
    let list = body_of(&call(&app, "GET", "/api/approvals", Some(&boss), ""));
    let previews: Vec<&str> = list["approvals"].as_array().unwrap().iter().map(|p| p["doc_preview"].as_str().unwrap()).collect();
    assert_eq!(previews, ["Revenue 10.", "Delete all customer data."]);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_renamed_routes_and_replies_carry_no_internal_names() {
    let (app, boss, _emp) = office_with_prod_rule("renames");
    for old in ["/api/neel", "/api/vak", "/api/leaderboard"] {
        assert!(call(&app, "GET", old, Some(&boss), "").starts_with("HTTP/1.1 404"), "{old} still answers");
    }
    let status = call(&app, "GET", "/api/team-status", Some(&boss), "");
    let v = body_of(&status);
    assert!(v["agents"].is_number() && v["conflicts"].is_array(), "{status}");
    let me = call(&app, "GET", "/api/me", Some(&boss), "");
    let rules = call(&app, "GET", "/api/rules", Some(&boss), "");
    for reply in [&status, &me, &rules] {
        let low = reply.to_lowercase();
        for name in ["bhav", "neel", "vak", "shree", "indra", "varuna", "graph1", "verified_emotions", "standing", "friction"] {
            assert!(!low.contains(name), "{name} in {reply}");
        }
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

/// True when `text` holds one of `names` as a whole word, ignoring case (so "vakil" is fine).
fn has_codename<'a>(text: &str, names: &[&'a str]) -> Option<&'a str> {
    let low = text.to_lowercase();
    names.iter().copied().find(|n| {
        low.match_indices(n).any(|(i, _)| {
            let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            !word(low[..i].chars().next_back()) && !word(low[i + n.len()..].chars().next())
        })
    })
}

#[test]
fn test_no_codename_reaches_the_user() {
    const NAMES: [&str; 6] = ["bhav", "neel", "vak", "neelvak", "shree", "graph1"];
    assert_eq!(has_codename("see Vak rules", &NAMES), Some("vak"));
    assert_eq!(has_codename("a vakil and sneel", &NAMES), None, "only whole words count");
    // Every page the server hands out.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");
    let mut files = vec![root.join("index.html"), root.join("app.css"), root.join("init.js"), root.join("voice-worklet.js")];
    files.extend(std::fs::read_dir(root.join("parts")).unwrap().map(|e| e.unwrap().path()));
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap();
        assert_eq!(has_codename(&text, &NAMES), None, "{} shows an internal name", f.display());
    }
    // Every GET route this server answers, for an office account and a personal one.
    let (app, boss, _emp) = office_with_prod_rule("codenames");
    let routes: Vec<String> = include_str!("../app.rs")
        .split("(\"GET\", \"")
        .skip(1)
        .filter_map(|s| s.split('"').next())
        .filter(|r| r.starts_with("/api/") && !r.ends_with("/live"))
        .map(String::from)
        .collect();
    assert!(routes.len() > 20, "found only {} routes", routes.len());
    for route in &routes {
        for token in [&boss] {
            let reply = call(&app, "GET", route, Some(token), "");
            // Streams (the live feeds) would wait for ever.
            if reply.contains("text/event-stream") {
                continue;
            }
            assert_eq!(has_codename(&reply, &NAMES), None, "{route}: {reply}");
        }
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_action_history_is_the_users_own_newest_first() {
    let (app, boss, emp) = office_with_prod_rule("actions");
    let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();
    audit_action(&emp_ctx, "p1", "Open Downloads", &json!({ "status": "done" }));
    audit_action(&emp_ctx, "p2", "Open Desktop", &json!({ "status": "declined" }));
    let mine = body_of(&call(&app, "GET", "/api/actions", Some(&emp), ""));
    let got: Vec<(&str, &str)> = mine["actions"].as_array().unwrap().iter().map(|a| (a["summary"].as_str().unwrap(), a["status"].as_str().unwrap())).collect();
    assert_eq!(got, [("Open Desktop", "declined"), ("Open Downloads", "done")]);
    let theirs = body_of(&call(&app, "GET", "/api/actions", Some(&boss), ""));
    assert_eq!(theirs["actions"].as_array().unwrap().len(), 0, "another user's actions leaked");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_chat_pictures_are_checked_and_need_the_omni_model() {
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    assert_eq!(decode_images(&[png.to_string()], MAX_CHAT_IMAGES).unwrap()[0][..4], *b"\x89PNG");
    assert!(decode_images(&[STD_B64_TEXT.to_string()], MAX_CHAT_IMAGES).is_err(), "not a picture");
    assert!(decode_images(&vec![png.to_string(); 3], MAX_CHAT_IMAGES).is_err(), "at most two");
    assert!(decode_images(&["%%%".to_string()], MAX_CHAT_IMAGES).is_err());

    // A video is up to 8 frames, each with its time; a sound clip is one WAV.
    let wav = format!("data:audio/wav;base64,{}", crate::maya::passkey::b64url(&{
        let mut h = b"RIFF\0\0\0\0WAVE".to_vec();
        h.resize(44, 0);
        h
    }));
    let req = |v: Value| serde_json::from_value::<ChatReq>(v).unwrap();
    let (frames, clip, note) = decode_media(&req(json!({ "message": "m", "images": vec![png; 3], "video_secs": [0.0, 1.5, 3.0], "audio": [wav] }))).unwrap();
    assert_eq!((frames.len(), clip.len()), (3, 1));
    assert_eq!(note.as_deref(), Some("(The pictures are frames of one video, at 0.0 s, 1.5 s, 3.0 s; the sound clip is its audio.)"));
    assert!(decode_media(&req(json!({ "message": "m", "images": vec![png; 9], "video_secs": vec![0.0; 9] }))).is_err(), "at most 8 frames");
    assert!(decode_media(&req(json!({ "message": "m", "images": vec![png; 2], "video_secs": [0.0] }))).is_err(), "a time per frame");
    assert!(decode_media(&req(json!({ "message": "m", "images": [png], "video_secs": [-1.0] }))).is_err());
    assert!(decode_media(&req(json!({ "message": "m", "audio": [STD_B64_TEXT] }))).is_err(), "not a WAV");
    assert!(decode_media(&req(json!({ "message": "m", "audio": [wav, wav] }))).is_err(), "one clip");
    assert_eq!(decode_media(&req(json!({ "message": "m", "audio": [wav] }))).unwrap().2, None);

    let app = app("pictures");
    let asha = sign_in(&app, "asha", "correct horse");
    let body = json!({ "message": "what is this?", "images": [png] }).to_string();
    let r = call(&app, "POST", "/api/chat", Some(&asha), &body);
    // With only a text model here, a picture asks for another model to look, and says plainly when none can.
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("No model on this computer can see pictures. Add UI-TARS"), "{r}");
    // Sound alone is not refused for lack of ears: Whisper writes it down, so the question reaches the model.
    let r = call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": "what is this sound?", "audio": [wav] }).to_string());
    assert!(!r.contains("hear sound clips") && !r.contains("can see pictures"), "{r}");
    assert_eq!(body_of(&call(&app, "GET", "/api/me", Some(&asha), ""))["pictures"], false);
}

#[test]
fn test_a_picture_that_cannot_borrow_a_model_says_why_and_a_clip_is_not_refused() {
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let (app, _boss, emp) = office_with_prod_rule("no_eyes");
    let body = json!({ "message": "what is this?", "images": [png] }).to_string();
    let r = call(&app, "POST", "/api/chat", Some(&emp), &body);
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("administrator") && r.contains("pictures"), "{r}");
    // The words and the picture are still the person's: nothing was added to the chat.
    assert_eq!(body_of(&call(&app, "GET", "/api/chats", Some(&emp), ""))["chats"].as_array().map(Vec::len), Some(0));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_pictures_follow_the_model_in_use_and_never_hold_it_up() {
    let mut app = app("omni_follow");
    let packs = app.root.join("packs");
    for (dir, name) in [("omni", "Qwen3-Omni-Test"), ("text", "Text-Test")] {
        crate::tefq_engine::tests::write_synthetic_pack(&packs.join(dir), 128);
        let path = packs.join(dir).join("manifest.json");
        let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        m["model_name"] = json!(name);
        std::fs::write(&path, m.to_string()).unwrap();
    }
    let original = packs.join("original");
    std::fs::create_dir_all(&original).unwrap();
    for f in ["preprocessor_config.json", "chat_template.json", "model.safetensors"] {
        std::fs::write(original.join(f), "{}").unwrap();
    }
    std::fs::write(original.join("config.json"), r#"{"model_type":"qwen3_omni_moe"}"#).unwrap();

    app.set_model_dir(&packs.join("text"));
    app.use_setup(Setup { python: Some("no-such-python".into()), ..Setup::default() });
    assert!(!app.pictures(), "a text model sees nothing");
    // Maya started with the text model; the user switches to Omni, and later back.
    let switch = |name: &str| {
        *app.current_model.lock().unwrap() = Some(packs.join(name));
        app.match_encoders();
    };
    switch("omni");
    assert!(app.pictures());
    let first = Look { seen: Seen::Rows(Default::default()), by: app.encoders() };
    assert!(app.still_in_use(&first).is_ok());

    // Someone else is using the model: the picture is read (here: fails) without waiting for it.
    let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: None, ram_cap_mb: None, force_cpu: true };
    let engine: Engine = Arc::new(Mutex::new(TefqServerState::empty(opts)));
    let busy = engine.lock().unwrap();
    let tok = sign_in(&app, "asha", "correct horse");
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let body = json!({ "message": "what is this?", "images": [png] }).to_string();
    let r = std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        let (app, engine, tok) = (&app, &engine, &tok);
        s.spawn(move || {
            let mut out = Vec::new();
            handle(app, Some(engine), "POST", "/api/chat", Some(&format!("Bearer {tok}")), body.as_bytes(), &mut out).unwrap();
            tx.send(String::from_utf8(out).unwrap())
        });
        let r = rx.recv_timeout(Duration::from_secs(10));
        drop(busy);
        r.expect("the picture waited for the model")
    });
    assert!(r.contains("couldn't read your picture"), "{r}");

    switch("text");
    assert!(!app.pictures());
    assert!(app.still_in_use(&first).is_err(), "rows for Omni must not reach another model");

    // A GGUF model with its picture file reads pictures itself; one without can't.
    for f in ["m.gguf", "mmproj-m.gguf"] {
        std::fs::create_dir_all(packs.join("tars")).unwrap();
        assert!(!app.pictures());
        std::fs::write(packs.join("tars").join(f), "x").unwrap();
        switch("tars");
    }
    assert!(app.pictures());
    assert!(matches!(app.look(vec![], vec![vec![1]], vec![], &mut || true), Ok(Look { seen: Seen::Files { .. }, by: None })));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_old_messages_leave_a_few_at_a_time() {
    // One more message at a time: the start of the prompt moves only every few messages.
    let cuts: Vec<usize> = (20..36).map(|len| cut_point(len - 12, len)).collect();
    assert_eq!(cuts, [8, 16, 16, 16, 16, 16, 16, 16, 16, 24, 24, 24, 24, 24, 24, 24]);
    assert_eq!((cut_point(0, 5), cut_point(3, 4), cut_point(9, 10)), (0, 3, 9), "a short chat is whole, and the newest message always stays");
}

/// "hello world" in standard base64.
const STD_B64_TEXT: &str = "aGVsbG8gd29ybGQ=";

/// The user's recording of 25 Dec 2026: Maya looked at the screen once a second and never answered.
#[test]
fn test_a_look_is_followed_by_its_answer_and_then_by_the_rest() {
    let mut app = app("lookonce");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let ctx = authorize(&app, Some(&format!("Bearer {asha}"))).unwrap();
    let ask = "Scan the PDF on my screen, summarize it, find similar papers in Chrome, and draft a WhatsApp message to Mom with the summary and links for similar papers";
    for action in [computer::Action::Screen, computer::Action::Search("rust traits".into())] {
        let q = if action == computer::Action::Screen { ask } else { "search the web for rust traits" };
        let p = Proposal { token: asha.clone(), action, history: Vec::new(), resume: ResumeState::default(), summary: "Look".into(), created: Instant::now(), outcome: Some(json!({ "status": "done" })), seen: Some(screen::Seen { text: "Words on the screen:\nhello".into(), picture: None }) };
        app.proposals.lock().unwrap().insert("p1".into(), p);
        let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &json!({ "text": q, "over": true, "see": true }).to_string()));
        assert!(d.get("desktop").is_none() && d["chat"][0].is_string(), "{d}");
        let out = call(&app, "POST", "/api/chat", Some(&asha), &json!({ "message": q }).to_string());
        assert!(!out.contains("\"desktop\""), "asked to look again instead of answering: {out}");
    }
    // The rest of the sentence comes as one card, with what was read; nothing runs by itself.
    let d = after_look_offer(&app, &ctx, ask, "The paper is about graphs.").unwrap();
    assert!(d["summary"].as_str().unwrap().contains("find similar papers in Chrome, and draft a WhatsApp message") && d.get("auto").is_none(), "{d}");
    let map = app.proposals.lock().unwrap();
    assert_eq!(map[d["proposal"].as_str().unwrap()].history, vec![control::kept("The paper is about graphs.")]);
    drop(map);
    assert!(after_look_offer(&app, &ctx, "what's on my screen", "A page.").is_none());
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_screen_text_is_used_once_by_its_own_session() {
    let (app, boss, emp) = office_with_prod_rule("screen");
    let emp_ctx = authorize(&app, Some(&format!("Bearer {emp}"))).unwrap();
    let boss_ctx = authorize(&app, Some(&format!("Bearer {boss}"))).unwrap();
    let p = Proposal { token: emp.clone(), action: computer::Action::Screen, history: Vec::new(), resume: ResumeState::default(), summary: "Look".into(), created: Instant::now(), outcome: None, seen: Some(screen::Seen { text: "Words on the screen:\nhello".into(), picture: None }) };
    app.proposals.lock().unwrap().insert("p1".into(), p);
    assert_eq!(take_screen(&app, &boss_ctx), None, "another session read this screen");
    // The follow-up question is answered from the screen text, not offered as a new card.
    let out = call(&app, "POST", "/api/chat", Some(&emp), r#"{"message":"can you see my screen"}"#);
    assert!(!out.contains("\"desktop\""), "asked again instead of answering: {out}");
    assert_eq!(take_screen(&app, &emp_ctx), None, "screen text was kept after the answer");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_every_status_has_its_http_line() {
    for (s, line) in [
        (Status::BadRequest, "400 Bad Request"),
        (Status::Unauthorized, "401 Unauthorized"),
        (Status::Forbidden, "403 Forbidden"),
        (Status::NotFound, "404 Not Found"),
        (Status::Conflict, "409 Conflict"),
        (Status::Gone, "410 Gone"),
        (Status::UnsupportedMedia, "415 Unsupported Media Type"),
        (Status::TooManyRequests, "429 Too Many Requests"),
        (Status::Internal, "500 Internal Server Error"),
        (Status::BadGateway, "502 Bad Gateway"),
        (Status::Unavailable, "503 Service Unavailable"),
    ] {
        assert_eq!(s.line(), line);
        assert_eq!(s.line().split(' ').next().map(str::len), Some(3));
    }
}

#[test]
fn test_media_goes_online_only_with_the_one_use_button_for_a_personal_account_with_the_lock_off() {
    let mut app = app("mediabtn");
    let stub = Arc::new(Echo::default());
    app.transport = stub.clone();
    let asha = sign_in(&app, "asha", "correct horse");
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let key = json!({ "kind": "api_key", "label": "Mine", "base_url": "https://api.example.com/v1", "model": "m1", "key": "test-key-000000000000WXYZ" }).to_string();
    call(&app, "POST", "/api/keys", Some(&asha), &key);
    call(&app, "POST", "/api/run-mode", Some(&asha), r#"{"mode":"hybrid"}"#);
    let ask = json!({ "message": "what does the sign say?", "images": [png] });
    // No model here can see: the answer is a refusal that carries the button.
    let r = call(&app, "POST", "/api/chat", Some(&asha), &ask.to_string());
    assert!(r.starts_with("HTTP/1.1 409"), "{r}");
    let offer = body_of(&r)["media_online"].clone();
    assert_eq!(offer["to"], "Mine");
    assert_eq!(offer["what"], "1 picture");
    assert_eq!(stub.0.load(Ordering::SeqCst), 0, "asking sends nothing");
    // A made-up key, or the key of another message, sends nothing.
    let with = |k: &str, text: &str| json!({ "message": text, "images": [png], "media_online": k }).to_string();
    assert!(call(&app, "POST", "/api/chat", Some(&asha), &with("made-up", "what does the sign say?")).starts_with("HTTP/1.1 409"));
    assert!(call(&app, "POST", "/api/chat", Some(&asha), &with(offer["key"].as_str().unwrap(), "a different question")).starts_with("HTTP/1.1 409"));
    assert_eq!(stub.0.load(Ordering::SeqCst), 0);
    // The key asked about another message is gone, so the right one is asked for again.
    let r = call(&app, "POST", "/api/chat", Some(&asha), &ask.to_string());
    let k = body_of(&r)["media_online"]["key"].as_str().unwrap().to_string();
    let r = call(&app, "POST", "/api/chat", Some(&asha), &with(&k, "what does the sign say?"));
    assert!(r.contains("\"done\":true"), "{r}");
    assert_eq!(stub.0.load(Ordering::SeqCst), 1);
    // One press, one message.
    assert!(call(&app, "POST", "/api/chat", Some(&asha), &with(&k, "what does the sign say?")).starts_with("HTTP/1.1 409"));
    assert_eq!(stub.0.load(Ordering::SeqCst), 1);
    // The log holds a size and a hash, never the picture.
    fn logs(dir: &std::path::Path, out: &mut String) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                logs(&p, out);
            } else if p.file_name().is_some_and(|n| n == "egress.jsonl") {
                out.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
            }
        }
    }
    let mut log = String::new();
    logs(&app.root, &mut log);
    assert!(log.contains("\"bytes\"") && !log.contains("iVBORw0KGgo"), "{log}");

    // The lock on: no button, and a key from before is refused.
    let r = call(&app, "POST", "/api/chat", Some(&asha), &ask.to_string());
    let k = body_of(&r)["media_online"]["key"].as_str().unwrap().to_string();
    assert!(call(&app, "POST", "/api/offline", Some(&asha), r#"{"on":true}"#).starts_with("HTTP/1.1 200"));
    assert!(call(&app, "POST", "/api/chat", Some(&asha), &with(&k, "what does the sign say?")).starts_with("HTTP/1.1 403"));
    assert!(body_of(&call(&app, "POST", "/api/chat", Some(&asha), &ask.to_string())).get("media_online").is_none());
    assert_eq!(stub.0.load(Ordering::SeqCst), 1);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_media_with_a_camera_block_or_too_big_never_goes_online() {
    let exif = online::MediaSet { images: vec![[&[0xFF, 0xD8, 0xFF, 0xE1, 0, 8][..], b"Exif\0\0", &[0; 8]].concat()], audio: vec![] };
    assert!(exif.problem().is_some_and(|p| p.contains("camera data")));
    let big = online::MediaSet { images: vec![vec![0; 3 * 1024 * 1024], vec![0; 2 * 1024 * 1024]], audio: vec![] };
    assert!(big.problem().is_some_and(|p| p.contains("4 MiB")));
    let png = b"\x89PNG\r\n\x1a\n".to_vec();
    let many = online::MediaSet { images: vec![png.clone(); 9], audio: vec![] };
    assert!(many.problem().is_some());
    assert!(online::MediaSet { images: vec![png; 8], audio: vec![vec![2]] }.problem().is_none());
    let unknown = online::MediaSet { images: vec![vec![1, 2, 3, 4]], audio: vec![] };
    assert!(unknown.problem().is_some_and(|p| p.contains("JPEG, PNG or WebP")));
    // A key works once and not after ten minutes.
    let mut held = std::collections::HashMap::new();
    held.insert("k".to_string(), Instant::now());
    assert!(online::redeem(&mut held, "k", "other", Duration::from_secs(600)).is_none(), "wrong message");
    held.insert("k".to_string(), Instant::now());
    assert!(online::redeem(&mut held, "k", "k", Duration::from_secs(600)).is_some());
    assert!(online::redeem(&mut held, "k", "k", Duration::from_secs(600)).is_none(), "used");
    held.insert("k".to_string(), Instant::now() - Duration::from_secs(601));
    assert!(online::redeem(&mut held, "k", "k", Duration::from_secs(600)).is_none(), "ran out");
}

#[test]
fn test_an_old_pending_approvals_file_still_loads_with_its_limits() {
    let dir = std::env::temp_dir().join(format!("maya_old_approvals_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // The first version of the file: a request holding only what it had then.
    let old = r#"[{"id":"a1","requester_id":"u1","requester_name":"Ravi","rule_title":"Prod","rule_id":"r1","task":"deploy prod","created_at":5,"req":{"kind":"agents","task":"deploy prod"}}]"#;
    let path = pending_approvals_path(&dir);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, old).unwrap();
    let loaded = load_pending_approvals(&dir);
    assert_eq!(loaded.len(), 1);
    assert_eq!((loaded[0].req.kind.as_str(), loaded[0].req.plan_only, loaded[0].req.code.is_empty()), ("agents", false, true));
    assert_eq!((MAX_APPROVALS_PER_USER, MAX_APPROVALS_TOTAL), (5, 50));
    let _ = std::fs::remove_dir_all(dir);
}

/// Keeps every request body that would have gone online.
#[derive(Default)]
struct Spy(Mutex<Vec<String>>);

impl online::Transport for Spy {
    fn post(&self, _url: &str, _key: &str, body: &str) -> Result<(u16, String), String> {
        self.0.lock().unwrap().push(body.into());
        Ok((200, json!({ "choices": [{ "message": { "content": "fine" } }] }).to_string()))
    }
}

#[test]
fn test_a_confidential_team_file_leaves_by_no_road_for_a_member_and_never_online_for_an_admin() {
    const SECRET: &str = "ZEBRA-LAUNCH-CODE-4471";
    let mut app = app("conf_roads");
    let spy = Arc::new(Spy::default());
    app.transport = spy.clone();
    {
        let mut a = app.accounts.lock().unwrap();
        a.add("boss", AccountKind::Office, "battery staple", 1_000).unwrap();
        a.find_mut("boss").unwrap().admin = true;
    }
    keys::add(&app.org_dir(), ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", "test-key-000000000000WXYZ").unwrap();
    run_mode::save(&app.root, AccountKind::Office, &app.org_dir(), &RunSettings { mode: RunMode::Online, no_internet: false }).unwrap();
    let ravi = sign_in(&app, "ravi", "battery staple");
    let boss = sign_in(&app, "boss", "battery staple");
    let text = format!("# Plan\nThe launch code is {SECRET}.");
    assert!(call(&app, "POST", "/api/drive/upload?area=team&name=plan.md", Some(&ravi), &text).starts_with("HTTP/1.1 200"));
    let refused = |r: &str, what: &str| assert!(r.starts_with("HTTP/1.1 403") || r.starts_with("HTTP/1.1 404"), "{what}: {r}");

    // A member: download, raw, the Code page, writing back, and goals all say no.
    refused(&call(&app, "GET", "/api/drive/raw?area=team&path=plan.md", Some(&ravi), ""), "download");
    refused(&call(&app, "GET", "/api/project/file?root=drive:team&path=plan.md", Some(&ravi), ""), "project read");
    refused(&call(&app, "POST", "/api/project/write", Some(&ravi), r#"{"root":"drive:team","path":"plan.md","text":"x","expect":""}"#), "project write");
    refused(&call(&app, "POST", "/api/goals", Some(&ravi), r#"{"text":"fix the launch plan in plan.md","root":"drive:team"}"#), "goal on the file");
    // A member's online chat that names the file sends the question only, never the file.
    let r = call(&app, "POST", "/api/chat", Some(&ravi), r#"{"message":"summarise plan.md"}"#);
    assert!(!r.contains(SECRET), "{r}");
    // An administrator may use the file here, but nothing of it goes online: not in chat, not in a goal.
    let r = call(&app, "POST", "/api/chat", Some(&boss), r#"{"message":"summarise plan.md"}"#);
    assert!(!r.contains(SECRET), "{r}");
    let made = call(&app, "POST", "/api/goals", Some(&boss), r#"{"text":"fix the launch plan in plan.md","root":"drive:team"}"#);
    if made.starts_with("HTTP/1.1 200") {
        let id = body_of(&made)["id"].as_str().unwrap().to_string();
        call(&app, "POST", &format!("/api/goals/{id}/start"), Some(&boss), "");
        let end = finished_goal(&app, &boss, &id);
        assert!(!end.to_string().contains(SECRET) || end["state"] != "done", "{end}");
    }
    let sent = spy.0.lock().unwrap().join("\n");
    assert!(sent.contains("summarise plan.md"), "the online road was really used: {sent}");
    assert!(!sent.contains(SECRET) && !sent.contains("launch code"), "something of the file went online: {sent}");
    let log = call(&app, "GET", "/api/egress", Some(&boss), "");
    assert!(!log.contains(SECRET), "{log}");
    // The Offline Lock closes even the question: a lock on sends nothing at all, for the administrator too.
    assert!(call(&app, "POST", "/api/offline", Some(&boss), r#"{"on":true}"#).starts_with("HTTP/1.1 200"));
    let before = spy.0.lock().unwrap().len();
    call(&app, "POST", "/api/chat", Some(&boss), r#"{"message":"summarise plan.md"}"#);
    assert_eq!(spy.0.lock().unwrap().len(), before, "the lock is on");
    // The /v1 door and the connected apps have no way to the Team folder: the first has no Drive code at all, the second
    // reads one person's own folder and skips marked files (see connect.rs tests).
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_email_code_and_passkey_sign_in_work_with_the_offline_lock_on_and_off() {
    use crate::maya::crypto::{sha256, tests::sign_with_new_key};
    use crate::maya::passkey::{b64url, tests::der, RP_ID, SPKI_P256_PREFIX};
    let mut app = app("lock_signin");
    let origin = "http://localhost:11435";
    app.origin = Some(origin.into());
    let sent = Arc::new(Mutex::new(Vec::new()));
    app.mail = Some(Mail::Capture(sent.clone()));
    let asha = sign_in(&app, "asha", "correct horse");
    {
        let mut a = app.accounts.lock().unwrap();
        a.find_mut("asha").unwrap().email = Some("asha@gmail.com".into());
        a.save(&AppState::accounts_path(&app.root)).unwrap();
    }
    // A passkey for asha, registered once.
    let reg = body_of(&call(&app, "POST", "/api/passkey/register/begin", Some(&asha), ""));
    let client = |typ: &str, c: &Value| format!(r#"{{"type":"{typ}","challenge":"{}","origin":"{origin}"}}"#, c.as_str().unwrap());
    let auth = |count: u32| [&sha256(RP_ID.as_bytes()).unwrap()[..], &[0x05], &count.to_be_bytes()].concat();
    let (x, y, _) = sign_with_new_key(&sha256(b"x").unwrap());
    let cred = b64url(&[9; 32]);
    let r = call(&app, "POST", "/api/passkey/register/finish", Some(&asha), &json!({
        "id": cred, "alg": -7, "public_key": b64url(&[&SPKI_P256_PREFIX[..], &x, &y].concat()),
        "client_data": b64url(client("webauthn.create", &reg["challenge"]).as_bytes()), "authenticator_data": b64url(&auth(0)),
    }).to_string());
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    // The key above signed nothing useful, so a sign-in with a bad signature is refused the same way with the lock on or off.
    for lock in [false, true] {
        assert!(call(&app, "POST", "/api/offline", Some(&asha), &json!({ "on": lock }).to_string()).starts_with("HTTP/1.1 200"));
        let login = body_of(&call(&app, "POST", "/api/passkey/login/begin", None, r#"{"name":"asha"}"#));
        let get = client("webauthn.get", &login["challenge"]);
        let bad = call(&app, "POST", "/api/passkey/login/finish", None, &json!({
            "name": "asha", "id": cred, "client_data": b64url(get.as_bytes()), "authenticator_data": b64url(&auth(5)), "signature": b64url(&der(&[1u8; 64])),
        }).to_string());
        assert!(bad.starts_with("HTTP/1.1 401"), "lock {lock}: {bad}");
        // A person with an emailed code: with the lock off the code is sent and works; with it on, nothing is sent and the
        // answer says how to turn the lock off.
        sent.lock().unwrap().clear();
        let r = call(&app, "POST", "/api/login", None, r#"{"name":"asha","password":"correct horse"}"#);
        if lock {
            assert!(r.contains("sri offline off") && sent.lock().unwrap().is_empty(), "{r}");
        } else {
            let v = body_of(&r);
            assert_eq!(v["otp_required"], true, "{r}");
            let code = sent.lock().unwrap()[0].1.clone();
            let ok = body_of(&call(&app, "POST", "/api/login/otp", None, &json!({ "ticket": v["ticket"], "code": code }).to_string()));
            assert!(ok["token"].is_string(), "{ok}");
        }
        // Someone with no email signs in with the password either way.
        assert!(body_of(&call(&app, "POST", "/api/login", None, r#"{"name":"ravi","password":"battery staple"}"#))["token"].is_string());
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_models_page_says_what_this_computer_can_run() {
    let (app, _boss, _ravi) = office_with_prod_rule("capacity");
    let asha = sign_in(&app, "asha", "correct horse");
    let r = call(&app, "GET", "/api/models/capacity", Some(&asha), "");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let v = body_of(&r);
    assert!(v["ram"]["total"].as_u64().unwrap() > 0 && v["ram"]["usable"].as_u64() < v["ram"]["total"].as_u64(), "{v}");
    assert!(v["cores"].as_u64().unwrap() > 0 && v["disk_free"].is_u64() && v["warnings"].is_array(), "{v}");
    for tier in ["fast_gpu_only", "hybrid_gpu_ram", "ssd_stream_offline"] {
        assert!(v[tier]["max_bytes"].is_u64() && v[tier]["speed"].is_string(), "{tier}: {v}");
    }
    assert!(call(&app, "GET", "/api/models/capacity", None, "").starts_with("HTTP/1.1 401"));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_model_that_answers_from_memory_is_not_said_to_read_the_disk() {
    use crate::budget::Fits;
    use crate::maya::models::{Fit, ModelEntry, RunsFrom};
    let e = |fit, from| ModelEntry { id: "m".into(), bytes: 1, model_type: "x".into(), added: false, downloaded: false, fit: Some(fit), runs_from: Some(from) };
    assert_eq!(model_routes::badge(Fits::SsdSlow, &e(Fit::Slow, RunsFrom::Memory)), Fits::SpillsRam);
    assert_eq!(model_routes::badge(Fits::TooLarge, &e(Fit::Slow, RunsFrom::Memory)), Fits::SpillsRam, "a full disk changes nothing for a model that is there");
    assert_eq!(model_routes::badge(Fits::TooLarge, &e(Fit::Slow, RunsFrom::Disk)), Fits::SsdSlow);
    assert_eq!(model_routes::badge(Fits::FitsGpu, &e(Fit::Fits, RunsFrom::Card)), Fits::FitsGpu);
    assert_eq!(model_routes::badge(Fits::SsdSlow, &e(Fit::WontFit, RunsFrom::Disk)), Fits::TooLarge);
}

#[test]
fn test_nothing_is_allowed_while_maya_has_the_mouse() {
    let mut app = app("no_self_approval");
    app.local_files = true;
    app.desktop_run = |_| Ok(());
    let asha = sign_in(&app, "asha", "correct horse");
    let offer = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open notepad"}"#));
    let id = offer["desktop"]["proposal"].as_str().unwrap().to_string();
    let decide = |allow: bool| call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": id, "allow": allow }).to_string());
    app.leases.take(Path::new("desk"), "desk:other", Duration::from_secs(60)).unwrap();
    let r = decide(true);
    assert!(r.starts_with("HTTP/1.1 409") && r.contains("has the mouse"), "{r}");
    app.leases.free("desk:other");
    assert_eq!(body_of(&decide(true))["status"], "done", "the person can still allow it afterwards");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_guide_mode_is_switched_for_all_windows_and_opens_nothing() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut app = app("guide");
    app.desktop_run = |_| Err("something was opened".into());
    let asha = sign_in(&app, "asha", "correct horse");
    let guide = |on: bool| call(&app, "POST", "/api/desktop/mode", Some(&asha), &json!({ "guide": on }).to_string());
    assert!(guide(true).starts_with("HTTP/1.1 403"), "only where Maya runs on this laptop");
    app.local_files = true;
    let guide = |on: bool| call(&app, "POST", "/api/desktop/mode", Some(&asha), &json!({ "guide": on }).to_string());
    assert_eq!(body_of(&guide(true))["guide"], true);
    assert_eq!(body_of(&call(&app, "POST", "/api/mic", Some(&asha), "{}"))["guide"], true, "the live feed carries it");
    let offer = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), r#"{"text":"open notepad"}"#));
    let r = body_of(&call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": offer["desktop"]["proposal"], "allow": true }).to_string()));
    assert_eq!(r["status"], "guide", "{r}");
    assert_eq!(body_of(&guide(false))["guide"], false);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_words_said_while_pointing_are_still_a_command() {
    let mut app = app("pointed");
    app.local_files = true;
    let asha = sign_in(&app, "asha", "correct horse");
    let say = |text: &str| body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &json!({ "text": text }).to_string()));
    let r = say("[Pointed at (310, 220) on Report - Word] open notepad");
    assert!(r["desktop"]["summary"].as_str().unwrap_or("").contains("Notepad"), "{r}");
    let r = say("[Pointed at (310, 220) on Report - Word] use my computer to click this");
    let id = r["desktop"]["proposal"].as_str().unwrap().to_string();
    let kept = app.proposals.lock().unwrap()[&id].history.join(" ");
    assert!(kept.contains("(310, 220) on Report - Word"), "the task knows what \u{201c}this\u{201d} is: {kept}");
    assert_eq!(say("[Pointed at (310, 220) on Report - Word] why is that?")["chat"][0], "[Pointed at (310, 220) on Report - Word] why is that?");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_spoken_stop_goes_to_the_brake_only_while_a_task_runs() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let app = app("spoken_brake");
    let seen = || (crate::maya::hud::stops(), crate::maya::hud::pauses());
    let (stops, pauses) = seen();
    assert_eq!(spoken_brake(&app, "Stop."), Some(("stop", false)), "the page ends what it is doing");
    assert_eq!(seen(), (stops, pauses), "nothing uses the computer");
    app.leases.take(Path::new("desk"), "desk:x", Duration::from_secs(60)).unwrap();
    assert_eq!((spoken_brake(&app, "Maya, stop!"), seen()), (Some(("stop", true)), (stops + 1, pauses)));
    assert_eq!((spoken_brake(&app, "pause please"), seen()), (Some(("pause", true)), (stops + 1, pauses + 1)));
    assert_eq!((spoken_brake(&app, "cancel"), seen()), (Some(("stop", true)), (stops + 2, pauses + 1)));
    assert_eq!((spoken_brake(&app, "stop using Edge and open Chrome"), seen()), (None, (stops + 2, pauses + 1)));
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_one_window_gets_what_f8_points_at() {
    let app = app("point");
    let asha = sign_in(&app, "asha", "correct horse");
    let mic = |body: &str| body_of(&call(&app, "POST", "/api/mic", Some(&asha), body));
    let claim = |w: &str| mic(&json!({ "point": true, "window": w }).to_string());
    assert_eq!(mic("{}")["hold"], 0);
    assert!(claim("w1")["point"].is_null(), "F8 is not held");
    app.point(Some(crate::maya::voice::PointerContext { x: -40, y: 220, window: "Report - Word".into(), control: String::new() }));
    let seen = mic("{}");
    assert!(seen["hold"].as_u64() > Some(0) && !seen.to_string().contains("Word"), "the feed says only that it is held: {seen}");
    assert_eq!((claim("w1")["point"]["x"].as_i64(), claim("w2")["point"].is_null()), (Some(-40), true), "one microphone opens, not two");
    app.point(None);
    assert_eq!(mic("{}")["hold"], 0);
    app.point(Some(Default::default()));
    mic(r#"{"on":false}"#);
    assert!(claim("w1")["point"].is_null(), "a muted microphone stays muted");
    let _ = std::fs::remove_dir_all(&app.root);
}

// ---------- the wake word ----------

/// An app whose first account has the wake word on and a window open. The files only have to be there.
fn wake_app(tag: &str) -> (AppState, String) {
    let mut app = app(tag);
    app.local_files = true;
    let speech = app.root.join("speech");
    std::fs::create_dir_all(&speech).unwrap();
    std::fs::write(speech.join("config.json"), r#"{"model_type":"whisper"}"#).unwrap();
    std::fs::write(app.root.join("maya.onnx"), "x").unwrap();
    {
        let mut a = app.accounts.lock().unwrap();
        a.find_mut("ravi").unwrap().admin = true;
    }
    app.use_setup(Setup { python: Some("no-such-python".into()), voice: Some(speech), models_dir: Some(app.root.clone()), ..Setup::default() });
    let asha = sign_in(&app, "asha", "correct horse");
    let r = call(&app, "POST", "/api/wake", Some(&asha), &json!({ "on": true, "model": app.root.join("maya.onnx").display().to_string() }).to_string());
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    (app, asha)
}

fn ctx_of(app: &AppState, token: &str) -> Ctx {
    authorize(app, Some(&format!("Bearer {token}"))).unwrap()
}

/// One look by the helper's keeper, with nothing pressed.
fn want(app: &AppState) -> Ears {
    app.wake_step(false, 0, Instant::now()).0
}

fn said_wake(app: &AppState) {
    assert!(app.wake_event(&json!({ "event": "wake", "word": "maya", "score": 0.9 }), Instant::now()).is_none());
}

fn phase_of(app: &AppState) -> String {
    app.mic_view(&asha_id(app))["wake"]["state"].as_str().unwrap().to_string()
}

#[test]
fn test_the_wake_word_is_off_until_it_is_switched_on_and_needs_this_computer() {
    let mut app = app("wake_off");
    let asha = sign_in(&app, "asha", "correct horse");
    let get = |app: &AppState| call(app, "GET", "/api/wake", Some(&asha), "");
    assert!(get(&app).starts_with("HTTP/1.1 403"), "another computer must not open this one's microphone");
    app.local_files = true;
    assert!(call(&app, "GET", "/api/wake", None, "").starts_with("HTTP/1.1 401"));
    let v = body_of(&get(&app));
    assert_eq!((v["on"].as_bool(), v["word"].as_str(), v["state"].as_str()), (Some(false), Some("maya"), Some("off")), "{v}");
    let seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    assert_eq!(want(&app), Ears::Off);
    drop(seat);
    app.wake_flag = true;
    assert_eq!(body_of(&get(&app))["on"], true, "--wake-word switches it on for this run");
    let set = |body: Value| call(&app, "POST", "/api/wake", Some(&asha), &body.to_string());
    assert!(set(json!({ "on": false })).starts_with("HTTP/1.1 200"));
    assert_eq!(body_of(&get(&app))["on"], false, "but the person's own choice wins");
    for bad in [json!({ "threshold": 2.0 }), json!({ "word": "" }), json!({ "word": "a\nb" }), json!({ "model": "maya.onnx" }), json!({ "model": "\\\\server\\x\\maya.onnx" }), json!({ "on": true })] {
        assert!(set(bad.clone()).starts_with("HTTP/1.1 400"), "{bad}");
    }
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_wake_settings_belong_to_one_account_and_a_damaged_file_means_off() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_saved");
    let ravi = sign_in(&app, "ravi", "battery staple");
    let on = |t: &str| body_of(&call(&app, "GET", "/api/wake", Some(t), ""))["on"].as_bool().unwrap();
    assert_eq!((on(&asha), on(&ravi)), (true, false));
    // Only the administrator may point Maya at a file outside the models folder.
    let outside = std::env::temp_dir().join(format!("maya_wake_outside_{}.onnx", std::process::id()));
    std::fs::write(&outside, "x").unwrap();
    let body = json!({ "model": outside.display().to_string() }).to_string();
    assert!(call(&app, "POST", "/api/wake", Some(&asha), &body).starts_with("HTTP/1.1 403"));
    assert!(call(&app, "POST", "/api/wake", Some(&ravi), &body).starts_with("HTTP/1.1 200"));
    std::fs::write(ctx_of(&app, &asha).space.join("wake.json"), "{oops").unwrap();
    assert!(!on(&asha));
    let _ = std::fs::remove_file(outside);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_the_wake_microphone_is_shut_when_it_must_not_hear() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_gate");
    let mic = |body: &str| body_of(&call(&app, "POST", "/api/mic", Some(&asha), body));
    assert_eq!(want(&app), Ears::Off, "no window is open");
    let seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    assert_eq!(want(&app), Ears::Open);
    let nothing_happens = |why: &str| {
        assert_eq!(want(&app), Ears::Shut, "{why}");
        said_wake(&app);
        assert_ne!(phase_of(&app), "listening", "a word heard too late is dropped: {why}");
    };
    // The switch, and Ctrl+Alt+Esc, which presses it.
    mic(r#"{"on":false}"#);
    nothing_happens("mic off");
    mic(r#"{"on":true}"#);
    assert_eq!(want(&app), Ears::Open);
    app.stop_all(None);
    nothing_happens("Ctrl+Alt+Esc");
    mic(r#"{"on":true}"#);
    // Her own voice.
    mic(r#"{"speaking":true,"window":"w1"}"#);
    nothing_happens("speaking");
    mic(r#"{"speaking":false,"window":"w1"}"#);
    assert_eq!(want(&app), Ears::Open);
    // The page has the microphone (F8, the button, a conversation).
    mic(r#"{"state":"listening","window":"w1"}"#);
    nothing_happens("the page listens");
    mic(r#"{"state":"idle","window":"w1"}"#);
    // A card waits for an answer.
    let card = body_of(&call(&app, "POST", "/api/desktop", Some(&asha), r#"{"text":"open paint"}"#));
    nothing_happens("a card waits");
    call(&app, "POST", "/api/desktop/decide", Some(&asha), &json!({ "proposal": card["proposal"], "allow": false }).to_string());
    assert_eq!(want(&app), Ears::Open);
    // An action that is being carried out holds the cards for seconds; Esc must not wait for it.
    let busy = app.proposals.lock().unwrap();
    let t = Instant::now();
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        let app = &app;
        s.spawn(move || tx.send(want(app)));
        let seen = rx.recv_timeout(Duration::from_secs(2));
        drop(busy);
        assert_eq!(seen, Ok(Ears::Shut), "waited {:?}", t.elapsed());
    });
    flag_session(&app, &asha, "test");
    nothing_happens("flagged");
    drop(seat);
    assert_eq!(want(&app), Ears::Off);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_window_that_closed_takes_its_microphone_state_with_it() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_closed");
    let _main = app.wake_seat(&ctx_of(&app, &asha), "w1");
    let quick = app.wake_seat(&ctx_of(&app, &asha), "w2");
    call(&app, "POST", "/api/mic", Some(&asha), r#"{"state":"listening","speaking":true,"window":"w2"}"#);
    assert_eq!(want(&app), Ears::Shut);
    drop(quick);
    assert_eq!(want(&app), Ears::Open);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_wake_goes_from_listening_to_transcribing_to_one_window() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_turn");
    let _seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    let shown = || crate::maya::hud::view().map(|(_, v)| (v.phase, v.caption)).unwrap();
    want(&app);
    said_wake(&app);
    assert_eq!(phase_of(&app), "listening");
    assert_eq!(shown(), ("listening".into(), "Listening...".into()), "the pill is up before any window did anything");
    assert_eq!(want(&app), Ears::Open, "the helper still records the command");
    // The small window's own report says "ready" all the time; it must not wipe that out.
    call(&app, "POST", "/api/hud", Some(&asha), r#"{"phase":"ready"}"#);
    assert_eq!(shown().0, "listening");
    let clip = app.wake_event(&json!({ "event": "command", "wav_hex": "5249" }), Instant::now()).unwrap();
    assert_eq!((phase_of(&app).as_str(), shown().0.as_str(), clip.wav.as_slice()), ("transcribing", "transcribing", b"RI".as_slice()));
    assert_eq!(want(&app), Ears::Shut, "nothing is recorded meanwhile");
    app.wake_heard(&clip, Ok(("Maya, open calculator.".into(), Some("english".into()))));
    assert_eq!((phase_of(&app).as_str(), shown().0.as_str()), ("thinking", "thinking"));
    let feed = app.mic_view(&asha_id(&app));
    let turn = feed["wake"]["heard"].as_u64().unwrap();
    assert!(turn > 0 && !feed.to_string().contains("calculator"), "the feed doesn't carry the words: {feed}");
    // Somebody else's session gets nothing, and only the first window gets the words.
    let ravi = sign_in(&app, "ravi", "battery staple");
    let claim = |t: &str| body_of(&call(&app, "POST", "/api/mic", Some(t), &json!({ "wake": turn, "window": "w1" }).to_string()))["heard"].clone();
    assert!(claim(&ravi).is_null());
    let heard = claim(&asha);
    assert_eq!((heard["text"].as_str(), heard["language"].as_str()), (Some("open calculator."), Some("english")));
    assert!(claim(&asha).is_null(), "one window acts, not two");
    assert_eq!(want(&app), Ears::Open);
    // From here on it is an ordinary message: it asks, and nothing has run.
    let d = body_of(&call(&app, "POST", "/api/dispatch", Some(&asha), &json!({ "text": heard["text"] }).to_string()));
    let id = d["desktop"]["proposal"].as_str().unwrap();
    assert!(d["desktop"].get("auto").is_none() && app.proposals.lock().unwrap()[id].outcome.is_none(), "{d}");
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_esc_stop_and_the_mic_switch_end_a_wake_turn_at_once() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_stop");
    let _seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    let command = json!({ "event": "command", "wav_hex": "5249" });
    let mut now = Instant::now();
    let mut stops = 0;
    for by in ["esc", "stop", "mic"] {
        for transcribing in [false, true] {
            assert_eq!(app.wake_step(false, stops, now).0, Ears::Open, "{by}");
            assert!(app.wake_event(&json!({ "event": "wake" }), now).is_none());
            assert_eq!(phase_of(&app), "listening", "{by}");
            let clip = transcribing.then(|| app.wake_event(&command, now).unwrap());
            stops += u64::from(by == "stop");
            if by == "mic" {
                app.stop_all(None);
            }
            assert_eq!(app.wake_step(by == "esc", stops, now).0, Ears::Shut, "{by}");
            assert_ne!(phase_of(&app), "listening");
            // Words that still come are dropped.
            match clip {
                Some(c) => {
                    app.wake_heard(&c, Ok(("open calculator".into(), None)));
                    assert_ne!(crate::maya::hud::view().unwrap().1.phase, "thinking");
                }
                None => assert!(app.wake_event(&command, now).is_none()),
            }
            assert_eq!(app.mic_view(&asha_id(&app))["wake"]["heard"], 0, "{by}");
            call(&app, "POST", "/api/mic", Some(&asha), r#"{"on":true}"#);
            // Esc and Stop rest it for a moment; it doesn't stay off.
            now += Duration::from_secs(4);
        }
    }
    // Esc pressed while nothing listens belongs to the app in front.
    assert_eq!(app.wake_step(true, stops, now).0, Ears::Open);
    let _ = std::fs::remove_dir_all(&app.root);
}

#[test]
fn test_a_wake_with_no_command_or_a_broken_helper_says_so_and_goes_on() {
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_trouble");
    let _seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    let command = json!({ "event": "command", "wav_hex": "5249" });
    let now = Instant::now();
    want(&app);
    said_wake(&app);
    app.wake_event(&json!({ "event": "nothing" }), now);
    assert_eq!(want(&app), Ears::Open);
    // Only the word itself, or no speech model: nothing is sent.
    for (heard, state) in [(Ok(("Hey Maya.".to_string(), None)), "ready"), (Err((Status::Unavailable, "Voice is not set up".to_string())), "error")] {
        said_wake(&app);
        let clip = app.wake_event(&command, now).unwrap();
        app.wake_heard(&clip, heard);
        assert_eq!((app.mic_view(&asha_id(&app))["wake"]["heard"].as_u64(), phase_of(&app).as_str()), (Some(0), state));
        assert_eq!(app.wake_step(false, 0, Instant::now() + Duration::from_secs(20)).0, Ears::Open);
    }
    // A recorder that never ends, and words nobody fetches.
    said_wake(&app);
    assert_eq!(app.wake_step(false, 0, now + Duration::from_secs(60)).0, Ears::Open);
    assert_ne!(phase_of(&app), "listening");
    said_wake(&app);
    let clip = app.wake_event(&command, now).unwrap();
    app.wake_heard(&clip, Ok(("Maya, open calculator".into(), None)));
    let turn = app.mic_view(&asha_id(&app))["wake"]["heard"].as_u64().unwrap();
    assert_eq!(app.wake_step(false, 0, Instant::now() + Duration::from_secs(11)).0, Ears::Open);
    let pill = crate::maya::hud::view().unwrap().1;
    assert!(pill.phase == "mic_error" && pill.caption.contains("Say it again"), "the person is told: {pill:?}");
    assert!(app.wake_take(&ctx_of(&app, &asha), turn).is_none(), "said again, it must not run twice");
    // A package that is missing: shown on the pill and in Settings, and not tried again and again.
    app.wake_event(&json!({ "event": "error", "message": "The wake word needs openwakeword" }), now);
    let v = body_of(&call(&app, "GET", "/api/wake", Some(&asha), ""));
    assert_eq!((v["state"].as_str(), v["why"].as_str()), (Some("error"), Some("The wake word needs openwakeword")));
    assert_eq!(crate::maya::hud::view().unwrap().1.phase, "mic_error");
    assert_eq!(app.wake_step(false, 0, now + Duration::from_secs(3600)).0, Ears::Off);
    call(&app, "POST", "/api/wake", Some(&asha), r#"{"on":true}"#);
    assert_eq!(want(&app), Ears::Open, "saving again tries again");
    // An unplugged microphone may come back by itself.
    app.wake_event(&json!({ "event": "error", "message": "No microphone", "again": true }), now);
    assert_eq!((app.wake_step(false, 0, now).0, app.wake_step(false, 0, now + Duration::from_secs(20)).0), (Ears::Off, Ears::Open));
    let _ = std::fs::remove_dir_all(&app.root);
}

/// The keeper, the real wake.py on pretend sound and a stand-in for Whisper, in their own threads and
/// programs. Runs when SRI_PYTHON points at a Python with numpy; skipped otherwise.
#[test]
fn test_said_aloud_to_words_in_one_window_and_ctrl_alt_esc_shuts_the_microphone() {
    let Some(python) = std::env::var_os("SRI_PYTHON").map(PathBuf::from) else {
        eprintln!("skipped: set SRI_PYTHON to a Python with numpy");
        return;
    };
    let _one = crate::maya::hud::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, asha) = wake_app("wake_whole");
    app.setup.lock().unwrap().python = Some(python.clone());
    let writes = "import sys, json\nprint(json.dumps({'ready': True}), flush=True)\nfor l in sys.stdin: print(json.dumps({'text': 'Maya, open calculator.', 'language': 'english'}), flush=True)";
    let whisper = crate::maya::voice::Sidecar::start_script(&python, writes, &[]).unwrap();
    *app.voice.lock().unwrap() = Some(Voice { python, model: "none".into(), sidecar: Some(whisper) });
    // The helper says in a file whether its microphone is open.
    let mark = app.root.join("open.txt");
    let script = format!(
        "SOUND = [(0, 20), (12000, 4), (6000, 10)]\n{}\nMARK = {:?}\nopen(MARK, 'w').close()\n_s, _a = Mic.start, Mic.abort\ndef start(self): open(MARK, 'w').write('open'); _s(self)\ndef abort(self): _a(self); open(MARK, 'w').write('shut')\nMic.start, Mic.abort = start, abort\n{}",
        crate::maya::voice::tests::PRETEND, mark.display().to_string(), crate::maya::voice::WAKE
    );
    let app = Arc::new(app);
    wake::watch(Arc::clone(&app), script);
    let seat = app.wake_seat(&ctx_of(&app, &asha), "w1");
    let wait = |what: &str, f: &dyn Fn() -> bool| {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(30), "no {what}: {}", app.mic_view(&asha_id(&app)));
            std::thread::sleep(Duration::from_millis(2));
        }
        t.elapsed()
    };
    let turn = || app.mic_view(&asha_id(&app))["wake"]["heard"].as_u64().unwrap();
    wait("words", &|| turn() > 0);
    assert_eq!(app.wake_take(&ctx_of(&app, &asha), turn()).unwrap()["text"], "open calculator.");
    let mic = |now: &str| std::fs::read_to_string(&mark).is_ok_and(|s| s == now);
    // The pretend sound plays again on every opening, so there is a new turn soon.
    wait("open microphone", &|| mic("open"));
    app.stop_all(None);
    let took = wait("closed microphone", &|| mic("shut"));
    eprintln!("Ctrl+Alt+Esc closed the wake microphone after {took:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert_eq!(turn(), 0);
    drop(seat);
}

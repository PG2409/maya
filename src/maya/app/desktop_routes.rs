use super::*;

// ---------- desktop actions ----------
//
// Each offered action is a proposal with an id, tied to the session and the instruction that asked
// for it. It runs at most once: a repeated "Allow" returns the stored outcome. It expires after a
// review deadline, and a newer instruction from the same session supersedes it.

/// How long the user has to allow an action before it must be asked for again.
pub(super) const PROPOSAL_SECS: u64 = 60;
/// Decided proposals are kept this long, so a retried "Allow" still finds its outcome.
pub(super) const PROPOSAL_KEEP_SECS: u64 = 600;

/// Saved window and step state carried across `continue` / `Resume`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ResumeState {
    pub(super) last_hwnd: Option<isize>,
    pub(super) prior_steps: usize,
    pub(super) from_takeover: bool,
}

/// Resumed task plus its history and continuation metadata.
pub(super) struct ResumedTask {
    pub(super) task: String,
    pub(super) history: Vec<String>,
    pub(super) resume: ResumeState,
}

pub(super) struct Proposal {
    pub(super) token: String,
    pub(super) action: computer::Action,
    /// What was already done, when this goes on with a task the user took over.
    pub(super) history: Vec<String>,
    pub(super) resume: ResumeState,
    pub(super) summary: String,
    pub(super) created: Instant,
    pub(super) outcome: Option<Value>,
    /// The screen the user allowed Maya to look at; taken by the next local answer, never stored or sent.
    pub(super) seen: Option<screen::Seen>,
}

/// A computer task the user took over with Esc, or that asked them something.
pub(super) struct Paused {
    pub(super) task: String,
    pub(super) history: Vec<String>,
    pub(super) question: Option<String>,
    pub(super) last_hwnd: Option<isize>,
    pub(super) prior_steps: usize,
    /// Why it waits; None after a plain Stop.
    pub(super) cause: Option<control::PauseCause>,
    pub(super) at: Instant,
}

/// Alias for stateful paused desktop session continuation.
#[allow(dead_code)]
pub(super) type PausedDesktopSession = Paused;

/// Resumes a paused desktop session with an optional steering note or attached reference image context.
pub(super) fn session_resume(app: &AppState, ctx: &Ctx, text: &str, note: Option<&str>) -> Option<ResumedTask> {
    let (task, mut history, question, resume) = paused_task(app, ctx)?;
    if let Some(updated) = reply_to_chat_question(&task, question.as_deref(), text) {
        return Some(ResumedTask { task: updated, history, resume });
    }
    let said = control::steering(text);
    let note = note.or(said.as_deref());
    if control::is_continue(text) || note.is_some() {
        if let Some(n) = note {
            history.push(format!("(user steering: {n})"));
        } else if !text.trim().is_empty() && !control::is_continue(text) {
            history.push(format!("(user steering: {})", text.trim()));
        }
        return Some(ResumedTask { task, history, resume });
    }
    None
}

/// How long "continue" can pick up a stopped task.
pub(super) const PAUSED_SECS: u64 = 30 * 60;

pub(super) fn paused_task(app: &AppState, ctx: &Ctx) -> Option<(String, Vec<String>, Option<String>, ResumeState)> {
    let mut map = app.paused.lock().ok()?;
    map.retain(|_, p| p.at.elapsed().as_secs() < PAUSED_SECS);
    map.get(&ctx.token).map(|p| {
        (
            p.task.clone(),
            p.history.clone(),
            p.question.clone(),
            ResumeState { last_hwnd: p.last_hwnd, prior_steps: p.prior_steps, from_takeover: p.cause == Some(control::PauseCause::UserTakeover) },
        )
    })
}

/// If the paused task asked which WhatsApp chat to open and the user replied with a contact name,
/// rewrite the task with that full name so it continues cleanly instead of falling back to chat.
pub(super) fn reply_to_chat_question(task: &str, question: Option<&str>, reply: &str) -> Option<String> {
    let q = question?;
    let prefix = ["Several WhatsApp chats match \u{201c}", "Maya couldn't find a WhatsApp chat called \u{201c}"]
        .iter()
        .find(|p| q.starts_with(**p))?;
    let old_name = q.strip_prefix(*prefix)?.split('\u{201d}').next()?.trim();
    let new_name = reply.trim();
    if old_name.is_empty()
        || new_name.is_empty()
        || new_name.chars().count() > 40
        || !new_name.chars().all(|c| c.is_alphanumeric() || " .-'_".contains(c))
    {
        return None;
    }
    let lower_reply = new_name.to_ascii_lowercase();
    if matches!(lower_reply.as_str(), "no" | "cancel" | "stop" | "never mind" | "nevermind" | "skip") {
        return None;
    }
    let lower_task = task.to_ascii_lowercase();
    let lower_old = old_name.to_ascii_lowercase();
    let mut start = 0;
    while let Some(rel) = lower_task[start..].find(&lower_old) {
        let idx = start + rel;
        let end = idx + lower_old.len();
        let left_ok = idx == 0 || !task[..idx].ends_with(|c: char| c.is_alphanumeric());
        let right_ok = end == task.len() || !task[end..].starts_with(|c: char| c.is_alphanumeric());
        if left_ok && right_ok {
            return Some(format!("{}{new_name}{}", &task[..idx], &task[end..]));
        }
        start = idx + task[idx..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

/// How long allowed screen text waits for the answer it was read for.
pub(super) const SCREEN_KEEP_SECS: u64 = 180;

/// How long the user has: an email takes longer to read than "Open Notepad?".
pub(super) fn proposal_secs(a: &computer::Action) -> u64 {
    if matches!(a, computer::Action::Approve(_)) { 300 } else { PROPOSAL_SECS }
}

/// "Send that": the words Maya wrote last, read again in their window as they are now.
pub(super) fn send_offer(app: &AppState, ctx: &Ctx) -> Result<Option<Value>, Refusal> {
    let last = locked(&app.left)?.get(&ctx.token).filter(|(_, at)| at.elapsed().as_secs() < PAUSED_SECS).map(|(g, _)| g.clone());
    let Some(g) = last else {
        return Err(refuse(Status::Conflict, "Maya has nothing written that waits to be sent. Say what and to whom, for example \u{201c}message Sam hi on WhatsApp\u{201d} or \u{201c}draft an email to sam@example.com saying hi\u{201d}."));
    };
    let now = (app.desktop_look)(g.handle).map_err(|e| refuse(Status::Conflict, &format!("Maya can't look at \u{201c}{}\u{201d}: {e}. Nothing was sent.", g.title)))?;
    let Some(g) = control::gate(&g.what, &now, &g.text, g.to.as_deref()) else {
        return Err(refuse(Status::Conflict, &format!("The words Maya wrote are not in \u{201c}{}\u{201d} any more. Nothing was sent.", g.title)));
    };
    if !g.can_send() {
        return Err(refuse(Status::Conflict, &format!("\u{201c}{}\u{201d} is in \u{201c}{}\u{201d}, which has no Send button. Say who it is for, for example \u{201c}message Sam {} on WhatsApp\u{201d}.", g.text, g.title, g.text)));
    }
    desktop_rules(app, ctx, &format!("send a message: {}", g.text))?;
    Ok(new_proposal(app, ctx, computer::Action::Approve(g), Vec::new()))
}

/// The screen this session just allowed, handed out once.
pub(super) fn take_screen(app: &AppState, ctx: &Ctx) -> Option<screen::Seen> {
    let mut map = app.proposals.lock().ok()?;
    map.values_mut().filter(|p| p.token == ctx.token && p.created.elapsed().as_secs() < SCREEN_KEEP_SECS).find_map(|p| p.seen.take())
}

/// Offers the desktop action this whole text asks for (when Maya runs on this laptop), as a new proposal.
/// Office accounts are held to the company rules here too.
pub(super) fn desktop_offer(app: &AppState, ctx: &Ctx, no_file_named: bool, text: &str) -> Result<Option<Value>, Refusal> {
    if !app.local_files || !no_file_named {
        return Ok(None);
    }
    if computer::wants_send(text) {
        return send_offer(app, ctx);
    }
    let paused = session_resume(app, ctx, text, None);
    // Check company rules against both the resumed task and any new steering words in `text`.
    if let Some(resumed) = &paused {
        desktop_rules(app, ctx, &resumed.task)?;
        if resumed.task.as_str() != text {
            desktop_rules(app, ctx, text)?;
        }
        return Ok(new_proposal_with_resume(app, ctx, computer::Action::Control(resumed.task.clone()), resumed.history.clone(), resumed.resume));
    }
    let action = match computer::parse(text) {
        // Offered only if Windows has an app by that name; otherwise the text is ordinary chat.
        Some(computer::Action::Installed(name, id)) if id.is_empty() => computer::find_app(&name),
        a => a,
    }
    .or_else(|| {
        let (app_name, task) = computer::app_then_task(text)?;
        computer::find_app(&app_name).map(|_| computer::Action::Control(task))
    })
    .or_else(|| computer::whole_task(text).map(computer::Action::Control));
    let Some(action) = action else { return Ok(None) };
    desktop_rules(app, ctx, text)?;
    Ok(new_proposal(app, ctx, action, Vec::new()))
}

/// The rest of a request that began with a look at the screen, with what Maya read there. It is
/// planned step by step from the screen like any computer task, and asks first like one.
pub(super) fn after_look_offer(app: &AppState, ctx: &Ctx, message: &str, answer: &str) -> Option<Value> {
    let (_, rest) = computer::after_look(message)?;
    // The rules already passed the whole request when the look was offered.
    desktop_rules(app, ctx, &rest).ok()?;
    new_proposal(app, ctx, computer::Action::Control(rest), vec![control::kept(answer.trim_end_matches(computer::NOTHING_DONE).trim_end())])
}

pub(super) fn desktop_rules(app: &AppState, ctx: &Ctx, text: &str) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office {
        let verdict = company_verdict(app, "desktop", text)?;
        let title = verdict.title.unwrap_or_default();
        match verdict.action {
            RuleAction::Deny => return Err(refuse(Status::Forbidden, &format!("Blocked by company rule: {title}"))),
            // An administrator's own "Allow once" is the approval.
            RuleAction::RequireApproval if !is_admin(app, ctx) => {
                return Err(refuse(Status::Forbidden, &format!("Only an administrator can do this (company rule: {title})")))
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn new_proposal(app: &AppState, ctx: &Ctx, action: computer::Action, history: Vec<String>) -> Option<Value> {
    new_proposal_with_resume(app, ctx, action, history, ResumeState::default())
}

pub(super) fn new_proposal_with_resume(app: &AppState, ctx: &Ctx, action: computer::Action, history: Vec<String>, resume: ResumeState) -> Option<Value> {
    let summary = match &action {
        computer::Action::Control(task) if resume.prior_steps > 0 => format!(
            "Carry on from step {} with: {task} (up to {} more steps; press Esc to stop)",
            resume.prior_steps + 1,
            control::MAX_STEPS
        ),
        computer::Action::Control(task) if !history.is_empty() => format!("Carry on from your screen as it is now with: {task} (up to {} steps; press Esc to stop)", control::MAX_STEPS),
        a => computer::describe(a),
    };
    let id = match random_bytes(8) {
        Ok(b) => hex(&b),
        Err(e) => {
            eprintln!("desktop proposal id: {e}");
            return None;
        }
    };
    let mut map = app.proposals.lock().ok()?;
    map.retain(|_, p| p.created.elapsed().as_secs() < PROPOSAL_KEEP_SECS);
    // Screen text is waiting for its answer: this text is that question, not a new request.
    if map.values().any(|p| p.token == ctx.token && p.seen.is_some() && p.created.elapsed().as_secs() < SCREEN_KEEP_SECS) {
        return None;
    }
    let mut out = json!({ "proposal": id, "summary": summary, "expires_in": proposal_secs(&action) });
    if let computer::Action::Approve(g) = &action {
        out["review"] = json!({ "text": g.text, "to": g.to, "window": g.title });
    }
    if ctx.kind == AccountKind::Personal && ctx.flagged.is_none() {
        if let Some(grant_key) = grants::key(&action) {
            if grants::has(&ctx.space, &grant_key) {
                out["auto"] = json!(true);
            } else {
                out["remembers"] = json!(true);
                if let Some(name) = grants::label(&action) {
                    out["name"] = json!(name);
                }
            }
        }
    }
    map.insert(id, Proposal { token: ctx.token.clone(), action, history, resume, summary, created: Instant::now(), outcome: None, seen: None });
    Some(out)
}

/// A new instruction makes this session's undecided proposals stale: they were asked for in an older context.
pub(super) fn supersede(app: &AppState, ctx: &Ctx) {
    let Ok(mut map) = app.proposals.lock() else { return };
    for (id, p) in map.iter_mut().filter(|(_, p)| p.token == ctx.token && p.outcome.is_none()) {
        let o = json!({ "status": "stale", "message": "Replaced by your newer request. Nothing was opened." });
        audit_action(ctx, id, &p.summary, &o);
        p.outcome = Some(o);
    }
}

/// One line per decision in this space (allowed, declined, stale, expired, blocked, failed). Stays on this laptop.
pub(super) fn audit_action(ctx: &Ctx, id: &str, summary: &str, outcome: &Value) {
    if let Err(e) = app_action(&ctx.space, id, summary, outcome["status"].as_str().unwrap_or_default(), &outcome["cause"]) {
        eprintln!("action log {}: {e}", ctx.space.display());
    }
}

pub(super) fn app_action(space: &Path, id: &str, summary: &str, status: &str, cause: &Value) -> std::io::Result<()> {
    let line = json!({ "unix_time": now_unix(), "proposal": id, "summary": summary, "status": status, "cause": cause });
    append_line(&space.join("actions.jsonl"), &line)
}

/// Written in one piece, so two people's lines can't mix.
pub(super) fn append_line(file: &Path, line: &Value) -> std::io::Result<()> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::OpenOptions::new().create(true).append(true).open(file)?.write_all(format!("{line}\n").as_bytes())
}

#[derive(Deserialize)]
pub(super) struct DesktopReq {
    pub(super) text: String,
}

/// Preview: what this text would do, as a proposal to allow or decline.
pub(super) fn desktop_action(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DesktopReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Desktop actions work only when Maya runs on this laptop"));
    }
    if req.text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse(Status::BadRequest, "Request is too long"));
    }
    supersede(app, ctx);
    desktop_offer(app, ctx, true, &req.text)?.ok_or_else(|| refuse(Status::BadRequest, computer::HELP))
}

#[derive(Deserialize)]
pub(super) struct DecideReq {
    pub(super) proposal: String,
    pub(super) allow: bool,
    /// Not yet: the user changes the draft in its window first.
    #[serde(default)]
    pub(super) edit: bool,
}

/// The user's decision on one proposal. Runs the action at most once.
pub(super) fn desktop_decide(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DecideReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    // Whatever presses Allow now, it may be Maya's own hand.
    if req.allow && app.leases.taken(Path::new(DESK)) {
        return Err(refuse(Status::Conflict, "Maya has the mouse and keyboard now, so nothing can be allowed. Stop the task or wait for it to finish, then ask again."));
    }
    let mut map = locked(&app.proposals)?;
    let Some(p) = map.get_mut(&req.proposal) else {
        return Err(refuse(Status::Gone, "This request has expired. Ask again."));
    };
    if p.token != ctx.token {
        // Proposal ids are only ever shown to the session that asked; using another's is not from the app.
        drop(map);
        flag_session(app, &ctx.token, "desktop action from another session");
        return Err(refuse(Status::Forbidden, "This action belongs to another session. The session is flagged."));
    }
    if let Some(o) = &p.outcome {
        let mut o = o.clone();
        o["repeat"] = json!(true);
        return Ok(o);
    }
    let outcome = if ctx.flagged.is_some() {
        json!({ "status": "blocked", "message": "This session is flagged, so desktop actions are off." })
    } else if p.created.elapsed().as_secs() >= proposal_secs(&p.action) {
        json!({ "status": "expired", "message": "This request expired before it was allowed. Ask again." })
    } else if let (true, computer::Action::Approve(g)) = (req.edit, &p.action) {
        match (app.desktop_look)(g.handle) {
            Ok(_) => json!({ "status": "editing", "message": "Nothing was sent. Change it in its window, then say \u{201c}send it\u{201d} to check it again." }),
            Err(e) => json!({ "status": "failed", "message": format!("Nothing was sent. Maya can't show the window: {e}") }),
        }
    } else if !req.allow {
        json!({ "status": "declined", "message": if matches!(p.action, computer::Action::Approve(_)) { "Cancelled. Nothing was sent; the draft is still in its window." } else { "Cancelled. Nothing was opened." } })
    } else if app.guide.load(Ordering::SeqCst) && !matches!(p.action, computer::Action::Screen | computer::Action::Control(_) | computer::Action::Draft(_) | computer::Action::Approve(_)) {
        json!({ "status": "guide", "message": format!("Guide mode, so nothing was opened. Maya would: {}. Switch to Act and ask again.", p.summary) })
    } else if matches!(p.action, computer::Action::Control(_) | computer::Action::Draft(_) | computer::Action::Approve(_)) {
        // The task itself runs in /api/control, streamed to the window that allowed it.
        json!({ "status": "allowed", "control": true, "message": "Maya is using your computer. Press Esc to stop." })
    } else if computer::reads_back(&p.action) {
        // News and web searches: the user's browser fetches the page, then Maya reads it off the
        // screen like "what's on my screen?". No network code in Maya; the address is logged.
        // shortcut: waits ~7 s holding the proposals lock; fine for one person per Maya, move it out if shared.
        let logged = computer::address(&p.action).map_or(Ok(()), |url| if app.offline.is_on() { Err(gateway::OFFLINE_LOCKED.to_string()) } else { EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(&ctx.space, &e)) });
        match logged.and_then(|()| (app.desktop_run)(&p.action)) {
            Ok(()) => {
                std::thread::sleep(std::time::Duration::from_secs(6));
                match computer::read_screen(false) {
                    Ok(seen) => {
                        p.seen = Some(seen);
                        json!({ "status": "done", "message": "Opened in your browser and read the page.", "answer": true })
                    }
                    Err(e) => json!({ "status": "done", "message": format!("Opened in your browser, but Maya couldn't read the page: {e}") }),
                }
            }
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    } else if p.action == computer::Action::Screen {
        // shortcut: looks (about 2 s) while holding the proposals lock; move outside it if several people share one Maya.
        match computer::read_screen(true) {
            Ok(seen) => {
                p.seen = Some(seen);
                json!({ "status": "done", "message": "Maya looked at your screen.", "answer": true })
            }
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    } else {
        // The browser sends the address out: record it like any other data leaving this laptop.
        let logged = match computer::address(&p.action) {
            Some(_) if app.offline.is_on() => Err(gateway::OFFLINE_LOCKED.to_string()),
            Some(url) => EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(&ctx.space, &e)),
            None => Ok(()),
        };
        match logged.and_then(|()| (app.desktop_run)(&p.action)) {
            Ok(()) => json!({ "status": "done", "message": "Done." }),
            Err(e) => json!({ "status": "failed", "message": e }),
        }
    };
    if req.allow && ctx.kind == AccountKind::Personal && ctx.flagged.is_none() && outcome["status"] == "done" {
        if let (Some(grant_key), Some(name)) = (grants::key(&p.action), grants::label(&p.action)) {
            let at = i64::try_from(now_unix()).unwrap_or(i64::MAX);
            // It was opened all the same; Maya only asks again next time.
            if let Err(e) = grants::add(&ctx.space, grants::Grant { key: grant_key, name, at }) {
                crate::maya::log::error(&format!("an allowed action could not be remembered: {e}"));
            }
        }
    }
    audit_action(ctx, &req.proposal, &p.summary, &outcome);
    p.outcome = Some(outcome.clone());
    Ok(outcome)
}

// ---------- computer control ----------

#[derive(Deserialize)]
pub(super) struct ControlReq {
    pub(super) proposal: String,
}

/// The lease of whoever uses the mouse and keyboard.
pub(super) const DESK: &str = "desk";

#[derive(Deserialize)]
pub(super) struct ModeReq {
    pub(super) guide: bool,
}

/// Guide: Maya shows where she would click. Act: she does it. One switch for every window.
pub(super) fn desktop_mode(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Desktop actions work only when Maya runs on this laptop"));
    }
    let req: ModeReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    app.guide.store(req.guide, Ordering::SeqCst);
    // The mouse and keyboard themselves ask here.
    crate::maya::hud::set_mode(if req.guide { crate::maya::hud::OverlayMode::Guide } else { crate::maya::hud::OverlayMode::Act });
    app.tell_windows(|_| {});
    Ok(json!({ "guide": req.guide }))
}

/// RAII guard for the single `desk` lease so only one computer-control task runs at a time,
/// and the lease is always released when the task finishes, stops, or unwinds.
struct DeskLease<'a> {
    leases: &'a crate::maya::supervise::Leases,
    holder: String,
}

impl<'a> DeskLease<'a> {
    fn acquire(leases: &'a crate::maya::supervise::Leases, holder: &str) -> Result<Self, String> {
        leases
            // Freed when the task ends. Fifteen steps with a slow model can take longer than ten minutes.
            .take(Path::new(DESK), holder, Duration::from_secs(3600))
            .map_err(|_| "Maya is already using your computer for another task. Wait for it to finish or press Esc to stop it.".to_string())?;
        Ok(Self { leases, holder: holder.to_string() })
    }
}

impl Drop for DeskLease<'_> {
    fn drop(&mut self) {
        self.leases.free(&self.holder);
    }
}

/// Records a computer-control task's worker and final action onto a persisted board in the user's space.
fn record_desk_board(ctx: &Ctx, proposal_id: &str, action: &computer::Action, status: &str, detail: &str) {
    let summary = computer::describe(action);
    let Ok(mut store) = crate::maya::board::store::BoardStore::create(&ctx.space, &summary, ctx.kind.as_str(), &ctx.user_id) else {
        return;
    };
    let worker_id = format!("desk:{proposal_id}");
    let _ = store.append(crate::maya::board::Event::Worker(crate::maya::board::WorkerNode {
        agent_id: worker_id.clone(),
        id: crate::maya::crypto::random_bytes(8).map(|b| b.iter().map(|x| format!("{x:02x}")).collect()).unwrap_or_default(),
        owner_user_id: ctx.user_id.clone(),
        workspace_kind: ctx.kind.as_str().to_string(),
        role: crate::maya::board::Role::Desktop,
        task: summary.clone(),
        allow: vec![],
        ask: vec![],
        expires_at: now_unix().saturating_add(600),
    }));
    let decision = match status {
        "done" => crate::maya::tools::Decision::Done,
        "blocked" | "flagged" => crate::maya::tools::Decision::Refused,
        _ => crate::maya::tools::Decision::Failed,
    };
    let _ = store.append(crate::maya::board::Event::Action(crate::maya::board::Action {
        worker: worker_id,
        task: "desk".into(),
        tool: crate::maya::tools::Tool::Edit,
        target: summary,
        decision,
        key: proposal_id.to_string(),
        detail: detail.chars().take(300).collect(),
    }));
}

/// Runs one allowed "use my computer to ..." task, streaming each step. Runs once per allowed proposal.
pub(super) fn control_run<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: ControlReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    if ctx.flagged.is_some() {
        return json_err(w, "403 Forbidden", "This session is flagged, so desktop actions are off.");
    }
    if !cfg!(windows) {
        return json_err(w, "501 Not Implemented", "Using the mouse and keyboard works on Windows only");
    }
    let task = {
        let mut map = lock(&app.proposals)?;
        let Some(p) = map.get_mut(&req.proposal) else { return json_err(w, "410 Gone", "This request has expired. Ask again.") };
        if p.token != ctx.token {
            drop(map);
            flag_session(app, &ctx.token, "computer control from another session");
            return json_err(w, "403 Forbidden", "This action belongs to another session. The session is flagged.");
        }
        // Only these need the model: a draft with the user's own words, and an approved send, don't.
        let thinks = match &p.action {
            computer::Action::Control(_) => true,
            computer::Action::Draft(d) => d.body.is_empty() && d.about.is_some(),
            computer::Action::Approve(_) => false,
            _ => return json_err(w, "400 Bad Request", "This is not a computer task"),
        };
        if p.outcome.as_ref().is_none_or(|o| o["status"] != "allowed") || p.created.elapsed().as_secs() >= proposal_secs(&p.action) + PROPOSAL_SECS {
            return json_err(w, "409 Conflict", "Allow this task first. Each allowed task runs once.");
        }
        if thinks && engine.is_none() {
            return json_err(w, "503 Service Unavailable", "No model is loaded");
        }
        (p.action.clone(), p.history.clone(), p.resume)
    };
    let (action, mut history, resume) = task;
    let action_summary = action.clone();
    // Only one computer-control task may hold the `desk` lease at a time.
    let desk_holder = format!("desk:{}", req.proposal);
    let _desk_lease = match DeskLease::acquire(&app.leases, &desk_holder) {
        Ok(g) => g,
        Err(e) => return json_err(w, "409 Conflict", &e),
    };
    if let Ok(mut map) = app.proposals.lock() {
        if let Some(p) = map.get_mut(&req.proposal) {
            p.outcome = Some(json!({ "status": "running", "message": "Maya is using your computer." }));
        }
    }
    // A new task replaces the one that was stopped.
    lock(&app.paused)?.remove(&ctx.token);
    sse_start(w)?;
    sse(w, &json!({ "step_offset": resume.prior_steps, "max_steps": resume.prior_steps + control::MAX_STEPS }));
    let (end, wrote, last_hwnd, last_step) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_on_desk(app, engine, ctx, &action, &mut history, resume, w)
    }))
    .unwrap_or_else(|_| (control::End::Failed("the computer task stopped unexpectedly".into()), None, resume.last_hwnd, resume.prior_steps));
    let task = if let computer::Action::Control(task) = action { Some(task) } else { None };
    let can_continue = task.is_some() && control::can_continue(&end);
    if let (true, Some(task)) = (can_continue, task) {
        // Something must mark it as begun, or "continue" would start it over.
        if history.is_empty() {
            history.push("(nothing was done yet)".into());
        }
        let question = if let control::End::Question(q) = &end { Some(q.clone()) } else { None };
        lock(&app.paused)?.insert(
            ctx.token.clone(),
            Paused { task, history, question, last_hwnd, prior_steps: last_step, cause: control::pause_cause(&end), at: Instant::now() },
        );
    }
    // What was written waits for "send that". Where Maya can send it, the user is asked right away.
    let waits = if let control::End::Review(g) = &end { Some(g.clone()) } else { wrote };
    {
        let mut left = lock(&app.left)?;
        left.retain(|_, (_, at)| at.elapsed().as_secs() < PAUSED_SECS);
        match &waits {
            Some(g) => drop(left.insert(ctx.token.clone(), (g.clone(), Instant::now()))),
            // Sent, or a new task: the older words are not "that" any more.
            None if matches!(end, control::End::Done(_)) => drop(left.remove(&ctx.token)),
            None => {}
        }
    }
    let offer = waits.filter(|g| g.can_send() && matches!(end, control::End::Review(_) | control::End::Done(_))).and_then(|g| new_proposal(app, ctx, computer::Action::Approve(g), Vec::new()));
    if let control::End::Blocked(e) = &end {
        flag_session(app, &ctx.token, &format!("computer control: {e}"));
    }
    let (status, message) = control::end_message(&end);
    record_desk_board(ctx, &req.proposal, &action_summary, status, &message);
    let cause = control::pause_cause(&end);
    let outcome = json!({ "status": status, "message": message, "cause": cause });
    if let Ok(mut map) = app.proposals.lock() {
        if let Some(p) = map.get_mut(&req.proposal) {
            audit_action(ctx, &req.proposal, &p.summary, &outcome);
            p.outcome = Some(outcome.clone());
        }
    }
    let hud_phase = match status {
        "paused" => "paused",
        "stopped" => "stopped",
        _ => "ready",
    };
    let _ = crate::maya::hud::report(hud_phase, &message, None);
    sse(w, &json!({ "done": true, "status": status, "text": message, "cause": cause, "can_continue": can_continue, "desktop": offer }));
    Ok(())
}

/// How it ended, the words it left in a window, last active window handle, and last step number.
#[cfg(windows)]
pub(super) fn run_on_desk<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, action: &computer::Action, history: &mut Vec<String>, resume: ResumeState, w: &mut W) -> (control::End, Option<control::Gate>, Option<isize>, usize) {
    let picture = app.pictures();
    let hud_stop = crate::maya::hud::report("thinking", "Using your computer \u{b7} Esc to stop", None).map_or(0, |r| r.0);
    let hud_pause = crate::maya::hud::pauses();
    let desk = control::Desk::start(move || crate::maya::hud::stops() > hud_stop || crate::maya::hud::pauses() > hud_pause);
    // Not while a draft opens or an approved message goes out: those are over in seconds, and half of one helps nobody.
    if matches!(action, computer::Action::Control(_)) {
        desk.watch_hand();
        // Return to the window Maya was working in instead of whatever sat underneath Maya.
        if let Some(h) = resume.last_hwnd {
            let _ = control::bring(h);
        }
    }
    let mut host = DeskHost { app, engine, space: &ctx.space, w, desk, picture, hud_stop, hud_pause, caption: String::new(), gone: false, wrote: None, last_hwnd: resume.last_hwnd, last_step: resume.prior_steps };
    let end = match action {
        computer::Action::Control(task) => control::carry_on_from(task, history, resume.prior_steps, resume.from_takeover, &mut host),
        computer::Action::Draft(d) => control::draft(d, &mut host),
        computer::Action::Approve(g) => control::approve(g, &mut host),
        _ => control::End::Failed("this is not a computer task".into()),
    };
    (end, host.wrote, host.last_hwnd, host.last_step)
}

#[cfg(not(windows))]
pub(super) fn run_on_desk<W: Write>(_: &AppState, _: Option<&Engine>, _: &Ctx, _: &computer::Action, _: &mut Vec<String>, resume: ResumeState, _: &mut W) -> (control::End, Option<control::Gate>, Option<isize>, usize) {
    (control::End::Failed("using the mouse and keyboard works on Windows only".into()), None, resume.last_hwnd, resume.prior_steps)
}

/// What the user sees while the model chooses the next step.
#[cfg(windows)]
pub(super) fn waiting_text(secs: u64) -> String {
    let slow = if secs >= 45 { " This model is slow for this job: one marked \"Runs on the graphics card\" on the Models page is faster." } else { "" };
    format!("Reading the screen and choosing the next step, {}:{:02} \u{b7} Esc to stop.{slow}", secs / 60, secs % 60)
}

/// The real computer and the loaded model, for one task.
#[cfg(windows)]
pub(super) struct DeskHost<'a, W: Write> {
    pub(super) app: &'a AppState,
    pub(super) engine: Option<&'a Engine>,
    pub(super) space: &'a Path,
    pub(super) w: &'a mut W,
    pub(super) desk: control::Desk,
    pub(super) picture: bool,
    pub(super) hud_stop: u64,
    pub(super) hud_pause: u64,
    pub(super) caption: String,
    pub(super) gone: bool,
    pub(super) wrote: Option<control::Gate>,
    pub(super) last_hwnd: Option<isize>,
    pub(super) last_step: usize,
}

#[cfg(windows)]
impl<W: Write> DeskHost<'_, W> {
    /// Keeps the status pill showing the task (Maya's own windows are tucked away) and notes its Stop.
    pub(super) fn pill(&mut self) -> bool {
        !matches!(crate::maya::hud::update_status("thinking", &self.caption), Ok(seq) if seq > self.hud_stop)
    }
}

#[cfg(windows)]
impl<W: Write> control::Host for DeskHost<'_, W> {
    fn observe(&mut self) -> Result<control::Observation, String> {
        // The first look after a pause can run out of time while Windows brings its parts back from the disk.
        let obs = self.desk.observe(self.picture).or_else(|e| if self.desk.esc_pressed() { Err(e) } else { self.desk.observe(self.picture) })?;
        if let Some(&h) = obs.handles.first() {
            self.last_hwnd = Some(h);
        }
        Ok(obs)
    }

    fn think(&mut self, system: &str, user: &str, picture: Option<&[u8]>) -> Result<String, String> {
        let engine = self.engine.ok_or("no model is loaded")?;
        let msgs = [OpenAiChatMessage { role: "system".into(), content: system.into() }, OpenAiChatMessage { role: "user".into(), content: user.into() }];
        let cfg = control::step_config(system);
        let (w, esc, hud_stop) = (&mut *self.w, &self.desk, self.hud_stop);
        let (began, mut shown, mut caption) = (Instant::now(), 0, self.caption.clone());
        // Every token: still watched, no Esc, no Stop on the pill (and the pill stays up).
        let mut on_text = |_: &str| {
            // A big model can read the screen for minutes. Without a clock that looks frozen.
            let secs = began.elapsed().as_secs();
            if secs >= 3 && secs != shown {
                shown = secs;
                caption = waiting_text(secs);
                sse(w, &json!({ "waiting": caption }));
            }
            let pill_ok = crate::maya::hud::update_status("thinking", &caption).map_or(true, |seq| seq <= hud_stop);
            sse_keepalive(w) && !esc.esc_pressed() && pill_ok
        };
        let look = match picture {
            Some(png) => {
                let turns = msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
                Some(self.app.look(turns, vec![png.to_vec()], Vec::new(), &mut || on_text(""))?)
            }
            None => None,
        };
        let mut guard = acquire_for_answer(&self.app.engine_queue, Some(&self.app.waiting), engine, None, |_| on_text(""))?;
        let st = &mut *guard;
        st.engine_mut()?.set_steering(Vec::new())?;
        if let Some(look) = &look {
            self.app.still_in_use(look)?;
        }
        let r = st.engine_mut()?.chat(&msgs, look.as_ref().map(|l| &l.seen), &cfg, Some(&mut on_text));
        r.map(|r| r.text)
    }

    fn act(&mut self, step: &control::Step, obs: &control::Observation) -> Result<(), String> {
        // The browser sends the address out: recorded like any other data leaving this laptop.
        if let control::Step::Open(a) = step {
            if let Some(url) = computer::address(a) {
                if self.app.offline.is_on() {
                    return Err(gateway::OFFLINE_LOCKED.into());
                }
                EgressEntry::new("browser (you allowed)", &url, None).and_then(|e| gateway::log_egress(self.space, &e))?;
            }
        }
        self.desk.act(step, obs)
    }

    fn checked(&mut self, n: usize, ok: bool, seen: &str, obs: &control::Observation) {
        let shot = self.desk.thumbnail(obs).map(|jpg| format!("data:image/jpeg;base64,{}", passkey::b64url(&jpg).replace('-', "+").replace('_', "/")));
        if !sse(self.w, &json!({ "check": n, "ok": ok, "seen": seen, "shot": shot })) {
            self.gone = true;
        }
    }

    fn settle(&mut self) {
        self.desk.rest(1200);
    }

    fn wrote(&mut self, left: control::Gate) {
        self.wrote = Some(left);
    }

    fn stopped(&mut self) -> bool {
        if self.desk.esc_pressed() || !self.pill() {
            self.gone = true;
        }
        self.gone
    }

    fn took_over(&mut self) -> bool {
        self.desk.took_over()
    }

    fn paused(&mut self) -> bool {
        // A Stop that came as well wins.
        crate::maya::hud::pauses() > self.hud_pause && crate::maya::hud::stops() == self.hud_stop
    }

    fn guide(&mut self, step: &control::Step, obs: &control::Observation) -> bool {
        let on = crate::maya::hud::is_guide();
        if on {
            self.desk.show(step, obs);
        }
        on
    }

    fn report(&mut self, n: usize, thought: &str, did: &str) -> bool {
        self.last_step = n;
        self.caption = format!("Step {n}: {did} \u{b7} Esc to stop");
        if !sse(self.w, &json!({ "step": n, "thought": thought, "did": did })) {
            self.gone = true;
        }
        !self.gone && self.pill()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_desk_lease_blocks_second_task_and_frees_on_drop() {
        let leases = crate::maya::supervise::Leases::default();
        let first = DeskLease::acquire(&leases, "desk:one").unwrap();
        let err = DeskLease::acquire(&leases, "desk:two").err().unwrap();
        assert!(err.contains("already using your computer"), "{err}");
        drop(first);
        let second = DeskLease::acquire(&leases, "desk:two").unwrap();
        drop(second);

        // Lease is also released when the task panics.
        let leases_panic = leases.clone();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = DeskLease::acquire(&leases_panic, "desk:panic").unwrap();
            panic!("simulated task panic");
        }));
        assert!(res.is_err());
        let after_panic = DeskLease::acquire(&leases, "desk:after").unwrap();
        drop(after_panic);
    }

    #[test]
    fn test_continue_with_this_resumes_paused_desktop_session_with_image() {
        let dir = std::env::temp_dir().join(format!("maya_resume_img_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let app = AppState::open(dir.clone()).unwrap();
        let tok = "tok_resume";
        let ctx = Ctx {
            token: tok.into(),
            user_id: "u1".into(),
            name: "u1".into(),
            kind: AccountKind::Personal,
            space: app.root.clone(),
            flagged: None,
        };
        app.paused.lock().unwrap().insert(
            tok.into(),
            Paused {
                task: "fill out the form".into(),
                history: vec!["Opened Edge".into()],
                question: None,
                last_hwnd: Some(42),
                prior_steps: 15,
                cause: Some(control::PauseCause::StepLimit),
                at: Instant::now(),
            },
        );
        let resumed = session_resume(&app, &ctx, "continue with this", Some("attached reference screenshot")).unwrap();
        assert_eq!(resumed.task, "fill out the form");
        assert_eq!(resumed.resume.last_hwnd, Some(42));
        assert_eq!(resumed.resume.prior_steps, 15);
        assert!(!resumed.resume.from_takeover);
        assert!(resumed.history.iter().any(|h| h.contains("attached reference screenshot")), "{:?}", resumed.history);
        let _ = std::fs::remove_dir_all(&app.root);
    }

    #[test]
    fn test_steering_a_paused_task_reaches_its_history() {
        let dir = std::env::temp_dir().join(format!("maya_steer_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let app = AppState::open(dir.clone()).unwrap();
        let ctx = Ctx { token: "t".into(), user_id: "u1".into(), name: "u1".into(), kind: AccountKind::Personal, space: app.root.clone(), flagged: None };
        assert!(session_resume(&app, &ctx, "continue, but use Edge", None).is_none(), "nothing is paused: an ordinary message");
        app.paused.lock().unwrap().insert(
            "t".into(),
            Paused {
                task: "fill out the form".into(),
                history: vec!["Opened Chrome".into()],
                question: None,
                last_hwnd: None,
                prior_steps: 3,
                cause: Some(control::PauseCause::UserTakeover),
                at: Instant::now(),
            },
        );
        let resumed = session_resume(&app, &ctx, "continue, but use Edge", None).unwrap();
        assert_eq!((resumed.task.as_str(), resumed.history.last().map(String::as_str)), ("fill out the form", Some("(user steering: use Edge)")));
        assert_eq!((resumed.resume.prior_steps, resumed.resume.from_takeover), (3, true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_app_cannot_run_evolve_or_modify_models() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/maya");
        let mut files = vec![root.join("app.rs")];
        for e in std::fs::read_dir(root.join("app")).unwrap().flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("rs") && p.file_name().and_then(|s| s.to_str()) != Some("tests.rs") {
                files.push(p);
            }
        }
        for f in files {
            if f.file_name().and_then(|s| s.to_str()) == Some("desktop_routes.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(!text.contains("harness::evolve") && !text.contains("evolve::run"), "unexpected evolve call in {}", f.display());
        }
    }
}

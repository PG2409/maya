use super::*;
use crate::maya::graph1::code_team::PythonChecks;

// ---------- profile ----------

#[derive(Deserialize)]
pub(super) struct LearningReq {
    pub(super) learning: LearningProfile,
}

pub(super) fn save_learning(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: LearningReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    req.learning.validate().map_err(|e| refuse(Status::BadRequest, &e))?;
    let mut p = style::load(&ctx.space);
    p.learning = req.learning;
    style::save(&ctx.space, &p).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(json!(p))
}

#[derive(Deserialize)]
pub(super) struct ScanReq {
    #[serde(default)]
    pub(super) code: String,
    #[serde(default)]
    pub(super) folder: String,
}

pub(super) fn scan_style(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: ScanReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let mut sources = Vec::new();
    if !req.code.trim().is_empty() {
        sources.push(req.code.clone());
    }
    if !req.folder.trim().is_empty() {
        let safe_dir = check_safe_local_folder(app, req.folder.trim())?;
        sources.extend(style::collect_sources(&safe_dir, 200).map_err(|e| refuse(Status::BadRequest, &e))?);
    }
    if sources.is_empty() {
        return Err(refuse(Status::BadRequest, "Paste some of your code or choose a folder with source files"));
    }
    let coding = style::analyze(&sources);
    let mut p = style::load(&ctx.space);
    p.coding = Some(coding.clone());
    style::save(&ctx.space, &p).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(json!({ "coding": coding, "summary": coding.summary() }))
}


// ---------- drive and project files ----------

/// A query parameter, percent-decoded ("+" is a space). Missing means empty.
pub(super) fn arg(uri: &str, key: &str) -> String {
    let raw = query(uri, key).unwrap_or_default();
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                match std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(b) => {
                        out.push(b);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(super) fn write_bytes<W: Write>(w: &mut W, body: &[u8]) -> Result<(), String> {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n",
        body.len()
    );
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(body)).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Drive root for `area`: "my" is the account's own files, "team" the office's shared folders.
pub(super) fn drive_base(app: &AppState, ctx: &Ctx, uri: &str) -> Result<PathBuf, Refusal> {
    let base = match arg(uri, "area").as_str() {
        "team" if ctx.kind == AccountKind::Office => app.org_dir().join("drive"),
        "team" => return Err(refuse(Status::Forbidden, "Team folders are part of the office space")),
        _ => ctx.space.join("drive"),
    };
    std::fs::create_dir_all(&base).map_err(|e| refuse(Status::Internal, &format!("Cannot create drive: {e}")))?;
    Ok(base)
}

pub(super) fn drive_file(app: &AppState, base: &Path, rel: &str) -> Result<Value, Refusal> {
    if let (true, Some(py)) = (drive::is_document(rel), app.python()) {
        let p = drive::resolve(base, rel).map_err(|e| refuse(Status::BadRequest, &e))?;
        if !p.is_file() {
            return Err(refuse(Status::NotFound, "File not found"));
        }
        return Ok(match drive::document_text(&py, &p, 20_000) {
            Ok(text) => json!({ "text": text, "extracted": true }),
            Err(e) => json!({ "binary": true, "detail": e }),
        });
    }
    match drive::read_bytes(base, rel, drive::MAX_TEXT_BYTES) {
        Ok(b) => Ok(match String::from_utf8(b) {
            Ok(text) => json!({ "text": text }),
            Err(e) => json!({ "binary": true, "size": e.as_bytes().len() }),
        }),
        // Too large to preview, but it exists: the client offers a download instead.
        Err(e) if e.starts_with("File is larger") => Ok(json!({ "binary": true, "detail": e })),
        Err(e) => Err(refuse(Status::NotFound, &e)),
    }
}

pub(super) fn is_local_disk_path(p: &Path) -> bool {
    matches!(
        p.components().next(),
        Some(std::path::Component::Prefix(pre))
            if matches!(pre.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
    )
}

pub(super) fn check_safe_local_folder(app: &AppState, folder: &str) -> Result<PathBuf, Refusal> {
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Opening folders on this computer works only when Maya runs on this computer"));
    }
    // Reject UNC/device/non-disk paths syntactically before `canonicalize` can trigger SMB/NTLM.
    let typed = Path::new(folder);
    if folder.starts_with(r"\\") || folder.starts_with("//") || !is_local_disk_path(typed) {
        return Err(refuse(Status::Forbidden, "Network folders can't be opened here. Choose a folder on this computer."));
    }
    let p = std::fs::canonicalize(typed).map_err(|_| refuse(Status::NotFound, "Folder not found"))?;
    if !is_local_disk_path(&p) {
        return Err(refuse(Status::Forbidden, "Network folders can't be opened here. Choose a folder on this computer."));
    }
    if !p.is_dir() {
        return Err(refuse(Status::BadRequest, "Not a folder"));
    }
    let root_canon = std::fs::canonicalize(&app.root).unwrap_or_else(|_| app.root.clone());
    let norm_p = p.to_string_lossy();
    let norm_root = root_canon.to_string_lossy();
    let p_cmp = Path::new(norm_p.strip_prefix(r"\\?\").unwrap_or(&norm_p));
    let r_cmp = Path::new(norm_root.strip_prefix(r"\\?\").unwrap_or(&norm_root));
    if p_cmp == r_cmp || p_cmp.starts_with(r_cmp) || r_cmp.starts_with(p_cmp) {
        return Err(refuse(Status::Forbidden, "Choose a more specific folder. Maya's own data can't be opened here."));
    }
    Ok(p)
}

/// Root folder of the IDE: the drive ("drive:my" / "drive:team") or, on a loopback server, any
/// folder on this computer.
pub(super) fn project_base(app: &AppState, ctx: &Ctx, root: &str) -> Result<PathBuf, Refusal> {
    match root {
        "" | "drive:my" => drive_base(app, ctx, "?area=my"),
        "drive:team" => drive_base(app, ctx, "?area=team"),
        folder => check_safe_local_folder(app, folder),
    }
}

#[derive(Deserialize)]
pub(super) struct LocateReq {
    pub(super) root: String,
    pub(super) query: String,
}

pub(super) fn project_locate(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: LocateReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let base = project_base(app, ctx, &req.root)?;
    let hide_conf = req.root == "drive:team" && !is_admin(app, ctx);
    let hits: Vec<_> = drive::locate(&base, &req.query, 20)
        .into_iter()
        .filter(|(path, _, _)| !hide_conf || !drive::confidential(&base, path))
        .take(5)
        .collect();
    Ok(json!({ "matches": hits.into_iter().map(|(path, score, terms)| json!({ "path": path, "score": score, "terms": terms })).collect::<Vec<_>>() }))
}

#[derive(Deserialize)]
pub(super) struct WriteReq {
    pub(super) root: String,
    pub(super) path: String,
    pub(super) text: String,
    /// The content the user saw; the write is refused if the file changed since.
    pub(super) expect: String,
}

#[derive(Deserialize)]
pub(super) struct RunReq {
    pub(super) code: String,
}

/// Runs a Python program in the test sandbox (no files, network or other programs; 5 s). The user
/// confirmed the run; the model never starts one.
pub(super) fn project_run(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Programs run only when Maya is open on this computer, or for an administrator"));
    }
    let req: RunReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.code.len() > drive::MAX_TEXT_BYTES as usize {
        return Err(refuse(Status::BadRequest, "The program is too large to run here"));
    }
    let python = app.python().ok_or_else(|| refuse(Status::Unavailable, "Running code needs Python. Choose it in Settings, under This computer"))?;
    PythonChecks { python, run_tests: true }.run_program(&req.code).map_err(|e| refuse(Status::Internal, &e))
}

/// A person's change waits while a goal is changing the same file, or one inside the same folder.
pub(super) fn not_held(app: &AppState, base: &Path, rel: &str) -> Result<(), Refusal> {
    let path = drive::resolve(base, rel).map_err(|e| refuse(Status::BadRequest, &e))?;
    if app.leases.taken_within(&path) {
        return Err(refuse(Status::Conflict, &format!("A goal is changing {rel} right now. Try again when it is done, or stop the goal.")));
    }
    Ok(())
}

fn team_ledger(app: &AppState) -> PathBuf {
    app.org_dir().join("team_files.jsonl")
}

/// The office's own record of who changed the team's files. Only administrators see it.
fn team_line(app: &AppState, ctx: &Ctx, summary: &str, status: &str) -> std::io::Result<()> {
    let line = json!({ "unix_time": now_unix(), "proposal": "files", "user_id": ctx.user_id, "user": ctx.name, "summary": summary, "status": status });
    append_line(&team_ledger(app), &line)
}

/// One line in the person's own history for a change they made to files, and in the team's for team files.
pub(super) fn log_change(app: &AppState, ctx: &Ctx, team: bool, what: &str) {
    let line = format!("{}: {what}", if team { "Team files" } else { "My files" });
    audit_action(ctx, "files", &line, &json!({ "status": "done" }));
    if let Some(Err(e)) = team.then(|| team_line(app, ctx, &line, "done")) {
        crate::maya::log::error(&format!("the team's file history was not written: {e}"));
    }
}

/// This person's history, newest first. Administrators also get what others changed in the team's files.
pub(super) fn read_actions(app: &AppState, ctx: &Ctx, limit: usize) -> Vec<Value> {
    let newest = |file: &Path, keep: &dyn Fn(&Value) -> bool| -> Vec<Value> {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        text.lines().rev().filter_map(|l| serde_json::from_str(l).ok()).filter(keep).take(limit).collect()
    };
    let mut all = newest(&ctx.space.join("actions.jsonl"), &|_| true);
    if is_admin(app, ctx) {
        all.extend(newest(&team_ledger(app), &|l| l["user_id"] != ctx.user_id.as_str()));
        all.sort_by_key(|l| std::cmp::Reverse(l["unix_time"].as_u64()));
        all.truncate(limit);
    }
    all
}

/// Marks a team file. The mark goes back when the change can't be written down.
pub(super) fn mark(app: &AppState, ctx: &Ctx, base: &Path, rel: &str, conf: bool) -> Result<Value, Refusal> {
    let before = drive::confidential(base, rel);
    drive::set_confidential(base, rel, conf).map_err(|e| refuse(Status::BadRequest, &e))?;
    let line = format!("Team files: marked {} {}", if rel.is_empty() { "the whole drive" } else { rel }, if conf { "confidential" } else { "not confidential" });
    let own = |status: &str| app_action(&ctx.space, "files", &line, status, &Value::Null);
    if team_line(app, ctx, &line, "done").and_then(|()| own("done")).is_err() {
        // One of the two may have been written already.
        let _ = (team_line(app, ctx, &line, "failed"), own("failed"));
        drive::set_confidential(base, rel, before).map_err(|e| refuse(Status::Internal, &e))?;
        return Err(refuse(Status::Internal, "Not changed: the history of changes can't be written"));
    }
    Ok(json!({ "confidential": conf }))
}

pub(super) fn project_write(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: WriteReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.text.len() as u64 > drive::MAX_TEXT_BYTES {
        return Err(refuse(Status::BadRequest, "File too large"));
    }
    let base = project_base(app, ctx, &req.root)?;
    drive::resolve(&base, &req.path).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.root == "drive:team" && !is_admin(app, ctx) {
        let _one = drive::marks_lock();
        if drive::confidential(&base, &req.path) {
            return Err(refuse(Status::Forbidden, CONFIDENTIAL_EDIT));
        }
        drop(_one);
    }
    not_held(app, &base, &req.path)?;
    drive::write_text(&base, &req.path, &req.text, &req.expect).map_err(|e| refuse(Status::Conflict, &e))?;
    match req.root.as_str() {
        "" | "drive:my" | "drive:team" => log_change(app, ctx, req.root == "drive:team", &format!("changed {}", req.path)),
        folder => audit_action(ctx, "files", &format!("Code: changed {} in {folder}", req.path), &json!({ "status": "done" })),
    }
    Ok(json!({ "ok": true }))
}

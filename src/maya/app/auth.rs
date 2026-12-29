use super::*;

#[derive(Deserialize)]
pub(super) struct LoginReq {
    pub(super) name: String,
    pub(super) password: String,
}

pub(super) fn login<W: Write>(app: &AppState, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: LoginReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    let now = Instant::now();
    app.sync_accounts_from_disk();
    let checked = (|| {
        {
            let mut sessions = locked(&app.sessions)?;
            sessions.check_rate(&req.name, now).map_err(|_| refuse(Status::TooManyRequests, "Too many attempts. Wait a minute and try again"))?;
            // Counted before the check, so guesses sent at the same time can't all slip past the limit.
            sessions.fail(&req.name, now);
        }
        // The password check is slow on purpose: nobody else waits for it.
        let accounts = locked(&app.accounts)?.clone();
        let acc = accounts.verify(&req.name, &req.password).ok_or_else(|| refuse(Status::Unauthorized, "Wrong name or password"))?;
        locked(&app.sessions)?.unfail(&req.name);
        Ok(acc.clone())
    })();
    let res = checked.and_then(|acc| finish_sign_in(app, &acc));
    respond(w, res)
}

/// The password or passkey was right: start a session, or first email a sign-in code.
pub(super) fn finish_sign_in(app: &AppState, acc: &Account) -> Result<Value, Refusal> {
    let Some(email) = &acc.email else {
        return start_session(app, acc);
    };
    if app.offline.is_on() {
        return Err(refuse(Status::Unavailable, OFFLINE_NO_CODE));
    }
    let Some(mail) = &app.mail else {
        return Err(refuse(Status::Unavailable, "This account needs an emailed sign-in code, but email is not set up on this computer. Ask the person who runs this Maya server to set up email."));
    };
    let (ticket, code) = locked(&app.otp)?.begin(&acc.id, email, Instant::now()).map_err(otp_refusal)?;
    send_code(mail, email, &code)?;
    Ok(json!({ "otp_required": true, "ticket": ticket, "to": otp::mask(email) }))
}

#[derive(Deserialize)]
pub(super) struct NewAccount {
    pub(super) name: String,
    pub(super) password: String,
    pub(super) kind: String,
}

/// Stores a new account. `first` is first-run setup: allowed only while there are no accounts,
/// and an office first account becomes the administrator.
pub(super) fn add_account(app: &AppState, body: &[u8], first: bool) -> Result<Account, Refusal> {
    let req: NewAccount = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let kind = AccountKind::parse(&req.kind).ok_or_else(|| refuse(Status::BadRequest, "Account type must be office or personal"))?;
    let path = AppState::accounts_path(&app.root);
    let acc = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        if first && !accounts.accounts.is_empty() {
            return Err("ALREADY_EXISTS".into());
        }
        accounts.add(&req.name, kind, &req.password, 600_000)?;
        if first && kind == AccountKind::Office {
            if let Some(a) = accounts.find_mut(&req.name) {
                a.admin = true;
            }
        }
        accounts
            .find(&req.name)
            .cloned()
            .ok_or_else(|| "Account was not stored".to_string())
    })
    .map_err(|e| {
        if e == "ALREADY_EXISTS" {
            refuse(Status::Forbidden, "An account already exists")
        } else {
            refuse(Status::BadRequest, &e)
        }
    })?;
    app.record_accounts_mtime();
    Ok(acc)
}

pub(super) fn setup_first_account(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "First-run setup is allowed only from this computer"));
    }
    let acc = add_account(app, body, true)?;
    start_session(app, &acc)
}

/// Office administrators add accounts from Settings (before this, only `sri user add` could).
pub(super) fn accounts_add(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an office administrator can add accounts"));
    }
    let acc = add_account(app, body, false)?;
    Ok(json!({ "name": acc.name, "kind": acc.kind.as_str() }))
}

/// Names and types only; password hashes, emails and passkeys never leave the server.
pub(super) fn accounts_list(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an office administrator can see accounts"));
    }
    let accounts = lock(&app.accounts).map_err(|e| refuse(Status::Internal, &e))?;
    let list: Vec<Value> = accounts.accounts.iter().map(|a| json!({ "name": a.name, "kind": a.kind.as_str(), "admin": a.admin })).collect();
    Ok(json!({ "accounts": list }))
}

pub(super) fn change_password_route(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    #[derive(Deserialize)]
    struct PwReq {
        current: String,
        next: String,
    }
    let req: PwReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let now = Instant::now();
    {
        let mut s = locked(&app.sessions)?;
        s.check_rate(&ctx.name, now).map_err(|_| refuse(Status::TooManyRequests, "Too many attempts. Wait a minute and try again"))?;
        s.fail(&ctx.name, now);
    }
    let path = AppState::accounts_path(&app.root);
    if let Err(e) = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        accounts.change_password(&ctx.user_id, &req.current, &req.next)
    }) {
        if e != "Current password is wrong" {
            locked(&app.sessions)?.unfail(&ctx.name);
        }
        return Err(refuse(Status::BadRequest, &e));
    }
    locked(&app.sessions)?.unfail(&ctx.name);
    app.record_accounts_mtime();
    locked(&app.sessions)?.revoke_other_sessions(&ctx.user_id, &ctx.token);
    Ok(json!({ "ok": true }))
}

pub(super) fn preview_content_type(rel: &str) -> Option<&'static str> {
    let ext = rel.rsplit_once('.')?.1.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "pdf" => Some("application/pdf"),
        _ => None,
    }
}

pub(super) fn write_bytes_ct<W: Write>(w: &mut W, ct: &str, bytes: &[u8]) -> Result<(), String> {
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\n{SECURITY_HEADERS}Connection: close\r\n\r\n", bytes.len());
    w.write_all(head.as_bytes()).and_then(|()| w.write_all(bytes)).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub(super) fn record_confidential_download(app: &AppState, ctx: &Ctx, rel: &str) -> Result<(), Refusal> {
    let dir = app.org_dir();
    std::fs::create_dir_all(&dir).map_err(|_| refuse(Status::Internal, "Download blocked: could not record audit log"))?;
    let entry = json!({ "unix_time": now_unix(), "user": ctx.name, "path": rel });
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("confidential_downloads.jsonl"))
        .map_err(|_| refuse(Status::Internal, "Download blocked: could not record audit log"))?;
    writeln!(f, "{entry}").map_err(|_| refuse(Status::Internal, "Download blocked: could not record audit log"))
}

pub(super) fn start_session(app: &AppState, acc: &Account) -> Result<Value, Refusal> {
    let token = locked(&app.sessions)?.start(acc, Instant::now()).map_err(|e| {
        crate::maya::log::error(&format!("session start failed: {e:?}"));
        refuse(Status::Internal, "Sign-in failed; see server log")
    })?;
    Ok(json!({ "token": token, "name": acc.name, "kind": acc.kind.as_str() }))
}

/// What a person with an emailed sign-in code is told while Offline Lock is on.
pub(super) const OFFLINE_NO_CODE: &str = "Offline Lock is on, so no code can be sent. The person who switched it on, or an administrator, can run `sri offline off` on this computer with their password, and then start Maya again.";

pub(super) fn send_code(mail: &Mail, email: &str, code: &str) -> Result<(), Refusal> {
    mail.send_code(email, code).map_err(|e| {
        eprintln!("sign-in code not sent: {e}");
        refuse(Status::BadGateway, "Could not send the sign-in code. Check the connection and try again")
    })
}

pub(super) fn otp_refusal(e: OtpError) -> Refusal {
    match e {
        OtpError::Expired => refuse(Status::Unauthorized, "This code has expired. Sign in again"),
        OtpError::WrongCode { left } => refuse(Status::Unauthorized, &format!("Wrong code. {left} {} left", if left == 1 { "try" } else { "tries" })),
        OtpError::TooSoon { wait_secs } => refuse(Status::TooManyRequests, &format!("Wait {wait_secs} s before asking for a new code")),
        OtpError::TooManySends => refuse(Status::TooManyRequests, "Too many codes sent. Sign in again later"),
        OtpError::Internal(e) => {
            eprintln!("sign-in code: {e}");
            refuse(Status::Internal, "Sign-in failed; see server log")
        }
    }
}

#[derive(Deserialize)]
pub(super) struct OtpReq {
    pub(super) ticket: String,
    #[serde(default)]
    pub(super) code: String,
}

pub(super) fn otp_verify(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: OtpReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let id = locked(&app.otp)?.verify(&req.ticket, &req.code, Instant::now()).map_err(otp_refusal)?;
    let acc = locked(&app.accounts)?.by_id(&id).cloned().ok_or_else(|| refuse(Status::NotFound, "Account not found"))?;
    start_session(app, &acc)
}

pub(super) fn otp_resend(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: OtpReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if app.offline.is_on() {
        return Err(refuse(Status::Unavailable, OFFLINE_NO_CODE));
    }
    let mail = app.mail.as_ref().ok_or_else(|| refuse(Status::Unavailable, "Sign-in codes are not set up on this computer"))?;
    let (email, code) = locked(&app.otp)?.resend(&req.ticket, Instant::now()).map_err(otp_refusal)?;
    send_code(mail, &email, &code)?;
    Ok(json!({ "ok": true, "to": otp::mask(&email) }))
}


fn offline_view(app: &AppState, ctx: &Ctx) -> Value {
    app.sync_accounts_from_disk();
    let accounts = app.accounts.lock().ok();
    match accounts.as_ref().and_then(|a| a.by_id(&ctx.user_id).map(|acc| (acc, &**a))) {
        Some((acc, store)) => gateway::lock_view(&app.root, &app.offline, acc, store),
        None => json!({ "on": app.offline.is_on(), "by_me": false, "may_unlock": false }),
    }
}

#[derive(Deserialize)]
struct OfflineReq {
    on: bool,
}

/// Switches Offline Lock. Anyone signed in may switch it on; off follows `may_unlock`.
pub(super) fn set_offline(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: OfflineReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    app.sync_accounts_from_disk();
    {
        let accounts = locked(&app.accounts)?;
        let who = accounts.by_id(&ctx.user_id).ok_or_else(|| refuse(Status::Unauthorized, "Your session has ended. Please sign in again"))?;
        gateway::switch_lock(&app.root, &app.offline, req.on, who, &accounts, "page").map_err(|e| {
            if req.on { refuse(Status::Internal, &e) } else { refuse(Status::Forbidden, &e) }
        })?;
    }
    // Goals that waited for the internet are tried at once, and their count starts again.
    if !req.on {
        if let Err(e) = crate::maya::later::lock_off(&ctx.space, i64::try_from(now_unix()).unwrap_or(0)) {
            crate::maya::log::error(&e);
        }
    }
    // Both windows hear it within a second through the live feed.
    if let Ok(mut m) = app.mics.lock() {
        m.version += 1;
    }
    app.mics_changed.notify_all();
    Ok(offline_view(app, ctx))
}

pub(super) fn me(app: &AppState, ctx: &Ctx) -> Value {
    let features: &[&str] = match ctx.kind {
        AccountKind::Office => &["goals", "chat", "drive", "ide", "canvas", "hub", "models"],
        AccountKind::Personal => &["chat", "goals", "code", "drive", "models"],
    };
    json!({
        "name": ctx.name,
        "kind": ctx.kind.as_str(),
        "flagged": ctx.flagged,
        "features": features,
        "models": provider_router::describe(ctx.kind),
        "python": app.python().is_some(),
        "voice": app.voice_on.load(Ordering::Relaxed),
        "mic": app.mic_on(&ctx.user_id),
        "wake": app.wake_chosen(ctx),
        "can_set_up": may_set_up(app, ctx).is_ok(),
        "first_run": may_change_online(app, ctx).is_ok() && !run_mode::chosen(&app.root, ctx.kind, &ctx.space),
        "pictures": app.pictures(),
        "ready_goals": goals::ready_goals(ctx),
        "local_files": app.local_files,
        "admin": is_admin(app, ctx),
        "cloud": online_key(app, ctx).map(|k| k.label),
        "run_mode": run_mode::load(&app.root, ctx.kind, &ctx.space).mode,
        "gpu_error": app.gpu_error.lock().ok().and_then(|g| g.clone()),
        "offline": offline_view(app, ctx),
        "passkey_origin": app.origin,
        "passkeys": app.accounts.lock().ok().and_then(|a| a.by_id(&ctx.user_id).map(|acc| acc.passkeys.len())).unwrap_or(0),
    })
}


// ---------- passkeys ----------

pub(super) fn locked<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>, Refusal> {
    lock(m).map_err(|e| refuse(Status::Internal, &e))
}

pub(super) fn passkey_origin(app: &AppState) -> Result<&str, Refusal> {
    app.origin.as_deref().ok_or_else(|| refuse(Status::NotFound, "Passkeys need Maya on this computer (open it at http://localhost)"))
}

pub(super) fn b64(field: &str, v: &str) -> Result<Vec<u8>, Refusal> {
    passkey::unb64url(v).ok_or_else(|| refuse(Status::BadRequest, &format!("{field} is not base64url")))
}

pub(super) fn passkey_register_begin(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    passkey_origin(app)?;
    if ctx.kind != AccountKind::Personal {
        return Err(refuse(Status::Forbidden, "Office accounts sign in through the company; passkeys are for personal accounts"));
    }
    let challenge = locked(&app.challenges)?.issue(Purpose::Register(ctx.user_id.clone()), Instant::now()).map_err(|e| refuse(Status::Unavailable, &e))?;
    Ok(json!({ "challenge": challenge, "rp_id": passkey::RP_ID, "user_id": passkey::b64url(ctx.user_id.as_bytes()), "name": ctx.name }))
}

#[derive(Deserialize)]
pub(super) struct RegisterReq {
    pub(super) id: String,
    pub(super) public_key: String,
    pub(super) alg: i64,
    pub(super) client_data: String,
    pub(super) authenticator_data: String,
}

pub(super) fn passkey_register_finish(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let origin = passkey_origin(app)?;
    if ctx.kind != AccountKind::Personal {
        return Err(refuse(Status::Forbidden, "Office accounts sign in through the company; passkeys are for personal accounts"));
    }
    let req: RegisterReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let bad = |e: String| refuse(Status::BadRequest, &format!("Passkey not added: {e}"));
    let client = b64("client_data", &req.client_data)?;
    let challenge = passkey::client_challenge(&client, "webauthn.create", origin).map_err(bad)?;
    if locked(&app.challenges)?.take(&challenge, Instant::now()) != Some(Purpose::Register(ctx.user_id.clone())) {
        return Err(bad("the request expired; try again".into()));
    }
    passkey::check_auth_data(&b64("authenticator_data", &req.authenticator_data)?).map_err(bad)?;
    let pk = passkey::new_passkey(&req.id, &b64("public_key", &req.public_key)?, req.alg).map_err(bad)?;
    let path = AppState::accounts_path(&app.root);
    let n = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        let acc = accounts.by_id_mut(&ctx.user_id).ok_or_else(|| "Account not found".to_string())?;
        if acc.passkeys.iter().any(|p| p.id == pk.id) {
            return Err("this passkey is already added".into());
        }
        if acc.passkeys.len() >= passkey::MAX_PER_ACCOUNT {
            return Err(format!("at most {} passkeys per account", passkey::MAX_PER_ACCOUNT));
        }
        acc.passkeys.push(pk);
        Ok(acc.passkeys.len())
    })
    .map_err(bad)?;
    app.record_accounts_mtime();
    Ok(json!({ "passkeys": n }))
}

#[derive(Deserialize)]
pub(super) struct PasskeyBeginReq {
    pub(super) name: String,
}

pub(super) fn passkey_login_begin(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    passkey_origin(app)?;
    app.sync_accounts_from_disk();
    let req: PasskeyBeginReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let name = req.name.trim().to_ascii_lowercase();
    locked(&app.sessions)?.check_rate(&name, Instant::now()).map_err(|_| refuse(Status::TooManyRequests, "Too many attempts. Wait a minute and try again"))?;
    // shortcut: an empty list for unknown names still tells a local caller which names have passkeys;
    // fine on a single-user laptop, return decoy ids before exposing Maya on a network.
    let allow: Vec<String> = locked(&app.accounts)?
        .find(&name)
        .filter(|a| a.kind == AccountKind::Personal)
        .map(|a| a.passkeys.iter().map(|p| p.id.clone()).collect())
        .unwrap_or_default();
    let challenge = locked(&app.challenges)?.issue(Purpose::Login(name), Instant::now()).map_err(|e| refuse(Status::Unavailable, &e))?;
    Ok(json!({ "challenge": challenge, "rp_id": passkey::RP_ID, "allow": allow }))
}

#[derive(Deserialize)]
pub(super) struct PasskeyFinishReq {
    pub(super) name: String,
    pub(super) id: String,
    pub(super) client_data: String,
    pub(super) authenticator_data: String,
    pub(super) signature: String,
}

pub(super) fn passkey_login_finish(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let origin = passkey_origin(app)?;
    let req: PasskeyFinishReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let name = req.name.trim().to_ascii_lowercase();
    let now = Instant::now();
    {
        let mut s = locked(&app.sessions)?;
        s.check_rate(&name, now).map_err(|_| refuse(Status::TooManyRequests, "Too many attempts. Wait a minute and try again"))?;
        s.fail(&name, now);
    }
    let (client, auth, sig) = (b64("client_data", &req.client_data)?, b64("authenticator_data", &req.authenticator_data)?, b64("signature", &req.signature)?);

    app.sync_accounts_from_disk();
    let (user_id, count) = {
        let accounts = locked(&app.accounts)?;
        let checked = (|| -> Result<(String, u32), String> {
            let challenge = passkey::client_challenge(&client, "webauthn.get", origin)?;
            if locked(&app.challenges).map_err(|r| r.body.to_string())?.take(&challenge, now) != Some(Purpose::Login(name.clone())) {
                return Err("challenge expired or not for this name".into());
            }
            let acc = accounts.find(&name).filter(|a| a.kind == AccountKind::Personal).ok_or("no such personal account")?;
            let pk = acc.passkeys.iter().find(|p| p.id == req.id).ok_or("unknown passkey")?;
            let count = passkey::verify_assertion(pk, &auth, &client, &sig)?;
            Ok((acc.id.clone(), count))
        })();
        match checked {
            Ok(v) => v,
            Err(e) => {
                eprintln!("passkey sign-in refused: {e}");
                return Err(refuse(Status::Unauthorized, "Passkey sign-in failed"));
            }
        }
    };
    let path = AppState::accounts_path(&app.root);
    let acc = AccountStore::update_locked(&path, &app.accounts, |accounts| {
        let acc = accounts.by_id_mut(&user_id).ok_or_else(|| "Account not found".to_string())?;
        let pk = acc.passkeys.iter_mut().find(|p| p.id == req.id).ok_or_else(|| "unknown passkey".to_string())?;
        if !((count == 0 && pk.sign_count == 0) || count > pk.sign_count) {
            return Err("replayed assertion".to_string());
        }
        pk.sign_count = count;
        Ok(acc.clone())
    })
    .map_err(|_| refuse(Status::Unauthorized, "Passkey sign-in failed"))?;
    locked(&app.sessions)?.unfail(&name);
    app.record_accounts_mtime();
    finish_sign_in(app, &acc)
}

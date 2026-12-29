use super::*;

// ---------- office: hub, Vak, Neel ----------

#[derive(Deserialize)]
pub(super) struct ChannelReq {
    pub(super) name: String,
}

pub(super) fn hub_create(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    let req: ChannelReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let _g = app.hub_lock.lock().map_err(|_| refuse(Status::Internal, "hub lock poisoned"))?;
    hub::create_channel(&app.org_dir(), req.name.trim()).map(|c| json!({ "channels": c })).map_err(|e| refuse(Status::BadRequest, &e))
}

#[derive(Deserialize)]
pub(super) struct PostReq {
    pub(super) channel: String,
    pub(super) text: String,
}

pub(super) fn hub_post(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: PostReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let _g = app.hub_lock.lock().map_err(|_| refuse(Status::Internal, "hub lock poisoned"))?;
    hub::post(&app.org_dir(), &req.channel, &ctx.name, &req.text).map(|m| json!(m)).map_err(|e| refuse(Status::BadRequest, &e))
}

#[derive(Deserialize)]
pub(super) struct RulesReq {
    pub(super) rules: Vec<Rule>,
}

pub(super) fn rules_save(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an office administrator can change company rules"));
    }
    let req: RulesReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let bad = |s: &str| s.trim().is_empty() || s.len() > 120;
    if req.rules.len() > 100 || req.rules.iter().any(|r| bad(&r.id) || bad(&r.title) || r.source.len() > 200) {
        return Err(refuse(Status::BadRequest, "Up to 100 rules, each with an id and a title (max 120 characters)"));
    }
    PolicyService::save_rules(&app.org_dir(), &req.rules).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(json!({ "rules": req.rules }))
}

#[derive(Deserialize)]
pub(super) struct TermsReq {
    pub(super) terms: Vec<String>,
}

pub(super) fn terms_save(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an office administrator can change private terms"));
    }
    let req: TermsReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let terms: Vec<String> = req.terms.iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect();
    if terms.len() > 200 || terms.iter().any(|t| t.len() > 60) {
        return Err(refuse(Status::BadRequest, "Up to 200 terms of at most 60 characters"));
    }
    let json = serde_json::to_string(&terms).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    crate::maya::save_file(&app.org_dir().join("terms.json"), json).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    Ok(json!({ "terms": terms }))
}

pub(super) fn team_status(app: &AppState) -> Result<Value, Refusal> {
    let office: Vec<(String, String)> = lock(&app.accounts)
        .map_err(|e| refuse(Status::Internal, &e))?
        .accounts
        .iter()
        .filter(|a| a.kind == AccountKind::Office)
        .map(|a| (a.name.clone(), a.id.clone()))
        .collect();
    let boards: Vec<(String, Preferences)> = office
        .into_iter()
        .filter_map(|(name, id)| PreferenceService::load(&space_dir(&app.root, AccountKind::Office, &id).join("leaderboard.json")).ok().map(|b| (name, b)))
        .collect();
    let (agents, found) = PolicyService::team_conflicts(&boards);
    // Only what needs a person: which agents are in conflict and why. Scores and tone weights stay on the server.
    let conflicts: Vec<Value> = found.iter().map(|(agent, cause)| json!({ "agent": agent, "cause": cause.replace('_', " ") })).collect();
    Ok(json!({ "agents": agents, "conflicts": conflicts }))
}

/// The user's own desktop-action history, newest first.
#[derive(Deserialize)]
pub(super) struct HudConfirm {
    pub(super) proposal: String,
    pub(super) summary: String,
    pub(super) expires_in: u64,
}

#[derive(Deserialize)]
pub(super) struct HudReq {
    pub(super) phase: String,
    #[serde(default)]
    pub(super) caption: String,
    #[serde(default)]
    pub(super) confirm: Option<HudConfirm>,
    /// The window was double-clicked: fold it into the floating sign.
    #[serde(default)]
    pub(super) fold: bool,
}

/// The "Ask Maya" window reports its state for the status pill and collects the pill's clicks.
pub(super) fn hud_report(app: &AppState, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "The status pill works only when Maya runs on this laptop"));
    }
    let req: HudReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let confirm = req.confirm.as_ref().map(|c| (c.proposal.as_str(), c.summary.as_str(), c.expires_in));
    // Idle, the last words said stay in the window; on the screen they would never go away.
    let caption = if req.phase == "ready" { "" } else { &req.caption };
    // The window doesn't know yet that the wake word was heard; a card of its own still comes first.
    let wake = app.wake_pill().filter(|(p, _)| confirm.is_none() && (*p != "mic_error" || req.phase == "ready"));
    let (phase, caption) = wake.as_ref().map_or((req.phase.as_str(), caption), |(p, c)| (*p, c));
    if req.fold {
        crate::maya::hud::press_fold();
    }
    let (stop, decided) = crate::maya::hud::report(phase, caption, confirm).map_err(|e| refuse(Status::BadRequest, &e))?;
    let decide: Vec<Value> = decided.into_iter().map(|(proposal, allow)| json!({ "proposal": proposal, "allow": allow })).collect();
    Ok(json!({ "stop": stop, "decide": decide }))
}

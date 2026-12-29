use super::*;
use crate::budget::Fits;

/// "Try the graphics card again": reloads the model once the card is back, without restarting Maya.
pub(super) fn retry_gpu(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Result<Value, Refusal> {
    // A reload pauses everyone's answers, so in the office only an administrator may start one.
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can reload the model"));
    }
    let e = engine.ok_or_else(|| refuse(Status::Unavailable, "No model is loaded"))?;
    // Waits its turn: answers already running finish first.
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse(Status::Unavailable, &e))?;
    let res = st.ensure_loaded().and_then(|()| st.retry_gpu());
    app.note_engine(&st);
    drop(st);
    res.map(|()| json!({ "ok": true })).map_err(|e| refuse(Status::Conflict, &e))
}

// ---------- models ----------

#[derive(Deserialize)]
pub(super) struct ModelId {
    pub(super) id: String,
}

#[derive(Deserialize)]
pub(super) struct ModelFolder {
    pub(super) path: String,
}

/// The model is shared by everyone, so in the office only an administrator changes it.
pub(super) fn may_change_models(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can change the model"));
    }
    Ok(())
}

/// How a model that is on the disk already fits.
pub(super) fn badge(by_size: Fits, e: &models::ModelEntry) -> Fits {
    match by_size {
        _ if e.fit == Some(models::Fit::WontFit) => Fits::TooLarge,
        // Models of small experts keep more in memory than the general rule allows.
        Fits::SsdSlow | Fits::TooLarge if e.runs_from == Some(models::RunsFrom::Memory) => Fits::SpillsRam,
        // The space for a download doesn't matter any more.
        Fits::TooLarge => Fits::SsdSlow,
        f => f,
    }
}

/// A busy model is loaded.
fn is_loaded(engine: Option<&Engine>) -> bool {
    engine.is_some_and(|e| e.try_lock().map_or(true, |st| st.engine().is_ok()))
}

/// What this computer can run, with what is free at this moment.
pub(super) fn capacity_now(app: &AppState, engine: Option<&Engine>) -> crate::budget::Capacity {
    let disk = app.models_dir().unwrap_or_else(|| app.root.clone());
    crate::budget::capacity(&crate::budget::this_machine(&disk, is_loaded(engine)))
}

pub(super) fn model_list(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Value {
    let mut list = models::discover(&app.root, app.models_dir().as_deref());
    models::add_fit(&mut list);
    let current = app.current_model.lock().ok().and_then(|c| c.clone());
    let loaded = is_loaded(engine);
    let room = capacity_now(app, engine);
    let note = app.card_note.lock().ok().and_then(|n| n.clone());
    let rows: Vec<Value> = list
        .iter()
        .map(|(e, dir)| {
            let mut row = json!(e);
            let in_use = current.as_deref().is_some_and(|c| models::same_folder(c, dir));
            row["in_use"] = json!(in_use);
            row["loaded"] = json!(in_use && loaded);
            row["fits"] = json!(badge(room.fits(crate::local_model::card_bytes(dir, e.bytes)), e));
            row["note"] = json!(note.as_ref().filter(|_| in_use && loaded));
            row["speed"] = json!(app.speeds.lock().ok().and_then(|s| s.of(dir)));
            row
        })
        .collect();
    json!({
        "models": rows,
        "can_change": may_change_models(app, ctx).is_ok(),
        "can_download": app.local_files,
        "idle_minutes": app.setup().idle_minutes,
        "address": app.origin.as_ref().map(|o| format!("{o}/v1")),
    })
}

/// Maya starts with this model next time.
pub(super) fn remember_model(app: &AppState, dir: &Path) {
    let mut saved = setup::load(&app.root);
    saved.model = Some(dir.to_path_buf());
    if let Err(e) = setup::save(&app.root, &saved) {
        crate::maya::log::error(&e);
    }
}

// ---------- setting up this computer ----------

/// The setup names a program Maya runs. Where an office shares this computer, only its
/// administrator chooses that.
pub(super) fn may_set_up(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    let office = app.accounts.lock().map_or(true, |a| a.accounts.iter().any(|a| a.kind == AccountKind::Office));
    if !app.local_files || (office && !is_admin(app, ctx)) {
        return Err(refuse(Status::Forbidden, "Only the administrator can set up this computer, and only on the computer Maya runs on"));
    }
    Ok(())
}

pub(super) fn setup_view(app: &AppState, ctx: &Ctx) -> Value {
    if may_set_up(app, ctx).is_err() {
        return json!({ "can_change": false });
    }
    let (now, models_dir) = (app.setup(), app.models_dir());
    let show = |p: &Path| p.display().to_string();
    json!({
        "can_change": true,
        "python": now.python.as_deref().map(show),
        "models_dir": models_dir.as_deref().map(show),
        "voice": now.voice.as_deref().map(show),
        "llama": now.llama.as_deref().map(show),
        "llamas": setup::find_llama(models_dir.as_deref()).iter().map(|p| show(p)).collect::<Vec<_>>(),
        "packages": now.python.as_deref().and_then(|p| setup::packages(p).ok()),
        "pythons": setup::find_pythons(models_dir.as_deref()).iter().map(|p| show(p)).collect::<Vec<_>>(),
        "voices": models_dir.iter().flat_map(|d| setup::find_voices(d)).map(|p| show(&p)).collect::<Vec<_>>(),
    })
}

#[derive(Deserialize)]
pub(super) struct SetupReq {
    #[serde(default)]
    pub(super) python: String,
    #[serde(default)]
    pub(super) models_dir: String,
    #[serde(default)]
    pub(super) voice: String,
    #[serde(default)]
    pub(super) llama: String,
}

/// Checks each part, saves them and uses them at once. Nothing is installed.
pub(super) fn save_setup(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_set_up(app, ctx)?;
    let bad = |e: String| refuse(Status::BadRequest, &e);
    let req: SetupReq = parse(body).map_err(bad)?;
    let python = setup::typed(&req.python).map_err(|e| bad(format!("Python: {e}")))?;
    let models_dir = setup::typed(&req.models_dir).map_err(|e| bad(format!("Models folder: {e}")))?;
    let voice = setup::typed(&req.voice).map_err(|e| bad(format!("Speech model: {e}")))?;
    if models_dir.as_ref().is_some_and(|d| !d.is_dir()) {
        return Err(bad("Models folder: there is no such folder".into()));
    }
    let llama = setup::typed(&req.llama).map_err(|e| bad(format!("llama.cpp: {e}")))?;
    if llama.as_deref().is_some_and(|p| !setup::is_llama(p)) {
        return Err(bad("llama.cpp: choose the file called llama-server.exe".into()));
    }
    let packages = python.as_deref().map(setup::packages).transpose().map_err(bad)?;
    if let Some(dir) = &voice {
        if !setup::is_voice(dir) {
            return Err(bad("Speech model: no Whisper model was found in that folder".into()));
        }
        if !packages.is_some_and(|p| p.voice) {
            return Err(bad("Speech needs a Python that has the packages torch, transformers and numpy. Maya installs nothing by itself".into()));
        }
    }
    let new = Setup { python, models_dir, voice, llama, ..setup::load(&app.root) };
    setup::save(&app.root, &new).map_err(|e| refuse(Status::Internal, &e))?;
    app.use_setup(new);
    Ok(setup_view(app, ctx))
}

/// Projects' own Pythons only for whoever may choose which program Maya runs.
pub(super) fn pythons_for(app: &AppState, ctx: &Ctx) -> Vec<PathBuf> {
    setup::find_pythons(app.models_dir().filter(|_| may_set_up(app, ctx).is_ok()).as_deref())
}

pub(super) fn voice_python_ready(app: &AppState, ctx: &Ctx) -> Option<PathBuf> {
    if let Some(p) = app.setup().python {
        if setup::packages(&p).is_ok_and(|k| k.voice) {
            return Some(p);
        }
    }
    pythons_for(app, ctx).into_iter().find(|p| setup::packages(p).is_ok_and(|k| k.voice))
}

pub(super) fn voice_setup_view(app: &AppState, ctx: &Ctx) -> Value {
    let now = app.setup();
    let models_dir = app.models_dir();
    let show = |p: &Path| p.display().to_string();
    let voices: Vec<String> = models_dir
        .iter()
        .flat_map(|d| setup::find_voices(d))
        .map(|p| show(&p))
        .collect();
    let can_probe = may_set_up(app, ctx).is_ok();
    let python_ready = app.local_files
        && if can_probe {
            now.python.as_deref().and_then(|p| setup::packages(p).ok()).is_some_and(|k| k.voice) || !pythons_for(app, ctx).is_empty()
        } else {
            now.python.is_some()
        };
    json!({
        "can_change": app.local_files && (can_probe || !voices.is_empty()),
        "voice": now.voice.as_deref().map(show),
        "voices": voices,
        "python_ready": python_ready,
    })
}

#[derive(Deserialize)]
pub(super) struct VoiceSetupReq {
    #[serde(default)]
    pub(super) voice: String,
}

/// Any signed-in local user can pick a discovered Whisper speech model folder; only setup admins
/// may supply arbitrary paths, probe Python environments, or change `current.python`.
pub(super) fn save_voice_setup(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Speech setup is only available on the computer Maya runs on"));
    }
    let bad = |e: String| refuse(Status::BadRequest, &e);
    let req: VoiceSetupReq = parse(body).map_err(bad)?;
    let voice = setup::typed(&req.voice).map_err(|e| bad(format!("Speech model: {e}")))?;
    let can_admin_setup = may_set_up(app, ctx).is_ok();
    let mut current = setup::load(&app.root);
    if let Some(dir) = &voice {
        if !can_admin_setup {
            let allowed: Vec<PathBuf> = app.models_dir().into_iter().flat_map(|d| setup::find_voices(&d)).collect();
            let dir_c = std::fs::canonicalize(dir).ok();
            let ok = dir_c.as_ref().is_some_and(|dc| allowed.iter().any(|a| std::fs::canonicalize(a).ok().as_ref() == Some(dc)));
            if !ok {
                return Err(refuse(Status::Forbidden, "Only an administrator can choose a speech model outside the models folder"));
            }
        }
        if !setup::is_voice(dir) {
            return Err(bad("Speech model: no Whisper model was found in that folder".into()));
        }
        if can_admin_setup {
            let py = voice_python_ready(app, ctx)
                .ok_or_else(|| bad("Speech needs a Python with torch, transformers and numpy. Ask the administrator to set Python in Settings.".into()))?;
            if current.python.is_none() {
                current.python = Some(py);
            }
        } else if current.python.is_none() {
            return Err(refuse(Status::Forbidden, "Ask an administrator to configure Python in Settings first."));
        }
    }
    current.voice = voice;
    setup::save(&app.root, &current).map_err(|e| refuse(Status::Internal, &e))?;
    app.use_setup(current);
    Ok(voice_setup_view(app, ctx))
}

pub(super) fn find_model(app: &AppState, id: &str) -> Result<PathBuf, Refusal> {
    let (_, dir) = models::discover(&app.root, app.models_dir().as_deref())
        .into_iter()
        .find(|(e, _)| e.id == id)
        .ok_or_else(|| refuse(Status::NotFound, "No such model"))?;
    // Said before the model in use is given up for one that can't start.
    if !crate::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(&dir) && crate::local_model::program().is_none() {
        return Err(refuse(Status::Conflict, crate::local_model::NO_PROGRAM));
    }
    Ok(dir)
}

pub(super) fn kept(app: &AppState) -> Result<(), Refusal> {
    app.engine_queue.open_to(None).map_err(|e| refuse(Status::Conflict, &e))
}

/// Too little memory is something the person can change, so it is said. Other reasons can hold paths: they stay in the log.
pub(super) fn switch_error(why: &str, now: &str) -> String {
    if why.starts_with(crate::local_model::LOW_MEMORY) {
        let why = why.split(". The earlier model").next().unwrap_or(why).trim_end_matches('.');
        return format!("That model couldn't be used, {now}. {why}.");
    }
    format!("That model couldn't be used, {now}. See the log for details.")
}

/// Puts another model in use. The caller holds the model, so running answers have finished.
pub(super) fn switch_held(app: &AppState, st: &mut TefqServerState, dir: &Path, id: &str) -> Result<(), Refusal> {
    let res = st.switch_model(dir, |engine| engine.check());
    if res.is_ok() {
        st.rename(id);
    }
    app.note_engine(st);
    if let Ok(mut current) = app.current_model.lock() {
        *current = st.engine().is_ok().then(|| st.model_dir().to_path_buf());
    }
    // Before the model is free again, so no waiting picture reaches the wrong one.
    app.match_encoders();
    if let Some(h) = &app.harness {
        h.set_promoted_off(app.model_changed());
    }
    let has_model = st.engine().is_ok();
    res.map_err(|e| {
        crate::maya::log::error(&format!("model switch failed: {e}"));
        let now = if has_model { "so the earlier one is still in place" } else { "and no other model is loaded" };
        refuse(Status::Conflict, &switch_error(&e, now))
    })
}

/// Adds the way online to a refusal for too little memory, in words and as fields a program can read.
pub(super) fn or_online(r: Refusal, locked: bool, confidential: bool) -> Refusal {
    match r.body["error"].as_str() {
        Some(e) if e.contains(crate::local_model::LOW_MEMORY) => {
            let offer = crate::maya::board::system2::System2::offer(locked, confidential);
            Refusal { status: r.status, body: json!({ "error": format!("{e}{offer}"), "reason": "low_memory", "online": !offer.is_empty() }) }
        }
        _ => r,
    }
}

/// Another app asked for a model by name. The owner's choice for the next start stays as it is.
pub(crate) fn switch_for_api(app: &AppState, st: &mut TefqServerState, id: &str) -> Result<(), Refusal> {
    app.sync_accounts_from_disk();
    // The API has no accounts, and in an office only an administrator changes the model.
    if app.accounts.lock().map_or(true, |a| a.accounts.iter().any(|a| a.kind == AccountKind::Office)) {
        return Err(refuse(Status::Forbidden, "On an office computer only an administrator changes the model, in Maya. Ask for the model \"maya\" to use the one that is loaded"));
    }
    kept(app)?;
    // A goal thinks in several steps and stops when its model is gone.
    if app.goals.lock().map_or(true, |g| g.values().any(|r| r.running)) {
        return Err(refuse(Status::Conflict, "A goal is working with the model in use. Ask for the model \"maya\" to use that one, or try again when the goal is done"));
    }
    switch_held(app, st, &find_model(app, id)?, id)
}

pub(super) fn use_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: ModelId = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let dir = find_model(app, &req.id)?;
    kept(app)?;
    let e = engine.ok_or_else(|| refuse(Status::Unavailable, "No model is loaded"))?;
    // Waits its turn: answers already running finish first.
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse(Status::Unavailable, &e))?;
    kept(app)?;
    switch_held(app, &mut st, &dir, &req.id).map_err(|r| or_online(r, app.offline.is_on(), false))?;
    drop(st);
    remember_model(app, &dir);
    Ok(json!({ "ok": true }))
}

/// Gives the model's memory back. The next answer loads it again.
pub(super) fn unload_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    kept(app)?;
    let e = engine.ok_or_else(|| refuse(Status::Unavailable, "No model is loaded"))?;
    let mut st = acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true).map_err(|e| refuse(Status::Unavailable, &e))?;
    kept(app)?;
    app.free_memory(&mut st);
    Ok(json!({ "ok": true }))
}

#[derive(Deserialize)]
pub(super) struct Idle {
    pub(super) minutes: u32,
}

pub(super) fn set_idle(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: Idle = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.minutes > 1_440 {
        return Err(refuse(Status::BadRequest, "Choose at most a day"));
    }
    let mut saved = setup::load(&app.root);
    saved.idle_minutes = req.minutes;
    setup::save(&app.root, &saved).map_err(|e| refuse(Status::Internal, &e))?;
    if let Ok(mut now) = app.setup.lock() {
        now.idle_minutes = req.minutes;
    }
    Ok(json!({ "ok": true }))
}

#[derive(Deserialize)]
pub(super) struct DeleteModel {
    pub(super) id: String,
    /// Typed by the user to confirm.
    pub(super) name_again: String,
}

pub(super) fn delete_model(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Models can be deleted only on the computer Maya runs on"));
    }
    let req: DeleteModel = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    // The model used before a big one has to be there afterwards.
    kept(app)?;
    // A conversion may be reading it.
    if lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?.running {
        return Err(busy());
    }
    // Held until the files are gone, so nobody can start using the model in between.
    let _held = engine.map(|e| acquire_engine(&app.engine_queue, Some(&app.waiting), e, |_| true)).transpose().map_err(|e| refuse(Status::Unavailable, &e))?;
    kept(app)?;
    if lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?.running {
        return Err(busy());
    }
    let current = app.current_model.lock().ok().and_then(|c| c.clone());
    models::delete(&app.root, app.models_dir().as_deref(), &req.id, &req.name_again, current.as_deref())
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse(Status::Conflict, &e))
}

pub(super) fn add_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    // A folder path means this computer, so it is accepted only when Maya serves this computer.
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Models can be added only on the computer Maya runs on"));
    }
    let req: ModelFolder = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    models::add(&app.root, app.models_dir().as_deref(), &req.path)
        .map(|id| json!({ "id": id }))
        .map_err(|e| refuse(Status::BadRequest, &e))
}

pub(super) fn remove_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let req: ModelId = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    models::forget(&app.root, app.models_dir().as_deref(), &req.id)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse(Status::BadRequest, &e))
}

pub(super) fn hardware(app: &AppState) -> Value {
    let d = crate::doctor::DoctorEngine::probe();
    let mb = |b: usize| b / (1024 * 1024);
    let on_cpu = app.gpu_error.lock().ok().and_then(|g| g.clone());
    json!({
        "gpu": d.memory.total_vram_bytes > 0,
        "vram_mb": mb(d.memory.total_vram_bytes),
        "vram_free_mb": mb(d.memory.free_vram_bytes),
        "ram_mb": mb(d.memory.total_ram_bytes),
        "ram_free_mb": mb(d.memory.free_ram_bytes),
        "cpu_threads": d.cpu.logical_cores,
        "device": if on_cpu.is_some() { "processor" } else { "graphics card" },
        "warnings": d.warnings,
    })
}

// ---------- model downloads ----------

/// Downloading writes to this computer, so it needs the same rights as adding a folder.
pub(super) fn may_download(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Models can be downloaded only on the computer Maya runs on"));
    }
    if run_mode::load(&app.root, ctx.kind, &ctx.space).no_internet {
        return Err(refuse(Status::Conflict, "\"No internet at all\" is on, so nothing can be downloaded"));
    }
    Ok(())
}

/// Where downloads and converted models go: beside the model in use, so they are listed.
pub(super) fn model_home(app: &AppState) -> PathBuf {
    app.models_dir().unwrap_or_else(|| app.root.join("models"))
}

pub(super) fn busy() -> Refusal {
    refuse(Status::Conflict, "A download or conversion is already running")
}

#[derive(Deserialize)]
pub(super) struct Wanted {
    pub(super) repo: String,
    /// Empty: only show what the repository has.
    #[serde(default)]
    pub(super) variant: String,
}

/// Asks the site which models a repository holds and how large they are. Nothing is downloaded
/// until the user agrees to one of them.
pub(super) fn download_check(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_download(app, ctx)?;
    let req: Wanted = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let repo = req.repo.trim();
    let found = download::list(&*app.fetch, repo).map_err(|e| refuse(Status::BadGateway, &e))?;
    if req.variant.is_empty() {
        let rows: Vec<Value> = found.iter().map(|v| json!({ "name": v.name, "bytes": v.bytes, "runs_from": models::runs_from_here(v.bytes) })).collect();
        return Ok(json!({ "variants": rows }));
    }
    let variant = found.into_iter().find(|v| v.name == req.variant).ok_or_else(|| refuse(Status::NotFound, "That repository has no such model"))?;
    let home = model_home(app);
    std::fs::create_dir_all(&home).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    let free = download::free_bytes(&home);
    let needed = download::still_needed(repo, &variant, &home.join(variant.folder())).map_err(|e| refuse(Status::Conflict, &e))?;
    download::check_room(free, needed).map_err(|e| refuse(Status::Conflict, &e))?;
    let token = hex(&random_bytes(16).map_err(|e| refuse(Status::Internal, &e))?);
    let answer = json!({ "bytes": variant.bytes, "needed": needed, "free_bytes": free, "checkable": variant.checkable(), "runs_from": models::runs_from_here(variant.bytes), "token": token });
    let mut d = lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?;
    d.offer = Some(Offer { token, repo: repo.into(), variant });
    Ok(answer)
}

#[derive(Deserialize)]
pub(super) struct DownloadYes {
    pub(super) token: String,
    /// The user accepted a file the site gives no check value for.
    #[serde(default)]
    pub(super) unchecked_ok: bool,
}

pub(super) fn download_start(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_download(app, ctx)?;
    let yes: DownloadYes = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let mut d = lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?;
    if d.running {
        return Err(busy());
    }
    let offer = match d.offer.take() {
        Some(o) if o.token == yes.token => o,
        other => {
            d.offer = other;
            return Err(refuse(Status::Conflict, "Check the size first, then start the download"));
        }
    };
    if !offer.variant.checkable() && !yes.unchecked_ok {
        d.offer = Some(offer);
        return Err(refuse(Status::Conflict, "This model can't be checked after downloading. Confirm to take it anyway."));
    }
    let dir = model_home(app).join(offer.variant.folder());
    d.running = true;
    d.ready = None;
    d.total = offer.variant.bytes;
    d.done.store(0, Ordering::Relaxed);
    d.stop.store(false, Ordering::Relaxed);
    d.message = format!("Downloading {}", offer.variant.name);
    let (stop, done) = (d.stop.clone(), d.done.clone());
    drop(d);
    let (fetch, state) = (app.fetch.clone(), app.downloads.clone());
    std::thread::spawn(move || {
        let res = download::download_all(&*fetch, &offer.repo, &offer.variant, &dir, &stop, &done);
        let Ok(mut d) = state.lock() else { return };
        d.running = false;
        d.message = match res {
            Ok(()) => {
                // The converter reads one file.
                d.ready = crate::local_model::Gguf::find(&dir).map(|g| g.model).filter(|_| offer.variant.is_one_file());
                "Downloaded. It is in the list; press Use.".into()
            }
            Err(e) => {
                crate::maya::log::error(&format!("model download failed: {e}"));
                e
            }
        };
    });
    Ok(json!({ "ok": true }))
}

pub(super) fn download_stop(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let d = lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?;
    d.stop.store(true, Ordering::Relaxed);
    Ok(json!({ "ok": true }))
}

pub(super) fn download_status(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    let d = lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(json!({
        "running": d.running,
        "done": d.done.load(Ordering::Relaxed),
        "total": d.total,
        "message": d.message,
        "can_convert": !d.running && d.ready.is_some(),
    }))
}

#[derive(Deserialize)]
pub(super) struct Convert {
    /// The user's own GGUF file; empty means the one just downloaded.
    #[serde(default)]
    pub(super) path: String,
}

/// Turns a GGUF file into a model folder Maya can load. Runs on the processor, in the background.
pub(super) fn convert_model(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_models(app, ctx)?;
    if !app.local_files {
        return Err(refuse(Status::Forbidden, "Models can be converted only on the computer Maya runs on"));
    }
    let req: Convert = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let mut d = lock(&app.downloads).map_err(|e| refuse(Status::Internal, &e))?;
    if d.running {
        return Err(busy());
    }
    let typed = req.path.trim().trim_matches('"').trim();
    let source = if typed.is_empty() { d.ready.clone() } else { Some(PathBuf::from(typed)) };
    let source = source
        .filter(|p| p.is_absolute() && p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .ok_or_else(|| refuse(Status::BadRequest, "Choose a .gguf file by its full path"))?;
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
    let home = model_home(app);
    let out = home.join(format!("{stem}_tefq"));
    if out.exists() {
        return Err(refuse(Status::Conflict, "A model folder with that name already exists"));
    }
    let bytes = std::fs::metadata(&source).map(|m| m.len()).unwrap_or(0);
    let _ = std::fs::create_dir_all(&home);
    if download::free_bytes(&home) < bytes.saturating_add(1 << 30) {
        return Err(refuse(Status::Conflict, "Not enough disk space to convert this model"));
    }
    d.running = true;
    d.total = 0;
    d.message = format!("Converting {stem}. This can take several minutes.");
    drop(d);
    let (state, root, listed_by_itself) = (app.downloads.clone(), app.root.clone(), app.models_dir().is_some());
    std::thread::spawn(move || {
        // A conversion that panics on a damaged file must not leave the state "running".
        let res = std::panic::catch_unwind(|| crate::convert::convert_model_to_tefq_shards(&source, &out))
            .unwrap_or_else(|_| Err("the converter stopped on this file".into()))
            .and_then(|_| {
                if listed_by_itself {
                    Ok(())
                } else {
                    models::add(&root, None, &out.display().to_string()).map(drop)
                }
            });
        let Ok(mut d) = state.lock() else { return };
        d.running = false;
        d.message = match res {
            Ok(()) => {
                d.ready = None;
                "Converted. It is in the list; press Use to check it.".into()
            }
            Err(e) => {
                crate::maya::log::error(&format!("model conversion failed: {e}"));
                // `out` did not exist before, so only this conversion's files are removed.
                let _ = std::fs::remove_dir_all(&out);
                "This file couldn't be converted. See the log for details.".into()
            }
        };
    });
    Ok(json!({ "ok": true }))
}


// ---------- where AI runs ----------

/// Keys are personal, or shared by the whole office and managed by its administrator.
pub(super) fn keys_dir(app: &AppState, ctx: &Ctx) -> PathBuf {
    match ctx.kind {
        AccountKind::Office => app.org_dir(),
        AccountKind::Personal => ctx.space.clone(),
    }
}

/// The key online requests use, if the run mode allows going online at all.
pub(super) fn online_key(app: &AppState, ctx: &Ctx) -> Option<KeyInfo> {
    let s = run_mode::load(&app.root, ctx.kind, &ctx.space);
    if s.mode == RunMode::Offline || s.no_internet {
        return None;
    }
    // shortcut: chat uses the first key; goals choose per agent.
    keys::list(&keys_dir(app, ctx)).into_iter().find(|k| k.kind.is_model_away())
}

pub(super) fn spend_view(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    let dir = keys_dir(app, ctx);
    let caps = spend::load_caps(&dir).map_err(|e| refuse(Status::Internal, &e))?;
    let spent = spend::month_total(&dir, now_unix()).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(json!({
        "per_goal_cents": caps.per_goal_cents,
        "per_month_cents": caps.per_month_cents,
        "spent_cents": spent,
        "can_change": may_change_online(app, ctx).is_ok(),
    }))
}

pub(super) fn set_spend(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    let caps: spend::Caps = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    spend::save_caps(&keys_dir(app, ctx), &caps)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse(Status::BadRequest, &e))
}

/// The Doctor: hardware numbers and plain rules. It never sees what anyone is working on.
pub(super) fn doctor_advice(app: &AppState, ctx: &Ctx) -> Value {
    let mut list = models::discover(&app.root, app.models_dir().as_deref());
    models::add_fit(&mut list);
    let fits: Vec<models::Fit> = list.iter().filter_map(|(e, _)| e.fit).collect();
    let best = [models::Fit::Fits, models::Fit::Slow, models::Fit::WontFit].into_iter().find(|f| fits.contains(f));
    let has_key = keys::list(&keys_dir(app, ctx)).iter().any(|k| k.kind.is_model_away());
    let free_ram = crate::doctor::DoctorEngine::probe().memory.free_ram_bytes / (1024 * 1024);
    let (mode, lines) = advice::recommend(best, has_key, free_ram);
    json!({ "mode": mode, "advice": lines })
}

pub(super) fn may_change_online(app: &AppState, ctx: &Ctx) -> Result<(), Refusal> {
    if ctx.kind == AccountKind::Office && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can change where AI runs"));
    }
    Ok(())
}

pub(super) fn run_mode_view(app: &AppState, ctx: &Ctx) -> Value {
    let s = run_mode::load(&app.root, ctx.kind, &ctx.space);
    json!({
        "mode": s.mode,
        "no_internet": s.no_internet,
        "keys": keys::list(&keys_dir(app, ctx)),
        "can_change": may_change_online(app, ctx).is_ok(),
    })
}

pub(super) fn set_run_mode(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    let s: RunSettings = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    run_mode::save(&app.root, ctx.kind, &ctx.space, &s)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse(Status::Internal, &e))
}

#[derive(Deserialize)]
pub(super) struct NewKey {
    pub(super) kind: ProviderKind,
    pub(super) label: String,
    pub(super) base_url: String,
    pub(super) model: String,
    /// A local server may need none.
    #[serde(default)]
    pub(super) key: String,
    #[serde(default)]
    pub(super) price: Option<f32>,
}

pub(super) fn add_key(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    // The parse error could quote the body, which holds the key.
    let k: NewKey = serde_json::from_slice(body).map_err(|_| refuse(Status::BadRequest, "Fill in every field"))?;
    // It makes this computer call one of its own ports, so only someone at this computer may add it.
    if k.kind == ProviderKind::LocalServer && !app.local_files {
        return Err(refuse(Status::Forbidden, "A local server can be added only on the computer Maya runs on"));
    }
    let dir = keys_dir(app, ctx);
    keys::add(&dir, k.kind, &k.label, &k.base_url, &k.model, &k.key)
        .and_then(|info| {
            keys::set_price(&dir, &info.id, k.price).inspect_err(|_| {
                let _ = keys::remove(&dir, &info.id);
            })?;
            Ok(json!(keys::find(&dir, &info.id)))
        })
        .map_err(|e| refuse(Status::BadRequest, &e))
}

pub(super) fn remove_key(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    may_change_online(app, ctx)?;
    keys::remove(&keys_dir(app, ctx), id)
        .map(|()| json!({ "ok": true }))
        .map_err(|e| refuse(Status::NotFound, &e))
}

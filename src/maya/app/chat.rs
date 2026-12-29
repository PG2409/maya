use super::*;
use crate::maya::gateway::{Caller, PrivacyTier};

// ---------- chat ----------

#[derive(Deserialize)]
pub(super) struct ChatReq {
    pub(super) message: String,
    #[serde(default)]
    pub(super) cloud: bool,
    /// Spoken conversation: the reply is read aloud, so it must be short.
    #[serde(default)]
    pub(super) voice: bool,
    /// Pictures for this message (base64 PNG, JPEG or WebP, optionally as a data: URL).
    #[serde(default)]
    pub(super) images: Vec<String>,
    /// A sound clip for this message (base64 16-bit mono WAV, optionally as a data: URL).
    #[serde(default)]
    pub(super) audio: Vec<String>,
    /// When set, `images` are frames of one video, taken at these seconds.
    #[serde(default)]
    pub(super) video_secs: Vec<f32>,
    /// The key of a preview the person accepted with "Send Redacted".
    #[serde(default)]
    pub(super) send_redacted: Option<String>,
    /// The key of a "Send this media online once" or "Retry online once" button the person pressed.
    #[serde(default)]
    pub(super) media_online: Option<String>,
}

pub(crate) const MAX_CHAT_IMAGES: usize = 2;
pub(crate) const NO_EARS: &str = "This model can't hear sound clips";
pub(super) const MAX_VIDEO_FRAMES: usize = 8;

/// Standard or URL-safe base64, optionally as a data: URL.
pub(crate) fn decode_b64_public(s: &str) -> Option<Vec<u8>> {
    decode_b64(s)
}

pub(super) fn decode_b64(s: &str) -> Option<Vec<u8>> {
    let b64 = s.split_once("base64,").map_or(s, |(_, b)| b);
    let url: String = b64.trim().trim_end_matches('=').chars().map(|c| match c { '+' => '-', '/' => '_', c => c }).collect();
    passkey::unb64url(&url)
}

/// Decodes chat pictures (or video frames) at the trust boundary: only PNG, JPEG or WebP.
pub(crate) fn decode_images(list: &[String], max: usize) -> Result<Vec<Vec<u8>>, &'static str> {
    if list.len() > max {
        return Err("Send at most two pictures, or one short video, per message");
    }
    list.iter()
        .map(|s| {
            let bytes = decode_b64(s).ok_or("A picture could not be read")?;
            let known = bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
                || (bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP");
            if !known {
                return Err("Send a PNG, JPEG or WebP picture");
            }
            // Checked from the header, before anything is decoded.
            match crate::maya::media::pixels(&bytes) {
                Some(n) if n <= crate::maya::media::MAX_PIXELS => Ok(bytes),
                Some(_) => Err("A picture can have at most 40 million pixels. Make it smaller and send it again"),
                None => Err("A picture could not be read"),
            }
        })
        .collect()
}

/// (pictures or video frames, sound clips, note for the model when the pictures are video frames).
pub(super) type Media = (Vec<Vec<u8>>, Vec<Vec<u8>>, Option<String>);

/// Decodes chat sound clips at the trust boundary: at most one WAV recording.
pub(crate) fn decode_audio(list: &[String]) -> Result<Vec<Vec<u8>>, &'static str> {
    if list.len() > 1 {
        return Err("Send one sound clip per message");
    }
    list.iter()
        .map(|a| {
            let wav = decode_b64(a).ok_or("The sound clip could not be read")?;
            check_wav(&wav)?;
            Ok(wav)
        })
        .collect()
}

/// Pictures, video frames and a sound clip, checked at the trust boundary.
pub(super) fn decode_media(req: &ChatReq) -> Result<Media, &'static str> {
    let video = !req.video_secs.is_empty();
    let images = decode_images(&req.images, if video { MAX_VIDEO_FRAMES } else { MAX_CHAT_IMAGES })?;
    if video && (req.video_secs.len() != images.len() || req.video_secs.iter().any(|t| !t.is_finite() || !(0.0..=3600.0).contains(t))) {
        return Err("Video frames need one time each");
    }
    let audio = decode_audio(&req.audio)?;
    let note = video.then(|| {
        let at: Vec<String> = req.video_secs.iter().map(|t| format!("{t:.1} s")).collect();
        format!("(The pictures are frames of one video, at {}{}.)", at.join(", "), if audio.is_empty() { "" } else { "; the sound clip is its audio" })
    });
    Ok((images, audio, note))
}

/// The first message kept in the prompt: at or after `first`, moving only every `HISTORY_STEP` messages.
pub(super) fn cut_point(first: usize, len: usize) -> usize {
    first.next_multiple_of(HISTORY_STEP).min(len.saturating_sub(1))
}

/// A computer action to allow, in place of an answer.
fn write_offer<W: Write>(w: &mut W, offer: &Value, more: &str) -> Result<(), String> {
    sse_start(w)?;
    let text = format!("{}?{more}", offer["summary"].as_str().unwrap_or_default());
    sse(w, &json!({ "desktop": offer }));
    sse(w, &json!({ "done": true, "text": text, "truncated": false, "tok_per_sec": 0.0 }));
    Ok(())
}

pub(super) fn chat<W: Write>(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8], w: &mut W) -> Result<(), String> {
    let req: ChatReq = match parse(body) {
        Ok(r) => r,
        Err(e) => return json_err(w, "400 Bad Request", &e),
    };
    let message = req.message.trim().to_string();
    if message.is_empty() || message.chars().count() > MAX_MESSAGE_CHARS {
        return json_err(w, "400 Bad Request", "Message must be 1-8000 characters");
    }
    let (mut images, audio, media_note) = match decode_media(&req) {
        Ok(v) => v,
        Err(e) => return json_err(w, "400 Bad Request", e),
    };
    let has_media = !images.is_empty() || !audio.is_empty();
    // "Continue with this" with a picture or audio clip: the paused task goes on, whatever model is in use.
    if has_media && req.media_online.is_none() && app.local_files {
        if let Some(mut resumed) = session_resume(app, ctx, &message, None) {
            let (note, extra) = if !images.is_empty() {
                ("(the user sent a picture along that you can't see: if the task depends on it, use ask_user)", " Maya can't use the picture for this: say in words what it shows.")
            } else {
                ("(the user sent a sound clip along that you can't hear: if the task depends on it, use ask_user)", " Maya can't use the sound clip for this: say in words what it says.")
            };
            resumed.history.push(note.into());
            if let Err(r) = desktop_rules(app, ctx, &resumed.task) {
                return json_err(w, r.status.line(), r.body["error"].as_str().unwrap_or("Not allowed"));
            }
            supersede(app, ctx);
            if let Some(offer) = new_proposal_with_resume(app, ctx, computer::Action::Control(resumed.task), resumed.history, resumed.resume) {
                return write_offer(w, &offer, extra);
            }
        }
    }
    // Sound alone never needs a model that sees: with no ears, Whisper writes it down (below).
    let sees_media = !images.is_empty();
    let settings = run_mode::load(&app.root, ctx.kind, &ctx.space);
    let key = online_key(app, ctx);
    let media = online::MediaSet { images: images.clone(), audio: audio.clone() };
    if let Some(pressed) = req.media_online.as_deref() {
        return media_online_chat(app, ctx, &settings, key.as_ref(), &message, &media, pressed, req.send_redacted.as_deref(), w);
    }
    // What was seen on the screen stays on this laptop, whatever the mode.
    let (screen, shot) = take_screen(app, ctx).map_or((None, None), |s| (Some(s.text), s.picture));
    // The two buttons: never for the picture of the screen, which stays here whatever the mode.
    let offer = if has_media && screen.is_none() && shot.is_none() { media_offer(app, ctx, &settings, key.as_ref(), &message, &media) } else { None };
    // Online mode has no other choice to make; hybrid goes online only when asked.
    let prefer_online = screen.is_none() && (settings.mode == RunMode::Online || (settings.mode == RunMode::Hybrid && req.cloud));
    if settings.mode == RunMode::Online && key.is_none() && screen.is_none() {
        return json_err(w, "409 Conflict", "Maya is set to work online but has no key yet. Add one in Settings, or choose another mode.");
    }
    let plan = match provider_router::plan(ctx.kind, Task::Chat, key.as_ref().map(|k| k.label.as_str()), prefer_online) {
        Ok(p) => p,
        Err(e) => return json_err(w, "403 Forbidden", e),
    };
    if let (Provider::Cloud(_), Some(key)) = (&plan.provider, &key) {
        if has_media {
            return json_err(w, "400 Bad Request", "Pictures, videos and sound clips stay on this laptop. Switch to the model on this computer to ask about them.");
        }
        return online_chat(app, ctx, &settings, key, &message, req.send_redacted.as_deref(), None, w);
    }
    // A picture of the screen needs a model that can see: the one in use, or another one here for this answer.
    let eyes = if (shot.is_some() || sees_media) && !app.pictures() { seeing_model(app, ctx) } else { None };
    if sees_media && !app.pictures() && eyes.is_none() {
        let why = why_no_eyes(app, ctx);
        return match offer {
            Some(o) => write_json(w, "409 Conflict", &json!({ "error": why, "media_online": o })),
            None => json_err(w, "409 Conflict", &why),
        };
    }
    let saw = (shot.is_some() || (sees_media && eyes.is_some())).then(|| match &eyes {
        Some((id, _)) => format!(
            "Looking at your {} with {id}, because the model in use reads only text. Yours comes back after this answer.",
            if sees_media { "picture" } else { "screen" }
        ),
        None if app.pictures() => "Looked at your screen".to_string(),
        None => WORDS_ONLY.to_string(),
    });
    let on_screen = shot.is_some() && images.is_empty();
    images.extend(shot.filter(|_| app.pictures() || eyes.is_some()));
    let max_tokens = if req.voice { VOICE_MAX_TOKENS } else { CHAT_MAX_TOKENS };
    let doc = mentioned_file(app, ctx, &message);
    // A promoted reader sub-agent reads a long file in parts; only its short notes reach the prompt.
    let reader = match &doc {
        Some((_, Ok(text))) if text.chars().count() > DOC_CHARS_IN_CHAT => app.harness.as_ref().and_then(|h| h.select("doc_qa", "", &message).subagent),
        _ => None,
    };
    // A small model invents a summary of a file it never saw; answer this case without it.
    if doc.is_none() && asks_about_missing_doc(&message) {
        let text = "I can't find that file in your Drive, so I can't read it. Upload it in Drive, then ask again.";
        sse_start(w)?;
        sse(w, &json!({ "delta": text }));
        sse(w, &json!({ "done": true, "text": text, "truncated": false, "tok_per_sec": 0.0 }));
        return Ok(());
    }
    // "open downloads": a desktop action the user must allow; the model is not involved. Once a look
    // was taken for this question, only its answer is left: another offer here would look forever.
    supersede(app, ctx);
    let offer = if screen.is_some() { Ok(None) } else { desktop_offer(app, ctx, doc.is_none(), &message) };
    let offer = match offer {
        Ok(o) => o,
        Err(r) => return json_err(w, r.status.line(), r.body["error"].as_str().unwrap_or("Not allowed")),
    };
    if let Some(offer) = offer {
        return write_offer(w, &offer, "");
    }

    // History lives in the session (memory only).
    let mut taste = Taste::load(&ctx.space);
    let profile = taste.profile();
    taste.observe(&message, now_unix() / 86_400);
    if let Err(e) = taste.save(&ctx.space) {
        crate::maya::log::error(&format!("taste not saved: {e}"));
    }
    let (mut msgs, conv_id) = {
        let mut sessions = lock(&app.sessions)?;
        let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
            return json_err(w, "401 Unauthorized", "Your session has ended. Please sign in again");
        };
        let conv_id = s.conv_id;
        s.history.push(OpenAiChatMessage { role: "user".into(), content: message.clone() });
        let model_floor = s.history.len().saturating_sub(HISTORY_MESSAGES);
        crate::kv_file::set_identity(IDENTITY);
        let mut system = format!("{IDENTITY}\n{}", profile.system_preamble);
        if req.voice {
            system.push_str("\nThis is a spoken conversation: answer in one or two short sentences with only what matters most. No lists, no markdown.");
        }
        // Prompt and answer share the context: keep the newest turns that fit (capped at HISTORY_MESSAGES for the model), then the file.
        let context = app.context.load(Ordering::Relaxed);
        let budget = context.saturating_sub(max_tokens + 64) * CHARS_PER_TOKEN;
        let mut first = s.history.len().saturating_sub(1);
        let mut used = system.len() + s.history.last().map_or(0, |m| m.content.len());
        let reserve = (if doc.is_some() { DOC_CHARS_IN_CHAT + 200 } else { 0 }) + screen.as_ref().map_or(0, |t| t.len() + 300);
        while first > model_floor && used + s.history[first - 1].content.len() <= budget.saturating_sub(reserve) {
            first -= 1;
            used += s.history[first].content.len();
        }
        first = cut_point(first, s.history.len());
        if used > budget {
            s.history.pop();
            return json_err(w, "413 Payload Too Large", "That message is too long for the local model. Shorten it or split it");
        }
        match &doc {
            Some((name, Ok(_))) if reader.is_some() => system.push_str(&format!(
                "\n\nNotes from the user's file \"{name}\" (read on this laptop in parts):\n{DIGEST_SLOT}\nAnswer from these notes. If the answer is not in them, say so."
            )),
            Some((name, Ok(text))) => {
                let room = (budget - used).saturating_sub(200).min(DOC_CHARS_IN_CHAT);
                let part: String = text.chars().take(room).collect();
                let cut = if part.len() < text.len() { ", first part only" } else { "" };
                system.push_str(&format!("\n\nThe user's file \"{name}\" (read on this laptop{cut}):\n<<<\n{part}\n>>>\nAnswer from this text. If the answer is not in it, say so."));
            }
            Some((name, Err(e))) => system.push_str(&format!(
                "\n\nThe user mentioned the file \"{name}\", but it could not be read ({e}). Say that in one sentence; do not guess what it contains."
            )),
            None => {}
        }
        if let Some(text) = &screen {
            let room = budget.saturating_sub(used).saturating_sub(300).min(computer::SCREEN_CHARS);
            let part: String = text.chars().take(room).collect();
            system.push_str(&format!(
                "\n\nThe user allowed you to look at their screen just now. This is what is on it, read on this laptop (open windows, then the words on the screen):\n<<<\n{part}\n>>>\n{} Answer the question in plain words: say what it is, then what you can tell about it. If you are not sure what something is, say what it looks like and that you are not sure.",
                if images.is_empty() { "You can see this text." } else { "You can also see the picture of the screen that comes with the question: look at the picture first, and use the text to read names in it." }
            ));
            if let Some((first, _)) = computer::after_look(&message) {
                system.push_str(&format!("\nThe message asks for more than you can do in words. Do only this now: \u{201c}{first}\u{201d}. Right after your answer Maya asks the user whether to do the rest on the computer, so don't do the rest here and never say that it is done."));
            }
        }
        let mut msgs = vec![OpenAiChatMessage { role: "system".into(), content: system }];
        msgs.extend(s.history[first..].iter().cloned());
        (msgs, conv_id)
    };

    sse_start(w)?;
    if let Some((name, text)) = &doc {
        sse(w, &json!({ "doc": name, "readable": text.is_ok() }));
    }
    if let (Some(spec), Some((name, Ok(text)))) = (&reader, &doc) {
        let mut guard = match lock_engine(app, engine, w) {
            Ok(g) => g,
            Err(e) => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
        };
        let st = &mut *guard;
        sse(w, &json!({ "reading": name }));
        let mut agent = EngineAgent::new(st.engine_mut()?, 0.0);
        let mut keep = || sse_keepalive(w);
        let notes = match subagent::digest_cancellable(&mut agent, spec, name, text, &message, &mut keep) {
            Ok(d) => d.text,
            Err(e) if e.contains("cancelled") => return Ok(()),
            Err(e) => format!("(The file could not be read in parts: {e})"),
        };
        msgs[0].content = msgs[0].content.replace(DIGEST_SLOT, &notes);
    }
    if let Some(saw) = &saw {
        sse(w, &json!({ "saw": saw }));
    }
    // The other model is loaded before the picture is read, and stays held until yours is back.
    let (mut held, mut back) = (None, None);
    if let Some((id, dir)) = &eyes {
        sse(w, &json!({ "reading": if sees_media { "your picture" } else { "your screen" } }));
        let mut guard = match lock_engine(app, engine, w) {
            Ok(g) => g,
            Err(e) => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
        };
        let yours = (guard.model_dir().to_path_buf(), guard.model_id.clone());
        if switch_held(app, &mut guard, dir, id).is_ok() {
            back = Some(yours);
        } else if sees_media {
            sse(w, &json!({ "error": "Maya couldn't switch to a model that can see pictures. Try again, or choose one on the Models page." }));
            return Ok(());
        } else {
            images.clear();
            sse(w, &json!({ "saw": WORDS_ONLY }));
        }
        held = Some(guard);
    }
    let halts = app.halts.load(Ordering::SeqCst);
    let halted = || app.halts.load(Ordering::SeqCst) != halts;
    // Ensures a temporarily borrowed vision model is always restored, even on early errors or panics.
    struct RestoreGuard<'a, 'e> {
        app: &'a AppState,
        guard: Option<QueueGuard<'e, MutexGuard<'e, TefqServerState>>>,
        back: Option<(PathBuf, String)>,
    }
    impl Drop for RestoreGuard<'_, '_> {
        fn drop(&mut self) {
            if let (Some((dir, id)), Some(mut guard)) = (self.back.take(), self.guard.take()) {
                let _ = switch_held(self.app, &mut guard, &dir, &id);
            }
        }
    }
    let mut borrowed = RestoreGuard { app, guard: held, back };
    let look = if images.is_empty() && audio.is_empty() {
        None
    } else {
        let what = if on_screen { "your screen" } else if media_note.is_some() { "your video" } else if images.is_empty() { "your sound clip" } else { "your picture" };
        sse(w, &json!({ "reading": what }));
        let mut turns: Vec<(String, String)> = msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
        if let (Some(note), Some(last)) = (&media_note, turns.last_mut()) {
            last.1 = format!("{note}\n{}", last.1);
        }
        let clip = audio.first().cloned();
        match app.look(turns.clone(), images.clone(), audio, &mut || sse_keepalive(w) && !halted()) {
            Ok(r) => Some(r),
            // No ears here: Whisper writes the sound down and the words go to the model, or the model is told it is missing.
            Err(e) if e == NO_EARS => {
                let note = match clip.as_deref().map(|wav| app.hear(wav, &app.hearing, || !halted())) {
                    Some(Ok((text, _))) if !text.trim().is_empty() => format!("(What was said in the sound clip, written down by Maya: \"{}\")", text.trim()),
                    Some(Ok(_)) => "(The sound clip had no speech in it.)".to_string(),
                    _ => "(The sound clip could not be listened to, because Voice is not set up. Start your answer by saying that the sound was left out.)".to_string(),
                };
                let mut turns = turns;
                if let Some(last) = turns.last_mut() {
                    last.1 = format!("{note}\n{}", last.1);
                }
                match app.look(turns, images, Vec::new(), &mut || sse_keepalive(w) && !halted()) {
                    Ok(r) => Some(r),
                    Err(e) => {
                        crate::maya::log::error(&format!("reading {what} failed: {e}"));
                        sse(w, &json!({ "error": format!("Maya couldn't read {what}; see server log") }));
                        return Ok(());
                    }
                }
            }
            Err(e) => {
                crate::maya::log::error(&format!("reading {what} failed: {e}"));
                sse(w, &json!({ "error": format!("Maya couldn't read {what}; see server log") }));
                return Ok(());
            }
        }
    };
    if borrowed.guard.is_none() {
        borrowed.guard = Some(match lock_engine(app, engine, w) {
            Ok(g) => g,
            Err(e) => {
                sse(w, &json!({ "error": e }));
                return Ok(());
            }
        });
    }
    let Some(guard) = borrowed.guard.as_mut() else {
        sse(w, &json!({ "error": "Engine unavailable" }));
        return Ok(());
    };
    let st = &mut **guard;
    let cfg = TefqGenerateConfig { max_tokens, greedy: profile.temperature <= 1e-6, temperature: profile.temperature, seed: 42 };
    let engine = match st.engine_mut() {
        Ok(e) => e,
        Err(msg) => {
            sse(w, &json!({ "error": msg }));
            return Ok(());
        }
    };
    // Replies to people are never steered; emotion vectors are for the office agents only.
    let res = engine.set_steering(Vec::new()).and_then(|()| {
        if let Some(look) = &look {
            app.still_in_use(look)?;
        }
        let mut on_text = |d: &str| {
            let there = if d.is_empty() { sse_keepalive(w) } else { sse(w, &json!({ "delta": d })) };
            there && !halted()
        };
        engine.chat(&msgs, look.as_ref().map(|l| &l.seen), &cfg, Some(&mut on_text))
    });
    // Steering is per request: never let one user's state leak into the next request.
    let _ = engine.set_steering(Vec::new());
    match res {
        Ok(mut r) => {
            // Later answers build on this one, so a false "I saved it" must not get into the chat.
            if let Some(told) = computer::honest(&message, &r.text) {
                r.text = told;
            }
            save_assistant_reply(app, ctx, conv_id, &r.text);
            // Hit the length limit: the UI offers "Continue" instead of a silently cut answer.
            let truncated = r.generated_count >= max_tokens;
            let next = screen.as_ref().and_then(|_| after_look_offer(app, ctx, &message, &r.text));
            sse(w, &json!({ "done": true, "text": r.text, "truncated": truncated, "tok_per_sec": r.telemetry.decode_tok_per_sec, "desktop": next, "media_online": offer }));
        }
        Err(_) if halted() => {
            sse(w, &json!({ "error": "Stopped with Ctrl+Alt+Esc" }));
        }
        Err(e) => {
            crate::maya::log::error(&format!("generation failed: {e}"));
            sse(w, &json!({ "error": "Generation failed; see server log" }));
        }
    }
    // `borrowed` drops here and restores the user's previous model if one was borrowed.
    Ok(())
}

pub(super) const WORDS_ONLY: &str = "No model here can see pictures right now, so this answer comes from the words on your screen. For pictures, choose UI-TARS or Qwen3-Omni on the Models page.";

/// Why no model can be borrowed to look at a picture, in words the person can act on.
pub(super) fn why_no_eyes(app: &AppState, ctx: &Ctx) -> String {
    if let Err(r) = may_change_models(app, ctx) {
        return format!("The model on this computer reads only text. {} Ask an administrator to pick one that can see pictures.", r.body["error"].as_str().unwrap_or(""));
    }
    if app.goals.lock().map_or(true, |g| g.values().any(|r| r.running)) {
        return "A goal is using the model right now, so Maya can't switch to one that can see pictures. Wait for it to finish or stop it, then send the picture again.".into();
    }
    if kept(app).is_err() {
        return "Other questions are waiting for the model, so Maya can't switch to one that can see pictures just now. Try again in a moment.".into();
    }
    "No model on this computer can see pictures. Add UI-TARS or Qwen3.5 on the Models page, then send the picture again.".into()
}

/// The smallest model on this computer that takes pictures, if it may be borrowed for one answer.
pub(super) fn seeing_model(app: &AppState, ctx: &Ctx) -> Option<(String, PathBuf)> {
    may_change_models(app, ctx).ok()?;
    kept(app).ok()?;
    // A goal thinks in several steps and stops when its model is gone.
    if app.goals.lock().map_or(true, |g| g.values().any(|r| r.running)) {
        return None;
    }
    let all = models::discover(&app.root, app.models_dir().as_deref());
    let (e, _) = all.into_iter().filter(|(_, d)| crate::local_model::reads_pictures(d)).min_by_key(|(e, _)| e.bytes)?;
    find_model(app, &e.id).ok().map(|dir| (e.id, dir))
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct SavedChat {
    pub(super) id: String,
    pub(super) title: String,
    pub(super) updated_at: u64,
    pub(super) messages: Vec<OpenAiChatMessage>,
}

pub(super) fn chats_dir(ctx: &Ctx) -> PathBuf {
    ctx.space.join("chats")
}

pub(super) fn valid_chat_id(id: &str) -> bool {
    (1..=48).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(super) const MAX_SAVED_CHAT_BYTES: usize = 1_048_576;
pub(super) const CHAT_TRIM_NOTE: &str = "Earlier messages were removed (size limit)";

pub(super) fn chat_tmp_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.json.tmp"))
}

pub(super) fn trim_chat_to_1mb(doc: &mut SavedChat) -> Option<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(doc).ok()?;
    if bytes.len() <= MAX_SAVED_CHAT_BYTES {
        return Some(bytes);
    }
    let has_note = doc.messages.first().is_some_and(|m| m.content == CHAT_TRIM_NOTE);
    if has_note && doc.messages.len() > 1 {
        doc.messages.remove(0);
    }
    while !doc.messages.is_empty() {
        doc.messages.remove(0);
        let mut candidate = vec![OpenAiChatMessage { role: "assistant".into(), content: CHAT_TRIM_NOTE.into() }];
        candidate.extend(doc.messages.iter().cloned());
        let test_doc = SavedChat {
            id: doc.id.clone(),
            title: doc.title.clone(),
            updated_at: doc.updated_at,
            messages: candidate,
        };
        if let Ok(b) = serde_json::to_vec_pretty(&test_doc) {
            if b.len() <= MAX_SAVED_CHAT_BYTES {
                doc.messages = test_doc.messages;
                return Some(b);
            }
            bytes = b;
        }
    }
    let _ = bytes;
    serde_json::to_vec_pretty(doc).ok()
}

pub(super) fn save_assistant_reply(app: &AppState, ctx: &Ctx, conv_id: u64, reply: &str) {
    let snapshot: Option<(String, Vec<OpenAiChatMessage>)> = (|| {
        let mut sessions = app.sessions.lock().ok()?;
        let s = sessions.get_mut(&ctx.token, Instant::now())?;
        if s.conv_id != conv_id {
            return None;
        }
        s.history.push(OpenAiChatMessage { role: "assistant".into(), content: reply.to_string() });
        if s.active_chat_id.is_none() {
            if let Ok(b) = random_bytes(8) {
                s.active_chat_id = Some(hex(&b));
            }
        }
        s.active_chat_id.clone().map(|id| (id, s.history.clone()))
    })();
    if let Some((id, messages)) = snapshot {
        if valid_chat_id(&id) {
            let dir = chats_dir(ctx);
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{id}.json"));
            let existing_title = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<SavedChat>(&s).ok())
                .map(|c| c.title);
            let title = existing_title.unwrap_or_else(|| {
                let first = messages.iter().find(|m| m.role == "user").map(|m| m.content.trim()).unwrap_or("New chat");
                first.chars().take(48).collect()
            });
            let mut doc = SavedChat { id: id.clone(), title, updated_at: now_unix(), messages };
            if let Some(bytes) = trim_chat_to_1mb(&mut doc) {
                let tmp = chat_tmp_path(&dir, &id);
                if std::fs::write(&tmp, bytes).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            }
        }
    }
}

pub(super) fn list_chats(ctx: &Ctx) -> Result<Value, Refusal> {
    let dir = chats_dir(ctx);
    let mut items = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(&path) {
                if let Ok(c) = serde_json::from_str::<SavedChat>(&s) {
                    items.push(json!({ "id": c.id, "title": c.title, "updated_at": c.updated_at }));
                }
            }
        }
    }
    items.sort_by(|a, b| b["updated_at"].as_u64().cmp(&a["updated_at"].as_u64()));
    Ok(json!({ "chats": items }))
}

pub(super) fn open_chat(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse(Status::BadRequest, "Invalid chat id"));
    }
    let path = chats_dir(ctx).join(format!("{id}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|_| refuse(Status::NotFound, "Chat not found"))?;
    let c: SavedChat = serde_json::from_str(&raw).map_err(|_| refuse(Status::Internal, "Chat file is damaged"))?;
    let mut sessions = lock(&app.sessions).map_err(|e| refuse(Status::Internal, &e))?;
    let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
        return Err(refuse(Status::Unauthorized, "Your session ended. Sign in again."));
    };
    s.history = c.messages.clone();
    s.conv_id = s.conv_id.wrapping_add(1);
    s.active_chat_id = Some(c.id.clone());
    serde_json::to_value(c).map_err(|e| refuse(Status::Internal, &e.to_string()))
}

pub(super) fn rename_chat(ctx: &Ctx, id: &str, body: &[u8]) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse(Status::BadRequest, "Invalid chat id"));
    }
    #[derive(Deserialize)]
    struct RenameReq {
        title: String,
    }
    let req: RenameReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    let title = req.title.trim();
    if title.is_empty() || title.chars().count() > 80 {
        return Err(refuse(Status::BadRequest, "Title must be 1-80 characters"));
    }
    let dir = chats_dir(ctx);
    let path = dir.join(format!("{id}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|_| refuse(Status::NotFound, "Chat not found"))?;
    let mut c: SavedChat = serde_json::from_str(&raw).map_err(|_| refuse(Status::Internal, "Chat file is damaged"))?;
    c.title = title.to_string();
    let bytes = serde_json::to_vec_pretty(&c).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    let tmp = chat_tmp_path(&dir, id);
    std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &path)).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    Ok(json!({ "ok": true, "title": c.title }))
}

pub(super) fn delete_chat(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if !valid_chat_id(id) {
        return Err(refuse(Status::BadRequest, "Invalid chat id"));
    }
    let path = chats_dir(ctx).join(format!("{id}.json"));
    if !path.exists() {
        return Err(refuse(Status::NotFound, "Chat not found"));
    }
    std::fs::remove_file(&path).map_err(|e| refuse(Status::Internal, &e.to_string()))?;
    if let Ok(mut sessions) = app.sessions.lock() {
        if let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) {
            if s.active_chat_id.as_deref() == Some(id) {
                s.active_chat_id = None;
                s.history.clear();
                s.conv_id = s.conv_id.wrapping_add(1);
            }
        }
    }
    Ok(json!({ "ok": true }))
}

pub(super) fn chat_reset(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    let mut sessions = lock(&app.sessions).map_err(|e| refuse(Status::Internal, &e))?;
    let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
        return Err(refuse(Status::Unauthorized, "Your session ended. Sign in again."));
    };
    s.history.clear();
    s.conv_id = s.conv_id.wrapping_add(1);
    s.active_chat_id = None;
    Ok(json!({ "ok": true }))
}

/// "summarise report.pdf": the message asks Maya to read a document by file name.
pub(super) fn asks_about_missing_doc(message: &str) -> bool {
    const DOC_EXTS: [&str; 11] = ["pdf", "doc", "docx", "txt", "md", "csv", "xls", "xlsx", "ppt", "pptx", "rtf"];
    let lower = message.to_lowercase();
    let reading = ["summar", "read", "open", "explain", "analy", "review", "what does", "what is in", "tell me about"].iter().any(|v| lower.contains(v));
    let names_doc = lower.split_whitespace().any(|w| {
        let w = w.trim_matches(|c: char| "\"'“”‘’()[]{},;:!?.".contains(c));
        w.rsplit_once('.').is_some_and(|(stem, ext)| !stem.is_empty() && DOC_EXTS.contains(&ext))
    });
    reading && names_doc
}

/// A Drive file the message names ("summarise Lab07.pdf"), with its text or why it cannot be read.
/// The longest matching name wins; names are matched with or without the extension.
pub(super) fn mentioned_file(app: &AppState, ctx: &Ctx, message: &str) -> Option<(String, Result<String, String>)> {
    let lower = message.to_lowercase();
    let mut bases = vec![ctx.space.join("drive")];
    if ctx.kind == AccountKind::Office {
        bases.push(app.org_dir().join("drive"));
    }
    let mut best: Option<(usize, PathBuf, String)> = None;
    for base in &bases {
        for rel in drive::files(base, 2000) {
            let name = rel.rsplit('/').next().unwrap_or(&rel).to_lowercase();
            let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
            let hit = if lower.contains(&name) {
                name.len()
            } else if stem.chars().count() >= 6 && lower.contains(stem) {
                stem.len()
            } else {
                0
            };
            if hit >= 4 && !matches!(&best, Some((h, ..)) if *h >= hit) {
                best = Some((hit, base.clone(), rel));
            }
        }
    }
    let (_, base, rel) = best?;
    let name = rel.rsplit('/').next().unwrap_or(&rel).to_string();
    let text = if drive::is_document(&rel) {
        match app.python() {
            Some(py) => drive::resolve(&base, &rel).and_then(|p| drive::document_text(&py, &p, DOC_READ_CHARS)),
            None => Err("reading PDF, Word and Excel files needs Python on this computer".into()),
        }
    } else if drive::is_text_path(&rel) {
        drive::read_text(&base, &rel).and_then(|t| t.ok_or_else(|| "it is not a text file".to_string()))
    } else {
        Err("only text, PDF, Word (.docx) and Excel (.xlsx) files can be read".into())
    };
    Some((name, text))
}

/// The office's private terms. A list that can't be read is an error: "no terms" would send them out.
pub(super) fn org_terms(app: &AppState) -> Result<Vec<String>, String> {
    match std::fs::read_to_string(app.org_dir().join("terms.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "The company's private terms can't be read. An administrator has to save them again".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("The company's private terms can't be opened: {e}")),
    }
}

/// The words this account never sends out.
pub(super) fn private_terms(app: &AppState, ctx: &Ctx) -> Result<Vec<String>, String> {
    match ctx.kind {
        AccountKind::Office => org_terms(app),
        AccountKind::Personal => Ok(Vec::new()),
    }
}

/// A chat message answered online: scrubbed, checked and logged by `online::send`.
/// How long a "Send Redacted" preview stays valid.
const REVIEW_LIFE: Duration = Duration::from_secs(600);

/// What the two media buttons would send and where, if they may be offered at all: a personal account, the lock off,
/// a run mode that allows online, and a key. Each offer is good for ten minutes and one press.
fn media_offer(app: &AppState, ctx: &Ctx, settings: &RunSettings, key: Option<&KeyInfo>, message: &str, media: &online::MediaSet) -> Option<Value> {
    let key = key?;
    if ctx.kind != AccountKind::Personal || app.offline.is_on() || settings.mode == RunMode::Offline || ctx.flagged.is_some() || media.is_empty() || media.problem().is_some() {
        return None;
    }
    let k = online::media_key(&ctx.user_id, &key.id, message, media);
    let mut held = app.reviews.lock().ok()?;
    held.retain(|_, t| t.elapsed() < REVIEW_LIFE);
    held.insert(k.clone(), Instant::now());
    let n = media.images.len();
    let what = match (n, media.audio.len()) {
        (0, _) => "1 sound clip".to_string(),
        (n, 0) => format!("{n} picture{}", if n == 1 { "" } else { "s" }),
        (n, _) => format!("{n} picture{} and 1 sound clip", if n == 1 { "" } else { "s" }),
    };
    Some(json!({ "to": key.label, "key": k, "what": what }))
}

/// A pressed media button. The server decides again; a made-up or used key gets nothing.
#[allow(clippy::too_many_arguments)]
fn media_online_chat<W: Write>(app: &AppState, ctx: &Ctx, settings: &RunSettings, key: Option<&KeyInfo>, message: &str, media: &online::MediaSet, pressed: &str, accepted: Option<&str>, w: &mut W) -> Result<(), String> {
    if ctx.kind != AccountKind::Personal || app.offline.is_on() || settings.mode == RunMode::Offline || ctx.flagged.is_some() {
        return json_err(w, "403 Forbidden", "Pictures, videos and sound clips stay on this computer here");
    }
    let Some(key) = key else { return json_err(w, "409 Conflict", "There is no online key to send this to") };
    if let Some(why) = media.problem() {
        return json_err(w, "400 Bad Request", why);
    }
    let expected = online::media_key(&ctx.user_id, &key.id, message, media);
    let grant = app.reviews.lock().ok().and_then(|mut held| online::redeem(&mut held, pressed, &expected, REVIEW_LIFE));
    let Some(grant) = grant else {
        return json_err(w, "409 Conflict", "That button ran out or the message changed. Send the message again to get a new one.");
    };
    online_chat(app, ctx, settings, key, message, accepted, Some((grant, media)), w)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn online_chat<W: Write>(app: &AppState, ctx: &Ctx, settings: &RunSettings, key: &KeyInfo, message: &str, accepted: Option<&str>, media: Option<(online::MediaGrant, &online::MediaSet)>, w: &mut W) -> Result<(), String> {
    let terms = match private_terms(app, ctx) {
        Ok(terms) => terms,
        Err(why) => return json_err(w, "409 Conflict", &why),
    };
    let scrubbed = scrub::scrub(message, &terms);
    let env = RoutingEnvelope {
        payload: scrubbed.text,
        node_ids: Vec::new(),
        map: scrubbed.map,
        secrets: scrubbed.secrets,
        secret_bytes: scrubbed.secret_bytes,
        secret_kinds: scrubbed.secret_kinds,
        unclosed_key: scrubbed.unclosed_key,
    };
    let to = match key.kind {
        ProviderKind::MyServer => Thinking::MyServer { id: key.id.clone(), model: key.model.clone() },
        // `online_key` returns only models elsewhere.
        ProviderKind::ApiKey | ProviderKind::LocalServer | ProviderKind::Videos => Thinking::Online { provider: key.id.clone(), model: key.model.clone() },
    };
    let most = env.payload.len() / 4 + ONLINE_MAX_TOKENS as usize;
    if let Err(why) = spend::allow(&keys_dir(app, ctx), now_unix(), "", 0.0, key.price, most) {
        return json_err(w, "409 Conflict", &why);
    }
    // The key of a preview counts once, and only for ten minutes.
    let accepted = accepted.filter(|k| {
        let mut reviews = app.reviews.lock().ok();
        reviews.as_mut().and_then(|r| r.remove(*k)).is_some_and(|t| t.elapsed() < REVIEW_LIFE)
    });
    let caller = Caller {
        owner_user_id: ctx.user_id.clone(),
        workspace_kind: ctx.kind,
        agent_id: String::new(),
        privacy_tier: PrivacyTier::Normal,
        token_budget: usize::MAX,
        online_allowed: true,
        // A password in a person's own message is not a violation: it waits for their answer instead.
        session_flagged: ctx.flagged.is_some(),
        lock: app.offline.clone(),
    };
    // Offline Lock switched on while the answer is awaited frees the person within a second, and nothing of it is used.
    let offline = app.offline.clone();
    let line = online::Stoppable::new(app.transport.clone(), Arc::new(move || offline.is_on()));
    let sent = match media {
        Some((grant, m)) => online::send_media(&ctx.space, &keys_dir(app, ctx), settings, &to, &env, &caller, accepted, ONLINE_MAX_TOKENS, grant, m, &line),
        None => online::send(&ctx.space, &keys_dir(app, ctx), settings, &to, &env, &caller, accepted, ONLINE_MAX_TOKENS, &line),
    };
    let sent = match sent {
        Err(SendError::Failed(_)) if line.dropped() => Err(SendError::NotAllowed(gateway::OFFLINE_LOCKED.into())),
        other => other,
    };
    // Only history that stays on this computer is used; the provider gets this message alone. The message
    // enters the chat once it was sent, so a cancelled one leaves nothing behind.
    let conv_id = if matches!(sent, Err(SendError::NeedsReview { .. } | SendError::UnclosedKey | SendError::NotAllowed(_))) {
        0
    } else {
        let mut sessions = lock(&app.sessions)?;
        let Some(s) = sessions.get_mut(&ctx.token, Instant::now()) else {
            return json_err(w, "401 Unauthorized", "Your session has ended. Please sign in again");
        };
        s.history.push(OpenAiChatMessage { role: "user".into(), content: message.to_string() });
        s.conv_id
    };
    match sent {
        Err(SendError::NeedsReview { preview, key, provider, kinds }) => {
            if let Ok(mut r) = app.reviews.lock() {
                r.retain(|_, t| t.elapsed() < REVIEW_LIFE);
                r.insert(key.clone(), Instant::now());
            }
            sse_start(w)?;
            sse(w, &json!({ "redact": { "preview": preview, "key": key, "to": provider, "kinds": kinds } }));
            Ok(())
        }
        Err(SendError::UnclosedKey) => json_err(w, "409 Conflict", "This looks like part of a private key, so it can't be sent. Remove it and try again."),
        Ok(reply) => {
            if let Some(price) = key.price {
                let tokens = if reply.tokens > 0 { reply.tokens as usize } else { most };
                if let Err(e) = spend::record(&keys_dir(app, ctx), now_unix(), "", spend::cost(price, tokens)) {
                    crate::maya::log::error(&e);
                }
            }
            save_assistant_reply(app, ctx, conv_id, &reply.text);
            sse_start(w)?;
            sse(w, &json!({ "delta": reply.text }));
            sse(w, &json!({ "done": true, "text": reply.text, "truncated": false, "tok_per_sec": 0.0 }));
            Ok(())
        }
        Err(SendError::Flagged(reason)) => {
            flag_session(app, &ctx.token, &reason.to_string());
            json_err(w, "403 Forbidden", &format!("Blocked, and this session is now flagged: {reason}"))
        }
        Err(SendError::NotAllowed(why)) => json_err(w, "409 Conflict", &why),
        Err(SendError::Rejected(why)) => json_err(w, "502 Bad Gateway", &why),
        Err(SendError::Failed(why)) => {
            crate::maya::log::error(&format!("online chat failed: {why}"));
            json_err(w, "502 Bad Gateway", &why)
        }
    }
}

// ---------- what Maya has learned (each account sees only its own) ----------

pub(super) fn taste_view(t: &Taste) -> Value {
    json!({ "length": t.length, "avoid": t.avoid, "paused": t.paused, "topics": t.top() })
}

pub(super) fn change_taste(ctx: &Ctx, change: impl FnOnce(&mut Taste)) -> Result<Value, Refusal> {
    let mut t = Taste::load(&ctx.space);
    change(&mut t);
    t.save(&ctx.space).map_err(|e| refuse(Status::Internal, &e))?;
    Ok(taste_view(&t))
}

#[derive(Deserialize)]
pub(super) struct StatedTaste {
    pub(super) length: Length,
    #[serde(default)]
    pub(super) avoid: String,
    #[serde(default)]
    pub(super) paused: bool,
}

pub(super) fn save_taste(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let s: StatedTaste = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if s.avoid.chars().count() > 200 {
        return Err(refuse(Status::BadRequest, "Keep \"avoid\" under 200 characters"));
    }
    change_taste(ctx, |t| {
        t.length = s.length;
        t.avoid = s.avoid.trim().to_string();
        t.paused = s.paused;
    })
}


// ---------- voice ----------

pub(super) fn voice(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let on = || app.mic_on(&ctx.user_id);
    let muted = || refuse(Status::Conflict, crate::maya::voice::MUTED);
    if !on() {
        return Err(muted());
    }
    let window = app.mics.lock().ok().and_then(|m| m.live.get(&ctx.user_id).map(|(_, w)| w.clone())).unwrap_or_default();
    app.mic_state(&ctx.user_id, "transcribing", &window);
    let heard = write_down(app, &ctx.user_id, body, on);
    app.mic_state(&ctx.user_id, "idle", &window);
    // Switched off meanwhile: whatever was heard is dropped here too.
    if !on() {
        return Err(muted());
    }
    heard.map(|(text, language)| {
        let (brake, desk) = spoken_brake(app, &text).unzip();
        json!({ "text": text, "language": language, "brake": brake, "desk": desk })
    }).map_err(|(status, msg)| refuse(status, &msg))
}

/// Local Whisper for one person's microphone, while `wanted`.
pub(super) fn write_down(app: &AppState, user_id: &str, wav: &[u8], wanted: impl Fn() -> bool) -> Result<(String, Option<String>), (Status, String)> {
    let heard = app.hear(wav, &app.hearing, || {
        // Asked once the helper is ready: from here on, switching off ends it.
        if let Ok(mut m) = app.mics.lock() {
            m.hearing = Some(user_id.to_string());
        }
        wanted()
    });
    if let Ok(mut m) = app.mics.lock() {
        m.hearing = None;
    }
    heard
}

/// "Stop" or "pause" said on its own. While Maya uses the computer it pulls the brake right here, before
/// the page has the words. The second value says whether a task had the computer.
pub(super) fn spoken_brake(app: &AppState, text: &str) -> Option<(&'static str, bool)> {
    let word = crate::maya::voice::brake(text)?;
    let desk = app.leases.taken(Path::new(DESK));
    if desk {
        if word == "pause" { crate::maya::hud::press_pause() } else { crate::maya::hud::press_stop() }
    }
    Some((word, desk))
}

/// The microphone just opened: the speech helper starts while the user is still talking.
pub(super) fn voice_ready(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    get_voice_ready(app, &ctx.user_id)
}

pub(super) fn get_voice_ready(app: &AppState, user_id: &str) -> Result<Value, Refusal> {
    let mut guard = app.voice.lock().map_err(|_| refuse(Status::Internal, "voice lock poisoned"))?;
    if let Some(v) = guard.as_mut() {
        struct ClearHearing<'a>(&'a AppState);
        impl Drop for ClearHearing<'_> {
            fn drop(&mut self) {
                if let Ok(mut m) = self.0.mics.lock() {
                    m.hearing = None;
                }
            }
        }
        if let Ok(mut m) = app.mics.lock() {
            m.hearing = Some(user_id.to_string());
        }
        let _clear = ClearHearing(app);
        // A helper that can't start says why when there are words to write down.
        let ok = v.prepare(&app.hearing, || app.mic_on(user_id)).is_ok();
        return Ok(json!({ "ready": ok }));
    }
    Ok(json!({ "ready": false }))
}

#[derive(Deserialize)]
pub(super) struct MicReq {
    /// The switch.
    #[serde(default)]
    pub(super) on: Option<bool>,
    /// What a window does with the microphone now.
    #[serde(default)]
    pub(super) state: Option<String>,
    #[serde(default)]
    pub(super) window: String,
    /// This window listens while F8 is held: it asks what is pointed at.
    #[serde(default)]
    pub(super) point: bool,
    /// Maya starts or ends speaking in this window.
    #[serde(default)]
    pub(super) speaking: Option<bool>,
    /// This window takes the words said after the wake word.
    #[serde(default)]
    pub(super) wake: Option<u64>,
}

pub(super) fn mic_report(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: MicReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.window.len() > 40 {
        return Err(refuse(Status::BadRequest, "No such window"));
    }
    if let Some(on) = req.on {
        app.switch_mics(std::slice::from_ref(&ctx.user_id), on);
    }
    if let Some(speaking) = req.speaking {
        app.tell_windows(|m| {
            if speaking {
                m.speaking.insert(req.window.clone(), Instant::now());
            } else {
                m.speaking.remove(&req.window);
            }
        });
    }
    match req.state.as_deref() {
        None => {}
        Some(s @ ("idle" | "listening" | "error")) => app.mic_state(&ctx.user_id, s, &req.window),
        Some(_) => return Err(refuse(Status::BadRequest, "No such state")),
    }
    let mut view = app.mic_view(&ctx.user_id);
    if req.point && app.mic_on(&ctx.user_id) {
        view["point"] = json!(locked(&app.mics)?.hold.take());
    }
    if let Some(turn) = req.wake {
        view["heard"] = json!(app.wake_take(ctx, turn));
    }
    Ok(view)
}

/// Tells a window what the microphone does, the moment it changes.
pub(super) fn mic_live<W: Write>(app: &AppState, ctx: &Ctx, w: &mut W) -> Result<(), String> {
    sse_start(w)?;
    let (began, mut last) = (Instant::now(), None);
    // The page asks again after this, so a window that is gone never keeps a connection for long.
    while began.elapsed() < Duration::from_secs(10 * 60) {
        if lock(&app.sessions)?.get_mut(&ctx.token, Instant::now()).is_none() {
            return Ok(());
        }
        let version = lock(&app.mics)?.version;
        let there = if last == Some(version) { sse_keepalive(w) } else { sse(w, &app.mic_view(&ctx.user_id)) };
        if !there {
            return Ok(());
        }
        last = Some(version);
        let held = lock(&app.mics)?;
        drop(app.mics_changed.wait_timeout_while(held, Duration::from_secs(10), |m| m.version == version).map_err(|e| e.to_string())?);
    }
    Ok(())
}

impl AppState {
    /// Local Whisper for other apps (`/v1/audio/transcriptions`, DeskDive), which have their own microphone.
    pub(crate) fn transcribe_wav(&self, body: &[u8]) -> Result<(String, Option<String>), (Status, String)> {
        self.hear(body, &Default::default(), || true)
    }

    pub(super) fn hear(&self, body: &[u8], now: &crate::maya::voice::InFlight, wanted: impl Fn() -> bool) -> Result<(String, Option<String>), (Status, String)> {
        check_wav(body).map_err(|e| (Status::BadRequest, e.to_string()))?;
        let mut guard = self.voice.lock().map_err(|_| (Status::Internal, "voice lock poisoned".to_string()))?;
        let v = guard
            .as_mut()
            .ok_or((Status::Unavailable, "Voice is not set up. Choose a speech model in Settings, under This computer".to_string()))?;
        v.transcribe(body, now, &wanted).map_err(|e| {
            if !wanted() {
                return (Status::Conflict, crate::maya::voice::MUTED.to_string());
            }
            crate::maya::log::error(&format!("voice failed: {e}"));
            (Status::Internal, "Speech recognition failed; see server log".to_string())
        })
    }
}


// ---------- privacy preview ----------

#[derive(Deserialize)]
pub(super) struct ScrubReq {
    pub(super) text: String,
}

/// Shows what would leave the laptop if this text went to a cloud model. Nothing is sent or logged.
pub(super) fn scrub_preview(app: &AppState, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: ScrubReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.text.chars().count() > MAX_DOC_CHARS {
        return Err(refuse(Status::BadRequest, "Text must be at most 12,000 characters"));
    }
    let terms = private_terms(app, ctx).map_err(|e| refuse(Status::Internal, &e))?;
    let s = scrub::scrub(&req.text, &terms);
    let kinds: Vec<&str> = s.map.iter().map(|(p, _)| p.split('_').next().unwrap_or("")).collect();
    Ok(json!({ "text": s.text, "replaced": s.map.len(), "kinds": kinds }))
}

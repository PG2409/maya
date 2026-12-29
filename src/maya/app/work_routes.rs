use super::*;
use crate::maya::board::extract::View;
use crate::maya::recipes;
use crate::maya::supervise::Control;
use crate::maya::swarm::{self, Limits, Outcome, Places, ThinkError, Thinker};
use serde::Serialize;
use std::collections::HashMap;

// ---------- jobs ----------

#[derive(Deserialize, serde::Serialize, Clone, Default)]
pub(super) struct JobReq {
    pub(super) kind: String,
    pub(super) task: String,
    /// Code the user pasted for the code team to fix.
    #[serde(default)]
    pub(super) code: String,
    /// The document to explain.
    #[serde(default)]
    pub(super) text: String,
    /// Run Inspector tests in the Python sandbox (executes model-written code).
    #[serde(default)]
    pub(super) run_tests: bool,
    /// A human approved this task (Vak approval rules, Graph1 irreversible steps).
    #[serde(default)]
    pub(super) approved: bool,
    /// Office non-admin employee confirmed an irreversible step to send to an administrator.
    #[serde(default)]
    pub(super) submit_for_approval: bool,
    /// File the code came from (IDE); picks the language and is named in the prompt.
    #[serde(default)]
    pub(super) path: String,
    /// Code team: write a plan for the user to review instead of code.
    #[serde(default)]
    pub(super) plan_only: bool,
    /// Canvas visual mode: chart, table, timeline, or flow.
    #[serde(default)]
    pub(super) mode: String,
}

/// Language the code team writes, from the file extension. Unknown or empty means Python.
pub(super) fn language_of(path: &str) -> &'static str {
    match path.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref() {
        Some("js" | "mjs" | "jsx") => "JavaScript",
        Some("ts" | "tsx") => "TypeScript",
        Some("rs") => "Rust",
        Some("html" | "htm") => "HTML",
        Some("css" | "scss") => "CSS",
        Some("go") => "Go",
        Some("java") => "Java",
        Some("cs") => "CSharp",
        Some("php") => "PHP",
        Some("rb") => "Ruby",
        Some("cpp" | "cc" | "cxx" | "hpp") => "C++",
        Some("c" | "h") => "C",
        _ => "Python",
    }
}

pub(super) fn task_for(kind: JobKind) -> Task {
    match kind {
        JobKind::Agents => Task::AgentTeam,
        JobKind::CodeFix => Task::CodeFix,
        JobKind::Doc => Task::Doc,
    }
}

pub(super) const MAX_APPROVALS_PER_USER: usize = 5;
pub(super) const MAX_APPROVALS_TOTAL: usize = 50;

pub(super) fn queue_pending_approval(
    app: &AppState,
    ctx: &Ctx,
    req: &JobReq,
    task: &str,
    rule_title: String,
    rule_id: String,
) -> Result<String, Refusal> {
    let mut pa = locked(&app.pending_approvals)?;
    if let Some(existing) = pa.iter().find(|p| p.requester_id == ctx.user_id && same_request(&p.req, req)) {
        return Ok(existing.id.clone());
    }
    if pa.iter().filter(|p| p.requester_id == ctx.user_id).count() >= MAX_APPROVALS_PER_USER {
        return Err(refuse(Status::TooManyRequests, "You already have 5 requests waiting for an administrator"));
    }
    if pa.len() >= MAX_APPROVALS_TOTAL {
        return Err(refuse(Status::TooManyRequests, "Too many requests are waiting for an administrator (50 max)"));
    }
    let id = hex(&random_bytes(8).map_err(|e| refuse(Status::Internal, &e))?);
    let task_preview: String = task.chars().take(300).collect();
    pa.push(PendingApproval {
        id: id.clone(),
        requester_id: ctx.user_id.clone(),
        requester_name: ctx.name.clone(),
        rule_title,
        rule_id,
        task: task_preview,
        created_at: now_unix(),
        req: req.clone(),
    });
    save_pending_approvals(&app.root, &pa)?;
    Ok(id)
}

pub(super) fn start_job(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, req: JobReq) -> Result<String, Refusal> {
    start_job_as(app, engine, ctx, req, None)
}

/// What the company's rules say about a request.
pub(super) fn company_verdict(app: &AppState, task_kind: &str, text: &str) -> Result<Verdict, Refusal> {
    let rules = PolicyService::rules(&app.org_dir()).map_err(|e| refuse(Status::Internal, &e))?;
    let lower = text.to_ascii_lowercase();
    Ok(PolicyService::check(
        &rules,
        &Facts {
            task_kind,
            day_of_week: weekday(now_unix(), utc_offset()),
            text,
            irreversible: IRREVERSIBLE_WORDS.iter().any(|w| lower.contains(w)),
        },
    ))
}

pub(super) fn create_job_entry(
    app: &AppState,
    ctx: &Ctx,
    kind: JobKind,
    task: &str,
    key: u64,
    approved_by: Option<&str>,
) -> Result<String, Refusal> {
    let id = hex(&random_bytes(8).map_err(|e| refuse(Status::Internal, &e))?);
    let mut jobs = lock(&app.jobs).map_err(|e| refuse(Status::Internal, &e))?;
    jobs.create(&id, &ctx.user_id, kind, task, now_unix(), key);
    if let Some(admin_name) = approved_by {
        jobs.set_approved_by(&id, admin_name);
    }
    Ok(id)
}

/// Checks the request and starts it in the background; returns the job id.
pub(super) fn start_job_as(
    app: &AppState,
    engine: Option<&Engine>,
    ctx: &Ctx,
    mut req: JobReq,
    approved_by: Option<&str>,
) -> Result<String, Refusal> {
    let kind = JobKind::parse(&req.kind).ok_or_else(|| refuse(Status::BadRequest, "Unknown job kind"))?;
    let task = req.task.trim().to_string();
    if task.is_empty() || task.chars().count() > MAX_TASK_CHARS {
        return Err(refuse(Status::BadRequest, "Task must be 1-4000 characters"));
    }
    if req.code.len() > MAX_CODE_BYTES {
        return Err(refuse(Status::BadRequest, "Code must be at most 8 KB (the model's context is 4k tokens)"));
    }
    if req.text.chars().count() > MAX_DOC_CHARS {
        return Err(refuse(Status::BadRequest, "Documents must be at most 12,000 characters; split longer ones"));
    }
    if kind == JobKind::Doc && req.text.trim().is_empty() {
        return Err(refuse(Status::BadRequest, "Paste or upload the document first"));
    }
    if req.path.len() > 512 {
        return Err(refuse(Status::BadRequest, "Path must be at most 512 bytes"));
    }
    if req.mode.len() > 64 {
        return Err(refuse(Status::BadRequest, "Mode must be at most 64 bytes"));
    }
    if ctx.kind == AccountKind::Office && req.approved && approved_by.is_none() && !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can approve office tasks"));
    }
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (kind.as_str(), &task, &req.code, &req.text, &req.path, &req.mode, req.run_tests, req.approved, req.plan_only).hash(&mut h);
        h.finish()
    };
    if let Some(id) = lock(&app.jobs).map_err(|e| refuse(Status::Internal, &e))?.active_with_key(&ctx.user_id, key) {
        return Ok(id);
    }
    let plan = provider_router::plan(ctx.kind, task_for(kind), None, false).map_err(|e| refuse(Status::Forbidden, e))?;
    let org = app.org_dir();

    // Vak: the company's rules are checked before any agent acts.
    if ctx.kind == AccountKind::Office {
        let verdict = company_verdict(app, kind.as_str(), &format!("{task}\n{}\n{}\n{}\n{}", req.path, req.mode, req.text, req.code))?;
        let acting_as_admin = approved_by.is_some() || is_admin(app, ctx);
        match verdict.action {
            RuleAction::Deny => {
                return Err(Refusal { status: Status::Forbidden, body: json!({ "error": format!("Blocked by company rule: {}", verdict.title.unwrap_or_default()), "rule": verdict.rule_id }) })
            }
            RuleAction::RequireApproval if !acting_as_admin => {
                let rule_title = verdict.title.clone().unwrap_or_else(|| "Company rule".into());
                let rule_id = verdict.rule_id.clone().unwrap_or_else(|| "rule".into());
                let id = queue_pending_approval(app, ctx, &req, &task, rule_title.clone(), rule_id)?;
                return Err(Refusal { status: Status::Conflict, body: json!({
                    "error": "Waiting for an administrator",
                    "waiting_admin": true,
                    "approval_id": id,
                    "rule_title": rule_title,
                    "approval_needed": verdict
                }) });
            }
            _ if req.submit_for_approval && !acting_as_admin => {
                let id = queue_pending_approval(app, ctx, &req, &task, "Irreversible step".into(), "Irreversible step".into())?;
                return Err(Refusal { status: Status::Conflict, body: json!({
                    "error": "Sent to your administrator",
                    "waiting_admin": true,
                    "sent_to_admin": true,
                    "approval_id": id,
                    "rule_title": "Irreversible step"
                }) });
            }
            RuleAction::RequireApproval if !req.approved => {
                return Err(Refusal { status: Status::Conflict, body: json!({ "error": "This task needs an administrator's approval first", "approval_needed": verdict }) })
            }
            _ if req.approved => {
                // Every human approval is audited: a Vak rule, or an agent step the planner marked irreversible (G-3).
                let approver = approved_by.unwrap_or(&ctx.name);
                let rule = verdict.rule_id.unwrap_or_else(|| "Irreversible step".into());
                let entry = json!({ "task": task, "rule": rule, "decided_by": "human", "approver": approver, "unix_time": now_unix() });
                PolicyService::record(&org, &entry).map_err(|e| refuse(Status::Internal, &e))?;
            }
            _ => {}
        }
    }

    let engine = Arc::clone(engine.ok_or_else(|| refuse(Status::Unavailable, "No model is loaded"))?);
    let id = create_job_entry(app, ctx, kind, &task, key, approved_by)?;
    let jc = JobCtx {
        id: id.clone(),
        user_id: ctx.user_id.clone(),
        kind,
        space: ctx.space.clone(),
        plan,
        profile: style::load(&ctx.space),
        jobs: Arc::clone(&app.jobs),
        harness: app.harness.as_ref().map(|h| h.select(kind.as_str(), language_of(&req.path), &task)).unwrap_or_default(),
        engine_queue: Arc::clone(&app.engine_queue),
    };
    req.task = task;
    std::thread::spawn(move || finish_job(&jc.jobs, &jc.id, || run_job(&jc, &engine, &req)));
    Ok(id)
}

/// Runs a job and records how it ended.
pub(super) fn finish_job(jobs: &Mutex<Jobs>, id: &str, run: impl FnOnce() -> Result<(), String>) {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|_| Err("The task stopped unexpectedly. Try again".into()));
    let status = match &res {
        Ok(()) => JobStatus::Done,
        Err(e) => {
            if let Ok(mut j) = jobs.lock() {
                j.push(id, json!({ "error": e }));
            }
            JobStatus::Failed
        }
    };
    if let Ok(mut j) = jobs.lock() {
        j.set_status(id, status);
    }
}

pub(super) fn list_approvals(app: &AppState, ctx: &Ctx) -> Result<Value, Refusal> {
    if ctx.kind != AccountKind::Office {
        return Err(refuse(Status::Forbidden, "This is part of the office space"));
    }
    let admin = is_admin(app, ctx);
    let pa = locked(&app.pending_approvals)?;
    // The saved request (full document, code, path, internal switches) never reaches the page: only what a person needs to decide.
    let items: Vec<Value> = pa.iter().filter(|p| admin || p.requester_id == ctx.user_id).map(approval_view).collect();
    Ok(json!({ "approvals": items }))
}

pub(super) fn approval_view(p: &PendingApproval) -> Value {
    let doc = if p.req.text.trim().is_empty() { &p.req.code } else { &p.req.text };
    json!({
        "id": p.id,
        "requester_name": p.requester_name,
        "rule_title": p.rule_title,
        "task": p.task,
        "created_at": p.created_at,
        "doc_preview": doc.trim().chars().take(300).collect::<String>(),
    })
}

/// Two requests are the same only if everything the job would act on is the same.
pub(super) fn same_request(a: &JobReq, b: &JobReq) -> bool {
    a.kind == b.kind
        && a.task.trim() == b.task.trim()
        && a.text == b.text
        && a.code == b.code
        && a.path == b.path
        && a.mode == b.mode
        && a.run_tests == b.run_tests
        && a.plan_only == b.plan_only
}

pub(super) fn approve_pending_job_with<F>(app: &AppState, ctx: &Ctx, id: &str, starter: F) -> Result<Value, Refusal>
where
    F: FnOnce(&Ctx, JobReq, &str) -> Result<String, Refusal>,
{
    if ctx.kind != AccountKind::Office || !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can approve office tasks"));
    }
    let item = {
        let mut pa = locked(&app.pending_approvals)?;
        let Some(pos) = pa.iter().position(|p| p.id == id) else {
            return Err(refuse(Status::NotFound, "Approval request not found"));
        };
        let removed = pa.remove(pos);
        if let Err(e) = save_pending_approvals(&app.root, &pa) {
            pa.insert(pos, removed);
            return Err(e);
        }
        removed
    };
    app.sync_accounts_from_disk();
    let req_name = {
        let accounts = locked(&app.accounts)?;
        let Some(acc) = accounts.by_id(&item.requester_id).filter(|a| a.kind == AccountKind::Office) else {
            return Err(refuse(Status::Conflict, "The requesting employee account no longer exists"));
        };
        acc.name.clone()
    };
    let employee_ctx = Ctx {
        token: String::new(),
        user_id: item.requester_id.clone(),
        kind: AccountKind::Office,
        name: req_name,
        flagged: None,
        space: space_dir(&app.root, AccountKind::Office, &item.requester_id),
    };
    let mut req = item.req.clone();
    req.approved = true;
    match starter(&employee_ctx, req, &ctx.name) {
        Ok(job_id) => Ok(json!({ "job": job_id })),
        Err(e) => {
            if let Ok(mut pa) = locked(&app.pending_approvals) {
                if pa.len() < MAX_APPROVALS_TOTAL {
                    pa.push(item);
                    if let Err(se) = save_pending_approvals(&app.root, &pa) {
                        crate::maya::log::error(&format!("failed to save restored approval: {:?}", se.body));
                    }
                }
            }
            Err(e)
        }
    }
}

pub(super) fn approve_pending_job(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    approve_pending_job_with(app, ctx, id, |emp_ctx, req, admin_name| {
        start_job_as(app, engine, emp_ctx, req, Some(admin_name))
    })
}

pub(super) fn deny_pending_job(app: &AppState, ctx: &Ctx, id: &str) -> Result<Value, Refusal> {
    if ctx.kind != AccountKind::Office || !is_admin(app, ctx) {
        return Err(refuse(Status::Forbidden, "Only an administrator can deny office tasks"));
    }
    let mut pa = locked(&app.pending_approvals)?;
    let Some(pos) = pa.iter().position(|p| p.id == id) else {
        return Err(refuse(Status::NotFound, "Approval request not found"));
    };
    pa.remove(pos);
    save_pending_approvals(&app.root, &pa)?;
    Ok(json!({ "ok": true }))
}

pub(super) struct JobCtx {
    pub(super) id: String,
    pub(super) user_id: String,
    pub(super) kind: JobKind,
    pub(super) space: PathBuf,
    pub(super) plan: Plan,
    pub(super) profile: UserStyleProfile,
    pub(super) jobs: Arc<Mutex<Jobs>>,
    pub(super) harness: Selection,
    pub(super) engine_queue: Arc<EngineQueue>,
}

impl JobCtx {
    pub(super) fn emit(&self, v: Value) -> bool {
        self.jobs.lock().map(|mut j| j.push(&self.id, v)).unwrap_or(false)
    }
}

/// Reports each model call so the user sees the team working; stops when the job is cancelled.
pub(super) struct Tap<'a, 'b> {
    pub(super) inner: &'a mut dyn Agent,
    pub(super) emit: &'b dyn Fn(Value) -> bool,
    pub(super) calls: usize,
    /// Name shown for calls whose prompt names no role (single-model jobs).
    pub(super) fallback: &'static str,
}

/// The agent making a model call, read from its system prompt ("Role: LEADER", "You are coder-1, ...").
pub(super) fn agent_name(system: &str, fallback: &str) -> String {
    if let Some(role) = system.split("Role: ").nth(1).and_then(|r| r.split_whitespace().next()) {
        let lower = role.to_lowercase();
        let mut c = lower.chars();
        return c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default();
    }
    if let Some(rest) = system.split("You are ").nth(1) {
        let rest = rest.strip_prefix("the ").unwrap_or(rest);
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '-').collect();
        if !name.is_empty() && name != "one" {
            return name;
        }
    }
    fallback.to_string()
}

impl Agent for Tap<'_, '_> {
    fn complete(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<String, String> {
        self.calls += 1;
        if !(self.emit)(json!({ "progress": self.calls, "agent": agent_name(system, self.fallback) })) {
            return Err("cancelled".into());
        }
        self.inner.complete(system, user, max_tokens)
    }

    fn set_persona(&mut self, steer: &[(String, f32)]) -> Result<(), String> {
        self.inner.set_persona(steer)
    }

    fn steering_available(&self, concepts: &[&str]) -> bool {
        self.inner.steering_available(concepts)
    }
}

/// Lets the shared loop (`board::run`) ask the model this job already holds, and report each call to the page.
struct JobThinker<'a> {
    agent: &'a mut dyn Agent,
}

impl Thinker for JobThinker<'_> {
    fn think(&mut self, _to: &Thinking, view: &View, shape: &str) -> Result<String, ThinkError> {
        let system = format!("You are one agent in a team. Use only the notes given. {shape}");
        let notes: String = view.nodes.iter().map(|n| format!("\n\n{}:\n{}", swarm::label(view, shape, n), n.text)).collect();
        self.agent.complete(&system, &format!("{}{notes}", view.objective), 700).map_err(ThinkError::Refused)
    }
}

/// The three kinds of job run on the same loop as goals: a board from `recipes`, then `swarm::run`.
// shortcut: one model, one pass and one check; the old several-coders team, leaderboard and mood steering
// are gone from this path. Add them back as extra steps of the recipe if the single pass proves too weak.
pub(super) fn run_job(jc: &JobCtx, engine: &Engine, req: &JobReq) -> Result<(), String> {
    let emit = |v: Value| jc.emit(v);
    let mut guard = acquire_for_answer(&jc.engine_queue, None, engine, None, |ev| match ev {
        Some(ahead) => emit(json!({ "status": "waiting for the model", "ahead": ahead })),
        None => true,
    })?;
    if let Ok(mut j) = jc.jobs.lock() {
        j.set_status(&jc.id, JobStatus::Running);
    }
    let st = &mut *guard;
    let mut agent = EngineAgent::new(st.engine_mut()?, 0.0);
    emit(json!({ "status": "running" }));
    if !jc.harness.used.is_empty() {
        emit(json!({ "harness": jc.harness.used }));
    }
    // The engine enforces the real context limit; the chars/3 guard is for offline failure reports.
    let hooks = jc.harness.hooks.iter().filter(|h| !matches!(h, HookSpec::ContextGuard { .. })).cloned().collect();
    let mut hooked = HookedAgent::new(&mut agent, hooks, jc.harness.skills.clone());
    let fallback = match jc.kind {
        JobKind::Doc => "Analyst",
        JobKind::Agents | JobKind::CodeFix => "Maya",
    };
    let mut tap = Tap { inner: &mut hooked, emit: &emit, calls: 0, fallback };
    let space_kind = if jc.plan.agent_moods { "personal" } else { "office" };
    let done = run_on_board(&jc.space, &jc.user_id, space_kind, jc.kind, &jc.profile, req, &mut tap, &|id| {
        emit(json!({ "goal": id }));
    })?;
    drop(agent);
    drop(guard);
    emit(done);
    Ok(())
}

/// A board for the job, run to its end by the shared loop, and what the page shows of the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_on_board(
    space: &Path,
    user_id: &str,
    space_kind: &str,
    kind: JobKind,
    profile: &UserStyleProfile,
    req: &JobReq,
    agent: &mut dyn Agent,
    on_board: &dyn Fn(&str),
) -> Result<Value, String> {
    // Agents may be told to act: a task with a destructive word waits for a person's approval before the model is asked at all.
    let lower = req.task.to_ascii_lowercase();
    if kind == JobKind::Agents && !req.approved && IRREVERSIBLE_WORDS.iter().any(|w| lower.contains(w)) {
        return Ok(json!({ "answer": "", "needs_approval": true, "done": true }));
    }
    let mode = match req.mode.as_str() {
        "table" | "timeline" | "flow" | "chart" => req.mode.as_str(),
        _ => "chart",
    };
    let schema_hint = match mode {
        "table" => r#"{"kind":"table","headers":["Col1","Col2"],"rows":[{"cells":["a","b"],"row":1}]}"#,
        "timeline" => r#"{"kind":"timeline","events":[{"label":"...","date":"not stated","row":1}]}"#,
        "flow" => r#"{"kind":"flow","steps":[{"id":"s1","label":"...","next":["s2"],"row":1}]}"#,
        _ => r#"{"kind":"chart","title":"...","rows_used":[1,2]}"#,
    };
    let mut store = match kind {
        JobKind::Agents => recipes::agents(space, &req.task, space_kind, user_id)?,
        JobKind::CodeFix => {
            let with_file = if req.path.is_empty() { String::new() } else { format!(" (file {})", req.path) };
            let ask = format!("{}{with_file}. Keep the user's own style ({}); name the parts of the file you change.", req.task, language_of(&req.path));
            let ask = match profile.coding.as_ref() {
                Some(c) => format!("{ask}\n\n{}", c.summary()),
                None => ask,
            };
            recipes::code_fix(space, &ask, &req.code, req.plan_only, space_kind, user_id)?
        }
        JobKind::Doc => {
            let ask = format!("{}\n\nReturn a short plain-word summary, and include a ```json block matching this schema (use 1-based line/row numbers from the document): {schema_hint}", req.task);
            recipes::doc(space, &ask, &req.text, space_kind, user_id)?
        }
    };
    on_board(store.id());
    let places = Places {
        mode: RunMode::Offline,
        here: vec![Thinking::ThisComputer { model: "job".into() }],
        away: Vec::new(),
        system2: None,
        picks: Default::default(),
        caps: Vec::new(),
        price: Vec::new(),
        spread: Vec::new(),
    };
    match swarm::run(&mut store, &places, &mut JobThinker { agent }, &Control::default(), &Limits::default())? {
        Outcome::Done => {}
        Outcome::NeedsYou(why) => return Err(why),
        Outcome::Stopped | Outcome::Paused | Outcome::Waiting(_) => return Err("Stopped".into()),
    }
    let answer = swarm::answer(store.board()).unwrap_or_default();
    let mut done = match kind {
        JobKind::Agents => json!({ "answer": answer, "needs_approval": false }),
        JobKind::CodeFix if req.plan_only => json!({ "plan": answer.trim() }),
        JobKind::CodeFix => {
            let code = crate::maya::graph1::code_team::extract_code(&answer);
            let best = json!({ "coder": "Maya", "code": code, "open_bugs": Vec::<String>::new(), "on_intent": true, "innovative": false });
            json!({ "best": best, "original": req.code.trim(), "checks": "A second pass read it against your request. No tests were run", "coders": 1, "needs_approval": false })
        }
        JobKind::Doc => json!({ "answer": answer, "visual": parse_canvas_json(&answer, mode) }),
    };
    done["done"] = json!(true);
    Ok(done)
}

#[cfg(test)]
mod spine_tests {
    use super::*;
    use crate::maya::graph1::FakeAgent;

    const PASS: &str = r#"{"pass":true,"why":"ok"}"#;
    const FAIL: &str = r#"{"pass":false,"why":"misses the point"}"#;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_spine_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn req(kind: &str) -> JobReq {
        JobReq { kind: kind.into(), task: "do it".into(), code: "def f(a, b):\n    return a / b\n".into(), text: "Sales were 5 in May.\nSales were 7 in June.".into(), ..JobReq::default() }
    }

    #[test]
    fn test_each_job_kind_runs_on_the_board_loop_and_gives_the_page_what_it_needs() {
        let d = dir("kinds");
        let run = |kind: JobKind, r: &JobReq, replies: Vec<&str>| {
            let mut agent = FakeAgent::new(replies);
            let seen = std::cell::RefCell::new(Vec::new());
            let out = run_on_board(&d, "u1", "personal", kind, &UserStyleProfile::default(), r, &mut agent, &|id| seen.borrow_mut().push(id.to_string()));
            (out, seen.into_inner())
        };
        let (out, boards) = run(JobKind::Agents, &req("agents"), vec!["1. Plan\n2. Do", PASS]);
        let out = out.unwrap();
        assert!(out["answer"].as_str().unwrap().contains("Plan") && out["done"] == true && out["needs_approval"] == false, "{out}");
        assert_eq!(boards.len(), 1, "the board is named so the page can open it");

        let (out, _) = run(JobKind::CodeFix, &req("code_fix"), vec!["```python\ndef f(a, b):\n    return a / b if b else 0\n```", PASS]);
        let out = out.unwrap();
        assert!(out["best"]["code"].as_str().unwrap().contains("if b else 0") && out["original"].as_str().unwrap().starts_with("def f"), "{out}");

        let plan = JobReq { plan_only: true, ..req("code_fix") };
        let (out, _) = run(JobKind::CodeFix, &plan, vec!["1. Guard b\n2. Return 0", PASS]);
        assert!(out.unwrap()["plan"].as_str().unwrap().starts_with("1. Guard b"));

        let doc = JobReq { mode: "chart".into(), ..req("doc") };
        let (out, _) = run(JobKind::Doc, &doc, vec!["Sales rose.\n```json\n{\"kind\":\"chart\",\"title\":\"Sales\",\"rows_used\":[1,2]}\n```", PASS]);
        let out = out.unwrap();
        assert!(out["answer"].as_str().unwrap().contains("Sales rose") && out["done"] == true, "{out}");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn test_an_irreversible_task_stops_for_approval_before_any_model_call_and_runs_once_approved() {
        struct Never;
        impl Agent for Never {
            fn complete(&mut self, _s: &str, _u: &str, _m: u32) -> Result<String, String> {
                panic!("no model call before approval")
            }
        }
        let d = dir("irrev");
        let ask = JobReq { task: "delete stale rows in production".into(), ..req("agents") };
        let seen = std::cell::Cell::new(false);
        let out = run_on_board(&d, "u1", "personal", JobKind::Agents, &UserStyleProfile::default(), &ask, &mut Never, &|_| seen.set(true)).unwrap();
        assert_eq!((out["needs_approval"].as_bool(), out["done"].as_bool(), seen.get()), (Some(true), Some(true), false), "{out}");
        // The same words in a code fix or a document are text to read, not an action: only agents can be told to act.
        let approved = JobReq { approved: true, ..ask };
        let mut agent = FakeAgent::new(vec!["1. Back up\n2. Delete", PASS]);
        let out = run_on_board(&d, "u1", "personal", JobKind::Agents, &UserStyleProfile::default(), &approved, &mut agent, &|_| {}).unwrap();
        assert!(out["answer"].as_str().unwrap().contains("Back up") && out["needs_approval"] == false, "{out}");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn test_a_failed_check_is_not_shown_as_done_and_stop_ends_the_job() {
        let d = dir("fails");
        let mut agent = FakeAgent::new(vec!["a", FAIL, "b", FAIL, "c", FAIL, "d", FAIL]);
        let out = run_on_board(&d, "u1", "personal", JobKind::Agents, &UserStyleProfile::default(), &req("agents"), &mut agent, &|_| {});
        assert!(out.is_err(), "a result that keeps failing its check is never delivered as finished");
        // A cancelled job: the tap tells the model call to stop, and the loop gives up at once.
        struct Cancelled;
        impl Agent for Cancelled {
            fn complete(&mut self, _s: &str, _u: &str, _m: u32) -> Result<String, String> {
                Err("cancelled".into())
            }
        }
        let t = std::time::Instant::now();
        let out = run_on_board(&d, "u1", "personal", JobKind::Doc, &UserStyleProfile::default(), &req("doc"), &mut Cancelled, &|_| {});
        assert_eq!(out.unwrap_err(), "cancelled");
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(d);
    }
}

#[derive(Deserialize)]
pub(super) struct DispatchReq {
    pub(super) text: String,
    #[serde(default)]
    pub(super) code: String,
    #[serde(default)]
    pub(super) approved: bool,
    /// Asked in "Ask Maya", over another app: "what is this?" means that app.
    #[serde(default)]
    pub(super) over: bool,
    /// "See screen" is on: every question comes with a look at the screen.
    #[serde(default)]
    pub(super) see: bool,
}

/// One typed or spoken command can start several agents at once; plain questions go to chat.
pub(super) fn dispatch(app: &AppState, engine: Option<&Engine>, ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: DispatchReq = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if req.text.trim().is_empty() || req.text.chars().count() > MAX_TASK_CHARS {
        return Err(refuse(Status::BadRequest, "Say or type 1-4000 characters"));
    }
    supersede(app, ctx);
    // "[Pointed at ...] open this": the mark is for the model, the command is what follows it.
    let (at, said) = crate::maya::voice::pointed(&req.text);
    if let Some(command) = agents::parse(said).filter(|_| ctx.kind == AccountKind::Personal) {
        let bad = |e: String| refuse(Status::BadRequest, &e);
        let agent = match command {
            agents::Command::Make { name, text, at } => json!({ "made": agents::add(&ctx.space, &name, &text, at, local_now()).map_err(bad)? }),
            // The page says the agent's words to Maya, as if typed.
            agents::Command::Run(name) => json!({ "run": agents::run(&ctx.space, &name, local_now()).map_err(bad)? }),
        };
        return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "agent": agent }));
    }
    if let Some(offer) = desktop_offer(app, ctx, true, said)? {
        if let (Some(at), Some(id)) = (at, offer["proposal"].as_str()) {
            if let Some(p) = locked(&app.proposals)?.get_mut(id) {
                p.history.push(control::kept(&format!("The user pointed at {at}")));
            }
        }
        return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "desktop": offer }));
    }
    let (mut started, mut goals, mut chat, mut problems) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let intents = crate::maya::dispatch::classify(said);
    let asks = intents.iter().all(|i| matches!(i, Intent::Chat(_)));
    if app.local_files && asks && (req.see || (req.over && computer::points_at_screen(said))) {
        desktop_rules(app, ctx, &req.text)?;
        if let Some(mut offer) = new_proposal(app, ctx, computer::Action::Screen, Vec::new()) {
            // The switch in the window is the user's OK for as long as it is on.
            if req.see && ctx.flagged.is_none() {
                offer["auto"] = json!(true);
            }
            return Ok(json!({ "jobs": [], "goals": [], "chat": [], "problems": [], "desktop": offer }));
        }
    }
    for intent in intents {
        match intent {
            Intent::Job(kind, task) if provider_router::plan(ctx.kind, task_for(kind), None, false).is_ok() => {
                let jr = JobReq { kind: kind.as_str().into(), task: task.clone(), code: req.code.clone(), approved: req.approved, ..JobReq::default() };
                match start_job(app, engine, ctx, jr) {
                    Ok(id) => started.push(json!({ "id": id, "kind": kind, "title": task })),
                    Err(r) => problems.push(json!({ "task": task, "status": r.status.line(), "detail": r.body })),
                }
            }
            Intent::Learn(task) if ctx.kind == AccountKind::Personal => match goals::learn_now(app, ctx, engine, &task) {
                Ok(goal) => goals.push(goal),
                Err(r) => problems.push(json!({ "task": task, "status": r.status.line(), "detail": r.body })),
            },
            // Not available in this space: answer in chat instead.
            Intent::Job(_, t) | Intent::Learn(t) | Intent::Chat(t) => chat.push(t),
        }
    }
    if let (Some(at), Some(first)) = (at, chat.first_mut()) {
        *first = format!("[Pointed at {at}] {first}");
    }
    Ok(json!({ "jobs": started, "goals": goals, "chat": chat, "problems": problems }))
}

// ---------- a person's own agents ----------

/// This computer's clock, in seconds.
pub(super) fn local_now() -> i64 {
    i64::try_from(now_unix()).unwrap_or(0) + utc_offset()
}

pub(super) fn agents_view(ctx: &Ctx) -> Result<Value, Refusal> {
    let now = local_now();
    let all = agents::load(&ctx.space).map_err(|e| refuse(Status::Internal, &e))?;
    let rows: Vec<Value> = all.iter().map(|a| json!({ "id": a.id, "name": a.name, "text": a.text, "at": a.at, "due": a.due(now) })).collect();
    Ok(json!({ "agents": rows }))
}

#[derive(Deserialize)]
pub(super) struct NewAgent {
    pub(super) text: String,
}

pub(super) fn agents_add(ctx: &Ctx, body: &[u8]) -> Result<Value, Refusal> {
    let req: NewAgent = parse(body).map_err(|e| refuse(Status::BadRequest, &e))?;
    if let agents::Command::Make { name, text, at } = agents::described(&req.text) {
        agents::add(&ctx.space, &name, &text, at, local_now()).map_err(|e| refuse(Status::BadRequest, &e))?;
    }
    agents_view(ctx)
}

// ---------- the queue of what each job did, polled by the page ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

pub struct Job {
    pub user_id: String,
    pub kind: JobKind,
    pub title: String,
    pub status: JobStatus,
    pub events: Vec<Value>,
    pub created: u64,
    pub approved_by: Option<String>,
    cancel: bool,
    /// Same request (kind, task and inputs): a repeat while it runs joins this job instead.
    key: u64,
}

const MAX_EVENTS: usize = 2_000;
const KEEP_PER_USER: usize = 30;

#[derive(Default)]
pub struct Jobs {
    map: HashMap<String, Job>,
}

impl Jobs {
    /// This user's queued or running job for the same request, if any. A double submit (Enter
    /// twice, voice plus typing, a client retry) then returns the existing job, never a second run.
    pub fn active_with_key(&self, user_id: &str, key: u64) -> Option<String> {
        self.map
            .iter()
            .find(|(_, j)| j.user_id == user_id && j.key == key && !j.cancel && matches!(j.status, JobStatus::Queued | JobStatus::Running))
            .map(|(id, _)| id.clone())
    }

    pub fn create(&mut self, id: &str, user_id: &str, kind: JobKind, title: &str, created: u64, key: u64) {
        // Forget the oldest finished jobs of this user beyond the limit.
        let mut mine: Vec<(u64, String)> = self
            .map
            .iter()
            .filter(|(_, j)| j.user_id == user_id && !matches!(j.status, JobStatus::Queued | JobStatus::Running))
            .map(|(k, j)| (j.created, k.clone()))
            .collect();
        mine.sort();
        for (_, k) in mine.iter().take(mine.len().saturating_sub(KEEP_PER_USER)) {
            self.map.remove(k);
        }
        let title: String = title.chars().take(80).collect();
        self.map.insert(
            id.to_string(),
            Job { user_id: user_id.to_string(), kind, title, status: JobStatus::Queued, events: Vec::new(), created, approved_by: None, cancel: false, key },
        );
    }

    pub fn set_approved_by(&mut self, id: &str, admin_name: &str) {
        if let Some(j) = self.map.get_mut(id) {
            j.approved_by = Some(admin_name.to_string());
        }
    }

    /// Adds an event; `false` tells the runner to stop (job cancelled or gone).
    pub fn push(&mut self, id: &str, ev: Value) -> bool {
        match self.map.get_mut(id) {
            Some(j) if !j.cancel => {
                if j.events.len() < MAX_EVENTS {
                    j.events.push(ev);
                }
                true
            }
            _ => false,
        }
    }

    pub fn set_status(&mut self, id: &str, status: JobStatus) {
        if let Some(j) = self.map.get_mut(id) {
            j.status = if j.cancel { JobStatus::Cancelled } else { status };
        }
    }

    /// Asks the runner to stop; `false` if the job is not this user's or does not exist.
    pub fn cancel(&mut self, user_id: &str, id: &str) -> bool {
        let Some(j) = self.map.get_mut(id).filter(|j| j.user_id == user_id) else {
            return false;
        };
        if matches!(j.status, JobStatus::Queued | JobStatus::Running) {
            j.cancel = true;
            j.status = JobStatus::Cancelled;
            true
        } else {
            false
        }
    }

    pub fn cancel_all(&mut self, user_id: Option<&str>) {
        for j in self.map.values_mut().filter(|j| user_id.is_none_or(|u| u == j.user_id) && matches!(j.status, JobStatus::Queued | JobStatus::Running)) {
            j.cancel = true;
        }
    }

    /// This user's jobs, newest first.
    pub fn list(&self, user_id: &str) -> Vec<Value> {
        let mut mine: Vec<(&String, &Job)> = self.map.iter().filter(|(_, j)| j.user_id == user_id).collect();
        mine.sort_by_key(|(_, j)| std::cmp::Reverse(j.created));
        mine.into_iter()
            .map(|(id, j)| serde_json::json!({ "id": id, "kind": j.kind, "title": j.title, "status": j.status, "created": j.created, "approved_by": j.approved_by }))
            .collect()
    }

    /// Events after index `after` of one of this user's jobs.
    pub fn events(&self, user_id: &str, id: &str, after: usize) -> Option<Value> {
        let j = self.map.get(id).filter(|j| j.user_id == user_id)?;
        Some(serde_json::json!({ "status": j.status, "kind": j.kind, "next": j.events.len(), "events": j.events.get(after..).unwrap_or(&[]) }))
    }
}

#[cfg(test)]
mod jobs_tests {
    use super::*;

    #[test]
    fn test_jobs_are_private_and_cancellable() {
        let mut j = Jobs::default();
        j.create("a", "u1", JobKind::Doc, "learn ml", 1, 7);
        assert_eq!(j.active_with_key("u1", 7).as_deref(), Some("a"), "a repeat joins the running job");
        assert!(j.active_with_key("u2", 7).is_none() && j.active_with_key("u1", 8).is_none());
        assert!(j.push("a", serde_json::json!({"x": 1})));
        assert!(j.events("u2", "a", 0).is_none(), "another user cannot read the job");
        assert_eq!(j.events("u1", "a", 0).unwrap()["events"].as_array().unwrap().len(), 1);
        assert!(!j.cancel("u2", "a"));
        assert!(j.cancel("u1", "a"));
        assert!(!j.push("a", serde_json::json!({})), "runner is told to stop");
        assert!(j.active_with_key("u1", 7).is_none(), "a cancelled job is not joined");
        j.set_status("a", JobStatus::Done);
        assert_eq!(j.list("u1")[0]["status"], "cancelled");
        assert!(j.list("u2").is_empty());
    }
}

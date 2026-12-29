//! The execution loop for a goal board: run, begin, act, look, run_beside, finish, give_up,
//! plus Places, Limits, and Outcome.

use crate::maya::board::extract::View;
use crate::maya::board::store::BoardStore;
use crate::maya::board::graph::OfflinePolicy;
use crate::maya::board::system2::{self, Facts, Route, System2};
use crate::maya::board::{Action, Board, ContextKind, ContextNode, Event, Role, TaskStatus, Thinking, WorkerNode, YOU};
use crate::local_model::LOW_MEMORY;
use crate::maya::run_mode::RunMode;
use crate::maya::supervise::Control;
use crate::maya::swarm::{
    answer, block_to_change, cargo_refusal, failures, judge, log, merge, node, output, parse_verdict,
    pick_block, require, sections, shape_at, shape_for, take_edits, tests_of, tokens, view_for, Cargo, Change, Op, Patch,
    ThinkError, Thinker, DIFF_SHAPE, FILE_TOKENS, FIND_SHAPE, LOCAL_TRIES, MAX_FOUND, MAX_READ,
    NOT_CHECKED, ONLINE_AT_ONCE, PICK_SHAPE, PLAIN_SHAPE, STALE, WHOLE_GOAL,
};
use crate::maya::tools::{self, Decision, Tool};
use crate::maya::{project, recipes};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The places a step may think in.
#[derive(Clone, Debug)]
pub struct Places {
    pub mode: RunMode,
    /// Models on this computer (the loaded one, a local server), in the order to try them.
    pub here: Vec<Thinking>,
    /// The user's providers and servers.
    pub away: Vec<Thinking>,
    /// The big model installed on this computer. It is loaded only for a code step that `System2::route` hands over.
    pub system2: Option<Thinking>,
    /// Steps the user placed by hand.
    pub picks: HashMap<String, Thinking>,
    /// What each place can do, from its files or what the person ticked. A place not listed can do nothing special.
    pub caps: Vec<(Thinking, crate::maya::models::ModelCapability)>,
    /// US cents per 1,000 tokens the person typed in for a provider. A quick step goes to the cheapest; one with no price comes last.
    pub price: Vec<(Thinking, f32)>,
    /// The thinking steps of an office goal, in order: each takes the next allowed provider, so no one provider sees them all.
    pub spread: Vec<String>,
}

pub(crate) fn leaves(t: &Thinking) -> bool {
    matches!(t, Thinking::MyServer { .. } | Thinking::Online { .. })
}

impl Places {
    /// The places for a goal. In Hybrid mode one that writes code stays on this computer, also its check, except
    /// for a step the person placed elsewhere; `System2::route` may later send the code step. Online mode is the
    /// person's own choice that nothing runs here.
    pub fn for_goal(&self, b: &Board) -> Self {
        let mut p = self.clone();
        if p.mode == RunMode::Hybrid && system2::is_code(b) {
            p.away.clear();
        }
        p
    }

    pub(crate) fn allowed(&self, t: &Thinking) -> bool {
        match self.mode {
            RunMode::Offline => !leaves(t),
            RunMode::Online => leaves(t),
            RunMode::Hybrid => true,
        }
    }

    /// Capability-aware model selection: never returns a place that lacks a required ability.
    pub fn choose_for(
        &self,
        step: &str,
        role: Role,
        failed: u32,
        down: &[Thinking],
        need: &crate::maya::models::ModelCapability,
        caps: &dyn Fn(&Thinking) -> crate::maya::models::ModelCapability,
    ) -> Result<Thinking, String> {
        let ok = |t: &&Thinking| self.allowed(t) && !down.contains(t) && caps(t).meets(need);
        let here: Vec<&Thinking> = self.here.iter().filter(ok).collect();
        let mut away: Vec<&Thinking> = self.away.iter().filter(ok).collect();
        if let Some(pick) = self.picks.get(step) {
            if !self.allowed(pick) {
                return Err("The place chosen for this step isn't allowed in this run mode".into());
            }
            if !down.contains(pick) && caps(pick).meets(need) {
                return Ok(pick.clone());
            }
            if !leaves(pick) {
                away.clear();
            }
        }
        // In Hybrid mode a code step never leaves by itself, however few models there are here.
        if role == Role::Coder && self.mode == RunMode::Hybrid {
            away.clear();
        }
        // Quick steps (picking files, one desktop action) go where it costs least. Slow thinking steps take turns across providers.
        let price = |t: &&Thinking| self.price.iter().find(|(p, _)| p == *t).map_or(f32::INFINITY, |(_, c)| *c);
        if matches!(role, Role::Retriever | Role::Desktop) {
            away.sort_by(|a, b| price(a).total_cmp(&price(b)));
        } else if let Some(turn) = self.spread.iter().position(|s| s == step).filter(|_| role != Role::Auditor && away.len() > 1) {
            let n = away.len();
            away.rotate_left(turn % n);
        }
        let pick = |list: &[&Thinking]| list.get(usize::from(role == Role::Auditor && list.len() > 1)).map(|t| (*t).clone());
        let (here, away) = (pick(&here), pick(&away));
        let found = match self.mode {
            RunMode::Offline => here,
            RunMode::Online => away,
            RunMode::Hybrid if failed >= LOCAL_TRIES && role != Role::Auditor => away.or(here),
            RunMode::Hybrid => here.or(away),
        };
        if let Some(t) = found {
            return Ok(t);
        }
        if let Some(msg) = crate::maya::models::ModelCapability::default().missing_message(need) {
            if self.here.iter().chain(self.away.iter()).any(|t| self.allowed(t) && !down.contains(t)) {
                return Err(msg);
            }
        }
        Err(match self.mode {
            RunMode::Offline => "No model is loaded. Choose one on the Models page.",
            RunMode::Hybrid if role == Role::Coder => system2::HERE_FIRST,
            RunMode::Online => "Maya is set to work online but has no key yet. Add one in Settings.",
            RunMode::Hybrid => "No model is available",
        }
        .into())
    }

    /// What a place can do.
    pub fn caps_of(&self, t: &Thinking) -> crate::maya::models::ModelCapability {
        self.caps.iter().find(|(p, _)| p == t).map(|(_, c)| c.clone()).unwrap_or_default()
    }

    /// As `choose_for`, with the abilities this `Places` knows.
    pub fn choose_need(&self, step: &str, role: Role, failed: u32, down: &[Thinking], need: &crate::maya::models::ModelCapability) -> Result<Thinking, String> {
        self.choose_for(step, role, failed, down, need, &|t| self.caps_of(t))
    }

    /// Where the next try of a step runs. `failed` counts tries whose result was refused; `down`
    /// holds the places that couldn't be reached.
    pub fn choose(&self, step: &str, role: Role, failed: u32, down: &[Thinking]) -> Result<Thinking, String> {
        self.choose_need(step, role, failed, down, &crate::maya::models::ModelCapability::default())
    }
}

/// What one run of a goal may use.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Model calls in all, including retries.
    pub calls: u32,
    /// Checked between calls: a call that is running is not cut off.
    pub time: Duration,
}

impl Limits {
    /// For a goal left alone with a model that may write one token a second.
    pub fn overnight() -> Self {
        Self { calls: 30, time: Duration::from_secs(8 * 3600) }
    }
}

impl Default for Limits {
    fn default() -> Self {
        // shortcut: fixed limits, make them settings when a real goal hits one.
        Self { calls: 30, time: Duration::from_secs(15 * 60) }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// The check kept failing, or a model couldn't answer. Says why.
    NeedsYou(String),
    Stopped,
    /// Everything that is left waits for a step the user paused.
    Paused,
    /// Steps that wait for the internet, with the first reason. The rest of the goal is done.
    Waiting(String),
}

pub(crate) fn set(store: &mut BoardStore, task: &str, to: TaskStatus) -> Result<(), String> {
    let from = store.board().tasks.get(task).ok_or("no such step")?.status;
    if from != to {
        store.append(Event::Status { task: task.into(), from, to })?;
    }
    Ok(())
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Puts a new worker on a step: who it works for, which tools it has, and until when.
fn begin(store: &mut BoardStore, ctl: &Control, id: &str, limits: &Limits) -> Result<String, String> {
    let b = store.board();
    let (role, goal) = (b.tasks.get(id).ok_or("no such step")?.role.unwrap_or(Role::Coder), b.goal.as_ref());
    let (allow, ask) = tools::for_role(role);
    let worker = WorkerNode {
        agent_id: format!("{id}#{}", b.workers.values().filter(|w| w.task == id).count() + 1),
        id: crate::maya::crypto::random_bytes(8).map(|b| b.iter().map(|x| format!("{x:02x}")).collect()).unwrap_or_default(),
        owner_user_id: goal.map(|g| g.user_id.clone()).unwrap_or_default(),
        workspace_kind: goal.map(|g| g.space.clone()).unwrap_or_default(),
        role,
        task: id.into(),
        allow,
        ask,
        // A last answer may still be on its way when the goal's own time is over.
        expires_at: unix_now() + 2 * limits.time.as_secs() + 60,
    };
    let name = worker.agent_id.clone();
    store.append(Event::Worker(worker))?;
    set(store, id, TaskStatus::Running)?;
    ctl.begin(id);
    Ok(name)
}


pub(crate) const SECRET_PAUSE: &str = "Paused: this goal tried to send a password or key twice";
const SECRET_HELD: &str = "A step holds a password or key. Look at what would be sent, then send it redacted or cancel.";
const SECRET_NOT_SENT: &str = "Not sent: it held a password or key.";

/// A step's text held a password or key and nothing was sent. The find is counted (the same step and text
/// count once) and the step waits for the person; `Some` when this was the second distinct find: the goal stops.
fn hold(store: &mut BoardStore, id: &str, review: (String, String, String, Vec<String>)) -> Result<Option<Outcome>, String> {
    let (preview, key, to, kinds) = review;
    store.append(Event::SecretFound { task: id.into(), hash: format!("{id}:{key}") })?;
    set(store, id, TaskStatus::Pending)?;
    if store.board().secret_finds.len() >= 2 {
        return Ok(Some(Outcome::NeedsYou(SECRET_PAUSE.into())));
    }
    store.append(Event::Held { task: id.into(), preview, key, to, kinds })?;
    Ok(None)
}

/// What this run knows of a code goal's tries. Lost with a restart, after which code stays here longer, never shorter.
#[derive(Default)]
struct CodeTries {
    checks_failed: bool,
    first_took: Duration,
    /// Where the next try goes when it leaves this computer.
    next: Option<Thinking>,
    /// Answers System 2 gave in this run.
    answers: u32,
    /// The kept answer the last result came from, to drop when it is refused.
    key: Option<String>,
}

/// Where the code step goes after a refusal.
fn next_try(b: &Board, places: &Places, thinker: &mut dyn Thinker, tries: &CodeTries, down: &[Thinking], refused: u32, why: &str) -> (Route, Option<Thinking>) {
    let to = System2::place(places, down);
    // The lock and confidential files hold back only what would leave this computer.
    let stays = to.as_ref().is_some_and(|to| !leaves(to));
    let mut facts = Facts {
        checks_failed: tries.checks_failed,
        tries: refused,
        first_took: tries.first_took,
        new_error: true,
        locked: !stays && thinker.locked(),
        confidential: !stays && to.as_ref().is_some_and(|to| System2::is_confidential(b, to)),
        provider: to.is_some(),
    };
    // Only when a second try here is still open is it worth testing the code as it was before.
    if facts.checks_failed && System2::route(&facts) == Route::Local {
        let run = block_to_change(b).map(|n| Change { path: n.source.clone(), old: n.text.clone(), new: n.text.clone() }).and_then(|c| {
            let file = thinker.patched(&c).ok()?;
            thinker.rust_tests(&c.path, &file)
        });
        let first = |s: &str| s.lines().next().map(str::to_string);
        facts.new_error = run.as_ref().and_then(cargo_refusal).and_then(|before| first(&before)) != first(why);
    }
    (System2::route(&facts), to)
}

/// Runs every step that isn't finished. Safe to call again after a stop or a crash.
pub fn run(store: &mut BoardStore, places: &Places, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits) -> Result<Outcome, String> {
    let checked = store.board().tasks.values().any(|t| t.role == Some(Role::Auditor) && t.deps.iter().any(|d| d == "write"));
    if !checked {
        return Err("A plan without a check step can't run".into());
    }
    let code = system2::is_code(store.board());
    let (all_places, places) = (places, &places.for_goal(store.board()));
    let mut tries = CodeTries::default();
    let (started, mut calls) = (Instant::now(), 0u32);
    let mut down: Vec<Thinking> = Vec::new();
    // Models that gave a step the same refused result again.
    let mut stuck: HashMap<String, Vec<Thinking>> = HashMap::new();
    // Steps that wait for the internet (`QueueUntilOnline`) and steps that run smaller (`DegradeWithNotice`), each with why.
    let mut waiting: HashMap<String, String> = HashMap::new();
    let mut degraded: HashMap<String, String> = HashMap::new();
    let interrupted: Vec<String> = store
        .board()
        .tasks
        .values()
        .filter(|t| matches!(t.status, TaskStatus::Running | TaskStatus::Stale | TaskStatus::Failed))
        .map(|t| t.id.clone())
        .collect();
    for id in interrupted {
        set(store, &id, TaskStatus::Pending)?;
    }
    let order: Vec<String> = {
        let graph = store.board().task_graph(WHOLE_GOAL)?;
        graph.topo_order.iter().map(|&i| graph.nodes[i].id.clone()).collect()
    };
    'steps: loop {
        take_edits(store, ctl)?;
        if ctl.stopped() {
            return Ok(Outcome::Stopped);
        }
        let b = store.board();
        let all: Vec<String> = order
            .iter()
            .filter(|id| {
                b.tasks.get(*id).is_some_and(|t| {
                    t.status == TaskStatus::Pending && !waiting.contains_key(*id) && b.held.get(*id).is_none_or(|h| h.answer.is_some()) && t.deps.iter().all(|d| b.tasks.get(d).is_some_and(|d| d.status == TaskStatus::Verified))
                })
            })
            .cloned()
            .collect();
        // The person said Cancel to a redacted text: this step ends, and the rest goes on.
        if let Some(id) = all.iter().find(|id| b.held.get(*id).is_some_and(|h| h.answer == Some(false))) {
            let id = id.clone();
            store.append(Event::HeldDone { task: id.clone() })?;
            return give_up(store, &id, SECRET_NOT_SENT.into());
        }
        if let Some(id) = all.iter().find(|id| ctl.is_cancelled(id)) {
            return give_up(store, id, "You cancelled this step. Start the goal again to do it after all.".into());
        }
        let ready: Vec<String> = all.iter().filter(|id| !ctl.is_held(id)).cloned().collect();
        let Some(id) = ready.first().cloned() else {
            if all.is_empty() && store.board().held.values().any(|h| h.answer.is_none()) {
                return Ok(Outcome::NeedsYou(SECRET_HELD.into()));
            }
            if let Some(why) = waiting.values().next().filter(|_| all.is_empty()) {
                return Ok(Outcome::Waiting(why.clone()));
            }
            return Ok(if all.is_empty() { Outcome::Done } else { Outcome::Paused });
        };
        let left = if started.elapsed() < limits.time { limits.calls.saturating_sub(calls) } else { 0 };
        let group = beside(store.board(), places, &ready, &down, left as usize);
        if group.len() > 1 {
            let forks: Vec<_> = group.iter().filter_map(|_| thinker.fork()).collect();
            if forks.len() == group.len() {
                calls += u32::try_from(group.len()).unwrap_or(u32::MAX);
                match run_beside(store, places, group.into_iter().zip(forks).collect(), &mut down, ctl, limits)? {
                    Some(out) => return Ok(out),
                    None => continue,
                }
            }
        }
        // A redacted text the person said yes to: this step's next send carries it.
        if let Some(h) = b.held.get(&id).filter(|h| h.answer == Some(true)) {
            thinker.accept(&id, &h.key);
        }
        let task = b.tasks[&id].clone();
        let role = task.role.unwrap_or(Role::Coder);
        // The check tries again when the work does, so it counts the work's failures.
        let failed = failures(b, if role == Role::Auditor { "write" } else { &id });
        let before = output(b, &id).map(|n| (n.id.clone(), n.hash.clone()));
        if role == Role::Action {
            match act(store, thinker, ctl, limits, &id)? {
                Some(out) => return Ok(out),
                None => continue,
            }
        }
        if role == Role::Retriever {
            match look(store, places, thinker, ctl, limits, &id, &mut down, &mut calls)? {
                Some(out) => return Ok(out),
                None => continue,
            }
        }
        let avoid = |down: &[Thinking]| [down, stuck.get(&id).map_or(&[], Vec::as_slice)].concat();
        // Cheap checks first. When the user gave tests, they are the check: no model is asked.
        let checking = Instant::now();
        let judged = match role {
            Role::Auditor => match judge(store.board(), thinker) {
                Ok(v) => v,
                Err(why) => return give_up(store, &id, why),
            },
            _ => None,
        };
        let cargo = judged.as_ref().map_or(Cargo::NotAsked, |j| j.2);
        if cargo == Cargo::Refused && !tries.checks_failed {
            (tries.checks_failed, tries.first_took) = (true, checking.elapsed());
        }
        let mut block = None;
        let done = if role == Role::Auditor { None } else { thinker.tool(store.board(), &id) };
        let (to, read, reply) = if let Some(done) = done {
            match done {
                Ok(reply) => {
                    let worker = begin(store, ctl, &id, limits)?;
                    log(store, &worker, &id, Tool::FindVideos, "YouTube", Decision::Done, "")?;
                    (Thinking::None, Vec::new(), reply)
                }
                Err(why) => return give_up(store, &id, why),
            }
        } else if let Some((pass, why, _)) = judged {
            let worker = begin(store, ctl, &id, limits)?;
            if !tests_of(store.board()).is_empty() {
                log(store, &worker, &id, Tool::RunTests, "your tests", if pass { Decision::Done } else { Decision::Failed }, &why)?;
            }
            let read = output(store.board(), "write").map(|n| n.id.clone()).into_iter().collect();
            (Thinking::None, read, serde_json::json!({ "pass": pass, "why": why }).to_string())
        } else {
            let sent_away = tries.next.clone().filter(|t| id == "write" && !avoid(&down).contains(t));
            let mut to = match sent_away.map_or_else(|| places.choose_need(&id, role, failed, &avoid(&down), &task.need), Ok) {
                Ok(to) => to,
                Err(why) => match task.offline {
                    OfflinePolicy::RunLocal => return Ok(Outcome::NeedsYou(why)),
                    // The rest of the goal goes on; this step tries again when the internet is back.
                    OfflinePolicy::QueueUntilOnline => {
                        waiting.insert(id.clone(), why);
                        continue 'steps;
                    }
                    // A smaller result from what is here, which starts by saying what is missing.
                    OfflinePolicy::DegradeWithNotice => match places.choose(&id, role, failed, &avoid(&down)) {
                        Ok(to) => {
                            degraded.insert(id.clone(), why);
                            to
                        }
                        Err(_) => return Ok(Outcome::NeedsYou(why)),
                    },
                },
            };
            // A model that can't tell right from wrong hands the check to one that can, if there is one.
            if role == Role::Auditor {
                let mut skip = down.clone();
                let mut next = to.clone();
                loop {
                    if thinker.can_check(&next) {
                        to = next;
                        break;
                    }
                    skip.push(next);
                    let Ok(other) = places.choose(&id, role, failed, &skip) else { break };
                    next = other;
                }
            }
            let worker = begin(store, ctl, &id, limits)?;
            if let Some(path) = block_to_change(store.board()).filter(|_| id == "write").map(|n| n.source.clone()) {
                if let Err(why) = thinker.lease(&path) {
                    log(store, &worker, &id, Tool::LockFile, &path, Decision::Refused, &why)?;
                    return give_up(store, &id, why);
                }
                log(store, &worker, &id, Tool::LockFile, &path, Decision::Allowed, "")?;
            }
            let (view, shape, reply) = loop {
                let shape = shape_at(store.board(), &id, &to);
                let view = match view_for(store, &id, &to) {
                    Ok(v) => v,
                    Err(why) => return give_up(store, &id, why),
                };
                let key = if shape == DIFF_SHAPE { question(store.board(), thinker, &view, &to) } else { None };
                if let Some(kept) = key.as_ref().and_then(|k| store.recall(k)) {
                    tries.key = key;
                    break (view, shape, kept);
                }
                if calls >= limits.calls || started.elapsed() >= limits.time {
                    return give_up(store, &id, "This goal reached its limit of work. Start it again to give it more.".into());
                }
                calls += 1;
                let reply = thinker.think(&to, &view, shape);
                if reply.is_err() && ctl.halted(&id) {
                    // Cut off by the user: the step isn't at fault and waits for its next turn.
                    set(store, &id, TaskStatus::Pending)?;
                    ctl.end(&id);
                    continue 'steps;
                }
                match reply {
                    Ok(reply) => {
                        if let Some(k) = &key {
                            if let Err(e) = store.remember(k, system2::Source::of(&to), &reply) {
                                crate::maya::log::error(&e);
                            }
                        }
                        tries.key = key;
                        break (view, shape, reply);
                    }
                    Err(ThinkError::Unreachable(why)) => {
                        down.push(to.clone());
                        let Ok(next) = places.choose_need(&id, role, failed, &avoid(&down), &task.need) else { return give_up(store, &id, why) };
                        store.append(Event::Rejected { task: id.clone(), reason: format!("{why} Carrying on with another model.") })?;
                        to = next;
                    }
                    // No room for the big model here: online instead, by the same rule as every other code step.
                    Err(ThinkError::Refused(why)) if why.starts_with(LOW_MEMORY) && all_places.system2.as_ref() == Some(&to) => {
                        down.push(to);
                        match next_try(store.board(), all_places, thinker, &tries, &down, LOCAL_TRIES, &why) {
                            (Route::System2, Some(next)) => {
                                store.append(Event::Rejected { task: id.clone(), reason: format!("{why} Carrying on with an online model.") })?;
                                tries.next = Some(next.clone());
                                to = next;
                            }
                            (Route::LocalQueue(rule) | Route::Unavailable(rule), _) => return give_up(store, &id, format!("{why} {rule}")),
                            _ => return give_up(store, &id, why),
                        }
                    }
                    Err(ThinkError::Refused(why)) => return give_up(store, &id, why),
                    Err(ThinkError::NeedsReview { preview, key, to, kinds }) => {
                        ctl.end(&id);
                        match hold(store, &id, (preview, key, to, kinds))? {
                            Some(out) => return Ok(out),
                            None => continue 'steps,
                        }
                    }
                }
            };
            if store.board().held.contains_key(&id) {
                store.append(Event::HeldDone { task: id.clone() })?;
            }
            if shape == FIND_SHAPE {
                block = pick_block(&reply, &view);
            }
            let reply = if shape == DIFF_SHAPE {
                tries.answers += 1;
                let old = block_to_change(store.board()).map(|n| n.text.clone()).unwrap_or_default();
                let diff = project::diff_in(&reply).ok_or_else(|| "The answer holds no diff".to_string());
                match diff.and_then(|d| project::apply_diff(&old, &d).map(|_| d)) {
                    Ok(d) => d,
                    Err(why) => {
                        ctl.end(&id);
                        forget(store, &mut tries);
                        store.append(Event::Placed { task: id.clone(), actual: to, read: view.nodes.iter().map(|n| n.id.clone()).collect() })?;
                        if tries.answers >= system2::ROUNDS {
                            return give_up(store, &id, format!("The online model's change can't be used: {why}"));
                        }
                        let n = store.board().contexts.keys().filter(|k| k.starts_with("unused")).count() + 1;
                        let note = node(format!("unused{n}"), ContextKind::Review, "check", &format!("Your last diff was not used: {why}."), 1);
                        store.append(Event::Rejected { task: id.clone(), reason: format!("The online model's change was not used: {why}.") })?;
                        store.append(Event::Context(note.clone()))?;
                        require(store, &id, &note.id)?;
                        set(store, &id, TaskStatus::Pending)?;
                        continue 'steps;
                    }
                }
            } else {
                // The big model here gives the whole code, which counts the same.
                tries.answers += u32::from(all_places.system2.as_ref() == Some(&to));
                reply
            };
            let reply = match degraded.get(&id) {
                Some(missing) if shape == PLAIN_SHAPE => format!("A smaller result: {missing}\n\n{reply}"),
                _ => reply,
            };
            (to, view.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>(), reply)
        };
        // Only an approval needs proof: a refusal costs a retry, a wrong approval costs the user.
        let trusted = role != Role::Auditor || to == Thinking::None || !parse_verdict(&reply).0 || thinker.can_check(&to);
        store.append(Event::Placed { task: id.clone(), actual: to.clone(), read: read.clone() })?;
        ctl.end(&id);
        take_edits(store, ctl)?;

        if role == Role::Auditor {
            let Some(target) = output(store.board(), "write").map(|n| n.id.clone()) else {
                return give_up(store, &id, "There is no result to check".into());
            };
            let (pass, why) = parse_verdict(&reply);
            let n = failed + 1;
            let text = match (pass, trusted) {
                (true, true) => format!("Passed: {why}"),
                (true, false) => format!("{NOT_CHECKED}: this model approves wrong work too"),
                (false, _) => format!("Failed the check: {why}"),
            };
            let prefix = if pass { "passed" } else { "review" };
            // After a change by the user the same check runs again, so its results are counted, not its refusals.
            let count = u32::try_from(store.board().contexts.values().filter(|c| c.kind == ContextKind::Review).count()).unwrap_or(u32::MAX - 1) + 1;
            // A refusal can quote the code, so it is as confidential as the code is.
            let confidential = block_to_change(store.board()).is_some_and(|b| b.confidential);
            let review = ContextNode { confidential, ..node(format!("{prefix}{count}"), ContextKind::Review, "check", &text, count) };
            match merge(store, &Patch { task: id.clone(), read, ops: vec![Op::Review { target, node: review.clone() }] }) {
                Ok(()) => {}
                // The user changed the result meanwhile: the new one is checked instead.
                Err(why) if why.starts_with(STALE) => {
                    set(store, &id, TaskStatus::Pending)?;
                    continue;
                }
                Err(why) => return give_up(store, &id, why),
            }
            if pass {
                set(store, &id, TaskStatus::Verified)?;
                continue;
            }
            require(store, "write", &review.id)?;
            recipes::after_refusal(store)?;
            let rounds = LOCAL_TRIES + u32::from(places.mode == RunMode::Hybrid && !places.away.is_empty());
            let (mut last, mut notice) = (n >= rounds, "");
            if code {
                forget(store, &mut tries);
                tries.next = None;
                if cargo == Cargo::TooSlow || tries.answers >= system2::ROUNDS {
                    last = true;
                } else if !places.picks.contains_key("write") {
                    match next_try(store.board(), all_places, thinker, &tries, &down, n, &why) {
                        (Route::System2, to) => (tries.next, last) = (to, false),
                        (Route::LocalQueue(w) | Route::Unavailable(w), _) => notice = w,
                        (Route::Local, _) => {}
                    }
                }
            }
            if last {
                set(store, "write", TaskStatus::Failed)?;
                // The rest of a trace is for the models.
                let why = why.lines().next().unwrap_or_default();
                return give_up(store, &id, format!("The result failed its check {n} times. Last reason: {why}{}{notice}", if notice.is_empty() { "" } else { ". " }));
            }
            if !notice.is_empty() {
                store.append(Event::Rejected { task: "write".into(), reason: notice.into() })?;
            }
            set(store, "write", TaskStatus::Pending)?;
            set(store, &id, TaskStatus::Pending)?;
            continue;
        }

        // The same refused result again: more tries with this model only cost time.
        // After a failed `cargo test`, the check that follows decides whether System 2 takes over.
        let may_go = tries.checks_failed && System2::place(all_places, &down).is_some();
        if failed > 0 && !may_go && before.as_ref().is_some_and(|(_, hash)| *hash == crate::convert::sha256_digest(reply.trim().as_bytes())) {
            let used = stuck.entry(id.clone()).or_default();
            used.push(to);
            let skip = [down.as_slice(), used].concat();
            if places.choose(&id, role, failed, &skip).is_err() {
                let last = store.board().contexts.values().filter(|n| n.kind == ContextKind::Review).max_by_key(|n| n.version);
                let why = last.map(|n| n.text.clone()).unwrap_or_default();
                return give_up(store, &id, format!("It gave the same refused result again, so Maya stopped it. {why}. Say more exactly what you want, or choose another model for this step."));
            }
            store.append(Event::Rejected { task: id.clone(), reason: "It gave the same refused result again. Another model takes over.".into() })?;
            set(store, &id, TaskStatus::Pending)?;
            continue;
        }
        if let Some(out) = finish(store, &id, before.map(|(old, _)| old), read, &reply, block)? {
            return Ok(out);
        }
    }
}

/// The name of exactly this question to System 2 (see `system2::answer_key`).
fn question(b: &Board, thinker: &mut dyn Thinker, view: &View, to: &Thinking) -> Option<String> {
    let packet = thinker.packet(view, DIFF_SHAPE)?;
    let block = block_to_change(b)?;
    let file = thinker.patched(&Change { path: block.source.clone(), old: block.text.clone(), new: block.text.clone() }).ok()?;
    let trace = b.contexts.values().filter(|n| n.kind == ContextKind::Review).max_by_key(|n| n.version).map_or("", |n| n.text.as_str());
    Some(system2::answer_key(&packet, &file, trace, to, system2::Source::of(to)))
}

/// A refused answer is not kept: the same question may get a better one.
fn forget(store: &BoardStore, tries: &mut CodeTries) {
    if let Some(Err(e)) = tries.key.take().map(|k| store.forget(&k)) {
        crate::maya::log::error(&e);
    }
}

/// The retriever's step. Code finds the files and reads them; the model only says which of the found
/// ones look useful, and a path it makes up is refused.
#[allow(clippy::too_many_arguments)]
fn look(store: &mut BoardStore, places: &Places, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits, id: &str, down: &mut Vec<Thinking>, calls: &mut u32) -> Result<Option<Outcome>, String> {
    let request = store.board().goal.as_ref().map(|g| g.text.clone()).unwrap_or_default();
    let worker = begin(store, ctl, id, limits)?;
    let found = match thinker.find_files(&request, MAX_FOUND) {
        Ok(f) if !f.is_empty() => f,
        Ok(_) => return give_up(store, id, "Nothing in this folder matches the request. Name a file, or a word that is in it.".into()).map(Some),
        Err(why) => return give_up(store, id, why).map(Some),
    };
    log(store, &worker, id, Tool::FindFiles, &request, Decision::Done, &format!("{} files", found.len()))?;
    let secret = found.iter().any(|(_, c)| *c);
    let n = store.board().contexts.keys().filter(|k| k.starts_with("files")).count() + 1;
    let list = found.iter().map(|(p, _)| p.as_str()).collect::<Vec<_>>().join("\n");
    let list = ContextNode { confidential: secret, ..node(format!("files{n}"), ContextKind::ToolOutput, id, &list, 1) };
    store.append(Event::Context(list.clone()))?;

    // Two files need no choice. Names of confidential files are not for a model elsewhere.
    let to = places.choose(id, Role::Retriever, 0, down).ok().filter(|to| found.len() > 2 && !(secret && leaves(to)) && *calls < limits.calls);
    let (mut picked, mut actual, mut read): (Vec<String>, _, _) = (Vec::new(), Thinking::None, Vec::new());
    if let Some(to) = to {
        *calls += 1;
        let objective = store.board().tasks.get(id).map(|t| t.goal.clone()).unwrap_or_default();
        let view = View { task: id.into(), objective, nodes: vec![list.clone()], constraints: Vec::new(), left_out: 0 };
        match thinker.think(&to, &view, PICK_SHAPE) {
            Ok(reply) => {
                for path in paths_in(&reply) {
                    if !found.iter().any(|(p, _)| *p == path) {
                        log(store, &worker, id, Tool::ReadFile, &path, Decision::Refused, "not one of the files that were found")?;
                    } else if !picked.contains(&path) {
                        picked.push(path);
                    }
                }
                (actual, read) = (to, vec![list.id]);
            }
            Err(_) if ctl.halted(id) => {
                set(store, id, TaskStatus::Pending)?;
                ctl.end(id);
                return Ok(None);
            }
            // The best matches do without a model.
            Err(ThinkError::Unreachable(_)) => down.push(to),
            Err(ThinkError::Refused(why)) => return give_up(store, id, why).map(Some),
            Err(ThinkError::NeedsReview { .. }) => return give_up(store, id, SECRET_NOT_SENT.into()).map(Some),
        }
    }
    picked.truncate(MAX_READ);
    if picked.is_empty() {
        picked = found.iter().take(MAX_READ - 1).map(|(p, _)| p.clone()).collect();
    }
    let share = FILE_TOKENS / picked.len();
    let mut done = Vec::new();
    for path in picked {
        // A run that was cut off here has already read some.
        if store.board().contexts.values().any(|c| c.kind == ContextKind::DocSection && c.source == path) {
            done.push(path);
            continue;
        }
        match thinker.read_file(&path) {
            Ok(file) => {
                log(store, &worker, id, Tool::ReadFile, &path, Decision::Done, "")?;
                for part in best_parts(&file.text, &request, share) {
                    let n = store.board().contexts.values().filter(|c| c.kind == ContextKind::DocSection).count() + 1;
                    let part = node(format!("f{n}"), ContextKind::DocSection, &path, &format!("From {path}:\n{part}"), 1);
                    let part = ContextNode { confidential: file.confidential, ..part };
                    let made = part.id.clone();
                    store.append(Event::Context(part))?;
                    require(store, "write", &made)?;
                    require(store, "check", &made)?;
                }
                done.push(path);
            }
            Err(why) => log(store, &worker, id, Tool::ReadFile, &path, Decision::Failed, &why)?,
        }
    }
    if done.is_empty() {
        return give_up(store, id, "None of the matching files could be read.".into()).map(Some);
    }
    store.append(Event::Placed { task: id.into(), actual, read })?;
    ctl.end(id);
    let before = output(store.board(), id).map(|n| n.id.clone());
    finish(store, id, before, Vec::new(), &format!("Read: {}", done.join(", ")), None)
}

/// The paths a model chose. It may give them as JSON or, when it is small, as plain lines.
fn paths_in(reply: &str) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Picks {
        read: Vec<String>,
    }
    let json = reply.find('{').zip(reply.rfind('}')).filter(|(a, b)| a < b).map(|(a, b)| &reply[a..=b]);
    json.and_then(|j| serde_json::from_str::<Picks>(j).ok()).map(|p| p.read).unwrap_or_default().into_iter().take(2 * MAX_READ).collect()
}

/// The parts of a file that share most words with the request, in the file's own order.
fn best_parts(text: &str, request: &str, most: usize) -> Vec<String> {
    let want = crate::maya::taste::words(request);
    let all = sections(text);
    let shared = |s: &str| crate::maya::taste::words(s).iter().filter(|w| w.len() > 2 && want.contains(w)).count();
    let mut ranked: Vec<usize> = (0..all.len()).collect();
    ranked.sort_by_key(|&i| std::cmp::Reverse(shared(&all[i])));
    let mut used = 0;
    let mut keep: Vec<usize> = ranked
        .into_iter()
        .filter(|&i| {
            // The name of the file is added to each part.
            let n = tokens(&all[i]) + 30;
            let fits = used + n <= most;
            used += if fits { n } else { 0 };
            fits
        })
        .collect();
    keep.sort_unstable();
    keep.into_iter().map(|i| all[i].clone()).collect()
}

/// What waits for the user's OK, if anything does.
pub fn asked(b: &Board) -> Option<&Action> {
    let (_, last) = b.actions.iter().rev().find(|(_, a)| !a.key.is_empty())?;
    let waits = matches!(last.decision, Decision::Asked | Decision::NeedsReview) && b.tasks.get(&last.task).is_some_and(|t| t.status != TaskStatus::Verified);
    // An answer that was changed since is another answer: it will be asked about again.
    let goal = b.goal.as_ref().map(|g| g.id.as_str()).unwrap_or_default();
    (waits && answer(b).is_some_and(|text| last.key == key_of(goal, &last.task, last.tool, &last.target, &text))).then_some(last)
}

/// Names one exact action in one goal and step: this tool, this target, this text. The same text sent from
/// another goal is another action.
pub(crate) fn key_of(goal: &str, step: &str, tool: Tool, target: &str, text: &str) -> String {
    crate::convert::sha256_digest(format!("{goal}\n{step}\n{tool:?}\n{target}\n{text}").as_bytes())
}

/// The last step of some goals: it sends or saves the answer, and only after the user said yes to
/// exactly this text. Every stage is written down first, so after a crash nothing happens twice.
fn act(store: &mut BoardStore, thinker: &mut dyn Thinker, ctl: &Control, limits: &Limits, id: &str) -> Result<Option<Outcome>, String> {
    let (Some(then), Some(text)) = (recipes::then(store.board()), answer(store.board())) else {
        return give_up(store, id, "There is nothing to send or save".into()).map(Some);
    };
    let (tool, target) = then.tool();
    let key = key_of(store.id(), id, tool, &target, &text);
    let last = store.board().actions.iter().rev().find(|(_, a)| a.task == id && a.key == key).map(|(_, a)| a.decision);
    let worker = begin(store, ctl, id, limits)?;
    ctl.end(id);
    let write = |store: &mut BoardStore, decision: Decision, detail: &str| {
        store.append(Event::Action(Action { worker: worker.clone(), task: id.into(), tool, target: target.clone(), decision, key: key.clone(), detail: detail.into() })).map(drop)
    };
    let may = store.board().workers.get(&worker).map_or(Decision::Refused, |w| tools::decide(w, tool, unix_now()));
    let made = match last {
        _ if may != Decision::Asked => {
            write(store, Decision::Refused, "this agent has no such tool")?;
            return give_up(store, id, "This agent may not do that".into()).map(Some);
        }
        Some(Decision::Approved) => {
            write(store, Decision::Started, "")?;
            match thinker.carry_out(&then, &text) {
                Ok(done) => {
                    write(store, Decision::Done, &done)?;
                    done
                }
                Err(why) => {
                    write(store, Decision::Failed, &why)?;
                    return give_up(store, id, why).map(Some);
                }
            }
        }
        Some(Decision::Done) => "This was already done.".to_string(),
        // The person has not looked yet: nothing runs, and nothing is written twice.
        Some(Decision::NeedsReview) => {
            set(store, id, TaskStatus::Pending)?;
            return Ok(Some(Outcome::NeedsYou("Maya closed while this was under way. Look first, then say whether it happened.".into())));
        }
        Some(Decision::Started) => {
            write(store, Decision::NeedsReview, "Maya closed while doing this, so it may already have happened. Look first.")?;
            set(store, id, TaskStatus::Pending)?;
            return Ok(Some(Outcome::NeedsYou("Maya closed while this was under way. Look first, then say whether it happened.".into())));
        }
        Some(Decision::Refused) => "Not done: you said no.".to_string(),
        waiting => {
            let detail = match waiting {
                Some(Decision::Failed) => "It didn't work the last time.",
                _ => "",
            };
            if waiting != Some(Decision::Asked) {
                write(store, Decision::Asked, detail)?;
            }
            set(store, id, TaskStatus::Pending)?;
            return Ok(Some(Outcome::NeedsYou("The answer is ready. The last step waits for your OK.".into())));
        }
    };
    store.append(Event::Placed { task: id.into(), actual: Thinking::None, read: Vec::new() })?;
    let before = output(store.board(), id).map(|n| n.id.clone());
    finish(store, id, before, Vec::new(), &made, None)
}

/// Writes down the user's answer to what was asked. `key` is the one they were shown.
pub fn decide(store: &mut BoardStore, step: &str, key: &str, allow: bool) -> Result<(), String> {
    let waiting = asked(store.board()).filter(|a| a.task == step && a.key == key);
    let mut a = waiting.cloned().ok_or("This changed since you opened it. Look at it again first.")?;
    a.worker = YOU.into();
    a.decision = if allow { Decision::Approved } else { Decision::Refused };
    a.detail.clear();
    store.append(Event::Action(a)).map(drop)
}

/// The person's answer to a redacted text: Send Redacted (`true`) or Cancel.
pub fn answer_held(store: &mut BoardStore, step: &str, key: &str, accepted: bool) -> Result<(), String> {
    let held = store.board().held.get(step).filter(|h| h.key == key && h.answer.is_none());
    if held.is_none() {
        return Err("This changed since you opened it. Look at it again first.".into());
    }
    store.append(Event::HeldAnswer { task: step.into(), key: key.into(), accepted }).map(drop)
}

/// "It happened": the user looked and the action did go through, so it is not done again.
pub fn happened(store: &mut BoardStore, step: &str, key: &str) -> Result<(), String> {
    let waiting = asked(store.board()).filter(|a| a.task == step && a.key == key && a.decision == Decision::NeedsReview);
    let mut a = waiting.cloned().ok_or("This changed since you opened it. Look at it again first.")?;
    a.worker = YOU.into();
    a.decision = Decision::Done;
    a.detail = "You said it already happened.".into();
    store.append(Event::Action(a)).map(drop)
}

/// The ready steps that can run at the same time: this computer's one graphics card takes one of
/// them, and up to `ONLINE_AT_ONCE` go elsewhere. Only reading steps ever wait for nothing together.
fn beside(b: &Board, places: &Places, ready: &[String], down: &[Thinking], calls: usize) -> Vec<(String, Thinking)> {
    let (mut here, mut away) = (0, 0);
    let steps = ready.iter().filter_map(|id| Some((id, b.tasks.get(id)?.role.filter(|r| matches!(r, Role::Doc | Role::Researcher))?)));
    steps
        .filter_map(|(id, role)| Some((id.clone(), places.choose(id, role, failures(b, id), down).ok()?)))
        .filter(|(_, to)| {
            let (n, most) = if leaves(to) { (&mut away, ONLINE_AT_ONCE) } else { (&mut here, 1) };
            *n += 1;
            *n <= most
        })
        .take(calls)
        .collect()
}

/// Runs these steps at the same time. Each result is saved as it arrives, so one that fails takes
/// nothing from the others.
fn run_beside(store: &mut BoardStore, places: &Places, group: Vec<((String, Thinking), Box<dyn Thinker + Send>)>, down: &mut Vec<Thinking>, ctl: &Control, limits: &Limits) -> Result<Option<Outcome>, String> {
    let mut work = Vec::new();
    for ((id, to), fork) in group {
        match view_for(store, &id, &to) {
            Ok(view) => work.push((shape_for(store.board(), &id), id, to, view, fork)),
            Err(why) => return give_up(store, &id, why).map(Some),
        }
    }
    let mut before = HashMap::new();
    for (_, id, ..) in &work {
        begin(store, ctl, id, limits)?;
        before.insert(id.clone(), output(store.board(), id).map(|n| n.id.clone()));
    }
    let mut missing: Vec<String> = work.iter().map(|w| w.1.clone()).collect();
    let mut stop: Option<(String, String)> = None;
    std::thread::scope(|s| -> Result<(), String> {
        let (tx, rx) = std::sync::mpsc::channel();
        for (shape, id, to, view, mut fork) in work {
            if let Some(h) = store.board().held.get(&id).filter(|h| h.answer == Some(true)) {
                fork.accept(&id, &h.key);
            }
            let tx = tx.clone();
            s.spawn(move || {
                // A panic must not take the goal down; the step then counts as unanswered.
                let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fork.think(&to, &view, shape)));
                let reply = reply.unwrap_or_else(|_| Err(ThinkError::Refused("This step stopped unexpectedly".into())));
                let _ = tx.send((id, to, view, reply));
            });
        }
        drop(tx);
        for (id, to, view, reply) in rx {
            missing.retain(|m| *m != id);
            let halted = ctl.halted(&id);
            ctl.end(&id);
            take_edits(store, ctl)?;
            match reply {
                Ok(reply) => {
                    if store.board().held.contains_key(&id) {
                        store.append(Event::HeldDone { task: id.clone() })?;
                    }
                    let read: Vec<String> = view.nodes.iter().map(|n| n.id.clone()).collect();
                    store.append(Event::Placed { task: id.clone(), actual: to, read: read.clone() })?;
                    if let Some(Outcome::NeedsYou(why)) = finish(store, &id, before.remove(&id).flatten(), read, &reply, None)? {
                        stop.get_or_insert((id, why));
                    }
                }
                Err(_) if halted => set(store, &id, TaskStatus::Pending)?,
                Err(ThinkError::Unreachable(why)) => {
                    if !down.contains(&to) {
                        down.push(to);
                    }
                    let role = store.board().tasks.get(&id).and_then(|t| t.role).unwrap_or(Role::Doc);
                    if places.choose(&id, role, failures(store.board(), &id), down).is_ok() {
                        store.append(Event::Rejected { task: id.clone(), reason: format!("{why} Carrying on with another model.") })?;
                        set(store, &id, TaskStatus::Pending)?;
                    } else {
                        stop.get_or_insert((id, why));
                    }
                }
                Err(ThinkError::Refused(why)) => {
                    stop.get_or_insert((id, why));
                }
                Err(ThinkError::NeedsReview { preview, key, to, kinds }) => {
                    if let Some(Outcome::NeedsYou(why)) = hold(store, &id, (preview, key, to, kinds))? {
                        stop.get_or_insert((id, why));
                    }
                }
            }
        }
        Ok(())
    })?;
    for id in missing {
        stop.get_or_insert((id, "This step stopped unexpectedly".into()));
    }
    stop.map(|(id, why)| give_up(store, &id, why)).transpose()
}

/// Saves what a working step produced. `Some` when the goal has to stop. `before` is the step's own
/// result as it was when it started: if the user changed that since, their version stays and the
/// step works on from it.
fn finish(store: &mut BoardStore, id: &str, before: Option<String>, read: Vec<String>, reply: &str, block: Option<String>) -> Result<Option<Outcome>, String> {
    let old = output(store.board(), id).map(|n| (n.id.clone(), n.version));
    if old.as_ref().map(|(o, _)| o) != before.as_ref() {
        set(store, id, TaskStatus::Pending)?;
        return Ok(None);
    }
    let version = old.as_ref().map_or(1, |(_, v)| v + 1);
    // The coder's notes are its reasoning, which the checker must not read.
    let kind = if id == "find" { ContextKind::Reasoning } else { ContextKind::ToolOutput };
    let made = node(format!("{id}.v{version}"), kind, id, reply.trim(), version);
    let op = match old {
        Some((old, _)) => Op::Supersede { old, node: made },
        None => Op::Add(made),
    };
    match merge(store, &Patch { task: id.to_string(), read: read.clone(), ops: vec![op] }) {
        Ok(()) => {}
        // What it read has a newer version, so it reads that one and does its step again.
        Err(why) if why.starts_with(STALE) => {
            set(store, id, TaskStatus::Pending)?;
            return Ok(None);
        }
        Err(why) => return give_up(store, id, why).map(Some),
    }
    recipes::after_step(store, id, &format!("{id}.v{version}"))?;
    set(store, id, TaskStatus::Verified)?;
    if let Some(block) = block {
        require(store, "write", &block)?;
        require(store, "check", &block)?;
    } else if id == "find" {
        // The writer works on the same code the finder read.
        for section in read.iter().filter(|r| store.board().contexts.get(*r).is_some_and(|n| n.kind == ContextKind::Symbol)).cloned().collect::<Vec<_>>() {
            require(store, "write", &section)?;
        }
    }
    Ok(None)
}

fn give_up(store: &mut BoardStore, task: &str, why: String) -> Result<Outcome, String> {
    set(store, task, TaskStatus::Failed)?;
    store.append(Event::Rejected { task: task.into(), reason: why.clone() })?;
    Ok(Outcome::NeedsYou(why))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maya::models::ModelCapability;

    #[test]
    fn test_quick_steps_go_to_the_cheapest_provider_and_office_steps_take_turns() {
        let on = |id: &str| Thinking::Online { provider: id.into(), model: "m".into() };
        let (dear, cheap, unpriced) = (on("dear"), on("cheap"), on("unpriced"));
        let mut places = Places {
            mode: RunMode::Online,
            here: vec![],
            away: vec![dear.clone(), cheap.clone(), unpriced.clone()],
            system2: None,
            picks: HashMap::new(),
            caps: vec![],
            price: vec![(dear.clone(), 0.5), (cheap.clone(), 0.01)],
            spread: vec![],
        };
        let at = |p: &Places, step: &str, role| p.choose(step, role, 0, &[]).unwrap();
        // A quick step: cheapest first, a provider with no price last, and one that is down is skipped.
        assert_eq!(at(&places, "find", Role::Retriever), cheap);
        assert_eq!(places.choose("find", Role::Retriever, 0, std::slice::from_ref(&cheap)), Ok(dear.clone()));
        assert_eq!(at(&places, "write", Role::Doc), dear, "a thinking step keeps the person's order when nothing spreads it");
        // Office: the thinking steps take turns, the checker keeps its own pick, a step the person placed stays.
        places.spread = vec!["a".into(), "b".into(), "c".into(), "d".into()];
        let turns: Vec<Thinking> = ["a", "b", "c", "d"].iter().map(|s| at(&places, s, Role::Doc)).collect();
        assert_eq!(turns, vec![dear.clone(), cheap.clone(), unpriced.clone(), dear.clone()]);
        assert_eq!(at(&places, "a", Role::Auditor), cheap, "the checker is not moved by the turns");
        places.picks.insert("b".into(), unpriced.clone());
        assert_eq!(at(&places, "b", Role::Doc), unpriced);
        assert_eq!(at(&places, "outside", Role::Doc), dear, "a step not in the list is not spread");
        // Hybrid and Offline never send a step away because of price.
        places.mode = RunMode::Offline;
        assert!(places.choose("find", Role::Retriever, 0, &[]).is_err());
    }

    #[test]
    fn test_choose_for_filters_by_capability_and_names_missing() {
        let text_only = Thinking::ThisComputer { model: "text".into() };
        let vision_model = Thinking::ThisComputer { model: "eyes".into() };
        let places = Places {
            mode: RunMode::Offline,
            here: vec![text_only.clone(), vision_model.clone()],
            away: vec![],
            system2: None,
            picks: HashMap::new(),
            caps: vec![],
            price: vec![],
            spread: vec![],
        };
        let need_vision = ModelCapability { vision: true, ..Default::default() };
        let chosen = places.choose_for("write", Role::Researcher, 0, &[], &need_vision, &|t| match t {
            Thinking::ThisComputer { model } if model == "eyes" => ModelCapability { vision: true, ..Default::default() },
            _ => ModelCapability::default(),
        });
        assert_eq!(chosen, Ok(vision_model));

        let none = places.choose_for("write", Role::Researcher, 0, &[], &need_vision, &|_| ModelCapability::default());
        assert!(none.err().unwrap().contains("No model here can see pictures"));
    }
}


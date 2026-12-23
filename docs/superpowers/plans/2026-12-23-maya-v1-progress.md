# SDD ledger — plan: docs/superpowers/plans/2026-12-23-maya-v1.md

No commits (the owner has not asked). WinHTTP approved earlier. No model downloads.

Task 1: complete (baseline: 332 lib tests + integration, all green)
Task 2: complete
Task 3: complete (gates green)
Task 8: complete (gates green). Ruling: added "Add model by folder" (POST /api/models/add, this computer only, office admin) — the owner wants to enter their own weights. Cost if wrong: one route.
Task 8: Ruling: no disk_free_mb in /api/hardware — the doctor report has none.
Task 9: complete (OLMoE 3.3, Qwen3-30B 3.25; limit 6.0)
Task 10: complete (real switch checked: OLMoE -> Qwen3-30B 12 s, back 4 s)
Task 4: complete (board + store; gates green)
Task 5: complete (extractor + envelope). Ruling: nodes sharing no word with the step are left out even when budget remains — "send only what is needed". Cost if wrong: a step sees less than it could.
Task 6: complete (run modes; routes and Settings)
Task 7: complete (DPAPI-sealed keys; routes and Settings)
Task 11: complete (online client wired into chat). Ruling: personal chat may go online when its owner's run mode and key allow it — that is what the run modes are for. Ruling: removed MAYA_CLOUD_PROVIDER; a key in Settings replaces it. Cost if wrong: one env var back.
Task 12: complete (download + convert; 364 tests, gates green; real HEAD/GET/resume against huggingface.co passed, no model downloaded). Ruling: added GET /api/models/download (progress) and POST /api/models/convert. Ruling: one download or conversion at a time; a GGUF only is converted (safetensors conversion needs the research build).
Task 13: complete (gates green, docs updated, smoke run of the real app on OLMoE with a throwaway data folder). Ruling: the plan says stop for an OK after Week 1; the owner said to complete the whole implementation, so Week 2 starts now.

## Week 2 (partial)
Goals: complete (board patches, recipes, orchestrator, goals API and page, what-was-sent). Ruling: patch operations are add, new version and review only; the rest are added when something uses them. Ruling: Doc and Researcher agents may read reviews of their own work, so they can revise. Ruling: steps run one at a time (one GPU). Ruling: goals are kept for the account that made them; no shared office goals yet.
Taste: complete (taste.json, page, style line for local models only). Ruling: one "answer length" and one "avoid" field; the other stated fields wait until something uses them.
Gates: 376 lib tests + integration, both clippy gates, UI tests. Real goals smoke on OLMoE: 3 done, 1 wrong answer passed by its own check (the page now says when the same model checked).

## Week 2 (second pass, "build for week 2")
Built: model per agent and per step (/api/placement, start placements), LocalServer keys over loopback, fallback and resting a failing model, run limits, no plan without a check, spend caps (/api/spend), Doctor advice (/api/doctor), UI for all of these. Gates: 385 lib tests + integration, both clippy gates, UI tests, release build, real goals smoke on OLMoE.
Ruling: fixed limits of 30 calls and 15 minutes per run, checked between calls — simpler than per-step counters; rounds already bound each step. Cost if wrong: one long generate overruns.
Ruling: a place picked "here" never falls back online. Cost if wrong: a goal stops instead of finishing.
Ruling: prices are typed by the user; month means the last 30 days; chat counts too. Cost if wrong: totals differ from the bill.
Ruling: a local server can be added only on the computer Maya runs on; model names ending in "cloud" are refused there.
Ruling: deferred tickets and drafts (no file-writing agent until Week 3), parallel steps, forced JSON and confidence (engine sampling), success estimate, earned trust, context.jsonl, moving old jobs to recipes (would delete working pages before recipes can run code).
Final review: self-review only (no subagents unless asked).

## Checker and Week 3 (story 2)
Checker: tests replace a model's opinion; a local model sits an exam of three wrong answers before its approval counts; notes are labelled. Measured: OLMoE refused 0 of 8 wrong answers with every prompt tried; Qwen3-Coder-30B 8 of 8 on the first set, and missed one off-by-one on a later set.
Story 2: complete (project.rs, js_runner.js, create_in_project, apply/undo, suggest-tests, page). Real Offline runs passed on both models.
Ruling: the writer rewrites one whole block instead of a diff - a small model's diff often doesn't apply. Cost if wrong: bugs across two functions need two goals.
Ruling: JavaScript tests use the user's own Node.js with --permission, and only when the user wrote tests. Cost if wrong: one module.
Ruling: suggested tests are never used by themselves - a wrong test blocks a right fix. Cost if wrong: one extra click.
Ruling: Drive files follow the Drive's confidential mark, so they don't go online until unmarked; folders on this computer have no mark. Cost if wrong: a goal pauses instead of sending.

## Week 3, remaining flows
Learning plan, picture, meeting notes, shared office goal, personal agents: complete (recipes.rs, agents.rs, goals routes, page). The old Learn and Digest jobs were removed; goals replace them.
Ruling: real videos only through the official YouTube Data API with the user's key, and only when the run mode allows going online - no page scraping. Cost if wrong: search links until a key is added.
Ruling: a chart's numbers and every row link are found by code - OLMoE copied row numbers from the example. Cost if wrong: a chart shows more rows than asked for.
Ruling: the strict checker wording stays. Measured on Qwen3-Coder-30B, 10 samples: strict passed 1 of 3 right and refused 7 of 7 wrong; softer passed 3 of 3 and refused 6 of 7. Refused drafts are shown with the reason and can't be posted. Cost if wrong: more reading for the user.
Ruling: a shared goal has 2 or 3 people, so all parts fit one local prompt whole. Cost if wrong: larger teams need two goals.
Ruling: goals under an approval rule must be made by an administrator; the old digest job could be queued for approval. Cost if wrong: one extra step in the office.
Ruling: personal agents never run unattended. Cost if wrong: one click a day.

## Week 4
Live graph, setup page, run-mode question, greeting, settings pages, release folder and checklist: complete.
Ruling: the setup page may be changed only by the administrator where office accounts exist, and only on this computer - it names a program Maya runs. Cost if wrong: a personal user on an office computer asks the administrator.
Ruling: the greeting is spoken, but the microphone opens only when pressed. Cost if wrong: one press.
Ruling: Goals is the office's first page; personal accounts still open on Chat, because the spec says "talk first". Cost if wrong: one line to change.
Ruling: limit bars are per goal (time, spending), not per step - the limits themselves are per goal. Cost if wrong: less detail.
Ruling: Cancel removes an unfinished goal for good, after a question; a finished goal stays. Cost if wrong: a plan is typed again.
Ruling: skipping the setup means offline. Cost if wrong: one more click to go online.
Final review: self-review only (no subagents unless asked).

## After Week 4: pair mode, earned trust, parallel steps, office code fix without the user
Complete (control.rs carry_on, trust.rs, swarm.rs run_beside, later.rs, routes, page).
Ruling: only reading steps run side by side, 1 on this computer and up to 4 online - one graphics card holds one model. Cost if wrong: offline goals are no faster.
Ruling: "continue" needs Allow once again - the screen may have changed. Cost if wrong: one extra click.
Ruling: trust needs 20 clean runs judged by the user's tests plus a check test (90% caught, 20% false alarms); off by default; only for changes with an Undo in the user's own files, never team files; online models can't earn it. Cost if wrong: more clicks on Apply.
Ruling: a goal that runs alone needs tests, uses only this computer, and is started once - after a problem the user sets it again. Cost if wrong: a night without a fix.
Ruling: a missed time starts when Maya is next opened. Cost if wrong: a fix runs in the morning instead of at night.
Final review: self-review only (no subagents unless asked).

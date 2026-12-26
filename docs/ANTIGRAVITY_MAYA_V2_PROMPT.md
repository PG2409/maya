# Prompts for Antigravity: Maya v2

Open `C:\onep\new\baseairouting` in Antigravity and close Maya. Use **one building agent at a time**, because all agents share the same files, build folder and graphics card. A second agent may review, but not edit.

The work itself is in [2026-12-25-maya-v2-execution.md](superpowers/plans/2026-12-25-maya-v2-execution.md). To change one of its decisions, use prompt 7.

**Order.** Stop, review and accept after each step.

| Step | What | Tasks | Prompt | Restore point at the end |
|---|---|---|---|---|
| 1 | Milestone 1: split the big files | 1 to 5 | 1 | `refs/restore/v2-milestone-1-done` |
| 2 | Pictures and video in chat | 19, 20 | 5 | `refs/restore/v2-pictures-done` |
| 3 | Milestone 3: one agent engine, one way online | 13 to 18 | 4 | `refs/restore/v2-milestone-3-done` |
| 4 | Milestone 4: desktop and code | 21, 22 | 4 | `refs/restore/v2-milestone-4-done` |
| 5 | Milestone 5: look and proof | 23 to 25 | 4 | `refs/restore/v2-milestone-5-done` |
| 6 | Milestone 2: speed experiments, last | 6 to 12 | 4 | `refs/restore/v2-milestone-2-done` |

---

## 1. Start (builder agent, new chat)

```text
You are the building agent for Maya, a Windows desktop AI app (Rust crate "sri") in C:\onep\new\baseairouting.

Your instructions are in docs/superpowers/plans/2026-12-25-maya-v2-execution.md. Read sections 1 to 7 completely, then the tasks of Milestone 1. That file wins over older plans, roadmaps and prompts in this project. If my message in this chat says something different, my message wins.

Do Milestone 1 now: Tasks 1 to 5, in order.

For every task:
1. Make the RESTORE POINT from section 3.
2. Read the code the task names, and everything that calls it, before you edit. Line numbers may be old, so search by name.
3. If behaviour changes, write the failing test first and show that it fails for the right reason.
4. Make the smallest complete change.
5. Run the QUICK checks and read their output. Fix the cause, not the test.
6. Tick the boxes and add the PROGRESS line.

These matter most:
- The folder holds my uncommitted work. Never use git checkout, restore, reset, stash or clean. No commits and no push unless I say so here.
- No new packages, models, tools or downloads.
- Never delete, skip or loosen a test, and never weaken a safety check, to make something pass.
- Report only what you ran. Paste the test totals. Say "not checked" when it is so.

Stop and ask me when a check still fails after two different fixes, when the code doesn't match the plan, or when a step needs something the rules forbid.

After Task 5, run the FULL checks, make the restore point refs/restore/v2-milestone-1-done, then stop. Report: what changed, test totals before and after, anything you decided yourself, and what you did not check. Do not start the next step (Tasks 19 and 20).
```

## 2. Review (second agent, read-only, after each step)

Put the milestone number and its first task in place of the letters. For step 2 write "Tasks 19 and 20" instead of "Milestone N", and compare `refs/restore/v2-task-19` with `refs/restore/v2-pictures-done`.

```text
You are a reviewer. Do not edit, create or delete any file, and do not run git commands that change anything.

Project: C:\onep\new\baseairouting. Read sections 1 to 7 and Milestone N in docs/superpowers/plans/2026-12-25-maya-v2-execution.md, and the progress file beside it.

See every change of the milestone, new files included, with:
git diff refs/restore/v2-task-F refs/restore/v2-milestone-N-done
(F is the number of the milestone's first task.)

Try to prove that the work is wrong:
- Run the QUICK checks yourself. Don't trust the totals in the report.
- For every ticked box, find the code and the test that prove it. Name each box that has none.
- Look for tests that were removed, skipped, renamed away or made weaker.
- Try the cases in "Review focus" that belong to this milestone.
- Check the work against the table "Decisions" in section 1, line by line.
- Look for lost error handling, leaks between accounts, anything that reaches the internet outside gateway.rs and online.rs, and code nobody asked for.

Report only what you can show: file, line, what happens, how to repeat it, and how bad it is. Put the worst first. If you find nothing, say what you checked.
```

## 3. Fix the review (builder agent)

For step 2 write "Tasks 19 and 20" and `refs/restore/v2-pictures-done`.

```text
Here is the review of Milestone N. For each point, first check in the code whether it is true. If it is, write a test that fails, fix the cause and run the QUICK checks. If it is not, show me why. Change nothing else. Then run the FULL checks, make the restore point refs/restore/v2-milestone-N-done again, update the progress file and stop.

[paste the review]
```

## 4. Next milestone (builder agent, new chat)

Use this for steps 3 to 6, after you accepted the step before: Milestone 3 (Tasks 13 to 18), then 4 (21 and 22), then 5 (23 to 25), and Milestone 2 (6 to 12) last.

```text
You are the building agent for Maya in C:\onep\new\baseairouting. I accepted the step before this one.

Read sections 1 to 7 of docs/superpowers/plans/2026-12-25-maya-v2-execution.md, the progress file beside it, and all tasks of Milestone N. Run the QUICK checks before you change anything; if they fail, stop and tell me.

Then do Milestone N, Tasks F to L, in order, with the same steps for every task: RESTORE POINT, read the code and its callers, failing test first, smallest complete change, QUICK checks, tick the boxes, PROGRESS line.

My uncommitted work is in this folder: never use git checkout, restore, reset, stash or clean. No commits, no push, no new packages, no downloads. Never loosen a test or a safety check. Stop and ask when a check fails after two different fixes, when the code doesn't match the plan, or when a rule stands in the way.

After the last task run the FULL checks, make the restore point refs/restore/v2-milestone-N-done, and stop. Report what changed, test totals before and after, numbers you measured, what you decided yourself, and what you did not check.
```

Add this line for the milestone you start:

- **Milestone 3:** `Test online sending with stand-ins only. Never contact a real provider and never use my saved keys. A secret or a picture must never leave without my press on the button, and office accounts never send media online. A goal that finds a secret twice must pause.`
- **Milestone 4:** `Do Task 21 only while I am here watching. Never press Send in a real app. Use a test account, never my own data.`
- **Milestone 5:** `Delete nothing during the clean-up. Give me the list. Leave the speed points (a) to (e) open in the report.`
- **Milestone 2:** `Speed ideas are experiments. Follow the keep rule exactly: if the numbers don't reach it, take the code out and report the numbers. That counts as done. Before Task 6 save target/speed/before-milestone-2.exe and measure it against target/speed/baseline.exe. At the end measure all three builds, show the gain of Milestone 2 separately, and finish docs/MAYA_V2_REPORT.md.`

## 5. Pictures and video (step 2, builder agent, new chat)

```text
You are the building agent for Maya in C:\onep\new\baseairouting. I accepted Milestone 1.

Read sections 1 to 7 of docs/superpowers/plans/2026-12-25-maya-v2-execution.md, the progress file beside it, and Tasks 19 and 20. Run the QUICK checks before you change anything; if they fail, stop and tell me.

Then do Tasks 19 and 20, in order, with the same steps for both: RESTORE POINT, read the code and its callers, failing test first, smallest complete change, QUICK checks, tick the boxes, PROGRESS line.

Pictures, video and sound stay on this computer in these two tasks. Do not build "Send this media online once" or "Retry online once": those are Task 16, after the gateway and Offline Lock exist.

My uncommitted work is in this folder: never use git checkout, restore, reset, stash or clean. No commits, no push, no new packages, no downloads. Never loosen a test or a safety check. Stop and ask when a check fails after two different fixes, when the code doesn't match the plan, or when a rule stands in the way.

Finish with the live test in a real browser, using a test account. Then run the FULL checks, make the restore point refs/restore/v2-pictures-done, and stop. Report what changed, test totals before and after, the live answers with their times, and what you did not check.
```

## 6. If an agent gets lost

```text
Stop editing. Tell me: which task and box you are on, what fails (paste the exact output), what you tried, what you think the cause is and how you know, and the smallest next step you suggest. Change nothing until I answer.
```

## 7. Change a choice (before the task that uses it starts)

```text
I want to change a decision in docs/superpowers/plans/2026-12-25-maya-v2-execution.md:

[the decision, and what it should be now]

Edit only that file and docs/ANTIGRAVITY_MAYA_V2_PROMPT.md. No source code, and no git commands that change anything.

1. Read both files completely. Check in the progress file whether a task that uses this decision has started. If it has, stop and tell me what would have to be redone.
2. Change the table in section 1.
3. Search both files for everything that depends on it: rules, "Review focus", task steps, tests, the proof table in Task 25, and the prompts. Change each place so that nothing contradicts the new decision.
4. If the change weakens a safety rule, needs something a later task builds, or clashes with another decision, tell me before you write it.

Then list every section you changed, old and new in one line each, and wait for my approval.
```

## 8. Safe restore (look first, change nothing)

Put the task number in place of N.

```text
Something went wrong after the restore point of Task N. First only look. Do not change, create or delete any file or git ref.

1. Show when it was made: git log -1 --format="%cd %s" refs/restore/v2-task-N
2. Show what differs: git diff --stat refs/restore/v2-task-N -- src ui tests crates docs harness Cargo.toml Cargo.lock README.md
   Git shows files it doesn't track, such as src/maya/whisper.py, as deleted here even when they are on disk. Check each "deleted" file on disk before you report it.
3. List files made since then: compare git ls-files --others --exclude-standard with git ls-tree -r --name-only refs/restore/v2-task-N
4. Tell me which files you would put back, what work each one would lose, including changes I made myself, and which files would stay. Suggest the fewest files that fix the problem.

Then stop and wait. Go on only when I answer with the names of the files to put back.

After my approval:
- First save today's state: the RESTORE POINT commands from section 3 of the plan, with the name refs/restore/v2-before-restore-N. Check that the ref exists.
- Put back only the files I named, one at a time, with:
  cmd /c "git cat-file --filters refs/restore/v2-task-N:src/maya/app.rs > src\maya\app.rs"
  Never use PowerShell's own > for this: it changes the file's encoding. Never use git checkout, restore, reset, stash or clean.
- Delete nothing. List the files made since then and let me decide.
- Run the QUICK checks, add a PROGRESS line, report and stop.
```

## 9. Last step

When Milestone 2, the last step, is done, ask Claude Code: `Audit the finished Maya v2 work against docs/superpowers/plans/2026-12-25-maya-v2-execution.md.`

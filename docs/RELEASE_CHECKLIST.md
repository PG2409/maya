# Release checklist

For whoever builds a Maya release. Tick every line on the exact code you release.

## Before the build

- [ ] The working tree is clean, on the branch you release.
- [ ] `cargo test --release --offline --workspace` passes.
- [ ] `cargo clippy --workspace --all-targets --offline -- -D warnings` is clean.
- [ ] `cargo clippy --workspace --lib --bin sri --offline -- -D clippy::unwrap_used -D clippy::expect_used` is clean.
- [ ] `node --check ui/app.js` and `node tests/ui_shell.js` pass.
- [ ] No new dependency in `Cargo.toml` that the owner did not approve.
- [ ] No key, password, personal data or model file in the commits.

## Build

- [ ] Quit Maya. A running `sri.exe` can't be replaced.
- [ ] Run `release\make-release.ps1`. It stops if the folder holds anything unexpected.
- [ ] Keep the file hashes it prints with the release notes.

## By hand, with a fresh data folder

Set `LOCALAPPDATA` to an empty folder in one console, and start Maya from there, so your own data is not touched.

- [ ] **Start Maya.cmd** opens the window and the tray icon. Quit from the tray ends the program.
- [ ] Create the first account. The setup page appears once.
- [ ] "Skip for now" leaves Maya offline.
- [ ] A models folder, a Python and a speech model are accepted. A wrong folder gives a clear message.
- [ ] Press **Use** on a model. Restart: the same model is loaded.
- [ ] Sign in: a short greeting is spoken. Esc stops it. The microphone opens only when pressed.
- [ ] Each flow in Offline mode: a bug fix with tests (Apply, then Undo), a learning plan, a chart, a timeline, meeting notes and Post, a shared goal, a personal agent.
- [ ] Pause, Resume and Cancel on a long goal.
- [ ] An office bug fix with tests, set to start in two minutes, then sign out. It is done when you sign in again, and the file is unchanged until Apply.
- [ ] "Use my computer to ...", Allow once, Esc, move something, "continue". Maya asks again, then carries on from the new screen.
- [ ] Settings, Trusted agent: the switch can't be used before the model earned it.
- [ ] With a real key: one goal in Hybrid and one in Online. "What was sent" shows only the notes for that step.
- [ ] Settings shows only the last 4 characters of a key.

## Known limits to state in the release notes

- The program is not signed, so Windows shows a warning.
- No model is included.
- Small models make mistakes. Results that could not be checked say "Not checked".
- Models from the user's own GGUF files are converted on their computer, which can take several minutes.

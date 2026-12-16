You are working in c:\onep\new\baseairouting (Rust crate "sri", product name Maya). Read README.md, docs/STATUS.md, src/server.rs, src/maya/** and src/main.rs (the `serve`, `graph1` and `code-team` commands) before you change anything.

GOAL: Phase 1 of the Maya App. Build ONE app where login credentials decide which features turn on.
- Accounts have kind = "office" or "personal". Sign-in returns a session token. Every request checks the session and its kind on the server, never only in the UI.
- Office accounts see the Office home: team agents (Graph1 Leader/Auditor/Follower with moods and leaderboard), the code team, and the router status.
- Personal accounts see the Personal home: a simple chat with their own agents, Bhav on/off, and "fix a bug in my code" (code team on a folder they choose).
- Each account's data lives only under %LOCALAPPDATA%\maya\spaces\<kind>\<user_id>\ (leaderboard, history, settings). One account must never read another's data, and an office account must never read personal data. Write a test that proves this.

BUILD ON WHAT EXISTS. Do not write a second server.
1. Extend src/server.rs (handle_tefq_http_connection, serve_tefq, TefqServerState). Keep every current protection: the 1 MiB body cap, the 64 KiB header cap, 30 s timeouts, check_bind_policy, bearer_matches (constant-time), and the per-request steering reset.
2. Accounts: store them in a JSON file under %LOCALAPPDATA%\maya\accounts.json. Hash passwords with argon2. Adding a crate needs the user's OK: ask before adding argon2 (or any other dependency). Never store or log plaintext passwords. Sessions: random 32-byte tokens, expiry 12 h, server-side logout. Rate-limit failed logins (5 per minute per user).
3. New module src/maya/gateway.rs, the ONLY path for anything that leaves this machine:
   - sanitize(payload): send only the task text and the minimal context needed. Never send tool schemas, routing weights, Shree vectors, Bhav data (rule B-5: Bhav never leaves the laptop) or file contents the user did not select.
   - Append an egress log entry for every outbound call (time, user, provider, byte count, hash of the payload; not the payload itself).
   - flag_session(reason): mark the session flagged and refuse further outbound calls in it when there is a policy violation, an unauthorized tool call, a payload over the size limit, or a secret pattern (API keys, passwords) in the payload. Show the flag in the UI. Unit-test each flag reason.
4. New module src/maya/provider_router.rs: decide local vs cloud per task. Default: always local OLMoE via the existing engine. A cloud provider is enabled only through config with an API key from an environment variable, and every cloud call goes through gateway.rs. Do not add any provider SDK. Use a plain HTTPS client only if the user approves the dependency; until then, implement the local path plus a provider trait.
5. Endpoints (JSON, all behind the session):
   POST /api/login, POST /api/logout, GET /api/me
   POST /api/chat (real token streaming over SSE; add a per-token callback to TefqMoeEngine::generate in src/tefq_engine.rs instead of sending the whole text as one chunk)
   POST /api/graph1 (run_graph1 from src/maya/graph1/run.rs; stream trace lines including the [MOOD] and [LEADERBOARD] lines; office accounts only)
   POST /api/code-team (run_code_team from src/maya/graph1/code_team.rs. Running tests uses PythonChecks only after an explicit "run tests" confirmation in the UI, because it executes model-written code)
   GET  /api/leaderboard (per space; replace Leaderboard::default_path with a per-space path)
   The GPU fits ONE model: serialize engine access with a queue and show the queue position in the UI.
6. UI: plain HTML/CSS/JS files in a new folder ui/, served by the Rust server (include_str!). No npm, no build step, no CDN. Screens: login; office home / personal home (chosen by account kind); chat; agent run view (live trace, mood lines, praise vs anger in different colours, leaderboard table); code-fix view (pick a folder, see bug reports, fixes and test results); a "data that left this machine" panel that reads the egress log. Keep it clean and simple: the personal home must be usable by a non-coder. Make it keyboard accessible with labelled inputs.
7. CLI: `sri serve --model <dir> --shree <profile.json> --ui` starts the app on 127.0.0.1:11435. Add `sri user add --kind office|personal --name <n>` (prompts for the password; no password on the command line).

HARD RULES
- Never download or install a model, package or tool without asking the user first. That includes new Cargo crates.
- Never commit secrets, .env, model files (*.gguf, *.tefq, *.safetensors) or personal data. Do not push.
- Bhav data never leaves the laptop and is never logged (see src/maya/bhav.rs Debug impls).
- Agent grading stays mood-neutral (docs/review_bench.md proved emotional grading is worse); emotions only shape the feedback.
- Keep changes small. Reuse existing helpers. Comment only the why. Use `shortcut: <limit>, <when to upgrade>` comments for any known shortcut.
- Validation at trust boundaries, error handling and security are never cut.

TOOLCHAIN (cargo is not on PATH), PowerShell:
$r='c:\onep\new\baseairouting'; $env:CARGO_HOME="$r\.cargo"; $env:RUSTUP_HOME="$r\.rustup"; $env:PATH="$r\.cargo\bin;$r\.toolchain\winlibs\mingw64\bin;$env:PATH"; Set-Location $r; & "$r\.cargo\bin\cargo.exe" <cmd> --offline
Stop any running sri.exe before you rebuild (Windows locks the file).

DONE MEANS all of these pass:
- cargo test --workspace --release
- cargo clippy --workspace --all-targets -- -D warnings
- cargo clippy --workspace --lib --bin sri -- -D clippy::unwrap_used -D clippy::expect_used
- New tests: login success and failure plus the rate limit; session expiry; an office account blocked from personal data and the reverse; each gateway flag reason; the egress log never contains payload text or Bhav values; SSE streams more than one chunk.
- Manual: start `sri serve --model C:\onep\models\olmoe_tefq --shree C:\onep\models\olmoe_tefq\shree_profile_v3.json --ui`, sign in as an office user and as a personal user, and confirm each sees only its own home and data.
Commit in small steps with messages ending in:
Co-Authored-By: <your agent attribution>
Finish with a short report: what works, what you skipped, and any risk.

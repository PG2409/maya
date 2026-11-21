# ==============================================================================
# JEV "CORE RABBIT" AUTOMATED RUNNER & BENCHMARK HARNESS
# ==============================================================================
$ErrorActionPreference = "Stop"

# 1. Environment & Local Toolchain Configuration
$localAppData = $env:LOCALAPPDATA
$winlibs = Join-Path $localAppData "Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.MSVCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"

$env:RUSTUP_HOME = Join-Path (Get-Location).Path '.rustup'
$env:CARGO_HOME = Join-Path (Get-Location).Path '.cargo'
$env:PATH = "$winlibs;$env:USERPROFILE\.cargo\bin;$env:PATH"

Write-Host "==> [Core Rabbit] Toolchain Initialized" -ForegroundColor Cyan
Write-Host "    PATH configured with WinLibs MinGW + Cargo"

# 2. Fast Integrity Check
Write-Host "`n==> [Core Rabbit] Running Regression Suite..." -ForegroundColor Yellow
cargo test --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "    [OK] All test suites passed cleanly." -ForegroundColor Green
}
else {
    Write-Host "    [FAIL] Tests failed. Halting pipeline." -ForegroundColor Red
    exit 1
}

# 3. Head-to-Head Colibri vs JEV Benchmark
Write-Host "`n==> [Core Rabbit] Executing Colibri vs JEV Benchmark..." -ForegroundColor Yellow
cargo run -- bench-colibri --tokens 256 --experts 32 --topk 2
if ($LASTEXITCODE -ne 0) {
    Write-Host "    [FAIL] Benchmark failed with exit code $LASTEXITCODE." -ForegroundColor Red
    exit 1
}

# 4. Launch Persistent Application Server
Write-Host "`n==> [Core Rabbit] Launching JEV Persistent Daemon (Port 8080)..." -ForegroundColor Cyan
Write-Host "    Endpoints:"
Write-Host "      - Mission Control 2.0: http://127.0.0.1:8080/"
Write-Host "      - REST/SSE API:        http://127.0.0.1:8080/v1/efpe/infer"
Write-Host "      - Telemetry Live SSE:  http://127.0.0.1:8080/v1/telemetry/live"
Write-Host "      - Prometheus Metrics:  http://127.0.0.1:8080/metrics"
Write-Host "      - OS & WDDM Doctor:    http://127.0.0.1:8080/v1/doctor"
Write-Host "      - Strategy Planner:    http://127.0.0.1:8080/v1/plan"
Write-Host "    Press Ctrl+C to terminate.`n"

cargo run -- serve --port 8080
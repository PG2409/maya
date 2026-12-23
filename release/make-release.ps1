# Builds Maya and puts everything a user needs in target\Maya-1.0. Nothing is uploaded or installed.
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$env:CARGO_HOME = "$repo\.cargo"
$env:RUSTUP_HOME = "$repo\.rustup"
$env:PATH = "$repo\.cargo\bin;$repo\.toolchain\winlibs\mingw64\bin;$env:PATH"
Push-Location $repo
try {
    # cargo reports progress on stderr, which PowerShell 5.1 would take for a failure.
    cmd /c "cargo build --release --offline 2>&1"
    if ($LASTEXITCODE -ne 0) { throw 'The build failed. If sri.exe is in use, quit Maya first.' }
    $out = "$repo\target\Maya-1.0"
    New-Item -ItemType Directory -Force "$out\harness\base" | Out-Null
    Copy-Item target\release\sri.exe, 'release\Start Maya.cmd', release\README.md, release\setup.example.json $out -Force
    Copy-Item harness\base\base.json "$out\harness\base" -Force
    # Only these files belong in the folder: no accounts, keys, models or logs.
    $want = 'README.md', 'Start Maya.cmd', 'base.json', 'setup.example.json', 'sri.exe'
    $have = Get-ChildItem $out -Recurse -File | Select-Object -ExpandProperty Name | Sort-Object
    if (Compare-Object $want $have) { throw "Unexpected files in ${out}: $($have -join ', ')" }
    Get-ChildItem $out -Recurse -File | Get-FileHash | ForEach-Object { "$($_.Hash)  $($_.Path.Substring($out.Length + 1))" }
    "Ready: $out"
} finally { Pop-Location }

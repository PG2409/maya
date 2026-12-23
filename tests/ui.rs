//! Runs the page's own tests (`tests/ui_shell.js`) with Node.

#[test]
fn test_page_shortcuts_voice_and_stop() {
    let out = match std::process::Command::new("node").arg("tests/ui_shell.js").output() {
        Ok(o) => o,
        Err(e) if std::env::var_os("SRI_REQUIRE_MODELS").is_some() => panic!("SRI_REQUIRE_MODELS is set, but node can't run: {e}"),
        Err(_) => return eprintln!("Skipping the page tests: node is not installed"),
    };
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

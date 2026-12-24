//! Starts the real `sri` program to check how it fails and what it leaves in the log.

#[test]
fn test_a_second_start_stops_before_loading_the_model() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let home = std::env::temp_dir().join(format!("sri_startup_{}", std::process::id()));
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sri"))
        .args(["serve", "--port", &port, "--model", "no-such-model"])
        .env("LOCALAPPDATA", &home)
        .env_remove("SRI_API_KEY")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1));
    assert!(err.contains("already running"), "the port must be checked before the model: {err}");
    let log = std::fs::read_to_string(home.join("maya").join("maya.log")).unwrap();
    assert!(log.contains("start") && log.contains("already running"), "{log}");
    assert!(!log.contains("normal exit"), "{log}");
    let _ = std::fs::remove_dir_all(&home);
}

/// `sri list | head -1` closes the pipe early; that is no reason for a crash message.
#[test]
fn test_a_list_nobody_reads_to_the_end_is_not_a_crash() {
    let home = std::env::temp_dir().join(format!("sri_list_{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_sri"))
        .arg("list")
        .env("LOCALAPPDATA", &home)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_dir_all(&home);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && !said.contains("panicked"), "{:?}: {said}", out.status);
}

/// The same for `sri pull`, which needs the internet to run: its lines must not go through
/// println!, which crashes on a closed pipe, in the middle of a download too.
#[test]
fn test_list_and_pull_never_print_in_a_way_that_can_crash() {
    let source = include_str!("../src/main.rs");
    let start = source.find("fn models_command(").unwrap();
    let body = &source[start..start + source[start..].find("\nfn main()").unwrap()];
    let code: Vec<&str> = body.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
    assert!(code.len() > 40 && !code.iter().any(|l| l.contains("print!(") || l.contains("println!(")), "{body}");
}

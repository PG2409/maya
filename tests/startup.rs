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

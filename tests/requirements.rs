//! Tests that need a graphics card or Python are skipped where there is none. Set `SRI_REQUIRE_GPU=1`
//! or `SRI_REQUIRE_PYTHON=1` to make the run fail instead, so a skip can't pass for a test.

fn required(what: &str) -> bool {
    std::env::var(what).as_deref() == Ok("1")
}

#[test]
fn test_required_graphics_card_and_python_are_present() {
    if required("SRI_REQUIRE_GPU") {
        sri::gpu_runtime::TefqGpuRuntime::new().expect("SRI_REQUIRE_GPU=1 is set, but the graphics card can't be used");
    }
    if required("SRI_REQUIRE_PYTHON") {
        let python = std::env::var_os("SRI_PYTHON").expect("SRI_REQUIRE_PYTHON=1 is set, but SRI_PYTHON is not");
        let ok = std::process::Command::new(python).arg("--version").status().is_ok_and(|s| s.success());
        assert!(ok, "SRI_REQUIRE_PYTHON=1 is set, but SRI_PYTHON does not run");
    }
}

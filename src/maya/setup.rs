//! What the setup page saved about this computer: Python, the models folder, the speech model and
//! the model to start with. It replaces the `--model` and `--whisper` flags and `SRI_PYTHON`.

use crate::maya::graph1::code_team::run_program;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Setup {
    pub python: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    /// A Whisper folder, for speech-to-text.
    pub voice: Option<PathBuf>,
    /// llama.cpp's `llama-server.exe`, for models in `.gguf` files.
    pub llama: Option<PathBuf>,
    /// The model used last, loaded at the next start.
    pub model: Option<PathBuf>,
    /// The model gives its memory back after this many minutes without use; 0 means never.
    pub idle_minutes: u32,
}

impl Setup {
    /// Where the models are. Without a chosen folder: beside the start model, or where downloads went.
    pub fn models_folder(&self, root: &Path, start_model: Option<&Path>) -> Option<PathBuf> {
        let beside_start = || start_model.and_then(Path::parent).map(Path::to_path_buf);
        self.models_dir.clone().or_else(beside_start).or_else(|| Some(root.join("models")).filter(|d| d.is_dir()))
    }
}

/// What the chosen Python can do for Maya.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Packages {
    pub voice: bool,
    pub documents: bool,
}

/// A missing or damaged file means nothing is set up yet.
pub fn load(root: &Path) -> Setup {
    std::fs::read_to_string(root.join("setup.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

pub fn save(root: &Path, s: &Setup) -> Result<(), String> {
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    let tmp = root.join("setup.json.tmp");
    std::fs::create_dir_all(root)
        .and_then(|()| std::fs::write(&tmp, text))
        .and_then(|()| std::fs::rename(&tmp, root.join("setup.json")))
        .map_err(|e| format!("Couldn't save the setup: {e}"))
}

/// A typed path, or `None` for an empty box. Windows' "Copy as path" wraps it in quotes.
pub fn typed(text: &str) -> Result<Option<PathBuf>, String> {
    let text = text.trim().trim_matches('"').trim();
    if text.is_empty() {
        return Ok(None);
    }
    let p = PathBuf::from(text);
    // A network path would make this computer run or read another one's files.
    if !p.is_absolute() || text.starts_with(r"\\") || text.starts_with("//") {
        return Err("Enter the full path on this computer, for example C:\\models".into());
    }
    Ok(Some(p))
}

/// Starts the file only if it is called python: this setting decides which program Maya runs.
pub fn packages(python: &Path) -> Result<Packages, String> {
    let name = python.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let is_python = name.strip_suffix(".exe").is_some_and(|n| n.strip_prefix("python").is_some_and(|v| v.chars().all(|c| c.is_ascii_digit() || c == '.')));
    if !is_python || !python.is_file() {
        return Err("That is not a Python program. Choose the file called python.exe".into());
    }
    const ASK: &str = "import sys\nfrom importlib.util import find_spec as f\nh = lambda *m: int(all(f(x) for x in m))\nprint('maya', sys.version_info[0], h('torch', 'transformers', 'numpy'), h('fitz', 'docx', 'openpyxl'))";
    let out = run_program(python, &["-I", "-c", ASK], "", None).map(|(_, out, _)| out).unwrap_or_default();
    match out.split_whitespace().collect::<Vec<_>>()[..] {
        ["maya", "3", voice, documents] => Ok(Packages { voice: voice == "1", documents: documents == "1" }),
        _ => Err("That Python didn't start, or it isn't Python 3".into()),
    }
}

pub fn is_voice(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Config {
        model_type: String,
    }
    let config = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|s| serde_json::from_str::<Config>(&s).ok());
    config.is_some_and(|c| c.model_type == "whisper")
}

/// This setting decides which program Maya runs, so only a file with llama.cpp's own name is taken.
pub fn is_llama(path: &Path) -> bool {
    path.is_file() && path.file_name().is_some_and(|n| n.eq_ignore_ascii_case("llama-server.exe"))
}

/// llama.cpp in the usual places: on the path, or in `tools\llama` beside the models folder.
/// It is only offered; nothing runs before it is saved.
pub fn find_llama(models_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).filter(|d| d.is_absolute()).collect()).unwrap_or_default();
    dirs.extend(models_dir.and_then(Path::parent).map(|d| d.join("tools").join("llama")));
    dirs.into_iter().map(|d| d.join("llama-server.exe")).filter(|p| p.is_file()).collect()
}

fn folders(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    all.sort();
    all
}

pub fn find_voices(models_dir: &Path) -> Vec<PathBuf> {
    folders(models_dir).into_iter().filter(|d| is_voice(d)).collect()
}

/// The Pythons installed in the usual places, then those of projects beside the models folder. Nothing is started.
pub fn find_pythons(models_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    // Windows' own "python.exe" there only opens the Store.
    dirs.retain(|d| !d.ends_with("WindowsApps"));
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        dirs.extend(folders(&PathBuf::from(local).join("Programs").join("Python")));
    }
    // Not at the top of a drive: every user of the computer may put folders there.
    if let Some(home) = models_dir.and_then(Path::parent).filter(|p| p.parent().is_some()) {
        let near = folders(home);
        let deeper: Vec<PathBuf> = near.iter().flat_map(|d| folders(d)).collect();
        dirs.extend(near.into_iter().chain(deeper).map(|d| d.join(".venv").join("Scripts")));
    }
    let mut out: Vec<PathBuf> = Vec::new();
    for exe in dirs.into_iter().filter(|d| d.is_absolute()).map(|d| d.join("python.exe")).filter(|p| p.is_file()) {
        if !out.iter().any(|o| o.as_os_str().eq_ignore_ascii_case(&exe)) {
            out.push(exe);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The user's Python for speech stood in a project beside the models folder, and was never found.
    #[test]
    fn test_a_project_python_beside_the_models_is_found() {
        let top = std::env::temp_dir().join(format!("maya_py_{}", std::process::id()));
        let models = top.join("models");
        let exe = top.join("new").join("mlquant").join(".venv").join("Scripts").join("python.exe");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, "x").unwrap();
        assert!(find_pythons(Some(&models)).contains(&exe));
        assert!(!find_pythons(None).contains(&exe));
        let _ = std::fs::remove_dir_all(&top);
    }

    #[test]
    fn test_setup_is_kept_and_a_damaged_file_means_not_set_up() {
        let root = std::env::temp_dir().join(format!("maya_setup_{}", std::process::id()));
        let s = Setup { models_dir: Some("C:\\models".into()), ..Setup::default() };
        save(&root, &s).unwrap();
        assert_eq!(load(&root), s);
        std::fs::write(root.join("setup.json"), "{oops").unwrap();
        assert_eq!(load(&root), Setup::default());
        let voice = root.join("speech");
        std::fs::create_dir_all(&voice).unwrap();
        std::fs::write(voice.join("config.json"), r#"{"model_type":"whisper"}"#).unwrap();
        assert_eq!(find_voices(&root), [voice]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn test_only_a_python_on_this_computer_is_ever_started() {
        assert_eq!(typed("  "), Ok(None));
        assert_eq!(typed("\"C:\\models\""), Ok(Some("C:\\models".into())));
        for bad in ["models", "..\\x", "\\\\server\\share\\python.exe", "//server/share"] {
            assert!(typed(bad).is_err(), "{bad}");
        }
        let cmd = PathBuf::from(std::env::var_os("SYSTEMROOT").unwrap()).join("System32").join("cmd.exe");
        assert!(cmd.is_file() && packages(&cmd).is_err());
        let dir = std::env::temp_dir().join(format!("maya_setup_py_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Another program under Python's name doesn't answer like Python.
        let fake = dir.join("python.exe");
        std::fs::copy(cmd, &fake).unwrap();
        assert!(packages(&fake).is_err());
        assert!(packages(&dir.join("python-evil.exe")).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}

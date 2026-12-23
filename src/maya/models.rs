//! The model list: packs next to the start model, plus weight folders the user adds. Clients name a
//! model by id only; folder paths stay on the server.

use crate::budget::{ConstraintStrategyPlanner, HardwareInfo};
use crate::doctor::DoctorEngine;
use crate::inspect::SafetensorsInspector;
use crate::tefq_engine::TefqMoeEngine;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Plain English text every working model finds fairly predictable.
const HEALTH_SAMPLE: &str = include_str!("../../tests/wikitext_sample.txt");
const HEALTH_CHARS: usize = 1200;
/// Mean negative log-likelihood above this is noise, not language. OLMoE-1B scores 3.3; random
/// weights over a real vocabulary score near ln(50,000) = 10.8.
const HEALTH_LIMIT: f32 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Fit {
    Fits,
    Slow,
    #[serde(rename = "Won't fit")]
    WontFit,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub bytes: u64,
    pub model_type: String,
    /// The user added this folder, so it can be taken off the list again.
    pub added: bool,
    pub fit: Option<Fit>,
}

#[derive(Default, Serialize, Deserialize)]
struct Saved {
    folders: Vec<PathBuf>,
}

fn saved_path(root: &Path) -> PathBuf {
    root.join("models.json")
}

fn load_saved(root: &Path) -> Saved {
    std::fs::read_to_string(saved_path(root))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save(root: &Path, s: &Saved) -> Result<(), String> {
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(saved_path(root), text).map_err(|e| format!("Couldn't save the model list: {e}"))
}

/// All usable packs, as `(entry, folder)`. `fit` is left empty; see [`add_fit`].
pub fn discover(root: &Path, models_dir: Option<&Path>) -> Vec<(ModelEntry, PathBuf)> {
    let mut near: Vec<PathBuf> = models_dir
        .and_then(|d| std::fs::read_dir(d).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    near.sort();
    let added = load_saved(root).folders;
    let mut out: Vec<(ModelEntry, PathBuf)> = Vec::new();
    for (dir, is_added) in near.into_iter().map(|d| (d, false)).chain(added.into_iter().map(|d| (d, true))) {
        if !TefqMoeEngine::is_tefq_pack_dir(&dir) || out.iter().any(|(_, d)| same_folder(d, &dir)) {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else { continue };
        let mut id = name.to_string();
        let mut n = 2;
        while out.iter().any(|(e, _)| e.id == id) {
            id = format!("{name}-{n}");
            n += 1;
        }
        let entry = ModelEntry { id, bytes: folder_bytes(&dir), model_type: model_type(&dir), added: is_added, fit: None };
        out.push((entry, dir));
    }
    out
}

fn same_folder(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

fn folder_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(std::fs::Metadata::is_file)
        .map(|m| m.len())
        .sum()
}

fn model_type(dir: &Path) -> String {
    #[derive(Deserialize)]
    struct Head {
        model_type: String,
    }
    std::fs::read_to_string(dir.join("manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Head>(&s).ok())
        .map(|h| h.model_type)
        .unwrap_or_default()
}

/// Says for each pack whether it fits this computer (the same check as `sri can-run`).
pub fn add_fit(list: &mut [(ModelEntry, PathBuf)]) {
    let hw = HardwareInfo::from(&DoctorEngine::probe());
    for (entry, dir) in list {
        let Ok(meta) = SafetensorsInspector::inspect_directory(dir) else { continue };
        let run = ConstraintStrategyPlanner::can_run(&meta, &hw);
        entry.fit = Some(if !run.can_run {
            Fit::WontFit
        } else if entry.bytes > hw.vram_total_bytes as u64 || run.vram_headroom_mb < 0 {
            // Larger than the card: experts are read from disk while it answers.
            Fit::Slow
        } else {
            Fit::Fits
        });
    }
}

/// Puts the user's own weight folder on the list. Returns its id.
pub fn add(root: &Path, models_dir: Option<&Path>, typed: &str) -> Result<String, String> {
    // Windows' "Copy as path" wraps the path in quotes.
    let typed = typed.trim().trim_matches('"').trim();
    let dir = PathBuf::from(typed);
    if typed.is_empty() || !dir.is_absolute() {
        return Err("Enter the full path of the model folder, for example C:\\models\\my_model".into());
    }
    let gguf = dir.is_file() && dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let weights = gguf
        || (dir.is_dir()
            && std::fs::read_dir(&dir).into_iter().flatten().flatten().any(|e| {
                e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors") || x.eq_ignore_ascii_case("gguf"))
            }));
    if !TefqMoeEngine::is_tefq_pack_dir(&dir) {
        return Err(if gguf {
            "That is a GGUF file. Press Convert to turn it into a model Maya can use.".into()
        } else if weights {
            format!("These are raw weights. Convert them first: sri convert --model \"{typed}\" --out <new folder>, then add the new folder.")
        } else {
            "No model was found there. Choose a converted model folder (it has manifest.json).".into()
        });
    }
    if let Some((e, _)) = discover(root, models_dir).into_iter().find(|(_, d)| same_folder(d, &dir)) {
        return Ok(e.id);
    }
    let mut s = load_saved(root);
    s.folders.push(dir.clone());
    save(root, &s)?;
    discover(root, models_dir)
        .into_iter()
        .find(|(_, d)| same_folder(d, &dir))
        .map(|(e, _)| e.id)
        .ok_or_else(|| "The model couldn't be listed".into())
}

/// Takes an added folder off the list. The files stay on disk.
pub fn forget(root: &Path, models_dir: Option<&Path>, id: &str) -> Result<(), String> {
    let dir = discover(root, models_dir)
        .into_iter()
        .find(|(e, _)| e.id == id && e.added)
        .map(|(_, d)| d)
        .ok_or("Only a model you added can be removed from the list")?;
    let mut s = load_saved(root);
    s.folders.retain(|f| !same_folder(f, &dir));
    save(root, &s)
}

/// Refuses a model whose answers would be noise (a broken download or conversion).
pub fn health(engine: &mut TefqMoeEngine) -> Result<f32, String> {
    let sample: String = HEALTH_SAMPLE.chars().take(HEALTH_CHARS).collect();
    judge(engine.analyze_text(&sample)?.mean_nll)
}

fn judge(score: f32) -> Result<f32, String> {
    if !score.is_finite() || score > HEALTH_LIMIT {
        return Err(format!("This model doesn't produce sensible text (check score {score:.1}), so Maya won't use it."));
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_models_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_packs_are_found_and_the_user_can_add_their_own() {
        let root = temp("root");
        let near = temp("near");
        let own = temp("own").join("my_model");
        crate::tefq_engine::tests::write_synthetic_pack(&near.join("small"), 128);
        crate::tefq_engine::tests::write_synthetic_pack(&own, 128);
        std::fs::create_dir_all(near.join("empty")).unwrap();
        std::fs::write(near.join("loose.gguf"), b"x").unwrap();
        let ids = |l: Vec<(ModelEntry, PathBuf)>| l.into_iter().map(|(e, _)| e.id).collect::<Vec<_>>();
        assert_eq!(ids(discover(&root, Some(&near))), ["small"]);

        let quoted = format!("\"{}\"", own.display());
        assert_eq!(add(&root, Some(&near), &quoted).unwrap(), "my_model");
        assert_eq!(add(&root, Some(&near), &quoted).unwrap(), "my_model", "adding twice lists it once");
        assert_eq!(ids(discover(&root, Some(&near))), ["small", "my_model"]);

        assert!(forget(&root, Some(&near), "small").is_err());
        forget(&root, Some(&near), "my_model").unwrap();
        assert_eq!(ids(discover(&root, Some(&near))), ["small"]);
        assert!(own.join("manifest.json").exists(), "removing from the list never deletes files");
        for d in [root, near] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn test_adding_explains_what_is_wrong() {
        let root = temp("bad");
        assert!(add(&root, None, "models\\x").unwrap_err().contains("full path"));
        assert!(add(&root, None, &root.display().to_string()).unwrap_err().contains("No model"));
        std::fs::write(root.join("w.safetensors"), b"x").unwrap();
        assert!(add(&root, None, &root.display().to_string()).unwrap_err().contains("sri convert"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn test_a_broken_model_is_refused() {
        assert!(judge(3.3).is_ok());
        for bad in [10.8, f32::NAN, f32::INFINITY] {
            assert!(judge(bad).unwrap_err().contains("sensible text"), "{bad}");
        }
    }

    /// Run by hand to see a real model's score: `--ignored health_score`, with SRI_TEST_PACK set.
    #[test]
    #[ignore = "needs a real model pack"]
    fn test_health_score_of_a_real_pack() {
        let Ok(dir) = std::env::var("SRI_TEST_PACK") else { return };
        let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: None, ram_cap_mb: None, is_looped: false, force_cpu: false };
        let mut engine = TefqMoeEngine::load(dir, opts).unwrap();
        println!("health score: {:?}", health(&mut engine));
    }
}

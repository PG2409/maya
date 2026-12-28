//! The model list: packs next to the start model, plus weight folders the user adds. Clients name a
//! model by id only; folder paths stay on the server.

use crate::budget::{ConstraintStrategyPlanner, HardwareInfo};
use crate::doctor::DoctorEngine;
use crate::inspect::SafetensorsInspector;
use crate::local_model::Gguf;
use crate::maya::download;
use crate::tefq_engine::TefqMoeEngine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Plain English text every working model finds fairly predictable.
const HEALTH_SAMPLE: &str = include_str!("../../tests/wikitext_sample.txt");
const HEALTH_CHARS: usize = 1200;
/// Mean negative log-likelihood above this is noise, not language. OLMoE-1B scores 3.3; random
/// weights over a real vocabulary score near ln(50,000) = 10.8.
const HEALTH_LIMIT: f32 = 6.0;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelCapability {
    pub vision: bool,
    pub video: bool,
    pub hearing: bool,
    pub tool_calling: bool,
    pub reasoning: bool,
    pub max_context: usize,
}

impl ModelCapability {
    /// True when `self` satisfies every ability requested in `need`.
    pub fn meets(&self, need: &Self) -> bool {
        (!need.vision || self.vision)
            && (!need.video || self.video)
            && (!need.hearing || self.hearing)
            && (!need.tool_calling || self.tool_calling)
            && (!need.reasoning || self.reasoning)
            && (need.max_context == 0 || self.max_context >= need.max_context)
    }

    /// Plain-words description of the first missing ability, if any.
    pub fn missing_message(&self, need: &Self) -> Option<String> {
        if need.vision && !self.vision {
            return Some("No model here can see pictures. Add UI-TARS or Qwen3.5-9B on the Models page.".into());
        }
        if need.video && !self.video {
            return Some("No model here can watch videos. Add a vision model on the Models page.".into());
        }
        if need.hearing && !self.hearing {
            return Some("No model here can hear sound clips. Set up Whisper in Settings.".into());
        }
        if need.tool_calling && !self.tool_calling {
            return Some("No model here supports tool calling.".into());
        }
        if need.reasoning && !self.reasoning {
            return Some("No model here supports reasoning mode.".into());
        }
        None
    }
}

/// Reads what a model on disk can do strictly from its files (never from its folder name).
pub fn capability(dir: &Path) -> ModelCapability {
    if TefqMoeEngine::is_tefq_pack_dir(dir) {
        let manifest = std::fs::read_to_string(dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let max_context = manifest
            .as_ref()
            .and_then(|m| m.get("max_seq_len").or_else(|| m.get("context_length")).and_then(|v| v.as_u64()))
            .map_or(32_768, |n| n as usize);
        let vision = manifest.as_ref().is_some_and(|m| m.get("vision").is_some_and(|v| !v.is_null()));
        let hearing = manifest.as_ref().is_some_and(|m| m.get("audio").is_some_and(|v| !v.is_null()));
        return ModelCapability {
            vision,
            video: vision,
            hearing,
            tool_calling: true,
            reasoning: true,
            max_context,
        };
    }
    if let Some(g) = Gguf::find(dir) {
        let vision = g.reader.is_some();
        return ModelCapability {
            vision,
            video: vision,
            hearing: false,
            tool_calling: true,
            reasoning: true,
            max_context: 32_768,
        };
    }
    ModelCapability::default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Fit {
    Fits,
    Slow,
    #[serde(rename = "Won't fit")]
    WontFit,
}

/// Where a model is read from while it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RunsFrom {
    Card,
    Memory,
    Disk,
}

/// `card` and `ram` are what is left of each after the system's share.
pub fn runs_from(bytes: u64, card: u64, ram: u64) -> RunsFrom {
    if bytes <= card {
        RunsFrom::Card
    } else if bytes <= card.saturating_add(ram) {
        RunsFrom::Memory
    } else {
        RunsFrom::Disk
    }
}

/// Where a model of this size would run on this computer.
pub fn runs_from_here(bytes: u64) -> RunsFrom {
    place(bytes, &HardwareInfo::from(&DoctorEngine::probe()))
}

fn place(bytes: u64, hw: &HardwareInfo) -> RunsFrom {
    let card = hw.vram_total_bytes.saturating_sub(hw.wddm_reserve_bytes);
    let ram = hw.ram_total_bytes.saturating_sub(hw.os_ram_reserve_bytes);
    runs_from(bytes, card as u64, ram as u64)
}

/// A shorter answer says little about speed.
const SPEED_TOKENS: usize = 16;

/// Tokens a second in each model's last long enough answer, by folder. No text is kept.
#[derive(Default)]
pub struct Speeds {
    file: Option<PathBuf>,
    by_folder: BTreeMap<PathBuf, f32>,
}

impl Speeds {
    /// Keeps the speeds in Maya's data folder from now on. A damaged file counts as empty.
    pub fn open(&mut self, root: &Path) {
        let file = root.join("speeds.json");
        self.by_folder = std::fs::read_to_string(&file).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        self.file = Some(file);
    }

    pub fn note(&mut self, dir: &Path, tokens: usize, per_second: f64) {
        if tokens < SPEED_TOKENS || !per_second.is_finite() || per_second <= 0.0 {
            return;
        }
        self.by_folder.insert(real(dir), per_second as f32);
        let (Some(file), Ok(text)) = (&self.file, serde_json::to_string(&self.by_folder)) else { return };
        if let Err(e) = super::save_file(file, text) {
            crate::maya::log::error(&format!("speed not saved: {e}"));
        }
    }

    pub fn of(&self, dir: &Path) -> Option<f32> {
        self.by_folder.get(&real(dir)).copied()
    }
}

fn real(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub bytes: u64,
    pub model_type: String,
    /// The user added this folder, so it can be taken off the list again.
    pub added: bool,
    /// Maya downloaded it, so Maya can delete it.
    pub downloaded: bool,
    pub fit: Option<Fit>,
    pub runs_from: Option<RunsFrom>,
}

impl RunsFrom {
    pub fn text(self) -> &'static str {
        match self {
            RunsFrom::Card => "Runs on the graphics card",
            RunsFrom::Memory => "Uses the card and memory",
            RunsFrom::Disk => "Reads from the disk while it answers: expect minutes, not seconds",
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Saved {
    folders: Vec<PathBuf>,
}

fn saved_path(root: &Path) -> PathBuf {
    root.join("models.json")
}

/// A file that can't be read is an error, so saving never writes over a list that may still be there.
fn load_saved(root: &Path) -> Result<Saved, String> {
    match std::fs::read_to_string(saved_path(root)) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "The saved model list can't be read".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Saved::default()),
        Err(e) => Err(format!("The saved model list can't be opened: {e}")),
    }
}

fn save(root: &Path, s: &Saved) -> Result<(), String> {
    let text = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    super::save_file(&saved_path(root), text).map_err(|e| format!("Couldn't save the model list: {e}"))
}

/// All usable packs, as `(entry, folder)`. `fit` and `runs_from` are left empty; see [`add_fit`].
pub fn discover(root: &Path, models_dir: Option<&Path>) -> Vec<(ModelEntry, PathBuf)> {
    let mut near: Vec<PathBuf> = models_dir
        .and_then(|d| std::fs::read_dir(d).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|d| !d.extension().is_some_and(|x| x == download::UNFINISHED))
        // Downloaded GGUF models often sit one folder deeper, in a folder named after their size.
        .flat_map(|d| {
            let deeper = if is_model(&d) { None } else { std::fs::read_dir(&d).ok() };
            let deeper: Vec<PathBuf> = deeper.into_iter().flatten().flatten().map(|e| e.path()).filter(|p| Gguf::find(p).is_some()).collect();
            std::iter::once(d).chain(deeper)
        })
        .collect();
    near.sort();
    let added = load_saved(root).unwrap_or_default().folders;
    let mut out: Vec<(ModelEntry, PathBuf)> = Vec::new();
    for (dir, is_added) in near.into_iter().map(|d| (d, false)).chain(added.into_iter().map(|d| (d, true))) {
        if !is_model(&dir) || out.iter().any(|(_, d)| same_folder(d, &dir)) {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else { continue };
        // "IQ2_XXS" alone says nothing: the folder above has the model's name.
        let above = dir.parent().filter(|p| !is_added && Some(*p) != models_dir).and_then(|p| p.file_name()).and_then(|n| n.to_str());
        let name = &above.map_or(name.to_string(), |a| format!("{a}-{name}"));
        let mut id = name.to_string();
        let mut n = 2;
        while out.iter().any(|(e, _)| e.id == id) {
            id = format!("{name}-{n}");
            n += 1;
        }
        let entry = ModelEntry { id, bytes: size_of(&dir), model_type: if is_pack(&dir) { head(&dir).model_type } else { "llama.cpp".into() }, added: is_added, downloaded: download::Kept::load(&dir).is_some(), fit: None, runs_from: None };
        out.push((entry, dir));
    }
    out
}

pub fn same_folder(a: &Path, b: &Path) -> bool {
    real(a) == real(b)
}

fn is_pack(dir: &Path) -> bool {
    TefqMoeEngine::is_tefq_pack_dir(dir)
}

fn is_model(dir: &Path) -> bool {
    is_pack(dir) || Gguf::find(dir).is_some()
}

fn size_of(dir: &Path) -> u64 {
    Gguf::find(dir).filter(|_| !is_pack(dir)).map_or_else(|| folder_bytes(dir), |g| g.bytes)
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

#[derive(Default, Deserialize)]
struct Head {
    #[serde(default)]
    model_name: String,
    #[serde(default)]
    model_type: String,
}

fn head(dir: &Path) -> Head {
    std::fs::read_to_string(dir.join("manifest.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

/// Whether the converted model in `dir` is Qwen3-Omni, which can take pictures and sound.
pub fn is_omni(dir: &Path) -> bool {
    head(dir).model_name.to_ascii_lowercase().contains("omni")
}

/// Says for each pack whether it fits this computer (the same check as `sri can-run`).
pub fn add_fit(list: &mut [(ModelEntry, PathBuf)]) {
    judge_fit(list, HardwareInfo::from(&DoctorEngine::probe()));
}

fn judge_fit(list: &mut [(ModelEntry, PathBuf)], mut hw: HardwareInfo) {
    // Choosing a model unloads the one in use first, so what that one holds now doesn't count.
    hw.vram_free_bytes = hw.vram_total_bytes;
    hw.ram_free_bytes = hw.ram_total_bytes;
    for (entry, dir) in list {
        entry.runs_from = Some(place(entry.bytes, &hw));
        if !is_pack(dir) {
            // llama.cpp reads what doesn't fit from the disk, so any size runs, however slowly.
            let room = hw.vram_total_bytes.saturating_sub(hw.wddm_reserve_bytes) as u64;
            entry.fit = Some(if entry.bytes <= room { Fit::Fits } else { Fit::Slow });
            continue;
        }
        let Ok(meta) = SafetensorsInspector::inspect_directory(dir) else { continue };
        let plan = ConstraintStrategyPlanner::plan(&meta, &hw);
        let ways: Vec<&str> = plan.candidates.iter().filter(|c| c.is_feasible).map(|c| c.id.as_str()).collect();
        entry.fit = Some(if ways.is_empty() {
            Fit::WontFit
        } else if entry.bytes > hw.vram_total_bytes.saturating_sub(hw.wddm_reserve_bytes) as u64 || ways == ["cpu_avx2_fallback"] {
            // Larger than the card: experts are read from disk while it answers. Or the processor does it all.
            Fit::Slow
        } else {
            Fit::Fits
        });
    }
}

/// Puts the user's own model folder on the list, or every model in a folder of models.
/// Returns the (first) id.
pub fn add(root: &Path, models_dir: Option<&Path>, typed: &str) -> Result<String, String> {
    // Windows' "Copy as path" wraps the path in quotes.
    let typed = typed.trim().trim_matches('"').trim();
    let dir = PathBuf::from(typed);
    if typed.is_empty() || typed.starts_with(r"\\") || typed.starts_with("//") || !dir.is_absolute() {
        return Err("Enter the full path of the model folder on this computer, for example C:\\models\\my_model".into());
    }
    let gguf = dir.is_file() && dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let weights = gguf
        || (dir.is_dir()
            && std::fs::read_dir(&dir).into_iter().flatten().flatten().any(|e| {
                e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors") || x.eq_ignore_ascii_case("gguf"))
            }));
    if !is_pack(&dir) {
        // A folder that holds models: each of them is meant, even beside a loose GGUF file.
        let mut inside: Vec<PathBuf> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| is_model(p)).collect();
        inside.sort();
        let ids = inside.iter().map(|p| add(root, models_dir, &p.display().to_string())).collect::<Result<Vec<_>, _>>()?;
        if let Some(first) = ids.into_iter().next() {
            return Ok(first);
        }
        if !is_model(&dir) {
            return Err(if gguf {
                "That is a GGUF file. Press Convert to turn it into a model Maya can use.".into()
            } else if weights {
                format!("These are raw weights. Convert them first: sri convert --model \"{typed}\" --out <new folder>, then add the new folder.")
            } else {
                "No model was found there. Choose a converted model folder (it has manifest.json), or one with a .gguf file.".into()
            });
        }
    }
    if let Some((e, _)) = discover(root, models_dir).into_iter().find(|(_, d)| same_folder(d, &dir)) {
        return Ok(e.id);
    }
    let mut s = load_saved(root)?;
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
    let mut s = load_saved(root)?;
    s.folders.retain(|f| !same_folder(f, &dir));
    save(root, &s)
}

/// Deletes a model that Maya downloaded, and only the files Maya wrote. `name_again` is what the
/// user typed to confirm.
pub fn delete(root: &Path, models_dir: Option<&Path>, id: &str, name_again: &str, in_use: Option<&Path>) -> Result<(), String> {
    let (entry, dir) = discover(root, models_dir).into_iter().find(|(e, _)| e.id == id).ok_or("No such model")?;
    let home = models_dir.ok_or("There is no models folder")?;
    if entry.added || !dir.parent().is_some_and(|p| same_folder(p, home)) || real(&dir).parent() != Some(real(home).as_path()) {
        return Err("Only a model in Maya's own models folder can be deleted here".into());
    }
    let kept = download::Kept::load(&dir).ok_or("Maya didn't download this model, so it won't delete it. You can delete its folder yourself")?;
    if in_use.is_some_and(|d| same_folder(d, &dir)) {
        return Err("This model is in use. Use another one first".into());
    }
    if name_again.trim() != id {
        return Err("Type the model's name exactly as it is shown".into());
    }
    kept.remove(&dir)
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

    #[test]
    fn test_capability_reads_files_not_names() {
        let root = std::env::temp_dir().join(format!("maya_cap_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fake_vision = root.join("vision-audio-super-model");
        std::fs::create_dir_all(&fake_vision).unwrap();
        std::fs::write(fake_vision.join("model.gguf"), [0u8; 16]).unwrap();
        let c1 = capability(&fake_vision);
        assert!(!c1.vision && !c1.video && !c1.hearing, "folder name must not grant vision");

        let real_vision = root.join("plain-folder");
        std::fs::create_dir_all(&real_vision).unwrap();
        std::fs::write(real_vision.join("model.gguf"), [0u8; 16]).unwrap();
        std::fs::write(real_vision.join("mmproj-model.gguf"), [0u8; 16]).unwrap();
        let c2 = capability(&real_vision);
        assert!(c2.vision && c2.video && !c2.hearing, "mmproj file grants vision");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("maya_models_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_gguf_folders_are_listed_with_their_real_size() {
        let root = temp("gguf");
        let at = |d: &str, f: &str, n: usize| {
            std::fs::create_dir_all(root.join(d)).unwrap();
            std::fs::write(root.join(d).join(f), vec![0; n]).unwrap();
        };
        at("tars", "tars.gguf", 5);
        at("tars", "mmproj-tars.gguf", 2);
        at("tars", "tars.gguf.bak", 100);
        at("deep/IQ2", "deep-00001-of-00001.gguf", 9_000);
        at("raw", "model.safetensors", 5);
        let mut list = discover(&root.join("none"), Some(&root));
        let hw = HardwareInfo { vram_total_bytes: 1_000, wddm_reserve_bytes: 0, ..HardwareInfo::from(&DoctorEngine::probe()) };
        judge_fit(&mut list, hw);
        let got: Vec<_> = list.iter().map(|(e, _)| (e.id.as_str(), e.bytes, e.fit)).collect();
        assert_eq!(got, [("deep-IQ2", 9_000, Some(Fit::Slow)), ("tars", 7, Some(Fit::Fits))]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn test_where_a_model_runs_and_which_speeds_are_kept() {
        const GB: u64 = 1 << 30;
        let at = |gb: u64| runs_from(gb * GB, 7 * GB, 12 * GB);
        assert_eq!([at(4), at(7), at(18), at(72)], [RunsFrom::Card, RunsFrom::Card, RunsFrom::Memory, RunsFrom::Disk]);
        let root = temp("speeds");
        let mut s = Speeds::default();
        s.open(&root);
        s.note(&root, 15, 9.0);
        s.note(&root, 16, f64::NAN);
        assert_eq!(s.of(&root), None, "too short, or no number");
        s.note(&root, 16, 1.25);
        let mut again = Speeds::default();
        again.open(&root);
        assert_eq!(again.of(&root.join(".")), Some(1.25), "kept for the next start");
        std::fs::write(root.join("speeds.json"), "{").unwrap();
        again.open(&root);
        assert_eq!(again.of(&root), None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn test_an_unreadable_model_list_is_never_written_over() {
        let root = std::env::temp_dir().join(format!("maya_models_damaged_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&root.join("mine"), 128);
        std::fs::write(root.join("models.json"), "{\"folders\":[").unwrap();
        assert!(add(&root, None, &root.join("mine").display().to_string()).is_err());
        assert_eq!(std::fs::read_to_string(root.join("models.json")).unwrap(), "{\"folders\":[");
        let _ = std::fs::remove_dir_all(root);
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
    fn test_adding_a_folder_of_models_lists_each_of_them() {
        let (root, many) = (temp("many_root"), temp("many"));
        for name in ["a", "b"] {
            crate::tefq_engine::tests::write_synthetic_pack(&many.join(name), 128);
        }
        std::fs::write(many.join("loose.gguf"), b"x").unwrap();
        for _ in 0..2 {
            assert_eq!(add(&root, None, &many.display().to_string()).unwrap(), "a");
            assert_eq!(discover(&root, None).len(), 2);
        }
        for d in [root, many] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn test_fit_is_judged_on_the_converted_model_itself() {
        let root = temp("fit");
        crate::tefq_engine::tests::write_synthetic_pack(&root.join("m"), 128);
        let gb = 1usize << 30;
        let hw = HardwareInfo {
            vram_total_bytes: 8 * gb,
            vram_free_bytes: gb / 10, // the model in use fills the card
            ram_total_bytes: 16 * gb,
            ram_free_bytes: 2 * gb,
            wddm_reserve_bytes: gb / 2,
            os_ram_reserve_bytes: 4 * gb,
            pcie_bandwidth_gbps: 12.0,
            is_wddm: true,
        };
        let fit = |set: &dyn Fn(&mut serde_json::Value), bytes: u64| {
            let path = root.join("m").join("manifest.json");
            let whole = std::fs::read_to_string(&path).unwrap();
            let mut m = serde_json::from_str(&whole).unwrap();
            set(&mut m);
            std::fs::write(&path, m.to_string()).unwrap();
            let mut list = discover(&root, Some(&root));
            list[0].0.bytes = bytes;
            judge_fit(&mut list, hw.clone());
            std::fs::write(&path, whole).unwrap();
            list[0].0.fit
        };
        assert_eq!(fit(&|_| {}, 1000), Some(Fit::Fits));
        assert_eq!(fit(&|_| {}, 17 << 30), Some(Fit::Slow));
        // The parts that must always be on the card are larger than the card, and all of it than the RAM.
        let huge = |m: &mut serde_json::Value| {
            m["hidden_size"] = 16384.into();
            m["num_layers"] = 96.into();
            m["base_weights"][0]["shape"] = serde_json::json!([200_000, 200_000]);
        };
        assert_eq!(fit(&huge, 400 << 30), Some(Fit::WontFit));
        let _ = std::fs::remove_dir_all(root);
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
        let opts = crate::tefq_engine::TefqLoadOptions { vram_cap_mb: None, ram_cap_mb: None, force_cpu: false };
        let mut engine = TefqMoeEngine::load(dir, opts).unwrap();
        println!("health score: {:?}", health(&mut engine));
    }
}

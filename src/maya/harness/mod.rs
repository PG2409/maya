//! Harness²: SRI improves the harness around its small local model (skills, hooks, sub-agents),
//! not the model. Harnesses evolve offline on stored tasks with deterministic verifiers
//! (`sri evolve`, see `evolve`); proven pieces go to the Experience Library (`library`); at
//! runtime a clean base harness loads only promoted artifacts that match the request and were
//! validated on the loaded model. Design: HARNESS2_SRI_PLAN.md.

pub mod evolve;
pub mod hooks;
pub mod library;
pub mod subagent;

use crate::maya::crypto::{hex, sha256};
use hooks::HookSpec;
use library::{Library, Selection, Signals, Status};
use serde::Deserialize;
use std::path::Path;

/// `harness/base/base.json`: the hooks every request runs with.
#[derive(Debug, Default, Deserialize)]
pub struct Base {
    pub hooks: Vec<HookSpec>,
}

impl Base {
    pub fn load(root: &Path) -> Result<Self, String> {
        let p = root.join("base").join("base.json");
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))
    }
}

/// Model id that artifacts are validated against: model type plus a hash of the pack manifest,
/// so a different pack or quantisation needs its own validation.
pub fn model_id(model_dir: &Path) -> Result<String, String> {
    let p = model_dir.join("manifest.json");
    let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", p.display()))?;
    let kind = v["model_type"].as_str().unwrap_or("model");
    Ok(format!("{kind}@{}", &hex(&sha256(&bytes)?)[..12]))
}

/// What the running app uses: the base hooks and the promoted library, for one model.
pub struct Runtime {
    pub base: Vec<HookSpec>,
    pub library: Library,
    pub model: String,
    /// Set while another model is loaded: its promoted artifacts were not validated on it.
    promoted_off: std::sync::atomic::AtomicBool,
}

impl Runtime {
    /// Without a model only the base hooks apply.
    pub fn load(root: &Path, model_dir: Option<&Path>) -> Result<Self, String> {
        Ok(Self {
            base: Base::load(root)?.hooks,
            library: Library::load(&root.join("experience_library"))?,
            model: model_dir.map(model_id).transpose()?.unwrap_or_default(),
            promoted_off: Default::default(),
        })
    }

    pub fn set_promoted_off(&self, off: bool) {
        self.promoted_off.store(off, std::sync::atomic::Ordering::SeqCst);
    }

    /// Base hooks plus promoted artifacts validated on this model whose triggers match.
    pub fn select(&self, intent: &str, language: &str, text: &str) -> Selection {
        let model = if self.promoted_off.load(std::sync::atomic::Ordering::SeqCst) { String::new() } else { self.model.clone() };
        let eligible = move |a: &library::Artifact| a.status == Status::Promoted && a.validated_on.contains(&model);
        self.library.select(&Signals { intent, language, text }, &self.base, &eligible)
    }

    pub fn promoted_count(&self) -> usize {
        self.library.artifacts.iter().filter(|a| a.status == Status::Promoted && a.validated_on.contains(&self.model)).count()
    }
}

//! API keys for online providers and the user's own server: sealed by Windows on disk, never sent
//! back to the page.

use crate::maya::crypto::{hex, random_bytes, seal, unhex, unseal};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    ApiKey,
    MyServer,
    /// Ollama, LM Studio or llama.cpp on this computer.
    LocalServer,
    /// Finds videos for a learning plan. No model.
    Videos,
}

impl ProviderKind {
    /// A model that runs somewhere else.
    pub fn is_model_away(self) -> bool {
        matches!(self, Self::ApiKey | Self::MyServer)
    }
}

/// The official YouTube Data API; Maya never reads YouTube's pages.
const VIDEOS_URL: &str = "https://www.googleapis.com/youtube/v3";

/// Safe to show: it holds no key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeyInfo {
    pub id: String,
    pub kind: ProviderKind,
    pub label: String,
    pub base_url: String,
    pub model: String,
    pub last4: String,
    /// US cents per 1,000 tokens, typed in by the user; spend caps need it.
    #[serde(default)]
    pub price: Option<f32>,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    #[serde(flatten)]
    info: KeyInfo,
    sealed: String,
}

const UNREADABLE: &str = "This key can't be opened on this computer. Please enter it again";

/// Changes are read, made and saved one at a time.
static CHANGING: Mutex<()> = Mutex::new(());

fn changing() -> Result<MutexGuard<'static, ()>, String> {
    CHANGING.lock().map_err(|_| "The keys are locked. Restart Maya".into())
}

/// A file that can't be read is an error, so saving never writes over keys that may still be there.
fn load(dir: &Path) -> Result<Vec<Stored>, String> {
    match std::fs::read_to_string(dir.join("keys.json")) {
        Ok(s) => serde_json::from_str(&s).map_err(|_| "Your saved keys can't be read".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Your saved keys can't be opened: {e}")),
    }
}

fn save(dir: &Path, all: &[Stored]) -> Result<(), String> {
    let text = serde_json::to_string_pretty(all).map_err(|e| e.to_string())?;
    super::save_file(&dir.join("keys.json"), text).map_err(|e| format!("Couldn't save the key: {e}"))
}

/// HTTPS only, with no name or password inside the address.
fn check_url(url: &str) -> Result<String, String> {
    let url = url.trim().trim_end_matches('/');
    let bad = || "Enter an https:// address, for example https://api.example.com/v1".to_string();
    let rest = url.strip_prefix("https://").ok_or_else(bad)?;
    let host = rest.split('/').next().unwrap_or("");
    if host.is_empty() || host.contains('@') || url.contains(|c: char| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '\\')) {
        return Err(bad());
    }
    Ok(url.to_string())
}

/// A local server is named by this computer's own address, so nothing can be sent elsewhere by it.
fn check_local_url(url: &str) -> Result<String, String> {
    let url = url.trim().trim_end_matches('/');
    let bad = || "Enter this computer's address, for example http://127.0.0.1:11434/v1".to_string();
    let rest = url.strip_prefix("http://").ok_or_else(bad)?;
    let authority = rest.split('/').next().unwrap_or("");
    let (host, port) = authority.split_once(':').unwrap_or((authority, "80"));
    let odd = |c: char| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '\\' | '@');
    if !matches!(host, "127.0.0.1" | "localhost") || port.parse::<u16>().is_err() || url.contains(odd) {
        return Err(bad());
    }
    Ok(url.to_string())
}

pub fn add(dir: &Path, kind: ProviderKind, label: &str, base_url: &str, model: &str, key: &str) -> Result<KeyInfo, String> {
    // The address is fixed, so this key can't be sent anywhere else.
    let (base_url, model) = if kind == ProviderKind::Videos { (VIDEOS_URL, "YouTube search") } else { (base_url, model) };
    let (label, model, key) = (label.trim(), model.trim(), key.trim());
    if label.is_empty() || label.chars().count() > 40 {
        return Err("Give it a short name (up to 40 characters)".into());
    }
    if model.is_empty() || model.chars().count() > 100 {
        return Err("Enter the model's name, as the provider writes it".into());
    }
    let local = kind == ProviderKind::LocalServer;
    if local && model.to_ascii_lowercase().ends_with("cloud") {
        return Err("That model runs in the cloud, not on this computer. Add it as a server or key".into());
    }
    // A key goes into one request header, so it must be plain printable text.
    let none_needed = local && key.is_empty();
    if !none_needed && (key.len() < 8 || key.len() > 512 || !key.bytes().all(|b| b.is_ascii_graphic())) {
        return Err("That doesn't look like a key. Paste the whole key".into());
    }
    let info = KeyInfo {
        id: hex(&random_bytes(8)?),
        kind,
        label: label.into(),
        base_url: if local { check_local_url(base_url)? } else { check_url(base_url)? },
        model: model.into(),
        last4: key[key.len().saturating_sub(4)..].to_string(),
        price: None,
    };
    let _guard = changing()?;
    let mut all = load(dir)?;
    all.push(Stored { info: info.clone(), sealed: hex(&seal(key.as_bytes())?) });
    save(dir, &all)?;
    Ok(info)
}

pub fn list(dir: &Path) -> Vec<KeyInfo> {
    load(dir).unwrap_or_default().into_iter().map(|s| s.info).collect()
}

pub fn find(dir: &Path, id: &str) -> Option<KeyInfo> {
    list(dir).into_iter().find(|k| k.id == id)
}

pub fn remove(dir: &Path, id: &str) -> Result<(), String> {
    let _guard = changing()?;
    let mut all = load(dir)?;
    let before = all.len();
    all.retain(|s| s.info.id != id);
    if all.len() == before {
        return Err("No such key".into());
    }
    save(dir, &all)
}

pub fn set_price(dir: &Path, id: &str, price: Option<f32>) -> Result<(), String> {
    if price.is_some_and(|p| !(0.0..=10_000.0).contains(&p)) {
        return Err("Enter the price in cents per 1,000 tokens".into());
    }
    let _guard = changing()?;
    let mut all = load(dir)?;
    all.iter_mut().find(|s| s.info.id == id).ok_or("No such key")?.info.price = price;
    save(dir, &all)
}

/// The key itself. Only the code that sends a request may ask for it.
pub(crate) fn secret(dir: &Path, id: &str) -> Result<String, String> {
    let stored = load(dir)?.into_iter().find(|s| s.info.id == id).ok_or("No such key")?;
    let sealed = unhex(&stored.sealed).ok_or(UNREADABLE)?;
    let plain = unseal(&sealed).map_err(|_| UNREADABLE.to_string())?;
    String::from_utf8(plain).map_err(|_| UNREADABLE.to_string())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    fn temp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("maya_keys_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    const KEY: &str = "test-key-000000000000WXYZ";

    #[test]
    fn test_the_file_and_the_list_never_hold_the_key() {
        let dir = temp("plain");
        let k = add(&dir, ProviderKind::ApiKey, "Work", "https://api.example.com/v1/", "m1", KEY).unwrap();
        assert_eq!((k.last4.as_str(), k.base_url.as_str()), ("WXYZ", "https://api.example.com/v1"));
        assert!(!std::fs::read_to_string(dir.join("keys.json")).unwrap().contains(KEY));
        assert!(!serde_json::to_string(&list(&dir)).unwrap().contains(KEY));
        assert_eq!(secret(&dir, &k.id).unwrap(), KEY);
        remove(&dir, &k.id).unwrap();
        assert!(secret(&dir, &k.id).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_key_that_cannot_be_opened_asks_for_it_again() {
        let dir = temp("broken");
        let k = add(&dir, ProviderKind::MyServer, "Box", "https://box.local:8443", "m1", KEY).unwrap();
        let text = std::fs::read_to_string(dir.join("keys.json")).unwrap();
        let at = text.find("\"sealed\": \"").unwrap() + 11 + 80;
        let mut bytes = text.into_bytes();
        bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' };
        std::fs::write(dir.join("keys.json"), bytes).unwrap();
        assert_eq!(secret(&dir, &k.id).unwrap_err(), UNREADABLE);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_an_unreadable_list_is_never_written_over() {
        let dir = temp("unreadable");
        let k = add(&dir, ProviderKind::ApiKey, "Work", "https://api.example.com/v1", "m1", KEY).unwrap();
        let file = dir.join("keys.json");
        let cut = std::fs::read_to_string(&file).unwrap().replacen("]", "", 1);
        std::fs::write(&file, &cut).unwrap();
        assert!(add(&dir, ProviderKind::ApiKey, "Second", "https://api.example.com/v1", "m1", KEY).is_err());
        assert!(remove(&dir, &k.id).is_err() && set_price(&dir, &k.id, None).is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), cut, "the first key can still be rescued");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_keys_added_at_the_same_time_are_all_kept() {
        let dir = temp("together");
        std::thread::scope(|s| {
            for i in 0..8 {
                let dir = &dir;
                s.spawn(move || add(dir, ProviderKind::ApiKey, &format!("k{i}"), "https://api.example.com/v1", "m1", KEY).unwrap());
            }
        });
        assert_eq!(list(&dir).len(), 8);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_a_local_server_needs_no_key_but_must_be_on_this_computer() {
        let dir = temp("local");
        for url in ["http://192.168.1.4:11434/v1", "http://127.0.0.1.evil.com/v1", "http://localhost@x.com/v1", "https://example.com/v1"] {
            assert!(add(&dir, ProviderKind::LocalServer, "Ollama", url, "m", "").is_err(), "{url}");
        }
        assert!(add(&dir, ProviderKind::LocalServer, "Ollama", "http://127.0.0.1:11434/v1", "gpt-oss:120b-cloud", "").is_err(), "a cloud model is not local");
        let k = add(&dir, ProviderKind::LocalServer, "Ollama", "http://localhost:11434/v1", "llama3", "").unwrap();
        assert_eq!((secret(&dir, &k.id).unwrap().as_str(), k.last4.as_str(), k.price), ("", "", None));
        set_price(&dir, &k.id, Some(0.5)).unwrap();
        assert_eq!(find(&dir, &k.id).unwrap().price, Some(0.5));
        assert!(set_price(&dir, &k.id, Some(-1.0)).is_err() && set_price(&dir, &k.id, Some(f32::NAN)).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_only_https_addresses_and_whole_keys_are_accepted() {
        let dir = temp("url");
        for url in ["http://x.com", "file:///c:/x", "https://user:pw@x.com", "https://", "https://x.com/a b", "https://x.com?k=1"] {
            assert!(add(&dir, ProviderKind::ApiKey, "a", url, "m", KEY).is_err(), "{url}");
        }
        assert!(add(&dir, ProviderKind::ApiKey, "a", "https://x.com", "m", "short").is_err());
        assert!(add(&dir, ProviderKind::ApiKey, "a", "https://x.com", "m", "has a\nnewline here").is_err());
        assert!(list(&dir).is_empty());
    }
}

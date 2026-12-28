//! Office hub: team channels and messages, shared by the office accounts of this install.
//!
//! shortcut: JSON/JSONL files under the org folder, read whole on each request. Move to SQLite
//! when channels hold more than a few thousand messages.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: u64,
    pub author: String,
    pub text: String,
    pub unix_time: u64,
}

pub fn valid_channel(name: &str) -> bool {
    (1..=32).contains(&name.len()) && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !super::drive::is_windows_device(name)
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

static HUB_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn channels_checked(org: &Path) -> Result<Vec<String>, String> {
    let p = org.join("channels.json");
    if !p.exists() {
        return Ok(vec!["general".into(), "meetings".into()]);
    }
    let s = std::fs::read_to_string(&p).map_err(|e| format!("Cannot read channels: {e}"))?;
    let list: Vec<String> = serde_json::from_str(&s).map_err(|e| format!("Channels file is damaged: {e}"))?;
    Ok(if list.is_empty() { vec!["general".into(), "meetings".into()] } else { list })
}

pub fn channels(org: &Path) -> Vec<String> {
    channels_checked(org).unwrap_or_else(|_| vec!["general".into(), "meetings".into()])
}

pub fn create_channel(org: &Path, name: &str) -> Result<Vec<String>, String> {
    if !valid_channel(name) {
        return Err("Channel names use 1-32 lowercase letters, digits and '-'".into());
    }
    let _g = HUB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = channels_checked(org)?;
    if !list.iter().any(|c| c == name) {
        list.push(name.to_string());
        super::save_file(&org.join("channels.json"), serde_json::to_string(&list).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    Ok(list)
}

fn channel_file(org: &Path, channel: &str) -> Result<std::path::PathBuf, String> {
    // Names are validated, so the file always stays inside the org folder.
    if !valid_channel(channel) {
        return Err("Unknown channel".into());
    }
    Ok(org.join("hub").join(format!("{channel}.jsonl")))
}

pub fn latest_ids(org: &Path) -> Vec<(String, u64)> {
    channels(org)
        .into_iter()
        .map(|ch| {
            let last = messages(org, &ch, 0).ok().and_then(|v| v.last().map(|m| m.id)).unwrap_or(0);
            (ch, last)
        })
        .collect()
}

pub fn messages(org: &Path, channel: &str, after: u64) -> Result<Vec<Message>, String> {
    let path = channel_file(org, channel)?;
    let Ok(text) = std::fs::read_to_string(path) else { return Ok(Vec::new()) };
    let all: Vec<Message> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).filter(|m: &Message| m.id > after).collect();
    Ok(all[all.len().saturating_sub(200)..].to_vec())
}

pub fn post(org: &Path, channel: &str, author: &str, text: &str) -> Result<Message, String> {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > 8_000 {
        return Err("Messages must be 1-8000 characters".into());
    }
    let _g = HUB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !channels_checked(org)?.iter().any(|c| c == channel) {
        return Err("Unknown channel".into());
    }
    let path = channel_file(org, channel)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let last = messages(org, channel, 0)?.last().map(|m| m.id).unwrap_or(0);
    let msg = Message { id: last + 1, author: author.to_string(), text: text.to_string(), unix_time: now() };
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|e| e.to_string())?;
    writeln!(f, "{}", serde_json::to_string(&msg).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channels_and_messages() {
        let org = std::env::temp_dir().join(format!("maya_hub_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&org);
        assert_eq!(channels(&org), vec!["general", "meetings"]);
        assert!(create_channel(&org, "../etc").is_err());
        assert!(create_channel(&org, "Billing").is_err());
        assert!(create_channel(&org, "con").is_err() && create_channel(&org, "com1").is_err(), "Windows device names");
        create_channel(&org, "billing").unwrap();
        assert!(channels(&org).contains(&"billing".to_string()));
        assert!(post(&org, "nope", "ravi", "hi").is_err());
        let m1 = post(&org, "billing", "ravi", "Invoice bug is fixed").unwrap();
        let m2 = post(&org, "billing", "maya", "Digest: 2 decisions").unwrap();
        assert_eq!((m1.id, m2.id), (1, 2));
        assert_eq!(messages(&org, "billing", 1).unwrap(), vec![m2]);
        let _ = std::fs::remove_dir_all(&org);
    }
}

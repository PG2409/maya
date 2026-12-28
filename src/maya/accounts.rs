//! App accounts and sessions. The account kind (office or personal) decides which space, which
//! features and which models a user gets (see `provider_router::plan`).

use crate::maya::crypto::{ct_eq, hex, pbkdf2_sha256, random_bytes, unhex, PBKDF2_ITERS};
use crate::server::OpenAiChatMessage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const SESSION_TTL: Duration = Duration::from_secs(12 * 3600);
const MAX_FAILED_PER_MINUTE: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AccountKind {
    Office,
    Personal,
}

impl AccountKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "office" => Some(Self::Office),
            "personal" => Some(Self::Personal),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Office => "office",
            Self::Personal => "personal",
        }
    }
}

/// No `Debug`: the hash and salt must never end up in a log line.
#[derive(Clone, Serialize, Deserialize)]
pub struct Account {
    pub id: String,
    pub name: String,
    pub kind: AccountKind,
    salt: String,
    hash: String,
    iters: u32,
    /// Passkeys (public keys only) for passwordless sign-in.
    #[serde(default)]
    pub passkeys: Vec<super::passkey::Passkey>,
    /// Sign-in codes go here; with an address set, every sign-in needs the emailed code.
    #[serde(default)]
    pub email: Option<String>,
    /// Office administrator: marks Team folder files confidential or not.
    #[serde(default)]
    pub admin: bool,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct AccountStore {
    pub accounts: Vec<Account>,
}

fn valid_name(name: &str) -> bool {
    (1..=32).contains(&name.len()) && name.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
}

impl AccountStore {
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| format!("Invalid accounts file {}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("Failed to read {}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        // Unique temp file + rename, so concurrent saves never collide.
        crate::maya::save_file(path, json).map_err(|e| format!("Failed to save {}: {e}", path.display()))
    }

    /// Acquires a cross-process lock file, re-reads `accounts.json`, runs `f`, and saves atomically.
    pub fn update_file<R>(
        path: &Path,
        f: impl FnOnce(&mut AccountStore) -> Result<R, String>,
    ) -> Result<R, String> {
        Self::update_then(path, f, |_| ())
    }

    /// `update_file`, with `saved` called while the file is still locked, only if the save worked.
    fn update_then<R>(
        path: &Path,
        f: impl FnOnce(&mut AccountStore) -> Result<R, String>,
        saved: impl FnOnce(AccountStore),
    ) -> Result<R, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
        let lock_path = path.with_extension("json.lock");
        struct LockGuard(PathBuf);
        impl Drop for LockGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock_path) {
                Ok(_) => break,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Ok(m) = std::fs::metadata(&lock_path) {
                        if m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|d| d > Duration::from_secs(30)) {
                            let _ = std::fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                    if Instant::now() >= deadline {
                        return Err("Accounts file is busy; try again".into());
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(format!("Cannot lock accounts file: {e}")),
            }
        }
        let _guard = LockGuard(lock_path);
        let mut disk = Self::load(path)?;
        let out = f(&mut disk)?;
        disk.save(path)?;
        saved(disk);
        Ok(out)
    }

    /// Re-reads `path` under the file lock, applies `f`, saves to disk, and syncs `mem`.
    pub fn update_locked<R>(
        path: &Path,
        mem: &std::sync::Mutex<AccountStore>,
        f: impl FnOnce(&mut AccountStore) -> Result<R, String>,
    ) -> Result<R, String> {
        Self::update_then(path, f, |disk| {
            if let Ok(mut guard) = mem.lock() {
                *guard = disk;
            }
        })
    }

    pub fn add(&mut self, name: &str, kind: AccountKind, password: &str, iters: u32) -> Result<&Account, String> {
        if !valid_name(name) {
            return Err("Name must be 1-32 characters: letters, digits, '_', '.', '-'".into());
        }
        if password.chars().count() < 8 {
            return Err("Password must be at least 8 characters".into());
        }
        if self.accounts.iter().any(|a| a.name.eq_ignore_ascii_case(name)) {
            return Err(format!("An account named '{name}' already exists"));
        }
        let salt = random_bytes(16)?;
        let hash = pbkdf2_sha256(password.as_bytes(), &salt, iters)?;
        self.accounts.push(Account {
            id: hex(&random_bytes(8)?),
            name: name.to_string(),
            kind,
            salt: hex(&salt),
            hash: hex(&hash),
            iters,
            passkeys: Vec::new(),
            email: None,
            admin: false,
        });
        self.accounts.last().ok_or_else(|| "account was not stored".to_string())
    }

    pub fn change_password(&mut self, user_id: &str, current: &str, next: &str) -> Result<(), String> {
        if next.chars().count() < 8 {
            return Err("Password must be at least 8 characters".into());
        }
        let idx = self
            .accounts
            .iter()
            .position(|a| a.id == user_id)
            .ok_or_else(|| "Account not found".to_string())?;
        let name = self.accounts[idx].name.clone();
        if self.verify(&name, current).is_none() {
            return Err("Current password is wrong".into());
        }
        let salt = random_bytes(16)?;
        let iters = self.accounts[idx].iters.max(10_000);
        let hash = pbkdf2_sha256(next.as_bytes(), &salt, iters)?;
        self.accounts[idx].salt = hex(&salt);
        self.accounts[idx].hash = hex(&hash);
        self.accounts[idx].iters = iters;
        Ok(())
    }

    pub fn find(&self, name: &str) -> Option<&Account> {
        self.accounts.iter().find(|a| a.name.eq_ignore_ascii_case(name))
    }

    pub fn find_mut(&mut self, name: &str) -> Option<&mut Account> {
        self.accounts.iter_mut().find(|a| a.name.eq_ignore_ascii_case(name))
    }

    pub fn by_id(&self, id: &str) -> Option<&Account> {
        self.accounts.iter().find(|a| a.id == id)
    }

    pub fn by_id_mut(&mut self, id: &str) -> Option<&mut Account> {
        self.accounts.iter_mut().find(|a| a.id == id)
    }

    /// The account if the password matches.
    pub fn verify(&self, name: &str, password: &str) -> Option<&Account> {
        let Some(acc) = self.accounts.iter().find(|a| a.name.eq_ignore_ascii_case(name)) else {
            // Same work for unknown names, so response time does not reveal which names exist.
            let _ = pbkdf2_sha256(password.as_bytes(), b"maya-unknown-user", PBKDF2_ITERS);
            return None;
        };
        let salt = unhex(&acc.salt)?;
        let want = unhex(&acc.hash)?;
        let got = pbkdf2_sha256(password.as_bytes(), &salt, acc.iters).ok()?;
        ct_eq(&got, &want).then_some(acc)
    }
}

/// One signed-in user. Lives in memory only: chat history is never written to disk.
pub struct Session {
    pub user_id: String,
    pub name: String,
    pub kind: AccountKind,
    pub expires: Instant,
    /// Hard ceiling so sliding `touch()` calls cannot extend a stolen session forever.
    pub max_expires: Instant,
    /// Set by the privacy gateway: a flagged session may not send anything off this machine.
    pub flagged: Option<String>,
    pub history: Vec<OpenAiChatMessage>,
    pub conv_id: u64,
    pub active_chat_id: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LoginError {
    BadCredentials,
    TooManyAttempts,
    Internal(String),
}

#[derive(Default)]
pub struct Sessions {
    map: HashMap<String, Session>,
    failures: HashMap<String, Vec<Instant>>,
}

impl Sessions {
    pub fn login(&mut self, store: &AccountStore, name: &str, password: &str, now: Instant) -> Result<String, LoginError> {
        self.check_rate(name, now)?;
        let Some(acc) = store.verify(name, password) else {
            self.fail(name, now);
            return Err(LoginError::BadCredentials);
        };
        self.start(acc, now)
    }

    /// Refuses a name with too many recent failed sign-ins (password or passkey).
    pub fn check_rate(&mut self, name: &str, now: Instant) -> Result<(), LoginError> {
        // Drop old entries for every name, so guessing many names can't grow this map forever.
        self.failures.retain(|_, v| {
            v.retain(|t| now.duration_since(*t) < Duration::from_secs(60));
            !v.is_empty()
        });
        if self.failures.get(&name.to_ascii_lowercase()).is_some_and(|v| v.len() >= MAX_FAILED_PER_MINUTE) {
            return Err(LoginError::TooManyAttempts);
        }
        Ok(())
    }

    pub fn fail(&mut self, name: &str, now: Instant) {
        const MAX_FAILURE_KEYS: usize = 4096;
        let key = name.to_ascii_lowercase();
        if !self.failures.contains_key(&key) && self.failures.len() >= MAX_FAILURE_KEYS {
            self.failures.retain(|_, v| {
                v.retain(|t| now.duration_since(*t) < Duration::from_secs(60));
                !v.is_empty()
            });
            if self.failures.len() >= MAX_FAILURE_KEYS {
                if let Some(evict) = self.failures.keys().next().cloned() {
                    self.failures.remove(&evict);
                }
            }
        }
        self.failures.entry(key).or_default().push(now);
    }

    /// Takes back one `fail` that was counted before the password proved right.
    pub fn unfail(&mut self, name: &str) {
        if let Some(v) = self.failures.get_mut(&name.to_ascii_lowercase()) {
            v.pop();
        }
    }

    /// The person did something: their session lasts another 12 hours, capped at `max_expires`.
    pub fn touch(&mut self, token: &str, now: Instant) {
        if let Some(s) = self.get_mut(token, now) {
            s.expires = (now + SESSION_TTL).min(s.max_expires);
        }
    }

    /// A new session for an account whose credentials were already checked.
    pub fn start(&mut self, acc: &Account, now: Instant) -> Result<String, LoginError> {
        self.failures.remove(&acc.name.to_ascii_lowercase());
        let token = hex(&random_bytes(32).map_err(LoginError::Internal)?);
        let max_expires = now + Duration::from_secs(7 * 24 * 60 * 60);
        self.map.insert(
            token.clone(),
            Session {
                user_id: acc.id.clone(),
                name: acc.name.clone(),
                kind: acc.kind,
                expires: now + SESSION_TTL,
                max_expires,
                flagged: None,
                history: Vec::new(),
                conv_id: 0,
                active_chat_id: None,
            },
        );
        Ok(token)
    }

    /// The live session for this token; expired sessions are removed.
    pub fn get_mut(&mut self, token: &str, now: Instant) -> Option<&mut Session> {
        self.map.retain(|_, s| s.expires > now);
        let (_, s) = self.map.iter_mut().find(|(t, _)| ct_eq(t.as_bytes(), token.as_bytes()))?;
        Some(s)
    }

    pub fn logout(&mut self, token: &str) {
        self.map.retain(|t, _| !ct_eq(t.as_bytes(), token.as_bytes()));
    }

    pub fn revoke_other_sessions(&mut self, user_id: &str, keep_token: &str) {
        self.map.retain(|t, s| s.user_id != user_id || ct_eq(t.as_bytes(), keep_token.as_bytes()));
    }
}

/// Where one account's data lives. Built only from the session's kind and random id, never from
/// request input, so no request can point at another account's files.
pub fn space_dir(root: &Path, kind: AccountKind, user_id: &str) -> PathBuf {
    root.join("spaces").join(kind.as_str()).join(user_id)
}

/// Reads a password from the console without echo (falls back to a plain line when piped).
pub fn read_password(prompt: &str) -> Result<String, String> {
    use std::io::Write;
    print!("{prompt}");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let restore = echo_off();
    let mut line = String::new();
    let res = std::io::stdin().read_line(&mut line);
    if let Some(mode) = restore {
        echo_restore(mode);
        println!();
    }
    res.map_err(|e| e.to_string())?;
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

#[cfg(windows)]
mod console {
    pub const STD_INPUT_HANDLE: u32 = -10i32 as u32;
    pub const ENABLE_ECHO_INPUT: u32 = 0x4;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetStdHandle(which: u32) -> isize;
        pub fn GetConsoleMode(h: isize, mode: *mut u32) -> i32;
        pub fn SetConsoleMode(h: isize, mode: u32) -> i32;
    }
}

#[cfg(windows)]
fn echo_off() -> Option<u32> {
    // SAFETY: plain Win32 console calls on the process's own stdin handle.
    unsafe {
        let h = console::GetStdHandle(console::STD_INPUT_HANDLE);
        let mut mode = 0u32;
        if console::GetConsoleMode(h, &mut mode) == 0 {
            return None;
        }
        (console::SetConsoleMode(h, mode & !console::ENABLE_ECHO_INPUT) != 0).then_some(mode)
    }
}

#[cfg(windows)]
fn echo_restore(mode: u32) {
    // SAFETY: restores the mode read in `echo_off`.
    unsafe {
        console::SetConsoleMode(console::GetStdHandle(console::STD_INPUT_HANDLE), mode);
    }
}

#[cfg(not(windows))]
fn echo_off() -> Option<u32> {
    None
}
#[cfg(not(windows))]
fn echo_restore(_mode: u32) {}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn test_a_change_that_cannot_be_saved_is_not_kept_in_memory() {
        let dir = std::env::temp_dir().join(format!("maya_accounts_unsaved_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("accounts.json");
        store().save(&path).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&path, perms).unwrap(); // readable, but replace is denied
        let mem = std::sync::Mutex::new(store());
        let add = |s: &mut AccountStore| s.add("new", AccountKind::Personal, "correct horse", 1_000).map(|_| ());
        assert!(AccountStore::update_locked(&path, &mem, add).is_err());
        assert_eq!(mem.lock().unwrap().accounts.len(), 2);
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&path, perms).unwrap();
        AccountStore::update_locked(&path, &mem, add).unwrap();
        assert_eq!(mem.lock().unwrap().accounts.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn store() -> AccountStore {
        let mut s = AccountStore::default();
        s.add("asha", AccountKind::Personal, "correct horse", 1_000).unwrap();
        s.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
        s
    }

    #[test]
    fn test_add_validates_and_verify_checks_password() {
        let mut s = store();
        assert!(s.add("asha", AccountKind::Office, "another one", 1_000).is_err(), "duplicate name");
        assert!(s.add("../evil", AccountKind::Office, "long enough", 1_000).is_err(), "path chars");
        assert!(s.add("bob", AccountKind::Office, "short", 1_000).is_err(), "short password");
        assert!(s.verify("asha", "correct horse").is_some());
        assert!(s.verify("ASHA", "correct horse").is_some(), "names are case-insensitive");
        assert!(s.verify("asha", "wrong horse").is_none());
        assert!(s.verify("nobody", "correct horse").is_none());
        let json = serde_json::to_string(&s).unwrap();
        assert!(!json.contains("correct horse"), "plaintext password must never be stored");
    }

    #[test]
    fn test_login_rate_limit_expiry_and_logout() {
        let s = store();
        let mut sess = Sessions::default();
        let t0 = Instant::now();
        for _ in 0..MAX_FAILED_PER_MINUTE {
            assert_eq!(sess.login(&s, "asha", "nope", t0), Err(LoginError::BadCredentials));
        }
        // Even the right password is refused while the user is locked out...
        assert_eq!(sess.login(&s, "asha", "correct horse", t0), Err(LoginError::TooManyAttempts));
        // ...and accepted once the minute has passed.
        let t1 = t0 + Duration::from_secs(61);
        let tok = sess.login(&s, "asha", "correct horse", t1).unwrap();
        assert_eq!(tok.len(), 64);
        assert_eq!(sess.get_mut(&tok, t1).unwrap().kind, AccountKind::Personal);
        assert!(sess.get_mut(&tok, t1 + SESSION_TTL).is_none(), "session expires after 12 h");

        let tok = sess.login(&s, "ravi", "battery staple", t1).unwrap();
        assert!(sess.get_mut(&tok, t1).is_some());
        for i in 0..50 {
            sess.fail(&format!("guess{i}"), t1);
        }
        sess.check_rate("asha", t1 + Duration::from_secs(61)).unwrap();
        assert!(sess.failures.is_empty(), "old failed sign-ins for other names are dropped");
        sess.logout(&tok);
        assert!(sess.get_mut(&tok, t1).is_none(), "logout is server-side");
    }

    #[test]
    fn test_space_dirs_are_separate_per_kind_and_user() {
        let root = Path::new("root");
        let s = store();
        let a = &s.accounts[0];
        let b = &s.accounts[1];
        assert_ne!(space_dir(root, a.kind, &a.id), space_dir(root, b.kind, &b.id));
        assert!(space_dir(root, AccountKind::Office, "x").to_string_lossy().contains("office"));
        assert!(space_dir(root, AccountKind::Personal, "x").to_string_lossy().contains("personal"));
    }

    #[test]
    fn test_step2_change_password_revokes_other_sessions() {
        let dir = std::env::temp_dir().join("maya_s2_pw");
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = AccountStore::load(&dir.join("accounts.json")).unwrap();
        let uid = store.add("alice", AccountKind::Personal, "old-password-1", 1_000).unwrap().id.clone();
        let mut sess = Sessions::default();
        let t0 = Instant::now();
        let tok1 = sess.login(&store, "alice", "old-password-1", t0).unwrap();
        let tok2 = sess.login(&store, "alice", "old-password-1", t0).unwrap();
        assert!(store.change_password(&uid, "wrong-pw", "new-password-2").is_err());
        store.change_password(&uid, "old-password-1", "new-password-2").unwrap();
        sess.revoke_other_sessions(&uid, &tok1);
        assert!(sess.get_mut(&tok1, t0).is_some(), "current session must stay active");
        assert!(sess.get_mut(&tok2, t0).is_none(), "other sessions must end");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

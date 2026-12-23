//! Email sign-in codes. After the password or passkey is accepted, an account that has an email
//! address must also type a 6-digit code sent to it, before any session exists.

use crate::maya::crypto::{ct_eq, hex, random_bytes};
use std::collections::HashMap;
use std::time::{Duration, Instant};

const CODE_TTL: Duration = Duration::from_secs(600);
const RESEND_AFTER: Duration = Duration::from_secs(60);
const MAX_ATTEMPTS: u32 = 5;
const MAX_SENDS: usize = 5;

/// How codes leave this machine.
pub enum Mail {
    /// Gmail over SMTP (STARTTLS, port 587) with an app password, sent by Windows' built-in .NET mail client.
    Gmail { user: String, pass: String },
    /// Tests: keeps (to, code) instead of sending.
    #[cfg(test)]
    Capture(std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>),
}

impl Mail {
    /// `SRI_SMTP_USER` and `SRI_SMTP_PASS` (a Gmail app password), if both are set.
    pub fn from_env() -> Option<Self> {
        let user = std::env::var("SRI_SMTP_USER").ok().filter(|s| valid_email(s))?;
        let pass = std::env::var("SRI_SMTP_PASS").ok().filter(|s| !s.trim().is_empty())?;
        Some(Mail::Gmail { user, pass })
    }

    pub fn send_code(&self, to: &str, code: &str) -> Result<(), String> {
        match self {
            Mail::Gmail { user, pass } => send_gmail(user, pass, to, code),
            #[cfg(test)]
            Mail::Capture(sent) => {
                sent.lock().map_err(|_| "mail lock")?.push((to.to_string(), code.to_string()));
                Ok(())
            }
        }
    }
}

// Secrets and the address go through the environment, never the command line or a file.
const SEND_PS: &str = "$ErrorActionPreference='Stop'; \
$c = New-Object System.Net.Mail.SmtpClient('smtp.gmail.com', 587); $c.EnableSsl = $true; $c.Timeout = 20000; \
$c.Credentials = New-Object System.Net.NetworkCredential($env:MAYA_SMTP_USER, $env:MAYA_SMTP_PASS); \
$b = \"Your Maya sign-in code is $env:MAYA_OTP_CODE. It expires in 10 minutes.`r`n`r`nIf you did not try to sign in, ignore this email.\"; \
$m = New-Object System.Net.Mail.MailMessage($env:MAYA_SMTP_USER, $env:MAYA_OTP_TO, 'Your Maya sign-in code', $b); \
$c.Send($m)";

fn send_gmail(user: &str, pass: &str, to: &str, code: &str) -> Result<(), String> {
    if !valid_email(to) {
        return Err("invalid recipient".into());
    }
    let mut child = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", SEND_PS])
        .env("MAYA_SMTP_USER", user)
        .env("MAYA_SMTP_PASS", pass)
        .env("MAYA_OTP_TO", to)
        .env("MAYA_OTP_CODE", code)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start the mail sender: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(st) if st.success() => return Ok(()),
            Some(_) => {
                let mut err = String::new();
                if let Some(mut e) = child.stderr.take() {
                    let _ = std::io::Read::read_to_string(&mut e, &mut err);
                }
                return Err(format!("mail not sent: {}", err.lines().find(|l| !l.trim().is_empty()).unwrap_or("unknown error")));
            }
            None if Instant::now() > deadline => {
                let _ = child.kill();
                return Err("mail server did not answer in 30 s".into());
            }
            None => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

pub fn valid_email(s: &str) -> bool {
    let Some((local, domain)) = s.split_once('@') else { return false };
    s.len() <= 254
        && !local.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || "@.+-_".contains(c))
        && !domain.contains('@')
}

/// `pa***@gmail.com`: enough for the user to recognise the address, not to harvest it.
pub fn mask(email: &str) -> String {
    match email.split_once('@') {
        Some((local, domain)) => format!("{}***@{domain}", local.chars().take(2).collect::<String>()),
        None => "***".into(),
    }
}

struct Challenge {
    account_id: String,
    email: String,
    code: String,
    expires: Instant,
    attempts: u32,
    sends: Vec<Instant>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum OtpError {
    /// Unknown ticket, expired, or out of attempts: start the sign-in again.
    Expired,
    WrongCode { left: u32 },
    TooSoon { wait_secs: u64 },
    TooManySends,
    Internal(String),
}

#[derive(Default)]
pub struct Otp {
    map: HashMap<String, Challenge>,
}

fn new_code() -> Result<String, OtpError> {
    let b = random_bytes(4).map_err(OtpError::Internal)?;
    // 2^32 mod 10^6 bias is < 0.03 %; fine for a short-lived, attempt-limited code.
    Ok(format!("{:06}", u32::from_le_bytes([b[0], b[1], b[2], b[3]]) % 1_000_000))
}

impl Otp {
    /// A new challenge: returns (ticket, code). The caller sends the code.
    pub fn begin(&mut self, account_id: &str, email: &str, now: Instant) -> Result<(String, String), OtpError> {
        self.map.retain(|_, c| c.expires > now);
        let ticket = hex(&random_bytes(32).map_err(OtpError::Internal)?);
        let code = new_code()?;
        self.map.insert(
            ticket.clone(),
            Challenge { account_id: account_id.into(), email: email.into(), code: code.clone(), expires: now + CODE_TTL, attempts: 0, sends: vec![now] },
        );
        Ok((ticket, code))
    }

    /// A fresh code for the same ticket: returns (email, code). Old codes stop working.
    pub fn resend(&mut self, ticket: &str, now: Instant) -> Result<(String, String), OtpError> {
        let c = self.map.get_mut(ticket).filter(|c| c.expires > now).ok_or(OtpError::Expired)?;
        let last = c.sends.last().copied().unwrap_or(now);
        if now.duration_since(last) < RESEND_AFTER {
            return Err(OtpError::TooSoon { wait_secs: (RESEND_AFTER - now.duration_since(last)).as_secs().max(1) });
        }
        if c.sends.len() >= MAX_SENDS {
            return Err(OtpError::TooManySends);
        }
        c.code = new_code()?;
        c.sends.push(now);
        c.expires = now + CODE_TTL;
        Ok((c.email.clone(), c.code.clone()))
    }

    /// The account id if the code is right. The ticket is used up on success or after 5 misses.
    pub fn verify(&mut self, ticket: &str, code: &str, now: Instant) -> Result<String, OtpError> {
        let Some(c) = self.map.get_mut(ticket).filter(|c| c.expires > now) else {
            self.map.remove(ticket);
            return Err(OtpError::Expired);
        };
        if ct_eq(code.trim().as_bytes(), c.code.as_bytes()) {
            let id = c.account_id.clone();
            self.map.remove(ticket);
            return Ok(id);
        }
        c.attempts += 1;
        let left = MAX_ATTEMPTS.saturating_sub(c.attempts);
        if left == 0 {
            self.map.remove(ticket);
            return Err(OtpError::Expired);
        }
        Err(OtpError::WrongCode { left })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_code_flow_limits_and_expiry() {
        let mut o = Otp::default();
        let t0 = Instant::now();
        let (ticket, code) = o.begin("acc1", "pa@gmail.com", t0).unwrap();
        assert_eq!(code.len(), 6);
        assert!(code.chars().all(|c| c.is_ascii_digit()));
        let wrong = if code == "000000" { "111111" } else { "000000" };
        assert_eq!(o.verify(&ticket, wrong, t0), Err(OtpError::WrongCode { left: 4 }));
        assert_eq!(o.verify(&ticket, &code, t0), Ok("acc1".into()));
        assert_eq!(o.verify(&ticket, &code, t0), Err(OtpError::Expired), "a code works once");

        let (ticket, code) = o.begin("acc1", "pa@gmail.com", t0).unwrap();
        assert!(matches!(o.resend(&ticket, t0 + Duration::from_secs(10)), Err(OtpError::TooSoon { .. })));
        let (_, code2) = o.resend(&ticket, t0 + Duration::from_secs(61)).unwrap();
        if code2 != code {
            assert!(matches!(o.verify(&ticket, &code, t0 + Duration::from_secs(62)), Err(OtpError::WrongCode { .. })), "old code is dead");
        }
        assert_eq!(o.verify(&ticket, &code2, t0 + Duration::from_secs(62)), Ok("acc1".into()));

        let (ticket, code) = o.begin("acc1", "pa@gmail.com", t0).unwrap();
        assert_eq!(o.verify(&ticket, &code, t0 + CODE_TTL + Duration::from_secs(1)), Err(OtpError::Expired));

        let (ticket, code) = o.begin("acc1", "pa@gmail.com", t0).unwrap();
        let wrong = if code == "000000" { "111111" } else { "000000" };
        for _ in 0..4 {
            assert!(matches!(o.verify(&ticket, wrong, t0), Err(OtpError::WrongCode { .. })));
        }
        assert_eq!(o.verify(&ticket, wrong, t0), Err(OtpError::Expired), "five misses end the ticket");
        assert_eq!(o.verify(&ticket, &code, t0), Err(OtpError::Expired));
    }

    #[test]
    fn test_a_new_code_does_not_give_new_tries() {
        let mut o = Otp::default();
        let t0 = Instant::now();
        let (ticket, _) = o.begin("acc1", "pa@gmail.com", t0).unwrap();
        for _ in 0..4 {
            assert!(o.verify(&ticket, "wrong", t0).is_err());
        }
        let t1 = t0 + RESEND_AFTER;
        o.resend(&ticket, t1).unwrap();
        assert_eq!(o.verify(&ticket, "wrong", t1), Err(OtpError::Expired), "five misses in all");
    }

    #[test]
    fn test_email_checks_and_mask() {
        assert!(valid_email("first.last+maya@gmail.com"));
        for bad in ["", "a", "a@b", "@gmail.com", "a@.com", "a@b.", "a b@gmail.com", "a@b@c.com", "a@gmail.com\r\nBcc: x@y.z", "a'@gmail.com"] {
            assert!(!valid_email(bad), "{bad}");
        }
        assert_eq!(mask("parth@gmail.com"), "pa***@gmail.com");
    }
}

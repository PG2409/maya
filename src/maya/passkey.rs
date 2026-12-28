//! Passkey sign-in (WebAuthn, ES256) checked with Windows CNG, so no new crate is needed.
//! WebAuthn refuses IP-address origins, so passkeys work only from `http://localhost:<port>`.
//!
//! shortcut: attestation is "none" (we trust the browser's authenticator, not its vendor chain);
//! add attestation checks if an organization must restrict which authenticators are allowed.

use super::crypto::{ecdsa_p256_verify, random_bytes, sha256};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const RP_ID: &str = "localhost";
const CHALLENGE_TTL: Duration = Duration::from_secs(120);
const MAX_PENDING: usize = 1000;
pub const MAX_PER_ACCOUNT: usize = 10;

/// A registered passkey: its credential id and P-256 public key. Public data only.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Passkey {
    pub id: String,
    x: String,
    y: String,
    pub sign_count: u32,
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn b64url(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..=chunk.len() {
            out.push(char::from(B64[((n >> (18 - 6 * i)) & 63) as usize]));
        }
    }
    out
}

pub fn unb64url(s: &str) -> Option<Vec<u8>> {
    if s.contains('=') || s.len() % 4 == 1 {
        return None;
    }
    let vals: Vec<u32> = s.bytes().map(|c| B64.iter().position(|&b| b == c).map(|p| p as u32)).collect::<Option<_>>()?;
    let rem = vals.len() % 4;
    if rem == 2 && (vals[vals.len() - 1] & 0x0F) != 0 {
        return None;
    }
    if rem == 3 && (vals[vals.len() - 1] & 0x03) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    for chunk in vals.chunks(4) {
        let n = chunk.iter().enumerate().fold(0u32, |acc, (i, v)| acc | (v << (18 - 6 * i)));
        for i in 0..chunk.len() - 1 {
            out.push((n >> (16 - 8 * i)) as u8);
        }
    }
    Some(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// Adding a passkey to this signed-in account id.
    Register(String),
    /// Signing in as this (lowercased) name.
    Login(String),
}

/// One-time challenges waiting for the browser's answer.
#[derive(Default)]
pub struct Challenges {
    map: HashMap<String, (Purpose, Instant)>,
}

impl Challenges {
    pub fn issue(&mut self, purpose: Purpose, now: Instant) -> Result<String, String> {
        self.map.retain(|_, (_, t)| now.duration_since(*t) < CHALLENGE_TTL);
        if self.map.len() >= MAX_PENDING {
            return Err("Too many sign-ins in progress; try again in a minute".into());
        }
        let c = b64url(&random_bytes(32)?);
        self.map.insert(c.clone(), (purpose, now));
        Ok(c)
    }

    /// Removes the challenge (each is usable once) and returns its purpose if still fresh.
    pub fn take(&mut self, challenge: &str, now: Instant) -> Option<Purpose> {
        let (p, t) = self.map.remove(challenge)?;
        (now.duration_since(t) < CHALLENGE_TTL).then_some(p)
    }
}

/// The browser's clientDataJSON: checks type and origin, returns the challenge it signed.
pub fn client_challenge(client_data: &[u8], typ: &str, origin: &str) -> Result<String, String> {
    let v: serde_json::Value = serde_json::from_slice(client_data).map_err(|_| "client data is not JSON")?;
    if v["type"] != typ {
        return Err("wrong WebAuthn ceremony type".into());
    }
    if v["origin"] != origin {
        return Err("wrong origin".into());
    }
    if v["crossOrigin"] == true {
        return Err("cross-origin request".into());
    }
    v["challenge"].as_str().map(str::to_string).ok_or_else(|| "no challenge".into())
}

/// Checks authenticatorData: our RP id, user present and user verified (PIN, face or fingerprint).
/// Returns the signature counter.
pub fn check_auth_data(auth: &[u8]) -> Result<u32, String> {
    if auth.len() < 37 {
        return Err("authenticator data too short".into());
    }
    if auth[..32] != sha256(RP_ID.as_bytes())? {
        return Err("passkey is for another site".into());
    }
    let flags = auth[32];
    if flags & 0x01 == 0 || flags & 0x04 == 0 {
        return Err("the user was not verified".into());
    }
    Ok(u32::from_be_bytes([auth[33], auth[34], auth[35], auth[36]]))
}

/// DER header of a P-256 SubjectPublicKeyInfo, up to and including the uncompressed-point tag.
pub const SPKI_P256_PREFIX: [u8; 27] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d,
    0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04,
];

/// The P-256 point from a SubjectPublicKeyInfo (what `getPublicKey()` returns for ES256).
fn spki_point(spki: &[u8]) -> Option<([u8; 32], [u8; 32])> {
    if spki.len() != 91 || spki[..27] != SPKI_P256_PREFIX {
        return None;
    }
    Some((spki[27..59].try_into().ok()?, spki[59..91].try_into().ok()?))
}

/// DER ECDSA signature (what authenticators return) to r||s.
fn der_to_raw(der: &[u8]) -> Option<[u8; 64]> {
    let body = match der {
        [0x30, len, rest @ ..] if usize::from(*len) == rest.len() => rest,
        _ => return None,
    };
    let mut out = [0u8; 64];
    let mut rest = body;
    for half in 0..2 {
        let [0x02, len, tail @ ..] = rest else { return None };
        let len = usize::from(*len);
        let int = tail.get(..len)?;
        let int = match int {
            [0, more @ ..] if !more.is_empty() => more,
            _ => int,
        };
        if int.len() > 32 {
            return None;
        }
        out[half * 32 + 32 - int.len()..half * 32 + 32].copy_from_slice(int);
        rest = &tail[len..];
    }
    rest.is_empty().then_some(out)
}

/// A new passkey from a registration answer. Only ES256 (alg -7) is accepted.
pub fn new_passkey(id: &str, spki: &[u8], alg: i64) -> Result<Passkey, String> {
    if alg != -7 {
        return Err("Only ES256 passkeys are supported".into());
    }
    if !unb64url(id).is_some_and(|b| (16..=1023).contains(&b.len())) {
        return Err("invalid credential id".into());
    }
    let (x, y) = spki_point(spki).ok_or("invalid public key")?;
    Ok(Passkey { id: id.to_string(), x: super::crypto::hex(&x), y: super::crypto::hex(&y), sign_count: 0 })
}

/// Checks a sign-in answer against a stored passkey. Returns the new signature counter.
pub fn verify_assertion(pk: &Passkey, auth: &[u8], client_data: &[u8], sig_der: &[u8]) -> Result<u32, String> {
    let count = check_auth_data(auth)?;
    // A counter that does not grow means a cloned authenticator; 0/0 means it keeps no counter.
    if (count != 0 || pk.sign_count != 0) && count <= pk.sign_count {
        return Err("signature counter went backwards".into());
    }
    let mut msg = auth.to_vec();
    msg.extend_from_slice(&sha256(client_data)?);
    let digest = sha256(&msg)?;
    let sig = der_to_raw(sig_der).ok_or("invalid signature encoding")?;
    let x: [u8; 32] = super::crypto::unhex(&pk.x).and_then(|v| v.try_into().ok()).ok_or("stored key is corrupt")?;
    let y: [u8; 32] = super::crypto::unhex(&pk.y).and_then(|v| v.try_into().ok()).ok_or("stored key is corrupt")?;
    if ecdsa_p256_verify(&x, &y, &digest, &sig)? {
        Ok(count)
    } else {
        Err("wrong signature".into())
    }
}

#[cfg(all(test, windows))]
pub(crate) mod tests {
    use super::*;
    use crate::maya::crypto::tests::sign_with_new_key;

    pub fn der(sig: &[u8; 64]) -> Vec<u8> {
        let int = |b: &[u8]| {
            let b: Vec<u8> = b.iter().copied().skip_while(|&x| x == 0).collect();
            let mut v = if b.first().is_some_and(|&x| x & 0x80 != 0) { vec![0] } else { vec![] };
            v.extend(b);
            let mut out = vec![0x02, v.len() as u8];
            out.extend(v);
            out
        };
        let body = [int(&sig[..32]), int(&sig[32..])].concat();
        [vec![0x30, body.len() as u8], body].concat()
    }

    #[test]
    fn test_b64url_roundtrip() {
        for n in 0..40u8 {
            let data: Vec<u8> = (0..n).map(|i| i.wrapping_mul(37)).collect();
            assert_eq!(unb64url(&b64url(&data)).unwrap(), data);
        }
        assert_eq!(b64url(b"\xfb\xff"), "-_8");
        assert!(unb64url("a").is_none() && unb64url("ab+c").is_none());
    }

    #[test]
    fn test_assertion_end_to_end() {
        let origin = "http://localhost:11435";
        let mut ch = Challenges::default();
        let now = Instant::now();
        let c = ch.issue(Purpose::Login("asha".into()), now).unwrap();
        let client = format!(r#"{{"type":"webauthn.get","challenge":"{c}","origin":"{origin}","crossOrigin":false}}"#);
        let mut auth = sha256(RP_ID.as_bytes()).unwrap().to_vec();
        auth.push(0x05); // user present + verified
        auth.extend_from_slice(&7u32.to_be_bytes());
        let mut msg = auth.clone();
        msg.extend_from_slice(&sha256(client.as_bytes()).unwrap());
        let (x, y, sig) = sign_with_new_key(&sha256(&msg).unwrap());
        let spki = [&SPKI_P256_PREFIX[..], &x, &y].concat();
        let pk = new_passkey(&b64url(&[9; 32]), &spki, -7).unwrap();

        assert_eq!(client_challenge(client.as_bytes(), "webauthn.get", origin).unwrap(), c);
        assert!(client_challenge(client.as_bytes(), "webauthn.get", "http://evil.test").is_err());
        assert!(client_challenge(client.as_bytes(), "webauthn.create", origin).is_err());
        assert_eq!(ch.take(&c, now), Some(Purpose::Login("asha".into())));
        assert_eq!(ch.take(&c, now), None, "a challenge works once");

        assert_eq!(verify_assertion(&pk, &auth, client.as_bytes(), &der(&sig)).unwrap(), 7);
        let replayed = Passkey { sign_count: 7, ..pk.clone() };
        assert!(verify_assertion(&replayed, &auth, client.as_bytes(), &der(&sig)).is_err(), "counter must grow");
        let mut tampered = client.clone().into_bytes();
        tampered[10] ^= 1;
        assert!(verify_assertion(&pk, &auth, &tampered, &der(&sig)).is_err());
        let mut unverified = auth.clone();
        unverified[32] = 0x01;
        assert!(verify_assertion(&pk, &unverified, client.as_bytes(), &der(&sig)).is_err(), "needs user verification");
        assert!(new_passkey(&b64url(&[9; 32]), &spki, -257).is_err());
        assert!(new_passkey(&b64url(&[9; 32]), &spki[1..], -7).is_err());
    }
}

//! Password hashing, secure random bytes and SHA-256 from Windows CNG (bcrypt.dll), so the app
//! needs no new crate.
//!
//! shortcut: PBKDF2-HMAC-SHA256 at 600k iterations (OWASP 2023), upgrade to argon2id once the
//! user approves that crate.

pub const PBKDF2_ITERS: u32 = 600_000;

#[cfg(windows)]
mod ffi {
    pub type Handle = usize;
    // CNG pseudo-handles (Windows 10+): no open/close of an algorithm provider needed.
    pub const SHA256_ALG: Handle = 0x41;
    pub const HMAC_SHA256_ALG: Handle = 0xb1;
    pub const USE_SYSTEM_PREFERRED_RNG: u32 = 0x2;

    #[link(name = "bcrypt")]
    extern "system" {
        pub fn BCryptGenRandom(alg: Handle, buf: *mut u8, len: u32, flags: u32) -> i32;
        pub fn BCryptDeriveKeyPBKDF2(
            prf: Handle,
            password: *const u8,
            password_len: u32,
            salt: *const u8,
            salt_len: u32,
            iterations: u64,
            out: *mut u8,
            out_len: u32,
            flags: u32,
        ) -> i32;
        pub fn BCryptHash(
            alg: Handle,
            secret: *const u8,
            secret_len: u32,
            input: *const u8,
            input_len: u32,
            out: *mut u8,
            out_len: u32,
        ) -> i32;
    }
}

fn len_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| "input too large".to_string())
}

/// Cryptographically secure random bytes.
#[cfg(windows)]
pub fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; n];
    // SAFETY: `buf` is valid for `n` writable bytes; the null handle is allowed with the system RNG flag.
    let st = unsafe { ffi::BCryptGenRandom(0, buf.as_mut_ptr(), len_u32(n)?, ffi::USE_SYSTEM_PREFERRED_RNG) };
    if st != 0 {
        return Err(format!("BCryptGenRandom failed: 0x{st:08x}"));
    }
    Ok(buf)
}

/// PBKDF2-HMAC-SHA256 with a 32-byte output.
#[cfg(windows)]
pub fn pbkdf2_sha256(password: &[u8], salt: &[u8], iterations: u32) -> Result<[u8; 32], String> {
    let mut out = [0u8; 32];
    // SAFETY: all pointers are valid for the given lengths for the duration of the call.
    let st = unsafe {
        ffi::BCryptDeriveKeyPBKDF2(
            ffi::HMAC_SHA256_ALG,
            password.as_ptr(),
            len_u32(password.len())?,
            salt.as_ptr(),
            len_u32(salt.len())?,
            u64::from(iterations.max(1)),
            out.as_mut_ptr(),
            32,
            0,
        )
    };
    if st != 0 {
        return Err(format!("BCryptDeriveKeyPBKDF2 failed: 0x{st:08x}"));
    }
    Ok(out)
}

#[cfg(windows)]
pub fn sha256(data: &[u8]) -> Result<[u8; 32], String> {
    let mut out = [0u8; 32];
    // SAFETY: input and output pointers are valid for the given lengths.
    let st = unsafe {
        ffi::BCryptHash(ffi::SHA256_ALG, std::ptr::null(), 0, data.as_ptr(), len_u32(data.len())?, out.as_mut_ptr(), 32)
    };
    if st != 0 {
        return Err(format!("BCryptHash failed: 0x{st:08x}"));
    }
    Ok(out)
}

#[cfg(not(windows))]
pub fn random_bytes(_n: usize) -> Result<Vec<u8>, String> {
    Err("Maya app accounts need Windows CNG".into())
}
#[cfg(not(windows))]
pub fn pbkdf2_sha256(_p: &[u8], _s: &[u8], _i: u32) -> Result<[u8; 32], String> {
    Err("Maya app accounts need Windows CNG".into())
}
#[cfg(not(windows))]
pub fn sha256(_d: &[u8]) -> Result<[u8; 32], String> {
    Err("Maya app accounts need Windows CNG".into())
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

/// Equality whose time does not depend on where the inputs first differ.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn test_known_vectors() {
        // SHA-256("abc"), FIPS 180-2.
        assert_eq!(
            hex(&sha256(b"abc").unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // PBKDF2-HMAC-SHA256("password", "salt", 1), RFC 7914 §11 style vector.
        assert_eq!(
            hex(&pbkdf2_sha256(b"password", b"salt", 1).unwrap()),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        let a = random_bytes(32).unwrap();
        let b = random_bytes(32).unwrap();
        assert_ne!(a, b);
        assert_eq!(unhex(&hex(&a)).unwrap(), a);
        assert!(ct_eq(&a, &a) && !ct_eq(&a, &b) && !ct_eq(&a, &a[..31]));
    }
}

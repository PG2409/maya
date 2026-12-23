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
        pub fn BCryptOpenAlgorithmProvider(alg: *mut Handle, id: *const u16, implementation: *const u16, flags: u32) -> i32;
        pub fn BCryptCloseAlgorithmProvider(alg: Handle, flags: u32) -> i32;
        pub fn BCryptImportKeyPair(
            alg: Handle,
            import_key: Handle,
            blob_type: *const u16,
            key: *mut Handle,
            input: *const u8,
            input_len: u32,
            flags: u32,
        ) -> i32;
        pub fn BCryptVerifySignature(
            key: Handle,
            padding: *const u8,
            hash: *const u8,
            hash_len: u32,
            sig: *const u8,
            sig_len: u32,
            flags: u32,
        ) -> i32;
        pub fn BCryptDestroyKey(key: Handle) -> i32;
    }

    /// `DATA_BLOB` for DPAPI.
    #[repr(C)]
    pub struct Blob {
        pub len: u32,
        pub data: *mut u8,
    }

    /// Never show a Windows prompt.
    pub const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x1;

    #[link(name = "crypt32")]
    extern "system" {
        pub fn CryptProtectData(input: *const Blob, description: *const u16, entropy: *const Blob, reserved: *const u8, prompt: *const u8, flags: u32, out: *mut Blob) -> i32;
        pub fn CryptUnprotectData(input: *const Blob, description: *mut *mut u16, entropy: *const Blob, reserved: *const u8, prompt: *const u8, flags: u32, out: *mut Blob) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LocalFree(mem: *mut u8) -> *mut u8;
    }

    pub const ECDSA_PUBLIC_P256_MAGIC: u32 = 0x3153_4345; // "ECS1"
    pub const STATUS_INVALID_SIGNATURE: i32 = 0xC000_A000_u32 as i32;

    pub fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// An opened CNG algorithm provider, closed on drop.
    pub struct Alg(pub Handle);
    impl Alg {
        pub fn open(id: &str) -> Result<Self, String> {
            let mut h: Handle = 0;
            let id_w = wide(id);
            // SAFETY: `h` is a valid out-pointer and `id_w` is NUL-terminated.
            let st = unsafe { BCryptOpenAlgorithmProvider(&mut h, id_w.as_ptr(), std::ptr::null(), 0) };
            if st != 0 {
                return Err(format!("BCryptOpenAlgorithmProvider({id}) failed: 0x{st:08x}"));
            }
            Ok(Self(h))
        }
    }
    impl Drop for Alg {
        fn drop(&mut self) {
            // SAFETY: the handle came from BCryptOpenAlgorithmProvider and is closed once.
            unsafe { BCryptCloseAlgorithmProvider(self.0, 0) };
        }
    }

    /// A CNG key, destroyed on drop.
    pub struct Key(pub Handle);
    impl Drop for Key {
        fn drop(&mut self) {
            // SAFETY: the handle came from a CNG key call and is destroyed once.
            unsafe { BCryptDestroyKey(self.0) };
        }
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

/// ECDSA P-256 check of a SHA-256 digest. `sig` is r||s. Ok(false) means a wrong signature;
/// Err means the key or call is invalid (callers treat both as a refusal).
#[cfg(windows)]
pub fn ecdsa_p256_verify(x: &[u8; 32], y: &[u8; 32], digest: &[u8; 32], sig: &[u8; 64]) -> Result<bool, String> {
    let alg = ffi::Alg::open("ECDSA_P256")?;
    let mut blob = Vec::with_capacity(72);
    blob.extend_from_slice(&ffi::ECDSA_PUBLIC_P256_MAGIC.to_le_bytes());
    blob.extend_from_slice(&32u32.to_le_bytes());
    blob.extend_from_slice(x);
    blob.extend_from_slice(y);
    let blob_type = ffi::wide("ECCPUBLICBLOB");
    let mut key = ffi::Key(0);
    // SAFETY: all pointers are valid for the given lengths; CNG rejects points that are not on the curve.
    let st = unsafe { ffi::BCryptImportKeyPair(alg.0, 0, blob_type.as_ptr(), &mut key.0, blob.as_ptr(), 72, 0) };
    if st != 0 {
        return Err(format!("invalid P-256 public key: 0x{st:08x}"));
    }
    // SAFETY: digest and signature pointers are valid for 32 and 64 bytes.
    let st = unsafe { ffi::BCryptVerifySignature(key.0, std::ptr::null(), digest.as_ptr(), 32, sig.as_ptr(), 64, 0) };
    match st {
        0 => Ok(true),
        ffi::STATUS_INVALID_SIGNATURE => Ok(false),
        _ => Err(format!("BCryptVerifySignature failed: 0x{st:08x}")),
    }
}

#[cfg(not(windows))]
pub fn ecdsa_p256_verify(_x: &[u8; 32], _y: &[u8; 32], _d: &[u8; 32], _s: &[u8; 64]) -> Result<bool, String> {
    Err("Passkeys need Windows CNG".into())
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

/// Encrypts with Windows DPAPI: only this Windows user on this computer can open it again.
#[cfg(windows)]
pub fn seal(plain: &[u8]) -> Result<Vec<u8>, String> {
    dpapi(plain, true)
}

#[cfg(windows)]
pub fn unseal(sealed: &[u8]) -> Result<Vec<u8>, String> {
    dpapi(sealed, false)
}

#[cfg(windows)]
fn dpapi(input: &[u8], protect: bool) -> Result<Vec<u8>, String> {
    // Windows only reads the input, though the struct is not declared const.
    let inp = ffi::Blob { len: len_u32(input.len())?, data: input.as_ptr().cast_mut() };
    let mut out = ffi::Blob { len: 0, data: std::ptr::null_mut() };
    let none = std::ptr::null();
    // SAFETY: `inp` describes `input` for the length of the call; `out` is written by Windows.
    let ok = unsafe {
        if protect {
            ffi::CryptProtectData(&inp, std::ptr::null(), std::ptr::null(), none, none, ffi::CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        } else {
            ffi::CryptUnprotectData(&inp, std::ptr::null_mut(), std::ptr::null(), none, none, ffi::CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        }
    };
    if ok == 0 || out.data.is_null() {
        return Err("Windows couldn't encrypt or decrypt this".into());
    }
    // SAFETY: on success Windows returns `len` bytes at `data`, which we copy and then free once.
    unsafe {
        let copy = std::slice::from_raw_parts(out.data, out.len as usize).to_vec();
        ffi::LocalFree(out.data);
        Ok(copy)
    }
}

#[cfg(not(windows))]
pub fn seal(_p: &[u8]) -> Result<Vec<u8>, String> {
    Err("Saving API keys needs Windows".into())
}
#[cfg(not(windows))]
pub fn unseal(_s: &[u8]) -> Result<Vec<u8>, String> {
    Err("Saving API keys needs Windows".into())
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
pub(crate) mod tests {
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

    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenerateKeyPair(alg: ffi::Handle, key: *mut ffi::Handle, bits: u32, flags: u32) -> i32;
        fn BCryptFinalizeKeyPair(key: ffi::Handle, flags: u32) -> i32;
        fn BCryptSignHash(key: ffi::Handle, pad: *const u8, hash: *const u8, hash_len: u32, out: *mut u8, out_len: u32, got: *mut u32, flags: u32) -> i32;
        fn BCryptExportKey(key: ffi::Handle, exp: ffi::Handle, blob_type: *const u16, out: *mut u8, out_len: u32, got: *mut u32, flags: u32) -> i32;
    }

    /// A fresh P-256 key pair: (x, y, signature of `digest`).
    pub fn sign_with_new_key(digest: &[u8; 32]) -> ([u8; 32], [u8; 32], [u8; 64]) {
        let alg = ffi::Alg::open("ECDSA_P256").unwrap();
        let mut key = ffi::Key(0);
        let (mut sig, mut blob, mut got) = ([0u8; 64], [0u8; 72], 0u32);
        let blob_type = ffi::wide("ECCPUBLICBLOB");
        // SAFETY: test-only CNG calls with valid out-pointers and buffer sizes.
        unsafe {
            assert_eq!(BCryptGenerateKeyPair(alg.0, &mut key.0, 256, 0), 0);
            assert_eq!(BCryptFinalizeKeyPair(key.0, 0), 0);
            assert_eq!(BCryptSignHash(key.0, std::ptr::null(), digest.as_ptr(), 32, sig.as_mut_ptr(), 64, &mut got, 0), 0);
            assert_eq!(BCryptExportKey(key.0, 0, blob_type.as_ptr(), blob.as_mut_ptr(), 72, &mut got, 0), 0);
        }
        (blob[8..40].try_into().unwrap(), blob[40..72].try_into().unwrap(), sig)
    }

    #[test]
    fn test_ecdsa_p256_verify() {
        let digest = sha256(b"maya passkey").unwrap();
        let (x, y, sig) = sign_with_new_key(&digest);
        assert!(ecdsa_p256_verify(&x, &y, &digest, &sig).unwrap());
        let mut bad = sig;
        bad[10] ^= 1;
        assert!(!ecdsa_p256_verify(&x, &y, &digest, &bad).unwrap());
        assert!(!ecdsa_p256_verify(&x, &y, &sha256(b"other").unwrap(), &sig).unwrap());
        // A point that is not on the curve is refused at import.
        assert!(ecdsa_p256_verify(&[1; 32], &[2; 32], &digest, &sig).is_err());
    }
}

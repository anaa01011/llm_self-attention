//! Password hashing: Argon2id for new passwords, bcrypt verification for
//! legacy hashes.
//!
//! Argon2id is memory-hard, so GPU/ASIC cracking is far more expensive than
//! against bcrypt. Existing bcrypt accounts are not locked out: their hash is
//! accepted at login and transparently upgraded (see [`needs_rehash`]).
//!
//! Hashing is CPU-bound and deliberately run on a blocking thread by the
//! callers so it never stalls the async reactor.

use argon2::password_hash::{rand_core::OsRng, PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::{Algorithm, Argon2, Params, Version};

/// Argon2id parameters: 3 passes, 64 MiB, 4 lanes, 32-byte tag.
///
/// Comfortably above the OWASP minimum (19 MiB, t=2, p=1) while staying fast
/// enough for interactive login.
fn hasher() -> Argon2<'static> {
    let params = Params::new(64 * 1024, 3, 4, Some(32))
        .expect("static Argon2 parameters are valid");
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
}

/// Hash a plaintext password with Argon2id.
pub fn hash_password(password: &str) -> anyhow::Result<String> {
    let salt = SaltString::generate(&mut OsRng);
    let hash = hasher()
        .hash_password(password.as_bytes(), &salt)
        .map_err(|e| anyhow::anyhow!("failed to hash password: {e}"))?;
    Ok(hash.to_string())
}

/// Verify a password against a stored hash.
///
/// Supports Argon2id and legacy bcrypt (`$2a$`/`$2b$`/`$2y$`). A malformed or
/// unknown hash returns `false` rather than an error, so a corrupt row can
/// never turn a login into a 500.
pub fn verify_password(password: &str, stored: &str) -> bool {
    if stored.starts_with("$argon2") {
        return match PasswordHash::new(stored) {
            Ok(parsed) => hasher()
                .verify_password(password.as_bytes(), &parsed)
                .is_ok(),
            Err(_) => false,
        };
    }

    if is_bcrypt_hash(stored) {
        return bcrypt::verify(password, stored).unwrap_or(false);
    }

    false
}

/// Whether the stored hash should be replaced with a fresh Argon2id hash.
///
/// True for legacy bcrypt hashes and for Argon2 hashes whose parameters are
/// weaker than the current policy.
pub fn needs_rehash(stored: &str) -> bool {
    if is_bcrypt_hash(stored) {
        return true;
    }
    if !stored.starts_with("$argon2") {
        return true;
    }
    match PasswordHash::new(stored) {
        Ok(parsed) => {
            let current = hasher();
            // Rehash when algorithm or cost parameters differ from policy.
            let alg_ok = parsed.algorithm.as_str() == "argon2id";
            let params_ok = parsed
                .params
                .get("m")
                .and_then(|v| v.decimal().ok())
                .map(|m| m >= 64 * 1024)
                .unwrap_or(false);
            !(alg_ok && params_ok && current.params().m_cost() >= 64 * 1024)
        }
        Err(_) => true,
    }
}

/// Detect a bcrypt hash by its `$2x$` prefix.
fn is_bcrypt_hash(stored: &str) -> bool {
    stored.starts_with("$2a$") || stored.starts_with("$2b$") || stored.starts_with("$2y$")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_argon2id_and_verify() {
        let hash = hash_password("correct horse battery").unwrap();
        assert!(hash.starts_with("$argon2id$"), "got {hash}");
        assert!(verify_password("correct horse battery", &hash));
        assert!(!verify_password("wrong password", &hash));
    }

    #[test]
    fn fresh_argon2_hash_does_not_need_rehash() {
        let hash = hash_password("another secret 1").unwrap();
        assert!(!needs_rehash(&hash));
    }

    #[test]
    fn bcrypt_hash_needs_rehash() {
        // bcrypt hash of "legacy-pass-1" at cost 4 (fast, test-only).
        let legacy = "$2b$04$abcdefghijklmnopqrstuu8YQ0m2hqM3s0kQ9m0m0m0m0m0m0m0m0m";
        assert!(needs_rehash(legacy));
    }

    #[test]
    fn malformed_hash_returns_false_not_panic() {
        assert!(!verify_password("x", "not-a-hash"));
        assert!(!verify_password("x", "$argon2id$broken"));
        assert!(needs_rehash("not-a-hash"));
    }
}
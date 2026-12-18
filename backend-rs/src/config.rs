//! Environment-driven configuration.
//!
//! Mirrors `backend/config.py` so the two services can run side by side during
//! the migration with identical behaviour.

use std::env;

/// Runtime configuration, resolved once at startup.
#[derive(Debug, Clone)]
pub struct Config {
    /// Database URL. `sqlite:` or `postgres:` scheme.
    pub database_url: String,
    /// HS256 signing secret. Generated in dev, required in production.
    pub secret_key: String,
    /// JWT lifetime in seconds (default 7 days).
    pub token_ttl_seconds: i64,
    /// Bind host.
    pub host: String,
    /// Bind port.
    pub port: u16,
    /// Allowed CORS origins. `*` allows any.
    pub cors_origins: Vec<String>,
    /// Max login/signup attempts per window per email+IP.
    pub rate_limit_max: usize,
    /// Rate limit window in seconds.
    pub rate_limit_window_seconds: u64,
    /// Set the session cookie with `Secure`.
    pub cookie_secure: bool,
    /// Directory served as static files (the site).
    pub static_dir: String,
}

/// Minimum accepted password length.
pub const MIN_PASSWORD_LENGTH: usize = 8;
/// Maximum accepted password length.
///
/// Retained at 72 for parity with the Python service, which still verifies
/// legacy bcrypt hashes (bcrypt truncates at 72 bytes).
pub const MAX_PASSWORD_LENGTH: usize = 72;

impl Config {
    /// Read configuration from the environment, applying development defaults.
    pub fn from_env() -> anyhow::Result<Self> {
        let _ = dotenvy::dotenv();

        let secret_key = match env::var("AUTH_SECRET_KEY") {
            Ok(v) if !v.trim().is_empty() => v,
            _ => {
                let generated = generate_dev_secret();
                tracing::warn!(
                    "AUTH_SECRET_KEY not set - generated an ephemeral development secret. \
                     Sessions will not survive a restart. Set AUTH_SECRET_KEY in production."
                );
                generated
            }
        };

        let cors_origins = env::var("AUTH_CORS_ORIGINS")
            .unwrap_or_else(|_| "*".to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        Ok(Self {
            database_url: env::var("AUTH_DATABASE_URL")
                .unwrap_or_else(|_| "sqlite://auth.db?mode=rwc".to_string()),
            secret_key,
            token_ttl_seconds: env_int("AUTH_TOKEN_TTL_SECONDS", 7 * 24 * 60 * 60),
            host: env::var("HOST").unwrap_or_else(|_| "0.0.0.0".to_string()),
            port: env_int("PORT", 8000) as u16,
            cors_origins,
            rate_limit_max: env_int("AUTH_RATE_LIMIT_MAX", 8) as usize,
            rate_limit_window_seconds: env_int("AUTH_RATE_LIMIT_WINDOW_SECONDS", 300) as u64,
            cookie_secure: env_bool("AUTH_COOKIE_SECURE", false),
            static_dir: env::var("AUTH_STATIC_DIR").unwrap_or_else(|_| "site".to_string()),
        })
    }
}

fn env_int(key: &str, default: i64) -> i64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(default)
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => default,
    }
}

/// Generate a random 64-hex-character development secret.
fn generate_dev_secret() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
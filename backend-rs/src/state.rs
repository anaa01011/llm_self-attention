//! Shared application state.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sqlx::SqlitePool;
use tokio::sync::Mutex;

use crate::config::Config;

/// Sliding-window rate limiter keyed by an arbitrary string (email+IP).
///
/// Kept in memory: the service is expected to run as a single instance or
/// behind a sticky load balancer. For multi-instance deployments, swap this
/// for a Redis-backed counter.
#[derive(Debug)]
pub struct RateLimiter {
    hits: Mutex<HashMap<String, Vec<Instant>>>,
    max: usize,
    window: Duration,
}

impl RateLimiter {
    /// Build a limiter allowing `max` hits per `window_seconds`.
    pub fn new(max: usize, window_seconds: u64) -> Self {
        Self {
            hits: Mutex::new(HashMap::new()),
            max,
            window: Duration::from_secs(window_seconds),
        }
    }

    /// Record an attempt. Returns `false` when the caller is over the limit.
    pub async fn check(&self, key: &str) -> bool {
        let now = Instant::now();
        let mut map = self.hits.lock().await;
        let entry = map.entry(key.to_string()).or_default();
        entry.retain(|t| now.duration_since(*t) < self.window);

        if entry.len() >= self.max {
            return false;
        }
        entry.push(now);
        true
    }
}

/// State shared by every handler.
#[derive(Clone)]
pub struct AppState {
    /// Database pool.
    pub pool: SqlitePool,
    /// Resolved configuration.
    pub config: Arc<Config>,
    /// Login/signup rate limiter.
    pub limiter: Arc<RateLimiter>,
}

impl AppState {
    /// Build state from a pool and configuration.
    pub fn new(pool: SqlitePool, config: Config) -> Self {
        let limiter = RateLimiter::new(config.rate_limit_max, config.rate_limit_window_seconds);
        Self {
            pool,
            config: Arc::new(config),
            limiter: Arc::new(limiter),
        }
    }
}
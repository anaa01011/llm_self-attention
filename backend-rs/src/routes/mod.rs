//! HTTP routes.

pub mod auth;
pub mod health;

use axum::Router;

use crate::state::AppState;

/// Assemble the full application router.
pub fn app_router(state: AppState) -> Router {
    Router::new()
        .nest("/api/auth", auth::router())
        .nest("/api", health::router())
        .with_state(state)
}
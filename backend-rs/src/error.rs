//! Domain errors and their HTTP representation.
//!
//! Every variant maps to a status code and a JSON body of the shape
//! `{"detail": "..."}` so the existing front-end keeps working unchanged.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// Application-level error.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    /// Email already registered.
    #[error("An account with this email already exists.")]
    EmailTaken,

    /// Wrong email or password. Deliberately identical for both cases so the
    /// endpoint cannot be used to enumerate accounts.
    #[error("Incorrect email or password.")]
    InvalidCredentials,

    /// Missing, malformed, or expired token.
    #[error("Not authenticated.")]
    Unauthorized,

    /// Request body failed validation.
    #[error("{0}")]
    Validation(String),

    /// Too many attempts in the rate-limit window.
    #[error("Too many attempts. Please try again later.")]
    RateLimited,

    /// Unexpected server-side failure.
    #[error("Internal server error.")]
    Internal(#[from] anyhow::Error),
}

impl AppError {
    /// HTTP status for this error.
    pub fn status(&self) -> StatusCode {
        match self {
            AppError::EmailTaken => StatusCode::CONFLICT,
            AppError::InvalidCredentials => StatusCode::UNAUTHORIZED,
            AppError::Unauthorized => StatusCode::UNAUTHORIZED,
            AppError::Validation(_) => StatusCode::UNPROCESSABLE_ENTITY,
            AppError::RateLimited => StatusCode::TOO_MANY_REQUESTS,
            AppError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let status = self.status();

        // Log the cause of 5xx responses, but never leak it to the client.
        if let AppError::Internal(ref err) = self {
            tracing::error!(error = ?err, "internal error");
        }

        let detail = match &self {
            AppError::Internal(_) => "Internal server error.".to_string(),
            other => other.to_string(),
        };

        (status, Json(json!({ "detail": detail }))).into_response()
    }
}

/// Convenience alias for handler results.
pub type AppResult<T> = Result<T, AppError>;
//! Request and response payloads.
//!
//! Validation rules mirror `backend/schemas.py` exactly so the front-end sees
//! the same accept/reject behaviour. Emails and names are trimmed at
//! deserialization time, so `"  A@B.COM  "` validates as `"a@b.com"` - the
//! same order of operations the Python service uses.

use serde::{Deserialize, Deserializer, Serialize};
use validator::Validate;

use crate::error::AppError;
use crate::models::UserResponse;

/// Deserialize a string, trimming surrounding whitespace.
fn trim_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    Ok(raw.trim().to_string())
}

/// Deserialize an optional string, trimming and dropping empty values.
fn trim_optional<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Option::<String>::deserialize(deserializer)?;
    Ok(raw.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
}

/// Payload for `POST /api/auth/signup`.
#[derive(Debug, Deserialize, Validate)]
pub struct SignupRequest {
    /// Email address (trimmed on deserialization).
    #[serde(deserialize_with = "trim_string")]
    #[validate(email(message = "Enter a valid email address."))]
    pub email: String,

    /// Plaintext password (8-72 chars, matching the Python service).
    #[validate(length(
        min = 8,
        max = 72,
        message = "Password must be between 8 and 72 characters."
    ))]
    pub password: String,

    /// Optional display name (trimmed; empty becomes `None`).
    #[serde(default, deserialize_with = "trim_optional")]
    #[validate(length(max = 120, message = "Name must be 120 characters or fewer."))]
    pub name: Option<String>,
}

/// Payload for `POST /api/auth/login`.
#[derive(Debug, Deserialize, Validate)]
pub struct LoginRequest {
    /// Email address (trimmed on deserialization).
    #[serde(deserialize_with = "trim_string")]
    #[validate(email(message = "Enter a valid email address."))]
    pub email: String,

    /// Plaintext password.
    #[validate(length(min = 1, message = "Password is required."))]
    pub password: String,
}

/// Successful authentication response.
#[derive(Debug, Serialize)]
pub struct AuthResponse {
    /// The authenticated user.
    pub user: UserResponse,
    /// Bearer token for API clients.
    pub access_token: String,
    /// Token type, always `bearer`.
    pub token_type: String,
}

/// Simple message response.
#[derive(Debug, Serialize)]
pub struct MessageResponse {
    /// Human-readable message.
    pub detail: String,
}

impl SignupRequest {
    /// Apply the password-strength rule (letter + digit).
    pub fn validate_strength(&self) -> Result<(), AppError> {
        if !self.password.chars().any(|c| c.is_alphabetic()) {
            return Err(AppError::Validation(
                "Password must contain at least one letter.".into(),
            ));
        }
        if !self.password.chars().any(|c| c.is_ascii_digit()) {
            return Err(AppError::Validation(
                "Password must contain at least one digit.".into(),
            ));
        }
        Ok(())
    }

    /// Normalised email (lower-cased; already trimmed on deserialization).
    pub fn normalized_email(&self) -> String {
        self.email.to_ascii_lowercase()
    }

    /// Normalised display name, defaulting to the email local-part.
    pub fn normalized_name(&self) -> String {
        match self.name.as_deref() {
            Some(n) => n.to_string(),
            None => self
                .normalized_email()
                .split('@')
                .next()
                .unwrap_or("user")
                .to_string(),
        }
    }
}

impl LoginRequest {
    /// Normalised email (lower-cased; already trimmed on deserialization).
    pub fn normalized_email(&self) -> String {
        self.email.to_ascii_lowercase()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_and_lowercases_email() {
        let req: SignupRequest = serde_json::from_str(
            r#"{"email": "  Mixed@Example.COM  ", "password": "hunter2pass"}"#,
        )
        .unwrap();
        assert_eq!(req.normalized_email(), "mixed@example.com");
        assert!(req.validate().is_ok());
    }

    #[test]
    fn empty_name_becomes_none_and_defaults_to_local_part() {
        let req: SignupRequest = serde_json::from_str(
            r#"{"email": "solo@example.com", "password": "hunter2pass", "name": "   "}"#,
        )
        .unwrap();
        assert!(req.name.is_none());
        assert_eq!(req.normalized_name(), "solo");
    }

    #[test]
    fn rejects_password_without_digit() {
        let req: SignupRequest = serde_json::from_str(
            r#"{"email": "x@example.com", "password": "onlyletters"}"#,
        )
        .unwrap();
        assert!(req.validate_strength().is_err());
    }
}
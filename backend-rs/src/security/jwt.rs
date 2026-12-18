//! HS256 JWT creation and verification.

use chrono::{Duration, Utc};
use jsonwebtoken::{decode, encode, Algorithm, DecodingKey, EncodingKey, Header, Validation};
use serde::{Deserialize, Serialize};

use crate::error::AppError;

/// Claims embedded in every session token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Claims {
    /// Subject: the user id, as a string (JWT `sub` is a string per RFC 7519).
    pub sub: String,
    /// Issued-at (unix seconds).
    pub iat: i64,
    /// Expiry (unix seconds).
    pub exp: i64,
}

/// Create a signed token for `user_id`, valid for `ttl_seconds`.
pub fn encode_token(user_id: i64, secret: &str, ttl_seconds: i64) -> anyhow::Result<String> {
    let now = Utc::now();
    let claims = Claims {
        sub: user_id.to_string(),
        iat: now.timestamp(),
        exp: (now + Duration::seconds(ttl_seconds)).timestamp(),
    };
    let token = encode(
        &Header::new(Algorithm::HS256),
        &claims,
        &EncodingKey::from_secret(secret.as_bytes()),
    )?;
    Ok(token)
}

/// Verify a token and return its claims.
///
/// Any failure (bad signature, expired, malformed) becomes
/// [`AppError::Unauthorized`] so the caller never has to distinguish them.
///
/// The clock-skew leeway is set to **zero**: `jsonwebtoken` defaults to 60
/// seconds, which would keep an expired token valid for a further minute.
pub fn decode_token(token: &str, secret: &str) -> Result<Claims, AppError> {
    let mut validation = Validation::new(Algorithm::HS256);
    validation.validate_exp = true;
    validation.leeway = 0;
    decode::<Claims>(
        token,
        &DecodingKey::from_secret(secret.as_bytes()),
        &validation,
    )
    .map(|data| data.claims)
    .map_err(|_| AppError::Unauthorized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_a_token() {
        let token = encode_token(42, "test-secret", 3600).unwrap();
        let claims = decode_token(&token, "test-secret").unwrap();
        assert_eq!(claims.sub, "42");
    }

    #[test]
    fn rejects_a_wrong_secret() {
        let token = encode_token(42, "test-secret", 3600).unwrap();
        assert!(decode_token(&token, "other-secret").is_err());
    }

    #[test]
    fn rejects_an_expired_token() {
        let token = encode_token(42, "test-secret", -10).unwrap();
        assert!(decode_token(&token, "test-secret").is_err());
    }

    #[test]
    fn rejects_a_malformed_token() {
        assert!(decode_token("not.a.token", "test-secret").is_err());
        assert!(decode_token("", "test-secret").is_err());
    }
}
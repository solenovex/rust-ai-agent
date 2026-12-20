use std::{future::Future, sync::OnceLock, time::Duration};

use async_openai::{config::OpenAIConfig, error::OpenAIError};
use backon::{ExponentialBuilder, Retryable};

use crate::constant;

static HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

pub fn shared_http_client() -> &'static reqwest::Client {
    HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(120))
            .build()
            .expect("failed to build shared reqwest client")
    })
}

pub fn gemini_api_key() -> anyhow::Result<String> {
    let raw = std::env::var(constant::GEMINI_API_KEY).map_err(|_| {
        anyhow::anyhow!(
            "{} is not set; please paste your Google AI Studio key into .env",
            constant::GEMINI_API_KEY
        )
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "{} is not set; please paste your Google AI Studio key into .env",
            constant::GEMINI_API_KEY
        );
    }
    Ok(trimmed.to_owned())
}

pub fn gemini_base_url() -> String {
    let raw = std::env::var(constant::GEMINI_BASE_URL).ok();
    let resolved = resolve_non_empty(raw.as_deref(), constant::DEFAULT_GEMINI_BASE_URL);
    normalize_base_url(&resolved).to_owned()
}

pub fn gemini_native_base_url() -> String {
    to_native_base_url(&gemini_base_url()).to_owned()
}

pub fn gemini_model() -> String {
    let raw = std::env::var(constant::GEMINI_MODEL).ok();
    resolve_non_empty(raw.as_deref(), constant::DEFAULT_GEMINI_MODEL)
}

pub fn gemini_embedding_model() -> String {
    let raw = std::env::var(constant::GEMINI_EMBEDDING_MODEL).ok();
    resolve_non_empty(raw.as_deref(), constant::DEFAULT_GEMINI_EMBEDDING_MODEL)
}

pub fn create_llm_client() -> anyhow::Result<async_openai::Client<OpenAIConfig>> {
    let api_key = gemini_api_key()?;
    let base_url = gemini_base_url();
    let config = OpenAIConfig::new()
        .with_api_key(api_key)
        .with_api_base(base_url);
    Ok(async_openai::Client::with_config(config).with_http_client(shared_http_client().clone()))
}

pub fn is_retryable_openai_error(err: &OpenAIError) -> bool {
    match err {
        OpenAIError::Reqwest(_) => true,
        OpenAIError::ApiError(api) => {
            api.status_code == reqwest::StatusCode::TOO_MANY_REQUESTS
                || api.status_code.is_server_error()
                || matches!(
                    api.api_error.r#type.as_deref(),
                    Some("rate_limit_exceeded" | "server_error")
                )
        }
        // Gemini's OpenAI-compatible endpoint occasionally wraps errors in a JSON array
        // `[{"error": {...}}]`, which async-openai surfaces as JSONDeserialize.
        OpenAIError::JSONDeserialize(_, body) => {
            body.contains("RESOURCE_EXHAUSTED")
                || body.contains("UNAVAILABLE")
                || body.contains("\"code\": 429")
                || body.contains("\"code\": 500")
                || body.contains("\"code\": 502")
                || body.contains("\"code\": 503")
                || body.contains("\"code\": 504")
        }
        _ => false,
    }
}

pub async fn retry_llm<T, F, Fut>(op: F) -> Result<T, OpenAIError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, OpenAIError>>,
{
    op.retry(ExponentialBuilder::default().with_max_times(3))
        .when(is_retryable_openai_error)
        .await
}

pub fn sanitize_json_schema(schema: &mut serde_json::Value) {
    if let Some(obj) = schema.as_object_mut() {
        obj.remove("$schema");
    }
}

fn normalize_base_url(url: &str) -> &str {
    url.trim().trim_end_matches('/')
}

fn to_native_base_url(openai_base: &str) -> &str {
    let normalized = normalize_base_url(openai_base);
    normalized
        .strip_suffix("/openai")
        .unwrap_or(normalized)
        .trim_end_matches('/')
}

fn resolve_non_empty(value: Option<&str>, default: &str) -> String {
    match value.map(str::trim) {
        Some(v) if !v.is_empty() => v.to_owned(),
        _ => default.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalize_base_url_strips_trailing_slashes_and_whitespace() {
        assert_eq!(
            normalize_base_url("  https://generativelanguage.googleapis.com/v1beta/openai/  "),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(
            normalize_base_url("https://example.com/v1///"),
            "https://example.com/v1"
        );
        assert_eq!(
            normalize_base_url("https://example.com/v1"),
            "https://example.com/v1"
        );
    }

    #[test]
    fn resolve_non_empty_falls_back_on_missing_or_blank() {
        assert_eq!(resolve_non_empty(None, "default"), "default");
        assert_eq!(resolve_non_empty(Some(""), "default"), "default");
        assert_eq!(resolve_non_empty(Some("   \t "), "default"), "default");
        assert_eq!(resolve_non_empty(Some("  custom  "), "default"), "custom");
    }

    #[test]
    fn is_retryable_handles_gemini_array_errors() {
        let dummy_err = || serde_json::from_str::<serde_json::Value>("not-json").unwrap_err();

        let transient_429 = OpenAIError::JSONDeserialize(
            dummy_err(),
            r#"[{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}]"#.to_owned(),
        );
        assert!(is_retryable_openai_error(&transient_429));

        let transient_503 = OpenAIError::JSONDeserialize(
            dummy_err(),
            r#"[{"error": {"code": 503, "status": "UNAVAILABLE"}}]"#.to_owned(),
        );
        assert!(is_retryable_openai_error(&transient_503));

        let bad_request = OpenAIError::JSONDeserialize(
            dummy_err(),
            r#"[{"error": {"code": 400, "status": "INVALID_ARGUMENT"}}]"#.to_owned(),
        );
        assert!(!is_retryable_openai_error(&bad_request));
    }

    #[test]
    fn to_native_base_url_strips_openai_suffix_when_present() {
        assert_eq!(
            to_native_base_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            to_native_base_url("https://generativelanguage.googleapis.com/v1beta/openai/"),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            to_native_base_url("https://generativelanguage.googleapis.com/v1beta/"),
            "https://generativelanguage.googleapis.com/v1beta"
        );
    }

    #[test]
    fn sanitize_json_schema_removes_top_level_dollar_schema() {
        let mut schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "a": { "type": "string" }
            }
        });
        sanitize_json_schema(&mut schema);
        assert!(schema.get("$schema").is_none());
        assert_eq!(schema.get("type"), Some(&json!("object")));
    }
}

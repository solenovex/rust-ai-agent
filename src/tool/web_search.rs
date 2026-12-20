use std::collections::HashMap;

use anyhow::Context;
use backon::{ExponentialBuilder, Retryable};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    agent::context::ExecutionContext,
    llm::client::{gemini_api_key, gemini_model, gemini_native_base_url, shared_http_client},
    tool::Tool,
};

pub struct WebSearchTool;

#[async_trait::async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web using Gemini Grounding with Google Search for current information on a given query. Default max_results is 5 (range: 1-20)."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::to_value(schema_for!(WebSearchArgs))
            .expect("Failed to serialize WebSearchArgs schema")
    }

    fn requires_confirmation(&self) -> bool {
        false
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args: WebSearchArgs = serde_json::from_str(args_json)?;
        match search_web(args).await {
            Ok(output) => Ok(serde_json::to_string(&output)?),
            Err(err) => Ok(format!("Error: {err}")),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WebSearchArgs {
    pub query: String,

    #[schemars(range(min = 1, max = 20))]
    #[serde(default = "default_max_results")]
    pub max_results: u8,

    #[serde(default = "default_topic")]
    pub topic: String,

    #[serde(default)]
    pub time_range: Option<String>,
}

fn default_max_results() -> u8 {
    5
}

fn default_topic() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct WebSearchOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,

    pub results: Vec<SearchResult>,
}

#[derive(Debug, Deserialize)]
struct GeminiGenerateResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiContent>,
    #[serde(rename = "groundingMetadata")]
    grounding_metadata: Option<GroundingMetadata>,
}

#[derive(Debug, Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize)]
struct GeminiPart {
    text: Option<String>,
    #[serde(default)]
    thought: bool,
}

#[derive(Debug, Deserialize)]
struct GroundingMetadata {
    #[serde(default, rename = "groundingChunks")]
    grounding_chunks: Vec<GroundingChunk>,
    #[serde(default, rename = "groundingSupports")]
    grounding_supports: Vec<GroundingSupport>,
}

#[derive(Debug, Deserialize)]
struct GroundingChunk {
    web: Option<WebChunk>,
}

#[derive(Debug, Deserialize)]
struct WebChunk {
    uri: Option<String>,
    title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GroundingSupport {
    segment: Option<GroundingSegment>,
    #[serde(default, rename = "groundingChunkIndices")]
    grounding_chunk_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct GroundingSegment {
    text: Option<String>,
}

#[derive(Debug, thiserror::Error)]
enum GroundingRequestError {
    #[error("request to Gemini Google Search failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Gemini Google Search returned status {status}: {body}")]
    Status {
        status: reqwest::StatusCode,
        body: String,
    },
}

impl GroundingRequestError {
    fn is_retryable(&self) -> bool {
        match self {
            Self::Http(_) => true,
            Self::Status { status, .. } => {
                *status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
            }
        }
    }
}

fn build_search_prompt(args: &WebSearchArgs) -> String {
    let mut prompt = format!(
        "Search Google for: {}\nProvide a concise, factual summary with concrete details and relevant facts from the search results.",
        args.query
    );

    if args.topic.eq_ignore_ascii_case("news") {
        prompt.push_str(" Focus on recent news articles.");
    }

    if let Some(tr) = args.time_range.as_deref() {
        let valid_range = match tr.to_lowercase().as_str() {
            "day" => Some("past day"),
            "week" => Some("past week"),
            "month" => Some("past month"),
            "year" => Some("past year"),
            _ => None,
        };
        if let Some(range) = valid_range {
            prompt.push_str(&format!(" Prioritize results from the {range}."));
        }
    }

    prompt
}

fn parse_grounding_response(
    resp: GeminiGenerateResponse,
    query: &str,
    max_results: u8,
) -> WebSearchOutput {
    let Some(candidate) = resp.candidates.into_iter().next() else {
        return WebSearchOutput {
            answer: None,
            results: Vec::new(),
        };
    };

    let answer_text = candidate
        .content
        .map(|content| {
            content
                .parts
                .into_iter()
                .filter(|part| !part.thought)
                .filter_map(|part| part.text)
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();

    let answer = {
        let trimmed = answer_text.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };

    let mut results = Vec::new();
    let limit = max_results.clamp(1, 20) as usize;

    if let Some(metadata) = candidate.grounding_metadata {
        let mut snippets_by_chunk: HashMap<usize, Vec<String>> = HashMap::new();
        for support in metadata.grounding_supports {
            let Some(text) = support
                .segment
                .and_then(|s| s.text)
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
            else {
                continue;
            };
            for idx in support.grounding_chunk_indices {
                let entry = snippets_by_chunk.entry(idx).or_default();
                insert_dedup_snippet(entry, &text);
            }
        }

        for (idx, chunk) in metadata.grounding_chunks.into_iter().enumerate() {
            if results.len() >= limit {
                break;
            }
            let Some(web) = chunk.web else {
                continue;
            };
            let title = web
                .title
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| "Web Result".to_owned());
            let url = web.uri.unwrap_or_default();
            let content = match snippets_by_chunk.get(&idx) {
                Some(snippets) if !snippets.is_empty() => snippets.join(" "),
                _ => answer.clone().unwrap_or_default(),
            };
            results.push(SearchResult {
                title,
                url,
                content,
            });
        }
    }

    if results.is_empty()
        && let Some(text) = &answer
    {
        results.push(SearchResult {
            title: query.to_owned(),
            url: String::new(),
            content: text.clone(),
        });
    }

    WebSearchOutput { answer, results }
}

fn insert_dedup_snippet(snippets: &mut Vec<String>, candidate: &str) {
    if snippets.iter().any(|existing| existing.contains(candidate)) {
        return;
    }
    snippets.retain(|existing| !candidate.contains(existing.as_str()));
    snippets.push(candidate.to_owned());
}

pub async fn search_web(args: WebSearchArgs) -> anyhow::Result<WebSearchOutput> {
    let api_key = gemini_api_key()?;
    let model = gemini_model();
    let url = format!("{}/models/{model}:generateContent", gemini_native_base_url());
    let prompt = build_search_prompt(&args);

    let body = json!({
        "contents": [
            {
                "role": "user",
                "parts": [{ "text": prompt }]
            }
        ],
        "tools": [
            { "google_search": {} }
        ],
        "generationConfig": {
            "thinkingConfig": {
                "thinkingLevel": "LOW"
            }
        }
    });

    let client = shared_http_client();
    let response_text = (|| async {
        let resp = client
            .post(&url)
            .header("x-goog-api-key", &api_key)
            .json(&body)
            .send()
            .await
            .map_err(GroundingRequestError::Http)?;

        let status = resp.status();
        let text = resp.text().await.map_err(GroundingRequestError::Http)?;
        if !status.is_success() {
            return Err(GroundingRequestError::Status { status, body: text });
        }
        Ok(text)
    })
    .retry(ExponentialBuilder::default().with_max_times(3))
    .when(GroundingRequestError::is_retryable)
    .await?;

    let parsed: GeminiGenerateResponse = serde_json::from_str(&response_text)
        .context("Failed to parse Gemini Google Search response")?;

    Ok(parse_grounding_response(
        parsed,
        &args.query,
        args.max_results,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_grounding_filters_thought_parts_and_maps_supports() -> anyhow::Result<()> {
        let raw = r#"{
            "candidates": [{
                "content": {
                    "parts": [
                        { "text": "internal reasoning", "thought": true },
                        { "text": "Rust guarantees memory safety without GC. " },
                        { "text": "Each value has one owner." }
                    ]
                },
                "groundingMetadata": {
                    "groundingChunks": [
                        { "web": { "uri": "https://example.com/1", "title": "rust-lang.org" } },
                        { "web": { "uri": "https://example.com/2", "title": "" } },
                        { "web": { "uri": "https://example.com/3", "title": "ignored-by-limit" } }
                    ],
                    "groundingSupports": [
                        {
                            "segment": { "text": "Rust guarantees memory safety without GC." },
                            "groundingChunkIndices": [0, 1]
                        },
                        {
                            "segment": { "text": "Each value has one owner." },
                            "groundingChunkIndices": [0]
                        }
                    ]
                }
            }]
        }"#;

        let parsed: GeminiGenerateResponse = serde_json::from_str(raw)?;
        let output = parse_grounding_response(parsed, "rust ownership", 2);

        assert_eq!(
            output.answer.as_deref(),
            Some("Rust guarantees memory safety without GC. Each value has one owner.")
        );
        assert_eq!(output.results.len(), 2);
        assert_eq!(output.results[0].title, "rust-lang.org");
        assert_eq!(output.results[0].url, "https://example.com/1");
        assert_eq!(
            output.results[0].content,
            "Rust guarantees memory safety without GC. Each value has one owner."
        );
        assert_eq!(output.results[1].title, "Web Result");
        assert_eq!(
            output.results[1].content,
            "Rust guarantees memory safety without GC."
        );
        Ok(())
    }

    #[test]
    fn parse_grounding_deduplicates_overlapping_snippets() -> anyhow::Result<()> {
        let raw = r#"{
            "candidates": [{
                "content": {
                    "parts": [{ "text": "Market size grew rapidly in 2026." }]
                },
                "groundingMetadata": {
                    "groundingChunks": [
                        { "web": { "uri": "https://example.com/report", "title": "report.example" } }
                    ],
                    "groundingSupports": [
                        {
                            "segment": { "text": "Market size grew rapidly" },
                            "groundingChunkIndices": [0]
                        },
                        {
                            "segment": { "text": "Market size grew rapidly in 2026." },
                            "groundingChunkIndices": [0]
                        },
                        {
                            "segment": { "text": "grew rapidly" },
                            "groundingChunkIndices": [0]
                        }
                    ]
                }
            }]
        }"#;

        let parsed: GeminiGenerateResponse = serde_json::from_str(raw)?;
        let output = parse_grounding_response(parsed, "ai market", 5);

        assert_eq!(output.results.len(), 1);
        assert_eq!(
            output.results[0].content,
            "Market size grew rapidly in 2026."
        );
        Ok(())
    }

    #[test]
    fn parse_grounding_falls_back_to_answer_when_no_chunks() -> anyhow::Result<()> {
        let raw = r#"{
            "candidates": [{
                "content": {
                    "parts": [{ "text": "Concise grounded answer." }]
                }
            }]
        }"#;

        let parsed: GeminiGenerateResponse = serde_json::from_str(raw)?;
        let output = parse_grounding_response(parsed, "my query", 5);

        assert_eq!(output.answer.as_deref(), Some("Concise grounded answer."));
        assert_eq!(output.results.len(), 1);
        assert_eq!(output.results[0].title, "my query");
        assert_eq!(output.results[0].url, "");
        assert_eq!(output.results[0].content, "Concise grounded answer.");
        Ok(())
    }
}

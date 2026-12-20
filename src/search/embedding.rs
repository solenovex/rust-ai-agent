use async_openai::types::embeddings::{CreateEmbeddingRequestArgs, EmbeddingInput};
use serde::Deserialize;

use crate::llm::client::{create_llm_client, retry_llm};

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingItem {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
}

pub async fn embed_texts(texts: &[String], model: &str) -> anyhow::Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let client = create_llm_client()?;
    let request = CreateEmbeddingRequestArgs::default()
        .model(model)
        .input(EmbeddingInput::StringArray(texts.to_vec()))
        .build()?;

    let response: EmbeddingResponse =
        retry_llm(|| async { client.embeddings().create_byot(request.clone()).await }).await?;
    Ok(sort_embeddings(response))
}

fn sort_embeddings(response: EmbeddingResponse) -> Vec<Vec<f32>> {
    let mut indexed: Vec<(usize, Vec<f32>)> = response
        .data
        .into_iter()
        .enumerate()
        .map(|(pos, item)| (item.index.unwrap_or(pos), item.embedding))
        .collect();
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, embedding)| embedding).collect()
}

pub async fn embed_text(text: &str, model: &str) -> anyhow::Result<Vec<f32>> {
    let owned = [text.to_string()];
    let mut vectors = embed_texts(&owned, model).await?;
    vectors
        .pop()
        .ok_or_else(|| anyhow::anyhow!("embedding API returned no vectors"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{llm::client::gemini_embedding_model, search::similarity::cosine_similarity};

    #[test]
    fn deserializes_gemini_embedding_response_without_index_or_usage() -> anyhow::Result<()> {
        let json = r#"{
            "object": "list",
            "data": [
                { "object": "embedding", "embedding": [1.0, 2.0] },
                { "object": "embedding", "embedding": [3.0, 4.0] }
            ],
            "model": "gemini-embedding-001"
        }"#;
        let parsed: EmbeddingResponse = serde_json::from_str(json)?;
        let vectors = sort_embeddings(parsed);
        assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        Ok(())
    }

    #[test]
    fn sorts_embeddings_by_explicit_index() -> anyhow::Result<()> {
        let json = r#"{
            "data": [
                { "index": 1, "embedding": [3.0, 4.0] },
                { "index": 0, "embedding": [1.0, 2.0] }
            ]
        }"#;
        let parsed: EmbeddingResponse = serde_json::from_str(json)?;
        let vectors = sort_embeddings(parsed);
        assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        Ok(())
    }

    #[tokio::test]
    async fn test_embeddings() -> anyhow::Result<()> {
        dotenv::dotenv().ok();
        let sentences: Vec<String> = vec![
            "The cat is sleeping on the couch",
            "A kitten is playing with a toy",
            "The dog is running in the park",
        ]
        .into_iter()
        .map(|s| s.to_owned())
        .collect();
        let model = gemini_embedding_model();
        let embeddings = embed_texts(&sentences, &model).await?;

        let cat_kitten = cosine_similarity(&embeddings[0], &embeddings[1]);
        let cat_dog = cosine_similarity(&embeddings[0], &embeddings[2]);

        println!("Cat vs Kitten: {:.3}", cat_kitten);
        println!("Cat vs Dog: {:.3}", cat_dog);

        assert!(cat_kitten > cat_dog);

        Ok(())
    }
}

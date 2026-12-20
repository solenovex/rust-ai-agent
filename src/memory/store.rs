use std::sync::Mutex;

use rusqlite::Connection;

use crate::{memory::task_memory::TaskMemory, search::similarity::cosine_similarity};

pub struct TaskMemoryStore {
    conn: Mutex<Connection>,
}

impl TaskMemoryStore {
    pub fn open(path: &str) -> anyhow::Result<Self> {
        let conn = Connection::open(path)?;
        Self::init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn init_schema(conn: &Connection) -> anyhow::Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS task_memories (
                id TEXT PRIMARY KEY,
                task_summary TEXT NOT NULL,
                approach TEXT NOT NULL,
                final_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                error_analysis TEXT,
                embedding_text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );",
        )?;
        Ok(())
    }

    pub fn add(&self, id: &str, memory: &TaskMemory, embedding: &[f32]) -> anyhow::Result<()> {
        let embedding_json = serde_json::to_string(embedding)?;
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("task memory store mutex poisoned"))?;
        conn.execute("INSERT INTO task_memories
             (id, task_summary, approach, final_answer, is_correct, error_analysis, embedding_text, embedding, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
              rusqlite::params![
                id,
                memory.task_summary,
                memory.approach,
                memory.final_answer,
                memory.is_correct as i64,
                memory.error_analysis,
                memory.to_embedding_text(),
                embedding_json,
                chrono::Utc::now().timestamp(),
            ],)?;

        Ok(())
    }

    pub fn query(
        &self,
        query_embedding: &[f32],
        top_k: usize,
    ) -> anyhow::Result<Vec<(f32, TaskMemory)>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("task memory store mutex poisoned"))?;

        let mut stmt = conn.prepare(
            "SELECT task_summary, approach, final_answer, is_correct, error_analysis, embedding
             FROM task_memories",
        )?;

        let raw_rows: Vec<(TaskMemory, String)> = stmt
            .query_map([], |row| {
                let is_correct: i64 = row.get(3)?;
                Ok((
                    TaskMemory {
                        task_summary: row.get(0)?,
                        approach: row.get(1)?,
                        final_answer: row.get(2)?,
                        is_correct: is_correct != 0,
                        error_analysis: row.get(4)?,
                    },
                    row.get::<_, String>(5)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let rows: Vec<(TaskMemory, Vec<f32>)> = raw_rows
            .into_iter()
            .filter_map(|(mem, embedding_json)| {
                match serde_json::from_str::<Vec<f32>>(&embedding_json) {
                    Ok(embedding) if embedding.len() == query_embedding.len() => {
                        Some((mem, embedding))
                    }
                    Ok(embedding) => {
                        tracing::warn!(
                            "skipping memory with mismatched embedding dimension: stored={}, query={}",
                            embedding.len(),
                            query_embedding.len()
                        );
                        None
                    }
                    Err(e) => {
                        tracing::warn!("skipping memory with corrupt embedding: {e}");
                        None
                    }
                }
            })
            .collect();

        let mut scored: Vec<(f32, TaskMemory)> = rows
            .into_iter()
            .map(|(mem, emb)| (cosine_similarity(query_embedding, &emb), mem))
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(top_k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_memory(summary: &str) -> TaskMemory {
        TaskMemory {
            task_summary: summary.to_string(),
            approach: "used calculator".to_string(),
            final_answer: "42".to_string(),
            is_correct: true,
            error_analysis: None,
        }
    }

    #[test]
    fn add_and_query_roundtrip() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;

        store.add("mem-1", &sample_memory("圆的面积怎么算"), &[1.0, 0.0, 0.0])?;
        store.add("mem-2", &sample_memory("苹果有多少种"), &[0.0, 1.0, 0.0])?;

        let results = store.query(&[0.9, 0.1, 0.0], 1)?;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1.task_summary, "圆的面积怎么算");
        Ok(())
    }

    #[test]
    fn query_on_empty_store_returns_empty() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        let results = store.query(&[1.0, 0.0], 5)?;
        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn query_skips_mismatched_embedding_dimensions() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        store.add("old-dim", &sample_memory("old 2-dim"), &[1.0, 0.0])?;
        store.add("new-dim", &sample_memory("new 3-dim"), &[0.0, 1.0, 0.0])?;

        let results = store.query(&[0.0, 1.0, 0.0], 5)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1.task_summary, "new 3-dim");
        Ok(())
    }
}

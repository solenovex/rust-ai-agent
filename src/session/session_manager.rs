use std::{
    collections::HashMap,
    sync::{Mutex, MutexGuard},
};

use crate::session::model::Session;

#[async_trait::async_trait]
pub trait SessionManager: Send + Sync {
    async fn create(&self, session_id: &str, user_id: Option<&str>) -> anyhow::Result<Session>;
    async fn get(&self, session_id: &str) -> anyhow::Result<Option<Session>>;
    async fn save(&self, session: Session) -> anyhow::Result<()>;
    async fn get_or_create(
        &self,
        session_id: &str,
        user_id: Option<&str>,
    ) -> anyhow::Result<Session>;
}

pub struct InMemorySessionManager {
    pub sessions: Mutex<HashMap<String, Session>>,
}

impl InMemorySessionManager {
    pub fn new() -> Self {
        InMemorySessionManager {
            sessions: Mutex::new(HashMap::new()),
        }
    }

    fn lock_sessions(&self) -> anyhow::Result<MutexGuard<'_, HashMap<String, Session>>> {
        self.sessions
            .lock()
            .map_err(|_| anyhow::anyhow!("session store mutex poisoned"))
    }
}

impl Default for InMemorySessionManager {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl SessionManager for InMemorySessionManager {
    async fn create(&self, session_id: &str, user_id: Option<&str>) -> anyhow::Result<Session> {
        let mut guard = self.lock_sessions()?;
        match guard.entry(session_id.to_owned()) {
            std::collections::hash_map::Entry::Occupied(_) => {
                anyhow::bail!("session already exists: {session_id}")
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let session = Session::new(session_id.to_owned(), user_id.map(str::to_owned));
                entry.insert(session.clone());
                Ok(session)
            }
        }
    }

    async fn get(&self, session_id: &str) -> anyhow::Result<Option<Session>> {
        Ok(self.lock_sessions()?.get(session_id).cloned())
    }

    async fn save(&self, session: Session) -> anyhow::Result<()> {
        let mut guard = self.lock_sessions()?;
        guard.insert(session.session_id.clone(), session);
        Ok(())
    }

    async fn get_or_create(
        &self,
        session_id: &str,
        user_id: Option<&str>,
    ) -> anyhow::Result<Session> {
        let mut guard = self.lock_sessions()?;
        let session = guard
            .entry(session_id.to_owned())
            .or_insert_with(|| Session::new(session_id.to_owned(), user_id.map(str::to_string)))
            .clone();
        Ok(session)
    }
}

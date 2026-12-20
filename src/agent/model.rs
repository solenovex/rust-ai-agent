use std::{collections::HashMap, fmt, sync::Arc};

use async_openai::types::chat::ChatCompletionTools;

use crate::{
    agent::{
        callback::{
            after_tool_callback::AfterToolCallback, before_llm_callback::BeforeLlmCallback,
            before_tool_callback::BeforeToolCallback,
        },
        context::ExecutionContext,
        event::{AgentEvent, ContentItem, Message, ToolResult, ToolResultStatus},
        tool_confirmation::ToolConfirmation,
    },
    constant::{AGENT_NAME, FINAL_ANSWER_TOOL_NAME},
    llm::llm_request::{LlmRequest, ToolChoice},
    session::session_manager::{InMemorySessionManager, SessionManager},
    tool::ToolBox,
};

pub struct Agent {
    pub name: String,
    pub model: String,
    pub instructions: Vec<String>,
    pub toolbox: Arc<ToolBox>,
    pub max_steps: usize,
    pub before_tool_callbacks: Vec<Arc<dyn BeforeToolCallback>>,
    pub after_tool_callbacks: Vec<Arc<dyn AfterToolCallback>>,
    pub before_llm_callbacks: Vec<Arc<dyn BeforeLlmCallback>>,
    pub session_manager: Box<dyn SessionManager>,
}

impl Agent {
    pub fn new(model: String, instructions: Vec<String>, toolbox: Arc<ToolBox>) -> Self {
        Self {
            model,
            instructions,
            toolbox,
            max_steps: 10,
            name: AGENT_NAME.to_owned(),
            before_tool_callbacks: Vec::new(),
            after_tool_callbacks: Vec::new(),
            before_llm_callbacks: Vec::new(),
            session_manager: Box::new(InMemorySessionManager::new()),
        }
    }

    pub fn with_name(mut self, name: String) -> Self {
        self.name = name;
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_before_tool_callbacks(mut self, callback: Arc<dyn BeforeToolCallback>) -> Self {
        self.before_tool_callbacks.push(callback);
        self
    }

    pub fn with_after_tool_callbacks(mut self, callback: Arc<dyn AfterToolCallback>) -> Self {
        self.after_tool_callbacks.push(callback);
        self
    }

    pub fn with_before_llm_callbacks(mut self, callback: Arc<dyn BeforeLlmCallback>) -> Self {
        self.before_llm_callbacks.push(callback);
        self
    }

    pub fn with_session_manager(mut self, session_manager: impl SessionManager + 'static) -> Self {
        self.session_manager = Box::new(session_manager);
        self
    }

    pub async fn prepare_llm_request(
        &self,
        context: &mut ExecutionContext,
    ) -> anyhow::Result<LlmRequest> {
        if !context.session.pending_tool_calls.is_empty()
            && context.session.state.contains_key("tool_confirmations")
        {
            let confirmation_results = self.process_confirmations(context).await?;

            if !confirmation_results.is_empty() {
                context.session.add_event(AgentEvent::new(
                    context.execution_id.clone(),
                    "tool",
                    confirmation_results,
                ));
            }

            context.session.pending_tool_calls.clear();
            context.session.state.remove("tool_confirmations");
        }

        let tool_choice = if self.has_final_answer_tool() {
            ToolChoice::Required
        } else {
            ToolChoice::Auto
        };

        let content_items = project_events_for_agent(&self.name, &context.session.events);
        let mut llm_request =
            LlmRequest::new(self.instructions.clone(), content_items).with_tool_choice(tool_choice);

        for before_llm_callback in &self.before_llm_callbacks {
            before_llm_callback
                .before_llm_call(&mut context.session, &mut llm_request)
                .await
        }

        Ok(llm_request)
    }

    async fn process_confirmations(
        &self,
        context: &ExecutionContext,
    ) -> anyhow::Result<Vec<ContentItem>> {
        let pending_calls = &context.session.pending_tool_calls;
        let confirmations: Vec<ToolConfirmation> = serde_json::from_value(
            context
                .session
                .state
                .get("tool_confirmations")
                .ok_or_else(|| anyhow::anyhow!("missing tool_confirmations in session state"))?
                .clone(),
        )?;

        let confirmation_map: HashMap<String, ToolConfirmation> = confirmations
            .into_iter()
            .map(|c| (c.tool_call_id.clone(), c))
            .collect();

        let mut results = Vec::with_capacity(pending_calls.len());

        for pending_call in pending_calls {
            let tool_call_id = pending_call.tool_call.id.clone();
            let name = pending_call.tool_call.function.name.clone();
            let confirmation = confirmation_map.get(&tool_call_id);

            let (status, content) = match confirmation {
                Some(c) if c.approved => {
                    let mut arguments: serde_json::Map<String, serde_json::Value> =
                        serde_json::from_str(&pending_call.tool_call.function.arguments)?;
                    if let Some(overrides) = &c.modified_arguments {
                        arguments.extend(overrides.clone());
                    }
                    let args_json = serde_json::Value::Object(arguments).to_string();

                    match self.toolbox.get(&name) {
                        Some(tool) => match tool.execute(&args_json, context).await {
                            Ok(result) => {
                                tracing::info!(
                                    "Confirmed tool call ({tool_call_id}): {name} ok: {result}"
                                );
                                (ToolResultStatus::Success, result)
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "Confirmed tool call ({tool_call_id}): {name} failed: {err}"
                                );
                                (ToolResultStatus::Error, format!("Tool execution error: {err}"))
                            }
                        },
                        None => (
                            ToolResultStatus::Error,
                            format!("Tool execution error: unknown tool {name}"),
                        ),
                    }
                }
                Some(c) => {
                    let reason = c
                        .reason
                        .clone()
                        .unwrap_or_else(|| "Tool execution was rejected by user.".to_string());
                    (ToolResultStatus::Error, reason)
                }
                None => (
                    ToolResultStatus::Error,
                    "Tool execution was not approved.".to_string(),
                ),
            };

            results.push(ContentItem::ToolResult(ToolResult::new(
                tool_call_id,
                name,
                status,
                content,
            )));
        }

        Ok(results)
    }

    pub fn tool_definitions(&self) -> Vec<ChatCompletionTools> {
        self.toolbox
            .iter()
            .filter_map(|t| t.1.definition().ok())
            .collect()
    }

    pub fn has_final_answer_tool(&self) -> bool {
        self.toolbox.contains_key(FINAL_ANSWER_TOOL_NAME)
    }
}

#[derive(Debug)]
pub struct AgentResult<T> {
    pub output: Option<T>,
    pub context: ExecutionContext,
    pub status: AgentStatus,
}

impl<T> AgentResult<T> {
    pub fn new(output: Option<T>, context: ExecutionContext, status: AgentStatus) -> Self {
        Self {
            output,
            context,
            status,
        }
    }
}

impl<T: fmt::Display> fmt::Display for AgentResult<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.output {
            Some(output) => write!(f, "{output}"),
            None => write!(f, "No output"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Complete,
    PendingConfirmation,
    Error,
}

pub fn project_events_for_agent(agent_name: &str, events: &[AgentEvent]) -> Vec<ContentItem> {
    let mut items = Vec::new();
    for ev in events {
        if ev.author == "user" || ev.author == agent_name || ev.author == "tool" {
            items.extend(ev.content.iter().cloned());
            continue;
        }
        // Events from peer agents are presented as user-role context so downstream
        // agents never receive foreign tool calls or a trailing model turn.
        for item in &ev.content {
            match item {
                ContentItem::Message(msg) => {
                    items.push(ContentItem::Message(Message::new(
                        "user".to_owned(),
                        format!("[{}]:\n{}", ev.author, msg.content),
                    )));
                }
                ContentItem::ToolResult(tr) if tr.name == FINAL_ANSWER_TOOL_NAME => {
                    items.push(ContentItem::Message(Message::new(
                        "user".to_owned(),
                        format!("[{}] ({}):\n{}", ev.author, tr.name, tr.content),
                    )));
                }
                ContentItem::ToolCall(_) | ContentItem::ToolResult(_) => {}
            }
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::event::ToolCall;

    #[test]
    fn project_events_for_agent_projects_peer_outputs_and_preserves_own_events() {
        let events = vec![
            AgentEvent::new(
                "exec-1",
                "user",
                vec![ContentItem::Message(Message::new(
                    "user".to_owned(),
                    "Write a slogan".to_owned(),
                ))],
            ),
            AgentEvent::new(
                "exec-1",
                "researcher",
                vec![
                    ContentItem::ToolCall(ToolCall::new(
                        "c1".to_owned(),
                        "web_search".to_owned(),
                        serde_json::json!({"query": "rust"}),
                    )),
                    ContentItem::ToolResult(ToolResult::new(
                        "c1".to_owned(),
                        "web_search".to_owned(),
                        ToolResultStatus::Success,
                        "search hits".to_owned(),
                    )),
                    ContentItem::Message(Message::new(
                        "assistant".to_owned(),
                        "research summary".to_owned(),
                    )),
                    ContentItem::ToolResult(ToolResult::new(
                        "c2".to_owned(),
                        FINAL_ANSWER_TOOL_NAME.to_owned(),
                        ToolResultStatus::Success,
                        r#"{"score":90}"#.to_owned(),
                    )),
                ],
            ),
            AgentEvent::new(
                "exec-1",
                "reviewer",
                vec![
                    ContentItem::ToolCall(ToolCall::new(
                        "c3".to_owned(),
                        "reflection".to_owned(),
                        serde_json::json!({"analysis": "ok"}),
                    )),
                    ContentItem::Message(Message::new(
                        "assistant".to_owned(),
                        "my own draft".to_owned(),
                    )),
                ],
            ),
        ];

        let projected = project_events_for_agent("reviewer", &events);
        assert_eq!(projected.len(), 5);

        match &projected[0] {
            ContentItem::Message(m) => {
                assert_eq!(m.role, "user");
                assert_eq!(m.content, "Write a slogan");
            }
            _ => panic!("expected user message"),
        }
        match &projected[1] {
            ContentItem::Message(m) => {
                assert_eq!(m.role, "user");
                assert_eq!(m.content, "[researcher]:\nresearch summary");
            }
            _ => panic!("expected projected peer message"),
        }
        match &projected[2] {
            ContentItem::Message(m) => {
                assert_eq!(m.role, "user");
                assert_eq!(m.content, "[researcher] (final_answer):\n{\"score\":90}");
            }
            _ => panic!("expected projected peer final_answer"),
        }
        assert!(matches!(&projected[3], ContentItem::ToolCall(tc) if tc.tool_call_id == "c3"));
        assert!(matches!(&projected[4], ContentItem::Message(m) if m.role == "assistant" && m.content == "my own draft"));
    }
}

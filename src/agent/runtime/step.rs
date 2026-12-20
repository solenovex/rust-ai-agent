use anyhow::Ok;
use async_openai::config::OpenAIConfig;

use crate::{
    agent::{
        context::ExecutionContext,
        event::{AgentEvent, ContentItem, Message, ToolResultStatus},
        model::Agent,
        runtime::think::ThinkResponse,
    },
    constant::FINAL_ANSWER_TOOL_NAME,
};

impl Agent {
    pub async fn step(
        &self,
        client: &async_openai::Client<OpenAIConfig>,
        context: &mut ExecutionContext,
    ) -> anyhow::Result<StepResult> {
        let llm_request = self.prepare_llm_request(context).await?;
        let ThinkResponse {
            response,
            tool_call_extras,
        } = self.think(client, llm_request).await?;
        let choice = response
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Model returned no choices"))?;
        let finish_reason = choice.finish_reason;
        let response_message = choice.message;

        if let Some(tool_calls) = response_message
            .tool_calls
            .as_deref()
            .filter(|tcs| !tcs.is_empty())
        {
            self.act_all(tool_calls, &tool_call_extras, context).await?;
            if let Some(output) = self.final_answer_output(context) {
                return Ok(StepResult::Final(output));
            }
        } else if let Some(content) = response_message.content.as_deref().filter(|c| !c.is_empty())
        {
            println!(" AI> {content}");
            context.session.add_event(AgentEvent::new(
                context.execution_id.clone(),
                self.name.clone(),
                vec![ContentItem::Message(Message::new(
                    "assistant".to_owned(),
                    content.to_owned(),
                ))],
            ));
            if self.has_final_answer_tool() {
                return Ok(StepResult::Continue);
            }
            return Ok(StepResult::Final(content.to_owned()));
        } else {
            if let Some(refusal) = &response_message.refusal {
                tracing::warn!("Model refused: {refusal}");
            }
            anyhow::bail!(
                "Empty response from model: finish_reason={:?}, message={:?}",
                finish_reason,
                response_message
            );
        }
        Ok(StepResult::Continue)
    }

    pub fn final_answer_output(&self, context: &ExecutionContext) -> Option<String> {
        if !self.has_final_answer_tool() {
            return None;
        }
        context
            .session
            .events
            .iter()
            .flat_map(|ev| ev.content.iter())
            .rev()
            .find_map(|item| match item {
                ContentItem::ToolResult(r)
                    if r.name == FINAL_ANSWER_TOOL_NAME
                        && matches!(r.status, ToolResultStatus::Success) =>
                {
                    Some(r.content.clone())
                }
                _ => None,
            })
    }
}

pub enum StepResult {
    Continue,
    Final(String),
}

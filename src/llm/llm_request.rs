use async_openai::types::chat::{
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestMessage,
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestToolMessageArgs,
    ChatCompletionRequestUserMessageArgs, ChatCompletionRequestUserMessageContent, FunctionCall,
};

use crate::{agent::event::ContentItem, tool::Tool};

pub struct LlmRequest {
    pub instructions: Vec<String>,
    pub contents: Vec<ContentItem>,
    pub tools: Option<Vec<Box<dyn Tool>>>,
    pub tool_choice: ToolChoice,
}

impl LlmRequest {
    pub fn new(instructions: Vec<String>, contents: Vec<ContentItem>) -> Self {
        Self {
            instructions,
            contents,
            tools: None,
            tool_choice: ToolChoice::default(),
        }
    }

    pub fn with_tools(mut self, tools: Vec<Box<dyn Tool>>) -> Self {
        self.tools = Some(tools);
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = tool_choice;
        self
    }

    pub fn append_instruction(&mut self, instruction: String) {
        self.instructions.push(instruction);
    }

    pub fn append_content(&mut self, content_item: ContentItem) {
        self.contents.push(content_item);
    }

    pub fn build_message(&self) -> anyhow::Result<Vec<ChatCompletionRequestMessage>> {
        let mut messages: Vec<ChatCompletionRequestMessage> = Vec::new();

        let combined_instructions = self
            .instructions
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if !combined_instructions.is_empty() {
            messages.push(
                ChatCompletionRequestSystemMessageArgs::default()
                    .content(combined_instructions)
                    .build()?
                    .into(),
            );
        }

        for item in self.contents.iter() {
            match item {
                ContentItem::Message(message) => {
                    if message.role == "user" {
                        if let Some(ChatCompletionRequestMessage::User(last)) = messages.last_mut()
                            && let ChatCompletionRequestUserMessageContent::Text(existing) =
                                &mut last.content
                        {
                            if !message.content.is_empty() {
                                if !existing.is_empty() {
                                    existing.push_str("\n\n");
                                }
                                existing.push_str(&message.content);
                            }
                        } else {
                            messages.push(
                                ChatCompletionRequestUserMessageArgs::default()
                                    .content(message.content.to_owned())
                                    .build()?
                                    .into(),
                            );
                        }
                    } else {
                        messages.push(
                            ChatCompletionRequestAssistantMessageArgs::default()
                                .content(message.content.to_owned())
                                .build()?
                                .into(),
                        );
                    }
                }
                ContentItem::ToolCall(tool_call) => {
                    let tool_call =
                        ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                            id: tool_call.tool_call_id.clone(),
                            function: FunctionCall {
                                name: tool_call.name.clone(),
                                arguments: tool_call.arguments.to_string(),
                            },
                        });
                    if let Some(ChatCompletionRequestMessage::Assistant(last)) = messages.last_mut()
                    {
                        last.tool_calls.get_or_insert_with(Vec::new).push(tool_call);
                    } else {
                        messages.push(
                            ChatCompletionRequestAssistantMessageArgs::default()
                                .tool_calls(vec![tool_call])
                                .build()?
                                .into(),
                        );
                    }
                }
                ContentItem::ToolResult(tool_result) => {
                    messages.push(
                        ChatCompletionRequestToolMessageArgs::default()
                            .tool_call_id(tool_result.tool_call_id.clone())
                            .content(tool_result.content.to_owned())
                            .build()?
                            .into(),
                    );
                }
            }
        }

        // Gemini rejects requests ending on a model/assistant turn.
        if matches!(messages.last(), Some(ChatCompletionRequestMessage::Assistant(_))) {
            messages.push(
                ChatCompletionRequestUserMessageArgs::default()
                    .content("Please continue.")
                    .build()?
                    .into(),
            );
        }

        Ok(messages)
    }
}

#[derive(Debug, Default)]
pub enum ToolChoice {
    #[default]
    Auto,
    Required,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::event::Message;

    #[test]
    fn build_message_merges_instructions_and_coalesces_user_messages() -> anyhow::Result<()> {
        let req = LlmRequest::new(
            vec!["First rule".to_owned(), "".to_owned(), "Second rule".to_owned()],
            vec![
                ContentItem::Message(Message::new("user".to_owned(), "Part 1".to_owned())),
                ContentItem::Message(Message::new("user".to_owned(), "Part 2".to_owned())),
            ],
        );

        let messages = req.build_message()?;
        assert_eq!(messages.len(), 2);

        match &messages[0] {
            ChatCompletionRequestMessage::System(sys) => {
                let text = serde_json::to_value(sys)?;
                assert_eq!(text["content"], "First rule\n\nSecond rule");
            }
            _ => panic!("expected system message"),
        }
        match &messages[1] {
            ChatCompletionRequestMessage::User(user) => {
                assert_eq!(
                    user.content,
                    ChatCompletionRequestUserMessageContent::Text("Part 1\n\nPart 2".to_owned())
                );
            }
            _ => panic!("expected coalesced user message"),
        }
        Ok(())
    }

    #[test]
    fn build_message_appends_user_turn_after_trailing_assistant() -> anyhow::Result<()> {
        let req = LlmRequest::new(
            vec![],
            vec![
                ContentItem::Message(Message::new("user".to_owned(), "Hello".to_owned())),
                ContentItem::Message(Message::new("assistant".to_owned(), "Hi there".to_owned())),
            ],
        );

        let messages = req.build_message()?;
        assert_eq!(messages.len(), 3);
        match &messages[2] {
            ChatCompletionRequestMessage::User(user) => {
                assert_eq!(
                    user.content,
                    ChatCompletionRequestUserMessageContent::Text("Please continue.".to_owned())
                );
            }
            _ => panic!("expected trailing user continue message"),
        }
        Ok(())
    }
}
